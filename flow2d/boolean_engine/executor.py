# SPDX-License-Identifier: LicenseRef-MITNC-1.0
# Copyright (c) 2026 Aaron Fang
"""Pure 2D Shapely Boolean executor in depth-downward 2D UCS (x=depth down, y=lateral).

Internal Shapely coordinate convention:
  - axis 0 = y_lateral (um)
  - axis 1 = x_depth (um, positive downward into substrate; negative above Si surface)

Every deposit/epi/photo operation is strictly ADDITIVE (removed_area == 0).
Every etch/strip/cmp operation is strictly SUBTRACTIVE (added_area == 0).
Every etch operation computes the ACTUAL exposed lateral window [y_lo, y_hi]
(intersecting mask/photo openings with non-shadowed target surface) and measures
actual vertical depth & lateral undercut.
"""
from __future__ import annotations

import math
from typing import Any

import numpy as np
from shapely import set_precision
from shapely.affinity import scale, translate
from shapely.geometry import LineString, Polygon, box, mapping
from shapely.geometry.base import BaseGeometry
from shapely.ops import unary_union

from ..ir.ops import (
    EtchDimensionMeasurement,
    GeometryOp,
    MaskDef,
    StepExecutionResult,
    WindowMeasurement,
)
from .dsl import build_boolean_expr


EMPTY = Polygon()
GRID_PREC = 1e-6


def snap(g: BaseGeometry) -> BaseGeometry:
    if g.is_empty:
        return EMPTY
    out = set_precision(g, GRID_PREC)
    if not out.is_valid:
        out = out.buffer(0)
    polys = [p for p in iter_polygons(out) if p.area > 1e-10]
    if not polys:
        return EMPTY
    merged = unary_union(polys) if len(polys) > 1 else polys[0]
    # Mathematically exact collinear-vertex removal (0.0 geometric shift)
    simp = merged.simplify(0.0, preserve_topology=True)
    return simp if (not simp.is_empty and simp.is_valid) else merged


def iter_polygons(g: BaseGeometry) -> list[Polygon]:
    if g.is_empty:
        return []
    if g.geom_type == "Polygon":
        return [g]  # type: ignore[list-item]
    if hasattr(g, "geoms"):
        res: list[Polygon] = []
        for sub in g.geoms:
            res.extend(iter_polygons(sub))
        return res
    return []


def merge_intervals(intervals: list[tuple[float, float]], eps: float = 1e-6) -> list[tuple[float, float]]:
    clean = sorted((min(a, b), max(a, b)) for a, b in intervals if max(a, b) - min(a, b) > eps)
    if not clean:
        return []
    merged = [clean[0]]
    for a, b in clean[1:]:
        pa, pb = merged[-1]
        if a <= pb + eps:
            merged[-1] = (pa, max(pb, b))
        else:
            merged.append((a, b))
    return merged


def complement_intervals(intervals: list[tuple[float, float]], ylo: float, yhi: float) -> list[tuple[float, float]]:
    merged = merge_intervals([(max(ylo, a), min(yhi, b)) for a, b in intervals])
    res: list[tuple[float, float]] = []
    cur = ylo
    for a, b in merged:
        if a > cur + 1e-6:
            res.append((cur, a))
        cur = max(cur, b)
    if yhi > cur + 1e-6:
        res.append((cur, yhi))
    return res


def resolve_mask_open_intervals(
    mask_def: MaskDef,
    ylo: float,
    yhi: float,
    usage: str = "etch",
) -> list[tuple[float, float]]:
    """Return lateral intervals [y_lo, y_hi] that are OPEN (unmasked) in SProcess.

    TDR-verified Universal SProcess Mask Polarity Law:
      - `doe_window`: explicit DOE open windows -> positive = segments, negative = complement.
      - `photo` usage (`photo mask=M`): positive mask segments/left-right are CLEAR/OPEN
        (UV exposes and removes positive resist, leaving resist on the complement);
        `negative` inverts this (open = complement, resist = segments).
      - direct `etch`/`deposit` usage (`etch ... mask=M` or `deposit ... mask=M`):
        positive mask segments/left-right are OPAQUE/PROTECTED (open = complement);
        `negative` inverts this (open = segments).
    """
    clipped = merge_intervals([(max(ylo, a), min(yhi, b)) for a, b in mask_def.segments])
    if mask_def.syntax_form == "doe_window":
        return clipped if mask_def.polarity == "positive" else complement_intervals(clipped, ylo, yhi)
    if usage == "photo":
        return clipped if mask_def.polarity == "positive" else complement_intervals(clipped, ylo, yhi)
    # Direct mask= on etch / deposit
    return clipped if mask_def.polarity == "negative" else complement_intervals(clipped, ylo, yhi)


def estimate_thermal_oxide_um(
    temp_c: float | None,
    time_min: float | None,
    ambient: str,
    substrate: str,
    ramp_segments: list[dict[str, Any]] | None = None,
    wafer_orient: str = "100",
    x0_um: float = 0.001,
) -> float:
    """First-principles Deal-Grove + Massoud thin-oxide ODE integrator (zero TDR dependency).

    Uses Illinois/Grove (111)/(100) dry & wet rate constants (standard Deal-Grove + Massoud analytical parameters)
    plus the Massoud thin-oxide enhancement term for dry O2, integrated across all multi-segment
    temp_ramp entries with partial pressures P_O2 and P_H2O.
    """
    orient_factor = 1.0 if wafer_orient == "111" else (1.0 / 1.68)
    k_b = 8.617333e-5

    segs = list(ramp_segments or [])
    if not segs:
        if not temp_c or not time_min or time_min <= 0:
            return 0.05
        is_wet = ambient == "WET_O2"
        segs = [
            {
                "temp_c": float(temp_c),
                "t_final_c": float(temp_c),
                "time_min": float(time_min),
                "pressure_atm": 1.0,
                "o2_frac": 0.0 if is_wet else 1.0,
                "h2o_frac": 1.0 if is_wet else 0.0,
            }
        ]

    # Native initial oxide (~1 nm for bare Silicon; 0.5 nm for SiC)
    x = max(0.0005, x0_um)
    x_start = x
    sic_scale = 0.14 if substrate == "SiliconCarbide" else 1.0

    for seg in segs:
        t_tot = float(seg.get("time_min") or 0.0)
        if t_tot <= 0:
            continue
        t0 = float(seg.get("temp_c") or seg.get("t_final_c") or 900.0)
        t1 = float(seg.get("t_final_c") if seg.get("t_final_c") is not None else t0)
        p_atm = float(seg.get("pressure_atm") or 1.0)
        p_o2 = max(0.0, float(seg.get("o2_frac") or 0.0)) * p_atm
        p_h2o = max(0.0, float(seg.get("h2o_frac") or 0.0)) * p_atm
        if p_o2 == 0.0 and p_h2o == 0.0:
            continue

        n_sub = 40
        dt = t_tot / n_sub
        for k in range(n_sub):
            tk_c = t0 + (t1 - t0) * ((k + 0.5) / n_sub)
            t_k = tk_c + 273.15
            rate = 0.0
            if p_o2 > 0:
                b_dry = 2.144e-9 * math.exp(-1.427e4 / t_k) * 1e8 * 60.0 * p_o2
                ba_dry = 0.173 * math.exp(-2.320e4 / t_k) * 1e4 * 60.0 * orient_factor * (p_o2 ** 0.75)
                a_dry = b_dry / max(ba_dry, 1e-15)
                # Massoud thin-oxide enhancement (um/min, L2=7 nm)
                c_massoud = 4.5e6 * math.exp(-2.35 / (k_b * t_k)) * orient_factor * (p_o2 ** 0.75)
                rate += (b_dry / (2.0 * x + a_dry) + c_massoud * math.exp(-x / 0.007)) * sic_scale
            if p_h2o > 0:
                b_wet = 5.940e-10 * math.exp(-8.237e3 / t_k) * 1e8 * 60.0 * p_h2o
                ba_wet = 2.490 * math.exp(-2.320e4 / t_k) * 1e4 * 60.0 * orient_factor * p_h2o
                a_wet = b_wet / max(ba_wet, 1e-15)
                rate += (b_wet / (2.0 * x + a_wet)) * sic_scale
            x += rate * dt

    # Return newly grown oxide (include thin native oxide for bare wafer initial oxidation)
    grown = max(0.0005, x if x_start <= 0.0012 else (x - x_start))
    return float(min(grown, 2.0))


def to_ucs_geojson(geom: BaseGeometry) -> dict[str, Any]:
    """Convert internal (y_lateral, x_depth) Shapely geometry to coord.ucs GeoJSON [x_depth, y_lateral]."""
    if geom.is_empty:
        return {"type": "GeometryCollection", "geometries": []}

    def swap_coords(obj: Any) -> Any:
        if isinstance(obj, (list, tuple)):
            if len(obj) == 2 and isinstance(obj[0], (int, float)) and isinstance(obj[1], (int, float)):
                return [float(obj[1]), float(obj[0])]
            return [swap_coords(x) for x in obj]
        return obj

    m = dict(mapping(geom))
    if "coordinates" in m:
        m["coordinates"] = swap_coords(m["coordinates"])
    elif "geometries" in m:
        m["geometries"] = [
            {**g, "coordinates": swap_coords(g["coordinates"])} if "coordinates" in g else g
            for g in m["geometries"]
        ]
    return m


class BooleanProcessEngine:
    """Stateful 2D Boolean process simulator in coord.ucs (also aliased as ProcessCanvas)."""

    def __init__(self, oxide_thick_overrides: dict[str, float] | None = None) -> None:
        self.state: dict[str, BaseGeometry] = {}
        self.ylo: float = 0.0
        self.yhi: float = 1.0
        self.x_top_pad: float = -30.0
        self.x_bot_pad: float = 300.0
        self.oxide_thick_overrides = oxide_thick_overrides or {}
        self.history: list[StepExecutionResult] = []
        self.state_snapshots: dict[int, dict[str, BaseGeometry]] = {}
        self._flip_pivot_x: float | None = None

    def _domain_box(self) -> Polygon:
        cur_xmin = min((g.bounds[1] for g in self.state.values() if not g.is_empty), default=0.0)
        cur_xmax = max((g.bounds[3] for g in self.state.values() if not g.is_empty), default=60.0)
        return box(self.ylo, min(self.x_top_pad, cur_xmin - 20.0), self.yhi, max(self.x_bot_pad, cur_xmax + 20.0))

    def occupied(self) -> BaseGeometry:
        geoms = [g for g in self.state.values() if not g.is_empty]
        return snap(unary_union(geoms)) if geoms else EMPTY

    def mirror_periodic(self, g: BaseGeometry) -> BaseGeometry:
        """Reflect geometry across y=ylo and y=yhi so buffers respect symmetric vertical domain walls."""
        if g.is_empty:
            return EMPTY
        left_m = scale(g, xfact=-1.0, yfact=1.0, origin=(self.ylo, 0.0))
        right_m = scale(g, xfact=-1.0, yfact=1.0, origin=(self.yhi, 0.0))
        return unary_union([left_m, g, right_m])

    def _accessible_air(self, occ: BaseGeometry, dom: Polygon) -> BaseGeometry:
        """Return top-connected air while sealing sub-nanometer grid-snapping seams.

        Morphological opening of `void` by `eps_seam = 5e-6 um` (0.005 nm = 5x GRID_PREC,
        200x smaller than a 1 nm film) eliminates hairline snapping cracks along slanted
        material interfaces without disturbing any real physical gap or trench opening.
        """
        void = snap(dom.difference(occ))
        if void.is_empty:
            return EMPTY
        eps_seam = 5e-6
        top_x = dom.bounds[1]
        top_pad = box(self.ylo, top_x - 0.1, self.yhi, top_x + 1e-3)
        void_ext = self.mirror_periodic(unary_union([void, top_pad]))
        void_open = void_ext.buffer(-eps_seam, join_style=2).buffer(eps_seam, join_style=2)
        void_clean = snap(void_open.intersection(void))
        if void_clean.is_empty:
            void_clean = void
        return snap(unary_union([p for p in iter_polygons(void_clean) if p.bounds[1] <= top_x + 1e-3]))

    def top_air(self) -> BaseGeometry:
        dom = self._domain_box()
        occ = self.occupied()
        return self._accessible_air(occ, dom)

    def _sample_top_profile(
        self,
        geom: BaseGeometry,
        ys: np.ndarray,
    ) -> np.ndarray:
        """For each lateral coordinate y in ys, return minimum x (topmost surface) of geom, or np.nan."""
        if geom.is_empty:
            return np.full(len(ys), np.nan)
        xmin, xmax = geom.bounds[1] - 1.0, geom.bounds[3] + 1.0
        out = np.full(len(ys), np.nan)
        for i, y in enumerate(ys):
            ray = LineString([(float(y), xmin), (float(y), xmax)])
            hit = geom.intersection(ray)
            if not hit.is_empty:
                out[i] = hit.bounds[1]
        return out

    def _compute_exposed_intervals_and_top(
        self,
        target_mat: str,
        allowed_intervals: list[tuple[float, float]],
        n_samples: int = 321,
    ) -> tuple[list[tuple[float, float]], list[str], np.ndarray, np.ndarray, np.ndarray]:
        """Compute exact lateral intervals where target_mat is exposed (unshadowed from above)."""
        target = self.state.get(target_mat, EMPTY)
        if target.is_empty:
            return [], [], np.array([]), np.array([]), np.array([])

        dom = self._domain_box()
        top_x = dom.bounds[1]
        bot_x = dom.bounds[3]
        other_mats = {k: v for k, v in self.state.items() if k != target_mat and not v.is_empty}

        # Exact geometric shadow test: for each other material polygon, cast its shadow downward
        # to bot_x; any portion of target strictly below another material is shadowed!
        # More precisely, a point (y, x_top_target(y)) is blocked if ANY other material has a
        # point at the same y with x < x_top_target(y).
        # Build exact critical y-coordinates from all polygon vertices + allowed mask edges!
        crit_y: set[float] = {self.ylo, self.yhi}
        for a, b in allowed_intervals:
            crit_y.add(max(self.ylo, min(self.yhi, a)))
            crit_y.add(max(self.ylo, min(self.yhi, b)))
        for g in [target, *other_mats.values()]:
            for poly in iter_polygons(g):
                for pt in poly.exterior.coords:
                    y = float(pt[0])
                    if self.ylo <= y <= self.yhi:
                        crit_y.add(round(y, 6))
                for ring in poly.interiors:
                    for pt in ring.coords:
                        y = float(pt[0])
                        if self.ylo <= y <= self.yhi:
                            crit_y.add(round(y, 6))

        sorted_cy = sorted(crit_y)
        # Coalesce dense curved-arc micro-slabs (< 1 nm) only when vertex count is large
        if len(sorted_cy) > 400:
            mandatory = {self.ylo, self.yhi}
            for a, b in allowed_intervals:
                mandatory.add(max(self.ylo, min(self.yhi, a)))
                mandatory.add(max(self.ylo, min(self.yhi, b)))
            filtered_cy = [sorted_cy[0]]
            for yv in sorted_cy[1:]:
                if yv in mandatory or (yv - filtered_cy[-1]) >= 1e-3:
                    filtered_cy.append(yv)
            sorted_cy = filtered_cy
        # Test exact midpoints of every elementary slab [y_k, y_{k+1}] -> ZERO boundary quantization!
        blocking_set: set[str] = set()
        raw_exp_intervals: list[tuple[float, float]] = []
        slab_pairs: list[tuple[float, float, float]] = []
        for k in range(len(sorted_cy) - 1):
            ya, yb = sorted_cy[k], sorted_cy[k + 1]
            if yb - ya < 1e-6:
                continue
            ym = 0.5 * (ya + yb)
            if not any(a - 1e-7 <= ym <= b + 1e-7 for a, b in allowed_intervals):
                continue
            slab_pairs.append((ya, yb, ym))

        if slab_pairs:
            import shapely as _shp
            slab_rays = _shp.linestrings([[(ym, top_x), (ym, bot_x)] for _, _, ym in slab_pairs])
            slab_hits = _shp.intersection(target, slab_rays)
            for (ya, yb, ym), thit in zip(slab_pairs, slab_hits):
                if thit.is_empty:
                    continue
                tx_top = thit.bounds[1]
                ray_above = LineString([(ym, top_x), (ym, tx_top - 1e-5)])
                blocked = False
                for omat, ogeom in other_mats.items():
                    if not ogeom.intersection(ray_above).is_empty:
                        blocked = True
                        blocking_set.add(omat)
                if not blocked:
                    raw_exp_intervals.append((ya, yb))

        exp_intervals = merge_intervals(raw_exp_intervals)

        # Build dense profile array inside exact exposed intervals + critical polygon vertices
        ys_list: list[float] = []
        eps_corner = min(1e-5, 0.001 * max(self.yhi - self.ylo, 1e-5))
        for a, b in exp_intervals:
            n_loc = max(5, int(math.ceil((b - a) / max((self.yhi - self.ylo) / n_samples, 1e-3))))
            pts = np.linspace(a + eps_corner, b - eps_corner, n_loc) if (b - a) > 2 * eps_corner else np.array([0.5 * (a + b)])
            ys_list.extend([a, *pts.tolist(), b])
            # Add exact polygon vertex corners (and +/- eps neighbors) to capture sharp step edges
            for cy in sorted_cy:
                if a + eps_corner < cy < b - eps_corner:
                    ys_list.extend([cy - eps_corner, cy, cy + eps_corner])
        if not ys_list:
            return exp_intervals, sorted(blocking_set), np.array([]), np.array([]), np.array([])

        # Keep segment breaks explicit by sampling on a combined grid with exposed flags
        ys = np.unique(np.concatenate([np.linspace(self.ylo, self.yhi, n_samples), np.array(ys_list)]))
        t_top = np.full(len(ys), np.nan)
        exposed = np.zeros(len(ys), dtype=bool)
        probe_idx: list[int] = []
        probe_coords: list[list[tuple[float, float]]] = []
        for i, y in enumerate(ys):
            in_exp = any(a - 1e-7 <= y <= b + 1e-7 for a, b in exp_intervals)
            if not in_exp:
                continue
            y_probe = float(y)
            for a, b in exp_intervals:
                if abs(y_probe - a) < 1e-6:
                    y_probe = a + min(1e-5, 0.1 * (b - a))
                elif abs(y_probe - b) < 1e-6:
                    y_probe = b - min(1e-5, 0.1 * (b - a))
            probe_idx.append(i)
            probe_coords.append([(y_probe, top_x), (y_probe, bot_x)])
        if probe_coords:
            import shapely as _shp
            probe_rays = _shp.linestrings(probe_coords)
            probe_hits = _shp.intersection(target, probe_rays)
            for i, hit in zip(probe_idx, probe_hits):
                if not hit.is_empty:
                    t_top[i] = hit.bounds[1]
                    exposed[i] = True

        return exp_intervals, sorted(blocking_set), ys, t_top, exposed

    def _window_box(self, intervals: list[tuple[float, float]], xlo: float, xhi: float) -> BaseGeometry:
        if not intervals:
            return EMPTY
        return unary_union([box(a, xlo, b, xhi) for a, b in intervals])

    def _downward_shadow(self, blockers: BaseGeometry) -> BaseGeometry:
        """Exact continuous downward vertical (+x) shadow of all blocker polygons.

        Projects every non-vertical exterior edge of every blocker polygon downward to x_bot,
        forming the mathematically exact region shadowed from ballistic vertical ions above.
        """
        if blockers.is_empty:
            return EMPTY
        x_bot = self._domain_box().bounds[3]
        traps: list[BaseGeometry] = [blockers]
        for poly in iter_polygons(blockers):
            coords = list(poly.exterior.coords)
            for idx_c in range(len(coords) - 1):
                y1, x1 = float(coords[idx_c][0]), float(coords[idx_c][1])
                y2, x2 = float(coords[idx_c + 1][0]), float(coords[idx_c + 1][1])
                if abs(y2 - y1) <= 1e-8:
                    continue
                if y1 > y2:
                    y1, x1, y2, x2 = y2, x2, y1, x1
                traps.append(Polygon([(y1, x1), (y2, x2), (y2, x_bot), (y1, x_bot)]))
        return snap(unary_union(traps))

    def _isotropic_erode(
        self,
        target: BaseGeometry,
        thickness_um: float,
        static_blockers: BaseGeometry,
        dom: Polygon,
    ) -> BaseGeometry:
        """Erode `target` isotropically by `thickness_um` strictly from its exposed top-air boundary.

        Buffering `acc_air` directly punches through any hardmask thinner than `dt` (e.g., 30 nm
        Oxide under a 150 nm isotropic Si etch). Instead, intersect `target.boundary` with a
        sub-angstrom (2e-5 um) tolerance around `acc_air` so protected regions underneath thin
        hardmasks are never attacked from above, while lateral undercut advances smoothly beneath
        mask openings.
        """
        if target.is_empty or thickness_um <= 0.0:
            return target
        n_sub = max(1, min(40, int(math.ceil(thickness_um / 0.025))))
        dt = thickness_um / n_sub
        eps_contact = 2e-5  # 0.02 nm: 20x snap grid, 50x thinner than a 1 nm film
        cur_target = target
        for _ in range(n_sub):
            if cur_target.is_empty:
                break
            tmp_occ = unary_union([g for g in (static_blockers, cur_target) if not g.is_empty])
            acc_air = self._accessible_air(tmp_occ, dom)
            if acc_air.is_empty:
                break
            air_probe = self.mirror_periodic(acc_air).buffer(eps_contact, resolution=4)
            exposed_front = cur_target.boundary.intersection(air_probe)
            if exposed_front.is_empty:
                break
            raw_erode = self.mirror_periodic(exposed_front).buffer(dt, resolution=16)
            if not static_blockers.is_empty:
                free_erode = snap(raw_erode.difference(static_blockers))
                erode_polys = [p for p in iter_polygons(free_erode) if p.distance(exposed_front) <= eps_contact * 5.0]
                erode = snap(unary_union(erode_polys)) if erode_polys else EMPTY
            else:
                erode = raw_erode
            if erode.is_empty:
                break
            cur_target = snap(cur_target.difference(erode))
        return cur_target

    def _vertical_sweep_polygon(
        self,
        ys: np.ndarray,
        x_top: np.ndarray,
        exposed: np.ndarray,
        depth: float,
        slope_dy_per_dx: float = 0.0,
        asym_dir_y: float = 0.0,
        blockers: BaseGeometry = EMPTY,
    ) -> BaseGeometry:
        """Build downward directional/trapezoidal etch envelope from exposed top segments.

        Respects buried non-target barriers via exact continuous downward shadow subtraction:
        `cut = VerticalSweepDown(exposed_top, depth) \\ DownwardShadow(blockers)`, so buried
        layers under intervening Oxide/Poly/SiC overhangs are 100% protected without discrete
        ray-clamp corner slivers.
        """
        dom = self._domain_box()
        top_x = dom.bounds[1]
        edge_tol = min(1e-4, 0.005 * max(self.yhi - self.ylo, 1e-6))
        pieces: list[BaseGeometry] = []

        # Group contiguous exposed indices
        n = len(ys)
        i = 0
        while i < n:
            if not exposed[i]:
                i += 1
                continue
            j = i
            while j + 1 < n and exposed[j + 1]:
                j += 1
            # Extend endpoints to exact boundary only when genuinely touching domain wall
            y_left = float(ys[i])
            y_right = float(ys[j])
            x_left = float(x_top[i])
            x_right = float(x_top[j])
            if y_left - self.ylo < edge_tol:
                y_left = self.ylo
            if self.yhi - y_right < edge_tol:
                y_right = self.yhi

            if abs(slope_dy_per_dx) < 1e-9:
                pts_bot = [(float(ys[k]), float(x_top[k]) + depth) for k in range(i, j + 1)]
                pts = (
                    [(y_left, top_x), (y_right, top_x), (y_right, x_right + depth)]
                    + list(reversed(pts_bot))
                    + [(y_left, x_left + depth)]
                )
                pieces.append(snap(Polygon(pts)))
            else:
                # Trapezoidal or directional angled trench sweep
                # Note: domain boundary walls (y=ylo or y=yhi) are symmetry axes -> stay vertical!
                taper = depth * slope_dy_per_dx
                if asym_dir_y != 0.0:
                    # Directional vector {vx, vy}: shift bottom laterally along sign(vy), clamping symmetry wall
                    # In SProcess UCS, direction={+vx, -1.0, 0} tilts inward on the right wall of a left-symmetry trench
                    y_bot_left = y_left if abs(y_left - self.ylo) < 1e-5 else min(y_right - 1e-4, y_left + taper)
                    y_bot_right = y_right if abs(y_right - self.yhi) < 1e-5 else max(y_left + 1e-4, y_right - taper)
                else:
                    y_bot_left = y_left if abs(y_left - self.ylo) < 1e-5 else y_left + taper
                    y_bot_right = y_right if abs(y_right - self.yhi) < 1e-5 else y_right - taper
                if y_bot_left >= y_bot_right:
                    # V-groove closure before reaching full depth
                    mid_y = 0.5 * (y_left + y_right)
                    max_d = (y_right - y_left) / (2.0 * slope_dy_per_dx) if (abs(y_left - self.ylo) > 1e-5 and abs(y_right - self.yhi) > 1e-5) else (y_right - y_left) / slope_dy_per_dx
                    x_tip = 0.5 * (x_left + x_right) + max_d
                    pts = [(y_left, top_x), (y_right, top_x), (y_right, x_right), (mid_y, x_tip), (y_left, x_left)]
                else:
                    x_bot_avg = float(np.median(x_top[i : j + 1])) + depth
                    pts = [
                        (y_left, top_x),
                        (y_right, top_x),
                        (y_right, x_right),
                        (y_bot_right, x_bot_avg),
                        (y_bot_left, x_bot_avg),
                        (y_left, x_left),
                    ]
                pieces.append(snap(Polygon(pts)))
            i = j + 1

        raw_sweep = snap(unary_union(pieces)) if pieces else EMPTY
        if not raw_sweep.is_empty and not blockers.is_empty:
            return snap(raw_sweep.difference(self._downward_shadow(blockers)))
        return raw_sweep

    def _resolve_dynamic_coord(self, params: dict[str, Any], default_fallback: float) -> float:
        """Resolve static coord_um OR dynamic [interface y=... mat1 mat2] expression against live 2D state."""
        if params.get("coord_um") is not None:
            return float(params["coord_um"])
        expr = params.get("coord_expr")
        ifaces = params.get("iface_queries") or {}
        if expr and ifaces:
            import re as _re
            s = str(expr)
            for vn, spec in ifaces.items():
                snap_idx = spec.get("after_step_index")
                state_src = self.state_snapshots.get(int(snap_idx), self.state) if snap_idx is not None else self.state
                x_hit = self._query_interface_x(
                    float(spec.get("y_um", 0.0)),
                    str(spec.get("mat1", "Silicon")),
                    str(spec.get("mat2", "Gas")),
                    int(spec.get("idx", 0)),
                    state_map=state_src,
                )
                s = _re.sub(rf'\$\{{{vn}\}}|\${vn}\b', f"({x_hit:.12g})", s)
            try:
                val = eval(s, {"__builtins__": {}}, {"abs": abs, "min": min, "max": max})
                if isinstance(val, (int, float)):
                    return float(val)
            except Exception:
                pass
        return float(default_fallback)

    def _query_interface_x(
        self,
        y_um: float,
        mat1: str,
        mat2: str,
        idx: int = 0,
        state_map: dict[str, BaseGeometry] | None = None,
    ) -> float:
        """Query exact x-coordinate of interface between mat1 and mat2 (or Gas) at lateral y=y_um."""
        st = state_map if state_map is not None else self.state
        y_q = max(self.ylo + 1e-5, min(self.yhi - 1e-5, y_um))
        dom = self._domain_box()
        probe = box(y_q - 1e-4, dom.bounds[1], y_q + 1e-4, dom.bounds[3])
        g1 = st.get(mat1, EMPTY)
        if g1.is_empty:
            for k, v in st.items():
                if not v.is_empty and (mat1.lower() in k.lower() or k.lower() in mat1.lower()):
                    g1 = v
                    break
        if g1.is_empty:
            occ = self.occupied()
            return float(occ.bounds[1]) if not occ.is_empty else 0.0
        inter1 = g1.intersection(probe)
        if inter1.is_empty:
            return float(g1.bounds[1])
        xs: list[float] = []
        if mat2.lower() in ("gas", "air", "ambient"):
            xs.append(float(inter1.bounds[1]))
            xs.append(float(inter1.bounds[3]))
        else:
            g2 = st.get(mat2, EMPTY)
            if g2.is_empty:
                for k, v in st.items():
                    if not v.is_empty and (mat2.lower() in k.lower() or k.lower() in mat2.lower()):
                        g2 = v
                        break
            inter2 = g2.intersection(probe) if not g2.is_empty else EMPTY
            if not inter2.is_empty:
                cand = sorted({round(inter1.bounds[1], 6), round(inter1.bounds[3], 6), round(inter2.bounds[1], 6), round(inter2.bounds[3], 6)})
                shared = [c for c in cand if abs(c - inter1.bounds[1]) < 5e-3 or abs(c - inter1.bounds[3]) < 5e-3]
                shared = [c for c in shared if abs(c - inter2.bounds[1]) < 5e-3 or abs(c - inter2.bounds[3]) < 5e-3]
                xs.extend(shared or [float(inter1.bounds[1])])
            else:
                xs.append(float(inter1.bounds[1]))
        xs = sorted(set(xs))
        return xs[min(idx, len(xs) - 1)] if xs else 0.0

    def execute_op(self, op: GeometryOp) -> StepExecutionResult:
        before = {k: v for k, v in self.state.items() if not v.is_empty}
        dom = self._domain_box()
        warnings: list[str] = []
        extra_dsl: dict[str, Any] = {}

        # Default window measurement
        window = WindowMeasurement(
            declared_mask_name=op.mask_name,
            declared_mask_polarity=op.mask_def.polarity if op.mask_def else None,
        )
        dims = EtchDimensionMeasurement(
            requested_thickness_um=op.params.get("thickness_um"),
            requested_coord_um=op.params.get("coord_um"),
            requested_angle_deg=op.params.get("angle_deg"),
        )

        # Record target material top before step
        if op.material and op.material in before:
            dims.x_before_top_um = float(before[op.material].bounds[1])

        # ------------------------------------------------------------------
        # 1. INIT (single substrate or multi-region SOI/BOX stack)
        # ------------------------------------------------------------------
        if op.op_kind == "init":
            self.ylo = float(op.params["ylo_um"])
            self.yhi = float(op.params["yhi_um"])
            init_regs = op.params.get("init_regions")
            if init_regs:
                self.state = {}
                for r in init_regs:
                    rmat = r["material"]
                    rb = snap(box(float(r["ylo_um"]), float(r["xlo_um"]), float(r["yhi_um"]), float(r["xhi_um"])))
                    self.state[rmat] = snap(self.state.get(rmat, EMPTY).union(rb))
            else:
                xlo = float(op.params["xlo_um"])
                xhi = float(op.params["xhi_um"])
                mat = op.material or "Silicon"
                self.state = {mat: snap(box(self.ylo, xlo, self.yhi, xhi))}

        # ------------------------------------------------------------------
        # 2. EPI GROWTH (STRICTLY ADD — grows upward ONLY on exposed semiconductor seeds;
        #    handles homoepitaxy Silicon->Silicon, heteroepitaxy AlN->AlGaN->GaN,
        #    and selective window regrowth like p-GaN inside a Nitride gate opening!)
        # ------------------------------------------------------------------
        elif op.op_kind == "epi":
            mat = op.material or "Silicon"
            t = float(op.params["thickness_um"])
            semi_set = {
                "Silicon",
                "SiliconCarbide",
                "SiliconGermanium",
                "GaN",
                "AlGaN",
                "AlN",
                "InGaN",
                "GaAs",
                "InP",
                "Germanium",
                "PolySilicon",
                mat,
            }
            seed_mats = [k for k, v in self.state.items() if k in semi_set and not v.is_empty]
            if seed_mats and t > 0:
                saved = {k: self.state[k] for k in seed_mats}
                seed_u = snap(unary_union(list(saved.values())))
                for k in seed_mats:
                    del self.state[k]
                self.state["__EPI_SEED__"] = seed_u
                exp_iv, blockers, ys, t_top, exp_flags = self._compute_exposed_intervals_and_top(
                    "__EPI_SEED__", [(self.ylo, self.yhi)]
                )
                del self.state["__EPI_SEED__"]
                self.state.update(saved)

                window.actual_exposed_intervals_um = exp_iv
                window.actual_total_window_width_um = sum(b - a for a, b in exp_iv)
                window.hardmask_blocking_materials = blockers

                edge_tol = min(1e-4, 0.005 * max(self.yhi - self.ylo, 1e-6))
                other_solids = unary_union([v for k, v in self.state.items() if k != mat and not v.is_empty]) if any(k != mat for k in self.state) else EMPTY
                pieces: list[BaseGeometry] = []
                n_ys = len(ys)
                idx_y = 0
                while idx_y < n_ys:
                    if not exp_flags[idx_y]:
                        idx_y += 1
                        continue
                    j_y = idx_y
                    while j_y + 1 < n_ys and exp_flags[j_y + 1]:
                        j_y += 1
                    yl = self.ylo if (float(ys[idx_y]) - self.ylo) < edge_tol else float(ys[idx_y])
                    yr = self.yhi if (self.yhi - float(ys[j_y])) < edge_tol else float(ys[j_y])
                    # Slightly overlap downward into seed before subtracting other_solids so homoepitaxy
                    # never leaves a 1e-6 precision seam along the epi/substrate interface!
                    seam_pad = 1e-4 if mat in saved else 0.0
                    pts_top = [(yl if k == idx_y else (yr if k == j_y else float(ys[k])), float(t_top[k]) - t) for k in range(idx_y, j_y + 1)]
                    pts_bot = [(yl if k == idx_y else (yr if k == j_y else float(ys[k])), float(t_top[k]) + seam_pad) for k in range(j_y, idx_y - 1, -1)]
                    pieces.append(snap(Polygon(pts_top + pts_bot)))
                    idx_y = j_y + 1
                if pieces:
                    grown_raw = unary_union(pieces)
                    if not other_solids.is_empty:
                        grown_raw = grown_raw.difference(other_solids)
                    cur_mat = self.state.get(mat, EMPTY)
                    self.state[mat] = snap(cur_mat.union(grown_raw))

        # ------------------------------------------------------------------
        # 3. PHOTO (STRICTLY ADD planar spin-coated Photoresist on protected regions)
        # ------------------------------------------------------------------
        elif op.op_kind == "photo":
            t = float(op.params.get("thickness_um") or 1.0)
            if op.mask_def is not None:
                open_iv = resolve_mask_open_intervals(op.mask_def, self.ylo, self.yhi, usage="photo")
            else:
                open_iv = []
            prot_iv = complement_intervals(open_iv, self.ylo, self.yhi)
            window.mask_open_intervals_um = open_iv
            window.actual_exposed_intervals_um = open_iv
            window.actual_total_window_width_um = sum(b - a for a, b in open_iv)
            extra_dsl["protected_intervals_um"] = prot_iv

            # TDR-verified SProcess spin-on planarization rule:
            # Photoresist top is a flat plane at x = global_x_min - thickness_um over protected intervals!
            occ = self.occupied()
            if prot_iv and not occ.is_empty:
                x_pr_top = float(occ.bounds[1]) - t
                pr_box = self._window_box(prot_iv, x_pr_top, dom.bounds[3])
                pr_add = snap(pr_box.intersection(self.top_air()))
                self.state["Photoresist"] = snap(self.state.get("Photoresist", EMPTY).union(pr_add))

        # ------------------------------------------------------------------
        # 4. DEPOSIT (STRICTLY ADD; supports fill, anisotropic, isotropic, selective, directional, crystal)
        # ------------------------------------------------------------------
        elif op.op_kind == "deposit":
            mat = op.material or "Oxide"
            air = self.top_air()
            occ = self.occupied()
            sel_mats: list[str] = op.params.get("selective_materials") or []
            if op.mode == "fill":
                fallback_x = (float(occ.bounds[1]) - 0.1) if not occ.is_empty else -0.1
                coord = self._resolve_dynamic_coord(op.params, default_fallback=fallback_x)
                op.params["resolved_coord_um"] = coord
                if op.mask_def is not None:
                    allowed = resolve_mask_open_intervals(op.mask_def, self.ylo, self.yhi, usage="deposit")
                    window.mask_open_intervals_um = allowed
                    window.actual_exposed_intervals_um = allowed
                    window.actual_total_window_width_um = sum(b - a for a, b in allowed)
                    env_box = self._window_box(allowed, coord, dom.bounds[3])
                else:
                    env_box = box(self.ylo, coord, self.yhi, dom.bounds[3])
                added = snap(env_box.intersection(air))
                self.state[mat] = snap(self.state.get(mat, EMPTY).union(added))
            elif sel_mats:
                # Selective deposit / crystal epitaxy: grow ONLY from exposed surfaces of listed materials!
                t = float(op.params.get("thickness_um") or 0.0)
                if t > 0:
                    seeds = [self.state[sm] for sm in sel_mats if sm in self.state and not self.state[sm].is_empty]
                    if seeds:
                        seed_u = unary_union(seeds)
                        if op.mode == "anisotropic":
                            # Selective anisotropic deposit: vertical upward sweep ONLY above exposed seed top!
                            saved_s = {sm: self.state[sm] for sm in sel_mats if sm in self.state}
                            for sm in saved_s:
                                del self.state[sm]
                            self.state["__SEL_ANISO__"] = snap(seed_u)
                            exp_iv, _, ys, t_top, exp_flags = self._compute_exposed_intervals_and_top(
                                "__SEL_ANISO__", [(self.ylo, self.yhi)]
                            )
                            del self.state["__SEL_ANISO__"]
                            self.state.update(saved_s)
                            window.actual_exposed_intervals_um = exp_iv
                            window.actual_total_window_width_um = sum(b - a for a, b in exp_iv)
                            pieces = []
                            bot_x = dom.bounds[3]
                            for a, b in exp_iv:
                                m = (ys >= a - 1e-6) & (ys <= b + 1e-6) & exp_flags & (~np.isnan(t_top))
                                if np.any(m):
                                    sy, sx = ys[m], t_top[m]
                                    pts = (
                                        [(a, float(sx[0]) - t)]
                                        + [(float(y), float(x) - t) for y, x in zip(sy, sx)]
                                        + [(b, float(sx[-1]) - t), (b, bot_x), (a, bot_x)]
                                    )
                                    pieces.append(snap(Polygon(pts)))
                            if pieces:
                                added = snap(unary_union(pieces).intersection(air))
                                self.state[mat] = snap(self.state.get(mat, EMPTY).union(added))
                        else:
                            grown = self.mirror_periodic(seed_u).buffer(t, resolution=24)
                            added = snap(grown.intersection(air))
                            self.state[mat] = snap(self.state.get(mat, EMPTY).union(added))
            elif op.mode == "directional":
                t = float(op.params.get("thickness_um") or 0.0)
                dvec = op.params.get("direction") or [1.0, 0.0, 0.0]
                if t > 0:
                    vx, vy = float(dvec[0]), float(dvec[1]) if len(dvec) >= 2 else 0.0
                    norm = math.hypot(vx, vy) or 1.0
                    # Deposit sweeps OPPOSITE to incoming beam direction into top_air
                    dx = -t * abs(vx) / norm
                    dy = -t * (vy / norm)
                    steps = max(2, int(math.ceil(t / 0.01)))
                    swept = unary_union(
                        [translate(occ, xoff=dy * (k / steps), yoff=dx * (k / steps)) for k in range(1, steps + 1)]
                    )
                    added = snap(swept.intersection(air))
                    self.state[mat] = snap(self.state.get(mat, EMPTY).union(added))
            elif op.mode == "anisotropic":
                t = float(op.params.get("thickness_um") or 0.0)
                if op.mask_def is not None:
                    allowed = resolve_mask_open_intervals(op.mask_def, self.ylo, self.yhi, usage="deposit")
                else:
                    allowed = [(self.ylo, self.yhi)]
                window.mask_open_intervals_um = allowed
                window.actual_exposed_intervals_um = allowed
                window.actual_total_window_width_um = sum(b - a for a, b in allowed)
                eps_c = min(1e-5, 0.001 * max(self.yhi - self.ylo, 1e-5))
                extra_y: list[float] = []
                for poly in iter_polygons(occ):
                    coords = list(poly.exterior.coords)
                    for ic in range(len(coords) - 1):
                        y1, x1 = float(coords[ic][0]), float(coords[ic][1])
                        y2, x2 = float(coords[ic + 1][0]), float(coords[ic + 1][1])
                        # Only densify around steep/vertical step edges (keeps curved isotropic arcs fast!)
                        if abs(x2 - x1) > 0.005 and abs(y2 - y1) < 0.05:
                            for cy in (y1, y2):
                                if self.ylo + eps_c < cy < self.yhi - eps_c:
                                    extra_y.extend([cy - eps_c, cy, cy + eps_c])
                ys = np.unique(np.concatenate([np.linspace(self.ylo, self.yhi, 241), np.array(extra_y)])) if extra_y else np.linspace(self.ylo, self.yhi, 241)
                occ_top = self._sample_top_profile(occ, ys)
                pieces = []
                bot_x = dom.bounds[3]
                for a, b in allowed:
                    m = (ys >= a - 1e-6) & (ys <= b + 1e-6) & (~np.isnan(occ_top))
                    if np.any(m):
                        sy, sx = ys[m], occ_top[m]
                        pts = (
                            [(a, float(sx[0]) - t)]
                            + [(float(y), float(x) - t) for y, x in zip(sy, sx)]
                            + [(b, float(sx[-1]) - t), (b, bot_x), (a, bot_x)]
                        )
                        pieces.append(snap(Polygon(pts)))
                if pieces:
                    added = snap(unary_union(pieces).intersection(air))
                    self.state[mat] = snap(self.state.get(mat, EMPTY).union(added))
            else:
                # Isotropic conformal deposit (with mirror symmetry at domain walls)
                t = float(op.params.get("thickness_um") or 0.0)
                if t > 0:
                    grown = self.mirror_periodic(occ).buffer(t, resolution=24)
                    added = snap(grown.intersection(air))
                    self.state[mat] = snap(self.state.get(mat, EMPTY).union(added))
            if mat in self.state and not self.state[mat].is_empty:
                other_solids = [v for k, v in self.state.items() if k != mat and not v.is_empty]
                if other_solids:
                    self.state[mat] = snap(self.state[mat].difference(unary_union(other_solids)))

        # ------------------------------------------------------------------
        # 5. STRIP (STRICTLY SUBTRACT components of target material exposed to top air)
        #    TDR-verified on TrenchGateIGBT_2d step 16: after `transform flip`,
        #    `strip oxide` removes ONLY the backside oxide touching top gas and
        #    preserves buried/opposite-side frontside gate oxide!
        # ------------------------------------------------------------------
        elif op.op_kind == "strip":
            mat = op.material or "Photoresist"
            cur = self.state.get(mat, EMPTY)
            if not cur.is_empty:
                air = self.top_air()
                kept_polys = [p for p in iter_polygons(cur) if p.distance(air) > 1e-4]
                self.state[mat] = snap(unary_union(kept_polys)) if kept_polys else EMPTY

        # ------------------------------------------------------------------
        # 6. ETCH (STRICTLY SUBTRACT target material(s); supports polygon, cmp, iso, aniso, trap, dir)
        # ------------------------------------------------------------------
        elif op.op_kind == "etch":
            target_mats: list[str] = op.params.get("materials") or ([op.material] if op.material else ["Silicon"])
            mat = target_mats[0]
            if op.mode == "polygon":
                pts_xy = op.params.get("polygon_xy") or []
                if len(pts_xy) >= 3:
                    # Input pairs are UCS (x_depth, y_lateral) -> internal (y_lateral, x_depth)
                    cut_poly = snap(Polygon([(float(p[1]), float(p[0])) for p in pts_xy]))
                    if not cut_poly.is_empty:
                        wb = cut_poly.bounds
                        window.actual_exposed_intervals_um = [(max(self.ylo, wb[0]), min(self.yhi, wb[2]))]
                        window.actual_total_window_width_um = sum(b - a for a, b in window.actual_exposed_intervals_um)
                        for tm in target_mats:
                            if tm in self.state and not self.state[tm].is_empty:
                                self.state[tm] = snap(self.state[tm].difference(cut_poly))
            else:
                # Build combined target union if multi-material etch (e.g. "Nitride GaN AlGaN" or "ALL"/"all")
                if len(target_mats) == 1 and str(target_mats[0]).upper() == "ALL":
                    present_mats = [k for k, v in self.state.items() if not v.is_empty]
                else:
                    present_mats = [tm for tm in target_mats if tm in self.state and not self.state[tm].is_empty]
                if present_mats:
                    if op.mode == "cmp":
                        fallback_x = float(self.occupied().bounds[1]) if not self.occupied().is_empty else 0.0
                        coord = self._resolve_dynamic_coord(op.params, default_fallback=fallback_x)
                        op.params["resolved_coord_um"] = coord
                        cut = box(self.ylo, dom.bounds[1], self.yhi, coord)
                        window.mask_open_intervals_um = [(self.ylo, self.yhi)]
                        window.actual_exposed_intervals_um = [(self.ylo, self.yhi)]
                        window.actual_total_window_width_um = self.yhi - self.ylo
                        for tm in present_mats:
                            self.state[tm] = snap(self.state[tm].difference(cut))
                    else:
                        t = float(op.params.get("thickness_um") or 0.0)
                        if op.mask_def is not None:
                            allowed = resolve_mask_open_intervals(op.mask_def, self.ylo, self.yhi, usage="etch")
                        else:
                            allowed = [(self.ylo, self.yhi)]
                        window.mask_open_intervals_um = allowed

                        # Temporarily treat union of all etched materials as single target for window exposure
                        if len(present_mats) == 1:
                            target = self.state[present_mats[0]]
                            exp_iv, blockers, ys, t_top, exp_flags = self._compute_exposed_intervals_and_top(present_mats[0], allowed)
                        else:
                            saved = {tm: self.state[tm] for tm in present_mats}
                            target = snap(unary_union(list(saved.values())))
                            for tm in present_mats:
                                del self.state[tm]
                            self.state["__MULTI_TARGET__"] = target
                            exp_iv, blockers, ys, t_top, exp_flags = self._compute_exposed_intervals_and_top("__MULTI_TARGET__", allowed)
                            del self.state["__MULTI_TARGET__"]
                            self.state.update(saved)

                        window.hardmask_blocking_materials = blockers
                        window.actual_exposed_intervals_um = exp_iv
                        window.actual_total_window_width_um = sum(b - a for a, b in exp_iv)

                        if op.mode == "isotropic" and t > 0:
                            prot_iv = complement_intervals(allowed, self.ylo, self.yhi) if op.mask_def is not None else []
                            virtual_mask = EMPTY
                            if prot_iv:
                                mask_caps = []
                                for pa, pb in prot_iv:
                                    sub_t = target.intersection(box(pa, dom.bounds[1], pb, dom.bounds[3]))
                                    if not sub_t.is_empty:
                                        x_cap = float(sub_t.bounds[1])
                                        # Full-height impenetrable mask column above x_cap so buffer(dt)
                                        # never punches through the top while still allowing lateral undercut below!
                                        mask_caps.append(box(pa, dom.bounds[1], pb, x_cap))
                                if mask_caps:
                                    virtual_mask = snap(unary_union(mask_caps))

                            other_solids = [v for k, v in self.state.items() if k not in present_mats and not v.is_empty]
                            if not virtual_mask.is_empty:
                                other_solids.append(virtual_mask)
                            static_blockers = unary_union(other_solids) if other_solids else EMPTY
                            cur_target = self._isotropic_erode(target, t, static_blockers, dom)
                            cut_total = snap(target.difference(cur_target))
                            if not cut_total.is_empty and not window.actual_exposed_intervals_um:
                                cb = cut_total.bounds
                                window.actual_exposed_intervals_um = [(max(self.ylo, float(cb[0])), min(self.yhi, float(cb[2])))]
                                window.actual_total_window_width_um = sum(b - a for a, b in window.actual_exposed_intervals_um)
                            for tm in present_mats:
                                self.state[tm] = snap(self.state[tm].difference(cut_total))
                        elif op.mode in ("trapezoidal", "directional") and t > 0:
                            angle_deg = float(op.params.get("angle_deg") or 90.0)
                            angle_rad = math.radians(max(5.0, min(90.0, angle_deg)))
                            slope_dy_dx = 1.0 / math.tan(angle_rad) if angle_deg < 89.999 else 0.0
                            direction = op.params.get("direction")
                            asym_y = float(direction[1]) if (direction and len(direction) >= 2) else 0.0
                            other_solids = [v for k, v in self.state.items() if k not in present_mats and not v.is_empty]
                            barrier_union = unary_union(other_solids) if other_solids else EMPTY
                            cut = self._vertical_sweep_polygon(
                                ys, t_top, exp_flags, t, slope_dy_per_dx=slope_dy_dx, asym_dir_y=asym_y, blockers=barrier_union
                            )
                            for tm in present_mats:
                                self.state[tm] = snap(self.state[tm].difference(cut))
                        elif t > 0:
                            other_solids = [v for k, v in self.state.items() if k not in present_mats and not v.is_empty]
                            barrier_union = unary_union(other_solids) if other_solids else EMPTY
                            cut = self._vertical_sweep_polygon(
                                ys, t_top, exp_flags, t, slope_dy_per_dx=0.0, blockers=barrier_union
                            )
                            for tm in present_mats:
                                self.state[tm] = snap(self.state[tm].difference(cut))
                            # Apply isotropic.overetch (dimensionless fraction of anisotropic thickness per SProcess manual)
                            iso_frac = op.params.get("isotropic_overetch_frac")
                            iso_oe = (
                                float(iso_frac) * t
                                if iso_frac is not None
                                else float(op.params.get("isotropic_overetch_um") or 0.0)
                            )
                            if iso_oe > 0:
                                cur_t = snap(unary_union([self.state[tm] for tm in present_mats if tm in self.state and not self.state[tm].is_empty]))
                                if not cur_t.is_empty:
                                    eroded_t = self._isotropic_erode(cur_t, iso_oe, barrier_union, dom)
                                    oe_cut = snap(cur_t.difference(eroded_t))
                                    for tm in present_mats:
                                        if tm in self.state and not self.state[tm].is_empty:
                                            self.state[tm] = snap(self.state[tm].difference(oe_cut))

        # ------------------------------------------------------------------
        # 7. THERMAL OXIDATION (CONVERT_GROW: consume exposed substrate -> grow Oxide)
        # ------------------------------------------------------------------
        elif op.op_kind == "oxidize":
            sub_mat = "SiliconCarbide" if "SiliconCarbide" in self.state else "Silicon"
            sub = self.state.get(sub_mat, EMPTY)
            tox_pred = estimate_thermal_oxide_um(
                op.params.get("temp_c"),
                op.params.get("time_min"),
                str(op.params.get("ambient", "DRY_O2")),
                sub_mat,
                ramp_segments=op.params.get("ramp_segments"),
                wafer_orient=str(op.params.get("wafer_orient", "100")),
            )
            tox = self.oxide_thick_overrides.get(op.step_id, tox_pred)
            cons = 0.4407 * tox
            extra_dsl.update(
                {
                    "substrate_material": sub_mat,
                    "oxide_predicted_um": tox_pred,
                    "oxide_thick_um": tox,
                    "consumed_sub_um": cons,
                }
            )
            if (not sub.is_empty or ("PolySilicon" in self.state and not self.state["PolySilicon"].is_empty)) and tox > 0:
                air = self.top_air()
                exp_t = tox - cons
                eps_contact = 2e-5
                ox_existing = self.state.get("Oxide", EMPTY)
                # Impermeable oxidation barriers (Nitride / LOCOS / ONO mask, metals, resist, etc.)
                barriers = unary_union(
                    [v for k, v in self.state.items() if k not in (sub_mat, "PolySilicon", "Oxide") and not v.is_empty]
                )
                air_probe = self.mirror_periodic(air).buffer(eps_contact, resolution=4)

                # Geodesic oxidant shells through Oxide strictly from top_air:
                # - Buried Oxide sealed behind Nitride (e.g. ONO inner oxide) never touches top_air -> zero oxidation.
                # - Within air-connected Oxide, oxidant attenuates with geodesic depth d_ox per Deal-Grove:
                #   delta_tox(d_ox) = sqrt(d_ox^2 + tox^2) - d_ox.
                ox_shells: list[tuple[float, BaseGeometry]] = []
                air_ox_union = EMPTY
                if not ox_existing.is_empty:
                    air_ox_polys = [p for p in iter_polygons(ox_existing) if p.distance(air) <= 1e-4]
                    if air_ox_polys:
                        air_ox_union = snap(unary_union(air_ox_polys))
                        ox_front0 = air_ox_union.intersection(air_probe)
                        if not ox_front0.is_empty:
                            ox_reach = min(0.18, max(0.06, 1.2 * tox))
                            ds = 0.012
                            n_ox = max(1, min(16, int(math.ceil(ox_reach / ds))))
                            ds = ox_reach / n_ox
                            visited = ox_front0
                            for k_s in range(n_ox):
                                step_grow = self.mirror_periodic(visited).buffer(ds, resolution=8)
                                if not barriers.is_empty:
                                    step_grow = step_grow.difference(barriers)
                                cand = snap(step_grow.intersection(air_ox_union))
                                kept = [p for p in iter_polygons(cand) if p.distance(visited) <= eps_contact * 5.0]
                                if not kept:
                                    break
                                new_visited = snap(unary_union([visited, *kept]))
                                d_mid = (k_s + 0.5) * ds
                                ox_shells.append((d_mid, new_visited))
                                visited = new_visited

                def _oxidize_semiconductor(sem_geom: BaseGeometry) -> tuple[BaseGeometry, BaseGeometry, BaseGeometry]:
                    """Return (new_sem, consumed_zone, bare_air_expansion) respecting barriers & geodesic d_ox."""
                    if sem_geom.is_empty:
                        return EMPTY, EMPTY, EMPTY
                    consumed_parts: list[BaseGeometry] = []
                    bare_exp_parts: list[BaseGeometry] = []

                    # 1) Bare surface directly exposed to top_air (d_ox = 0 -> full tox)
                    bare_front = sem_geom.boundary.intersection(air_probe)
                    if not bare_front.is_empty:
                        raw_c = self.mirror_periodic(bare_front).buffer(cons, resolution=16)
                        if not barriers.is_empty:
                            raw_c = raw_c.difference(barriers)
                        c_polys = [p for p in iter_polygons(snap(raw_c.intersection(sem_geom))) if p.distance(bare_front) <= eps_contact * 5.0]
                        if c_polys:
                            consumed_parts.extend(c_polys)
                        if exp_t > 0:
                            raw_e = self.mirror_periodic(bare_front).buffer(exp_t, resolution=16)
                            if not barriers.is_empty:
                                raw_e = raw_e.difference(barriers)
                            e_polys = [p for p in iter_polygons(snap(raw_e.intersection(air))) if p.distance(bare_front) <= eps_contact * 5.0]
                            if e_polys:
                                bare_exp_parts.extend(e_polys)

                    # 2) Through-oxide oxidation via geodesic shells (attenuated by Deal-Grove d_ox)
                    for d_ox, sh_geom in ox_shells:
                        d_tox = math.sqrt(d_ox * d_ox + tox * tox) - d_ox
                        d_cons = 0.4407 * d_tox
                        if d_cons < 5e-4:
                            continue
                        sh_probe = self.mirror_periodic(sh_geom).buffer(eps_contact, resolution=4)
                        sh_front = sem_geom.boundary.intersection(sh_probe)
                        if sh_front.is_empty:
                            continue
                        raw_c = self.mirror_periodic(sh_front).buffer(d_cons, resolution=12)
                        if not barriers.is_empty:
                            raw_c = raw_c.difference(barriers)
                        c_polys = [p for p in iter_polygons(snap(raw_c.intersection(sem_geom))) if p.distance(sh_front) <= eps_contact * 5.0]
                        if c_polys:
                            consumed_parts.extend(c_polys)

                    consumed_u = snap(unary_union(consumed_parts)) if consumed_parts else EMPTY
                    new_sem = snap(sem_geom.difference(consumed_u)) if not consumed_u.is_empty else sem_geom
                    # Fold sub-10nm^2 (<1e-5 um^2) corner-pinched oxidation slivers into consumed_u
                    if not consumed_u.is_empty and not new_sem.is_empty:
                        rem_polys = iter_polygons(new_sem)
                        if len(rem_polys) > 1:
                            slivers = [p for p in rem_polys if p.area < 1e-5 and p.distance(consumed_u) <= eps_contact * 5.0]
                            if slivers and len(slivers) < len(rem_polys):
                                consumed_u = snap(unary_union([consumed_u, *slivers]))
                                new_sem = snap(sem_geom.difference(consumed_u))
                    bare_exp_u = snap(unary_union(bare_exp_parts)) if bare_exp_parts else EMPTY
                    return new_sem, consumed_u, bare_exp_u

                new_sub, sub_cons, sub_air_skin = _oxidize_semiconductor(sub)
                poly = self.state.get("PolySilicon", EMPTY)
                new_poly, poly_cons, poly_air_skin = _oxidize_semiconductor(poly)

                all_consumed = snap(unary_union([g for g in (sub_cons, poly_cons) if not g.is_empty]))

                # Through-oxide outward expansion strictly from air-facing surface of air-connected Oxide
                # (NEVER buffers buried oxide across thin barriers like Nitride into air!)
                ox_air_skin = EMPTY
                if not air_ox_union.is_empty and not all_consumed.is_empty and exp_t > 0:
                    ox_air_front = air_ox_union.boundary.intersection(air_probe)
                    if not ox_air_front.is_empty:
                        ox_near = ox_air_front.intersection(
                            self.mirror_periodic(all_consumed).buffer(max(0.15, 1.5 * tox), resolution=8)
                        )
                        if not ox_near.is_empty:
                            raw_ox_exp = self.mirror_periodic(ox_near).buffer(exp_t, resolution=16)
                            if not barriers.is_empty:
                                raw_ox_exp = raw_ox_exp.difference(barriers)
                            ox_e_polys = [
                                p for p in iter_polygons(snap(raw_ox_exp.intersection(air)))
                                if p.distance(ox_near) <= eps_contact * 5.0
                            ]
                            if ox_e_polys:
                                ox_air_skin = snap(unary_union(ox_e_polys))

                if not sub.is_empty:
                    self.state[sub_mat] = new_sub
                if not poly.is_empty:
                    self.state["PolySilicon"] = new_poly

                new_ox = snap(
                    unary_union(
                        [g for g in (ox_existing, sub_cons, poly_cons, sub_air_skin, poly_air_skin, ox_air_skin) if not g.is_empty]
                    )
                )
                if not barriers.is_empty and not new_ox.is_empty:
                    new_ox = snap(new_ox.difference(barriers))
                if sub_mat in self.state and not self.state[sub_mat].is_empty:
                    new_ox = snap(new_ox.difference(self.state[sub_mat]))
                if "PolySilicon" in self.state and not self.state["PolySilicon"].is_empty:
                    new_ox = snap(new_ox.difference(self.state["PolySilicon"]))
                self.state["Oxide"] = new_ox

        # ------------------------------------------------------------------
        # 8. TRANSFORM (flip / stretch / reflect)
        # ------------------------------------------------------------------
        elif op.op_kind == "transform":
            occ = self.occupied()
            if not occ.is_empty:
                x_min, x_max = occ.bounds[1], occ.bounds[3]
                if op.mode == "flip":
                    # Forward model of SProcess internal Gas top buffer (~2.0 um above wafer surface):
                    # On odd flip (front->back), pivot around midpoint of [x_min - 2.0, x_max];
                    # on matching even flip (back->front), reuse exact same pivot so front coords return identically.
                    if self._flip_pivot_x is None:
                        x_gas_min = x_min - 2.0
                        self._flip_pivot_x = 0.5 * (x_gas_min + x_max)
                        mid_x = self._flip_pivot_x
                    else:
                        mid_x = self._flip_pivot_x
                        self._flip_pivot_x = None
                    self.state = {
                        k: snap(scale(v, xfact=1.0, yfact=-1.0, origin=(0.0, mid_x)))
                        for k, v in self.state.items()
                        if not v.is_empty
                    }
                elif op.mode == "stretch":
                    loc = float(op.params["location_um"]) if op.params.get("location_um") is not None else x_max
                    dl = float(op.params.get("length_um") or 0.0)
                    if dl > 0:
                        new_state: dict[str, BaseGeometry] = {}
                        for k, v in self.state.items():
                            if v.is_empty:
                                continue
                            upper = snap(v.intersection(box(self.ylo, x_min - 50.0, self.yhi, loc)))
                            lower = snap(v.intersection(box(self.ylo, loc, self.yhi, x_max + 50.0)))
                            lower_shifted = translate(lower, xoff=0.0, yoff=dl) if not lower.is_empty else EMPTY
                            # Bridge the slice at x = loc
                            slice_hit = v.intersection(LineString([(self.ylo, loc), (self.yhi, loc)]))
                            bridge = EMPTY
                            if not slice_hit.is_empty:
                                b_ylo, b_yhi = slice_hit.bounds[0], slice_hit.bounds[2]
                                if b_yhi - b_ylo > 1e-6:
                                    bridge = box(b_ylo, loc, b_yhi, loc + dl)
                            new_state[k] = snap(unary_union([g for g in (upper, bridge, lower_shifted) if not g.is_empty]))
                        self.state = new_state
                elif op.mode == "cut":
                    min_pt = op.params.get("min_pt")
                    max_pt = op.params.get("max_pt")
                    if min_pt and max_pt and len(min_pt) >= 2 and len(max_pt) >= 2:
                        cx0, cy0 = float(min_pt[0]), float(min_pt[1])
                        cx1, cy1 = float(max_pt[0]), float(max_pt[1])
                        clip_box = box(min(cy0, cy1), min(cx0, cx1), max(cy0, cy1), max(cx0, cx1))
                    else:
                        loc = float(op.params["location_um"]) if op.params.get("location_um") is not None else x_max
                        direction = op.params.get("direction") or "down"
                        if direction == "down":
                            clip_box = box(self.ylo - 10.0, x_min - 50.0, self.yhi + 10.0, loc)
                        elif direction == "up":
                            clip_box = box(self.ylo - 10.0, loc, self.yhi + 10.0, x_max + 50.0)
                        elif direction == "left":
                            clip_box = box(loc, x_min - 50.0, self.yhi + 10.0, x_max + 50.0)
                        else:
                            clip_box = box(self.ylo - 10.0, x_min - 50.0, loc, x_max + 50.0)
                    self.state = {
                        k: snap(v.intersection(clip_box))
                        for k, v in self.state.items()
                        if not v.is_empty
                    }
                    all_occ = self.occupied()
                    if not all_occ.is_empty:
                        self.ylo, self.yhi = float(all_occ.bounds[0]), float(all_occ.bounds[2])
                elif op.mode == "translate":
                    tv = op.params.get("translate_vec") or [0.0, 0.0]
                    dx = float(tv[0]) if len(tv) >= 1 else 0.0
                    dy = float(tv[1]) if len(tv) >= 2 else 0.0
                    self.state = {
                        k: snap(translate(v, xoff=dy, yoff=dx))
                        for k, v in self.state.items()
                        if not v.is_empty
                    }
                    all_occ = self.occupied()
                    if not all_occ.is_empty:
                        self.ylo, self.yhi = float(all_occ.bounds[0]), float(all_occ.bounds[2])
                elif op.mode == "reflect":
                    direction = op.params.get("direction", "left")
                    keep_orig = op.params.get("keep_original", True)
                    axis_y = self.ylo if direction == "left" else self.yhi
                    new_st = {}
                    for k, v in self.state.items():
                        if v.is_empty:
                            continue
                        mir = scale(v, xfact=-1.0, yfact=1.0, origin=(axis_y, 0.0))
                        new_st[k] = snap(v.union(mir) if keep_orig else mir)
                    self.state = new_st
                    all_occ = self.occupied()
                    if not all_occ.is_empty:
                        self.ylo, self.yhi = float(all_occ.bounds[0]), float(all_occ.bounds[2])

        # Clean empty entries
        self.state = {k: snap(v) for k, v in self.state.items() if not v.is_empty}

        # ------------------------------------------------------------------
        # STRICT INVARIANTS & DELTA MEASUREMENTS
        # ------------------------------------------------------------------
        vals = list(self.state.values())
        max_overlap = max(
            (a.intersection(b).area for i, a in enumerate(vals) for b in vals[:i]),
            default=0.0,
        )
        added_area: dict[str, float] = {}
        removed_area: dict[str, float] = {}
        total_added_geom = EMPTY
        total_removed_geom = EMPTY
        monotonicity_ok = True

        if op.op_kind != "transform":
            for mat_k in sorted(before.keys() | self.state.keys()):
                old_g = before.get(mat_k, EMPTY)
                new_g = self.state.get(mat_k, EMPTY)
                add_g = snap(new_g.difference(old_g))
                rem_g = snap(old_g.difference(new_g))
                if add_g.area > 1e-8:
                    added_area[mat_k] = float(add_g.area)
                    total_added_geom = unary_union([total_added_geom, add_g])
                if rem_g.area > 1e-8:
                    removed_area[mat_k] = float(rem_g.area)
                    total_removed_geom = unary_union([total_removed_geom, rem_g])

            if op.monotonicity == "add" and sum(removed_area.values()) > 1e-6:
                monotonicity_ok = False
                warnings.append(f"Monotonicity violation in ADD step {op.step_id}: removed={removed_area}")
            if op.monotonicity == "subtract" and sum(added_area.values()) > 1e-6:
                monotonicity_ok = False
                warnings.append(f"Monotonicity violation in SUBTRACT step {op.step_id}: added={added_area}")

        if op.material and op.material in self.state:
            dims.x_after_top_um = float(self.state[op.material].bounds[1])

        dims.actual_added_area_um2 = float(sum(added_area.values()))
        dims.actual_removed_area_um2 = float(sum(removed_area.values()))

        if not total_removed_geom.is_empty:
            rb = total_removed_geom.bounds  # (y_min, x_min, y_max, x_max)
            dims.actual_vertical_depth_um = float(rb[3] - rb[1])
            if window.actual_exposed_intervals_um:
                w_min = min(a for a, _ in window.actual_exposed_intervals_um)
                w_max = max(b for _, b in window.actual_exposed_intervals_um)
                dims.actual_lateral_left_um = float(max(0.0, w_min - rb[0]))
                dims.actual_lateral_right_um = float(max(0.0, rb[2] - w_max))
        elif not total_added_geom.is_empty:
            ab = total_added_geom.bounds
            dims.actual_vertical_depth_um = float(ab[3] - ab[1])

        bexpr = build_boolean_expr(op, window, extra=extra_dsl)
        res = StepExecutionResult(
            op=op,
            boolean_expr=bexpr,
            window=window,
            dims=dims,
            regions_geojson={k: to_ucs_geojson(v) for k, v in self.state.items()},
            added_area_by_mat=added_area,
            removed_area_by_mat=removed_area,
            max_overlap_um2=float(max_overlap),
            monotonicity_ok=monotonicity_ok,
            warnings=warnings,
        )
        self.state_snapshots[op.step_index] = {k: v for k, v in self.state.items() if not v.is_empty}
        self.history.append(res)
        return res


def run_ops_boolean(
    ops: list[GeometryOp],
    oxide_thick_overrides: dict[str, float] | None = None,
) -> tuple[BooleanProcessEngine, list[StepExecutionResult]]:
    engine = BooleanProcessEngine(oxide_thick_overrides=oxide_thick_overrides)
    results = [engine.execute_op(op) for op in ops]
    return engine, results
