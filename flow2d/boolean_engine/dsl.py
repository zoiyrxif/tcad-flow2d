# SPDX-License-Identifier: LicenseRef-MITNC-1.0
# Copyright (c) 2026 Aaron Fang
"""Explicit Boolean DSL formatter and monotonicity validator."""
from __future__ import annotations

from typing import Any

from ..ir.ops import BooleanExpr, GeometryOp, WindowMeasurement


def format_intervals(intervals: list[tuple[float, float]]) -> str:
    if not intervals:
        return "∅"
    return " ∪ ".join(f"[{a:.4g}, {b:.4g}]" for a, b in intervals)


def build_boolean_expr(
    op: GeometryOp,
    window: WindowMeasurement,
    extra: dict[str, Any] | None = None,
) -> BooleanExpr:
    """Compile a GeometryOp + resolved actual lateral window into an explicit Boolean DSL expression."""
    extra = extra or {}
    mat = op.material
    p = op.params
    w_str = format_intervals(window.actual_exposed_intervals_um)

    if op.op_kind == "init":
        formula = (
            f"INIT({mat}, Rect(x=[{p['xlo_um']:.4g}, {p['xhi_um']:.4g}], "
            f"y=[{p['ylo_um']:.4g}, {p['yhi_um']:.4g}]))"
        )
        return BooleanExpr(verb="INIT", target_material=mat, formula=formula, args=dict(p))

    if op.op_kind == "epi":
        t = p["thickness_um"]
        formula = f"ADD({mat}, EpiUpward(top_surface({mat}), thick={t:.4g} um))"
        return BooleanExpr(verb="ADD", target_material=mat, formula=formula, args={"thickness_um": t})

    if op.op_kind == "photo":
        t = p.get("thickness_um", 1.0)
        prot_str = format_intervals(extra.get("protected_intervals_um", []))
        formula = f"ADD(Photoresist, PhotoMask(protected_y={prot_str}, open_y={w_str}, thick={t:.4g} um))"
        return BooleanExpr(
            verb="ADD",
            target_material="Photoresist",
            formula=formula,
            args={"thickness_um": t, "open_y": window.mask_open_intervals_um, "protected_y": extra.get("protected_intervals_um", [])},
        )

    if op.op_kind == "deposit":
        if op.mode == "fill":
            coord = p.get("resolved_coord_um", p.get("coord_um"))
            c_str = f"{coord:.4g}" if isinstance(coord, (int, float)) else str(p.get("coord_expr") or "auto")
            formula = f"ADD({mat}, FillBelow(x >= {c_str}) \\ OCCUPIED)"
            return BooleanExpr(verb="ADD", target_material=mat, formula=formula, args={"coord_um": coord})
        t = p.get("thickness_um") or 0.0
        sel_mats = p.get("selective_materials") or []
        if sel_mats:
            formula = f"ADD({mat}, SelectiveBuffer(on={sel_mats}, radius={t:.4g} um) \\ OCCUPIED)"
        elif op.mode == "directional":
            formula = f"ADD({mat}, DirectionalDeposit(dir={p.get('direction')}, thick={t:.4g} um) \\ OCCUPIED)"
        elif op.mode == "anisotropic":
            win_clause = f", window_y={w_str}" if op.mask_name else ""
            formula = f"ADD({mat}, AnisotropicSweepUp(exposed_top, thick={t:.4g} um{win_clause}) \\ OCCUPIED)"
        else:
            formula = f"ADD({mat}, IsotropicBuffer(exposed_surface, radius={t:.4g} um) \\ OCCUPIED)"
        return BooleanExpr(
            verb="ADD",
            target_material=mat,
            formula=formula,
            args={"mode": op.mode, "thickness_um": t, "selective_materials": sel_mats, "window_y": window.actual_exposed_intervals_um},
        )

    if op.op_kind == "strip":
        formula = f"SUBTRACT({mat}, ExposedComponents({mat}, touching=TOP_AIR))"
        return BooleanExpr(verb="SUBTRACT", target_material=mat, formula=formula, args={"exposed_only": True})

    if op.op_kind == "etch":
        mats = p.get("materials") or ([mat] if mat else [])
        mat_label = "+".join(mats) if len(mats) > 1 else (mat or "Silicon")
        if op.mode == "polygon":
            pts = p.get("polygon_xy") or []
            formula = f"SUBTRACT({mat_label}, Polygon({len(pts)} verts))"
            return BooleanExpr(verb="SUBTRACT", target_material=mat_label, formula=formula, args={"polygon_xy": pts})
        if op.mode == "cmp":
            coord = p.get("resolved_coord_um", p.get("coord_um"))
            c_str = f"{coord:.4g}" if isinstance(coord, (int, float)) else str(p.get("coord_expr") or "auto")
            formula = f"SUBTRACT({mat_label}, HalfPlane(x <= {c_str}))"
            return BooleanExpr(verb="SUBTRACT", target_material=mat_label, formula=formula, args={"coord_um": coord})
        t = p.get("thickness_um") or 0.0
        if op.mode == "isotropic":
            formula = f"SUBTRACT({mat_label}, IsotropicErode(target={mat_label}, exposed_in_y={w_str}, radius={t:.4g} um))"
        elif op.mode in ("trapezoidal", "directional"):
            ang = p.get("angle_deg")
            ang_str = f"{ang:.2f}deg" if ang is not None else "90deg"
            formula = (
                f"SUBTRACT({mat_label}, {op.mode.title()}Etch(target={mat_label}, "
                f"actual_window_y={w_str}, depth={t:.4g} um, angle={ang_str}))"
            )
        else:
            formula = f"SUBTRACT({mat_label}, AnisotropicEtch(target={mat_label}, actual_window_y={w_str}, depth={t:.4g} um))"
        return BooleanExpr(
            verb="SUBTRACT",
            target_material=mat_label,
            formula=formula,
            args={
                "mode": op.mode,
                "thickness_um": t,
                "angle_deg": p.get("angle_deg"),
                "actual_window_y": window.actual_exposed_intervals_um,
            },
        )

    if op.op_kind == "oxidize":
        tox = extra.get("oxide_thick_um", 0.05)
        cons = extra.get("consumed_sub_um", 0.45 * tox)
        sub = extra.get("substrate_material", "Silicon")
        formula = (
            f"CONVERT_GROW(Oxide, consume({sub}, {cons:.4g} um) -> grow(Oxide, {tox:.4g} um), "
            f"ambient={p.get('ambient')})"
        )
        return BooleanExpr(
            verb="CONVERT_GROW",
            target_material="Oxide",
            formula=formula,
            args={"substrate": sub, "oxide_thick_um": tox, "consumed_sub_um": cons},
        )

    if op.op_kind == "transform":
        if op.mode == "flip":
            formula = "TRANSFORM(ALL, FlipX(x -> x_min + x_max - x))"
        elif op.mode == "stretch":
            loc = p.get("location_um")
            dl = p.get("length_um")
            formula = f"TRANSFORM(ALL, StretchDown(x_loc={loc:.4g}, delta_x={dl:.4g} um))"
        elif op.mode == "cut":
            if p.get("min_pt") and p.get("max_pt"):
                formula = f"TRANSFORM(ALL, CutBox(min={p['min_pt'][:2]}, max={p['max_pt'][:2]}))"
            else:
                formula = f"TRANSFORM(ALL, CutHalfPlane(loc={p.get('location_um')}, dir={p.get('direction')}))"
        elif op.mode == "translate":
            formula = f"TRANSFORM(ALL, Translate(vec={p.get('translate_vec')}))"
        elif op.mode == "reflect":
            formula = f"TRANSFORM(ALL, Reflect({p.get('direction', 'left')}, keep_orig={p.get('keep_original', True)}))"
        else:
            formula = f"TRANSFORM(ALL, {op.mode}({p}))"
        return BooleanExpr(verb="TRANSFORM", target_material=None, formula=formula, args=dict(p))

    return BooleanExpr(verb="NOOP", target_material=mat, formula=f"NOOP({op.op_kind})")
