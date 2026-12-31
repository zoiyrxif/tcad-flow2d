# SPDX-License-Identifier: LicenseRef-MITNC-1.0
# Copyright (c) 2026 Aaron Fang
"""ViennaPS 2D (v4.x) backend adapter & Python script exporter for tcad-flow2d.

Implements REAL 2D lateral mask geometry (`viennals.d2.Box` + `MakeGeometry` +
`BooleanOperation`) so masked anisotropic/isotropic etches actually open lateral
trench and contact windows instead of ignoring masks.

Coordinate convention bridge:
  - flow2d internal (depth-downward UCS): y = lateral (um), x = depth downward (um)
  - ViennaPS 2D default:                  x = lateral (um), y = height upward (um)
  Therefore: x_vps = y_flow2d, y_vps = -x_flow2d.

All untrusted strings are serialized safely via `json.dumps` / sanitized filename slugs.
"""
from __future__ import annotations

import importlib.util
import json
import re
from pathlib import Path
from typing import Any

from ..ir.materials import to_viennaps_material
from ..ir.ops import GeometryOp


class ViennaPSBackendUnavailable(RuntimeError):
    """Raised when live ViennaPS execution is requested but `viennaps` is not installed."""


def viennaps_available() -> bool:
    """Return True if the `viennaps` Python package is importable."""
    return importlib.util.find_spec("viennaps") is not None


def _num(val: Any, default: float = 0.0) -> float:
    try:
        return float(val)
    except (TypeError, ValueError):
        return default


def _safe_slug(raw: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9_-]+", "_", str(raw or "step")).strip("_")
    return (cleaned or "step")[:48]


def _complement_intervals(
    open_intervals: list[tuple[float, float]],
    x_min: float,
    x_max: float,
) -> list[tuple[float, float]]:
    """Return protected intervals = [x_min, x_max] \\ union(open_intervals)."""
    clipped = sorted(
        (max(x_min, float(a)), min(x_max, float(b)))
        for a, b in open_intervals
        if min(x_max, float(b)) > max(x_min, float(a)) + 1e-9
    )
    merged: list[tuple[float, float]] = []
    for a, b in clipped:
        if not merged or a > merged[-1][1] + 1e-9:
            merged.append((a, b))
        else:
            merged[-1] = (merged[-1][0], max(merged[-1][1], b))
    protected: list[tuple[float, float]] = []
    cursor = x_min
    for a, b in merged:
        if a > cursor + 1e-9:
            protected.append((cursor, a))
        cursor = max(cursor, b)
    if x_max > cursor + 1e-9:
        protected.append((cursor, x_max))
    return protected


def _infer_domain(ops: list[GeometryOp]) -> tuple[float, float, float, float]:
    """Infer (y_lo, y_hi, x_top, x_bot) in flow2d coords (y=lateral, x=depth down)."""
    y_lo, y_hi = 0.0, 2.0
    x_top, x_bot = 0.0, 6.0
    for op in ops:
        if op.op_kind == "init":
            if "ylo" in op.params and "yhi" in op.params:
                y_lo = _num(op.params["ylo"], y_lo)
                y_hi = _num(op.params["yhi"], y_hi)
            elif "y_domain" in op.params and len(op.params["y_domain"]) == 2:
                y_lo, y_hi = _num(op.params["y_domain"][0], y_lo), _num(op.params["y_domain"][1], y_hi)
            if "xlo" in op.params and "xhi" in op.params:
                x_top = _num(op.params["xlo"], x_top)
                x_bot = _num(op.params["xhi"], x_bot)
            elif "coord_um" in op.params:
                x_top = _num(op.params["coord_um"], x_top)
            break
    return y_lo, y_hi, x_top, x_bot


def export_viennaps_script(
    ops: list[GeometryOp],
    output_path: Path | None = None,
    *,
    grid_delta: float = 0.05,
    export_dir: str = "viennaps_meshes",
    title: str = "tcad-flow2d ViennaPS 2D Export",
) -> str:
    """Generate a clean, runnable ViennaPS 4.x 2D Python script with real lateral masking."""
    y_lo, y_hi, x_top, x_bot = _infer_domain(ops)
    x_min, x_max = y_lo, y_hi
    x_extent = max(x_max - x_min, 0.5)
    y_extent = max(x_bot - x_top, 1.0)
    y_surf = -x_top

    lines: list[str] = [
        "#!/usr/bin/env python3",
        f'"""{title.replace(chr(34)*3, "")}',
        "",
        "Generated automatically by tcad-flow2d (real 2D lateral mask geometry enabled).",
        "Verified API target: ViennaPS 4.8.0 (pip install ViennaPS).",
        "Coordinate bridge: x_vps = y_flow2d (lateral, um), y_vps = -x_flow2d (height upward, um).",
        '"""',
        "from pathlib import Path",
        "import viennals",
        "import viennaps as vps",
        "",
        "",
        "def _mat(name: str):",
        "    return getattr(vps.Material, name, vps.Material.Si)",
        "",
        "",
        "def _push_mask(domain, protected_intervals, y_lo, y_hi, grid_delta, x_min, x_max):",
        '    """Build a real ViennaLS Mask level-set covering `protected_intervals` and insert onto domain."""',
        "    if not protected_intervals:",
        "        return False",
        "    bounds = [float(x_min), float(x_max), float(y_lo - 1.0), float(y_hi + 1.0)]",
        "    bcs = [viennals.BoundaryConditionEnum.REFLECTIVE_BOUNDARY, viennals.BoundaryConditionEnum.INFINITE_BOUNDARY]",
        "    combined = None",
        "    for a, b in protected_intervals:",
        "        ls = viennals.d2.Domain(bounds, bcs, float(grid_delta))",
        "        viennals.d2.MakeGeometry(ls, viennals.d2.Box([float(a), float(y_lo)], [float(b), float(y_hi)])).apply()",
        "        if combined is None:",
        "            combined = ls",
        "        else:",
        "            viennals.d2.BooleanOperation(combined, ls, viennals.BooleanOperationEnum.UNION).apply()",
        "    domain.insertNextLevelSetAsMaterial(combined, vps.Material.Mask)",
        "    return True",
        "",
        "",
        f"def build_and_run(out_dir: str = {json.dumps(str(export_dir))}, grid_delta: float = {float(grid_delta)!r}) -> None:",
        "    out_path = Path(out_dir)",
        "    out_path.mkdir(parents=True, exist_ok=True)",
        "    vps.setDimension(2)",
        "",
        f"    x_min, x_max = {x_min:.6g}, {x_max:.6g}",
        f"    # Domain centered at 0 in ViennaPS; shift lateral mask coordinates by cx",
        "    cx = 0.5 * (x_min + x_max)",
        f"    domain = vps.Domain(gridDelta=grid_delta, xExtent={x_extent:.6g}, yExtent={y_extent:.6g})",
        f"    surface_y = {y_surf:.6g}",
        '    vps.MakePlane(domain, surface_y, _mat("Si"), addToExisting=False).apply()',
        '    domain.saveSurfaceMesh(str(out_path / "step_00_init.vtp"), True)',
        "",
    ]

    for op in ops:
        tag = f"step_{op.step_index:02d}_{_safe_slug(op.step_id)}"
        mat_vps = to_viennaps_material(op.material)
        thickness = _num(op.params.get("thickness_um", op.params.get("thickness", 0.0)), 0.0)
        angle = op.params.get("angle_deg")
        coord = op.params.get("coord_um")
        desc = json.dumps(f"[{op.step_index:02d}] {op.op_kind}:{op.mode} mat={op.material} ({op.note or op.cmd_signature})")

        lines.append(f"    # {desc}")

        if op.op_kind == "init":
            lines.append(f"    # Base substrate initialized at y_vps={y_surf:.6g} um")
        elif op.op_kind in ("deposit", "epi"):
            if op.mode == "fill" and coord is not None:
                target_y = -_num(coord, 0.0)
                lines.append(f"    vps.MakePlane(domain, {target_y:.6g}, _mat({json.dumps(mat_vps)}), addToExisting=True).apply()")
                lines.append(f"    surface_y = max(surface_y, {target_y:.6g})")
            elif thickness > 0:
                lines.append(f"    domain.duplicateTopLevelSet(_mat({json.dumps(mat_vps)}))")
                lines.append(f"    vps.Process(domain, vps.IsotropicProcess(rate={thickness:.6g}), 1.0).apply()")
                lines.append(f"    surface_y += {thickness:.6g}")
        elif op.op_kind == "etch":
            if op.mode == "cmp" and coord is not None:
                stop_y = -_num(coord, 0.0)
                lines.append(f"    _cmp_delta = max(surface_y - ({stop_y:.6g}), 0.0)")
                lines.append("    if _cmp_delta > 0:")
                lines.append("        vps.Process(domain, vps.DirectionalProcess(direction=[0.0, -1.0, 0.0], directionalVelocity=-_cmp_delta, isotropicVelocity=0.0), 1.0).apply()")
                lines.append(f"    surface_y = min(surface_y, {stop_y:.6g})")
            elif thickness > 0:
                is_dir = op.mode in ("anisotropic", "trapezoidal", "directional")
                has_mask = False
                if op.mask_def is not None and op.mask_def.segments:
                    segs = [(float(a), float(b)) for a, b in op.mask_def.segments]
                    if op.mask_def.polarity == "negative":
                        protected = segs
                    else:
                        protected = _complement_intervals(segs, x_min, x_max)
                    if protected:
                        has_mask = True
                        lines.append(f"    _prot = [(a - cx, b - cx) for a, b in {protected!r}]")
                        lines.append(f"    _masked = _push_mask(domain, _prot, surface_y - 0.05, surface_y + 0.35, grid_delta, x_min - cx, x_max - cx)")
                if is_dir:
                    if angle is not None:
                        lines.append(f"    # Note: requested sidewall angle={float(angle):.3g} deg (vertical directional approximation)")
                    mask_arg = ", maskMaterial=vps.Material.Mask" if has_mask else ""
                    lines.append(f"    _etch = vps.DirectionalProcess(direction=[0.0, -1.0, 0.0], directionalVelocity={-thickness:.6g}, isotropicVelocity=0.0{mask_arg})")
                else:
                    mask_arg = ", maskMaterial=vps.Material.Mask" if has_mask else ""
                    lines.append(f"    _etch = vps.IsotropicProcess(rate={-thickness:.6g}{mask_arg})")
                lines.append("    vps.Process(domain, _etch, 1.0).apply()")
                if has_mask:
                    lines.append("    if _masked and domain.getNumberOfLevelSets() > 1:")
                    lines.append("        domain.removeTopLevelSet()")
                if not has_mask:
                    lines.append(f"    surface_y -= {thickness:.6g}")
        elif op.op_kind == "strip":
            lines.append("    if domain.getNumberOfLevelSets() > 1:")
            lines.append("        domain.removeTopLevelSet()")
        elif op.op_kind == "oxidize":
            ox_t = _num(op.params.get("thickness_um", 0.05), 0.05)
            lines.append('    domain.duplicateTopLevelSet(_mat("SiO2"))')
            lines.append(f"    vps.Process(domain, vps.IsotropicProcess(rate={ox_t:.6g}), 1.0).apply()")
        elif op.op_kind == "photo":
            if op.mask_def is not None and op.mask_def.segments:
                segs = [(float(a), float(b)) for a, b in op.mask_def.segments]
                protected = segs if op.mask_def.polarity == "negative" else _complement_intervals(segs, x_min, x_max)
                lines.append(f"    _prot = [(a - cx, b - cx) for a, b in {protected!r}]")
                lines.append("    _push_mask(domain, _prot, surface_y - 0.05, surface_y + 0.35, grid_delta, x_min - cx, x_max - cx)")
        else:
            lines.append(f"    # No-op for op_kind={op.op_kind!r}")

        lines.append(f"    domain.saveSurfaceMesh(str(out_path / {json.dumps(tag + '.vtp')}), True)")
        lines.append("")

    lines.extend([
        '    domain.saveVolumeMesh(str(out_path / "final"))  # ViennaPS appends _volume.vtu',
        '    print(f"ViennaPS 2D run complete -> {out_path}")',
        "",
        "",
        'if __name__ == "__main__":',
        "    build_and_run()",
        "",
    ])

    script = "\n".join(lines)
    if output_path is not None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(script, encoding="utf-8")
    return script


def run_viennaps_ops(
    ops: list[GeometryOp],
    out_dir: Path,
    *,
    grid_delta: float = 0.05,
) -> Path:
    """Export and execute a ViennaPS 2D script if `viennaps` is installed."""
    script_path = out_dir / "viennaps_flow2d.py"
    export_viennaps_script(ops, script_path, grid_delta=grid_delta, export_dir=str(out_dir / "viennaps_meshes"))
    if not viennaps_available():
        raise ViennaPSBackendUnavailable(
            "Python package `viennaps` is not installed in this environment. "
            f"Generated runnable script at: {script_path}. "
            "Install ViennaPS (`pip install ViennaPS`) and run that script."
        )
    import subprocess
    import sys

    subprocess.run([sys.executable, str(script_path)], check=True)
    return script_path
