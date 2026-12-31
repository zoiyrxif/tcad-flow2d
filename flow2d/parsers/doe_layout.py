# SPDX-License-Identifier: LicenseRef-MITNC-1.0
# Copyright (c) 2026 Aaron Fang
"""DOE table + Layout window parser -> pure GeometryOp stream (no implant/diffusion).

Accepts:
  - A DOE CSV/JSON recipe table (steps + parameters + units: um / nm / A / deg)
  - A Layout JSON/dict defining lateral etch/deposition opening windows in coord.ucs (y-axis)
Translates recognized process steps into the exact same GeometryOp IR used by the
SProcess Tcl parser, so both inputs drive the identical 2D Boolean engine.
"""
from __future__ import annotations

import csv
import json
import re
from pathlib import Path
from typing import Any

from ..ir.ops import GeometryOp, MaskDef
from ..ir.materials import canon_material


def parse_length_um(raw: Any) -> float | None:
    if raw is None or raw == "":
        return None
    if isinstance(raw, (int, float)):
        return float(raw)
    s = str(raw).strip()
    if not s:
        return None
    m = re.match(r'^([+-]?[0-9]*\.?[0-9]+(?:[eE][+-]?[0-9]+)?)\s*([A-Za-z]*)$', s)
    if not m:
        return None
    val = float(m.group(1))
    unit = m.group(2).lower()
    if unit in ("", "um"):
        return val
    if unit == "nm":
        return val * 1e-3
    if unit in ("a", "ang", "angstrom"):
        return val * 1e-4
    if unit == "ka":
        return val * 0.1
    return val


def load_layout_masks(layout_spec: dict[str, Any] | Path) -> tuple[tuple[float, float], dict[str, MaskDef]]:
    """Load lateral domain [ylo, yhi] and named layout opening windows."""
    if isinstance(layout_spec, Path):
        data = json.loads(layout_spec.read_text(encoding="utf-8"))
    else:
        data = layout_spec
    dom = data.get("domain_y_um", [0.0, float(data.get("pitch_um", 1.0))])
    ylo, yhi = float(dom[0]), float(dom[1])
    masks: dict[str, MaskDef] = {}
    for name, cfg in data.get("windows", {}).items():
        segs: list[tuple[float, float]] = []
        if "segments" in cfg:
            for pair in cfg["segments"]:
                segs.append((float(pair[0]), float(pair[1])))
        elif "left" in cfg and "right" in cfg:
            segs.append((float(cfg["left"]), float(cfg["right"])))
        elif "center" in cfg and "width" in cfg:
            c, w = float(cfg["center"]), float(cfg["width"])
            segs.append((c - w / 2.0, c + w / 2.0))
        masks[name] = MaskDef(
            name=name,
            segments=segs,
            polarity=cfg.get("polarity", "positive"),
            syntax_form="doe_window",
            raw_cmd=f"layout:{name}",
        )
    return (ylo, yhi), masks


def _format_doe_desc(ridx: int, row: dict[str, Any]) -> str:
    """Format a DOE CSV/JSON row into a clean human-readable process flow description."""
    op_s = str(row.get("op") or row.get("operation") or row.get("step_type") or "").strip()
    mat_s = str(row.get("material") or "").strip()
    mode_s = str(row.get("mode") or row.get("type") or "").strip()
    head = f"[DOE #{ridx:02d}] {op_s}"
    if mat_s:
        head += f" {mat_s}"
    if mode_s:
        head += f" ({mode_s})"
    extras: list[str] = []
    for k in ("thickness", "thickness_um", "coord", "coord_um", "mask", "window", "angle", "temp_c", "time_min", "ambient", "direction", "location", "location_um", "xlo", "xhi"):
        v = row.get(k)
        if v not in (None, ""):
            extras.append(f"{k}={v}")
    desc = str(row.get("description") or row.get("note") or row.get("comment") or row.get("step_name") or "").strip()
    line = head + (" | " + ", ".join(extras) if extras else "")
    if desc:
        line += f"\n说明: {desc}"
    return line


def parse_doe_and_layout(
    doe_rows: list[dict[str, Any]] | Path,
    layout_spec: dict[str, Any] | Path,
) -> list[GeometryOp]:
    """Convert DOE process rows + layout etch/deposit windows into GeometryOp list.

    Ignores implant, anneal, and electrical measurement rows automatically.
    """
    if isinstance(doe_rows, Path):
        if doe_rows.suffix.lower() == ".json":
            rows = json.loads(doe_rows.read_text(encoding="utf-8"))
            if isinstance(rows, dict):
                rows = rows.get("steps", [])
        else:
            with doe_rows.open("r", encoding="utf-8-sig", newline="") as fh:
                rows = list(csv.DictReader(fh))
    else:
        rows = list(doe_rows)

    (ylo, yhi), masks = load_layout_masks(layout_spec)
    ops: list[GeometryOp] = []

    for ridx, row in enumerate(rows, 1):
        op_raw = str(row.get("op") or row.get("operation") or row.get("step_type") or "").strip().lower()
        if not op_raw or op_raw in ("implant", "anneal", "drive", "drive_in", "metric", "skip"):
            continue
        mat = canon_material(row.get("material"))
        mode = str(row.get("mode") or row.get("type") or "").strip().lower()
        mname = str(row.get("mask") or row.get("window") or "").strip() or None
        mdef = masks.get(mname) if mname else None
        thick = parse_length_um(row.get("thickness") or row.get("thickness_um"))
        coord = parse_length_um(row.get("coord") or row.get("coord_um"))
        angle = float(row["angle"]) if row.get("angle") not in (None, "") else None

        idx = len(ops) + 1
        if op_raw == "init":
            xlo = parse_length_um(row.get("xlo") or row.get("xlo_um")) or 0.0
            xhi = parse_length_um(row.get("xhi") or row.get("xhi_um")) or 10.0
            ops.append(
                GeometryOp(
                    step_index=idx,
                    step_id=f"step_{idx:03d}_init_substrate",
                    op_kind="init",
                    mode="substrate",
                    monotonicity="init",
                    material=mat or "Silicon",
                    params={"xlo_um": xlo, "xhi_um": xhi, "ylo_um": ylo, "yhi_um": yhi, "coord_ucs": True},
                    line_no=ridx,
                    raw_cmd=_format_doe_desc(ridx, row),
                    cmd_signature="init:substrate",
                    source_origin="doe_layout",
                )
            )
        elif op_raw in ("epi", "epi_growth"):
            ops.append(
                GeometryOp(
                    step_index=idx,
                    step_id=f"step_{idx:03d}_epi_growth",
                    op_kind="epi",
                    mode="epi_growth",
                    monotonicity="add",
                    material=mat or "Silicon",
                    params={"thickness_um": thick or 0.0},
                    line_no=ridx,
                    raw_cmd=_format_doe_desc(ridx, row),
                    cmd_signature="diffuse:epi",
                    source_origin="doe_layout",
                )
            )
        elif op_raw in ("deposit", "depo", "fill"):
            eff_mode = mode or ("fill" if op_raw == "fill" or coord is not None else "isotropic")
            ops.append(
                GeometryOp(
                    step_index=idx,
                    step_id=f"step_{idx:03d}_deposit_{eff_mode}",
                    op_kind="deposit",
                    mode=eff_mode,
                    monotonicity="add",
                    material=mat or "Oxide",
                    params={"thickness_um": thick, "coord_um": coord, "selective": False},
                    mask_name=mname,
                    mask_def=mdef,
                    line_no=ridx,
                    raw_cmd=_format_doe_desc(ridx, row),
                    cmd_signature=f"deposit:{eff_mode}" + (":mask" if mname else ""),
                    source_origin="doe_layout",
                )
            )
        elif op_raw == "photo":
            ops.append(
                GeometryOp(
                    step_index=idx,
                    step_id=f"step_{idx:03d}_photo",
                    op_kind="photo",
                    mode=f"mask_{mdef.polarity}" if mdef else "mask",
                    monotonicity="add",
                    material="Photoresist",
                    params={"thickness_um": thick or 1.0},
                    mask_name=mname,
                    mask_def=mdef,
                    line_no=ridx,
                    raw_cmd=_format_doe_desc(ridx, row),
                    cmd_signature="photo:doe_window",
                    source_origin="doe_layout",
                )
            )
        elif op_raw in ("etch", "recess", "cmp"):
            eff_mode = mode or ("cmp" if op_raw == "cmp" else ("trapezoidal" if angle is not None else "anisotropic"))
            ops.append(
                GeometryOp(
                    step_index=idx,
                    step_id=f"step_{idx:03d}_etch_{eff_mode}",
                    op_kind="etch",
                    mode=eff_mode,
                    monotonicity="subtract",
                    material=mat or "Silicon",
                    params={"thickness_um": thick, "coord_um": coord, "angle_deg": angle},
                    mask_name=mname,
                    mask_def=mdef,
                    line_no=ridx,
                    raw_cmd=_format_doe_desc(ridx, row),
                    cmd_signature=f"etch:{eff_mode}" + (":mask" if mname else ""),
                    source_origin="doe_layout",
                )
            )
        elif op_raw == "strip":
            ops.append(
                GeometryOp(
                    step_index=idx,
                    step_id=f"step_{idx:03d}_strip",
                    op_kind="strip",
                    mode="full_layer",
                    monotonicity="subtract",
                    material=mat or "Photoresist",
                    params={},
                    line_no=ridx,
                    raw_cmd=_format_doe_desc(ridx, row),
                    cmd_signature=f"strip:{(mat or 'Photoresist').lower()}",
                    source_origin="doe_layout",
                )
            )
        elif op_raw in ("oxidize", "oxidation", "gox", "sacox"):
            ops.append(
                GeometryOp(
                    step_index=idx,
                    step_id=f"step_{idx:03d}_oxidize",
                    op_kind="oxidize",
                    mode=mode or "dry_o2",
                    monotonicity="convert",
                    material="Oxide",
                    params={
                        "thickness_um": thick,
                        "temp_c": float(row["temp_c"]) if row.get("temp_c") not in (None, "") else None,
                        "time_min": float(row["time_min"]) if row.get("time_min") not in (None, "") else None,
                        "ambient": str(row.get("ambient") or "DRY_O2").upper(),
                    },
                    line_no=ridx,
                    raw_cmd=_format_doe_desc(ridx, row),
                    cmd_signature=f"diffuse:oxidation:{(mode or 'dry_o2')}",
                    source_origin="doe_layout",
                )
            )
        elif op_raw == "transform":
            ops.append(
                GeometryOp(
                    step_index=idx,
                    step_id=f"step_{idx:03d}_transform_{mode or 'flip'}",
                    op_kind="transform",
                    mode=mode or "flip",
                    monotonicity="transform",
                    material=None,
                    params={
                        "direction": row.get("direction"),
                        "location_um": parse_length_um(row.get("location") or row.get("location_um")),
                        "length_um": parse_length_um(row.get("length") or row.get("length_um")),
                    },
                    line_no=ridx,
                    raw_cmd=_format_doe_desc(ridx, row),
                    cmd_signature=f"transform:{mode or 'flip'}",
                    source_origin="doe_layout",
                )
            )

    return ops
