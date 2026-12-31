# SPDX-License-Identifier: LicenseRef-MITNC-1.0
# Copyright (c) 2026 Aaron Fang
"""Interactive native-SVG & split-pane HTML viewer for flow2d (SProcess / DOE / Flow IR / TDR).

Features:
  - Left pane: interactive pure-vector SVG cross-section in exact `coord.ucs` physical microns
    (horizontal = y lateral um, vertical downward = x depth um) with:
      * Mouse-wheel zoom anchored at cursor + drag box-selection zoom + pan + reset view
      * Live mouse-hover physical coordinate readout (y, x in um) + hovered material name + crosshair
      * Manual CD measurement ruler (drag or click-click) with vertex snap, Shift horizontal/vertical
        lock, editable labels, persistent multi-ruler list, and CSV copy
      * Real TDR outline overlay toggle (when TDR comparison data is present) & contact-box overlays
  - Right pane: step inspector displaying exact SProcess Tcl command or DOE/Flow IR description,
    explicit 2D Boolean DSL formula, exposed lateral windows, etched/deposited metrics, per-material
    TDR IoU/Hausdorff/filtH breakdown, manual CD measurement table, and clickable full step list.
"""
from __future__ import annotations

import json
from html import escape
from pathlib import Path
from typing import Any

from shapely.geometry import GeometryCollection, Polygon, shape
from shapely.geometry.base import BaseGeometry

from ..boolean_engine.executor import iter_polygons


def _from_ucs_geojson(gj: dict[str, Any]) -> BaseGeometry:
    """Convert coord.ucs GeoJSON [x_depth, y_lateral] back to internal (y_lateral, x_depth)."""
    if not gj or (gj.get("type") == "GeometryCollection" and not gj.get("geometries")):
        return GeometryCollection()

    def swap_back(obj: Any) -> Any:
        if isinstance(obj, (list, tuple)):
            if len(obj) == 2 and isinstance(obj[0], (int, float)) and isinstance(obj[1], (int, float)):
                return [float(obj[1]), float(obj[0])]
            return [swap_back(x) for x in obj]
        return obj

    swapped = dict(gj)
    if "coordinates" in swapped:
        swapped["coordinates"] = swap_back(swapped["coordinates"])
    elif "geometries" in swapped:
        swapped["geometries"] = [
            {**g, "coordinates": swap_back(g["coordinates"])} if "coordinates" in g else g
            for g in swapped["geometries"]
        ]
    return shape(swapped).buffer(0)

MATERIAL_COLORS: dict[str, str] = {
    "Silicon": "#9ec5e8",
    "SiliconCarbide": "#7ea8cf",
    "GaN": "#89b8d4",
    "AlGaN": "#679fc2",
    "AlN": "#4b82a8",
    "Oxide": "#df95dc",
    "Nitride": "#ecc762",
    "Oxynitride": "#d8b468",
    "HfO2": "#c97ab8",
    "PolySilicon": "#4e9440",
    "Photoresist": "#e47e56",
    "Aluminum": "#95a1ad",
    "Copper": "#cc7a38",
    "Tungsten": "#5f6b76",
    "Titanium": "#7d8b99",
    "TiN": "#bfa262",
    "Nickel": "#a89f91",
    "Silver": "#cfd7df",
    "Polyimide": "#c89d7c",
    "PMD": "#d4a8e0",
}


def _color_for(mat: str) -> str:
    if mat in MATERIAL_COLORS:
        return MATERIAL_COLORS[mat]
    # Deterministic pastel fallback
    h = sum(ord(c) * (i + 1) for i, c in enumerate(mat)) % 360
    return f"hsl({h}, 42%, 68%)"


def _poly_to_svg_d(poly: Polygon) -> str:
    """Convert internal (y_lateral, x_depth) Shapely Polygon directly into SVG path `d`."""
    parts: list[str] = []
    for ring in [poly.exterior, *poly.interiors]:
        coords = list(ring.coords)
        if len(coords) < 3:
            continue
        seg = [f"M{coords[0][0]:.5g},{coords[0][1]:.5g}"]
        for yv, xv in coords[1:-1]:
            seg.append(f"L{yv:.5g},{xv:.5g}")
        seg.append("Z")
        parts.append("".join(seg))
    return " ".join(parts)


def _geom_to_paths_and_verts(geom: BaseGeometry) -> tuple[list[str], list[list[float]]]:
    """Extract SVG path strings (fill-rule=evenodd) and unique snap vertices [(y, x), ...]."""
    paths: list[str] = []
    verts: list[list[float]] = []
    seen: set[tuple[float, float]] = set()
    for poly in iter_polygons(geom):
        d = _poly_to_svg_d(poly)
        if d:
            paths.append(d)
        # Collect sharp/salient vertices for CD ruler snapping (subsample dense arcs gently)
        coords = list(poly.exterior.coords)[:-1]
        step = max(1, len(coords) // 160)
        for idx in range(0, len(coords), step):
            yv, xv = round(float(coords[idx][0]), 5), round(float(coords[idx][1]), 5)
            key = (yv, xv)
            if key not in seen:
                seen.add(key)
                verts.append([yv, xv])
    return paths, verts


def _write_standalone_svg(
    svg_path: Path,
    b_paths: dict[str, list[str]],
    t_paths: dict[str, list[str]] | None,
    view_box: tuple[float, float, float, float],
    contact_overlays: list[dict[str, Any]] | None = None,
) -> None:
    """Write a lightweight pure-vector standalone SVG archive for each step."""
    vx, vy, vw, vh = view_box
    lines = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="{vx:.5g} {vy:.5g} {vw:.5g} {vh:.5g}" width="900" height="700">',
        f'<rect x="{vx:.5g}" y="{vy:.5g}" width="{vw:.5g}" height="{vh:.5g}" fill="#f8fafc"/>',
        f'<line x1="{vx:.5g}" y1="0" x2="{vx + vw:.5g}" y2="0" stroke="#94a3b8" stroke-dasharray="4 3" stroke-width="0.8" vector-effect="non-scaling-stroke"/>',
    ]
    for mat, dlist in b_paths.items():
        col = _color_for(mat)
        for d in dlist:
            lines.append(
                f'<path d="{d}" fill="{col}" fill-opacity="0.92" fill-rule="evenodd" '
                f'stroke="#1e293b" stroke-width="0.9" vector-effect="non-scaling-stroke" data-mat="{escape(mat)}"/>'
            )
    if t_paths:
        for mat, dlist in t_paths.items():
            for d in dlist:
                lines.append(
                    f'<path d="{d}" fill="none" stroke="#06b6d4" stroke-width="1.2" '
                    f'stroke-dasharray="3 2" vector-effect="non-scaling-stroke" data-tdr="{escape(mat)}"/>'
                )
    if contact_overlays:
        for co in contact_overlays:
            bx = co.get("box_ucs")
            if not bx:
                continue
            col = "#16a34a" if co.get("passed") else "#dc2626"
            lines.append(
                f'<rect x="{bx["ylo"]:.5g}" y="{bx["xlo"]:.5g}" width="{bx["yhi"] - bx["ylo"]:.5g}" '
                f'height="{bx["xhi"] - bx["xlo"]:.5g}" fill="none" stroke="{col}" stroke-width="1.5" '
                f'stroke-dasharray="4 2" vector-effect="non-scaling-stroke"/>'
            )
    lines.append("</svg>")
    svg_path.write_text("\n".join(lines), encoding="utf-8")


def render_comparison_html(
    case_name: str,
    bool_steps_geojson: list[dict[str, Any]],
    tdr_steps_data: dict[str, Any] | None,
    compare_report: dict[str, Any] | None,
    out_dir: Path,
    zoom_x_max: float = 6.0,
    contact_overlays: list[dict[str, Any]] | None = None,
) -> Path:
    """Render interactive native-SVG split-pane HTML viewer + standalone per-step SVGs."""
    out_dir.mkdir(parents=True, exist_ok=True)

    tdr_by_id = {s["step_id"]: s for s in (tdr_steps_data or {}).get("steps", [])}
    tdr_by_idx = {int(s["step_index"]): s for s in (tdr_steps_data or {}).get("steps", []) if "step_index" in s}
    cmp_by_id = {s["step_id"]: s for s in (compare_report or {}).get("steps", [])}
    cmp_by_idx = {int(s["step_index"]): s for s in (compare_report or {}).get("steps", []) if "step_index" in s}

    # Global lateral bounds across all steps
    all_y: list[float] = []
    all_x_min: list[float] = []
    all_x_max: list[float] = []
    for st in bool_steps_geojson:
        for gj in st.get("regions_ucs", {}).values():
            g = _from_ucs_geojson(gj)
            if not g.is_empty:
                all_y.extend([g.bounds[0], g.bounds[2]])
                all_x_min.append(g.bounds[1])
                all_x_max.append(g.bounds[3])
    ylo_g = min(all_y) if all_y else 0.0
    yhi_g = max(all_y) if all_y else 1.0
    pad_y = max(0.08, 0.08 * (yhi_g - ylo_g))

    frames_payload: list[dict[str, Any]] = []
    all_mats: set[str] = set()
    has_any_tdr = False
    n_frames = len(bool_steps_geojson)

    for frame_idx, st in enumerate(bool_steps_geojson):
        sid = st["step_id"]
        sidx = int(st["step_index"])
        b_regs = {k: _from_ucs_geojson(v) for k, v in st.get("regions_ucs", {}).items()}
        ts = tdr_by_id.get(sid) or tdr_by_idx.get(sidx)
        t_regs = {k: _from_ucs_geojson(v) for k, v in ts["regions_ucs"].items()} if (ts and "regions_ucs" in ts) else None
        if t_regs:
            has_any_tdr = True

        # Per-step smart default viewport focusing on active surface region
        step_ys: list[float] = []
        step_xmins: list[float] = []
        step_xmaxs: list[float] = []
        for g in b_regs.values():
            if not g.is_empty:
                step_ys.extend([g.bounds[0], g.bounds[2]])
                step_xmins.append(g.bounds[1])
                step_xmaxs.append(g.bounds[3])
        if t_regs:
            for g in t_regs.values():
                if not g.is_empty:
                    step_ys.extend([g.bounds[0], g.bounds[2]])
                    step_xmins.append(g.bounds[1])
                    step_xmaxs.append(g.bounds[3])

        s_ylo = min(step_ys) if step_ys else ylo_g
        s_yhi = max(step_ys) if step_ys else yhi_g
        s_pad_y = max(0.05, 0.10 * max(s_yhi - s_ylo, 0.05))
        x_top_raw = min(step_xmins) if step_xmins else -1.0
        x_bot_raw = max(step_xmaxs) if step_xmaxs else zoom_x_max
        span_y = max(s_yhi - s_ylo, 0.05)
        pad_x = max(0.05, min(0.4, 0.12 * max(span_y, 0.2)))
        v_x0 = x_top_raw - pad_x
        v_x1 = min(x_bot_raw + pad_x, max(zoom_x_max, x_top_raw + max(2.5, 2.2 * span_y)))
        if v_x1 <= v_x0 + 0.02:
            v_x1 = v_x0 + max(0.5, span_y)
        default_vb = [round(s_ylo - s_pad_y, 6), round(v_x0, 6), round((s_yhi - s_ylo) + 2 * s_pad_y, 6), round(v_x1 - v_x0, 6)]
        full_vb = [round(s_ylo - s_pad_y, 6), round(x_top_raw - pad_x, 6), round((s_yhi - s_ylo) + 2 * s_pad_y, 6), round(max(0.1, (x_bot_raw - x_top_raw) + 2 * pad_x), 6)]

        b_paths: dict[str, list[str]] = {}
        snap_verts: list[list[float]] = []
        seen_v: set[tuple[float, float]] = set()
        for mat in sorted(b_regs.keys()):
            g = b_regs[mat]
            if g.is_empty:
                continue
            all_mats.add(mat)
            plist, vlist = _geom_to_paths_and_verts(g)
            if plist:
                b_paths[mat] = plist
            for yv, xv in vlist:
                key = (yv, xv)
                if key not in seen_v:
                    seen_v.add(key)
                    snap_verts.append([yv, xv])

        t_paths: dict[str, list[str]] | None = None
        if t_regs:
            t_paths = {}
            for mat in sorted(t_regs.keys()):
                g = t_regs[mat]
                if g.is_empty:
                    continue
                all_mats.add(mat)
                plist, _ = _geom_to_paths_and_verts(g)
                if plist:
                    t_paths[mat] = plist

        step_contacts = contact_overlays if (contact_overlays and frame_idx == n_frames - 1) else None
        svg_name = f"{sid}.svg"
        _write_standalone_svg(out_dir / svg_name, b_paths, t_paths, tuple(default_vb), step_contacts)

        c = cmp_by_id.get(sid) or cmp_by_idx.get(sidx) or {}
        frames_payload.append(
            {
                "step_index": sidx,
                "step_id": sid,
                "svg": svg_name,
                "cmd_signature": st.get("cmd_signature", ""),
                "raw_cmd": st.get("raw_cmd", ""),
                "boolean_verb": st.get("boolean_verb", ""),
                "boolean_formula": st.get("boolean_formula", ""),
                "source_origin": st.get("source_origin", ""),
                "stage_tag": st.get("stage_tag", ""),
                "note": st.get("note", ""),
                "params": st.get("params"),
                "bool_window": st.get("bool_window_um", []),
                "tdr_window": c.get("tdr_delta_window_um"),
                "bool_dx": st.get("bool_dx_um", 0.0),
                "tdr_dx": c.get("tdr_dx_um"),
                "added_area": st.get("added_area_by_mat", {}),
                "removed_area": st.get("removed_area_by_mat", {}),
                "monotonicity_ok": st.get("monotonicity_ok", True),
                "mean_iou": c.get("mean_iou"),
                "material_metrics": c.get("material_metrics"),
                "flip_x_shift_um": c.get("flip_x_shift_um"),
                "default_vb": default_vb,
                "full_vb": full_vb,
                "bool_paths": b_paths,
                "tdr_paths": t_paths,
                "snap_verts": snap_verts,
                "contacts": step_contacts,
            }
        )

    palette = {m: _color_for(m) for m in sorted(all_mats)}
    overall_iou = compare_report.get("overall_mean_iou") if compare_report else None
    eval_mode = compare_report.get("evaluation_mode", "raw_zero_tdr") if compare_report else "boolean_preview"
    diag_cal = compare_report.get("diagnostic_calibrated_iou") if compare_report else None
    subtitle = (
        f"RAW IoU: {overall_iou:.5f}" + (f" | Diag Cal: {diag_cal:.5f}" if diag_cal is not None else "") + f" ({eval_mode})"
        if overall_iou is not None
        else f"tcad-flow2d Interactive 2D Geometry Viewer ({len(frames_payload)} steps · coord.ucs)"
    )

    data_bundle = {
        "case_name": case_name,
        "subtitle": subtitle,
        "has_tdr": has_any_tdr,
        "palette": palette,
        "frames": frames_payload,
    }
    data_json = json.dumps(data_bundle, ensure_ascii=False).replace("</", "<\\/")

    html = _build_interactive_html(case_name, subtitle, data_json)
    html_path = out_dir / "review.html"
    html_path.write_text(html, encoding="utf-8")
    return html_path


def _build_interactive_html(case_name: str, subtitle: str, data_json: str) -> str:
    return f"""<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>{escape(case_name)} · tcad-flow2d Interactive 2D Process Viewer</title>
<style>
:root {{
  --bg: #0f172a;
  --panel: #111827;
  --card: #1e293b;
  --border: #334155;
  --text: #e2e8f0;
  --muted: #94a3b8;
  --accent: #38bdf8;
  --accent-bg: rgba(56, 189, 248, 0.16);
  --ok: #22c55e;
  --warn: #f59e0b;
  --err: #ef4444;
  --canvas-bg: #f8fafc;
}}
* {{ box-sizing: border-box; }}
html, body {{
  margin: 0; padding: 0; height: 100%; overflow: hidden;
  font: 13px/1.5 "Segoe UI", system-ui, -apple-system, sans-serif;
  background: var(--bg); color: var(--text);
}}
.app {{ display: flex; flex-direction: column; height: 100vh; }}
.bottombar {{
  display: flex; align-items: center; justify-content: space-between; gap: 12px;
  padding: 8px 14px; background: #0b1220; border-top: 1px solid var(--border);
  flex-shrink: 0; flex-wrap: wrap;
}}
.brand {{ display: flex; align-items: baseline; gap: 10px; }}
.brand h1 {{ margin: 0; font-size: 15px; font-weight: 600; color: #f8fafc; }}
.brand .sub {{ font-size: 12px; color: var(--accent); }}
.step-ctrl {{ display: flex; align-items: center; gap: 6px; }}
.tool-ctrl {{ display: flex; align-items: center; gap: 5px; flex-wrap: wrap; }}
button, select {{
  height: 28px; padding: 0 9px; border-radius: 5px;
  border: 1px solid var(--border); background: var(--card); color: var(--text);
  font-size: 12px; cursor: pointer;
}}
button:hover {{ border-color: var(--accent); }}
button.active {{ background: var(--accent-bg); border-color: var(--accent); color: #7dd3fc; font-weight: 600; }}
button:disabled {{ opacity: 0.4; cursor: not-allowed; }}
select {{ max-width: 260px; }}
.sep {{ width: 1px; height: 20px; background: var(--border); margin: 0 2px; }}

.main {{ display: flex; flex: 1; min-height: 0; }}

/* Left Pane: Interactive Device Viewport */
.left-pane {{
  flex: 1 1 65%; min-width: 420px; display: flex; flex-direction: column;
  background: #0b1220; border-right: 1px solid var(--border); position: relative;
}}
.viewport-wrap {{
  flex: 1; position: relative; overflow: hidden; background: var(--canvas-bg);
  user-select: none; cursor: crosshair;
}}
.viewport-wrap.mode-pan {{ cursor: grab; }}
.viewport-wrap.dragging {{ cursor: grabbing !important; }}
.viewport-wrap.mode-box {{ cursor: zoom-in; }}
.viewport-wrap.mode-measure {{ cursor: crosshair; }}
table.mini tr.selected-row {{ background: var(--accent-bg); }}
table.mini tr.ruler-row {{ cursor: pointer; }}
#svgRoot {{ width: 100%; height: 100%; display: block; }}

.hud-bar {{
  position: absolute; left: 10px; bottom: 10px;
  display: flex; gap: 12px; align-items: center; flex-wrap: wrap;
  padding: 5px 10px; border-radius: 6px;
  background: rgba(15, 23, 42, 0.88); color: #f1f5f9;
  font-family: ui-monospace, "Cascadia Code", Consolas, monospace; font-size: 12px;
  border: 1px solid rgba(148, 163, 184, 0.35); pointer-events: none;
}}
.hud-bar .kv b {{ color: #7dd3fc; font-weight: 600; }}
.hud-hint {{
  position: absolute; right: 10px; bottom: 10px;
  padding: 4px 8px; border-radius: 5px;
  background: rgba(15, 23, 42, 0.78); color: #cbd5e1; font-size: 11px;
  pointer-events: none;
}}
.legend-bar {{
  display: flex; align-items: center; gap: 10px; flex-wrap: wrap;
  padding: 6px 12px; background: #0f172a; border-top: 1px solid var(--border);
  font-size: 11.5px; color: var(--muted); flex-shrink: 0;
}}
.leg-item {{ display: inline-flex; align-items: center; gap: 5px; }}
.leg-swatch {{ width: 11px; height: 11px; border-radius: 2px; border: 1px solid rgba(255,255,255,0.25); }}

/* Right Pane: SProcess / DOE Code & Step Inspector */
.right-pane {{
  flex: 0 0 36%; min-width: 340px; max-width: 560px;
  display: flex; flex-direction: column; background: var(--panel); overflow-y: auto;
  padding: 12px; gap: 10px;
}}
.card {{
  background: var(--card); border: 1px solid var(--border); border-radius: 8px;
  padding: 10px 12px;
}}
.card-title {{
  display: flex; align-items: center; justify-content: space-between;
  font-size: 12px; font-weight: 600; color: #93c5fd; text-transform: uppercase;
  letter-spacing: 0.4px; margin-bottom: 7px;
}}
.step-head {{ display: flex; align-items: center; gap: 8px; flex-wrap: wrap; margin-bottom: 6px; }}
.badge {{
  display: inline-block; padding: 2px 7px; border-radius: 99px;
  font-size: 11px; font-weight: 600; background: #334155; color: #e2e8f0;
}}
.badge.add {{ background: rgba(34, 197, 94, 0.2); color: #4ade80; }}
.badge.sub {{ background: rgba(244, 63, 94, 0.2); color: #fb7185; }}
.badge.conv {{ background: rgba(245, 158, 11, 0.2); color: #fbbf24; }}
.badge.xform {{ background: rgba(168, 85, 247, 0.22); color: #c084fc; }}
.code-box {{
  background: #0b1220; border: 1px solid #263449; border-radius: 6px;
  padding: 8px 10px; margin: 4px 0 8px;
  font-family: ui-monospace, "Cascadia Code", Consolas, monospace;
  font-size: 12px; color: #f8fafc; white-space: pre-wrap; word-break: break-word;
}}
.code-box.bool {{ color: #7dd3fc; }}
.meta-grid {{
  display: grid; grid-template-columns: 1fr 1fr; gap: 6px 10px; font-size: 12px;
}}
.meta-kv span {{ color: var(--muted); display: block; font-size: 11px; }}
.meta-kv code {{ color: #f1f5f9; font-family: ui-monospace, Consolas, monospace; }}
table.mini {{
  width: 100%; border-collapse: collapse; font-size: 11.5px; margin-top: 6px;
}}
table.mini th, table.mini td {{
  border-bottom: 1px solid #2a374b; padding: 4px 5px; text-align: left;
}}
table.mini th {{ color: var(--muted); font-weight: 600; }}
.cd-input {{
  width: 78px; background: #0f172a; color: #f8fafc; border: 1px solid #334155;
  border-radius: 4px; padding: 2px 4px; font-size: 11.5px;
}}
.step-list {{
  max-height: 240px; overflow-y: auto; display: flex; flex-direction: column; gap: 3px;
}}
.step-row {{
  display: flex; align-items: center; gap: 8px; padding: 5px 7px; border-radius: 5px;
  cursor: pointer; font-size: 12px; border: 1px solid transparent;
}}
.step-row:hover {{ background: rgba(148, 163, 184, 0.1); }}
.step-row.active {{ background: var(--accent-bg); border-color: var(--accent); color: #f8fafc; }}
.step-row .idx {{ font-family: ui-monospace, monospace; color: var(--muted); width: 24px; flex-shrink: 0; }}
.step-row .sig {{ font-family: ui-monospace, monospace; font-size: 11.5px; flex: 1; overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }}
.step-row .iou {{ font-family: ui-monospace, monospace; font-size: 11px; color: #4ade80; }}
.chk-inline {{ display: inline-flex; align-items: center; gap: 4px; font-size: 11.5px; color: var(--muted); cursor: pointer; }}
</style>
</head>
<body>
<div class="app">
  <div class="main">
    <div class="left-pane">
      <div class="viewport-wrap mode-box" id="vpWrap">
        <svg id="svgRoot" xmlns="http://www.w3.org/2000/svg">
          <g id="gGrid"></g>
          <g id="gBool"></g>
          <g id="gTdr"></g>
          <g id="gContacts"></g>
          <g id="gRulers"></g>
          <g id="gOverlay"></g>
          <g id="gAxes"></g>
        </svg>
        <div class="hud-bar" id="hud">
          <span class="kv">y (lateral): <b id="hudY">—</b> μm</span>
          <span class="kv">x (depth UCS): <b id="hudX">—</b> μm</span>
          <span class="kv">Material: <b id="hudMat">Gas</b></span>
          <span class="kv">Zoom: <b id="hudZoom">1.0×</b></span>
        </div>
        <div class="hud-hint">Scroll to zoom · Right/Middle/Space-drag to pan · Select ruler & Delete · Ctrl+Z/Y Undo/Redo · Double-click to reset</div>
      </div>
      <div class="legend-bar" id="legendBar"></div>
    </div>

    <div class="right-pane">
      <div class="card">
        <div class="card-title">
          <span>Current Step · Process / DOE Description</span>
          <button id="btnCopyCmd" style="height:22px;font-size:11px;padding:0 7px">Copy Code</button>
        </div>
        <div class="step-head" id="stepHead"></div>
        <div style="font-size:11px;color:var(--muted)">Raw Command / Process Description</div>
        <div class="code-box" id="rawCmdBox"></div>
        <div id="doeMetaWrap" style="display:none">
          <div style="font-size:11px;color:var(--muted)">DOE / Flow IR Parameters</div>
          <div class="code-box" id="doeParamsBox" style="color:#cbd5e1;font-size:11.5px"></div>
        </div>
        <div style="font-size:11px;color:var(--muted)">2D Boolean DSL Expression</div>
        <div class="code-box bool" id="boolFormulaBox"></div>
        <div class="meta-grid" id="stepMetaGrid"></div>
      </div>

      <div class="card" id="tdrCard" style="display:none">
        <div class="card-title"><span>Reference Overlay Metrics</span><span id="stepIouBadge"></span></div>
        <div id="tdrTableWrap"></div>
      </div>

      <div class="card">
        <div class="card-title">
          <span>Manual CD Ruler</span>
          <div style="display:flex;gap:5px;align-items:center">
            <label class="chk-inline"><input type="checkbox" id="chkKeepRulers" checked>Persist</label>
            <button id="btnUndoRuler" title="Undo ruler change (Ctrl+Z)" style="height:22px;font-size:11px;padding:0 6px" disabled>Undo</button>
            <button id="btnRedoRuler" title="Redo ruler change (Ctrl+Y)" style="height:22px;font-size:11px;padding:0 6px" disabled>Redo</button>
            <button id="btnCopyRulers" style="height:22px;font-size:11px;padding:0 6px">Copy CSV</button>
            <button id="btnClearRulers" style="height:22px;font-size:11px;padding:0 6px">Clear</button>
          </div>
        </div>
        <div id="rulerListWrap" style="font-size:12px;color:var(--muted)">Switch to "Measure CD [M]", then drag or click two points on the cross-section. Select a ruler and press Delete to remove; Ctrl+Z/Y to undo/redo.</div>
      </div>

      <div class="card">
        <div class="card-title"><span>All Process Steps</span><span id="stepCountSpan"></span></div>
        <div class="step-list" id="stepList"></div>
      </div>
    </div>
  </div>

  <div class="bottombar">
    <div class="brand">
      <h1>{escape(case_name)}</h1>
      <span class="sub">{escape(subtitle)}</span>
    </div>
    <div class="step-ctrl">
      <button id="btnPrev" title="Previous step (←)">←</button>
      <button id="btnPlay" title="Auto play">▶</button>
      <button id="btnNext" title="Next step (→)">→</button>
      <select id="selStep"></select>
    </div>
    <div class="tool-ctrl">
      <button id="modeBox" class="active" title="Drag box zoom (Z)">Box Zoom [Z]</button>
      <button id="modePan" title="Drag to pan (P), or right-drag anytime">Pan [P]</button>
      <button id="modeMeasure" title="Drag or click two points to measure CD (M)">Measure CD [M]</button>
      <select id="selAxis" title="Axis constraint">
        <option value="free">Free</option>
        <option value="h">Horizontal Δy</option>
        <option value="v">Vertical Δx</option>
      </select>
      <button id="btnSnap" class="active" title="Snap to polygon vertices (S)">Snap [S]</button>
      <span class="sep"></span>
      <button id="btnZoomIn" title="Zoom in">+</button>
      <button id="btnZoomOut" title="Zoom out">−</button>
      <button id="btnReset" title="Reset to active zone (R)">Reset [R]</button>
      <button id="btnFull" title="Show full substrate height">Full Height</button>
      <button id="btnTdr" style="display:none" class="active" title="Toggle reference contour overlay">Overlay</button>
    </div>
  </div>
</div>

<script>
const BUNDLE = {data_json};
const FRAMES = BUNDLE.frames || [];
const PALETTE = BUNDLE.palette || {{}};

const svg = document.getElementById('svgRoot');
const vpWrap = document.getElementById('vpWrap');
const gGrid = document.getElementById('gGrid');
const gBool = document.getElementById('gBool');
const gTdr = document.getElementById('gTdr');
const gContacts = document.getElementById('gContacts');
const gRulers = document.getElementById('gRulers');
const gOverlay = document.getElementById('gOverlay');
const gAxes = document.getElementById('gAxes');

const selStep = document.getElementById('selStep');
const btnPrev = document.getElementById('btnPrev');
const btnNext = document.getElementById('btnNext');
const btnPlay = document.getElementById('btnPlay');
const btnTdr = document.getElementById('btnTdr');
const selAxis = document.getElementById('selAxis');
const chkKeepRulers = document.getElementById('chkKeepRulers');
const btnUndoRuler = document.getElementById('btnUndoRuler');
const btnRedoRuler = document.getElementById('btnRedoRuler');

const NS = 'http://www.w3.org/2000/svg';
function el(tag, attrs, parent) {{
  const node = document.createElementNS(NS, tag);
  for (const [k, v] of Object.entries(attrs || {{}})) node.setAttribute(k, String(v));
  if (parent) parent.appendChild(node);
  return node;
}}

let curIdx = 0;
let mode = 'box'; // 'box' | 'pan' | 'measure'
let snapEnabled = true;
let showTdr = BUNDLE.has_tdr;
let playTimer = null;
let view = {{ y0: 0, x0: 0, w: 2, h: 2 }}; // physical microns (y_lateral, x_depth)
let baseView = {{ y0: 0, x0: 0, w: 2, h: 2 }};
let userModifiedZoom = false;

// Drag interaction state
let drag = null; // {{ kind: 'box'|'pan'|'measure', startPt, curPt, startView, startClient }}
let pendingMeasureStart = null; // For click-click CD measurement
let rulers = []; // {{ id, stepIdx, label, y1, x1, y2, x2 }}
let rulerSeq = 1;
let selectedRulerId = null;
let rulerUndoStack = [];
let rulerRedoStack = [];
let spaceDown = false;

function cloneRulers(arr) {{
  return arr.map(r => ({{ ...r }}));
}}

function updateUndoRedoButtons() {{
  btnUndoRuler.disabled = rulerUndoStack.length === 0;
  btnRedoRuler.disabled = rulerRedoStack.length === 0;
}}

function commitRulerChange(mutator) {{
  rulerUndoStack.push(cloneRulers(rulers));
  if (rulerUndoStack.length > 100) rulerUndoStack.shift();
  rulerRedoStack = [];
  mutator();
  if (selectedRulerId != null && !rulers.some(r => r.id === selectedRulerId)) {{
    selectedRulerId = null;
  }}
  drawRulers();
}}

function undoRulers() {{
  if (!rulerUndoStack.length) return;
  rulerRedoStack.push(cloneRulers(rulers));
  rulers = rulerUndoStack.pop();
  if (selectedRulerId != null && !rulers.some(r => r.id === selectedRulerId)) {{
    selectedRulerId = null;
  }}
  drawRulers();
}}

function redoRulers() {{
  if (!rulerRedoStack.length) return;
  rulerUndoStack.push(cloneRulers(rulers));
  rulers = rulerRedoStack.pop();
  if (selectedRulerId != null && !rulers.some(r => r.id === selectedRulerId)) {{
    selectedRulerId = null;
  }}
  drawRulers();
}}

// Init UI
if (BUNDLE.has_tdr) btnTdr.style.display = 'inline-block';
document.getElementById('stepCountSpan').textContent = FRAMES.length + ' steps';

// Populate legend
const legendBar = document.getElementById('legendBar');
for (const [mat, col] of Object.entries(PALETTE)) {{
  const sp = document.createElement('span');
  sp.className = 'leg-item';
  sp.innerHTML = `<span class="leg-swatch" style="background:${{col}}"></span>${{mat}}`;
  legendBar.appendChild(sp);
}}

// Populate step dropdown & list
const stepList = document.getElementById('stepList');
FRAMES.forEach((f, i) => {{
  const opt = document.createElement('option');
  opt.value = i;
  opt.textContent = `${{String(f.step_index).padStart(2,'0')}} ${{f.cmd_signature}}` + (f.mean_iou != null ? ` (IoU=${{f.mean_iou.toFixed(3)}})` : '');
  selStep.appendChild(opt);

  const row = document.createElement('div');
  row.className = 'step-row';
  row.dataset.idx = i;
  row.innerHTML = `<span class="idx">#${{String(f.step_index).padStart(2,'0')}}</span><span class="sig">${{f.step_id}} · ${{f.cmd_signature}}</span>` +
    (f.mean_iou != null ? `<span class="iou">${{f.mean_iou.toFixed(3)}}</span>` : '');
  row.onclick = () => {{ stopPlay(); selectStep(i, false); }};
  stepList.appendChild(row);
}});

function setMode(m) {{
  mode = m;
  pendingMeasureStart = null;
  gOverlay.innerHTML = '';
  document.getElementById('modeBox').classList.toggle('active', m === 'box');
  document.getElementById('modePan').classList.toggle('active', m === 'pan');
  document.getElementById('modeMeasure').classList.toggle('active', m === 'measure');
  vpWrap.classList.remove('mode-box', 'mode-pan', 'mode-measure');
  vpWrap.classList.add('mode-' + m);
}}
document.getElementById('modeBox').onclick = () => setMode('box');
document.getElementById('modePan').onclick = () => setMode('pan');
document.getElementById('modeMeasure').onclick = () => setMode('measure');
document.getElementById('btnSnap').onclick = () => {{
  snapEnabled = !snapEnabled;
  document.getElementById('btnSnap').classList.toggle('active', snapEnabled);
}};
btnTdr.onclick = () => {{
  showTdr = !showTdr;
  btnTdr.classList.toggle('active', showTdr);
  gTdr.style.display = showTdr ? '' : 'none';
}};

// Aspect-preserving viewBox computation: keep 1:1 physical um/px in the SVG viewport
function fitViewToAspect(v) {{
  const rect = vpWrap.getBoundingClientRect();
  const rw = Math.max(rect.width, 100), rh = Math.max(rect.height, 100);
  const aspect = rw / rh;
  let w = Math.max(v.w, 1e-4), h = Math.max(v.h, 1e-4);
  const cy = v.y0 + w / 2, cx = v.x0 + h / 2;
  if (w / h > aspect) {{
    h = w / aspect;
  }} else {{
    w = h * aspect;
  }}
  return {{ y0: cy - w / 2, x0: cx - h / 2, w, h }};
}}

function applyView() {{
  const fv = fitViewToAspect(view);
  view = fv;
  svg.setAttribute('viewBox', `${{fv.y0}} ${{fv.x0}} ${{fv.w}} ${{fv.h}}`);
  const zoom = baseView.w / Math.max(fv.w, 1e-6);
  document.getElementById('hudZoom').textContent = zoom.toFixed(zoom >= 10 ? 0 : 1) + '×';
  drawGridAndAxes();
  drawContacts();
  drawRulers();
}}

function clientToPhys(clientX, clientY) {{
  const rect = svg.getBoundingClientRect();
  const u = (clientX - rect.left) / Math.max(rect.width, 1);
  const v = (clientY - rect.top) / Math.max(rect.height, 1);
  return {{ y: view.y0 + u * view.w, x: view.x0 + v * view.h }};
}}

function physToPxScale() {{
  const rect = svg.getBoundingClientRect();
  return Math.max(rect.width, 1) / Math.max(view.w, 1e-6);
}}

function niceStep(range, targetTicks) {{
  const rough = range / Math.max(targetTicks, 2);
  const pow = Math.pow(10, Math.floor(Math.log10(Math.max(rough, 1e-9))));
  const norm = rough / pow;
  const mult = norm < 1.5 ? 1 : (norm < 3.5 ? 2 : (norm < 7.5 ? 5 : 10));
  return mult * pow;
}}

function fmtNum(v, step) {{
  const dec = Math.max(0, Math.min(5, -Math.floor(Math.log10(Math.max(step, 1e-6))) + 1));
  return Number(v.toFixed(dec)).toString();
}}

function drawGridAndAxes() {{
  gGrid.innerHTML = '';
  gAxes.innerHTML = '';
  const pxPerUm = physToPxScale();
  const rect = svg.getBoundingClientRect();
  const yStep = niceStep(view.w, Math.floor(rect.width / 95));
  const xStep = niceStep(view.h, Math.floor(rect.height / 75));
  const fontUm = 11 / pxPerUm;

  // Vertical grid lines (y lateral)
  const yStart = Math.ceil(view.y0 / yStep) * yStep;
  for (let y = yStart; y <= view.y0 + view.w; y += yStep) {{
    el('line', {{ x1: y, y1: view.x0, x2: y, y2: view.x0 + view.h, stroke: '#e2e8f0', 'stroke-width': 0.8, 'vector-effect': 'non-scaling-stroke' }}, gGrid);
    const t = el('text', {{ x: y + 3 / pxPerUm, y: view.x0 + 14 / pxPerUm, fill: '#475569', 'font-size': fontUm, 'font-family': 'ui-monospace, monospace' }}, gAxes);
    t.textContent = fmtNum(y, yStep);
  }}
  // Horizontal grid lines (x depth UCS)
  const xStart = Math.ceil(view.x0 / xStep) * xStep;
  for (let x = xStart; x <= view.x0 + view.h; x += xStep) {{
    el('line', {{ x1: view.y0, y1: x, x2: view.y0 + view.w, y2: x, stroke: '#e2e8f0', 'stroke-width': 0.8, 'vector-effect': 'non-scaling-stroke' }}, gGrid);
    const t = el('text', {{ x: view.y0 + 4 / pxPerUm, y: x - 3 / pxPerUm, fill: '#475569', 'font-size': fontUm, 'font-family': 'ui-monospace, monospace' }}, gAxes);
    t.textContent = fmtNum(x, xStep);
  }}
  // x = 0 wafer datum reference line
  if (0 >= view.x0 && 0 <= view.x0 + view.h) {{
    el('line', {{ x1: view.y0, y1: 0, x2: view.y0 + view.w, y2: 0, stroke: '#64748b', 'stroke-dasharray': '5 4', 'stroke-width': 1.0, 'vector-effect': 'non-scaling-stroke' }}, gGrid);
  }}
}}

function findSnapVertex(pt) {{
  if (!snapEnabled) return {{ y: pt.y, x: pt.x, snapped: false }};
  const f = FRAMES[curIdx];
  if (!f || !f.snap_verts) return {{ y: pt.y, x: pt.x, snapped: false }};
  const threshUm = 10 / physToPxScale();
  const thresh2 = threshUm * threshUm;
  let best = null, bestD2 = thresh2;
  for (const [vy, vx] of f.snap_verts) {{
    const dy = vy - pt.y, dx = vx - pt.x;
    const d2 = dy * dy + dx * dx;
    if (d2 < bestD2) {{ bestD2 = d2; best = [vy, vx]; }}
  }}
  return best ? {{ y: best[0], x: best[1], snapped: true }} : {{ y: pt.y, x: pt.x, snapped: false }};
}}

function constrainMeasurePt(start, rawPt, shiftKey) {{
  let axis = selAxis.value;
  if (shiftKey && axis === 'free') {{
    axis = Math.abs(rawPt.y - start.y) >= Math.abs(rawPt.x - start.x) ? 'h' : 'v';
  }}
  if (axis === 'h') return {{ y: rawPt.y, x: start.x }};
  if (axis === 'v') return {{ y: start.y, x: rawPt.x }};
  return rawPt;
}}

function renderRulerSvg(r, parent, isTemp, isSelected) {{
  const px = physToPxScale();
  const col = isTemp ? '#f59e0b' : (isSelected ? '#0284c7' : '#dc2626');
  const tick = 5 / px;
  const dy = r.y2 - r.y1, dx = r.x2 - r.x1;
  const dist = Math.hypot(dy, dx);
  const nx = dist > 1e-9 ? -dx / dist : 0;
  const ny = dist > 1e-9 ? dy / dist : 1;

  const container = isTemp ? parent : el('g', {{ class: 'ruler-item', 'data-rid': r.id, style: 'cursor:pointer' }}, parent);
  if (!isTemp) {{
    // Wide transparent hit area for easy click selection
    el('line', {{ x1: r.y1, y1: r.x1, x2: r.y2, y2: r.x2, stroke: 'transparent', 'stroke-width': 14, 'vector-effect': 'non-scaling-stroke' }}, container);
  }}
  if (isSelected) {{
    el('line', {{ x1: r.y1, y1: r.x1, x2: r.y2, y2: r.x2, stroke: 'rgba(56,189,248,0.45)', 'stroke-width': 6.5, 'vector-effect': 'non-scaling-stroke' }}, container);
  }}
  el('line', {{ x1: r.y1, y1: r.x1, x2: r.y2, y2: r.x2, stroke: col, 'stroke-width': isTemp ? 1.6 : (isSelected ? 2.4 : 1.8), 'stroke-dasharray': isTemp ? '4 2' : '', 'vector-effect': 'non-scaling-stroke' }}, container);
  // End ticks
  el('line', {{ x1: r.y1 - nx * tick, y1: r.x1 - ny * tick, x2: r.y1 + nx * tick, y2: r.x1 + ny * tick, stroke: col, 'stroke-width': isSelected ? 2.2 : 1.6, 'vector-effect': 'non-scaling-stroke' }}, container);
  el('line', {{ x1: r.y2 - nx * tick, y1: r.x2 - ny * tick, x2: r.y2 + nx * tick, y2: r.x2 + ny * tick, stroke: col, 'stroke-width': isSelected ? 2.2 : 1.6, 'vector-effect': 'non-scaling-stroke' }}, container);
  el('circle', {{ cx: r.y1, cy: r.x1, r: (isSelected ? 3.8 : 2.8) / px, fill: col }}, container);
  el('circle', {{ cx: r.y2, cy: r.x2, r: (isSelected ? 3.8 : 2.8) / px, fill: col }}, container);

  const absDy = Math.abs(dy), absDx = Math.abs(dx);
  let txt = '';
  if (absDx < 1e-5) txt = `Δy=${{absDy.toFixed(4)}} μm`;
  else if (absDy < 1e-5) txt = `Δx=${{absDx.toFixed(4)}} μm`;
  else txt = `L=${{dist.toFixed(4)}} (Δy=${{absDy.toFixed(3)}}, Δx=${{absDx.toFixed(3)}}) μm`;
  if (r.label) txt = `${{r.label}}: ${{txt}}`;

  const my = (r.y1 + r.y2) / 2, mx = (r.x1 + r.x2) / 2;
  const fs = 11.5 / px;
  const charPx = Array.from(txt).reduce((acc, ch) => acc + (ch.charCodeAt(0) > 127 ? 12.2 : 7.0), 0);
  const estW = (charPx + 12) / px;
  const estH = 18 / px;
  const ly = my + 6 / px, lx = mx - estH - 4 / px;
  el('rect', {{ x: ly - estW / 2, y: lx, width: estW, height: estH, rx: 3 / px, fill: isSelected ? 'rgba(2,132,199,0.94)' : 'rgba(15,23,42,0.9)', stroke: isSelected ? '#e0f2fe' : col, 'stroke-width': isSelected ? 1.5 : 1, 'vector-effect': 'non-scaling-stroke' }}, container);
  const tNode = el('text', {{ x: ly, y: lx + estH - 5 / px, fill: '#f8fafc', 'font-size': fs, 'text-anchor': 'middle', 'font-family': 'ui-monospace, Consolas, monospace' }}, container);
  tNode.textContent = txt;

  if (!isTemp) {{
    container.addEventListener('mousedown', (ev) => {{
      if (ev.button !== 0) return;
      ev.stopPropagation();
      selectedRulerId = r.id;
      drawRulers();
    }});
  }}
}}

function drawContacts() {{
  gContacts.innerHTML = '';
  const f = FRAMES[curIdx];
  if (!f || !f.contacts) return;
  const px = physToPxScale();
  const fs = 11 / px;
  for (const co of f.contacts) {{
    const bx = co.box_ucs;
    if (!bx) continue;
    const col = co.passed ? '#16a34a' : '#dc2626';
    el('rect', {{
      x: bx.ylo, y: bx.xlo, width: bx.yhi - bx.ylo, height: bx.xhi - bx.xlo,
      fill: co.passed ? 'rgba(22,163,74,0.10)' : 'rgba(220,38,38,0.12)',
      stroke: col, 'stroke-width': 1.6, 'stroke-dasharray': '5 3',
      'vector-effect': 'non-scaling-stroke', 'pointer-events': 'none'
    }}, gContacts);
    const lbl = `${{co.name}} (${{co.passed ? 'OK' : 'MISS'}})`;
    const cy = 0.5 * (bx.ylo + bx.yhi);
    const cx = 0.5 * (bx.xlo + bx.xhi);
    const estW = (lbl.length * 6.8 + 10) / px;
    const estH = 16 / px;
    el('rect', {{
      x: cy - estW / 2, y: cx - estH / 2, width: estW, height: estH, rx: 2.5 / px,
      fill: 'rgba(255,255,255,0.88)', stroke: col, 'stroke-width': 0.9,
      'vector-effect': 'non-scaling-stroke', 'pointer-events': 'none'
    }}, gContacts);
    const tn = el('text', {{
      x: cy, y: cx + 4 / px, fill: col, 'font-size': fs, 'font-weight': '600',
      'text-anchor': 'middle', 'font-family': 'ui-monospace, Consolas, monospace', 'pointer-events': 'none'
    }}, gContacts);
    tn.textContent = lbl;
  }}
}}

function drawRulers() {{
  gRulers.innerHTML = '';
  const keep = chkKeepRulers.checked;
  for (const r of rulers) {{
    if (!keep && r.stepIdx !== curIdx) continue;
    renderRulerSvg(r, gRulers, false, r.id === selectedRulerId);
  }}
  renderRulerTable();
  updateUndoRedoButtons();
}}

function renderRulerTable() {{
  const wrap = document.getElementById('rulerListWrap');
  const keep = chkKeepRulers.checked;
  const vis = rulers.filter(r => keep || r.stepIdx === curIdx);
  if (!vis.length) {{
    wrap.innerHTML = 'Switch to "Measure CD [M]", then drag or click two points on the cross-section. Select a ruler and press Delete to remove; Ctrl+Z/Y to undo/redo.';
    return;
  }}
  let html = '<table class="mini"><tr><th>Label</th><th>Δy (μm)</th><th>Δx (μm)</th><th>L (μm)</th><th></th></tr>';
  for (const r of vis) {{
    const dy = Math.abs(r.y2 - r.y1), dx = Math.abs(r.x2 - r.x1), L = Math.hypot(dy, dx);
    const selCls = r.id === selectedRulerId ? 'ruler-row selected-row' : 'ruler-row';
    html += `<tr class="${{selCls}}" data-row-rid="${{r.id}}"><td><input class="cd-input" data-rid="${{r.id}}" value="${{r.label.replace(/"/g,'&quot;')}}"></td>` +
      `<td><code>${{dy.toFixed(4)}}</code></td><td><code>${{dx.toFixed(4)}}</code></td><td><code>${{L.toFixed(4)}}</code></td>` +
      `<td><button data-del="${{r.id}}" style="height:20px;padding:0 5px;font-size:11px">×</button></td></tr>`;
  }}
  html += '</table>';
  wrap.innerHTML = html;
  wrap.querySelectorAll('tr[data-row-rid]').forEach(tr => {{
    tr.onclick = (ev) => {{
      if (ev.target && (ev.target.tagName === 'INPUT' || ev.target.tagName === 'BUTTON')) return;
      selectedRulerId = +tr.dataset.rowRid;
      drawRulers();
    }};
  }});
  wrap.querySelectorAll('input[data-rid]').forEach(inp => {{
    inp.onchange = () => {{
      const rid = +inp.dataset.rid;
      const newVal = inp.value;
      commitRulerChange(() => {{
        const item = rulers.find(x => x.id === rid);
        if (item) item.label = newVal;
      }});
    }};
  }});
  wrap.querySelectorAll('button[data-del]').forEach(btn => {{
    btn.onclick = (ev) => {{
      ev.stopPropagation();
      const rid = +btn.dataset.del;
      commitRulerChange(() => {{
        rulers = rulers.filter(x => x.id !== rid);
      }});
    }};
  }});
}}

chkKeepRulers.onchange = drawRulers;
btnUndoRuler.onclick = undoRulers;
btnRedoRuler.onclick = redoRulers;
document.getElementById('btnClearRulers').onclick = () => {{
  if (!rulers.length) return;
  commitRulerChange(() => {{ rulers = []; selectedRulerId = null; }});
}};
document.getElementById('btnCopyRulers').onclick = () => {{
  const lines = ['label,step_index,y1_um,x1_um,y2_um,x2_um,dy_um,dx_um,dist_um'];
  for (const r of rulers) {{
    const dy = Math.abs(r.y2 - r.y1), dx = Math.abs(r.x2 - r.x1), L = Math.hypot(dy, dx);
    lines.push(`${{r.label}},${{FRAMES[r.stepIdx].step_index}},${{r.y1.toFixed(5)}},${{r.x1.toFixed(5)}},${{r.y2.toFixed(5)}},${{r.x2.toFixed(5)}},${{dy.toFixed(5)}},${{dx.toFixed(5)}},${{L.toFixed(5)}}`);
  }}
  navigator.clipboard?.writeText(lines.join('\\n'));
}};

function selectStep(idx, resetZoom) {{
  if (!FRAMES.length) return;
  curIdx = Math.max(0, Math.min(FRAMES.length - 1, idx));
  const f = FRAMES[curIdx];
  selStep.value = curIdx;
  btnPrev.disabled = curIdx === 0;
  btnNext.disabled = curIdx === FRAMES.length - 1;

  // Render Boolean polygons
  gBool.innerHTML = '';
  for (const [mat, dlist] of Object.entries(f.bool_paths || {{}})) {{
    const col = PALETTE[mat] || '#94a3b8';
    for (const d of dlist) {{
      el('path', {{
        d, fill: col, 'fill-opacity': 0.92, 'fill-rule': 'evenodd',
        stroke: '#1e293b', 'stroke-width': 0.9, 'vector-effect': 'non-scaling-stroke',
        'data-mat': mat
      }}, gBool);
    }}
  }}

  // Render TDR overlay
  gTdr.innerHTML = '';
  if (f.tdr_paths) {{
    for (const [mat, dlist] of Object.entries(f.tdr_paths)) {{
      for (const d of dlist) {{
        el('path', {{
          d, fill: 'none', stroke: '#06b6d4', 'stroke-width': 1.3, 'stroke-dasharray': '4 2',
          'vector-effect': 'non-scaling-stroke', 'pointer-events': 'none'
        }}, gTdr);
      }}
    }}
  }}
  gTdr.style.display = showTdr ? '' : 'none';

  // Update viewBox (also draws grid, contacts, rulers)
  const vb = f.default_vb;
  baseView = {{ y0: vb[0], x0: vb[1], w: vb[2], h: vb[3] }};
  if (resetZoom || !userModifiedZoom) {{
    view = {{ ...baseView }};
    userModifiedZoom = false;
  }}
  applyView();

  // Update Right Panel
  const verb = (f.boolean_verb || '').toUpperCase();
  const vCls = verb === 'ADD' ? 'add' : (verb === 'SUBTRACT' ? 'sub' : (verb === 'CONVERT_GROW' ? 'conv' : 'xform'));
  document.getElementById('stepHead').innerHTML =
    `<span class="badge">#${{String(f.step_index).padStart(2,'0')}}</span>` +
    `<span class="badge ${{vCls}}">${{verb || f.cmd_signature}}</span>` +
    `<code style="font-size:12px;color:#f8fafc">${{f.step_id}}</code>` +
    (f.stage_tag ? `<span class="badge">${{f.stage_tag}}</span>` : '') +
    `<span class="badge" style="background:${{f.monotonicity_ok ? 'rgba(34,197,94,0.18)' : 'rgba(239,68,68,0.2)'}};color:${{f.monotonicity_ok ? '#4ade80' : '#f87171'}}">${{f.monotonicity_ok ? 'Monotonic ✅' : 'Non-monotonic ⚠'}}</span>`;

  document.getElementById('rawCmdBox').textContent = f.raw_cmd || '(no raw command)';
  document.getElementById('boolFormulaBox').textContent = f.boolean_formula || '';

  const doeWrap = document.getElementById('doeMetaWrap');
  const hasDoeDetail = (f.note && f.note.length > 0) || (f.params && Object.keys(f.params).length > 0);
  if (hasDoeDetail) {{
    doeWrap.style.display = '';
    const lines = [];
    if (f.source_origin) lines.push(`source: ${{f.source_origin}}`);
    if (f.note) lines.push(`note: ${{f.note}}`);
    if (f.params) lines.push(JSON.stringify(f.params, null, 2));
    document.getElementById('doeParamsBox').textContent = lines.join('\\n');
  }} else {{
    doeWrap.style.display = 'none';
  }}

  const fmtMap = (obj) => {{
    if (!obj || !Object.keys(obj).length) return '0';
    return Object.entries(obj).map(([k, v]) => `${{k}}:${{Number(v).toFixed(4)}}`).join(', ');
  }};
  const fmtWin = (w) => (!w || !w.length) ? '—' : w.map(p => `[${{Number(p[0]).toFixed(3)}}, ${{Number(p[1]).toFixed(3)}}]`).join(' ∪ ');
  document.getElementById('stepMetaGrid').innerHTML =
    `<div class="meta-kv"><span>Exposed Window y (μm)</span><code>${{fmtWin(f.bool_window)}}</code></div>` +
    `<div class="meta-kv"><span>Vertical Size Δx (μm)</span><code>${{Number(f.bool_dx || 0).toFixed(4)}}${{f.tdr_dx != null ? ' (Ref: ' + Number(f.tdr_dx).toFixed(4) + ')' : ''}}</code></div>` +
    `<div class="meta-kv"><span>Added Area (μm²)</span><code>${{fmtMap(f.added_area)}}</code></div>` +
    `<div class="meta-kv"><span>Removed Area (μm²)</span><code>${{fmtMap(f.removed_area)}}</code></div>`;

  // TDR metrics card
  const tdrCard = document.getElementById('tdrCard');
  if (f.material_metrics) {{
    tdrCard.style.display = '';
    document.getElementById('stepIouBadge').textContent = f.mean_iou != null ? `Mean IoU = ${{f.mean_iou.toFixed(4)}}` : '';
    let thtml = '<table class="mini"><tr><th>Material</th><th>Ref</th><th>Bool</th><th>IoU</th><th>Haus</th><th>filtH</th></tr>';
    for (const [m, mm] of Object.entries(f.material_metrics)) {{
      const h = mm.hausdorff_um != null ? mm.hausdorff_um.toFixed(4) : '—';
      const fh = mm.sliver_filtered_hausdorff_um != null ? mm.sliver_filtered_hausdorff_um.toFixed(4) : h;
      thtml += `<tr><td>${{m}}</td><td>${{mm.tdr_area_um2.toFixed(4)}}</td><td>${{mm.bool_area_um2.toFixed(4)}}</td>` +
        `<td style="color:${{mm.iou >= 0.95 ? '#4ade80' : '#fbbf24'}}">${{mm.iou.toFixed(4)}}</td><td>${{h}}</td><td>${{fh}}</td></tr>`;
    }}
    thtml += '</table>';
    document.getElementById('tdrTableWrap').innerHTML = thtml;
  }} else {{
    tdrCard.style.display = 'none';
  }}

  // Highlight active row in step list
  stepList.querySelectorAll('.step-row').forEach(r => {{
    const isAct = +r.dataset.idx === curIdx;
    r.classList.toggle('active', isAct);
    if (isAct) r.scrollIntoView({{ block: 'nearest' }});
  }});
}}

// Mouse Wheel Zoom (anchored at cursor physical coordinate)
vpWrap.addEventListener('wheel', (e) => {{
  e.preventDefault();
  const pt = clientToPhys(e.clientX, e.clientY);
  const factor = e.deltaY < 0 ? (1 / 1.22) : 1.22;
  const newW = Math.max(1e-3, Math.min(500, view.w * factor));
  const newH = Math.max(1e-3, Math.min(500, view.h * factor));
  const u = (pt.y - view.y0) / view.w;
  const v = (pt.x - view.x0) / view.h;
  view = {{ y0: pt.y - u * newW, x0: pt.x - v * newH, w: newW, h: newH }};
  userModifiedZoom = true;
  applyView();
}}, {{ passive: false }});

// Disable native context menu on viewport so right-click drag pans smoothly
vpWrap.addEventListener('contextmenu', (e) => e.preventDefault());

// Mouse Down / Move / Up for Box Zoom, Pan (Right/Middle/Space/PanMode), and Manual CD Ruler
vpWrap.addEventListener('mousedown', (e) => {{
  if (e.button === 2 || e.button === 1 || (e.button === 0 && (mode === 'pan' || spaceDown))) {{
    e.preventDefault();
    drag = {{ kind: 'pan', startClient: {{ x: e.clientX, y: e.clientY }}, startView: {{ ...view }} }};
    vpWrap.classList.add('dragging');
    return;
  }}
  if (e.button !== 0) return;
  if (selectedRulerId != null) {{
    selectedRulerId = null;
    drawRulers();
  }}
  const rawPt = clientToPhys(e.clientX, e.clientY);
  if (mode === 'box') {{
    drag = {{ kind: 'box', startPt: rawPt, curPt: rawPt }};
  }} else if (mode === 'measure') {{
    const sp = findSnapVertex(rawPt);
    if (pendingMeasureStart) {{
      const endPt = constrainMeasurePt(pendingMeasureStart, sp, e.shiftKey);
      const distPx = Math.hypot(endPt.y - pendingMeasureStart.y, endPt.x - pendingMeasureStart.x) * physToPxScale();
      if (distPx > 3) {{
        const newId = rulerSeq++;
        const p0 = pendingMeasureStart;
        commitRulerChange(() => {{
          rulers.push({{
            id: newId,
            stepIdx: curIdx,
            label: `CD${{rulers.length + 1}}`,
            y1: p0.y, x1: p0.x,
            y2: endPt.y, x2: endPt.x,
          }});
          selectedRulerId = newId;
        }});
      }}
      pendingMeasureStart = null;
      gOverlay.innerHTML = '';
      return;
    }}
    drag = {{ kind: 'measure', startPt: sp, curPt: sp }};
  }}
}});

vpWrap.addEventListener('mouseleave', () => {{
  if (!drag && !pendingMeasureStart) gOverlay.innerHTML = '';
}});

window.addEventListener('mousemove', (e) => {{
  const rect = vpWrap.getBoundingClientRect();
  const inside = e.clientX >= rect.left && e.clientX <= rect.right && e.clientY >= rect.top && e.clientY <= rect.bottom;
  if (inside) {{
    const pt = clientToPhys(e.clientX, e.clientY);
    const sp = mode === 'measure' ? findSnapVertex(pt) : {{ y: pt.y, x: pt.x, snapped: false }};
    document.getElementById('hudY').textContent = sp.y.toFixed(4);
    document.getElementById('hudX').textContent = sp.x.toFixed(4);
    const target = document.elementFromPoint(e.clientX, e.clientY);
    const mat = target && target.dataset && target.dataset.mat ? target.dataset.mat : 'Gas';
    document.getElementById('hudMat').textContent = mat;

    // Draw crosshair & snap ring when not panning
    if (!drag || drag.kind !== 'pan') {{
      gOverlay.innerHTML = '';
      el('line', {{ x1: sp.y, y1: view.x0, x2: sp.y, y2: view.x0 + view.h, stroke: 'rgba(14,165,233,0.35)', 'stroke-width': 0.8, 'stroke-dasharray': '3 3', 'vector-effect': 'non-scaling-stroke', 'pointer-events': 'none' }}, gOverlay);
      el('line', {{ x1: view.y0, y1: sp.x, x2: view.y0 + view.w, y2: sp.x, stroke: 'rgba(14,165,233,0.35)', 'stroke-width': 0.8, 'stroke-dasharray': '3 3', 'vector-effect': 'non-scaling-stroke', 'pointer-events': 'none' }}, gOverlay);
      if (sp.snapped) {{
        const px = physToPxScale();
        el('circle', {{ cx: sp.y, cy: sp.x, r: 5 / px, fill: 'none', stroke: '#16a34a', 'stroke-width': 1.8, 'vector-effect': 'non-scaling-stroke', 'pointer-events': 'none' }}, gOverlay);
      }}
      if (pendingMeasureStart && !drag) {{
        const endPt = constrainMeasurePt(pendingMeasureStart, sp, e.shiftKey);
        renderRulerSvg({{ y1: pendingMeasureStart.y, x1: pendingMeasureStart.x, y2: endPt.y, x2: endPt.x, label: '' }}, gOverlay, true);
      }}
    }}
  }}

  if (!drag) return;
  if (drag.kind === 'pan') {{
    const px = physToPxScale();
    const dyUm = (e.clientX - drag.startClient.x) / px;
    const dxUm = (e.clientY - drag.startClient.y) / px;
    view = {{ ...drag.startView, y0: drag.startView.y0 - dyUm, x0: drag.startView.x0 - dxUm }};
    userModifiedZoom = true;
    applyView();
  }} else if (drag.kind === 'box') {{
    drag.curPt = clientToPhys(e.clientX, e.clientY);
    const y0 = Math.min(drag.startPt.y, drag.curPt.y), x0 = Math.min(drag.startPt.x, drag.curPt.x);
    const w = Math.abs(drag.curPt.y - drag.startPt.y), h = Math.abs(drag.curPt.x - drag.startPt.x);
    el('rect', {{ x: y0, y: x0, width: w, height: h, fill: 'rgba(56,189,248,0.16)', stroke: '#0284c7', 'stroke-width': 1.5, 'stroke-dasharray': '4 2', 'vector-effect': 'non-scaling-stroke', 'pointer-events': 'none' }}, gOverlay);
  }} else if (drag.kind === 'measure') {{
    const raw = clientToPhys(e.clientX, e.clientY);
    const sp = findSnapVertex(raw);
    drag.curPt = constrainMeasurePt(drag.startPt, sp, e.shiftKey);
    renderRulerSvg({{ y1: drag.startPt.y, x1: drag.startPt.x, y2: drag.curPt.y, x2: drag.curPt.x, label: '' }}, gOverlay, true);
  }}
}});

window.addEventListener('mouseup', (e) => {{
  if (!drag) return;
  const d = drag;
  drag = null;
  vpWrap.classList.remove('dragging');
  gOverlay.innerHTML = '';

  if (d.kind === 'box') {{
    const w = Math.abs(d.curPt.y - d.startPt.y), h = Math.abs(d.curPt.x - d.startPt.x);
    if (w * physToPxScale() > 8 && h * physToPxScale() > 8) {{
      view = {{ y0: Math.min(d.startPt.y, d.curPt.y), x0: Math.min(d.startPt.x, d.curPt.x), w, h }};
      userModifiedZoom = true;
      applyView();
    }}
  }} else if (d.kind === 'measure') {{
    const distPx = Math.hypot(d.curPt.y - d.startPt.y, d.curPt.x - d.startPt.x) * physToPxScale();
    if (distPx > 4) {{
      const newId = rulerSeq++;
      commitRulerChange(() => {{
        rulers.push({{
          id: newId,
          stepIdx: curIdx,
          label: `CD${{rulers.length + 1}}`,
          y1: d.startPt.y, x1: d.startPt.x,
          y2: d.curPt.y, x2: d.curPt.x,
        }});
        selectedRulerId = newId;
      }});
    }} else {{
      // Single click -> anchor start point for click-click measurement
      pendingMeasureStart = d.startPt;
    }}
  }}
}});

vpWrap.addEventListener('dblclick', () => {{
  userModifiedZoom = false;
  view = {{ ...baseView }};
  applyView();
}});

// Toolbar buttons
document.getElementById('btnZoomIn').onclick = () => {{
  const cy = view.y0 + view.w / 2, cx = view.x0 + view.h / 2;
  view = {{ y0: cy - view.w / 2.6, x0: cx - view.h / 2.6, w: view.w / 1.3, h: view.h / 1.3 }};
  userModifiedZoom = true; applyView();
}};
document.getElementById('btnZoomOut').onclick = () => {{
  const cy = view.y0 + view.w / 2, cx = view.x0 + view.h / 2;
  view = {{ y0: cy - view.w * 0.65, x0: cx - view.h * 0.65, w: view.w * 1.3, h: view.h * 1.3 }};
  userModifiedZoom = true; applyView();
}};
document.getElementById('btnReset').onclick = () => {{ userModifiedZoom = false; view = {{ ...baseView }}; applyView(); }};
document.getElementById('btnFull').onclick = () => {{
  const f = FRAMES[curIdx];
  if (!f) return;
  const vb = f.full_vb;
  view = {{ y0: vb[0], x0: vb[1], w: vb[2], h: vb[3] }};
  userModifiedZoom = true; applyView();
}};
document.getElementById('btnCopyCmd').onclick = () => {{
  const f = FRAMES[curIdx];
  if (f) navigator.clipboard?.writeText(f.raw_cmd || '');
}};

// Step controls & playback
function stopPlay() {{ clearInterval(playTimer); playTimer = null; btnPlay.textContent = '▶'; }}
selStep.onchange = () => {{ stopPlay(); selectStep(+selStep.value, false); }};
btnPrev.onclick = () => {{ stopPlay(); selectStep(curIdx - 1, false); }};
btnNext.onclick = () => {{ stopPlay(); selectStep(curIdx + 1, false); }};
btnPlay.onclick = () => {{
  if (playTimer) {{ stopPlay(); return; }}
  if (curIdx === FRAMES.length - 1) selectStep(0, false);
  btnPlay.textContent = 'Ⅱ';
  playTimer = setInterval(() => {{
    if (curIdx >= FRAMES.length - 1) {{ stopPlay(); return; }}
    selectStep(curIdx + 1, false);
  }}, 900);
}};

// Keyboard shortcuts
window.addEventListener('keydown', (e) => {{
  if (e.target && (e.target.tagName === 'INPUT' || e.target.tagName === 'SELECT' || e.target.tagName === 'TEXTAREA')) return;
  const k = e.key.toLowerCase();
  if (e.ctrlKey || e.metaKey) {{
    if (k === 'z' && !e.shiftKey) {{ e.preventDefault(); undoRulers(); return; }}
    if (k === 'y' || (k === 'z' && e.shiftKey)) {{ e.preventDefault(); redoRulers(); return; }}
    return;
  }}
  if ((e.key === 'Delete' || e.key === 'Backspace') && selectedRulerId != null) {{
    e.preventDefault();
    const delId = selectedRulerId;
    commitRulerChange(() => {{ rulers = rulers.filter(r => r.id !== delId); }});
    return;
  }}
  if (e.key === ' ') {{ spaceDown = true; vpWrap.classList.add('mode-pan'); }}
  else if (e.key === 'ArrowLeft') {{ stopPlay(); selectStep(curIdx - 1, false); }}
  else if (e.key === 'ArrowRight') {{ stopPlay(); selectStep(curIdx + 1, false); }}
  else if (!e.altKey && k === 'z') setMode('box');
  else if (!e.altKey && k === 'p') setMode('pan');
  else if (!e.altKey && k === 'm') setMode('measure');
  else if (!e.altKey && k === 's') document.getElementById('btnSnap').click();
  else if (!e.altKey && k === 'r') document.getElementById('btnReset').click();
  else if (e.key === 'Escape') {{ drag = null; pendingMeasureStart = null; selectedRulerId = null; gOverlay.innerHTML = ''; drawRulers(); }}
}});
window.addEventListener('keyup', (e) => {{
  if (e.key === ' ') {{ spaceDown = false; setMode(mode); }}
}});
window.addEventListener('resize', () => applyView());

// Initial render
selectStep(FRAMES.length ? 0 : 0, true);
</script>
</body>
</html>"""
