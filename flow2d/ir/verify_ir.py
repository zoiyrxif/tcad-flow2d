# SPDX-License-Identifier: LicenseRef-MITNC-1.0
# Copyright (c) 2026 Aaron Fang
"""2D fast replay & 5-assertion structural verifier for external Flow IR + SWB parameters.

Provides:
  - `replay_flow_ir(flow_ir, swb_values, ...)` Python API
  - CLI integration via `cli.py verify-ir` / `flow2d_cli.py verify-ir`
  - Machine-readable `verify_2d_report.json` + step-by-step SVG/HTML review pages

Executes Flow IR primitives directly in `coord.ucs` (x=depth downward, y=lateral) on
`BooleanProcessExecutor` (ProcessCanvas):
  - `substrate_init`, `epi_growth`, `film_deposit`, `thermal_step` (with Si consumption),
    `litho_open`, `litho_strip`, `etch_step`, `planarization_cmp`, `wafer_backgrind`,
    `wafer_flip`, `terminal_define` (incl. `reflect_before`), plus `macro_call` expansion.

Enforces 5 mandatory structural assertions:
  1. `cmp_hit_and_residual`     — CMP empty-cut & residual-film / mesa-polysilicon check
  2. `window_exposure`          — Target exposure check before selective deposit / contact & window etch
  3. `conductive_short_circuit` — Direct-adjacency short check (GatePoly vs Source/Emitter Metal, GatePoly vs SourcePoly)
  4. `terminal_contact_hit`     — Every declared contact box/point/bottom intersects declared material (> 0)
  5. `topology_integrity`       — Unintended enclosed voids, floating disconnected fragments, and zero overlap
"""
from __future__ import annotations

import json
import math
import os
import re
from pathlib import Path
from typing import Any

import jsonschema
import yaml
from shapely.affinity import scale, translate
from shapely.geometry import LineString, Point, Polygon, box
from shapely.geometry.base import BaseGeometry
from shapely.ops import unary_union

from ..boolean_engine.executor import (
    EMPTY,
    BooleanProcessEngine,
    iter_polygons,
    snap,
)
from ..boolean_engine.renderer import render_comparison_html
from ..ir.ops import GeometryOp, MaskDef
from ..ir.materials import canon_material, parse_material_list

SWB_TOKEN_RE = re.compile(r"@([A-Za-z_][A-Za-z0-9_]*)@")
TCL_VAR_RE = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*)\}|\$([A-Za-z_][A-Za-z0-9_]*)")

CANONICAL_DERIVED_DEFAULTS: dict[str, str] = {
    "HALF_CELL_WIDTH": "@PITCH@ / 2.0",
    "TR_HALF_WIDTH": "@TR_WIDTH@ / 2.0",
    "GATEPOLY_WIDTH": "@TR_WIDTH@ - 2.0 * @GOX_THICK@",
    "BTO_INSIDE_THICK": "@BTO_THICK@ - @INIT_OX_THICK@",
    "CT_YLO": "(@PITCH@ - @CT_WIDTH@) / 2.0",
    "CT_YHI": "@PITCH@ / 2.0",
    "CT_XHI": "@ILD_THICK@ + @CT_DEPTH@",
}

OXIDIZING_AMBIENTS = {"O2", "DRY_O2", "O2_HCL", "WET_O2", "STEAM", "H2O", "N2O"}
NITRIDATION_POA_AMBIENTS = {"NO"}
WET_AMBIENTS = {"WET_O2", "STEAM", "H2O"}
FRONT_METAL_MATERIALS = {"Aluminum", "Copper", "Tungsten", "TiN", "Titanium", "Nickel"}
CONDUCTIVE_METAL_MATERIALS = FRONT_METAL_MATERIALS | {"Silver", "Gold", "Platinum", "Silicide"}
OHMIC_SEMICONDUCTOR_ROLES = {"source", "emitter", "anode", "cathode"}


def _resolve_workspace_file(rel_path: str, explicit: Path | None = None) -> Path | None:
    if explicit is not None and explicit.exists():
        return explicit
    env_root = os.environ.get("FLOW2D_WORKSPACE_ROOT")
    candidates: list[Path] = []
    if env_root:
        candidates.append(Path(env_root) / rel_path)
    here = Path(__file__).resolve()
    for p in here.parents:
        candidates.append(p / rel_path)
    for c in candidates:
        if c.exists():
            return c
    return None


def _eval_expr(raw: Any, env: dict[str, Any]) -> Any:
    """Evaluate scalar, @VAR@, $VAR, [expr {...}], or arithmetic string against env."""
    if raw is None or isinstance(raw, (int, float, bool)):
        return raw
    s = str(raw).strip()
    if not s:
        return None
    # Unwrap [expr {...}] or [expr ...]
    m_ex = re.fullmatch(r"\[expr\s+\{(.+)\}\]", s) or re.fullmatch(r"\[expr\s+(.+)\]", s)
    if m_ex:
        s = m_ex.group(1).strip()
    # Strip trailing <um>/<nm> unit
    unit_scale = 1.0
    m_u = re.match(r"^(.*)<([A-Za-z0-9_/\-\^]+)>$", s)
    if m_u:
        s = m_u.group(1).strip()
        u = m_u.group(2).lower()
        if u == "nm":
            unit_scale = 1e-3
        elif u in ("a", "ang", "angstrom"):
            unit_scale = 1e-4

    # Substitute @VAR@
    def _rep_swb(m: re.Match[str]) -> str:
        k = m.group(1)
        if k in env and env[k] is not None:
            v = env[k]
            return f"({v})" if isinstance(v, (int, float)) else str(v)
        return m.group(0)

    def _rep_tcl(m: re.Match[str]) -> str:
        k = m.group(1) or m.group(2)
        if k in env and env[k] is not None:
            v = env[k]
            return f"({v})" if isinstance(v, (int, float)) else str(v)
        return m.group(0)

    s2 = SWB_TOKEN_RE.sub(_rep_swb, s)
    s2 = TCL_VAR_RE.sub(_rep_tcl, s2)
    # Strip enclosing braces if purely arithmetic
    if s2.startswith("{") and s2.endswith("}"):
        s2 = s2[1:-1].strip()
    try:
        val = _safe_eval(s2)
        if isinstance(val, (int, float)) and not isinstance(val, bool):
            return float(val) * unit_scale
        return val
    except Exception:
        return s2


import ast as _ast
import operator as _op

_SAFE_BINOPS = {
    _ast.Add: _op.add,
    _ast.Sub: _op.sub,
    _ast.Mult: _op.mul,
    _ast.Div: _op.truediv,
    _ast.FloorDiv: _op.floordiv,
    _ast.Mod: _op.mod,
    _ast.Pow: _op.pow,
}
_SAFE_UNARYOPS = {_ast.UAdd: _op.pos, _ast.USub: _op.neg, _ast.Not: _op.not_}
_SAFE_CMPOPS = {
    _ast.Eq: _op.eq,
    _ast.NotEq: _op.ne,
    _ast.Lt: _op.lt,
    _ast.LtE: _op.le,
    _ast.Gt: _op.gt,
    _ast.GtE: _op.ge,
}
_SAFE_FUNCS = {"abs": abs, "min": min, "max": max, "sqrt": math.sqrt}


def _safe_eval(expr: str) -> Any:
    """Safely evaluate arithmetic/logical expressions via AST (no eval())."""
    tree = _ast.parse(expr, mode="eval")

    def _walk(node: _ast.AST) -> Any:
        if isinstance(node, _ast.Expression):
            return _walk(node.body)
        if isinstance(node, _ast.Constant) and isinstance(node.value, (int, float, bool, str)):
            return node.value
        if isinstance(node, _ast.UnaryOp) and type(node.op) in _SAFE_UNARYOPS:
            return _SAFE_UNARYOPS[type(node.op)](_walk(node.operand))
        if isinstance(node, _ast.BinOp) and type(node.op) in _SAFE_BINOPS:
            return _SAFE_BINOPS[type(node.op)](_walk(node.left), _walk(node.right))
        if isinstance(node, _ast.BoolOp):
            vals = [_walk(v) for v in node.values]
            return all(vals) if isinstance(node.op, _ast.And) else any(vals)
        if isinstance(node, _ast.Compare):
            left = _walk(node.left)
            for op_node, comp in zip(node.ops, node.comparators):
                if type(op_node) not in _SAFE_CMPOPS:
                    raise ValueError(f"Unsupported comparator: {type(op_node).__name__}")
                right = _walk(comp)
                if not _SAFE_CMPOPS[type(op_node)](left, right):
                    return False
                left = right
            return True
        if isinstance(node, _ast.Call) and isinstance(node.func, _ast.Name) and node.func.id in _SAFE_FUNCS:
            return _SAFE_FUNCS[node.func.id](*[_walk(a) for a in node.args])
        raise ValueError(f"Disallowed expression node: {type(node).__name__}")

    return _walk(tree)


def _eval_float(raw: Any, env: dict[str, Any], default: float | None = None) -> float | None:
    v = _eval_expr(raw, env)
    if isinstance(v, (int, float)) and not isinstance(v, bool):
        return float(v)
    if isinstance(v, str):
        try:
            return float(v)
        except ValueError:
            return default
    return default


def _eval_when(when_expr: str | None, env: dict[str, Any]) -> bool:
    """Evaluate Flow IR `when` guard such as `!@SACOX2_SKIP@` or `@SD_ANN_O2_ENABLE@`."""
    if not when_expr:
        return True
    s = str(when_expr).strip()

    def _rep(m: re.Match[str]) -> str:
        k = m.group(1)
        v = env.get(k, 0)
        if isinstance(v, bool):
            return "1" if v else "0"
        if isinstance(v, (int, float)):
            return str(v)
        return repr(str(v))

    s = SWB_TOKEN_RE.sub(_rep, s)
    s = TCL_VAR_RE.sub(lambda m: str(env.get(m.group(1) or m.group(2), 0)), s)
    # Translate C/Tcl logical ops to Python
    s = re.sub(r"&&", " and ", s)
    s = re.sub(r"\|\|", " or ", s)
    s = re.sub(r"!(?!=)", " not ", s)
    try:
        return bool(_safe_eval(s))
    except Exception:
        return True


def _expand_macros(flow_steps: list[dict[str, Any]], macros_path: Path | None = None) -> list[dict[str, Any]]:
    """Expand any `op == 'macro_call'` entries using macros/v3_baseline/mosfet_macros.yaml."""
    if not any(st.get("op") == "macro_call" for st in flow_steps):
        return list(flow_steps)
    mpath = _resolve_workspace_file("macros/v3_baseline/mosfet_macros.yaml", macros_path)
    macros_db: dict[str, Any] = {}
    if mpath is not None:
        raw = yaml.safe_load(mpath.read_text(encoding="utf-8")) or {}
        macros_db = raw.get("macros") or {}

    expanded: list[dict[str, Any]] = []
    for st in flow_steps:
        if st.get("op") == "macro_call":
            mname = str(st.get("macro_name") or "")
            mdef = macros_db.get(mname)
            if mdef and isinstance(mdef.get("steps"), list):
                prefix = str(st.get("step_id") or mname)
                for sub in mdef["steps"]:
                    sub_copy = dict(sub)
                    sub_copy["step_id"] = f"{prefix}__{sub_copy.get('step_id', 'sub')}"
                    if st.get("when") and not sub_copy.get("when"):
                        sub_copy["when"] = st["when"]
                    expanded.append(sub_copy)
                continue
        expanded.append(st)
    return expanded


def _build_env(
    flow_ir: dict[str, Any],
    swb_values: dict[str, Any] | None,
    split_id: str | None,
) -> dict[str, Any]:
    """Assemble resolved SWB + derived variable environment (highest priority = swb_values)."""
    env: dict[str, Any] = {}

    # 1. Defaults from flow_ir["parameters"]
    for pname, pmeta in (flow_ir.get("parameters") or {}).items():
        if isinstance(pmeta, dict) and pmeta.get("value") is not None:
            env[pname] = pmeta["value"]

    # 2. Split row values (requested split_id, or fill missing keys from first split)
    splits = flow_ir.get("splits") or []
    chosen_split = None
    if split_id:
        chosen_split = next((sp for sp in splits if sp.get("split_id") == split_id), None)
        if chosen_split is None:
            raise ValueError(f"split_id {split_id!r} not found in flow_ir['splits']")
    elif splits:
        chosen_split = splits[0]
    if chosen_split and isinstance(chosen_split.get("values"), dict):
        for k, v in chosen_split["values"].items():
            if split_id or k not in env or env[k] is None:
                env[k] = v

    # 3. Explicit swb_values override
    if swb_values:
        for k, v in swb_values.items():
            env[k] = v

    # 4. Pitch from domain_spec if needed
    pitch_expr = (flow_ir.get("domain_spec") or {}).get("pitch_expr")
    if "PITCH" not in env and pitch_expr is not None:
        pv = _eval_float(pitch_expr, env)
        if pv is not None:
            env["PITCH"] = pv

    # 5. Iterative resolution of derived_expressions + canonical formulas
    derived_map: dict[str, str] = {}
    for dk, dv in (flow_ir.get("derived_expressions") or {}).items():
        if isinstance(dv, dict) and dv.get("expr"):
            derived_map[dk] = str(dv["expr"])
    for dk, expr in CANONICAL_DERIVED_DEFAULTS.items():
        derived_map.setdefault(dk, expr)

    # Also auto-derive ILD_THICK if ILD1_LTO_THICK + ILD2_BPSG_THICK exist and ILD_THICK missing
    if "ILD_THICK" not in env and "ILD1_LTO_THICK" in env and "ILD2_BPSG_THICK" in env:
        env["ILD_THICK"] = float(env["ILD1_LTO_THICK"]) + float(env["ILD2_BPSG_THICK"])
    if "BTO_THICK" not in env and "INIT_OX_THICK" in env and "TEOS_BTO_THICK" in env:
        env["BTO_THICK"] = float(env["INIT_OX_THICK"]) + float(env["TEOS_BTO_THICK"])

    for _ in range(4):
        for dk, dexpr in derived_map.items():
            val = _eval_float(dexpr, env)
            if val is not None:
                env[dk] = val

    env.setdefault("EPI_TOTAL_THICK", 0.0)
    return env


def _resolve_mask_def(
    mask_name: str,
    params: dict[str, Any],
    flow_ir: dict[str, Any],
    env: dict[str, Any],
    ylo: float,
    yhi: float,
) -> MaskDef:
    """Resolve Flow IR litho_open / mask_registry entry into concrete lateral MaskDef."""
    reg = (flow_ir.get("mask_registry") or {}).get(mask_name) or {}
    polarity = str(params.get("polarity") or reg.get("polarity") or "positive").lower()
    if polarity not in ("positive", "negative"):
        polarity = "positive"

    seg_raw = params.get("segments", params.get("interval"))
    segments: list[tuple[float, float]] = []
    if isinstance(seg_raw, list) and len(seg_raw) >= 2:
        nums = [_eval_float(x, env) for x in seg_raw]
        nums_f = [x for x in nums if x is not None]
        for i in range(0, len(nums_f) - 1, 2):
            a, b = nums_f[i], nums_f[i + 1]
            segments.append((min(a, b), max(a, b)))
    else:
        cd = _eval_float(params.get("cd_expr") or reg.get("cd_expr"), env)
        center_ref = str(params.get("center_ref") or reg.get("center_ref") or "trench_center")
        bias = float(_eval_float(params.get("bias_um", reg.get("bias_um", 0.0)), env, 0.0) or 0.0)
        ovl = float(_eval_float(params.get("ovl_shift_um", reg.get("ovl_shift_um", 0.0)), env, 0.0) or 0.0)
        sym = str((flow_ir.get("domain_spec") or {}).get("symmetry_mode", "half_cell_left_trench"))
        if cd is not None:
            cd_eff = max(0.0, cd + bias)
            if center_ref == "trench_center" and sym == "half_cell_left_trench":
                a, b = ylo, min(yhi, ylo + 0.5 * cd_eff + ovl)
            elif center_ref == "mesa_center" and sym == "half_cell_left_trench":
                a, b = max(ylo, yhi - 0.5 * cd_eff + ovl), yhi
            elif center_ref == "left_edge":
                a, b = ylo + ovl, min(yhi, ylo + cd_eff + ovl)
            elif center_ref == "right_edge":
                a, b = max(ylo, yhi - cd_eff + ovl), yhi + ovl
            elif center_ref == "explicit_coord":
                c_val = _eval_float(params.get("explicit_center_expr") or reg.get("explicit_center_expr"), env, 0.5 * (ylo + yhi)) or 0.5 * (ylo + yhi)
                a, b = c_val - 0.5 * cd_eff + ovl, c_val + 0.5 * cd_eff + ovl
            else:
                mid = 0.5 * (ylo + yhi)
                a, b = mid - 0.5 * cd_eff + ovl, mid + 0.5 * cd_eff + ovl
            segments.append((max(ylo, min(a, b)), min(yhi, max(a, b))))

    return MaskDef(
        name=mask_name,
        segments=segments,
        polarity=polarity,  # type: ignore[arg-type]
        syntax_form="segments",
        raw_cmd=f"litho_open {mask_name}",
    )


def _probe_layer_x(
    executor: BooleanProcessEngine,
    y_val: float,
    mat_name: str,
    side: str = "top",
) -> float | None:
    """Exact mirror of SProcess sp_layer_x: return top (min x) or bottom (max x) of the FIRST
    (topmost) matching material interval along vertical cutline y, or None if material is absent."""
    mkey = canon_material(str(mat_name)) or str(mat_name)
    geom = executor.state.get(mkey, EMPTY)
    if geom.is_empty:
        return None
    occ = executor.occupied()
    x_lo = (occ.bounds[1] - 20.0) if not occ.is_empty else -50.0
    x_hi = (occ.bounds[3] + 20.0) if not occ.is_empty else 50.0
    cut = LineString([(y_val, x_lo), (y_val, x_hi)])
    inter = geom.intersection(cut)
    if inter.is_empty:
        return None
    segments: list[tuple[float, float]] = []

    def _collect(g: BaseGeometry) -> None:
        if g.is_empty:
            return
        if g.geom_type == "LineString":
            b = g.bounds
            if b[3] - b[1] > 1e-8:
                segments.append((float(b[1]), float(b[3])))
        elif hasattr(g, "geoms"):
            for sub in g.geoms:
                _collect(sub)

    _collect(inter)
    if not segments:
        b = inter.bounds
        return float(b[1] if side == "top" else b[3])
    segments.sort(key=lambda iv: iv[0])
    # Merge contiguous/touching segments belonging to the same physical layer
    merged: list[tuple[float, float]] = [segments[0]]
    for a, b in segments[1:]:
        pa, pb = merged[-1]
        if a <= pb + 1e-5:
            merged[-1] = (pa, max(pb, b))
        else:
            merged.append((a, b))
    first_top, first_bot = merged[0]
    return float(first_top if side == "top" else first_bot)


def _sync_semantic_regions(
    sem_regions: dict[str, BaseGeometry],
    executor: BooleanProcessEngine,
    op_kind: str,
    mode: str,
    material: str | None,
    semantic_role: str | None,
    before_state: dict[str, BaseGeometry],
    op_params: dict[str, Any],
    flip_pivot_used: float | None = None,
) -> None:
    """Keep semantic conductive sub-regions (gatepoly, sourcepoly, metal, barrier) in sync with ProcessCanvas."""
    if op_kind == "deposit" and material:
        after_mat = executor.state.get(material, EMPTY)
        prev_mat = before_state.get(material, EMPTY)
        delta_add = snap(after_mat.difference(prev_mat))
        role = (semantic_role or "").lower()
        if not role and material in FRONT_METAL_MATERIALS:
            role = "barrier" if material in ("TiN", "Titanium") else "metal"
        if role and not delta_add.is_empty:
            sem_regions[role] = snap(sem_regions.get(role, EMPTY).union(delta_add))
        # Clip any other semantic region if overwritten (should be 0 due to monotonicity)
    elif op_kind in ("etch", "strip") and material:
        # Intersect every semantic region whose base material was etched with the surviving material geometry
        mats = op_params.get("materials") or [material]
        if mats == ["ALL"]:
            all_surv = executor.occupied()
            for r in list(sem_regions):
                sem_regions[r] = snap(sem_regions[r].intersection(all_surv))
        else:
            for r, g in list(sem_regions.items()):
                if g.is_empty:
                    continue
                if r in ("gatepoly", "sourcepoly") and "PolySilicon" in mats:
                    sem_regions[r] = snap(g.intersection(executor.state.get("PolySilicon", EMPTY)))
                elif r in ("metal", "barrier"):
                    # Keep intersection with surviving union of all metal/barrier materials
                    surv_m = unary_union([executor.state.get(m, EMPTY) for m in FRONT_METAL_MATERIALS if m in executor.state])
                    sem_regions[r] = snap(g.intersection(surv_m))
    elif op_kind == "transform":
        if mode == "flip" and flip_pivot_used is not None:
            for r, g in list(sem_regions.items()):
                if not g.is_empty:
                    sem_regions[r] = snap(scale(g, xfact=1.0, yfact=-1.0, origin=(0.0, flip_pivot_used)))
        elif mode == "reflect":
            direction = op_params.get("direction", "left")
            keep_orig = op_params.get("keep_original", True)
            # Determine axis from before_state bounds
            occ_b = unary_union([v for v in before_state.values() if not v.is_empty]) if before_state else EMPTY
            if not occ_b.is_empty:
                axis_y = float(occ_b.bounds[0]) if direction == "left" else float(occ_b.bounds[2])
                for r, g in list(sem_regions.items()):
                    if not g.is_empty:
                        mir = scale(g, xfact=-1.0, yfact=1.0, origin=(axis_y, 0.0))
                        sem_regions[r] = snap(g.union(mir) if keep_orig else mir)
        elif mode == "cut":
            all_surv = executor.occupied()
            for r, g in list(sem_regions.items()):
                if not g.is_empty:
                    sem_regions[r] = snap(g.intersection(all_surv))


def replay_flow_ir(
    flow_ir: dict[str, Any] | Path | str,
    swb_values: dict[str, Any] | None = None,
    *,
    split_id: str | None = None,
    out_dir: Path | None = None,
    render: bool = False,
    zoom_x_max: float = 6.0,
    validate_schema: bool = True,
    macros_path: Path | None = None,
    step_sprocess_code: dict[str, str] | None = None,
) -> dict[str, Any]:
    """Replay an external Flow IR + SWB parameter dict on 2D ProcessCanvas and run 5 structural assertions.

    Returns a machine-readable verification dict (also saved to `<out_dir>/verify_2d_report.json`
    when `out_dir` is provided).
    """
    if isinstance(flow_ir, (str, Path)):
        ir_path = Path(flow_ir)
        ir_doc = json.loads(ir_path.read_text(encoding="utf-8"))
        source_ir_path = str(ir_path)
    else:
        ir_doc = dict(flow_ir)
        source_ir_path = None

    # Optional JSON Schema validation against contracts/flow-ir.schema.json
    schema_errors: list[str] = []
    schema_status = "skipped"
    if validate_schema:
        schema_p = _resolve_workspace_file("contracts/flow-ir.schema.json")
        if schema_p is not None:
            schema = json.loads(schema_p.read_text(encoding="utf-8"))
            validator = jsonschema.Draft202012Validator(schema)
            for err in sorted(validator.iter_errors(ir_doc), key=lambda e: list(e.path)):
                loc = ".".join(str(x) for x in err.path) or "<root>"
                schema_errors.append(f"{loc}: {err.message}")
            schema_status = "failed" if schema_errors else "passed"

    env = _build_env(ir_doc, swb_values, split_id)
    steps_expanded = _expand_macros(ir_doc.get("flow_steps") or [], macros_path=macros_path)
    disabled_steps: set[str] = set()
    if split_id:
        sp = next((s for s in (ir_doc.get("splits") or []) if s.get("split_id") == split_id), None)
        if sp:
            disabled_steps = set(sp.get("disabled_steps") or [])

    executor = BooleanProcessEngine()
    semantic_regions: dict[str, BaseGeometry] = {}
    wafer_orient = str((ir_doc.get("domain_spec") or {}).get("wafer_orientation", "100"))
    substrate_mat = canon_material((ir_doc.get("domain_spec") or {}).get("substrate_material", "Silicon")) or "Silicon"

    # Assertion collectors
    cmp_checks: list[dict[str, Any]] = []
    cmp_failures: list[dict[str, Any]] = []
    window_checks: list[dict[str, Any]] = []
    window_failures: list[dict[str, Any]] = []
    contact_checks: list[dict[str, Any]] = []
    contact_failures: list[dict[str, Any]] = []

    step_trace: list[dict[str, Any]] = []
    warnings: list[dict[str, Any]] = []
    render_frames: list[dict[str, Any]] = []
    contact_overlays: list[dict[str, Any]] = []
    step_idx = 0
    front_side_up = True
    wafer_surface_x = 0.0  # Updated after epi_growth (-EPI_TOTAL_THICK)

    for raw_step in steps_expanded:
        sid = str(raw_step.get("step_id") or f"step_{step_idx + 1:03d}")
        op_name = str(raw_step.get("op") or "")
        mode = str(raw_step.get("mode") or "recipe_driven")
        params = dict(raw_step.get("params") or {})
        targets = dict(raw_step.get("targets") or {})
        when_expr = raw_step.get("when")

        if sid in disabled_steps or mode == "conditional_skip" or not _eval_when(when_expr, env):
            step_trace.append({"step_id": sid, "op": op_name, "status": "skipped_condition", "when": when_expr})
            continue

        # Non-geometry ops recorded in trace without modifying ProcessCanvas
        if op_name in ("implant_step", "mesh_policy", "checkpoint_save"):
            step_trace.append({"step_id": sid, "op": op_name, "status": "skipped_non_geometry"})
            continue

        if op_name == "seed_tdr_load":
            step_trace.append({"step_id": sid, "op": op_name, "status": "skipped_seed_tdr_external"})
            continue

        before_state = {k: v for k, v in executor.state.items() if not v.is_empty}

        # --- 1. substrate_init ---
        if op_name == "substrate_init":
            sub_thick = _eval_float(params.get("SUB_THICK") or env.get("SUB_THICK") or env.get("WAFER_INIT_THICK"), env, 15.0) or 15.0
            # Cap extremely thick wafer visual/simulation substrate for fast 2D replay unless backgrind needs full height
            wafer_final = _eval_float(env.get("WAFER_FINAL_THICK"), env)
            if wafer_final is not None and sub_thick < wafer_final + 5.0:
                sub_thick = wafer_final + 5.0
            pitch = _eval_float(params.get("PITCH") or env.get("PITCH"), env, 2.0) or 2.0
            sym = str((ir_doc.get("domain_spec") or {}).get("symmetry_mode", "half_cell_left_trench"))
            width_y = 0.5 * pitch if sym.startswith("half_cell") else pitch
            env.setdefault("PITCH", pitch)
            env["HALF_CELL_WIDTH"] = 0.5 * pitch
            if params.get("wafer_orient"):
                wafer_orient = str(params["wafer_orient"])
            step_idx += 1
            gop = GeometryOp(
                step_index=step_idx,
                step_id=sid,
                op_kind="init",
                mode="substrate",
                monotonicity="init",
                material=substrate_mat,
                params={"xlo_um": 0.0, "xhi_um": float(sub_thick), "ylo_um": 0.0, "yhi_um": float(width_y), "coord_ucs": True},
                raw_cmd=f"substrate_init {substrate_mat} x=[0,{sub_thick}] y=[0,{width_y}]",
                cmd_signature="init:substrate",
                source_origin="flow_ir",
            )
            res = executor.execute_op(gop)
            wafer_surface_x = 0.0
            step_trace.append({"step_id": sid, "op": op_name, "status": "executed", "boolean_formula": res.boolean_expr.formula, "monotonicity_ok": res.monotonicity_ok})
            render_frames.append(_frame_from_res(res, raw_step))
            continue

        # --- 2. epi_growth ---
        if op_name == "epi_growth":
            layers = params.get("layers") or []
            selective = bool(params.get("selective", False))
            sel_raw = params.get("selective_materials")
            sel_mats = [canon_material(m) or m for m in (sel_raw if isinstance(sel_raw, list) else parse_material_list(str(sel_raw or "")))]
            if selective and sel_mats:
                # Assertion 2: Window exposure before selective epi!
                exp_len, blockers = _check_selective_exposure(executor, sel_mats)
                chk = {"step_id": sid, "kind": "selective_epi", "target_materials": sel_mats, "exposed_width_um": exp_len, "blocking_materials": blockers, "passed": exp_len > 1e-4}
                window_checks.append(chk)
                if not chk["passed"]:
                    window_failures.append({"code": "SELECTIVE_SEED_NOT_EXPOSED", **chk})
                for idx_l, lyr in enumerate(layers, 1):
                    th = _eval_float(lyr.get("thick"), env, 0.0) or 0.0
                    mat = canon_material(lyr.get("material")) or substrate_mat
                    step_idx += 1
                    gop = GeometryOp(
                        step_index=step_idx,
                        step_id=f"{sid}_l{idx_l}" if len(layers) > 1 else sid,
                        op_kind="deposit",
                        mode=str(lyr.get("type", "isotropic")),
                        monotonicity="add",
                        material=mat,
                        params={"thickness_um": th, "selective": True, "selective_materials": sel_mats},
                        raw_cmd=f"epi_growth selective {mat} thick={th}",
                        cmd_signature="deposit:isotropic:selective",
                        source_origin="flow_ir",
                    )
                    res = executor.execute_op(gop)
                    render_frames.append(_frame_from_res(res, raw_step))
            else:
                tot_epi = 0.0
                for idx_l, lyr in enumerate(layers, 1):
                    th = _eval_float(lyr.get("thick"), env, 0.0) or 0.0
                    if th <= 0:
                        continue
                    tot_epi += th
                    step_idx += 1
                    gop = GeometryOp(
                        step_index=step_idx,
                        step_id=f"{sid}_l{idx_l}" if len(layers) > 1 else sid,
                        op_kind="epi",
                        mode="epi_growth",
                        monotonicity="add",
                        material=substrate_mat,
                        params={"thickness_um": th},
                        raw_cmd=f"epi_growth {substrate_mat} thick={th}",
                        cmd_signature="diffuse:epi",
                        source_origin="flow_ir",
                    )
                    res = executor.execute_op(gop)
                    render_frames.append(_frame_from_res(res, raw_step))
                env["EPI_TOTAL_THICK"] = float(env.get("EPI_TOTAL_THICK", 0.0)) + tot_epi
                wafer_surface_x = -float(env["EPI_TOTAL_THICK"])
            step_trace.append({"step_id": sid, "op": op_name, "status": "executed", "epi_total_thick_um": env["EPI_TOTAL_THICK"]})
            continue

        # --- 3. litho_open ---
        if op_name == "litho_open":
            mname = str(params.get("mask_name") or "MASK")
            mdef = _resolve_mask_def(mname, params, ir_doc, env, executor.ylo, executor.yhi)
            if mdef.segments:
                env[f"{mname}_YLO"] = mdef.segments[0][0]
                env[f"{mname}_YHI"] = mdef.segments[0][1]
            pr_thick = _eval_float(params.get("photo_thick_um", params.get("thickness", 2.0)), env, 2.0) or 2.0
            step_idx += 1
            gop = GeometryOp(
                step_index=step_idx,
                step_id=sid,
                op_kind="photo",
                mode=f"mask_{mdef.polarity}",
                monotonicity="add",
                material="Photoresist",
                params={"thickness_um": pr_thick},
                mask_name=mname,
                mask_def=mdef,
                raw_cmd=f"litho_open mask={mname} segs={mdef.segments} pol={mdef.polarity}",
                cmd_signature=f"photo:{mdef.polarity}",
                source_origin="flow_ir",
            )
            res = executor.execute_op(gop)
            step_trace.append({"step_id": sid, "op": op_name, "status": "executed", "open_window_um": [[a, b] for a, b in res.window.actual_exposed_intervals_um]})
            render_frames.append(_frame_from_res(res, raw_step))
            continue

        # --- 4. litho_strip ---
        if op_name == "litho_strip":
            mat = canon_material(str(params.get("material") or "Photo")) or "Photoresist"
            step_idx += 1
            gop = GeometryOp(
                step_index=step_idx,
                step_id=sid,
                op_kind="strip",
                mode="full_layer",
                monotonicity="subtract",
                material=mat,
                params={},
                raw_cmd=f"litho_strip {mat}",
                cmd_signature=f"strip:{mat.lower()}",
                source_origin="flow_ir",
            )
            res = executor.execute_op(gop)
            _sync_semantic_regions(semantic_regions, executor, "strip", "full_layer", mat, None, before_state, {})
            step_trace.append({"step_id": sid, "op": op_name, "status": "executed", "removed_um2": res.removed_area_by_mat})
            render_frames.append(_frame_from_res(res, raw_step))
            continue

        # --- 5. film_deposit ---
        if op_name == "film_deposit":
            mat = canon_material(str(params.get("material") or "Oxide")) or "Oxide"
            dep_type = str(params.get("type") or "isotropic").lower()
            th = _eval_float(params.get("thickness"), env)
            if th is None and params.get("rate") is not None and params.get("time_min") is not None:
                r_v = _eval_float(params.get("rate"), env, 0.0) or 0.0
                t_v = _eval_float(params.get("time_min"), env, 0.0) or 0.0
                th = r_v * t_v
            coord = _eval_float(params.get("coord"), env)
            sel_raw = params.get("selective_materials")
            sel_mats = [canon_material(m) or m for m in (sel_raw if isinstance(sel_raw, list) else parse_material_list(str(sel_raw or "")))]
            if sel_mats:
                # Assertion 2: Window exposure before selective film deposition!
                exp_len, blockers = _check_selective_exposure(executor, sel_mats)
                chk = {"step_id": sid, "kind": "selective_deposit", "material": mat, "target_materials": sel_mats, "exposed_width_um": exp_len, "blocking_materials": blockers, "passed": exp_len > 1e-4}
                window_checks.append(chk)
                if not chk["passed"]:
                    window_failures.append({"code": "SELECTIVE_SEED_NOT_EXPOSED", **chk})
            mname = str(params.get("mask") or "") or None
            mdef = _resolve_mask_def(mname, {}, ir_doc, env, executor.ylo, executor.yhi) if mname else None
            step_idx += 1
            gop = GeometryOp(
                step_index=step_idx,
                step_id=sid,
                op_kind="deposit",
                mode=dep_type,
                monotonicity="add",
                material=mat,
                params={"thickness_um": th, "coord_um": coord, "selective": bool(sel_mats), "selective_materials": sel_mats},
                mask_name=mname,
                mask_def=mdef,
                raw_cmd=f"film_deposit {mat} type={dep_type} thick={th} coord={coord}",
                cmd_signature=f"deposit:{dep_type}" + (":selective" if sel_mats else ""),
                source_origin="flow_ir",
            )
            res = executor.execute_op(gop)
            role = params.get("semantic_role")
            # Only track front-side metal/barrier into frontside conductive short check (ignore backside BSM/BGBM!)
            if not front_side_up and (role in (None, "", "metal", "barrier") and mat in FRONT_METAL_MATERIALS):
                role = "backside_metal"
            _sync_semantic_regions(semantic_regions, executor, "deposit", dep_type, mat, role, before_state, gop.params)
            step_trace.append({"step_id": sid, "op": op_name, "status": "executed", "added_um2": res.added_area_by_mat, "semantic_role": role})
            render_frames.append(_frame_from_res(res, raw_step))
            continue

        # --- 6. thermal_step (oxidation with Si consumption; NO nitridation POA modeled as thin oxynitride + explicit warning) ---
        if op_name == "thermal_step":
            segs = raw_step.get("segments") or params.get("segments") or []
            amb_raw = str(params.get("ambient") or "").upper()
            if amb_raw in NITRIDATION_POA_AMBIENTS and not any(str(s.get("ambient") or "").upper() in OXIDIZING_AMBIENTS for s in segs):
                temp_c = _eval_float(params.get("temp_c"), env, 1200.0) or 1200.0
                time_min = _eval_float(params.get("time_min") or params.get("time_var"), env, 30.0) or 30.0
                poa_ox_um = 0.005 if (temp_c >= 1100.0 and time_min >= 10.0) else 0.002
                warn = {
                    "code": "NO_POA_CMD_N2O_OXIDATION_RISK",
                    "step_id": sid,
                    "ambient": amb_raw,
                    "modeled_poa_oxide_um": poa_ox_um,
                    "message": (
                        f"NO nitridation POA modeled as thin {poa_ox_um*1000:.1f} nm oxynitride in 2D replay, "
                        "while SProcess compiler emits placeholder flowN2O=16 which may grow thicker oxide in live SProcess; "
                        "verify CT oxide clear budget covers GOX + POA growth."
                    ),
                }
                warnings.append(warn)
                step_idx += 1
                executor.oxide_thick_overrides[sid] = poa_ox_um
                gop = GeometryOp(
                    step_index=step_idx,
                    step_id=sid,
                    op_kind="oxidize",
                    mode="nitridation_poa",
                    monotonicity="convert",
                    material="Oxide",
                    params={"temp_c": temp_c, "time_min": time_min, "ambient": "NO", "wafer_orient": wafer_orient},
                    raw_cmd=f"thermal_step NO_POA T={temp_c} t={time_min} modeled_ox={poa_ox_um}",
                    cmd_signature="diffuse:oxidation:no_poa",
                    source_origin="flow_ir",
                )
                res = executor.execute_op(gop)
                step_trace.append({
                    "step_id": sid,
                    "op": op_name,
                    "status": "executed_nitridation_poa",
                    "ambient": amb_raw,
                    "oxide_thick_um": res.boolean_expr.args.get("oxide_thick_um"),
                    "consumed_si_um": res.boolean_expr.args.get("consumed_sub_um"),
                    "added_um2": res.added_area_by_mat,
                    "removed_um2": res.removed_area_by_mat,
                    "warning": warn["code"],
                })
                render_frames.append(_frame_from_res(res, raw_step))
                continue
            has_ox_seg = any(str(s.get("ambient") or "").upper() in OXIDIZING_AMBIENTS for s in segs)
            is_ox = (amb_raw in OXIDIZING_AMBIENTS) or has_ox_seg
            if not is_ox:
                step_trace.append({"step_id": sid, "op": op_name, "status": "skipped_inert_anneal", "ambient": amb_raw or "N2"})
                continue

            # Determine oxide thickness: target_driven explicit target OR forward Deal-Grove + Massoud ODE
            target_ox_um: float | None = None
            if mode == "target_driven" and targets:
                for tk, tv in targets.items():
                    if any(k in tk.upper() for k in ("OX", "GOX", "SACOX", "THICK")):
                        val = _eval_float(tv, env)
                        if val is not None and val > 0:
                            target_ox_um = val
                            break

            ramp_segs: list[dict[str, Any]] = []
            for s in segs:
                sa = str(s.get("ambient") or "").upper()
                if sa in OXIDIZING_AMBIENTS:
                    t_c = _eval_float(s.get("temp_c"), env, 1000.0) or 1000.0
                    tf_c = _eval_float(s.get("t_final_c"), env, t_c) or t_c
                    tm = _eval_float(s.get("time_min"), env, 10.0) or 10.0
                    is_w = sa in WET_AMBIENTS
                    ramp_segs.append({"temp_c": t_c, "t_final_c": tf_c, "time_min": tm, "pressure_atm": 1.0, "o2_frac": 0.0 if is_w else 1.0, "h2o_frac": 1.0 if is_w else 0.0})

            is_wet = (amb_raw in WET_AMBIENTS) or any(s.get("h2o_frac", 0) > 0 for s in ramp_segs)
            amb_norm = "WET_O2" if is_wet else "DRY_O2"
            temp_c = _eval_float(params.get("temp_c"), env, 1000.0)
            time_min = _eval_float(params.get("time_min") or params.get("time_var"), env)

            step_idx += 1
            if target_ox_um is not None:
                executor.oxide_thick_overrides[sid] = target_ox_um
            gop = GeometryOp(
                step_index=step_idx,
                step_id=sid,
                op_kind="oxidize",
                mode=amb_norm.lower(),
                monotonicity="convert",
                material="Oxide",
                params={"temp_c": temp_c, "time_min": time_min, "ambient": amb_norm, "wafer_orient": wafer_orient, "ramp_segments": ramp_segs or None},
                raw_cmd=f"thermal_step {amb_norm} T={temp_c} t={time_min} target={target_ox_um}",
                cmd_signature=f"diffuse:oxidation:{amb_norm.lower()}",
                source_origin="flow_ir",
            )
            res = executor.execute_op(gop)
            step_trace.append({
                "step_id": sid,
                "op": op_name,
                "status": "executed",
                "oxide_thick_um": res.boolean_expr.args.get("oxide_thick_um"),
                "consumed_si_um": res.boolean_expr.args.get("consumed_sub_um"),
                "added_um2": res.added_area_by_mat,
                "removed_um2": res.removed_area_by_mat,
            })
            render_frames.append(_frame_from_res(res, raw_step))
            continue

        # --- 7. etch_step ---
        if op_name == "etch_step":
            mat = canon_material(str(params.get("material") or "Silicon")) or "Silicon"
            etch_type = str(params.get("type") or "anisotropic").lower()
            th = _eval_float(params.get("thickness"), env)
            if th is None and params.get("rate") is not None and params.get("time_min") is not None:
                th = (_eval_float(params.get("rate"), env, 0.0) or 0.0) * (_eval_float(params.get("time_min"), env, 0.0) or 0.0)
            coord = _eval_float(params.get("coord"), env)
            angle = _eval_float(params.get("angle"), env)
            iso_frac = _eval_float(params.get("isotropic_overetch"), env)
            corner_ratio = _eval_float(params.get("corner_round_ratio"), env)
            mname = str(params.get("mask") or "") or None
            mdef = _resolve_mask_def(mname, {}, ir_doc, env, executor.ylo, executor.yhi) if mname else None
            # Mirror primitives.py: trapezoidal with corner_round_ratio splits into (1-r) trapezoidal + r isotropic
            if corner_ratio is not None and etch_type == "trapezoidal" and th is not None and 0.0 < corner_ratio < 0.3:
                sub_ops = [
                    ("trapezoidal", (1.0 - corner_ratio) * th, angle, sid),
                    ("isotropic", corner_ratio * th, None, f"{sid}_round"),
                ]
            else:
                sub_ops = [(etch_type, th, angle, sid)]

            res = None
            tot_rem_area = 0.0
            max_exp_w = 0.0
            last_window_intervals: list[list[float]] = []
            last_blocking: list[str] = []
            for sub_type, sub_th, sub_ang, sub_sid in sub_ops:
                sub_before = {k: v for k, v in executor.state.items()}
                step_idx += 1
                gop = GeometryOp(
                    step_index=step_idx,
                    step_id=sub_sid,
                    op_kind="etch",
                    mode=sub_type,
                    monotonicity="subtract",
                    material=mat,
                    params={
                        "materials": [mat],
                        "thickness_um": sub_th,
                        "coord_um": coord,
                        "angle_deg": sub_ang,
                        "isotropic_overetch_frac": iso_frac,
                    },
                    mask_name=mname,
                    mask_def=mdef,
                    raw_cmd=f"etch_step {mat} type={sub_type} thick={sub_th} angle={sub_ang}",
                    cmd_signature=f"etch:{sub_type}" + (":mask" if mname else ""),
                    source_origin="flow_ir",
                )
                res = executor.execute_op(gop)
                _sync_semantic_regions(semantic_regions, executor, "etch", sub_type, mat, None, sub_before, gop.params)
                tot_rem_area += float(res.removed_area_by_mat.get(mat, 0.0))
                if float(res.window.actual_total_window_width_um) > max_exp_w:
                    max_exp_w = float(res.window.actual_total_window_width_um)
                    last_window_intervals = [[a, b] for a, b in res.window.actual_exposed_intervals_um]
                    last_blocking = list(res.window.hardmask_blocking_materials)
                render_frames.append(_frame_from_res(res, raw_step))

            assert res is not None
            # Assertion 2: Window exposure check for patterned/contact/trench etches!
            photo_active = "Photoresist" in before_state and not before_state["Photoresist"].is_empty
            if photo_active or mname is not None or params.get("opens_trench") or "ct" in sid.lower() or "contact" in sid.lower():
                chk = {
                    "step_id": sid,
                    "kind": "etch_window_exposure",
                    "material": mat,
                    "exposed_width_um": max_exp_w,
                    "removed_area_um2": tot_rem_area,
                    "blocking_materials": last_blocking,
                    "passed": (max_exp_w > 1e-5 and tot_rem_area > 1e-6),
                }
                window_checks.append(chk)
                if not chk["passed"]:
                    window_failures.append({"code": "ETCH_TARGET_NOT_EXPOSED", **chk})

            step_trace.append({
                "step_id": sid,
                "op": op_name,
                "status": "executed",
                "exposed_window_um": last_window_intervals,
                "removed_um2": {mat: tot_rem_area},
            })
            continue

        # --- 8. planarization_cmp ---
        if op_name == "planarization_cmp":
            mat_raw = str(params.get("material") or "all")
            mat_list = ["ALL"] if mat_raw.lower() == "all" else [canon_material(mat_raw) or mat_raw]
            mat_key = mat_list[0]
            stop_coord: float | None = None
            # Exact parity with compiler/primitives.py: stop_probe takes precedence over stop_coord_um,
            # and a missing/unfound probe material is a hard error (never silently fall back to wafer_surface_x).
            if isinstance(params.get("stop_probe"), dict):
                pr = params["stop_probe"]
                py = _eval_float(pr.get("y"), env)
                pm = str(pr.get("material") or substrate_mat)
                pside = str(pr.get("side") or "top")
                poff = _eval_float(pr.get("offset"), env, 0.0) or 0.0
                probed = _probe_layer_x(executor, py, pm, pside) if py is not None else None
                if probed is None:
                    chk = {
                        "step_id": sid,
                        "material": mat_key,
                        "probe_y": py,
                        "probe_material": pm,
                        "probe_side": pside,
                        "hit_ok": False,
                        "residual_ok": False,
                        "passed": False,
                    }
                    cmp_checks.append(chk)
                    cmp_failures.append({"code": "CMP_PROBE_NOT_FOUND", **chk})
                    step_trace.append({"step_id": sid, "op": op_name, "status": "failed_probe", "cmp_check": chk})
                    continue
                stop_coord = probed + poff
            else:
                stop_coord = _eval_float(params.get("stop_coord_um"), env)
                if stop_coord is None:
                    stop_coord = wafer_surface_x

            # Measure target top BEFORE CMP
            if mat_key == "ALL":
                before_target = unary_union([v for v in before_state.values() if not v.is_empty]) if before_state else EMPTY
            else:
                before_target = before_state.get(mat_key, EMPTY)
            target_top_before = float(before_target.bounds[1]) if not before_target.is_empty else None

            step_idx += 1
            gop = GeometryOp(
                step_index=step_idx,
                step_id=sid,
                op_kind="etch",
                mode="cmp",
                monotonicity="subtract",
                material=mat_key,
                params={"materials": mat_list, "coord_um": stop_coord},
                raw_cmd=f"planarization_cmp {mat_key} coord={stop_coord}",
                cmd_signature="etch:cmp",
                source_origin="flow_ir",
            )
            res = executor.execute_op(gop)
            _sync_semantic_regions(semantic_regions, executor, "etch", "cmp", mat_key, None, before_state, gop.params)

            # Assertion 1: CMP hit & residual check!
            total_removed = sum(res.removed_area_by_mat.values())
            after_target = executor.occupied() if mat_key == "ALL" else executor.state.get(mat_key, EMPTY)
            above_box = box(executor.ylo - 1.0, executor.x_top_pad - 50.0, executor.yhi + 1.0, stop_coord - 1e-3)
            res_above = float(after_target.intersection(above_box).area) if not after_target.is_empty else 0.0

            # Mesa polysilicon residual check: outside trench (y > TR_HALF_WIDTH + 0.02) and at/above wafer_surface_x + 0.02
            mesa_res_area = 0.0
            tr_hw = _eval_float(env.get("TR_HALF_WIDTH"), env)
            if mat_key == "PolySilicon" and tr_hw is not None and tr_hw + 0.02 < executor.yhi and not after_target.is_empty:
                mesa_zone = box(tr_hw + 0.02, executor.x_top_pad - 50.0, executor.yhi, wafer_surface_x + 0.02)
                mesa_res_area = float(after_target.intersection(mesa_zone).area)

            hit_ok = total_removed > 1e-6
            residual_ok = (res_above <= 1e-4) and (mesa_res_area <= 1e-4)
            chk = {
                "step_id": sid,
                "material": mat_key,
                "stop_coord_um": stop_coord,
                "target_top_before_um": target_top_before,
                "removed_area_um2": total_removed,
                "residual_above_stop_um2": res_above,
                "mesa_poly_residual_um2": mesa_res_area,
                "hit_ok": hit_ok,
                "residual_ok": residual_ok,
                "passed": hit_ok and residual_ok,
            }
            cmp_checks.append(chk)
            if not hit_ok:
                cmp_failures.append({"code": "CMP_EMPTY_CUT", **chk})
            if res_above > 1e-4:
                cmp_failures.append({"code": "CMP_RESIDUAL_ABOVE_STOP", **chk})
            if mesa_res_area > 1e-4:
                cmp_failures.append({"code": "CMP_MESA_POLY_RESIDUAL", **chk})

            step_trace.append({"step_id": sid, "op": op_name, "status": "executed", "cmp_check": chk})
            render_frames.append(_frame_from_res(res, raw_step))
            continue

        # --- 9. wafer_backgrind ---
        if op_name == "wafer_backgrind":
            loc = _eval_float(params.get("final_thick_expr"), env)
            direction = str(params.get("direction") or "down").lower()
            if loc is not None:
                step_idx += 1
                gop = GeometryOp(
                    step_index=step_idx,
                    step_id=sid,
                    op_kind="transform",
                    mode="cut",
                    monotonicity="transform",
                    material=None,
                    params={"location_um": loc, "direction": direction},
                    raw_cmd=f"wafer_backgrind location={loc} {direction}",
                    cmd_signature="transform:cut",
                    source_origin="flow_ir",
                )
                res = executor.execute_op(gop)
                _sync_semantic_regions(semantic_regions, executor, "transform", "cut", None, None, before_state, gop.params)
                step_trace.append({"step_id": sid, "op": op_name, "status": "executed", "location_um": loc})
                render_frames.append(_frame_from_res(res, raw_step))
            continue

        # --- 10. wafer_flip ---
        if op_name == "wafer_flip":
            step_idx += 1
            pivot_before = executor._flip_pivot_x
            occ_b = executor.occupied()
            expected_pivot = pivot_before if pivot_before is not None else (0.5 * ((occ_b.bounds[1] - 2.0) + occ_b.bounds[3]) if not occ_b.is_empty else 0.0)
            gop = GeometryOp(
                step_index=step_idx,
                step_id=sid,
                op_kind="transform",
                mode="flip",
                monotonicity="transform",
                material=None,
                params={},
                raw_cmd="wafer_flip",
                cmd_signature="transform:flip",
                source_origin="flow_ir",
            )
            res = executor.execute_op(gop)
            front_side_up = not front_side_up
            _sync_semantic_regions(semantic_regions, executor, "transform", "flip", None, None, before_state, {}, flip_pivot_used=expected_pivot)
            step_trace.append({"step_id": sid, "op": op_name, "status": "executed", "front_side_up": front_side_up})
            render_frames.append(_frame_from_res(res, raw_step))
            continue

        # --- 11. terminal_define ---
        if op_name == "terminal_define":
            if params.get("reflect_before", False):
                side = str(params.get("reflect_side") or "left").lower()
                step_idx += 1
                gop = GeometryOp(
                    step_index=step_idx,
                    step_id=f"{sid}_reflect",
                    op_kind="transform",
                    mode="reflect",
                    monotonicity="transform",
                    material=None,
                    params={"direction": side, "keep_original": True},
                    raw_cmd=f"terminal_define reflect {side}",
                    cmd_signature="transform:reflect",
                    source_origin="flow_ir",
                )
                res = executor.execute_op(gop)
                _sync_semantic_regions(semantic_regions, executor, "transform", "reflect", None, None, before_state, gop.params)
                render_frames.append(_frame_from_res(res, raw_step))

            # Assertion 4: Evaluate every declared terminal contact!
            occ_now = executor.occupied()
            wafer_bot_x = float(occ_now.bounds[3]) if not occ_now.is_empty else 0.0
            sub_semi_g = executor.state.get(substrate_mat, EMPTY)
            metal_union = snap(
                unary_union(
                    [mg for mk, mg in executor.state.items() if mk in CONDUCTIVE_METAL_MATERIALS and not mg.is_empty]
                )
            )

            def _check_ohmic_continuity(probe_geom: BaseGeometry, target_metal_geom: BaseGeometry) -> tuple[bool, float]:
                if metal_union.is_empty or sub_semi_g.is_empty or probe_geom.is_empty or target_metal_geom.is_empty:
                    return False, float("inf")
                hit_target = snap(target_metal_geom.intersection(probe_geom))
                if hit_target.is_empty:
                    hit_target = snap(target_metal_geom.intersection(probe_geom.buffer(1e-3)))
                if hit_target.is_empty:
                    return False, float("inf")
                touched_comps = [p for p in iter_polygons(metal_union) if p.distance(hit_target) <= 1e-4]
                if not touched_comps:
                    return False, float("inf")
                # Every connected metal component hit by the contact on target_metal_geom must reach the semiconductor
                max_dist_semi = max(float(p.distance(sub_semi_g)) for p in touched_comps)
                return max_dist_semi <= 1e-4, max_dist_semi

            for c in params.get("contacts") or []:
                cname = str(c.get("name") or "unnamed")
                cmat = canon_material(str(c.get("material") or "")) or ""
                role = str(c.get("semantic_role") or cname).lower()
                target_g = executor.state.get(cmat, EMPTY)
                # Prefer semantic sub-region for gate/sourcepoly when both exist so gate box cannot pass by hitting sourcepoly!
                sem_g = semantic_regions.get("gatepoly" if role == "gate" else role, EMPTY)
                eval_g = sem_g if (role in ("gate", "sourcepoly") and not sem_g.is_empty) else target_g

                if c.get("region"):
                    reg_name = str(c["region"]).strip()
                    # Validate SProcess region naming: <Material>_<1..N> or exact <Material>, where index <= component count
                    m_reg = re.fullmatch(r"([A-Za-z][A-Za-z0-9]*?)(?:_([1-9][0-9]*))?", reg_name)
                    reg_valid = False
                    reg_mat = ""
                    reg_idx: int | None = None
                    comp_count = 0
                    if m_reg:
                        reg_mat = canon_material(m_reg.group(1)) or m_reg.group(1)
                        reg_idx = int(m_reg.group(2)) if m_reg.group(2) else 1
                        mat_g = executor.state.get(reg_mat, EMPTY)
                        comp_count = len(iter_polygons(mat_g)) if not mat_g.is_empty else 0
                        mat_matches = (not cmat) or (reg_mat == cmat)
                        reg_valid = mat_matches and comp_count >= reg_idx
                    reg_area = float(eval_g.area) if (reg_valid and not eval_g.is_empty) else 0.0
                    hit_ok = reg_valid and reg_area > 1e-8
                    chk = {
                        "step_id": sid,
                        "name": cname,
                        "semantic_role": role,
                        "material": cmat,
                        "kind": "region",
                        "region_name": reg_name,
                        "resolved_region_material": reg_mat or None,
                        "region_index": reg_idx,
                        "available_components": comp_count,
                        "region_area_um2": reg_area,
                        "passed": hit_ok,
                    }
                    if not hit_ok:
                        code_reg = "CONTACT_REGION_NOT_FOUND" if not reg_valid else "CONTACT_REGION_EMPTY"
                        contact_failures.append({"code": code_reg, **chk})
                    contact_checks.append(chk)
                elif c.get("box"):
                    b = c["box"]
                    x_probe = c.get("x_probe") if (isinstance(c.get("x_probe"), dict) and c.get("x_probe")) else None
                    xlo = _eval_float(b.get("xlo"), env)
                    xhi = _eval_float(b.get("xhi"), env)
                    if x_probe is not None:
                        # Exact 1:1 parity with compiler/primitives.py:1091,1314-1320:
                        # non-empty contact-level x_probe with explicit material, inset default 0.0 only when absent.
                        py = _eval_float(x_probe.get("y"), env)
                        pm = x_probe.get("material")
                        inset = _eval_float(x_probe.get("inset", 0.0), env)
                        if not pm or py is None or inset is None:
                            chk = {"step_id": sid, "name": cname, "material": cmat, "kind": "box", "passed": False, "reason": "unresolved_contact_probe", "x_probe": x_probe}
                            contact_checks.append(chk)
                            contact_failures.append({"code": "CONTACT_PROBE_NOT_FOUND", **chk})
                            continue
                        top_x = _probe_layer_x(executor, py, str(pm), "top")
                        bot_x = _probe_layer_x(executor, py, str(pm), "bottom")
                        if top_x is None or ("depth" not in x_probe and bot_x is None):
                            chk = {"step_id": sid, "name": cname, "material": cmat, "kind": "box", "passed": False, "reason": "contact_probe_not_found", "x_probe": x_probe}
                            contact_checks.append(chk)
                            contact_failures.append({"code": "CONTACT_PROBE_NOT_FOUND", **chk})
                            continue
                        xlo = top_x + inset
                        if "depth" in x_probe:
                            depth_v = _eval_float(x_probe.get("depth"), env)
                            xhi = (top_x + depth_v) if depth_v is not None else None
                        else:
                            assert bot_x is not None
                            xhi = bot_x - inset
                    ylo = _eval_float(b.get("ylo"), env)
                    yhi = _eval_float(b.get("yhi"), env)
                    if None in (xlo, xhi, ylo, yhi):
                        chk = {"step_id": sid, "name": cname, "material": cmat, "kind": "box", "passed": False, "reason": "unresolved_box_expr", "raw_box": b}
                        contact_checks.append(chk)
                        contact_failures.append({"code": "CONTACT_BOX_UNRESOLVED", **chk})
                        continue
                    cbox = box(min(ylo, yhi), min(xlo, xhi), max(ylo, yhi), max(xlo, xhi))
                    inter_area = float(eval_g.intersection(cbox).area) if not eval_g.is_empty else 0.0
                    actual_hits = {
                        mk: round(float(mg.intersection(cbox).area), 6)
                        for mk, mg in executor.state.items()
                        if not mg.is_empty and mg.intersection(cbox).area > 1e-8
                    }
                    hit_ok = inter_area > 1e-8
                    passed = hit_ok
                    chk: dict[str, Any] = {
                        "step_id": sid,
                        "name": cname,
                        "semantic_role": role,
                        "material": cmat,
                        "kind": "box",
                        "box_ucs": {"xlo": min(xlo, xhi), "xhi": max(xlo, xhi), "ylo": min(ylo, yhi), "yhi": max(ylo, yhi)},
                        "intersection_area_um2": inter_area,
                        "actual_materials_hit": actual_hits,
                        "passed": passed,
                    }
                    if not hit_ok:
                        contact_failures.append({"code": "CONTACT_BOX_MISS", **chk})
                    elif role == "gate" and cmat == "PolySilicon" and not eval_g.is_empty:
                        # Catch floating disconnected gate bodies (>= 0.01 um^2, ignoring sub-nm corner slivers)
                        gate_comps = [p for p in iter_polygons(eval_g) if p.area >= 0.01]
                        uncontacted = [p for p in gate_comps if p.intersection(cbox).area <= 1e-8]
                        if uncontacted:
                            passed = False
                            chk["passed"] = False
                            chk["uncontacted_gate_components"] = len(uncontacted)
                            contact_failures.append({"code": "FLOATING_UNCONTACTED_GATE_COMPONENT", **chk})
                    elif (role in OHMIC_SEMICONDUCTOR_ROLES or cname.lower() in OHMIC_SEMICONDUCTOR_ROLES) and cmat in CONDUCTIVE_METAL_MATERIALS:
                        ohmic_ok, ohmic_dist = _check_ohmic_continuity(cbox, eval_g)
                        chk["ohmic_continuity_checked"] = True
                        chk["ohmic_semiconductor_dist_um"] = round(ohmic_dist, 6) if math.isfinite(ohmic_dist) else None
                        chk["ohmic_continuity_ok"] = ohmic_ok
                        if not ohmic_ok:
                            passed = False
                            chk["passed"] = False
                            contact_failures.append({"code": "CONTACT_OPEN_INSULATED_FROM_SEMICONDUCTOR", **chk})
                    contact_checks.append(chk)
                    contact_overlays.append({"name": cname, "material": cmat, "box_ucs": chk["box_ucs"], "passed": passed})
                elif c.get("point"):
                    pt = c["point"]
                    px = _eval_float(pt.get("x"), env)
                    py = _eval_float(pt.get("y"), env)
                    if px is None or py is None:
                        chk = {"step_id": sid, "name": cname, "material": cmat, "kind": "point", "passed": False, "reason": "unresolved_point_expr"}
                        contact_checks.append(chk)
                        contact_failures.append({"code": "CONTACT_POINT_UNRESOLVED", **chk})
                        continue
                    cpt = Point(py, px)
                    dist = float(eval_g.distance(cpt)) if not eval_g.is_empty else float("inf")
                    hit_ok = dist < 1e-3
                    passed = hit_ok
                    chk = {"step_id": sid, "name": cname, "semantic_role": role, "material": cmat, "kind": "point", "point_ucs": {"x": px, "y": py}, "distance_um": dist, "passed": passed}
                    if not hit_ok:
                        contact_failures.append({"code": "CONTACT_POINT_MISS", **chk})
                    elif (role in OHMIC_SEMICONDUCTOR_ROLES or cname.lower() in OHMIC_SEMICONDUCTOR_ROLES) and cmat in CONDUCTIVE_METAL_MATERIALS:
                        ohmic_ok, ohmic_dist = _check_ohmic_continuity(cpt.buffer(1e-3), eval_g)
                        chk["ohmic_continuity_checked"] = True
                        chk["ohmic_semiconductor_dist_um"] = round(ohmic_dist, 6) if math.isfinite(ohmic_dist) else None
                        chk["ohmic_continuity_ok"] = ohmic_ok
                        if not ohmic_ok:
                            passed = False
                            chk["passed"] = False
                            contact_failures.append({"code": "CONTACT_OPEN_INSULATED_FROM_SEMICONDUCTOR", **chk})
                    contact_checks.append(chk)
                elif c.get("bottom"):
                    touches_bot = (not target_g.is_empty) and (abs(float(target_g.bounds[3]) - wafer_bot_x) < 0.05)
                    passed = touches_bot
                    chk = {
                        "step_id": sid,
                        "name": cname,
                        "semantic_role": role,
                        "material": cmat,
                        "kind": "bottom",
                        "material_max_x_um": float(target_g.bounds[3]) if not target_g.is_empty else None,
                        "wafer_bottom_x_um": wafer_bot_x,
                        "passed": passed,
                    }
                    if not touches_bot:
                        contact_failures.append({"code": "CONTACT_BOTTOM_MISS", **chk})
                    elif cmat in CONDUCTIVE_METAL_MATERIALS:
                        bot_probe = box(executor.ylo, wafer_bot_x - 0.05, executor.yhi, wafer_bot_x + 0.05)
                        ohmic_ok, ohmic_dist = _check_ohmic_continuity(bot_probe, target_g)
                        chk["ohmic_continuity_checked"] = True
                        chk["ohmic_semiconductor_dist_um"] = round(ohmic_dist, 6) if math.isfinite(ohmic_dist) else None
                        chk["ohmic_continuity_ok"] = ohmic_ok
                        if not ohmic_ok:
                            passed = False
                            chk["passed"] = False
                            contact_failures.append({"code": "CONTACT_OPEN_INSULATED_FROM_SEMICONDUCTOR", **chk})
                    contact_checks.append(chk)

            step_trace.append({"step_id": sid, "op": op_name, "status": "executed", "contacts_checked": len(params.get("contacts") or [])})
            continue

        step_trace.append({"step_id": sid, "op": op_name, "status": "unhandled_op"})

    # ==================================================================
    # Assertion 3: Conductive Short-Circuit Check (Final Structure)
    # ==================================================================
    short_checks: list[dict[str, Any]] = []
    short_failures: list[dict[str, Any]] = []
    gate_g = semantic_regions.get("gatepoly", EMPTY)
    if gate_g.is_empty:
        # Fallback: locate PolySilicon connected component hit by gate contact box
        poly_all = executor.state.get("PolySilicon", EMPTY)
        if not poly_all.is_empty:
            gate_boxes = [
                box(c["box_ucs"]["ylo"], c["box_ucs"]["xlo"], c["box_ucs"]["yhi"], c["box_ucs"]["xhi"])
                for c in contact_checks
                if c.get("kind") == "box" and c.get("semantic_role") == "gate" and c.get("box_ucs")
            ]
            if gate_boxes:
                gb_u = unary_union(gate_boxes)
                gate_pieces = [p for p in iter_polygons(poly_all) if p.intersects(gb_u)]
                gate_g = unary_union(gate_pieces) if gate_pieces else poly_all
            else:
                gate_g = poly_all

    source_poly_g = semantic_regions.get("sourcepoly", EMPTY)
    front_metal_parts = [semantic_regions.get("metal", EMPTY), semantic_regions.get("barrier", EMPTY)]
    front_metal_g = snap(unary_union([g for g in front_metal_parts if not g.is_empty]))
    if front_metal_g.is_empty:
        # Fallback: union frontside Aluminum/Tungsten/TiN/Titanium near wafer surface
        fparts = []
        for m in ("Aluminum", "Tungsten", "TiN", "Titanium", "Copper"):
            mg = executor.state.get(m, EMPTY)
            if not mg.is_empty:
                for p in iter_polygons(mg):
                    if p.bounds[1] <= wafer_surface_x + 5.0:
                        fparts.append(p)
        front_metal_g = snap(unary_union(fparts)) if fparts else EMPTY

    if not gate_g.is_empty and not front_metal_g.is_empty:
        d_gm = float(gate_g.distance(front_metal_g))
        chk_gm = {"pair": "GatePoly <-> FrontMetal", "min_distance_um": d_gm, "passed": d_gm > 1e-4}
        short_checks.append(chk_gm)
        if not chk_gm["passed"]:
            short_failures.append({"code": "GATE_TO_METAL_SHORT", **chk_gm})

    if not gate_g.is_empty and not source_poly_g.is_empty:
        d_gs = float(gate_g.distance(source_poly_g))
        ipo_tgt = _eval_float(env.get("IPO_LENGTH"), env)
        min_gs_req = max(1e-4, 0.5 * ipo_tgt) if (ipo_tgt is not None and ipo_tgt > 0) else 1e-4
        chk_gs = {
            "pair": "GatePoly <-> SourcePoly",
            "min_distance_um": round(d_gs, 6),
            "min_required_um": round(min_gs_req, 6),
            "passed": d_gs >= min_gs_req,
        }
        short_checks.append(chk_gs)
        if not chk_gs["passed"]:
            code_gs = "GATE_TO_SOURCEPOLY_SHORT" if d_gs <= 1e-4 else "IPO_CORNER_THINNING_VIOLATION"
            short_failures.append({"code": code_gs, **chk_gs})

    sub_g = executor.state.get(substrate_mat, EMPTY)
    if not gate_g.is_empty and not sub_g.is_empty:
        d_g_sub = float(gate_g.distance(sub_g))
        chk_gsub = {"pair": f"GatePoly <-> {substrate_mat}", "min_distance_um": d_g_sub, "passed": d_g_sub > 1e-4}
        short_checks.append(chk_gsub)
        if not chk_gsub["passed"]:
            short_failures.append({"code": "GATE_TO_SUBSTRATE_SHORT", **chk_gsub})

    # ==================================================================
    # Assertion 5: Topology Integrity (Enclosed Voids, Floating Islands, Overlap)
    # ==================================================================
    topo_failures: list[dict[str, Any]] = []
    occ_final = executor.occupied()
    dom_final = executor._domain_box()
    enclosed_voids: list[dict[str, Any]] = []
    floating_fragments: list[dict[str, Any]] = []
    max_overlap = 0.0

    if not occ_final.is_empty:
        # Check enclosed voids (interior holes inside occupied() OR void polygons detached from top_air & bottom)
        void_all = snap(dom_final.difference(occ_final))
        top_x = dom_final.bounds[1]
        bot_x = dom_final.bounds[3]
        for vp in iter_polygons(void_all):
            touches_ext = (vp.bounds[1] <= top_x + 1e-3) or (vp.bounds[3] >= bot_x - 1e-3)
            if not touches_ext and vp.area > 1e-4:
                vinfo = {
                    "area_um2": round(float(vp.area), 6),
                    "bounds_ucs": [round(vp.bounds[1], 4), round(vp.bounds[0], 4), round(vp.bounds[3], 4), round(vp.bounds[2], 4)],
                    "centroid_ucs": [round(vp.centroid.y, 4), round(vp.centroid.x, 4)],
                }
                enclosed_voids.append(vinfo)
                topo_failures.append({"code": "UNEXPECTED_ENCLOSED_VOID", **vinfo})

        # Check floating isolated fragments (disconnected from the rest of the wafer solids)
        for mk, mg in executor.state.items():
            if mg.is_empty:
                continue
            other_u = unary_union([v for k, v in executor.state.items() if k != mk and not v.is_empty])
            for p in iter_polygons(mg):
                d_other = float(p.distance(other_u)) if not other_u.is_empty else 0.0
                if d_other > 1e-3:
                    finfo = {
                        "material": mk,
                        "area_um2": round(float(p.area), 6),
                        "distance_to_wafer_um": round(d_other, 5),
                        "bounds_ucs": [round(p.bounds[1], 4), round(p.bounds[0], 4), round(p.bounds[3], 4), round(p.bounds[2], 4)],
                    }
                    floating_fragments.append(finfo)
                    topo_failures.append({"code": "FLOATING_ISOLATED_FRAGMENT", **finfo})

        # Pairwise overlap check
        mat_keys = [k for k, v in executor.state.items() if not v.is_empty]
        for i_k in range(len(mat_keys)):
            for j_k in range(i_k + 1, len(mat_keys)):
                ov = float(executor.state[mat_keys[i_k]].intersection(executor.state[mat_keys[j_k]]).area)
                if ov > max_overlap:
                    max_overlap = ov
        if max_overlap > 1e-6:
            topo_failures.append({"code": "MATERIAL_OVERLAP", "max_overlap_um2": max_overlap})

    assertions = {
        "cmp_hit_and_residual": {
            "passed": len(cmp_failures) == 0,
            "checked_count": len(cmp_checks),
            "checks": cmp_checks,
            "failures": cmp_failures,
        },
        "window_exposure": {
            "passed": len(window_failures) == 0,
            "checked_count": len(window_checks),
            "checks": window_checks,
            "failures": window_failures,
        },
        "conductive_short_circuit": {
            "passed": len(short_failures) == 0,
            "checked_count": len(short_checks),
            "checks": short_checks,
            "failures": short_failures,
        },
        "terminal_contact_hit": {
            "passed": len(contact_failures) == 0,
            "checked_count": len(contact_checks),
            "checks": contact_checks,
            "failures": contact_failures,
        },
        "topology_integrity": {
            "passed": len(topo_failures) == 0,
            "enclosed_void_count": len(enclosed_voids),
            "floating_fragment_count": len(floating_fragments),
            "max_overlap_um2": max_overlap,
            "enclosed_voids": enclosed_voids,
            "floating_fragments": floating_fragments,
            "failures": topo_failures,
        },
    }

    overall_pass = (len(schema_errors) == 0) and all(a["passed"] for a in assertions.values())

    # Attach exact emitted single-step SProcess Tcl code (when supplied by FlowCompiler)
    if step_sprocess_code:
        def _lookup_tcl(sid_key: str) -> str | None:
            if sid_key in step_sprocess_code:
                return step_sprocess_code[sid_key]
            for suf in ("_round", "_reflect"):
                if sid_key.endswith(suf) and sid_key[: -len(suf)] in step_sprocess_code:
                    return step_sprocess_code[sid_key[: -len(suf)]]
            m_lyr = re.match(r"^(.+)_l\d+$", sid_key)
            if m_lyr and m_lyr.group(1) in step_sprocess_code:
                return step_sprocess_code[m_lyr.group(1)]
            return None

        for st_item in step_trace:
            tcl_code = _lookup_tcl(str(st_item.get("step_id") or ""))
            if tcl_code:
                st_item["sprocess_cmd"] = tcl_code
        for fr in render_frames:
            tcl_code = _lookup_tcl(str(fr.get("step_id") or ""))
            if tcl_code:
                fr["sprocess_cmd"] = tcl_code
                fr["raw_cmd"] = tcl_code

    report_html_path: str | None = None
    if out_dir is not None:
        out_p = Path(out_dir)
        out_p.mkdir(parents=True, exist_ok=True)
        if render and render_frames:
            html_p = render_comparison_html(
                f"{ir_doc.get('flow_id', 'flow_ir')}_verify2d",
                render_frames,
                None,
                None,
                out_p / "report",
                zoom_x_max=zoom_x_max,
                contact_overlays=contact_overlays,
            )
            report_html_path = str(html_p)

    report = {
        "flow_id": ir_doc.get("flow_id"),
        "device_family": ir_doc.get("device_family"),
        "split_id": split_id,
        "source_ir_path": source_ir_path,
        "coord_convention": "coord.ucs",
        "overall_pass": overall_pass,
        "schema_status": schema_status,
        "schema_valid": (schema_status == "passed") if schema_status != "skipped" else None,
        "schema_errors": schema_errors,
        "warnings": warnings,
        "summary": {k: v["passed"] for k, v in assertions.items()},
        "assertions": assertions,
        "executed_geometry_steps": len(render_frames),
        "total_flow_steps": len(steps_expanded),
        "resolved_swb_values": {k: v for k, v in sorted(env.items()) if isinstance(v, (int, float, str, bool))},
        "report_html": report_html_path,
        "step_sprocess_code": dict(step_sprocess_code) if step_sprocess_code else {},
        "steps": step_trace,
    }

    if out_dir is not None:
        (Path(out_dir) / "verify_2d_report.json").write_text(
            json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
        )
    return report


def _check_selective_exposure(executor: BooleanProcessEngine, sel_mats: list[str]) -> tuple[float, list[str]]:
    """Measure exposed lateral width of selective seed materials touching top_air."""
    seeds = [executor.state[m] for m in sel_mats if m in executor.state and not executor.state[m].is_empty]
    if not seeds:
        return 0.0, ["<seed_material_absent>"]
    saved = {m: executor.state[m] for m in sel_mats if m in executor.state}
    seed_u = snap(unary_union(seeds))
    for m in saved:
        del executor.state[m]
    executor.state["__SEL_SEED__"] = seed_u
    exp_iv, blockers, _, _, _ = executor._compute_exposed_intervals_and_top(
        "__SEL_SEED__", [(executor.ylo, executor.yhi)]
    )
    del executor.state["__SEL_SEED__"]
    executor.state.update(saved)
    return float(sum(b - a for a, b in exp_iv)), blockers


def _frame_from_res(r: Any, raw_step: dict[str, Any] | None = None) -> dict[str, Any]:
    raw_step = raw_step or {}
    stage_tag = str(raw_step.get("stage_tag") or "")
    note = str(raw_step.get("notes") or raw_step.get("note") or raw_step.get("description") or "")
    flow_op = str(raw_step.get("op") or "")
    flow_mode = str(raw_step.get("mode") or "")
    raw_cmd = r.op.raw_cmd
    if flow_op:
        hdr = f"[Flow IR · {flow_op}" + (f" / {flow_mode}" if flow_mode else "") + "]"
        raw_cmd = f"{hdr}\n{r.op.raw_cmd}"
        if note:
            raw_cmd += f"\n# {note}"
    merged_params: dict[str, Any] = {}
    if raw_step.get("params"):
        merged_params["flow_ir_params"] = raw_step["params"]
    if raw_step.get("targets"):
        merged_params["flow_ir_targets"] = raw_step["targets"]
    if r.op.params:
        merged_params["resolved_2d_params"] = r.op.params
    return {
        "step_index": r.op.step_index,
        "step_id": r.op.step_id,
        "cmd_signature": r.op.cmd_signature,
        "raw_cmd": raw_cmd,
        "source_origin": r.op.source_origin or "flow_ir",
        "stage_tag": stage_tag,
        "note": note,
        "params": merged_params or r.op.params,
        "boolean_verb": r.boolean_expr.verb,
        "boolean_formula": r.boolean_expr.formula,
        "bool_window_um": [[a, b] for a, b in r.window.actual_exposed_intervals_um],
        "bool_dx_um": r.dims.actual_vertical_depth_um,
        "added_area_by_mat": r.added_area_by_mat,
        "removed_area_by_mat": r.removed_area_by_mat,
        "monotonicity_ok": r.monotonicity_ok,
        "regions_ucs": r.regions_geojson,
    }
