#!/usr/bin/env python3
# SPDX-License-Identifier: LicenseRef-MITNC-1.0
# Copyright (c) 2026 Aaron Fang
"""Standalone CLI for tcad-flow2d (open-source 2D Boolean + ViennaPS 2D exporter)."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from flow2d.backends.viennaps_adapter import (  # noqa: E402
    ViennaPSBackendUnavailable,
    export_viennaps_script,
    run_viennaps_ops,
    viennaps_available,
)
from flow2d.boolean_engine.executor import run_ops_boolean  # noqa: E402
from flow2d.boolean_engine.renderer import render_comparison_html  # noqa: E402
from flow2d.ir.verify_ir import replay_flow_ir  # noqa: E402
from flow2d.parsers.doe_layout import parse_doe_and_layout  # noqa: E402


def _serialize_bool_steps(results: list[Any]) -> list[dict[str, Any]]:
    return [
        {
            "step_index": r.op.step_index,
            "step_id": r.op.step_id,
            "cmd_signature": r.op.cmd_signature,
            "raw_cmd": r.op.raw_cmd,
            "source_origin": r.op.source_origin,
            "params": r.op.params,
            "boolean_verb": r.boolean_expr.verb,
            "boolean_formula": r.boolean_expr.formula,
            "bool_window_um": [[a, b] for a, b in r.window.actual_exposed_intervals_um],
            "bool_dx_um": r.dims.actual_vertical_depth_um,
            "added_area_by_mat": r.added_area_by_mat,
            "removed_area_by_mat": r.removed_area_by_mat,
            "monotonicity_ok": r.monotonicity_ok,
            "regions_ucs": r.regions_geojson,
        }
        for r in results
    ]


def cmd_run_doe(args: argparse.Namespace) -> None:
    ops = parse_doe_and_layout(Path(args.doe), Path(args.layout))
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    summary: dict[str, Any] = {
        "backend": args.backend,
        "viennaps_available": viennaps_available(),
        "step_count": len(ops),
        "out": str(out_dir),
    }

    if args.backend in ("boolean", "both"):
        _, results = run_ops_boolean(ops)
        steps_data = _serialize_bool_steps(results)
        payload = {
            "source_origin": "doe_layout",
            "doe_path": str(args.doe),
            "layout_path": str(args.layout),
            "coord_system": "coord.ucs",
            "steps": [r.to_dict() for r in results],
        }
        (out_dir / "boolean_flow.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        if args.render:
            html_path = render_comparison_html(
                Path(args.doe).stem, steps_data, None, None, out_dir / "report", zoom_x_max=args.zoom_x
            )
            summary["report_html"] = str(html_path)

    if args.export_viennaps or args.backend in ("viennaps", "both"):
        script_path = out_dir / "viennaps_flow2d.py"
        export_viennaps_script(ops, script_path, grid_delta=args.grid_delta, title=f"ViennaPS 2D: {Path(args.doe).stem}")
        summary["viennaps_script"] = str(script_path)
        if args.backend == "viennaps":
            try:
                run_viennaps_ops(ops, out_dir, grid_delta=args.grid_delta)
                summary["viennaps_executed"] = True
            except ViennaPSBackendUnavailable as exc:
                summary["viennaps_executed"] = False
                summary["note"] = str(exc)
                print(json.dumps(summary, ensure_ascii=False, indent=2))
                sys.exit(2)

    print(json.dumps(summary, ensure_ascii=False, indent=2))


def cmd_verify_ir(args: argparse.Namespace) -> None:
    params: dict[str, Any] = {}
    if args.params:
        raw = json.loads(Path(args.params).read_text(encoding="utf-8"))
        if isinstance(raw, dict):
            params.update(raw)
    for item in args.set_var or []:
        k, v = item.split("=", 1)
        try:
            params[k] = float(v)
        except ValueError:
            params[k] = v

    report = replay_flow_ir(
        Path(args.ir),
        params or None,
        split_id=args.split,
        out_dir=Path(args.out),
        render=args.render,
        zoom_x_max=args.zoom_x,
        validate_schema=not args.no_schema,
    )
    print(
        json.dumps(
            {
                "flow_id": report["flow_id"],
                "split_id": report["split_id"],
                "overall_pass": report["overall_pass"],
                "schema_valid": report["schema_valid"],
                "summary": report["summary"],
                "executed_geometry_steps": report["executed_geometry_steps"],
                "report_html": report["report_html"],
            },
            ensure_ascii=False,
            indent=2,
        )
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="tcad-flow2d: Open 2D Boolean Geometry & ViennaPS 2D Exporter")
    sub = parser.add_subparsers(dest="subcmd", required=True)

    p_doe = sub.add_parser("run-doe", help="Run DOE CSV + Layout JSON with Boolean engine and/or export ViennaPS script")
    p_doe.add_argument("--doe", required=True)
    p_doe.add_argument("--layout", required=True)
    p_doe.add_argument("--out", required=True)
    p_doe.add_argument("--backend", choices=("boolean", "viennaps", "both"), default="both")
    p_doe.add_argument("--export-viennaps", action="store_true")
    p_doe.add_argument("--grid-delta", type=float, default=0.01)
    p_doe.add_argument("--render", action="store_true")
    p_doe.add_argument("--zoom-x", type=float, default=6.0)
    p_doe.set_defaults(func=cmd_run_doe)

    p_vir = sub.add_parser("verify-ir", help="Replay open Flow IR JSON in 2D and run 5 structural assertions")
    p_vir.add_argument("--ir", required=True)
    p_vir.add_argument("--params", default=None)
    p_vir.add_argument("--split", default=None)
    p_vir.add_argument("--set", dest="set_var", action="append")
    p_vir.add_argument("--out", required=True)
    p_vir.add_argument("--render", action="store_true")
    p_vir.add_argument("--zoom-x", type=float, default=6.0)
    p_vir.add_argument("--no-schema", action="store_true")
    p_vir.set_defaults(func=cmd_verify_ir)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
