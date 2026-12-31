# SPDX-License-Identifier: LicenseRef-MITNC-1.0
# Copyright (c) 2026 Aaron Fang
"""Self-contained verification suite for flow2d-viennaps (no commercial TCAD deps)."""
from __future__ import annotations

import json
import py_compile
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from flow2d.backends.viennaps_adapter import export_viennaps_script, viennaps_available  # noqa: E402
from flow2d.boolean_engine.executor import run_ops_boolean  # noqa: E402
from flow2d.boolean_engine.renderer import render_comparison_html  # noqa: E402
from flow2d.ir.materials import canon_material, to_viennaps_material  # noqa: E402
from flow2d.parsers.doe_layout import parse_doe_and_layout  # noqa: E402
from flow2d_cli import _serialize_bool_steps  # noqa: E402

EXAMPLES = ROOT / "examples"


def test_materials_mapping() -> None:
    assert canon_material("sio2") == "Oxide"
    assert to_viennaps_material("Silicon") == "Si"
    assert to_viennaps_material("Oxide") == "SiO2"
    assert to_viennaps_material("Nitride") == "Si3N4"
    assert to_viennaps_material("PolySilicon") == "PolySi"
    assert to_viennaps_material("Photo") == "Mask"
    assert to_viennaps_material("Aluminum") == "Metal"
    print("PASS test_materials_mapping")


def test_doe_boolean_and_html_render() -> None:
    ops = parse_doe_and_layout(EXAMPLES / "trench_mos_doe.csv", EXAMPLES / "trench_mos_layout.json")
    assert len(ops) == 13
    _, results = run_ops_boolean(ops)
    for r in results:
        assert r.monotonicity_ok, f"Monotonicity failed: {r.op.step_id}"
        assert r.max_overlap_um2 < 1e-7
    with tempfile.TemporaryDirectory() as td:
        html_p = render_comparison_html("doe_smoke", _serialize_bool_steps(results), None, None, Path(td), zoom_x_max=3.5)
        assert html_p.exists() and html_p.stat().st_size > 1000
    print("PASS test_doe_boolean_and_html_render")


def test_viennaps_script_export_compiles() -> None:
    ops = parse_doe_and_layout(EXAMPLES / "trench_mos_doe.csv", EXAMPLES / "trench_mos_layout.json")
    with tempfile.TemporaryDirectory() as td:
        script_path = Path(td) / "viennaps_flow2d.py"
        code = export_viennaps_script(ops, script_path, grid_delta=0.01, title="Trench MOS 2D Demo")
        assert script_path.exists()
        assert "vps.setDimension(2)" in code
        assert "vps.MakePlane" in code
        assert "vps.DirectionalProcess" in code
        assert "vps.IsotropicProcess" in code
        assert "saveSurfaceMesh" in code
        assert "saveVolumeMesh" in code
        assert "DirectionalProcess" in code
        assert "direction=[0.0, -1.0, 0.0]" in code
        assert "_push_mask(" in code
        assert "maskMaterial=vps.Material.Mask" in code
        assert "Synopsys" not in code
        assert "Sentaurus" not in code
        # Ensure emitted Python script is syntactically valid
        py_compile.compile(str(script_path), doraise=True)
    print(f"PASS test_viennaps_script_export_compiles (viennaps_installed={viennaps_available()})")


if __name__ == "__main__":
    test_materials_mapping()
    test_doe_boolean_and_html_render()
    test_viennaps_script_export_compiles()
    print("ALL FLOW2D-VIENNAPS TESTS PASSED")
