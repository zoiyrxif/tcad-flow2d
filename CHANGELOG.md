# Changelog

All notable changes to **tcad-flow2d** are documented in this file.

## [1.0.0] - 2026-12-31

Initial public release under the **MIT + NO CLAUDE License (MITNC-1.0)**.

### Added
- **Open 2D Boolean Engine**: Pure Shapely 2D geometry executor (`run-doe` and `verify-ir`) with strict monotonicity verification and zero commercial TCAD dependencies.
- **ViennaPS 4.x Backend Adapter (`flow2d/backends/viennaps_adapter.py`)**:
  - Converts depth-downward 2D UCS coordinates (`y` lateral, `x` downward) to ViennaPS 2D (`x` lateral, `y` upward).
  - Maps canonical semiconductor materials (`Silicon -> Si`, `Oxide -> SiO2`, `Nitride -> Si3N4`, `PolySilicon -> PolySi`, `Photoresist -> Mask`, `Aluminum -> Metal`, etc.).
  - **Real 2D lateral mask geometry**: builds `viennals.d2.Box` + `MakeGeometry` + `BooleanOperation` mask level-sets for trench and contact openings, attaches `maskMaterial=vps.Material.Mask`, and strips temporary masks after each etch step.
  - Emits `.vtp` surface meshes per step and `final_volume.vtu` (`domain.saveVolumeMesh("final")`).
- **Interactive English HTML Viewer (`report/review.html`)**: Split-pane native-SVG cross-section viewer with wheel/box zoom, pan, live coordinate & material readout, manual CD ruler with undo/redo/CSV export, and full step inspector.
- **Animated Usage Demo**: Added `docs/tcad_flow2d_demo.gif` showing step-by-step 2D Trench MOS process evolution.

### Security & Reliability
- Replaced `eval()` in `flow2d/ir/verify_ir.py` with a restricted AST-based arithmetic/logical evaluator (`_safe_eval`).
- Serialized untrusted strings in generated ViennaPS Python scripts via `json.dumps` and sanitized filename slugs.
- Reported explicit `schema_status` (`passed` / `failed` / `skipped`) instead of returning `schema_valid=True` when the schema file is absent.
- Moved `jsonschema>=4.18` and `pyyaml>=6.0` into required `dependencies` in `pyproject.toml`.
- CLI now exits with non-zero code (`2`) when `--backend viennaps` is requested without `viennaps` installed.

### Verified Environment
- Local: Windows Python 3.11 (`numpy`, `shapely`, `jsonschema`, `pyyaml`).
- VM: Linux Python 3.12.16 with **ViennaPS 4.8.0** (full 13-step masked Trench MOS DOE executed end-to-end: 3,602 nodes / 6,962 triangles / `final_volume.vtu`).
