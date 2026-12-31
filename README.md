# tcad-flow2d

Open-source **2D process-flow Boolean geometry engine** and **ViennaPS 2D Python exporter**, sanitized from commercial TCAD dependencies.

![tcad-flow2d 2D Trench MOS step-by-step demo](docs/tcad_flow2d_demo.gif)

See [CHANGELOG.md](CHANGELOG.md) for v1.0.0 release notes.

## Features

- **Zero commercial dependencies**: Standalone Python package with no commercial TCAD binaries, proprietary mesh readers, or external example archives.
- **Open Inputs**: Reads plain `DOE CSV + Layout JSON` (`run-doe`) or `Flow IR JSON` (`verify-ir`).
- **Dual Backends**:
  - `boolean`: Pure Shapely 2D Boolean executor + offline interactive SVG/HTML step viewer (`review.html`).
  - `viennaps`: Generates runnable **ViennaPS 2D** Python scripts (`vps.setDimension(2)`, `vps.Domain`, `vps.MakePlane`, `vps.IsotropicProcess`, `vps.DirectionalProcess`, `.vtp`/`.vtu` exports) with automatic coordinate conversion (`x_vps = y_flow2d`, `y_vps = -x_flow2d`).

## Quick Start

```bash
# Run pure 2D Boolean preview + interactive HTML + export ViennaPS 2D script
python flow2d_cli.py run-doe \
  --doe examples/trench_mos_doe.csv \
  --layout examples/trench_mos_layout.json \
  --out ./out_demo --backend both --render --zoom-x 3.5

# Run generated ViennaPS script (when ViennaPS is installed)
pip install ViennaPS
python ./out_demo/viennaps_flow2d.py
```

## License

MIT + NO CLAUDE License (`MITNC-1.0`, `SPDX-License-Identifier: LicenseRef-MITNC-1.0` — see [LICENSE](LICENSE)). Not affiliated with, endorsed by, or sponsored by ViennaTools or TU Wien.
