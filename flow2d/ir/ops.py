# SPDX-License-Identifier: LicenseRef-MITNC-1.0
# Copyright (c) 2026 Aaron Fang
"""Core IR dataclasses linking process-flow/DOE commands, lateral windows, and 2D Boolean ops."""
from __future__ import annotations

from dataclasses import dataclass, field, asdict
from typing import Any, Literal

Monotonicity = Literal["init", "add", "subtract", "convert", "transform", "noop"]


@dataclass
class MaskDef:
    """1D lateral mask intervals in depth-downward 2D UCS (y-axis, um).

    In depth-downward 2D UCS:
      - positive (default) mask: `segments` specify OPAQUE / PROTECTED (photoresist kept)
        OR wait — polarity semantics depend on whether used in `photo` vs `etch mask=`!
        We store the raw segments & declared polarity verbatim and apply the exact
        TDR-verified polarity rule in the Boolean executor.
    """

    name: str
    segments: list[tuple[float, float]]
    polarity: Literal["positive", "negative"] = "positive"
    syntax_form: str = "segments"  # "segments" | "left_right" | "doe_window"
    raw_cmd: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "segments": [[float(a), float(b)] for a, b in self.segments],
            "polarity": self.polarity,
            "syntax_form": self.syntax_form,
            "raw_cmd": self.raw_cmd,
        }


@dataclass
class GeometryOp:
    """Normalized geometry-changing process command (no implant / no inert anneal)."""

    step_index: int
    step_id: str
    op_kind: str  # init | epi | deposit | photo | etch | strip | oxidize | transform
    mode: str  # e.g. isotropic | anisotropic | trapezoidal | directional | cmp | fill | flip | stretch | reflect | cut | dry_o2 | wet_o2
    monotonicity: Monotonicity
    material: str | None = None
    params: dict[str, Any] = field(default_factory=dict)
    mask_name: str | None = None
    mask_def: MaskDef | None = None
    line_no: int = 0
    raw_cmd: str = ""
    cmd_signature: str = ""  # Canonical command syntax form, e.g. "etch:anisotropic:mask"
    source_origin: str = "sprocess_cmd"  # "sprocess_cmd" | "doe_layout"
    note: str = ""

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        if self.mask_def is not None:
            d["mask_def"] = self.mask_def.to_dict()
        return d


@dataclass
class BooleanExpr:
    """Explicit, inspectable Boolean language representation of a process step."""

    verb: Literal["INIT", "ADD", "SUBTRACT", "CONVERT_GROW", "TRANSFORM", "NOOP"]
    target_material: str | None
    formula: str
    args: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class WindowMeasurement:
    """Actual lateral opening windows (y-axis in coord.ucs, um) active during an etch/deposit."""

    declared_mask_name: str | None = None
    declared_mask_polarity: str | None = None
    mask_open_intervals_um: list[tuple[float, float]] = field(default_factory=list)
    hardmask_blocking_materials: list[str] = field(default_factory=list)
    actual_exposed_intervals_um: list[tuple[float, float]] = field(default_factory=list)
    actual_total_window_width_um: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "declared_mask_name": self.declared_mask_name,
            "declared_mask_polarity": self.declared_mask_polarity,
            "mask_open_intervals_um": [[a, b] for a, b in self.mask_open_intervals_um],
            "hardmask_blocking_materials": list(self.hardmask_blocking_materials),
            "actual_exposed_intervals_um": [[a, b] for a, b in self.actual_exposed_intervals_um],
            "actual_total_window_width_um": self.actual_total_window_width_um,
        }


@dataclass
class EtchDimensionMeasurement:
    """Actual dimensions removed or added in a single step (in coord.ucs, um)."""

    requested_thickness_um: float | None = None
    requested_coord_um: float | None = None
    requested_angle_deg: float | None = None
    actual_vertical_depth_um: float = 0.0
    actual_lateral_left_um: float = 0.0
    actual_lateral_right_um: float = 0.0
    actual_removed_area_um2: float = 0.0
    actual_added_area_um2: float = 0.0
    x_before_top_um: float | None = None
    x_after_top_um: float | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class StepExecutionResult:
    """Full record of one executed Boolean step."""

    op: GeometryOp
    boolean_expr: BooleanExpr
    window: WindowMeasurement
    dims: EtchDimensionMeasurement
    regions_geojson: dict[str, Any] = field(default_factory=dict)
    added_area_by_mat: dict[str, float] = field(default_factory=dict)
    removed_area_by_mat: dict[str, float] = field(default_factory=dict)
    max_overlap_um2: float = 0.0
    monotonicity_ok: bool = True
    warnings: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "op": self.op.to_dict(),
            "boolean_expr": self.boolean_expr.to_dict(),
            "window": self.window.to_dict(),
            "dims": self.dims.to_dict(),
            "added_area_by_mat": self.added_area_by_mat,
            "removed_area_by_mat": self.removed_area_by_mat,
            "max_overlap_um2": self.max_overlap_um2,
            "monotonicity_ok": self.monotonicity_ok,
            "warnings": self.warnings,
        }
