# SPDX-License-Identifier: LicenseRef-MITNC-1.0
# Copyright (c) 2026 Aaron Fang
"""Pure 2D geometric Boolean engine for open DOE+Layout process flows."""
from .executor import BooleanProcessEngine, run_ops_boolean

__all__ = ["BooleanProcessEngine", "run_ops_boolean"]
