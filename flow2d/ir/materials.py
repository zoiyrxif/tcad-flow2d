# SPDX-License-Identifier: LicenseRef-MITNC-1.0
# Copyright (c) 2026 Aaron Fang
"""Material canonicalization and ViennaPS Material enum mapping (no commercial parser deps)."""
from __future__ import annotations

_MATERIAL_CANON = {
    "silicon": "Silicon",
    "si": "Silicon",
    "sige": "SiGe",
    "siliconcarbide": "SiliconCarbide",
    "sic": "SiliconCarbide",
    "4h-sic": "SiliconCarbide",
    "oxide": "Oxide",
    "sio2": "Oxide",
    "hfo2": "HfO2",
    "nitride": "Nitride",
    "si3n4": "Nitride",
    "polysilicon": "PolySilicon",
    "poly": "PolySilicon",
    "photoresist": "Photoresist",
    "photo": "Photoresist",
    "resist": "Photoresist",
    "aluminum": "Aluminum",
    "al": "Aluminum",
    "copper": "Copper",
    "cu": "Copper",
    "tungsten": "Tungsten",
    "titanium": "Titanium",
    "tin": "TiN",
    "tinitride": "TiN",
    "alnitride": "AlN",
    "aln": "AlN",
    "nickel": "Nickel",
    "nickelsilicide": "NickelSilicide",
    "gan": "GaN",
    "algan": "AlGaN",
}

# Mapping from canonical Flow2D material name to ViennaPS Material enum member name.
# Members that have no dedicated built-in ViennaPS enum fall back to explicit comments/defaults.
VIENNAPS_MATERIAL_MAP = {
    "Silicon": "Si",
    "SiGe": "SiGe",
    "SiliconCarbide": "SiC",
    "Oxide": "SiO2",
    "HfO2": "HfO2",
    "Nitride": "Si3N4",
    "PolySilicon": "PolySi",
    "Photoresist": "Mask",
    "Aluminum": "Metal",
    "Copper": "Cu",
    "Tungsten": "W",
    "Titanium": "Ti",
    "TiN": "TiN",
    "AlN": "AlN",
    "Nickel": "Ni",
    "GaN": "GaN",
}


def canon_material(name: str | None) -> str | None:
    if not name:
        return None
    key = name.strip().strip("{}").strip('"').strip("'").strip()
    if not key:
        return None
    return _MATERIAL_CANON.get(key.lower(), key)


def parse_material_list(raw: str | None) -> list[str]:
    if not raw:
        return []
    s = raw.strip()
    if (s.startswith("{") and s.endswith("}")) or (s.startswith('"') and s.endswith('"')):
        s = s[1:-1].strip()
    out: list[str] = []
    for tok in s.split():
        cm = canon_material(tok)
        if cm:
            out.append(cm)
    return out


def to_viennaps_material(name: str | None) -> str:
    """Return a ViennaPS `Material.<Member>` name string for a canonical material."""
    canon = canon_material(name) or "Undefined"
    return VIENNAPS_MATERIAL_MAP.get(canon, "Si")
