"""Separate wheel-shaped components already present in a compound Cry physics stream."""
from __future__ import annotations

from collections import Counter
from dataclasses import replace
import math
import re
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .armor_physics import ArmorMeshSpec

# Reviewed CGAs only. Do not propagate a visual restoration
# to a different vehicle just because it happens to share a CGA directory.
WHEEL_SECTION_VEHICLES = frozenset({
    "AFT-10", "AMPV-30", "AMPV-30-Reaper-LV", "AS-90", "AS21",
    "ASCOD-LT-105", "Abrams-X", "Ajax", "Al-Hussein", "Altay",
    "BM-Oplot", "BMP-2M", "BMPT-2025", "BMPT-72", "BMPT-72-BTN",
    "BMT-72-140", "Borsuk-IFV", "Boxer-Tracked", "CATTB", "CV90120-Ghost",
    "Challenger2-140", "Derivatsiya-2S38", "EMBT", "K2-BlackPanther", "K21-XC-8",
    "KF41", "KNIFV-NLOS", "Kornet-D1", "Leclerc-AZUR", "Leclerc-T40",
    "Leclerc-Termi", "Leopard2-Pz87-140", "Leopard2A6", "Leopard2A6-BTN", "Leopard2A7-140",
    "Leopard2A7DK", "LynxSkyranger", "M1-TTB", "M113-Hellfire", "M2020",
    "M8", "M8-BTN", "M8-MGM-166", "MPF-LT", "Merkava-IV",
    "Merkava-IVM", "NGAFV", "Namer-IFV", "Object195", "Object292",
    "Object490", "Object640-NoSkin", "Otomatic", "PL-01", "PLZ-05",
    "Pantsir-S1", "Puma", "PzH2000", "QN-506", "Sprut-SD-2S25",
    "Stridsvagn2000", "T-14", "T-14-152", "T-14-BTN", "T-15",
    "T-15-Kinzhal", "T-80BVM", "T-90M-Proryv", "T-90MS", "T-90MS-BTN",
    "T249", "TOS-1M", "Type10", "Type100-CSV", "Type99A",
    "Type99A2", "Type99A2-140", "Type99A2-BTN", "Type99B", "VN20",
    "WPB-Anders", "XK3", "XM1302", "XM1302_LV", "XM2001-Crusader",
    "ZBD-100", "ZTQ-15", "ZTZ-20",
})

PAGE4_WHEEL_SECTIONS = frozenset({
    "BM-2T-Stalker", "BMP-3M-Drag125", "BMPT", "BMPT-2017", "BMPT-Proto",
    "C1", "CV90-Mk4", "Centurion-AVRE", "Challenger1-Falc", "Gepard",
    "Griffin-120", "Griffin-50", "Harimau", "K21", "Leopard-Cockerill",
    "Leopard2A4Evo", "Leopard2A4Revo", "Leopard2A5", "M-95-Degman", "M109A6",
    "M2Bradley", "M2Bradley-AAWS-H", "Marder-2-IFV", "Merkava-III", "Pereh",
    "RDF-LT-Ares", "SBS-Pindad", "Strv-122", "T-64BV-2022-2023",
    "T-72B3-NoSkin", "T-80UM", "T-90-Burlak",
})
WHEEL_SECTION_VEHICLES |= PAGE4_WHEEL_SECTIONS
PAGE5_WHEEL_SECTIONS = frozenset({
    "Arjun", "BKM-1", "BMP-1AM", "BMP-3M", "BWP-2000", "CV90105-TML",
    "Challenger1", "ELKE", "FV510", "HSTV-L", "K1A1", "Leclerc-Proto",
    "Leopard2", "M-60T-Sabra", "Merkava-IIB", "Object187", "Olifant-Mk2",
    "PLZ-89", "PTZ-89", "Palmaria", "Stingray2", "T-64BV", "T-90A",
    "Type96B", "Type98G", "Type9910", "VN-17", "VT-4", "VickersMk7", "NM-142",
})
WHEEL_SECTION_VEHICLES |= PAGE5_WHEEL_SECTIONS
PAGE6_WHEEL_SECTIONS = frozenset({
    "Akatsiya2S3", "BMD-4", "BMP-3", "BVP-M2", "C13-TUA", "DFSV",
    "EE-T1-Osorio", "FV101-Kastet", "FV4201-800", "FV438", "Kampfpanzer70",
    "Leopard2AV", "M1", "M60A3-SLEP", "Magach-7A", "Magach-7C",
    "Merkava-IIC", "Object225", "Object287", "Object787", "Sabre",
    "Seongun-915", "Strela-10", "T-72M4-CZ", "T-80U", "T-90", "TAM2-IP",
    "Type89", "Type90", "Type96A", "Wiesel1-HOT", "ZBD-04A",
})
WHEEL_SECTION_VEHICLES |= PAGE6_WHEEL_SECTIONS
PAGE7_WHEEL_SECTIONS = frozenset({
    "AMX-13-DCA", "AMX-40", "BMP-2", "BVP-M-80A", "Begleitpanzer57",
    "FV4201", "FV4201-Mk11", "FV4201-Mk6-Promo", "IT-1", "Leopard1A5",
    "M109", "M551", "M60A2", "M60A3", "Magach-6B",
    "Merkava-I", "Object279", "Object279-Victory", "Stingray1", "T-64A",
    "T-72A", "T-72B", "T-72M1", "T-72Ural", "T-80B",
    "TR-85M1", "Taifun", "Type90-II", "Type96", "VickersVFM5",
    "WZ-1224", "XM1",
})
WHEEL_SECTION_VEHICLES |= PAGE7_WHEEL_SECTIONS
PAGE8_WHEEL_SECTIONS = frozenset({
    "AMX-10P-PAC90", "AMX-30B2", "AMX-30B2-Brenus", "BMD-1", "BMD-1P",
    "BMP-1", "BMP-1P", "BWP-1", "Centurion-MK11", "FV101",
    "FV101-90", "FV4201-Mk2", "FV433Abbot", "FV433Abbot-Mk2", "Gvosdika2S1",
    "IS-7", "M50-Ontos", "M60A1", "Magach-5", "OF-40",
    "Object430", "ShotKalDalet", "T-55M1", "T-62M", "T-64",
    "Type59-IIA", "Type74", "Type80-II", "Type85-IIM", "WZ-501",
    "XM247", "ZSU-23-4-Shilka",
})
WHEEL_SECTION_VEHICLES |= PAGE8_WHEEL_SECTIONS
PAGE9_WHEEL_SECTIONS = frozenset({
    "FV107", "Leopard1", "M-50", "M-51", "M108",
    "M41", "M60", "PT-76", "PT-85", "T-55",
    "T-55-Enigma", "T-62", "T92", "T92LT", "Tiran6",
    "Type59", "Type69", "Type79", "XM800T",
})
WHEEL_SECTION_VEHICLES |= PAGE9_WHEEL_SECTIONS

_WHEEL_CONTAINERS = frozenset(("tread_left_hitbox", "tread_right_hitbox", "hull_proxy"))


def wheel_container(node_name: str) -> bool:
    return node_name.lower() in _WHEEL_CONTAINERS


def _bounds(points):
    axes = list(zip(*points))
    lo, hi = [min(v) for v in axes], [max(v) for v in axes]
    return tuple((a + b) * .5 for a, b in zip(lo, hi)), tuple(b - a for a, b in zip(lo, hi))


def _islands(faces):
    # Use the source indices. Welding by proximity could join a wheel to the
    # surrounding track and reintroduce the full collision envelope.
    parent = {}

    def root(i):
        parent.setdefault(i, i)
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for a, b, c in faces:
        parent[root(b)] = root(a)
        parent[root(c)] = root(a)
    islands = {}
    for fi, (a, _, _) in enumerate(faces):
        islands.setdefault(root(a), []).append(fi)
    return islands.values()


def _cap(mesh, indices):
    # NM-142 has twelve perimeter vertices plus one centre per end.
    # Only its paired track sources use this layout; leave the larger,
    # differently sized hull-proxy volumes in the proxy collection.
    nm142 = (len(indices) == 48 and mesh.source_asset ==
             "objects/vehicles/td/nm-142-atgm/nm-142-atgm--nm-142-atgm.cga"
             and mesh.name.split(" |")[0] in ("tread_left_hitbox", "tread_right_hitbox")
             and mesh.source_material == "Proxy Armor 10")
    if len(indices) != 36 and not nm142:
        return None
    fs = [mesh.faces[i] for i in indices]
    vertices = {i for f in fs for i in f}
    ring = 13 if nm142 else 10
    if len(vertices) != 2 * ring:
        return None
    # Two end planes of a closed surface. Reject pads,
    # suspension boxes and small auxiliary cylinders in the same chunk.
    points = [mesh.vertices[i] for i in vertices]
    if sorted(Counter(round(v[0], 4) for v in points).values()) != [ring, ring]:
        # The ten low-X vertices of the HSTV-L right rear ring straddle
        # a rounding boundary, but each physical plane spans < 10 microns.
        # BMD-4 has two slightly displaced X values in one 10-vertex
        # ring. Keep the actual vertices. Neither exception welds geometry.
        tolerance = {
            "objects/vehicles/lt/hstv-l/hstv-l--hstv-l.cga": .00001,
            "objects/vehicles/afv/bmd-4/bmd-4--bakhcha-u.cga": .00031,
        }.get(mesh.source_asset)
        if tolerance is None or mesh.name.split(" |")[0] != "tread_right_hitbox":
            return None
        xx = sorted(v[0] for v in points)
        if xx[ring] - xx[ring - 1] < .20 or max(xx[ring - 1] - xx[0], xx[-1] - xx[ring]) > tolerance:
            return None
    edges = Counter(tuple(sorted((a, b))) for f in fs for a, b in zip(f, (*f[1:], f[0])))
    if len(edges) != 3 * len(fs) // 2 or any(n != 2 for n in edges.values()):
        return None
    center, span = _bounds(points)
    diameter = min(span[1:])
    if diameter < .35 or diameter < .88 * max(span[1:]):
        return None
    return center, span


def _piece(mesh, faces, **kwargs):
    order = sorted({i for f in faces for i in f})
    remap = {v: i for i, v in enumerate(order)}
    return replace(mesh, vertices=[mesh.vertices[i] for i in order],
                   faces=[[remap[k] for k in tri] for tri in faces], **kwargs)


def split_wheel_sections(meshes: list[ArmorMeshSpec], main: str) -> list[ArmorMeshSpec]:
    """Promote one authored end wheel per small pivot; never resize or duplicate a face."""
    hubs = {}
    offers = {}
    for m in meshes:
        name = m.name.partition(" | ")[0].lower()
        if (m.source_asset == main and m.shape_type == 5 and not m.is_collision_proxy
                and re.fullmatch(r"wheel\d+", name) and m.vertices):
            c, span = _bounds(m.vertices)
            if max(span) <= .18:
                hubs[name] = (c, max(span))
    if not hubs:
        return meshes
    # A rim may be present in both the tread stream and the hull proxy.
    # An already separated stream must not promote the second copy.
    for m in meshes:
        node = m.name.partition(" | ")[0].lower()
        if m.source_asset == main and not m.is_collision_proxy and node.endswith("_rim"):
            hubs.pop(node[:-4], None)
    if not hubs:
        return meshes
    for j, m in enumerate(meshes):
        node = m.name.partition(" | ")[0].lower()
        if (not m.is_collision_proxy or m.source_asset != main or m.shape_type != 1
                or not wheel_container(node)):
            continue
        for indexes in _islands(m.faces):
            cap = _cap(m, indexes)
            if not cap:
                continue
            center, span = cap
            # The small hub must be inside this shell, close to its YZ
            # axis. Some sources offset it along X to the outside wheel.
            hits = [(k, math.dist(c, center)) for k, (c, size) in hubs.items()
                    if min(span[1:]) > 3.5 * size and abs(c[0] - center[0]) < span[0] / 2
                    and math.dist(c[1:], center[1:]) < .13 and math.dist(c, center) < .18]
            if len(hits) == 1:
                key, delta = hits[0]
                offers.setdefault(key, []).append((node == "hull_proxy", delta, j, indexes))

    selected = {}
    for k, options in offers.items():
        # The exact same section can be embedded in both hull and track.
        # Use the track copy, keep every other copy as a removable proxy.
        _, _, j, indices = min(options)
        selected.setdefault(j, []).append((k, indices))
    result = []
    for j, m in enumerate(meshes):
        if j not in selected:
            result.append(m)
            continue
        taken = set()
        for hub, indices in selected[j]:
            taken.update(indices)
            result.append(_piece(m, [m.faces[i] for i in indices],
                                 name=f"{hub}_rim | {m.source_material}",
                                 is_collision_proxy=False, visible=True,
                                 collection_group="08 | 轮组"))
        rest = [tri for fi, tri in enumerate(m.faces) if fi not in taken]
        if rest:
            result.append(_piece(m, rest))
    return result
