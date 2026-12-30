"""Universal asset resolver for Armored Warfare vehicles (intact / armor / wreck).

Resolves vehicle PAK asset roots, primary CDF/CGA models, CGA 0x823 anchor
attachments, skinned CHR parts, module/skin GeometrySubstitutions, LinkType=0
forced modules, material overrides, palette path fixes, recoil animations, and
universal/detail textures.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field, replace
import fnmatch
import hashlib
from functools import lru_cache
import json
import math
from pathlib import Path
import re
import struct
import threading
from typing import Any, Literal, Sequence
import xml.etree.ElementTree as ET

from .pak_reader import PakRepository, normalize_pak_path
from .material_xml import parse_material_xml, SOURCE_MISSING_SLOTS, SOURCE_RENDER_SLOTS, uses_object195_broken_palette
from .model_variants import MODEL_GROUPS, STOCK_VISUAL_MODULES, selected_model, inactive_slot_files

ExtractMode = Literal["intact", "armor", "wreck"]


@lru_cache(maxsize=1)
def _native_config() -> dict[str, Any]:
    """Read-only configuration shared by plan resolution and cache lookup."""
    path = Path(__file__).resolve().parents[1] / "data" / "native_rules_343.json"
    try:
        obj = json.loads(path.read_text(encoding="utf-8"))
        return obj if isinstance(obj, dict) else {}
    except (OSError, ValueError):
        return {}


@lru_cache(maxsize=1)
def _preview_catalog() -> dict[str, dict]:
    # Legacy callers of make_cache_key have only a tag. HTTP and GLB builds
    # pass their current record directly, including custom catalogs.
    path = Path(__file__).resolve().parents[1] / "data" / "vehicles_343.json"
    if not path.is_file():
        return {}
    return {v["vehicle_tag"]: v for v in json.loads(path.read_text(encoding="utf-8"))["vehicles"]}

_CHUNK_MESH = 0xCCCC0000
_CHUNK_NODE = 0xCCCC000B
_CHUNK_MTL_NAME = 0xCCCC0014

# The active intact CGA remains the binding rig. These families have identical
# base hull positions, triangle indices, UVs and running-gear frames in the PAK,
# but the variants do not publish their own damaged body. No directory search.
_SHARED_WRECK_BODIES = {
    # Same ordered base hull faces, UVs and running-gear frames. The
    # variant's own CGA still supplies its attachment and animation frames.
    "objects/vehicles/td/t-15/t-15--kinzhal.cga":
        "objects/vehicles/td/t-15/t-15--t-15-hifv_damaged.cga",
    "objects/vehicles/mbt/m1a2/m1a2--xm1a3.cga":
        "objects/vehicles/mbt/m1a2/m1a2--m1a2_damaged.cga",
    "objects/vehicles/mbt/m1a1/m1a1--agds.cga":
        "objects/vehicles/mbt/m1a1/m1a1--m1a1_damaged.cga",
    "objects/vehicles/mbt/leclerc/leclerc--t4-140.cga":
        "objects/vehicles/mbt/leclerc/leclerc--leclerc_damaged.cga",
    "objects/vehicles/lt/m8/m8--m8-mgm-166.cga":
        "objects/vehicles/lt/m8/m8--m8_damaged.cga",
    "objects/vehicles/mbt/leopard2a7dk/leopard2a7dk--leopard2a7dk.cga":
        "objects/vehicles/mbt/leopard2a6/leopard2a6--leopard2a6_damaged.cga",
}

# Variant-local damaged bodies when only a shared platform publishes one.
# Use the original vehicle's rig for child nodes and never choose by folder.
# For the last two pairs the matching UV domains and wheel frames survive
# local differences in the intact hull. See page3_49/hull_evidence.json.
_FAMILY_WRECK_BODIES = {
    ("ST1_Hull01", "zbl-09--st1.cga"): "zbl-09--zbl-09_damaged.cga",
    ("VBL-TOW_Hull01", "vblswb--tow.cga"): "vblswb--rh202_damaged.cga",
    # Shared undamaged hull, wheel frames and damage chart. The BMD-2M
    # shares all 13,997 positions and 13,953 UV triangles with the B-30.
    ("T-90A_Hull01", "t-90--t-90a.cga"): "t-90--t-90_damaged.cga",
    ("M1A1-Storm_Hull01", "m1a1--m1a1storm.cga"): "m1a1--m1a1_damaged.cga",
    ("BMD-2M_Hull01", "bmd-2--bmd-2m.cga"): "bmd-2--b-30_damaged.cga",
    # Exact intact hull and UV triangles plus the same wheel frames,
    # except Griffin (17,291 common faces, all 16 running-gear frames).
    ("BMPT-2017_Hull01", "bmpt--bmpt-2017.cga"): "bmpt--bmpt_damaged.cga",
    ("Challenger1-Falc_Hull01", "challenger1--challenger1falcon.cga"): "challenger1--challenger1_damaged.cga",
    ("Griffin-50_Hull01", "griffin--bushmaster.cga"): "griffin--griffin_damaged.cga",
    ("Leopard2A4Revo_Hull01", "leopard2--leopard2a4revo.cga"): "leopard2--leopard2_damaged.cga",
    ("T-90-Burlak_Hull01", "t-90--burlak.cga"): "t-90--t-90_damaged.cga",
    ("BMP-Kurganets-25_Hull01", "kurganec25--kurganec25epocha.cga"): "kurganec25--kurganec25epochabp6_damaged.cga",
    ("Leclerc-T40_Hull01", "leclerc--t40.cga"): "leclerc--leclerc_damaged.cga",
    ("M1A2-SEP-v2_Hull01", "m1a2--m1a2c.cga"): "m1a2--m1a2_damaged.cga",
    ("M1A2-SEP-v2-BTN_Hull01", "m1a2--m1a2c.cga"): "m1a2--m1a2_damaged.cga",
    ("Al-Hussein_Hull01", "challenger1--challenger1hussein.cga"): "challenger1--challenger1_damaged.cga",
    ("MMEV_Hull01", "m1128--mmev.cga"): "m1128--strykermgs_damaged.cga",
    ("ASCOD-LT-105_Hull01", "ascodlt-105--otomelaral52.cga"): "ascodlt-105--hull_damaged.cga",
    # Shared wheel transforms and damage UV chart. The selected variant
    # still supplies its attachment frames and dedicated components.
    ("ASCOD-LT-105_Hull01", "ascodlt-105--m68a1e4.cga"): "ascodlt-105--hull_damaged.cga",
    ("K21_Hull01", "k21-s6--k21-s6-pip.cga"): "k21-s6--k21-s6_damaged.cga",
    # Each variant has the identical intact hull (all position/UV corners)
    # and material as its donor. Keep the variant's own attachment frames.
    ("T-72M4-CZ_Hull01", "t-72b--t-72m4cz.cga"): "t-72b--t-72b_damaged.cga",
    ("VBLSWB_Hull01", "vblswb--atgm.cga"): "vblswb--rh202_damaged.cga",
    ("FV101-Kastet_Hull01", "scorpion90--kastet.cga"): "scorpion90--scorpion90_damaged.cga",
    ("M1_Hull01", "m1--m1_up.cga"): "m1--m1_damaged.cga",
    ("M60A3-SLEP_Hull01", "m60a3--slep.cga"): "m60a3--m60a3_damaged.cga",
}

# The wreck assembly normally suppresses instance expansion because copies can
# already be baked into a damaged mesh. For these pairs the carrier is separate,
# contains none of the template's UV triangles, and keeps its original sockets.
# Values: template, carrier, first and last *mesh* sockets (CSV 01/02 are lids).
_WRECK_INSTANCE_GROUPS = {
    "Sphinx_Hull01": ("sphinx_missile_sphinx.cgf", "sphinx_cannon_atgm_sphinx_damaged.cgf", 1, 2),
    "Type100-CSV_Hull01": ("type100-csv_missle.cgf", "type100-csv_cannon02.cgf", 3, 11),
    "XK3_Hull01": ("xk3_missile_turret_damaged.cgf", "xk3_turret_launcher_damaged.cgf", 1, 2),
    "Abrams-AGDS_Hull01": ("m1a1_missile01_atgm.cgf", "m1a1_cannon_atgm_damaged.cgf", 1, 12),
    "AS21_Hull01": ("as-21_missile.cgf", "as-21_hatch01.cgf", 1, 2),
}


# Destroyed CGA (relative to objects/vehicles), selected CGF, CHR and CGF CRCs.
# The paired LOD-0 UVs and damaged islands are verified in radar53. A stock
# CHR can be in a very different pose, so ordinary coplanar tests miss it.
# Do not infer this from the file name or the absence of animated01 alone.
WRECK_RADAR_PAIRS = {
    "Pantsir-S1_Hull01": ("td/pantsir-s1/pantsir-s1--hull_damaged.cga", "pantsir-s1_turret_damaged.cgf", 0x09325213, 0xf23f39c4),
    "MMEV_Hull01": ("td/m1128/m1128--strykermgs_damaged.cga", "m1128_turret_mmev_damaged.cgf", 0xa26dc61d, 0x53700849),
    "T249_Hull01": ("afv/t249/t249--t249_damaged.cga", "t249_turret_damaged.cgf", 0x62517f42, 0xff96881f),
    "Type625E_Hull01": ("td/type625e/type625e--type625e_damaged.cga", "type625e_turret_damaged.cgf", 0xd6db716a, 0x885a4d1c),
    "Abrams-AGDS_Hull01": ("mbt/m1a1/m1a1--m1a1_damaged.cga", "m1a1_turret_agds_damaged.cgf", 0x79823c6f, 0x5f069ca7),
    "B1Draco_Hull01": ("td/b1draco/b1draco--b1draco_damaged.cga", "b1draco_turret_radar_b1draco_damaged.cgf", 0x26a2eeab, 0xbb7699db),
    "BM-2T-Stalker_Hull01": ("afv/stalker/2t-stalker--2t-stalker_damaged.cga", "2t-stalker_turret_damaged.cgf", 0x75d88a9e, 0xcb0daa68),
    "Gepard_Hull01": ("mbt/gepard/gepard--gepard_damaged.cga", "gepard_turret_damaged.cgf", 0xdbdd67ec, 0x808245c6),
    "AMX-13-DCA_Hull01": ("afv/amx-13-dca/amx-13-dca--amx-13-dca_damaged.cga", "amx-13-dca_turret_damaged.cgf", 0xdaf87dd3, 0xd3707457),
    "XM247_Hull01": ("afv/m48-gau8/m48--xm247_damaged.cga", "xm247_turret_xm247_damaged.cgf", 0x0f1a59b8, 0xa1d131e9),
    "ZSU-23-4-Shilka_Hull01": ("afv/shilka/shilka--shilka_damaged.cga", "shilka_turret_shilka_damaged.cgf", 0xe10ad6bc, 0xaf36c30c),
}

# Same fallback issue with a differently named animation. These are separate
# evidence pairs, not an alias for all meshes from either directory.
WRECK_AIM_PAIRS = {
    "AFT-10_Hull01": ("td/aft-10/aft-10--aft-10_damaged.cga", "aft-10_turret_aft-10_damaged.cgf", 0xfc823df7, 0x01005d57),
    "Strv-122_Hull01": ("mbt/strv-122/strv-122--strv-122_damaged.cga", "strv-122_turret_strv-122_damaged.cgf", 0x1a4fe0a4, 0x46501456),
    "T-90M-Proryv_Hull01": ("mbt/t-90m/t-90m--t-90m_damaged.cga", "t-90m_turret_damaged.cgf", 0x106d4107, 0x55ea35b3),
}
WRECK_ANIMATED_PAIRS = {**WRECK_RADAR_PAIRS, **WRECK_AIM_PAIRS}


def uses_type99a_socket_space(vehicle_tag: str, path: str, name: str, local) -> bool:
    """Recognize the two Type 99A primary meshes authored in CGA-local space."""
    if vehicle_tag != "Type99A_Hull01":
        return False
    frames = {
        ("objects/vehicles/mbt/type99a/type99a_turret.cgf", "g_turret"):
            (0.99925959, 0.03847497, 0.0, 0.0),
        ("objects/vehicles/mbt/type99a/type99a_turret_damaged.cgf", "g_turret_damaged"):
            (0.99843591, 0.05590862, 0.05727087, 0.03035995),
    }
    match = frames.get((path.lower(), name.lower()))
    if not match or len(local) != 16:
        return False
    c, s, y, z = match
    expected = (1, 0, 0, 0, 0, c, -s, y, 0, s, c, z, 0, 0, 0, 1)
    return all(abs(value - ref) < 1e-6 for value, ref in zip(local, expected))


# Standalone MeshPhysicsData with no render stream. Gate by the actual vehicle
# and by a socket in its current CGA, not just a shared directory. Some first
# members of a numbered series use the unnumbered socket (K21). The M8 file
# marked "proxy" contains an authored surface, not the vehicle envelope.
ARMOR_ONLY_BINDINGS = {
    ("Leopard2A6_Hull01", "leopard2a6_applique01_turret_leopard2e_proxy.cgf"): "turret_armor_spaced01",
    ("Leopard2A6-BTN_Hull01", "leopard2a6_applique01_turret_leopard2e_proxy.cgf"): "turret_armor_spaced01",
    ("FV107_Hull01", "fv107_nodest01_hull.cgf"): "hull_nodest",
    ("XM800T_Hull01", "xm800t_cannon_atgm.cgf"): "cannon03",
    ("XM800T_Hull01", "xm800t_nodest01_hull.cgf"): "hull_nodest",
    ("XM800T_Hull01", "xm800t_nodest01_turret_xm800t.cgf"): "turret_nodest",
    ("M113-ACAV_Hull01", "m113a1_nodest01_hull.cgf"): "hull_nodest",
    ("T-55_Hull01", "object155_nodest02_hull.cgf"): "hull_nodest",
    ("T-55-Enigma_Hull01", "object155_nodest02_hull.cgf"): "hull_nodest",
    ("BMD-1P_Hull01", "bmd-1p_cannon_atgm.cgf"): "cannon02",
    ("BMP-1P_Hull01", "bmp-1p_cannon_atgm.cgf"): "cannon02",
    ("Magach-5_Hull01", "magach-5_nodest01_turret_magach-5.cgf"): "turret_nodest",
    ("ZSU-23-4-Shilka_Hull01", "shilka_nodest02_cannonbase_shilka_zsu-23-4.cgf"): "cannonbase02",
    ("OA-82-Jarmila-2_Hull01", "oa-82-jarmilla_noeffect01_cannonbase_oa-82-jarmilla_59recoilless.cgf"): "cannonbase_misc",
    ("VCAC-Mephisto_Hull01", "mephisto_cannon_atgm.cgf"): "cannon",
    ("Arjun_Hull01", "arjun mk-1a_nodest01_hull.cgf"): "hull_nodest",
    ("Arjun_Hull01", "arjun mk-1a_nodest01_turret_arjun mk-1a.cgf"): "turret_nodest",
    ("B1Centauro_Hull01", "b1centauro_nodest_turret_otomelara105.cgf"): "turret",
    ("BMD-2M_Hull01", "bmd-2m_cannon_atgm.cgf"): "cannon02",
    ("CV90105-TML_Hull01", "cv90105-tml_nodest_hull.cgf"): "hull",
    ("ELKE_Hull01", "elke_piston_cannonbase_collision.cgf"): "piston_cannonbase",
    ("ELKE_Hull01", "elke_piston_turret02_collision.cgf"): "piston_turret02",
    ("Leopard2_Hull01", "leopard2_applique01_cannonbase_leopard2_l044_proxy.cgf"): "cannonbase_armor_spaced_stock01",
    ("Leopard2_Hull01", "leopard2_applique01_turret_leopard2_proxy.cgf"): "turret_armor_spaced_stock01",
    ("Merkava-IIB_Hull01", "merkava-iib_applique01_turret_merkava-iib_proxy.cgf"): "turret_armor_spaced_stock01",
    ("Merkava-IIC_Hull01", "merkava-iic_applique01_turret_merkava-iic_proxy.cgf"): "turret_armor_spaced_stock01",
    ("Object187_Hull01", "object187_nodest01_hull.cgf"): "hull_nodest",
    ("Object187_Hull01", "object187_nodest01_turret.cgf"): "turret_nodest",
    ("Object187_Hull01", "object187_nodest_cannonbase.cgf"): "cannonbase",
    ("Olifant-Mk2_Hull01", "olifant-mk2_nodest_cannonbase.cgf"): "cannonbase",
    ("K21_Hull01", "k21-s6_missile01_proxy.cgf"): "missile01",
    ("K21_Hull01", "k21-s6_spacedstock_cannonbase02.cgf"): "cannonbase02",
    ("Leopard2A4Evo_Hull01", "leopard2_applique01_cannonbase_leopard2_l044_proxy.cgf"): "cannonbase_armor_spaced_stock01",
    ("Leopard2A4Evo_Hull01", "leopard2_applique01_turret_leopard2_proxy.cgf"): "turret_armor_spaced_stock01",
    ("Leopard2A4Revo_Hull01", "leopard2a4revo_applique02_cannonbase_leopard2a4revo_proxy.cgf"): "cannonbase_armor_spaced_stock01",
    ("Leopard2A4Revo_Hull01", "leopard2a4revo_applique02_turret_leopard2a4revo_proxy.cgf"): "turret_armor_spaced_stock01",
    # Physical streams on the same authored frames as the active meshes.
    # Keep them independent of the intact render chain and paint selection.
    ("CRAB_Hull01", "crab_nodest_hull.cgf"): "hull",
    ("T-80U_Hull01", "t-80u_nodest01_hull.cgf"): "hull_nodest",
    ("T-80U_Hull01", "t-80u_nodest01_turret.cgf"): "turret_nodest",
    ("Type89_Hull01", "type89_cannon_atgm.cgf"): "missilemount",
    ("BVP-M2_Hull01", "bvp-m2_cannonproxy_atgm.cgf"): "cannonbase02",
    ("C13-TUA_Hull01", "c13-tua_nodest_cannon.cgf"): "cannon",
    ("FV4201-800_Hull01", "chieftain-900_nodest_hull.cgf"): "hull",
    ("FV101-Kastet_Hull01", "scorpion90_cannon_ztm-1_atgm.cgf"): "cannon02_nodest",
    ("FV101-Kastet_Hull01", "scorpion90_nodest02_hull.cgf"): "hull_nodest",
    ("FV101-Kastet_Hull01", "scorpion90_spacedstock02_hull.cgf"): "hull_armor_spaced_stock01",
    ("Object287_Hull01", "object287_missile_proxy.cgf"): "missile05",
    ("Object787_Hull01", "object787_nodest_cannon.cgf"): "cannonbase_nodest",
    ("Sabre_Hull01", "fv107_cannon_atgm.cgf"): "cannon02",
    ("Ajax_Hull01", "ajax_cage_armor_hull.cgf"): "hull_armor_cage01",
    ("LynxSkyranger_Hull01", "lynxskyranger_cannon_atgm.cgf"): "missilemount",
    ("LynxSkyranger_Hull01", "lynxskyranger_nodest_hull.cgf"): "hull",
    ("ZBL-09_Hull01", "zbl-09_cannon_atgm.cgf"): "cannon02",
    ("BMD-2_Hull01", "bmd-2m_cannon_atgm.cgf"): "cannon02",
    ("BMP-2_Hull01", "bmp-2_cannon_atgm.cgf"): "cannon02",
    ("AMX-13-DCA_Hull01", "amx-13-dca_nodest01_hull.cgf"): "hull",
    ("AMX-13-DCA_Hull01", "amx-13-dca_nodest01_turret.cgf"): "turret",
    ("ZTZ-20_Hull01", "ztz-20_cannon02_proxy.cgf"): "cannon02",
    ("Boxer-CRV_Hull01", "boxercrv_aps.cgf"): "turret",
    ("NGAFV_Hull01", "ngafv_cannon_atgm.cgf"): "cannon02",
    # The physical file stores parent-local vertices. Its filename names the
    # visible child, whose transform would be applied twice on that frame.
    ("BMP-Kurganets-25_Hull01", "kurganec25epocha_cannon03_proxy.cgf"): "cannonbase02",
    ("M1-TTB_Hull01", "m1-ttb_nodest01_hull.cgf"): "hull_nodest",
    ("M1-TTB_Hull01", "m1-ttb_nodest01_turret_ttb.cgf"): "turret_nodest",
    ("QN-506_Hull01", "qn-506_cannon_atgm_proxy.cgf"): "cannon02",
    ("WPB-Anders_Hull01", "anders_nodest01_turret.cgf"): "turret_nodest",
    ("ASCOD-LT-105_Hull01", "ascodlt-105_nodest_hull.cgf"): "hull_nodest",
    ("ASCOD-LT-105_Hull01", "ascodlt-105_spacedstock_hull.cgf"): "hull_armor_spaced_stock01",
    ("RST-V-Shadow_Hull01", "shadow_cannon_jav_proxy.cgf"): "cannon",
    ("T-15-Kinzhal_Hull01", "t-15_cannon_kinzhal_atgm.cgf"): "cannon02",
    ("XM2001-Crusader_Hull01", "xm2001-crusader_nodest_cannon.cgf"): "cannonbase",
    ("ZTZ-20_Hull01", "ztz-20_cannon_atgm.cgf"): "cannon02",
    ("Msta-S_Hull01", "msta-s_nodest_cannonbase.cgf"): "cannonbase",
    ("Abrams-AGDS_Hull01", "m1a1_nodest_hull.cgf"): "hull_nodest",
    ("AS21_Hull01", "as-21_cannon_atgm.cgf"): "cannon02",
    ("B1Centauro120_Hull01", "b1centauro_nodest_turret_hitfact.cgf"): "turret",
    ("BMPT-72-BTN_Hull01", "bmpt-72_cannon_atgm.cgf"): "cannon02",
    ("BMPT-72_Hull01", "bmpt-72_cannon_atgm.cgf"): "cannon02",
    ("Boxer-CRV_Hull01", "boxercrv_nodest01_hull.cgf"): "hull_nodest",
    ("Boxer-CRV_Hull01", "boxercrv_nodest01_turret.cgf"): "turret_nodest",
    ("Challenger2-SFII_Hull01", "challenger2-sf_nodest_cannon.cgf"): "cannonbase_nodest",
    ("AFT-10_Hull01", "aft-10_nodest_cannon_atgm.cgf"): "cannonbase_nodest",
    ("BMT-72-140_Hull01", "bmt-72-140_nodest_cannon02.cgf"): "cannon02",
    ("K2-BlackPanther_Hull01", "k2_nodest_cannonbase.cgf"): "cannonbase",
    ("K21-XC-8_Hull01", "k21-xc8_nodest01_hull.cgf"): "hull_nodest",
    ("K21-XC-8_Hull01", "k21-xc8_nodest01_turret.cgf"): "turret_nodest",
    ("M8-MGM-166_Hull01", "m8-mgm-166_cannon_mgm-166_proxy.cgf"): "cannon",
    ("Taifun-VDV_Hull01", "taifun-vdv_sight_commander.cgf"): "sight_commander",
}


# The Type 99A body in these three exports is already in the parent CGA
# frame. The authoring child additionally moves the whole mesh relative to
# the frame shared by both CDF antennas and the separate side panels.
_TYPE99A_GROUPS = {
    "type99a_turret.cgf": ("g_turret", "cecf30e68b8e3d242c7b0d787f511e56643fa7e3b692b9cffa1e500188d2939c"),
    "type99a_turret_bp9.cgf": ("g_turret_bp9_overmoon", "aa6c3cf97a2e55d04cb189cee0f25466b7182ce6f617e20c4015909c2074f987"),
    "type99a_turret_damaged.cgf": ("g_turret_damaged", "20c25b999ef2f422ab4a74be67ba215849fe97b95be6569e436279242dfd1066"),
}


# ZBD wreck only. Fit the rest frame of each reused mesh to its own island
# of the damaged art by unique shared UV corners (page2_47, pieces.py).
# Four 160-triangle islands and two 200-triangle islands have independent
# displacements. Do not carry these transforms over to different geometry.
_ZBD_WRECK_FRAMES = {
    "zbd-100_cannon2_missile01.cgf": (
        0.99784651, -0.03720061, -0.05402271, 1.36727042,
        0.05288949, 0.9434606, 0.32723815, -1.23946678,
        0.03879484, -0.32939068, 0.94339639, 2.46952696,
        0., 0., 0., 1.),
    "zbd-100_cannon2_missile02.cgf": (
        0.9917674, 0.00476252, 0.1279638, 1.20731118,
        -0.05631161, 0.91371736, 0.4024296, -1.14487954,
        -0.11500617, -0.4063224, 0.90646328, 2.4411711,
        0., 0., 0., 1.),
    "zbd-100_cannon2_missile03.cgf": (
        0.99945684, 0.01192529, 0.0307214, 1.3447568,
        -0.0223354, 0.93057952, 0.36540784, -1.19877278,
        -0.02423111, -0.36589554, 0.93034043, 2.28379232,
        0., 0., 0., 1.),
    "zbd-100_cannon2_missile04.cgf": (
        1, 0.00000127, 0.0000264, 1.20393551,
        -0.00001185, 0.91434701, 0.40493153, -1.28951736,
        -0.00002362, -0.40493153, 0.91434701, 2.31961037,
        0., 0., 0., 1.),
    "zbd-100_cannon3_missile05.cgf": (
        1, 0.00000219, 0.00003188, -1.22892876,
        0.00002778, 0.4332951, -0.9012521, -1.27740442,
        -0.00001579, 0.9012521, 0.4332951, 1.88692866,
        0., 0., 0., 1.),
    "zbd-100_cannon3_missile06.cgf": (
        1, 0.00000192, 0.00003458, -1.22893176,
        0.00003124, 0.38095151, -0.92459502, -0.9500081,
        -0.00001495, 0.92459502, 0.38095151, 1.89021331,
        0., 0., 0., 1.),
}
_ZBD_WRECK_PAIR_HASH = "36d95e5fa7964f9e314eb95586385e31fbecf705553cc5c7f9521a8946bde148"


# The intact CDF poles below intersect the original model. In these specific
# damaged bodies the supporting surface and socket disappear, and the same
# pole has no triangle contact. Scope to individual instances, never blacklist
# a common CHR. A damaged CDF or an explicit appearance override takes priority.
_DETACHED_WRECK_POLES = {
    ("TAM2-IP_Hull01", "tam-2cip--tam-2cip_damaged.cga"): ("antenna01", "antenna02"),
    ("Type16-MCV_Hull01", "type-16--mcv_damaged.cga"): ("antenna01", "antenna02"),
    ("Type89_Hull01", "type89--type89_damaged.cga"): ("antenna02",),
    ("ZBD-04A_Hull01", "zbd-04a--zbd-04a_damaged.cga"): ("antenna01",),
    ("Akatsiya2S3_Hull01", "akatsiya2s3--akatsiya2s3_damaged.cga"): ("antenna01",),
    ("BMP-3_Hull01", "bmp-3--bmp-3_damaged.cga"): ("antenna01", "antenna02"),
    ("C13-TUA_Hull01", "c13-tua--c13-tua_damaged.cga"): ("antenna01", "antenna02"),
    ("FV721_Hull01", "fv721-fox--fv721-fox_damaged.cga"): ("antenna01", "antenna02"),
    ("LAV-600_Hull01", "lav-600--stingray1_damaged.cga"): ("antenna01",),
    ("LAV-600_Hull01", "lav-600--madmax_damaged.cga"): ("antenna01",),
    ("MBT-70_Hull01", "mbt-70--mbt-70_damaged.cga"): ("antenna03",),
    ("Strela-10_Hull01", "strela10--b8m1_damaged.cga"): ("antenna01",),
    ("EE-T1-Osorio_Hull01", "ee-t1-osorio--ee-t1-osorio_damaged.cga"): ("antenna01",),
    # Pole roots intersect the intact geometry only. The damaged render
    # meshes lose the corresponding support and have no pole joint.
    ("VBR_Hull01", "vbr--vbr_damaged.cga"): ("antenna01",),
    ("VCAC-Mephisto_Hull01", "mephisto--mephisto_damaged.cga"): ("antenna01", "antenna02"),
    ("VickersMk7_Hull01", "vickersmk7--hull_damaged.cga"): ("antenna01", "antenna02"),
    ("VN-17_Hull01", "vn-17--vn-17_damaged.cga"): ("antenna01",),
    ("BMP-1AM_Hull01", "bmp-1am-basurmanin--main_damaged.cga"): ("antenna01",),
    ("BMP-3M_Hull01", "bmp-3--bmp-3m_damaged.cga"): ("antenna01", "antenna02"),
    ("Challenger1_Hull01", "challenger1--challenger1_damaged.cga"): ("antenna01",),
    ("CV90105-TML_Hull01", "cv90105--cv90105-tml_damaged.cga"): ("antenna01", "antenna02"),
    ("K1A1_Hull01", "k1a1--k1a1_damaged.cga"): ("antenna01",),
    ("Leclerc-Proto_Hull01", "leclercprototype--tsc_damaged.cga"): ("antenna01", "antenna02"),
    ("M1A1_Hull01", "m1a1--m1a1_damaged.cga"): ("antenna01", "antenna02"),
    ("M1A1-Storm_Hull01", "m1a1--m1a1_damaged.cga"): ("antenna01", "antenna02"),
    ("M60-2000_Hull01", "m60--2000_damaged.cga"): ("antenna01", "antenna02"),
    ("Palmaria_Hull01", "palmaria--palmaria_damaged.cga"): ("antenna01", "antenna02"),
    ("PTL02_Hull01", "ptl02--ptl02_damaged.cga"): ("antenna01",),
    ("M-60T-Sabra_Hull01", "m60tsabra--hull_damaged.cga"): ("antenna01", "antenna02"),
    ("Stingray2_Hull01", "stingray2--stingrayii_damaged.cga"): ("antenna01",),
    ("T-64BV_Hull01", "t-64bv--t-64bv_damaged.cga"): ("antenna03",),
    ("BMP-3M-Drag125_Hull01", "bmp-3m-dragoon-125--bmp-3m-dragoon-125_damaged.cga"): ("antenna02",),
    ("XM1-FSED_Hull01", "m1a1--m1a1_damaged.cga"): ("antenna01", "antenna02"),
    ("C1_Hull01", "c1--c1_damaged.cga"): ("antenna01",),
    ("Challenger1-Falc_Hull01", "challenger1--challenger1_damaged.cga"): ("antenna01", "antenna02"),
    ("CV90-Mk4_Hull01", "cv90-mk4--mk4_damaged.cga"): ("antenna02",),
    ("Griffin-120_Hull01", "griffin--griffin_damaged.cga"): ("antenna01",),
    ("Griffin-50_Hull01", "griffin--griffin_damaged.cga"): ("antenna01",),
    ("K21_Hull01", "k21-s6--k21-s6_damaged.cga"): ("antenna01", "antenna02"),
    ("Leopard2A4Revo_Hull01", "leopard2--leopard2_damaged.cga"): ("antenna01",),
    ("M1128Stryker_Hull01", "m1128--strykermgs_damaged.cga"): ("antenna01", "antenna02"),
    ("Merkava-III_Hull01", "merkava-3d--merkava-3d_damaged.cga"): ("antenna02",),
    ("Pereh_Hull01", "pereh--hull_damaged.cga"): ("antenna01",),
    ("T-64BV-2022-2023_Hull01", "t-64bv-2022-2023--t-64bv-2022-2023_damaged.cga"): ("antenna03",),
    ("T-90-Burlak_Hull01", "t-90--t-90_damaged.cga"): ("antenna01",),
    ("BM-2T-Stalker_Hull01", "2t-stalker--2t-stalker_damaged.cga"): ("antenna02",),
    # Only loose intact-CDF poles with a measured positive surface gap.
    # The damaged skeleton and any dedicated damaged attachment win.
    ("Bulsae-6_Hull01", "bulsae-6--hull_damaged.cga"): ("antenna01", "antenna02"),
    ("Leclerc-AZUR_Hull01", "leclerc--leclerc_damaged.cga"): ("antenna01",),
    ("Leclerc-T40_Hull01", "leclerc--leclerc_damaged.cga"): ("antenna01",),
    ("M1-TTB_Hull01", "m1-ttb--ttb_damaged.cga"): ("antenna01", "antenna02"),
    ("M8-BTN_Hull01", "m8--m8_damaged.cga"): ("antenna02",),
    ("M8_Hull01", "m8--m8_damaged.cga"): ("antenna02",),
    ("Merkava-IV_Hull01", "merkava4--merkava4_damaged.cga"): ("antenna01", "antenna02", "antenna05"),
    ("Otomatic_Hull01", "otomatic--otomatic_damaged.cga"): ("antenna01",),
    ("PzH2000_Hull01", "pzh2000--pzh2000_damaged.cga"): ("antenna01", "antenna02"),
    ("MMEV_Hull01", "m1128--strykermgs_damaged.cga"): ("antenna01", "antenna02", "antenna03"),
    ("Type99A_Hull01", "type99a--hull_damaged.cga"): ("antenna01", "antenna02"),
    ("WPB-Anders_Hull01", "anders--hull_damaged.cga"): ("antenna03",),
    ("Khrizantema-9P157-2_Hull01", "khrizantema--khrizantema_damaged.cga"): ("antenna01",),
    ("Al-Hussein_Hull01", "challenger1--challenger1_damaged.cga"): ("antenna01",),
    ("AMX-10RCR_Hull01", "amx-10-rcr--amx-10-rcr_damaged.cga"): ("antenna01", "antenna02"),
    ("AS-90_Hull01", "as-90--as-90_damaged.cga"): ("antenna01",),
    ("Stridsvagn2000_Hull01", "strv2000--strv2000_damaged.cga"): ("antenna01",),
    ("T-90M-Proryv_Hull01", "t-90m--t-90m_damaged.cga"): ("antenna03",),
    ("Type10_Hull01", "type10--type10_damaged.cga"): ("antenna01", "antenna02"),
    ("Type99A2_Hull01", "type99a--hull_damaged.cga"): ("antenna01",),
    ("Type99A2-BTN_Hull01", "type99a--hull_damaged.cga"): ("antenna01",),
    ("Type99A2-140_Hull01", "type99a--hull_damaged.cga"): ("antenna01",),
    ("XK3_Hull01", "xk3--xk3_damaged.cga"): ("antenna02",),
    ("ZTZ-20_Hull01", "ztz-20--ztz-20_damaged.cga"): ("antenna01", "antenna02"),
    ("Msta-S_Hull01", "msta-s--msta-s_damaged.cga"): ("antenna01",),
    ("Abrams-AGDS_Hull01", "m1a1--m1a1_damaged.cga"): ("antenna01",),
    ("BM-Oplot_Hull01", "bm-oplot--bm-oplot_damaged.cga"): ("antenna03",),
    ("BMPT-2025_Hull01", "bmpt--bmpt-2025_damaged.cga"): ("antenna01",),
    ("AFT-10_Hull01", "aft-10--aft-10_damaged.cga"): ("antenna01", "antenna02"),
    ("Altay_Hull01", "altay--altay_damaged.cga"): ("antenna01", "antenna02"),
    ("CATTB_Hull01", "cattb--cattb_damaged.cga"): ("antenna01", "antenna02"),
    ("K21-XC-8_Hull01", "k21-xc8--hull_damaged.cga"): ("antenna01", "antenna02"),
    ("Leclerc-Termi_Hull01", "leclerc--leclerc_damaged.cga"): ("antenna01", "antenna02"),
    ("M8-MGM-166_Hull01", "m8--m8_damaged.cga"): ("antenna01", "antenna02"),
    ("Merkava-IVM_Hull01", "merkava4--merkava4_damaged.cga"): (
        "antenna01", "antenna02", "antenna05", "antenna06"),
    ("MPF-LT_Hull01", "mpf-lt--mpf_damaged.cga"): ("antenna02",),
    ("Object195_Hull01", "object195--object195_damaged.cga"): ("antenna02",),
    ("Pantsir-S1_Hull01", "pantsir-s1--hull_damaged.cga"): ("antenna02",),
    ("Centauro-2_Hull01", "centauro-2--centauro-2_damaged.cga"): ("antenna01",),
    ("EMBT_Hull01", "embt--embt_damaged.cga"): ("antenna01", "antenna02"),
    ("Object640-NoSkin_Hull01", "object640--object640_damaged.cga"): ("antenna02",),
}


# Generic filenames do not imply stock equipment. These are introduced only
# by the Golden Dragon substitutions / Enigma CDF, respectively. Keep active
# substitutions and explicit CDF bindings authoritative (see 20261209 audit).
_SOURCE_SKIN_ONLY_GEOMETRIES = {
    # Titan explicitly equips NoEffect09. Even the stock MTL contains the
    # high-tech decal in slot 5, solely for this otherwise unused shell.
    "objects/vehicles/afv/kornet-em/kornet-em_detachparts02_hull.cgf",
    "objects/vehicles/mbt/type99a/type99a_detachparts_hull.cgf",
    "objects/vehicles/mbt/type99a/type99a_detachparts_turret_type99a.cgf",
    "objects/vehicles/mbt/type99a/type99a_detachparts_cannonbase_type99a_140-atacs.cgf",
    "objects/vehicles/mbt/seongun-915/seongun-915_sideskirt01_hull.cgf",
    # VRCC's NoEffect08/NoEffect04 skin substitutions, not generic stock props.
    "objects/vehicles/td/b1centauro/b1centauro_detachparts_hull_vrcc.cgf",
    "objects/vehicles/td/b1centauro/b1centauro_detachparts02_hull_vrcc.cgf",
    # New Year / Monster decorations belong to dedicated CDF attachment
    # lists. Filename inference also finds a subset on the stock vehicles.
    "objects/vehicles/mbt/merkava-iv/merkava4_attach_turret_01.cgf",
    "objects/vehicles/mbt/merkava-iv/merkava4_attach_hull_02.cgf",
    "objects/vehicles/mbt/oplot/bm-oplot_attach_turret.cgf",
    "objects/vehicles/afv/oa-82-jarmilla/oa-82-jarmilla_eyes_turret.cgf",
    "objects/vehicles/td/sucuri/sucuri_eyes_turret.cgf",
    "objects/vehicles/td/sucuri/sucuri_eyes_cannonbase.cgf",
    # Use the complete Rainforest assembly, never a single CHR discovered
    # by the stock skinned-component search.
    "objects/vehicles/mbt/t72b3/rainforest22_cannon_skinned.chr",
    "objects/vehicles/mbt/t72b3/rainforest22_hull_skinned.chr",
    "objects/vehicles/mbt/t72b3/rainforest22_turret_skinned.chr",
}

# These two CDF matrices agree with their CGA parent in vehicle space.
# The local offset in the CGF is part of the mesh, not a baked world pivot.
_CDF_LOCAL_RENDER_BINDINGS = {
    ("objects/vehicles/mbt/merkava-iv/merkava4--merkava4m-ny2019.cdf",
     "objects/vehicles/mbt/merkava-iv/merkava4_attach_turret_01.cgf"),
    ("objects/vehicles/td/sucuri/sucuri--hlwcamo.cdf",
     "objects/vehicles/td/sucuri/sucuri_eyes_turret.cgf"),
}

# On the CATTB the first three NoEffect *nodes* are skin overlay frames.
# The similarly numbered small CGFs are separate props. Their two mirrored
# silhouettes agree with the baked turret AO at 07/04. Only the third mesh
# follows the back plane at the angled 05 frame. See marked41/cattb_contacts.
_CATTB_REAR_PROPS = {
    "cattb_noeffect01_turret_cattb.cgf": "noeffect07",
    "cattb_noeffect02_turret_cattb.cgf": "noeffect04",
    "cattb_noeffect03_turret_cattb.cgf": "noeffect05",
}

# These CGFs are animation-authoring scene exports, not extra cannon parts:
# Ajax contains both intact and damaged turret; Griffin contains the APS;
# BMP-2M contains its already separate cannon and cannonbase.
_SOURCE_ANIMATION_SCENE_GEOMETRIES = {
    "objects/vehicles/afv/ajax/ajax--ajax_cannon_recoil.cgf",
    "objects/vehicles/lt/griffin/griffin--griffin_cannon_recoil.cgf",
    "objects/vehicles/afv/bmp-2m/bmp-2m--bmp-2m_cannon02_recoil.cgf",
}

# Replacing a hull CDF does not necessarily retire the independently loaded
# CGFs parented to "hull". Restrict implicit retention to verified pairs.
# An explicit replacement of the file itself still takes precedence.
_CDF_RETAINED_HULL_CGFS = {
    f"objects/vehicles/td/bmpt-2025/bmpt--bmpt-2025_{skin}.cdf": frozenset({
        "objects/vehicles/td/bmpt-2025/bmpt-2025_detachpart_hull.cgf",
    }) for skin in ("desert", "woodland")
}
# Solar Serpent shares the bare Magach hull. Its deck is a separate CGF.
_CDF_RETAINED_HULL_CGFS["objects/vehicles/afv/m48-gau8/m48--magach-5_bf22.cdf"] = frozenset({
    "objects/vehicles/afv/m48-gau8/m48-gau8_detachparts_hull.cgf",
})
_CDF_RETAINED_HULL_CGFS["objects/vehicles/mbt/challenger2b-140/challenger2b-140--challenger2b-140_vicday.cdf"] = frozenset({
    "objects/vehicles/mbt/challenger2b-140/challenger2b-140_detachparts_hull.cgf",
})
_CDF_RETAINED_HULL_CGFS["objects/vehicles/mbt/object195/object195--object195_bp6.cdf"] = frozenset({
    # The BP6 CHR replaces the flexible strips only. The rigid panels use
    # the BP6 SideSkirts atlas and are absent from both BP6 accessory CGFs.
    "objects/vehicles/mbt/object195/object195_sideskirts_hull.cgf",
})
_CDF_RETAINED_HULL_CGFS["objects/vehicles/mbt/leopard2/leopard2--leopard2pz87-shenwei.cdf"] = frozenset({
    # ShenWei's replacement CGA has the same five hull primitives. Its
    # Pz87-specific attachments are still separate, including the cistern.
    "objects/vehicles/mbt/leopard2/leopard2_pz87_detachparts_hull.cgf",
    "objects/vehicles/mbt/leopard2/leopard2_pz87_detachparts2_hull.cgf",
})
_CDF_RETAINED_HULL_CGFS["objects/vehicles/mbt/type10/type10--bp5.cdf"] = frozenset({
    # The ten CDF strips end at the seam where this rigid upper row starts.
    "objects/vehicles/mbt/type10/type10_sideskirt_hull.cgf",
})

# The shared Leopard 2 directory has several compatible socket names, but
# the Pz87 has its own fixed attachments and no stock Evo add-on roles.
_PZ87_SIBLING_CGFS = frozenset({
    "leopard2_detachparts02_hull.cgf",  # common cables repeated on the Pz87 hull
    "leopard2_detachparts_cannonbase_leopard2.cgf",
    "leopard2_noeffect01_turret_leopard2.cgf",
    "leopard2_applique01_cannonbase_leopard2_l44.cgf",
    "leopard2_applique01_hull.cgf",
    "leopard2_applique01_turret_leopard2.cgf",
    "leopard2_cage01_hull.cgf",
    "leopard2_cage01_turret_leopard2.cgf",
})

# BP6 uses the entire compound attachment. The other bodies share only
# its rear deck, selected separately below.
_WRECK_SKIN_ADDITIONS = {
    ("Object195_Hull01", "Object195_BattlePass06_Skin_Bundle"): (
        ("hull", "objects/vehicles/mbt/object195/object195_detachparts_bp6_damaged.cgf"),
    ),
}

# These intact variants have separate render CGFs in the current archives,
# missing from the captured substitution table. Keys are exact, including
# region-specific skin tags. Keep them separate from all module toggles.
_SKIN_RENDER_ADDITIONS = {
    ("ZTZ-20_Hull01", "ZTZ-20_TJ101_Skin_Bundle"): (
        # TJ101 cloth charts 8 and 3. The third panel is the animated
        # replacement below, not an additional rigid instance.
        ("hull", "objects/vehicles/mbt/ztz-20/ztz-20_skin_tj101_net_hull.cgf"),
        ("turret", "objects/vehicles/mbt/ztz-20/ztz-20_skin_tj101_net_turret.cgf"),
    ),
    ("Ajax_Hull01", "Ajax_FantasyLand_Skin_Bundle"): (
        ("hull", "objects/vehicles/afv/ajax/ajax_fantasyland_skin.cgf"),
    ),
    ("Boxer-Tracked_Hull01", "Boxer-TRK_Apocalyptic-Survivors_Skin_Bundle"): (
        ("hull", "objects/vehicles/afv/boxertracked/boxertracked_boxer-trk_apocalyptic-survivors.cgf"),
    ),
    ("KF41_Hull01", "KF41_Rua_Leocat_Skin_Bundle"): (
        ("hull", "objects/vehicles/afv/kf41/kf41_rua_leocat_eye_hull.cgf"),
    ),
    ("Object195_Hull01", "Object195_BattlePass06_Skin_Bundle"): (
        ("hull", "objects/vehicles/mbt/object195/object195_detachparts_bp6.cgf"),
    ),
    ("Challenger2-SFII_Hull01", "Challenger2-SFII_CamoNet_Skin_Bundle"): (
        # The three Net slots are 29/27/27 and share a dedicated cloth atlas.
        ("hull", "objects/vehicles/mbt/challenger2b-140/challenger2-sf_camonet_net_hull.cgf"),
        ("turret", "objects/vehicles/mbt/challenger2b-140/challenger2-sf_camonet_net_turret.cgf"),
        ("cannon", "objects/vehicles/mbt/challenger2b-140/challenger2-sf_camonet_net_cannon.cgf"),
    ),
}

# These small weapon stations have local vertices at zero, but no turret02
# bone. The source CGAs place their base at turret_misc below cannonbase02.
# Other *_turret02 meshes are complete alternative main turrets: do not apply
# this alias by filename suffix across the fleet.
_SOURCE_ATTACHMENT_ANCHORS = {
    "objects/vehicles/spg/fv433/fv433_detachparts_turret_l13a1.cgf": "turret_misc",
    "objects/vehicles/spg/gvosdika2s1/gvosdika2s1_detachparts_turret_gvosdika2s1.cgf": "turret_misc",
    "objects/vehicles/afv/bmd-1/bmd-1p_cannon_atgm_damaged.cgf": "cannon02",
    "objects/vehicles/td/wiesel1/wiesel1_cannon_rmk25.cgf": "cannon_001",
    "objects/vehicles/td/wiesel1/wiesel1_cannonbase_rmk25_rmk25.cgf": "cannonbase_001",
    "objects/vehicles/td/wiesel1/wiesel1_turret_rmk25.cgf": "turret_001",
    "objects/vehicles/td/wiesel1/wiesel1_spacedstock01_turret_rmk25.cgf": "turret_armor_spaced_stock01_001",
    "objects/vehicles/td/wiesel1/wiesel1_cannon_rmk25_damaged.cgf": "cannon_001",
    "objects/vehicles/td/wiesel1/wiesel1_cannonbase_rmk25_rmk25_damaged.cgf": "cannonbase_001",
    "objects/vehicles/td/wiesel1/wiesel1_turret_rmk25_damaged.cgf": "turret_001",
    "objects/vehicles/td/taifunii/taifunii_detachparts_hull.cgf": "hull_misc",
    "objects/vehicles/td/taifunii/taifunii_detachparts02_hull.cgf": "turret_misc02",
    "objects/vehicles/mbt/amx-40/amx-40_cannon_mg.cgf": "cannon02",
    "objects/vehicles/mbt/merkava-i/merkava-i_smokecaps_turret_merkava-mkii.cgf": "turret",
    "objects/vehicles/mbt/t-72b/t-72m1_noeffect01_hull_damaged.cgf": "hull",
    "objects/vehicles/mbt/t-62/it-1_misslemount.cgf": "cannon",
    "objects/vehicles/mbt/t-62/it-1_misslemount_damaged.cgf": "cannon",
    "objects/vehicles/spg/akatsiya2s3/akatsiya2s3_detachparts_turret_akatsiya2s3.cgf": "turret_misc",
    "objects/vehicles/mbt/object787/object787_turret_applique.cgf": "applique01",
    "objects/vehicles/mbt/object787/object787_turret_applique_damaged.cgf": "applique01",
    # The Fox uses three different local frames for meshes with the same
    # suffix. The two template sites are children of cannon02.
    "objects/vehicles/afv/fv721-fox/fv721-fox_cannon_milan.cgf": "cannon03",
    "objects/vehicles/afv/fv721-fox/fv721-fox_cannon_milan_damaged.cgf": "cannon03",
    "objects/vehicles/afv/fv721-fox/fv721-fox_cannon02_milan.cgf": "cannon02",
    "objects/vehicles/afv/fv721-fox/fv721-fox_missile_milan.cgf": "missile01",
    # TML exports the two small meshes in nested sight frames. In the
    # turret frame the lower piece is buried and the upper one is mistaken
    # for the primary variant. The rear fasteners share the turret frame.
    "objects/vehicles/lt/cv90105-tml/cv90105_turret02_cv90105-tlm.cgf": "turretsight",
    "objects/vehicles/lt/cv90105-tml/cv90105_cannon02.cgf": "turretsightpitch",
    "objects/vehicles/mbt/tam_2_c-ip/tam-2cip_turret02_tam-2cip.cgf": "turretsight",
    "objects/vehicles/mbt/tam_2_c-ip/tam-2cip_cannon02.cgf": "turretsightpitch",
    "objects/vehicles/lt/cv90105-tml/cv90105_detachparts_turret_cv90105-tlm.cgf": "turret_misc",
    "objects/vehicles/td/mephisto/mephisto_misslemount.cgf": "cannonbase",
    "objects/vehicles/td/mephisto/mephisto_misslemount_damaged.cgf": "cannonbase",
    # The C13 wreck's independent connector uses the parent of cannon03.
    # Generic mount names are absent on this specific reference skeleton.
    "objects/vehicles/td/c-13/c13-tua_misslemount_damaged.cgf": "cannon02",
    "objects/vehicles/mbt/merkava-iib/merkava-iib_detachparts_hull.cgf": "turret_misc",
    "objects/vehicles/mbt/merkava-iib/merkava-iib_detachparts_hull_damaged.cgf": "turret_misc",
    "objects/vehicles/spg/palmaria/palmaria_detachparts_turret_palmaria.cgf": "turret_misc",
    "objects/vehicles/spg/plz-89/plz-89_detachparts_turret_plz-89.cgf": "turret_misc",
    "objects/vehicles/mbt/m60tsabra/m60tsabra_smokecaps_turret.cgf": "smoke_caps",
    "objects/vehicles/td/bkm-1/bkm-1_aps_turret.cgf": "turret_aps",
    "objects/vehicles/td/bkm-1/bkm-1_aps_turret_damaged.cgf": "turret_aps",
    "objects/vehicles/td/bkm-1/bkm-1_sight_commander.cgf": "sight_commander",
    "objects/vehicles/td/bkm-1/bkm-1_sight_commander_damaged.cgf": "sight_commander",
    "objects/vehicles/mbt/type98/type98_hull_detachparts.cgf": "hull_misc",
    "objects/vehicles/mbt/type98/type98_turret_detachparts.cgf": "turret_misc",
    # Both CGF children carry the mount's translation in turret space.
    "objects/vehicles/afv/btr-82a/btr-82a_sight_gunner.cgf": "turret",
    "objects/vehicles/afv/btr-82a/btr-82a_sight_gunner_damaged.cgf": "turret",
    # On the Ghost the lower pivot owns the pitch helper, breech and
    # spaced-stock surround. The unnumbered frame owns the roof skin.
    "objects/vehicles/lt/cv90120-t-ghost/cv90120-t_cannon_l50-ruag.cgf": "cannon02",
    "objects/vehicles/lt/cv90120-t-ghost/cv90120-t_cannon_l50-ruag_damaged.cgf": "cannon02",
    "objects/vehicles/lt/cv90120-t-ghost/cv90120-t_cannon_l47.cgf": "cannon02",
    "objects/vehicles/lt/cv90120-t-ghost/cv90120-t_cannon_l47_damaged.cgf": "cannon02",
    "objects/vehicles/lt/cv90120-t-ghost/cv90120_turret_machinegun.cgf": "cannon",
    "objects/vehicles/td/bulsae-6/bulsae-6_cannon_atgm.cgf": "cannon_skinned",
    # This local support is only 37 cm tall. Its top closes the gap to
    # cannon02 at the CGA turret_misc socket, not at the common turret pivot.
    "objects/vehicles/spg/pzh2000/pzh2000_detachparts_turret_pzh2000.cgf": "turret_misc",
    "objects/vehicles/td/khrizantema/khrizantema_detachparts_hull.cgf": "hull_misc02",
    "objects/vehicles/td/otomatic/otomatic_ejectionport_cannonbase.cgf": "hatch",
    "objects/vehicles/mbt/t-80bvm/t-80bvm_cannon_coax.cgf": "turret",
    # Exact local mesh origins. The generic name heuristics choose unrelated
    # frames on these assets; all positions still come from the main CGA.
    "objects/vehicles/mbt/ttb/m1-ttb_coax.cgf": "turret",
    "objects/vehicles/mbt/t-90ms/t-90ms_ejectionport_turret_t-90ms.cgf": "hatch",
    # The damaged CGF contains 646 glass faces in body space. Its bare
    # hull_glass name falls outside the generic filename conventions.
    "objects/vehicles/afv/puma/hull_glass_damaged.cgf": "hull",
    # Matched against the local CGF vertices and their independent CGA parents.
    # Reaper has two differently placed pairs with the same numeric stem.
    "objects/vehicles/afv/ampv-30_lv/ampv-30_lv_launcher_missile01.cgf": "missile03",
    "objects/vehicles/afv/ampv-30_lv/ampv-30_lv_launcher_missile02.cgf": "missile04",
    "objects/vehicles/lt/pl-01/pl-01_smokecaps_turret.cgf": "smoke_caps",
    "objects/vehicles/lt/anders/anders_turret_smokecaps.cgf": "smoke_caps",
    "objects/vehicles/mbt/t-90m/t-90m_shellejector.cgf": "hatch",
    "objects/vehicles/lt/xm1302/xm1302_shellejector.cgf": "turret_misc",
    "objects/vehicles/mbt/type100-csv/type100-csv_smokecaps_hull.cgf": "smoke_caps",
    # The first two children translate in opposite directions in the ANM.
    # Their two 36-face lids close over the other nine sockets (03..11).
    "objects/vehicles/mbt/type100-csv/type100-csv_cannon02_door01.cgf": "missile01",
    "objects/vehicles/mbt/type100-csv/type100-csv_cannon02_door02.cgf": "missile02",
    "objects/vehicles/mbt/type100-csv/type100-csv_missle.cgf": "missile03",
    # Both CGAs carry a dedicated sight pair. The latter has both heads in
    # the same CGF, on either side of the common cannonbase03 transform.
    "objects/vehicles/mbt/type100-csv/type100-csv_turretsight.cgf": "cannonbase03",
    "objects/vehicles/td/type625e/type625e_turretsight.cgf": "cannonbase03",
    # The two independent node trees have different origins. Sharing
    # 'cannon' or 'hatch' here discards a complete source mesh as a variant.
    "objects/vehicles/mbt/strv2000/strv2000_cannon_40mm.cgf": "cannon02",
    "objects/vehicles/mbt/strv2000/strv2000_cannon_40mm_damaged.cgf": "cannon02",
    "objects/vehicles/mbt/strv2000/strv2000_hatch01_cannonbase.cgf": "hatch02",
    "objects/vehicles/mbt/m1a1/m1a1_smokecaps_turret_agds.cgf": "smoke_caps",
    # Preserve the individual pivots of the matching damaged streams. Borsuk
    # alone already bakes the socket translation relative to the turret.
    "objects/vehicles/afv/borsuk-ifv/borsuk-ifv_launcher_damaged.cgf": "turret",
    "objects/vehicles/afv/m48-gau8/m48-gau8_detachparts_turret_gau8_damaged.cgf": "turret",
    "objects/vehicles/mbt/bmt-72-140/bmt-72-140_aps_hard_damaged.cgf": "hull_aps",
    "objects/vehicles/td/bmpt-2025/bmpt-2025_cannon02_2a42_damaged.cgf": "cannon03",
    # Both BMPT-72 variants use the same mirrored pair of local meshes.
    # Their CGA places cannon03 alongside cannon, while cannon02 is the
    # independent parent-space origin. Both intact and damaged bind there.
    "objects/vehicles/td/bmpt-72/bmpt-72_cannon02_2a42.cgf": "cannon03",
    "objects/vehicles/td/bmpt-72/bmpt-72_cannon02_2a42_damaged.cgf": "cannon03",
    "objects/vehicles/td/aft-10/aft-10_cannon_atgm_damaged.cgf": "cannon",
    "objects/vehicles/mbt/abramsx/abramsx_turret02_damaged.cgf": "turret_misc",
    "objects/vehicles/afv/knifv-nlos/knifv-nlos_launcher_piston_damaged.cgf": "cannonbase_misc",
    "objects/vehicles/afv/knifv-nlos/knifv-nlos_launcher_piston_cylinder_damaged.cgf": "cannonbase_misc02",
    # Hard-kill pods share the APS CHR's vehicle-space mounts at z=1.42..1.48 m;
    # turret_aps would add the turret's 1.338 m a second time.
    "objects/vehicles/mbt/bmt-72-140/bmt-72-140_aps_hard.cgf": "hull_aps",
    "objects/vehicles/mbt/bmt-72-140/bmt-72-140_shellejector.cgf": "hatch",
    # Separate meshes in this family have distinct local origins. The two
    # ATGM files are complementary, not variants competing for a single slot.
    "objects/vehicles/mbt/cheonma(m2020)/cheonma(m2020)_atgm_launcher.cgf": "missile03",
    "objects/vehicles/mbt/cheonma(m2020)/cheonma(m2020)_cannon02.cgf": "cannon03_new",
    "objects/vehicles/mbt/cheonma(m2020)/cheonma(m2020)_cannon02_damaged.cgf": "cannon03_new",
    "objects/vehicles/mbt/cheonma(m2020)/cheonma(m2020)_cage_turret.cgf": "turret_armor_cage01",
    "objects/vehicles/mbt/cheonma(m2020)/cheonma(m2020)_cage_turret_damaged.cgf": "turret_armor_cage01",
    # CATTB has a separate base and upper mesh. The turret_misc dummy's
    # display scale is discarded by the rigid attachment transform.
    "objects/vehicles/mbt/cattb/cattb_guns_turret_cattb.cgf": "turret_misc",
    "objects/vehicles/mbt/cattb/cattb_guns02_turret_cattb.cgf": "cannon02",
    # Mirrored local geometry on the first CGA branch. The second branch
    # has a separate mesh and origin. Match the named third pivot.
    "objects/vehicles/td/bmpt-2025/bmpt-2025_cannon02_2a42.cgf": "cannon03",
    "objects/vehicles/td/bmpt/bmpt_cannon02_2a42.cgf": "cannon03",
    "objects/vehicles/td/bmpt/bmpt_cannon02_2a42_damaged.cgf": "cannon03",
    "objects/vehicles/td/aft-10/aft-10_cannon_atgm.cgf": "cannon",
    # The Lynx model has no cannon04. The separate upper mesh fits the
    # open bracket on noeffect02 and must not compete with the primary CGF.
    "objects/vehicles/afv/lynxskyranger/lynxskyranger_cannon04_laser.cgf": "noeffect02",
    "objects/vehicles/lt/xm1302_lv/xm1302_lv_shellejector.cgf": "turret_misc",
    "objects/vehicles/mbt/k2/k2_canonbase_turret_k2.cgf": "cannonbase",
    # Cosmetic barrel: the low fixed mount, not the elevated authoring proxy.
    "objects/vehicles/td/pereh/pereh_fakecannon.cgf": "cannonbase_misc",
    "objects/vehicles/mbt/object195/object195_cannon_object195-30mm.cgf": "cannon02",
    "objects/vehicles/mbt/ztz-100/ztz-100_turret02.cgf": "turret_misc",
    "objects/vehicles/mbt/abramsx/abramsx_turret02.cgf": "turret_misc",
    # Vehicle-space, complementary render meshes. "interior" also contains
    # the exterior hood/doors; neither file is an optional equipment variant.
    "objects/vehicles/afv/taifun-vdv/taifun-vdv--gear.cgf": "hull",
    "objects/vehicles/afv/taifun-vdv/taifun-vdv--interior.cgf": "hull",
    # These two damaged CGFs have their own visible Gear/AlphaParts and
    # Interior subsets. Both are in hull space, independent of the main CGA.
    "objects/vehicles/afv/taifun-vdv/taifun-vdv--gear_damaged.cgf": "hull",
    "objects/vehicles/afv/taifun-vdv/taifun-vdv--interior_damaged.cgf": "hull",
    # Complementary launcher bodies, animated roof and fixed chassis members.
    # Their source CGFs have no duplicated faces in the existing assembly.
    "objects/vehicles/mbt/olifant-mk2/olifant-mk2_smokegrenades.cgf": "smoke_caps",
    "objects/vehicles/td/bulsae-6/turret_cap.cgf": "turret_cap",
    "objects/vehicles/td/type625e/type625e_detach_suspension.cgf": "hull",
    # Pereh's authored CGF rest rotations match the independent lift frames
    # (animated01=-30°, cannon02=19°, animated03=-80°). The source ANM drives
    # these nodes; assigning them to cannon/turret detaches the mechanism from
    # its twelve missile sockets. Do not infer all "launcher" names this way.
    "objects/vehicles/td/pereh/pereh_launcher_basement.cgf": "animated01",
    "objects/vehicles/td/pereh/pereh_launcher_atgm.cgf": "cannon02",
    "objects/vehicles/td/pereh/pereh_launcher_sight.cgf": "animated03",
    # Separate hinges in the source lift ANM; local connection surfaces are at
    # animated05 (optical cover) and animated04 (folding antenna), respectively.
    "objects/vehicles/td/pereh/pereh_launcher_sight_cap.cgf": "animated05",
    "objects/vehicles/td/pereh/pereh_launcher_sight_antenna.cgf": "animated04",
    # Fixed cylinder housing rotates at misc; its rod telescopes at misc02.
    "objects/vehicles/afv/knifv-nlos/knifv-nlos_launcher_piston.cgf": "cannonbase_misc",
    "objects/vehicles/afv/knifv-nlos/knifv-nlos_launcher_piston_cylinder.cgf": "cannonbase_misc02",
    # Telescoping observation mast: source levels are 2.1569, 3.1509, 4.0437 m;
    # the two local tube lengths close those gaps. They are not alternate sights.
    "objects/vehicles/afv/knifv-nlos/knifv-nlos_sight_commander_foundation.cgf": "animated02",
    "objects/vehicles/afv/knifv-nlos/knifv-nlos_sight_commander_downbar.cgf": "animated03",
}

# Keep the existing render classifications when a corrected CGA anchor
# overrides filename inference. Candidate slots are still independent.
_SOURCE_ATTACHMENT_CATEGORIES = {
    "objects/vehicles/afv/bmd-1/bmd-1p_cannon_atgm_damaged.cgf": "cannon",
    "objects/vehicles/td/wiesel1/wiesel1_cannon_rmk25.cgf": "cannon",
    "objects/vehicles/td/wiesel1/wiesel1_cannonbase_rmk25_rmk25.cgf": "cannon",
    "objects/vehicles/td/wiesel1/wiesel1_turret_rmk25.cgf": "turret",
    "objects/vehicles/td/wiesel1/wiesel1_spacedstock01_turret_rmk25.cgf": "armor",
    "objects/vehicles/td/wiesel1/wiesel1_cannon_rmk25_damaged.cgf": "cannon",
    "objects/vehicles/td/wiesel1/wiesel1_cannonbase_rmk25_rmk25_damaged.cgf": "cannon",
    "objects/vehicles/td/wiesel1/wiesel1_turret_rmk25_damaged.cgf": "turret",
    "objects/vehicles/mbt/amx-40/amx-40_cannon_mg.cgf": "ordnance",
    "objects/vehicles/mbt/t-62/it-1_misslemount.cgf": "ordnance",
    "objects/vehicles/mbt/t-62/it-1_misslemount_damaged.cgf": "ordnance",
    "objects/vehicles/afv/fv721-fox/fv721-fox_missile_milan.cgf": "ordnance",
    "objects/vehicles/td/bkm-1/bkm-1_aps_turret.cgf": "aps",
    "objects/vehicles/td/bkm-1/bkm-1_aps_turret_damaged.cgf": "aps",
    "objects/vehicles/lt/cv90120-t-ghost/cv90120-t_cannon_l50-ruag.cgf": "cannon",
    "objects/vehicles/lt/cv90120-t-ghost/cv90120-t_cannon_l50-ruag_damaged.cgf": "cannon",
    "objects/vehicles/lt/cv90120-t-ghost/cv90120-t_cannon_l47.cgf": "cannon",
    "objects/vehicles/lt/cv90120-t-ghost/cv90120-t_cannon_l47_damaged.cgf": "cannon",
    "objects/vehicles/lt/cv90120-t-ghost/cv90120_turret_machinegun.cgf": "ordnance",
    "objects/vehicles/td/bulsae-6/bulsae-6_cannon_atgm.cgf": "ordnance",
    "objects/vehicles/mbt/ttb/m1-ttb_coax.cgf": "ordnance",
    "objects/vehicles/mbt/type100-csv/type100-csv_missle.cgf": "ordnance",
    "objects/vehicles/afv/ampv-30_lv/ampv-30_lv_launcher_missile01.cgf": "ordnance",
    "objects/vehicles/afv/ampv-30_lv/ampv-30_lv_launcher_missile02.cgf": "ordnance",
    "objects/vehicles/mbt/strv2000/strv2000_cannon_40mm.cgf": "cannon",
    "objects/vehicles/mbt/strv2000/strv2000_cannon_40mm_damaged.cgf": "cannon",
    "objects/vehicles/mbt/cheonma(m2020)/cheonma(m2020)_cannon02.cgf": "cannon",
    "objects/vehicles/mbt/cheonma(m2020)/cheonma(m2020)_cannon02_damaged.cgf": "cannon",
    "objects/vehicles/mbt/cheonma(m2020)/cheonma(m2020)_cage_turret.cgf": "cage",
    "objects/vehicles/mbt/cheonma(m2020)/cheonma(m2020)_cage_turret_damaged.cgf": "cage",
    "objects/vehicles/mbt/cattb/cattb_guns_turret_cattb.cgf": "ordnance",
    "objects/vehicles/mbt/cattb/cattb_guns02_turret_cattb.cgf": "ordnance",
    "objects/vehicles/td/bmpt-2025/bmpt-2025_cannon02_2a42.cgf": "cannon",
    "objects/vehicles/td/bmpt/bmpt_cannon02_2a42.cgf": "cannon",
    "objects/vehicles/td/bmpt/bmpt_cannon02_2a42_damaged.cgf": "cannon",
    "objects/vehicles/td/bmpt-72/bmpt-72_cannon02_2a42.cgf": "cannon",
    "objects/vehicles/td/bmpt-72/bmpt-72_cannon02_2a42_damaged.cgf": "cannon",
    "objects/vehicles/td/aft-10/aft-10_cannon_atgm.cgf": "ordnance",
}

_DEFAULT_DETAIL_NAMES: dict[int, str] = {
    0: "wot01",
    1: "wot02",
    2: "wot03",
    3: "wot04",
    4: "viking01",
    5: "leather",
    6: "snow",
    7: "dirt",
    8: "bumpedmetal",
    9: "leather2",
    10: "metsand01",
    11: "damaged",
}

# Verified directory + primary CDF aliases for vehicles whose tag differs from their PAK folder.
_VEHICLE_ALIASES: dict[str, tuple[str, str | None]] = {
    "FV433Abbot_Hull01": ("objects/vehicles/spg/fv433", "fv433--l13a1.cdf"),
    "FV433Abbot-Mk2_Hull01": ("objects/vehicles/spg/fv433", "fv433--l13a1.cdf"),
    "B1Centauro_Hull01": ("objects/vehicles/td/b1centauro", "b1centauro--otomelara105.cdf"),
    "B1Centauro120_Hull01": ("objects/vehicles/td/b1centauro", "b1centauro--hitfact.cdf"),
    "B1Centauro120Wlf_Hull01": ("objects/vehicles/td/b1centauro", "b1centauro--hitfact.cdf"),
    "B1Centauro155_Hull01": ("objects/vehicles/td/b1centauro", "b1centauro--fh70.cdf"),
    "AMX-30B2-Brenus_Hull01": ("objects/vehicles/mbt/amx-30b", "amx-30b2-brenus--amx-30b2-brenus.cdf"),
    "Boxer-Tracked_Hull01": ("objects/vehicles/afv/boxertracked", "boxertracked--boxertracked.cdf"),
    "Type9910_Hull01": ("objects/vehicles/mbt/type98", "type98--type98.cdf"),
    "Type80-II_Hull01": ("objects/vehicles/mbt/type80", "type80--type80.cdf"),
    "Type79_Hull01": ("objects/vehicles/mbt/type69-ii", "type69-ii--type69.cdf"),
    "Type59-IIA_Hull01": ("objects/vehicles/mbt/type59", "type59--type59.cdf"),
    "Type96A_Hull01": ("objects/vehicles/mbt/type96", "type96--type96.cdf"),
    "Type99A2_Hull01": ("objects/vehicles/mbt/type99a", "type99a--hull.cdf"),
    "Type99A2-140_Hull01": ("objects/vehicles/mbt/type99a", "type99a--hull.cdf"),
    "Type99A2-BTN_Hull01": ("objects/vehicles/mbt/type99a", "type99a--hull.cdf"),
    "Sabre_Hull01": ("objects/vehicles/afv/fv107", "fv107--fv107.cdf"),
    "FV101-90_Hull01": ("objects/vehicles/lt/scorpion90", "scorpion90--scorpion90.cdf"),
    "FV101-Kastet_Hull01": ("objects/vehicles/lt/scorpion90", "scorpion90--kastet.cdf"),
    "FV4201_Hull01": ("objects/vehicles/mbt/chieftainmk5", "chieftainmk5--chieftain.cdf"),
    "FV4201-Mk2_Hull01": ("objects/vehicles/mbt/chieftainmk5", "chieftainmk5--chieftain.cdf"),
    "FV4201-Mk6-Promo_Hull01": ("objects/vehicles/mbt/chieftainmk5", "chieftainmk5--chieftain.cdf"),
    "FV4201-Mk11_Hull01": ("objects/vehicles/mbt/chieftainmk5", "chieftainmk5--chieftain.cdf"),
    "FV4201-800_Hull01": ("objects/vehicles/mbt/chieftain-900", "chieftain-900--chieftain-900.cdf"),
    "M48A3_Hull01": ("objects/vehicles/mbt/m48", "m48--m48.cdf"),
    "T-15_Hull01": ("objects/vehicles/td/t-15", "t-15--t-15-hifv.cdf"),
    "T-55_Hull01": ("objects/vehicles/mbt/object155", "object155--object155.cdf"),
    "T-55M1_Hull01": ("objects/vehicles/mbt/t-55am", "t-55am--t-55am.cdf"),
    "T-55-Enigma_Hull01": ("objects/vehicles/mbt/object155", "object155--object155.cdf"),
    "T-62_Hull01": ("objects/vehicles/mbt/t-62", "t-62--t-62.cdf"),
    "T-62M_Hull01": ("objects/vehicles/mbt/t-62", "t-62m--t-62.cdf"),
    "T-72B_Hull01": ("objects/vehicles/mbt/t-72b", "t-72b--t-72b.cdf"),
    "AMX-30B2_Hull01": ("objects/vehicles/mbt/amx-30b", "amx-30b--amx-30b.cdf"),
    "M60A1_Hull01": ("objects/vehicles/mbt/m60a3", "m60a3--m60a3.cdf"),
    "Merkava-IVM_Hull01": ("objects/vehicles/mbt/merkava-iv", "merkava4--merkava4m.cdf"),
    "Leopard2A6_Hull01": ("objects/vehicles/mbt/leopard2a6", "leopard2a6--leopard2a6.cdf"),
    "Leopard2-Pz87-140_Hull01": ("objects/vehicles/mbt/leopard2", "leopard2--leopard2pz87.cdf"),
    "OA-82-Jarmila-2_Hull01": ("objects/vehicles/afv/oa-82-jarmilla", "oa-82-jarmilla--oa-82-jarmilla.cdf"),
    "KTO-Rosomak-M1_Hull01": ("objects/vehicles/afv/kto-rosomak-m1", "kto-rosomak-m1--kto-rosomak-m1.cdf"),
    "OT-64Cobra_Hull01": ("objects/vehicles/afv/ot-64-cobra", "ot-64-cobra--ot-64-cobra.cdf"),
    "Abrams-AGDS_Hull01": ("objects/vehicles/mbt/m1a1", "m1a1--agds.cdf"),
    "M50-Ontos_Hull01": ("objects/vehicles/td/ontos", "m-50--m-50.cdf"),
    "M2Bradley-AAWS-H_Hull01": ("objects/vehicles/td/bradley-aaws-h", "bradley--aaws-h.cdf"),
    "Griffin-120_Hull01": ("objects/vehicles/lt/griffin", "griffin--griffin.cdf"),
    "Griffin-50_Hull01": ("objects/vehicles/lt/griffin", "griffin--bushmaster.cdf"),
    "BM-2T-Stalker_Hull01": ("objects/vehicles/afv/stalker", "2t-stalker--2t-stalker.cdf"),
    "CV90120-Ghost_Hull01": ("objects/vehicles/lt/cv90120-t-ghost", "cv90120--cv90120-t ghost.cdf"),
    "TAM2-IP_Hull01": ("objects/vehicles/mbt/tam_2_c-ip", "tam-2cip--tam-2cip.cdf"),
    "AMPV-30-Reaper-LV_Hull01": ("objects/vehicles/afv/ampv-30_lv", "ampv-30-lv--ampv-30-lv.cdf"),
    "Al-Hussein_Hull01": ("objects/vehicles/mbt/challenger1", "challenger1--challenger1hussein.cdf"),
    "Challenger1-Falc_Hull01": ("objects/vehicles/mbt/challenger1", "challenger1--challenger1falcon.cdf"),
    "Challenger2-140_Hull01": ("objects/vehicles/mbt/challenger2b-140", "challenger2b-140--challenger2-atdu.cdf"),
    "Challenger2-BTN_Hull01": ("objects/vehicles/mbt/challenger2", "challenger2--challenger2_btn.cdf"),
    "Leopard2A7-140_Hull01": ("objects/vehicles/mbt/leopard2-140", "leopard2a7--leopard2a7-140.cdf"),
    "Leopard2A6-BTN_Hull01": ("objects/vehicles/mbt/leopard2a6", "leopard2a6--leopard2a6.cdf"),
    "M1A2-SEP-v2_Hull01": ("objects/vehicles/mbt/m1a2", "m1a2--m1a2c.cdf"),
    "M1A2-SEP-v2-BTN_Hull01": ("objects/vehicles/mbt/m1a2", "m1a2--m1a2c.cdf"),
    "XM1A3_Hull01": ("objects/vehicles/mbt/m1a2", "m1a2--xm1a3.cdf"),
    # The retained inventory tag now identifies M1A1 AIM (M256 + AIM armor),
    # not the obsolete XM1 prototype with L52/M68 geometry.
    "XM1-FSED_Hull01": ("objects/vehicles/mbt/m1a1", "m1a1--m1a1.cdf"),
    "T-14_Hull01": ("objects/vehicles/mbt/t-14armata", "t-14armata--t-14armata.cdf"),
    "T-14-BTN_Hull01": ("objects/vehicles/mbt/t-14armata", "t-14armata--t-14armata.cdf"),
    "T-90M-Proryv_Hull01": ("objects/vehicles/mbt/t-90m", "t-90m--t-90m.cdf"),
    "T-90MS-BTN_Hull01": ("objects/vehicles/mbt/t-90ms", "t-90ms--t-90ms.cdf"),
    "BMPT-72-BTN_Hull01": ("objects/vehicles/td/bmpt-72", "bmpt-72--bmpt-72.cdf"),
    "M8-BTN_Hull01": ("objects/vehicles/lt/m8", "m8--m8.cdf"),
    "M60-2000_Hull01": ("objects/vehicles/mbt/m60a3", "m60--2000.cdf"),
    "BMP-3M_Hull01": ("objects/vehicles/afv/bmp-3", "bmp-3--bmp-3m.cdf"),
    "BMP-3M-Drag125_Hull01": ("objects/vehicles/lt/bmp-3m-dragoon-125", "bmp-3m-dragoon-125--bmp-3m-dragoon-125.cdf"),
    "Wiesel1-HOT_Hull01": ("objects/vehicles/td/wiesel1tow", "wiesel1tow--hot.cdf"),
    "Wiesel1_Hull01": ("objects/vehicles/td/wiesel1tow", "wiesel1tow--atmtow.cdf"),
    "VBR_Hull01": ("objects/vehicles/afv/vbr", "vbr--atgm.cdf"),
    "BMD-2_Hull01": ("objects/vehicles/afv/bmd-2", "bmd-2--b-30.cdf"),
    "T-72-Wilk_Hull01": ("objects/vehicles/mbt/t-72b", "t-72b--t-72m2wilk.cdf"),
    "VBL-TOW_Hull01": ("objects/vehicles/afv/vbl", "vblswb--tow.cdf"),
    # Ingwe uses the ATGM CDF, not the shared RH202 autocannon variant.
    "VBLSWB_Hull01": ("objects/vehicles/afv/vbl", "vblswb--atgm.cdf"),
    "Sprut-SD-2S25_Hull01": ("objects/vehicles/td/sprut_sd", "sprut-sd--hull.cdf"),
    "Merkava-III_Hull01": ("objects/vehicles/mbt/merkava-3d", "merkava-3d--merkava-3d.cdf"),
    "Object279-Victory_Hull01": ("objects/vehicles/mbt/object279", "object279--tpd-2c-victory.cdf"),
    "FV721_Hull01": ("objects/vehicles/afv/fv721-fox", "fv721-fox--fv721-fox.cdf"),
    "DFSV_Hull01": ("objects/vehicles/lt/teledynedfsv", "teledynedfsv--teledynedfsv.cdf"),
    "Taifun_Hull01": ("objects/vehicles/td/taifunii", "taifunii--taifun.cdf"),
    "PTZ-89_Hull01": ("objects/vehicles/td/type89chinese", "type89chinese--hull.cdf"),
    "Zhalo-S-2S14_Hull01": ("objects/vehicles/td/zhalo-s", "zhalo-s--zhalo-s.cdf"),
    "BMPT-Proto_Hull01": ("objects/vehicles/td/bmpt", "bmpt--bmptprototype.cdf"),
    "ERC90-F4_Hull01": ("objects/vehicles/td/erc-90", "erc-90--erc-90.cdf"),
    "T-72Ural_Hull01": ("objects/vehicles/mbt/t-72", "t-72--t-72.cdf"),
    "T-72-Victory_Hull01": ("objects/vehicles/mbt/t-72", "t-72--t-72.cdf"),
    "T-72Ural-Snow_Hull01": ("objects/vehicles/mbt/t-72", "t-72--t-72.cdf"),
    "T-72B3-NoSkin_Hull01": ("objects/vehicles/mbt/t-72b3", "t-72b3--t-72b3.cdf"),
    "M1128Stryker_Hull01": ("objects/vehicles/td/m1128", "m1128--m1128.cdf"),
    "M113-ACAV_Hull01": ("objects/vehicles/td/m113a1", "m113a1--m113a1.cdf"),
    "T92LT_Hull01": ("objects/vehicles/lt/t92", "t92--t92.cdf"),
    "EE-18-Sucuri-II_Hull01": ("objects/vehicles/td/sucuri", "sucuri--hull.cdf"),
    "T-90A_Hull01": ("objects/vehicles/mbt/t-90", "t-90--t-90a.cdf"),
    "Arjun_Hull01": ("objects/vehicles/mbt/arjun mk-1a", "arjun mk-1--arjun mk-1a.cdf"),
    "Leclerc_Hull01": ("objects/vehicles/mbt/leclerc", "leclerc--leclerc.cdf"),
    "Leclerc-AZUR_Hull01": ("objects/vehicles/mbt/leclerc", "leclerc--leclerc.cdf"),
    "Leclerc-Termi_Hull01": ("objects/vehicles/mbt/leclerc", "leclerc--t4-140.cdf"),
    "Leclerc-T40_Hull01": ("objects/vehicles/mbt/leclerc", "leclerc--t40.cdf"),
}

# Verified LinkType=0 (ForceGrantAndEquip) links for skin bundles.
_SKIN_LINK0_RULES: dict[str, list[str]] = {
    "AMX-30B2-Brenus_Hull01::AMX-30B2-Brenus_Sentinel_Skin_Bundle": ["AMX-30B2-Brenus_Armor_ERA"],
    "B1Centauro120Wlf_Hull01::B1Centauro120_Wlf_Skin_Bundle": ["B1Centauro120_Armor_ERA"],
    "B1Centauro120_Hull01::B1Centauro120_Ibis_Skin_Bundle": ["B1Centauro120_Armor_ERA", "B1Centauro120_Armor_APS"],
    "B1Centauro120_Hull01::B1Centauro120_S04-Moscow_Skin_Bundle": ["B1Centauro120_Armor_ERA"],
    "B1Centauro120_Hull01::B1Centauro120_Wlf_Skin_Bundle": ["B1Centauro120_Armor_ERA"],
    "B1Centauro_Hull01::B1Centauro_BattlePass03_Skin_Bundle": ["B1Centauro_Armor_ERA"],
    "B1Draco_Hull01::B1Draco_BF2019_Skin_Bundle": ["B1Draco_Armor_APS"],
    "Boxer-CRV_Hull01::Boxer-CRV_Australian_Skin_Bundle": [
        "Boxer-CRV_Armor_Spall_Liner", "Boxer-CRV_Firepower_ThermalSight", "Boxer-CRV_SACLOS", "Boxer-CRV_30mm_AP_G"
    ],
    "Challenger1-SP18_Hull01::Challenger1_SP18_Skin_Bundle": ["Challenger1_Armor_ERA"],
    "Challenger1Wlf_Hull01::Challenger1_Wlf_Skin_Bundle": ["Challenger1_Armor_ERA"],
    "Challenger1_Hull01::Challenger1_SP18_Skin_Bundle": ["Challenger1_Armor_ERA"],
    "Challenger1_Hull01::Challenger1_Wlf_Skin_Bundle": ["Challenger1_Armor_ERA"],
    "Challenger2-140_Hull01::Challenger2-140_Honey-Badger_BP12_Skin_Bundle": ["Challenger2-140_Armor_APS"],
    "Challenger2-140_Hull01::Challenger2-140_NY2020_Skin_Bundle": ["Challenger2-140_Armor_APS"],
    "Challenger2-140_Hull01::Challenger2-140_S04-Moscow_Skin_Bundle": ["Challenger2-140_Armor_APS"],
    "FV510_Hull01::FV510_BattlePass03_Skin_Bundle": ["FV510_Armor_Applique"],
    "Gepard_Hull01::Gepard_GUD_Bundeswehr_Skin_Bundle": ["Gepard_Firepower_Silencer", "Gepard_ThermalSight", "Gepard_35mm_PELE"],
    "K21-XC-8_Hull01::K21-XC-8_Cyber_Skin_Bundle": ["K21-XC-8_Armor_APS"],
    "KTO-Rosomak-M1-WTA_Hull01::KTO-Rosomak-M1_WTA_Skin_Bundle": ["KTO-Rosomak-M1_Armor_Cage"],
    "KTO-Rosomak-M1_Hull01::KTO-Rosomak-M1_WTA_Skin_Bundle": ["KTO-Rosomak-M1_Armor_Cage"],
    "Leclerc-AZUR_Hull01::Leclerc-AZUR_BF2019_Skin_Bundle": [
        "Leclerc-AZUR_Armor_APS01", "Leclerc-AZUR_Armor_APS02", "Leclerc-AZUR_Armor_Applique01"
    ],
    "Leclerc-T40_Hull01::Leclerc-T40_Concorde_Skin_Bundle": ["Leclerc-T40_Armor_APS02", "Leclerc-T40_Firepower_Silencer"],
    "Leclerc-T40_Hull01::Leclerc-T40_Mastering_Skin_Bundle": ["Leclerc-T40_Armor_APS01", "Leclerc-T40_Armor_APS02"],
    "Leclerc-Termi_Hull01::Leclerc-Termi_Mastering_Skin_Bundle": ["Leclerc-Termi_Armor_Applique01"],
    "Leclerc-Termi_Hull01::Leclerc-Termi_NY2020_Skin_Bundle": ["Leclerc-Termi_Armor_Applique01"],
    "Leclerc-Termi_Hull01::Leclerc-Termi_WM22_Skin_Bundle": ["Leclerc-Termi_Armor_Applique01"],
    "Leopard2A5_Hull01::Leopard2A5_Barracuda_Skin_Bundle": ["Leopard2A5_Armor_APS"],
    "Leopard2A5_Hull01::Leopard2A5_GUD20_Skin_Bundle": ["Leopard2A5_Armor_APS"],
    "Leopard2A5_Hull01::Leopard2A5_Oktoberfest_Skin_Bundle": ["Leopard2A5_Armor_APS"],
    "Leopard2A6_Hull01::Leopard2A6_MadMax_Skin_Bundle": ["Leopard2A6_Armor_Applique"],
    "Leopard2A7-140_Hull01::Leopard2A7-140_RedGold_Skin_Bundle": ["Leopard2A7-140_Armor_APS"],
    "M1128Stryker_Hull01::M1128Stryker_BadBee_Skin_Bundle": ["M1128Stryker_Armor_ERA", "M1128Stryker_Armor_APS"],
    "M1128Stryker_Hull01::M1128Stryker_S05-AtlanticFrontier_Skin_Bundle": ["M1128Stryker_Armor_ERA", "M1128Stryker_Armor_APS"],
    "M1128Stryker_Hull01::M1128Stryker_Seahawk_Skin_Bundle": ["M1128Stryker_Armor_ERA", "M1128Stryker_Armor_APS"],
    "M1A2-SEP-v2_Hull01::M1A2-SEP-v2_War-Pig_Skin_Bundle": ["M1A2-SEP-v2_Armor_ERA"],
    "M1A2_Hull01::M1A2-USArmedForces_Skin_Bundle": ["M1A2_Armor_APS", "M1A2_Armor_ERA"],
    "M1A2_Hull01::M1A2_MadMax_Skin_Bundle": ["M1A2_Armor_ERA"],
    "M2Bradley_Hull01::M2Bradley_M3A2_Skin_Bundle": ["M2Bradley_Armor_APS", "M2Bradley_ATGM_SC_G_3"],
    "M2Bradley_Hull01::M2Bradley_S05-AtlanticFrontier_Skin_Bundle": ["M2Bradley_Armor_APS"],
    "M60A3-Snow_Hull01::M60A3_Snow_Skin_Bundle": ["M60A3_Armor_ERA"],
    "M60A3_Hull01::M60A3_Legion_BP10_Skin_Bundle": ["M60A3_Armor_ERA"],
    "M60A3_Hull01::M60A3_Snow_Skin_Bundle": ["M60A3_Armor_ERA"],
    "M8-MGM-166_Hull01::M8-MGM-166_Mastering_Skin_Bundle": ["M8-MGM-166_Armor_APS"],
    "M8_Hull01::M8_BF2019_Skin_Bundle": ["M8_Armor_APS"],
    "M8_Hull01::M8_USID2021_Skin_Bundle": ["M8_Armor_APS"],
    "Magach-6B_Hull01::Magach-6B_SummerStart_Skin_Bundle": ["Magach-6B_Armor_Applique"],
    "Object292_Hull01::Object292_Gzhel_Skin_Bundle": ["Object292_Mobility_Engine03", "Object292_Armor_APS01"],
    "Object787_Hull01::Object787_Patriot_Skin_Bundle": ["Object787_Armor_Spall_Liner", "Object787_UR_SC_TDM", "Object787_Tech_Fire_Control"],
    "PL-01_Hull01::PL-01_MidAutumn2021_Skin_Bundle": ["PL-01_Armor_APS"],
    "PL-01_Hull01::PL-01_PLID2019_Skin_Bundle": ["PL-01_Armor_APS"],
    "Pantsir-S1_Hull01::Pantsir-S1_Belarusian_PantsirS1_Skin_Bundle": [
        "Pantsir-S1_Ability_Radar", "Pantsir-S1_Firepower_SACLOS_triple", "Pantsir-S1_Mobility_Engine02"
    ],
    "Puma_Hull01::Puma_Panzergrenadier_Skin_Bundle": ["Puma_Firepower_Cannon02", "Puma_Firepower_Gunner_Sight", "Puma_Armor_Isolated_Crew"],
    "Stingray2Shk_Hull01::Stingray2_Shk_Skin_Bundle": ["Stingray2_Armor_Applique"],
    "Stingray2_Hull01::Stingray2_S05-AtlanticFrontier_Skin_Bundle": ["Stingray2_Armor_Applique"],
    "Stingray2_Hull01::Stingray2_Shk_Skin_Bundle": ["Stingray2_Armor_Applique"],
    "T-64A-Promo_Hull01::T-64A_Promo_Skin_Bundle": ["T-64A_Armor_ERA"],
    "T-64A_Hull01::T-64A_Promo_Skin_Bundle": ["T-64A_Armor_ERA"],
    "T-72-Victory_Hull01::T-72Ural_Victory_Skin_Bundle": ["T-72Ural_Armor_Applique"],
    "T-72AB-RUAN18_Hull01::T-72A_RUAN18_Skin_Bundle": ["T-72A_Armor_ERA"],
    "T-72A-PromoOtr_Hull01::T-72A_PromoOtr_Skin_Bundle": ["T-72A_Armor_ERA"],
    "T-72A_Hull01::T-72A_PromoOtr_Skin_Bundle": ["T-72A_Armor_ERA"],
    "T-72A_Hull01::T-72A_RUAN18_Skin_Bundle": ["T-72A_Armor_ERA"],
    "T-72A_Hull01::T-72A_Snow_Skin_Bundle": ["T-72A_Armor_ERA"],
    "T-72Ural-Snow_Hull01::T-72A_Snow_Skin_Bundle": ["T-72A_Armor_ERA"],
    "T-72Ural_Hull01::T-72Ural_Victory_Skin_Bundle": ["T-72Ural_Armor_Applique"],
    "T-80BVM_Hull01::T-80BVM_Greshnik_Skin_Bundle": ["T-80BVM_Armor_ERA", "T-80BVM_Armor_APS"],
    "T-80B_Hull01::T-80B_WW2PM_Skin_Bundle": ["T-80B_Armor_ERA"],
    "T-90-Burlak_Hull01::T-90-Burlak_Gromozeka_Skin_Bundle": [
        "T-90-Burlak_Armor_MaintananceKit_Overprogression",
        "T-90-Burlak_Armor_APS_Overprogression",
        "T-90-Burlak_Firepower_Autoloader_Overprogression",
    ],
    "T-90M-Proryv_Hull01::T-90M-Proryv_Liberator_Skin_Bundle": [
        "T-90M-Proryv_Armor_ERA03", "T-90M-Proryv_Firepower_Recon_Package", "T-90M-Proryv_Mobility_Engine02"
    ],
    "TOS-1M_Hull01::TOS-1M_Koshmar_Skin_Bundle": ["TOS-1M_Armor_softAPS", "TOS-1M_220mm_UR_G", "TOS-1M_220mm_Cannon02"],
    "VCAC-Mephisto_Hull01::VCAC-Mephisto_HLW_Skin_Bundle": ["VCAC-Mephisto_Armor_APS"],
    "XM1302_Hull01::XM1302_Drifter_Skin_Bundle": ["XM1302_Firepower_Autoloader01", "XM1302_Firepower_Autoloader02", "XM1302_Mobility_Engine02"],
    "XM1A3_Hull01::XM1A3_Aces_BP14_Skin_Bundle": ["XM1A3_Armor_APS_G", "XM1A3_Armor_APS"],
}

# Verified non-skin module GeometrySubstitutions & RemoveComponents from offline client descriptors.
_NON_SKIN_MODULE_RULES: dict[str, dict[str, Any]] = {
    "ELKE_Hull01::ELKE_Armor_Smoke_Grenades01": {
        "remove": ["NoEffect02"],
        "subs": [{"part": "smoke_caps", "normal": "objects/vehicles/lt/cv90105-tml/cv90105_smokecaps01_cv90105-tlm.cgf", "replace": "objects/vehicles/lt/cv90105-tml/cv90105_smokecaps_cv90105-tlm.cgf"}],
    },
    "VN20_Hull01::VN20_Armor_Turret02": {
        "subs": [{"part": "animated01", "normal": "objects/vehicles/td/vn20/door_skinned02.chr", "replace": "objects/vehicles/td/vn20/door_skinned.chr"}],
    },
    "BTR-82A_Hull01::BTR-82A_Armor_Applique01": {
        "subs": [{"part": "animated01", "normal": "objects/vehicles/afv/btr-82a/door_skinned02.chr", "replace": "objects/vehicles/afv/btr-82a/door_skinned.chr"}],
    },
    "BMP-2M_Hull01::BMP-2M_Armor_Applique01": {
        "subs": [
            {"part": "applique02", "normal": "objects/vehicles/afv/bmp-2m/bmp-2m_applique02_hull_cage.cgf", "replace": "objects/vehicles/afv/bmp-2m/bmp-2m_applique02_hull.cgf"},
            {"part": "animated01", "normal": "objects/vehicles/afv/bmp-2m/door_skinned02.chr", "replace": "objects/vehicles/afv/bmp-2m/door_skinned.chr"},
        ],
    },
    "Object225_Hull01::Object225_Armor_Smoke_Grenades01": {
        "remove": ["NoEffect04"],
        "subs": [{"part": "smoke_caps", "normal": "objects/vehicles/vehicles_common/emptygeo.cgf", "replace": "objects/vehicles/mbt/object225/object225_turret_smokecaps.cgf"}],
    },
    "CV90105-TML_Hull01::CV90105-TML_Armor_Smoke_Grenades02": {
        "remove": ["NoEffect02"],
        "subs": [{"part": "smoke_caps", "normal": "objects/vehicles/lt/cv90105-tml/cv90105_smokecaps01_cv90105-tlm.cgf", "replace": "objects/vehicles/lt/cv90105-tml/cv90105_smokecaps_cv90105-tlm.cgf"}],
    },
    "Khrizantema-9P157-2_Hull01::Khrizantema-9P157-2_Ability_Radar": {
        "subs": [{"component": "NoEffect04", "part": "NoEffect04", "normal": "objects/vehicles/td/khrizantema/khrizantema_sideskirt01_hull.cgf", "destroyed": "objects/vehicles/td/khrizantema/khrizantema_sideskirt01_radar_hull_damaged.cgf"}],
    },
    "M60A1_Hull01::M60A1_Armor_ERA": {
        "remove": ["NoEffect01", "NoEffect04"],
        "subs": [{"part": "turret_misc", "normal": "objects/vehicles/mbt/m60a3/m60a1_detachparts_era_turret_m60a1.cgf"}],
    },
    "M60A3-Snow_Hull01::M60A3_Armor_ERA": {
        "remove": ["NoEffect01", "NoEffect04"],
        "subs": [{"part": "turret_misc", "normal": "objects/vehicles/mbt/m60a3/m60a3_detachparts_era_turret_m60a3.cgf"}],
    },
    "B1Draco_Hull01::B1Draco_Ability_Radar": {
        "subs": [{"component": "turret", "normal": "objects/vehicles/td/b1draco/b1draco_turret_b1draco.cgf", "destroyed": "objects/vehicles/td/b1draco/b1draco_turret_radar_b1draco_damaged.cgf"}],
    },
    "M60A3_Hull01::M60A3_Armor_ERA": {
        "remove": ["NoEffect01", "NoEffect04"],
        "subs": [{"part": "turret_misc", "normal": "objects/vehicles/mbt/m60a3/m60a3_detachparts_era_turret_m60a3.cgf"}],
    },
    "C1_Hull01::C1_Armor_Applique": {
        "remove": ["NoEffect03", "NoEffect10"],
        "subs": [{"part": "hull_misc", "normal": "objects/vehicles/mbt/c1/c1_detachparts02_hull.cgf"}],
    },
    "BMP-3_Hull01::BMP-3_Armor_ERA": {
        "remove": ["NoEffect08", "NoEffect01"],
        "subs": [
            {"part": "turret_misc", "normal": "objects/vehicles/afv/bmp-3/bmp-3_era_detachparts_turret_bmp-3_era.cgf"},
            {"part": "smoke_caps", "normal": "objects/vehicles/afv/bmp-3/bmp-3_era_smokecaps_turret.cgf"},
        ],
    },
    "M1_Hull01::M1_Armor_Applique01": {
        "subs": [
            {"component": "hull", "normal": "objects/vehicles/mbt/m1/m1--m1_up.cdf"},
            {"component": "turret", "normal": "objects/vehicles/mbt/m1/m1_turret_m1_up.cgf"},
        ],
    },
    "Challenger2_Hull01::Challenger2_Armor_ERA": {
        "remove": ["NoEffect09"],
        "subs": [{
            "component": "aps_hard",
            "normal": "objects/vehicles/mbt/challenger2b-140/challenger2b-140_aps2_turret_challenger2b-140.cgf",
            "damaged": "objects/vehicles/mbt/challenger2b-140/challenger2b-140_aps2_turret_challenger2b-140_broken.cgf",
            "destroyed": "objects/vehicles/mbt/challenger2b-140/challenger2b-140_aps2_turret_challenger2b-140_damaged.cgf",
            "replace": "objects/vehicles/mbt/challenger2b-140/challenger2_aps_turret_challenger2.cgf",
        }],
    },
    "M1128Stryker_Hull01::M1128Stryker_Armor_ERA": {
        "remove": ["NoEffect01", "NoEffect02", "NoEffect03", "NoEffect04", "NoEffect07"],
        "subs": [{"part": "hull_misc", "normal": "objects/vehicles/vehicles_common/emptygeo.cgf"}],
    },
    "B1Centauro_Hull01::B1Centauro_Armor_ERA": {
        "remove": ["NoEffect08", "NoEffect10", "smoke_caps"],
        "subs": [{"component": "smoke_grenade", "part": "smoke_caps", "normal": "objects/vehicles/td/b1centauro/b1centauro_smokecaps_turret_otomelara105_era.cgf"}],
    },
    "AMX-30B2-Brenus_Hull01::AMX-30B2-Brenus_Armor_Turret01": {"remove": ["NoEffect06", "NoEffect02", "NoEffect05"]},
    "AMX-30B2-Brenus_Hull01::AMX-30B2-Brenus_Armor_ERA": {"remove": ["NoEffect07"]},
}

# TOS-1M names differ across the Upgrade catalog and Steam LOD0 assets.
# Each rack's openings align with only one of the two CGA socket groups.
_TOS_DEFAULT = "TOS-1M_122mm_Cannon01"
_TOS_VARIANTS = {
    _TOS_DEFAULT: ("tos-1m_cannon_120mm", "tos-1m_missile02", range(25, 105)),
    "TOS-1M_220mm_Cannon02": ("tos-1m_cannon_220mm", "tos-1m_missile01", range(1, 25)),
}
_OBJ225_EXHAUST = "Object225_Armor_Smoke_Grenades01"
_OBJ225_GRENADES = "Object225_Armor_Smoke_Grenades02"
_OBJ225_ROLES = {
    _OBJ225_EXHAUST: "Object225_Smoke_Grenades",
    _OBJ225_GRENADES: "Object225_Smoke_Grenades_02",
}
# Only these verified groups require one active option even for old empty presets.
REQUIRED_VARIANT_GROUPS = {
    "PT-76_Hull01": ("PT-76_76mm_Cannon01", frozenset({
        "PT-76_76mm_Cannon01", "PT-76_Local_Model1"})),
    "VickersMk7_Hull01": ("VickersMk7_120mm_Cannon01", frozenset({
        "VickersMk7_120mm_Cannon01", "VickersMk7_Local_LongBarrel"})),
    **{key: (options[0], frozenset(options)) for key, options in MODEL_GROUPS.items()},
    "TOS-1M_Hull01": (_TOS_DEFAULT, frozenset(_TOS_VARIANTS)),
    "Object225_Hull01": (_OBJ225_EXHAUST, frozenset(_OBJ225_ROLES)),
}
_TOS_ATTACHMENTS = {
    "tos-1m_cannon": ("cannon02", "cannon"),
    "tos-1m_cannonbase": ("cannonbase02", "cannon"),
    "tos-1m_cannonbase_atgm": ("cannonbase", "ordnance"),
    "tos-1m_smokecaps_hull": ("smoke_caps", "attachment"),
    "tos-1m_smokecaps_rocket": ("smoke_caps01", "attachment"),
    # The base and Punk Girl artwork include both sensor housings. Their
    # misc and APS sockets coincide and share the same respective parents.
    "tos-1m_turret_sensor": ("turret_misc", "attachment"),
    "tos-1m_cannonbase_sensor": ("turret_misc02", "attachment"),
}

_BOXER_RIWP_WEAPON_MAP: dict[str, tuple[str, str, str]] = {
    "Boxer-Tracked_Cannon01": ("boxertracked_cannon01.cgf", "boxertracked--boxertracked_cannon_recoil.anm", "hydra"),
    "Boxer-Tracked_Cannon02": ("boxertracked_cannon02.cgf", "boxertracked--boxertracked_cannon02_recoil.anm", "tow"),
    "Boxer-Tracked_Cannon03": ("boxertracked_cannon03.cgf", "boxertracked--boxertracked_cannon03_recoil.anm", "brimstone"),
    "Boxer-Tracked_Cannon04": ("boxertracked_cannon04.cgf", "boxertracked--boxertracked_cannon04_recoil.anm", "starstreak"),
    "Boxer-Tracked_Cannon05": ("boxertracked_cannon05.cgf", "boxertracked--boxertracked_cannon05_recoil.anm", "hybrid"),
}

_BOXER_RIWP_MISSILE_MAP: dict[str, set[int]] = {
    "Boxer-Tracked_Cannon01": set(range(5, 33)),           # Hydra: missile05..32
    "Boxer-Tracked_Cannon02": {37, 38, 39, 40},             # TOW: missile37..40
    "Boxer-Tracked_Cannon03": {41, 42, 43, 44},             # Brimstone: missile41..44
    "Boxer-Tracked_Cannon04": {1, 2, 3, 4, 33, 34, 35, 36}, # Starstreak: missile01..04, 33..36
    "Boxer-Tracked_Cannon05": {43, 44, 45, 46},             # Hybrid: left Brimstones + right tubes
}

# Tokens in filenames that indicate a skin-exclusive geometry asset (ignored unless substituted).
_SKIN_FILE_MARKERS: tuple[str, ...] = (
    "_skin_",
    "skingeometry/",
    "_battlepass",
    "_bp4",
    "_bp5",
    "_bp6",
    "_bp7",
    "_bp8",
    "-bp8",
    "_bp9",
    "_bp10",
    "-bp10",
    "bp10",
    "_bp11",
    "_bp12",
    "_bp13",
    "_bp14",
    "bp5parts",
    "bp8parts",
    "_sentinel_",
    "_koschei",
    "koschei",
    "koschey",
    "_xm5-warhawk",
    "_apocalyptic-survivors",
    "_double7girl",
    "_australian_",
    "_gud20",
    "_cn2024",
    "_s6-demon",
    "_tacticam",
    "_victory",
    "_madmax",
    "madmax",
    "_nightsinger",
    "_faughaballagh",
    "faughballagh",
    "_sfii",
    "_maysale",
    "_unityday",
    "unityday",
    "_anni2022",
    "anni2022",
    "project_anniversary",
    "_cnad2021",
    "cnad2021",
    "_th1",
    "_th2",
    "_th3",
    "_th4",
    "_s6th",
    "_s7th",
    "s7th02",
    "bastill",
    "_wraith",
    "_barracuda",
    "_archangel",
    "_mummy",
    "_banger",
    "_iwd20",
    "_wm22",
    "_bd25",
    "_nd20",
    "_hellhound",
    "_valkyrie",
    "_cyber",
    "_reaver",
    "_ironlava",
    "_warsmoke",
    "_springbreeze",
    "_greshnik",
    "_liberator",
    "_koshmar",
    "_drifter",
    "_honey-badger",
    "_war-pig",
    "_badbee",
    "_seahawk",
    "_shark",
    "_akula",
    "_plid20",
    "_plid22",
    "_usid20",
    "_biathlon",
    "_gromozeka",
    "gromozeka",
    "cosmoskin",
    "_kraken",
    "kraken_",
    "dotf2025",
    "dotf2021",
    "wataha",
    "nakidka",
    "camonet",
    "_needle",
    "needle_",
    "_okok",
    "okok_",
    "_bastilleday",
    "_mastering",
    "_wittmann",
    "_termi_boss",
    "_mummy",
    "deathray",
)

_NON_INTACT_ASSET_RE = re.compile(
    r"(?i)(?:_dmg|_dest|_dstr|_broken|_wreck|_dead|_burnt|_gib|_debris|_detached|_fallen|_destroyed|_damaged_prop|_bamaged|_stage\d*|_proxy|_hitbox|_physical|_ik|_ik_empty|_empty|_map_asset|_?collision)(?:_|\d|\.|$)"
)
_ALWAYS_EXCLUDED_GEOM_RE = re.compile(
    r"(?i)(?:_proxy|_hitbox|_physical|_ik|_ik_empty|_empty|_map_asset|_?collision)(?:_|\d|\.|$)"
)
_VARIANT_BASE_MTL_DIR_ALIASES: dict[str, tuple[str, ...]] = {
    "abrams-agds": ("agds",),
    "leclerc-termi": ("t4-140",),
    "leclerc-t40": ("t40",),
    "t-72m4-cz": ("t-72m4cz",),
    "fv4201-mk11": ("fv4201-mk11", "chieftainmk11"),
}
# A few shipped CDFs retain stale or shortened material paths. Keep these
# aliases explicit and require the target MTL to exist in the current PAK set;
# this avoids fuzzy matching that could bind the wrong paint to a vehicle.
_CDF_MTL_PATH_ALIASES: dict[str, str] = {
    "objects/vehicles/kf41/kf41/kf41_hull.mtl":
        "objects/vehicles/afv/kf41/lynxskyranger_hull.mtl",
    "objects/vehicles/lt/leopard-cockerill/leopard-cocerill_hull.mtl":
        "objects/vehicles/lt/leopard-cockerill/leopard-cockerill_hull.mtl",
    "objects/vehicles/td/bmpt-2025/materials/skin_bmpt-2025_desert/bmpt-2025_hull_skin_desert.mtl":
        "objects/vehicles/td/bmpt-2025/materials/skin_bmpt-2025_desert/bmpt-2025_hull_skin_bmpt-2025_desert.mtl",
    "objects/vehicles/td/bmpt-2025/materials/skin_bmpt-2025_woodland/bmpt-2025_hull_skin_woodland.mtl":
        "objects/vehicles/td/bmpt-2025/materials/skin_bmpt-2025_woodland/bmpt-2025_hull_skin_bmpt-2025_woodland.mtl",
}
_CALIBER_ALIAS_MAP: dict[str, tuple[str, ...]] = {
    "140mm": ("140mm", "xm360e1", "t4-140"),
    "120mm": ("120mm", "m256", "l44", "rh120", "rheinmetall", "l50-ruag", "xm360"),
    "105mm": ("105mm", "l7a3", "m68", "m68a1e4"),
    "125mm": ("125mm", "2a46m5", "2a46m", "2a46"),
    "152mm": ("152mm", "xm-150e5"),
    "155mm": ("155mm", "52cal"),
    "20mm": ("20mm",),
    "30mm": ("30mm", "2a42", "mk-44"),
    "40mm": ("40mm",),
}
_TEST_ASSET_RE = re.compile(r"(?i)(?:^|[_-])(?:test(?:smoke|caps|_|\.|$)|materialtest|temp(?:\.|$))")
_CDF_SKIN_RE = re.compile(
    r"(?i)(?:(?:^|[_-])(?:bp\d*|battlepass\d*|th\d+|s\d+th\d*|madmax|victory|nightsinger|cnad\d*|anni\d*|wm\d+|bd\d+|wraith|bastill|hlw|wataha|testskin|kpz|deserthunter|kosche[iy]|flag|ny\d+|shenwei)(?:[_-]|\d|$)|skin_|2000neon|husseintest)"
)

# Verified skin bundle -> skin material directory ID aliases where SkinCustomizations.skin differs from stem.
_SKIN_ID_ALIASES: dict[str, str] = {
    "Boxer-TRK_D0UBLE7GIRL_Skin_Bundle": "Boxer-TRK_Double7Girl",
    "Boxer-CRV_British_Skin_Bundle": "Boxer-CRV_British_BP12",
    "Abrams-X_Reaver_Skin_Bundle": "AbramsX_Reaver",
    "Abrams-X_Ironlava_Skin_Bundle": "AbramsX_Ironlava",
    "Abrams-X_WarSmoke_Skin_Bundle": "AbramsX_WarSmoke",
    "Abrams-X_SpringBreeze_Skin_Bundle": "AbramsX_SpringBreeze",
    "TOS-1M_Koshmar_Skin_Bundle": "TOS-1M_Koshmar_Halloween_2023",
    "MPF-LT_M10-Booker_Skin_Bundle": "MPF-LT_M10-Booker_BP11",
    "Leopard2-Pz87-140_ShenWei_SkinBundle": "Leopard2-Pz87-140_ShenWei",
    "Object195_PvP_Season10_Skin_Bundle": "Object195_FulFirepower",
    "Khrizantema-9P157-2_BattlePass06_Skin_Bundle": "Khrizantema_BattlePass06",
    "CATTB_BP4_Skin_Bundle": "CATTB_BattlePass04",
    "CATTB_BP4_Prem_Skin_Bundle": "CATTB_BattlePass04-Prem",
    "CATTB_TH04_Skin_Bundle": "CATTB_TreasureHunt04",
    "Griffin-50_Tacticam_Skin_Bundle": "Griffin-50_Tacticam_BP11",
    "Type99A2-140_FireSkin_Skin_Bundle": "Type99A2-140-FireSkin",
    "KornetEM_Military-Police_Skin_Bundle": "KornetEM_Military-Police_BP13",
    "T-14-152_Koschei_Skin_Bundle": "T-14-152_Koschei_BP13",
    "Type96B_TankBiathlon_Red_Skin_Bundle": "Type96B_TankBiathlon-Red",
    "Type96B_TankBiathlon_Blue_Skin_Bundle": "Type96B_TankBiathlon-Blue",
    "Type96B_TankBiathlon_Yellow_Skin_Bundle": "Type96B_TankBiathlon-Yellow",
    "T-72B_Myanmar-T-72S_Skin_Bundle": "T-72B_Myanmar-T-72S_BP11",
    "BMD-2M_Akula_Skin_Bundle": "BMD-2M_Shark",
    "M1A2_PolandArmyDay_Skin_Bundle": "M1A2-SEP-v2_PolandArmyDay2023",
    "Leopard2_Leopard2A4CZ_Skin_Bundle": "Leopard2_LionDance_Leopard2A4CZ",
    "Gvosdika2S1_CAP-AP-2S1_Skin_Bundle": "Gvosdika2S1_CAP-AP-2S1_BP11",
    "T-72Ural_PLID2020_Skin_Bundle": "T-72_PLID2020",
    "T-72Ural_Fury_Skin_Bundle": "T-72_Fury",
}


@dataclass
class AttachmentSpec:
    """Single resolved geometry/attachment item for a vehicle."""

    part_id: str
    source_path: str
    parent_node: str
    transform_matrix: list[float] | None = None
    category: str = "attachment"
    visible: bool = True
    notes: str = ""
    material_hint: str | None = None
    explicit_placement: bool = False

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class ResolvedAssetPlan:
    """Complete asset resolution manifest consumed by extractor, texture, geometry, armor, and wreck stages."""

    vehicle_tag: str
    mode: ExtractMode
    skin_tag: str
    active_modules: list[str]
    asset_root: str
    main_model_path: str
    cdf_path: str | None
    parts: list[AttachmentSpec]
    excluded_assets: list[dict[str, str]]
    material_files: list[str]
    palette_overrides: dict[str, str]
    animation_files: list[str]
    physics_sources: list[str]
    universal_textures: list[str]
    warnings: list[str]
    confirmation_summary: dict[str, Any]
    door_animations: list[dict[str, Any]] = field(default_factory=list)
    cosmetic_override: dict[str, Any] | None = None
    base_paint_rgb: list[int] | None = None
    can_install_base_paint: bool = True
    primary_base_mtl: str | None = None
    unburned_wreck_mtls: list[str] = field(default_factory=list)
    recoil_animations: list[str] = field(default_factory=list)
    special_animations: list[dict[str, Any]] = field(default_factory=list)
    chr_animations: list[dict[str, Any]] = field(default_factory=list)
    # A shared CHR may remain on one socket after another instance was
    # rejected. A second CDF read must respect that per-instance decision.
    excluded_cdf_instances: list[tuple[str, str, str]] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["parts"] = [p.to_dict() for p in self.parts]
        if not self.excluded_cdf_instances:
            data.pop("excluded_cdf_instances")
        return data


def _norm_token(text: str) -> str:
    return re.sub(r"[^a-z0-9]", "", text.lower())


def _matches_vehicle_anm(filename: str, model: str) -> bool:
    """Shared directories hold controller sets for unrelated CGA assemblies."""
    name = Path(filename).stem.lower()
    stem = Path(model).stem.lower()
    if "--" not in name or "--" not in stem:
        return True
    # ST1's body is filed under ZBL-09 but the matching controller uses ST1 twice.
    if stem == "zbl-09--st1" and name.startswith("st1--st1_"):
        return True
    return name == stem or name.startswith(stem + "_")


def _strip_gamesdk_prefix(path: str) -> str:
    norm = normalize_pak_path(path)
    if norm.startswith("gamesdk/"):
        return norm[len("gamesdk/") :]
    return norm


def _norm_comp_tokens(raw: str) -> set[str]:
    """Normalize RemoveComponents strings (e.g. armor_era_turret_02 <-> turret_armor_era02)."""
    s = raw.strip().lower()
    if not s:
        return set()
    toks = {s, re.sub(r"[^a-z0-9]", "", s)}
    m = re.match(r"^(?:armor_)?(era|cage|aps|spaced|applique)_(hull|turret|cannonbase)_?(\d+)$", s)
    if m:
        kind, reg, idx = m.group(1), m.group(2), int(m.group(3))
        toks.update({
            f"{reg}_armor_{kind}{idx}",
            f"{reg}_armor_{kind}{idx:02d}",
            f"{reg}_{kind}{idx}",
            f"{reg}_{kind}{idx:02d}",
            f"{kind}{idx}_{reg}",
            f"{kind}{idx:02d}_{reg}",
        })
    m2 = re.match(r"^noeffect0*(\d+)$", s)
    if m2:
        idx = int(m2.group(1))
        toks.update({f"noeffect{idx}", f"noeffect{idx:02d}"})
    m3 = re.match(r"^headlight0*(\d*)$", s)
    if m3:
        idx_s = m3.group(1)
        toks.add("headlight")
        if idx_s:
            toks.update({f"headlight{int(idx_s)}", f"headlight{int(idx_s):02d}"})
    return toks


def _quat_pos_to_mat4(rot_wxyz: Sequence[float], pos_xyz: Sequence[float]) -> list[float]:
    w, x, y, z = (float(v) for v in rot_wxyz)
    norm = math.sqrt(w * w + x * x + y * y + z * z)
    if norm > 1e-12:
        inv = 1.0 / norm
        w, x, y, z = w * inv, x * inv, y * inv, z * inv
    else:
        w, x, y, z = 1.0, 0.0, 0.0, 0.0
    xx, yy, zz = x * x, y * y, z * z
    xy, xz, yz = x * y, x * z, y * z
    wx, wy, wz = w * x, w * y, w * z
    px, py, pz = (float(v) for v in pos_xyz)
    return [
        1.0 - 2.0 * (yy + zz), 2.0 * (xy - wz), 2.0 * (xz + wy), px,
        2.0 * (xy + wz), 1.0 - 2.0 * (xx + zz), 2.0 * (yz - wx), py,
        2.0 * (xz - wy), 2.0 * (yz + wx), 1.0 - 2.0 * (xx + yy), pz,
        0.0, 0.0, 0.0, 1.0,
    ]


def _parse_cry_chunks_meta(data: bytes) -> dict[str, Any]:
    """Extract node names, node positions (m), mesh bbox (m), embedded materials, and physics presence."""
    result: dict[str, Any] = {
        "nodes": [],
        "node_set": set(),
        "node_pos_m": {},
        "node_parent_cid": {},
        "node_parent": {},
        "materials": [],
        "has_physics": False,
        "has_cry_chunks": False,
        "has_render_mesh": False,
        "bbox_m": None,
    }
    if len(data) < 24:
        return result

    chunks: list[tuple[int, int, int, int, int]] = []
    if data[:4] == b"CrCh":
        _ver, num_chunks, table_off = struct.unpack_from("<III", data, 4)
        for i in range(num_chunks):
            off = table_off + i * 16
            if off + 16 > len(data):
                break
            ctype_lo, cver, cid, csize, coff = struct.unpack_from("<HHiII", data, off)
            chunks.append((ctype_lo + 0xCCCBF000, cver, coff, cid, csize))
    elif data[:7] == b"CryTek\x00":
        _ftype, file_ver, table_off = struct.unpack_from("<III", data, 8)
        if table_off + 4 > len(data):
            return result
        num_chunks = struct.unpack_from("<I", data, table_off)[0]
        if file_ver == 0x744:
            max_possible = max(0, (len(data) - (table_off + 4)) // 16)
            for i in range(min(num_chunks, max_possible)):
                off = table_off + 4 + i * 16
                ctype, cver, coff, cid = struct.unpack_from("<IIIi", data, off)
                chunks.append((ctype, cver, coff, cid, 0))
            for i in range(len(chunks) - 1):
                ctype, cver, coff, cid, _ = chunks[i]
                chunks[i] = (ctype, cver, coff, cid, max(0, chunks[i + 1][2] - coff))
            if chunks:
                ctype, cver, coff, cid, _ = chunks[-1]
                chunks[-1] = (ctype, cver, coff, cid, max(0, len(data) - coff))
        else:
            max_possible = max(0, (len(data) - (table_off + 4)) // 20)
            for i in range(min(num_chunks, max_possible)):
                off = table_off + 4 + i * 20
                ctype, cver, coff, cid, csize = struct.unpack_from("<5I", data, off)
                chunks.append((ctype, cver, coff, cid, csize))
    else:
        return result

    result["has_cry_chunks"] = bool(chunks)

    bmin_all: list[float] | None = None
    bmax_all: list[float] | None = None
    cid_to_low: dict[int, str] = {}
    for ctype, cver, coff, cid, csize in chunks:
        if ctype in (0xCCCC0016, 0xCCCC0017):
            result["has_render_mesh"] = True
        if coff < 0 or coff >= len(data):
            continue
        if ctype == _CHUNK_NODE and coff + 80 <= len(data):
            name = data[coff + 16 : coff + 80].split(b"\x00")[0].decode("utf-8", errors="ignore").strip()
            if name:
                result["nodes"].append(name)
                low_name = name.lower()
                result["node_set"].add(low_name)
                cid_to_low[cid] = low_name
                if coff + 88 <= len(data) and low_name not in result["node_parent_cid"]:
                    parent_cid = struct.unpack_from("<i", data, coff + 84)[0]
                    result["node_parent_cid"][low_name] = parent_cid
                if coff + 160 <= len(data) and low_name not in result["node_pos_m"]:
                    px, py, pz = struct.unpack_from("<3f", data, coff + 148)
                    if all(math.isfinite(v) for v in (px, py, pz)):
                        result["node_pos_m"][low_name] = [px * 0.01, py * 0.01, pz * 0.01]
        elif ctype == _CHUNK_MTL_NAME and coff + 20 <= len(data):
            end = min(len(data), coff + max(144, csize))
            mtl_name = data[coff + 16 : end].split(b"\x00")[0].decode("utf-8", errors="ignore").strip()
            if mtl_name and mtl_name not in result["materials"]:
                result["materials"].append(mtl_name)
        elif ctype == _CHUNK_MESH and cver == 0x800 and coff + 124 <= len(data):
            phy = struct.unpack_from("<4I", data, coff + 108)
            if any(phy):
                result["has_physics"] = True
            if coff + 148 <= len(data):
                bb = struct.unpack_from("<6f", data, coff + 124)
                if all(math.isfinite(v) for v in bb) and any(abs(v) > 1e-6 for v in bb):
                    mn = list(bb[:3])
                    mx = list(bb[3:])
                    if bmin_all is None:
                        bmin_all, bmax_all = mn, mx
                    else:
                        bmin_all = [min(a, b) for a, b in zip(bmin_all, mn)]
                        bmax_all = [max(a, b) for a, b in zip(bmax_all, mx)]
    if bmin_all is not None and bmax_all is not None:
        result["bbox_m"] = (bmin_all, bmax_all)
    result["node_parent"] = {
        nm: cid_to_low[pcid]
        for nm, pcid in result["node_parent_cid"].items()
        if pcid in cid_to_low
    }
    return result


def _matches_source_crcs(repo, signatures):
    """Require the exact package entries used in the geometric comparison."""
    for path, expected in signatures:
        if not path:
            return False
        entry = repo.get_entry(path)
        if entry is None or (entry.crc & 0xffffffff) != expected:
            return False
    return True


def _bmp2m_wreck_overlays(repo, parts, node_world, main_model_path):
    """Carry the two shared cosmetic end meshes with their respective deformed surfaces."""
    from .geometry_converter import _mat4_inv_rigid, _mat4_mul

    base = "objects/vehicles/afv/bmp-2m/bmp-2m"
    files = [base + tail for tail in (
        "_cannon02.cgf", "_cannon02_damaged.cgf", "_missile02.cgf",
        "--bmp-2m.cga", "--bmp-2m_damaged.cga",
    )]
    if main_model_path != files[-1]:
        return
    body = [p for p in parts if p.visible and p.source_path == files[1]]
    overlays = [p for p in parts if p.visible and p.source_path == files[2]]
    if (len(body) != 1 or body[0].parent_node != "cannon03_new" or len(overlays) != 2
            or {p.parent_node for p in overlays} != {"missile05", "missile06"}
            or any(p.explicit_placement or p.transform_matrix is not None
                   or p.parent_node not in node_world for p in body + overlays)):
        return
    if not all(repo.exists(k) for k in files):
        return
    match = hashlib.sha256()
    for k in files:
        match.update(hashlib.sha256(repo.read_bytes(k)).digest())
    if match.hexdigest() != "31eb1a05182b6cebd96ee3402860b937d473be8e76b5bd02102d40729ba367c6":
        return
    # Static approximation in the CGF's local space. The motions come from
    # 762 and 887 unique UV triangle pairs, respectively (paired_pose.py).
    # Keep both original vertex streams and all existing damaged material slots.
    corrections = {
        "missile05": [
            0.9847458839, 0.1735291203, -0.0127745244, 0.0014233305,
            -0.1698523806, 0.9746175833, 0.1458449008, 0.0003472129,
            0.0377586134, -0.1414503823, 0.9892249878, 0.0019761131,
            0.0000000000, 0.0000000000, 0.0000000000, 1.0000000000,
        ],
        "missile06": [
            0.9838109683, 0.1697880472, 0.0573410639, 0.0046587987,
            -0.1757297725, 0.9767386902, 0.1228844100, -0.0000452799,
            -0.0351429317, -0.1309715625, 0.9907630515, 0.0021494216,
            0.0000000000, 0.0000000000, 0.0000000000, 1.0000000000,
        ],
    }
    frame = node_world["cannon03_new"]
    inverse = _mat4_inv_rigid(frame)
    for part in overlays:
        pose = _mat4_mul(_mat4_mul(frame, corrections[part.parent_node]), inverse)
        part.transform_matrix = _mat4_mul(pose, node_world[part.parent_node])
        part.explicit_placement = True


class AssetResolver:
    """Resolves complete PAK resource plans for any Armored Warfare vehicle."""

    def __init__(
        self,
        pak_repo: PakRepository,
        detail_lib_meta: dict[str, Any] | None = None,
        cosmetic_overrides: dict[str, dict[str, Any]] | None = None,
    ) -> None:
        self.pak_repo = pak_repo
        self.detail_lib_meta = dict(detail_lib_meta) if isinstance(detail_lib_meta, dict) else {}
        if isinstance(cosmetic_overrides, dict):
            self.cosmetic_overrides = dict(cosmetic_overrides)
        else:
            co_path = Path(__file__).resolve().parent.parent / "data" / "cosmetic_overrides.json"
            if co_path.is_file():
                try:
                    raw_co = json.loads(co_path.read_text(encoding="utf-8"))
                    self.cosmetic_overrides = raw_co if isinstance(raw_co, dict) else {}
                except Exception:
                    self.cosmetic_overrides = {}
            else:
                self.cosmetic_overrides = {}
        self._lock = threading.RLock()
        self._cry_meta_cache: dict[str, dict[str, Any]] = {}
        self._veh_dir_cache: list[str] | None = None
        self._global_skin_geoms_cache: set[str] | None = None
        self._global_mtl_stem_cache: dict[str, str] | None = None
        self._native_rules_cache: dict[str, Any] | None = None

    def _get_native_rules(self) -> dict[str, Any]:
        """Lazily load self-contained native_rules_343.json (zero research/ dependency)."""
        with self._lock:
            if self._native_rules_cache is not None:
                return self._native_rules_cache
            self._native_rules_cache = _native_config()
            return self._native_rules_cache

    def _wreck_animated_overlay(self, tag: str, body: str, parts: Sequence[AttachmentSpec]) -> dict[str, str]:
        """Return a verified directory fallback and the static mesh that replaces it."""
        pair = WRECK_ANIMATED_PAIRS.get(tag)
        if not pair or body != "objects/vehicles/" + pair[0]:
            return {}
        root = body.rsplit("/", 1)[0]
        stem = "aim_skinned" if tag in WRECK_AIM_PAIRS else "radar_skinned"
        anchor = "root" if tag == "T-90M-Proryv_Hull01" else "animated01"
        live, static = root + "/" + stem + ".chr", root + "/" + pair[1]
        candidates = [p for p in parts if p.source_path == live]
        if len(candidates) != 1:
            return {}
        part = candidates[0]
        if (not part.visible or part.explicit_placement or part.part_id != stem
                or part.parent_node != anchor or part.category != "attachment"):
            return {}
        if not any(p.visible and p.source_path == static and p.parent_node == "turret" for p in parts):
            return {}
        # The general attachment pass can use the intact reference skeleton.
        # Always check the real destroyed CGA here, before recovered anchors.
        nodes = self._get_cry_meta(body).get("node_set") or ()
        if "hull_damaged" not in nodes or "animated01" in nodes:
            return {}
        for path, crc in ((live, pair[2]), (static, pair[3])):
            entry = self.pak_repo.get_entry(path)
            if entry is None or (entry.crc & 0xffffffff) != crc:
                return {}
        if not self._get_cry_meta(static).get("has_render_mesh"):
            return {}
        return {live: static}

    def _get_cry_meta(self, virtual_path: str) -> dict[str, Any]:
        norm = normalize_pak_path(virtual_path)
        with self._lock:
            cached = self._cry_meta_cache.get(norm)
            if cached is not None:
                return cached
        if not self.pak_repo.exists(norm):
            return {"nodes": [], "node_set": set(), "materials": [], "has_physics": False}
        try:
            data = self.pak_repo.read_bytes(norm)
            meta = _parse_cry_chunks_meta(data)
            if norm.endswith("/t-72a--t-72a.cga"):
                # Keep attachment selection in the same verified bind frame as
                # conversion; do not let the source's elevated authoring pose
                # trigger unrelated world-space reanchoring heuristics.
                from .geometry_converter import GeometryConverter
                for node in GeometryConverter.parse_cga_nodes(Path(norm), data=data):
                    if node.get("assembly_frame") == "t72a_cdf_antenna_bind_height":
                        meta["node_pos_m"][node["name_lower"]] = list(node["position_m"])
        except Exception:
            meta = {"nodes": [], "node_set": set(), "materials": [], "has_physics": False}
        with self._lock:
            self._cry_meta_cache[norm] = meta
        return meta

    def _get_vehicle_dirs(self) -> list[str]:
        with self._lock:
            if self._veh_dir_cache is not None:
                return self._veh_dir_cache
            dirs: set[str] = set()
            for entry in self.pak_repo.find(prefix="objects/vehicles/"):
                parts = entry.name.split("/")
                if len(parts) >= 4 and parts[2] not in ("vehicles_common", "textures_universal"):
                    dirs.add("/".join(parts[:4]))
            self._veh_dir_cache = sorted(dirs)
            return self._veh_dir_cache

    def _get_global_vehicle_mtls_by_stem(self) -> dict[str, str]:
        """Lazily index all non-skin, non-cutscene vehicle .mtl paths by lowercase stem."""
        with self._lock:
            if self._global_mtl_stem_cache is not None:
                return self._global_mtl_stem_cache
            by_stem: dict[str, list[str]] = {}
            for entry in self.pak_repo.find(prefix="objects/vehicles/", suffix=".mtl"):
                vp = entry.name
                if "/cutscene/" in vp or "/skin_" in vp or vp.endswith("_damaged.mtl"):
                    continue
                by_stem.setdefault(Path(vp).stem.lower(), []).append(vp)
            resolved: dict[str, str] = {}
            for stem, cands in by_stem.items():
                # Prefer base-dir MTL (depth 4) or /materials/*/base/, shortest path first
                ranked = sorted(
                    cands,
                    key=lambda p: (
                        0 if "/materials/" not in p else (1 if "/base/" in p else 2),
                        p.count("/"),
                        len(p),
                        p,
                    ),
                )
                resolved[stem] = ranked[0]
            self._global_mtl_stem_cache = resolved
            return self._global_mtl_stem_cache

    def _get_global_skin_geoms(self) -> set[str]:
        with self._lock:
            if self._global_skin_geoms_cache is not None:
                return self._global_skin_geoms_cache
            geoms: set[str] = set()
            replaced_bases: set[str] = set()
            v343_path = Path(__file__).resolve().parent.parent / "data" / "vehicles_343.json"
            if v343_path.is_file():
                try:
                    raw = json.loads(v343_path.read_text(encoding="utf-8"))
                    for veh in raw.get("vehicles", []) or []:
                        veh_root = normalize_pak_path(str(veh.get("asset_root_hint") or "")).rstrip("/")
                        for sk in veh.get("skins", []) or []:
                            if sk.get("is_default_skin"):
                                continue
                            for gsub in sk.get("geometry_substitutions", []) or []:
                                for rk in ("geometry_to_replace", "replace", "target"):
                                    rp = normalize_pak_path(str(gsub.get(rk) or ""))
                                    if rp and "/" in rp and not rp.endswith("emptygeo.cgf"):
                                        replaced_bases.add(rp)
                                for gk in ("normal", "damaged", "destroyed", "geometry", "damaged_geometry", "destroyed_geometry"):
                                    gp = normalize_pak_path(str(gsub.get(gk) or ""))
                                    if not gp or gp.endswith("emptygeo.cgf"):
                                        continue
                                    # Never globally ban shared common props, flags, CDF files, or stock parts borrowed from another dir
                                    if gp.startswith(("objects/vehicles/vehicles_common/", "objects/vehicles/flags/")):
                                        continue
                                    if "_cdf_" in gp or gp.endswith(".cdf"):
                                        continue
                                    in_own_dir = bool(veh_root and gp.startswith(f"{veh_root}/"))
                                    has_skin_tok = self._is_skin_only_file(gp) or any(
                                        tok in Path(gp).stem.lower()
                                        for tok in ("skin", "camo", "decal", "masterskin", "_us21", "_th3", "_th4", "_s6th", "_s7th", "_ac20", "_hw21", "_nd20", "_ny20", "2020", "2021", "2022", "2023", "2024", "2025", "2026", "war_pig", "mastering", "children", "cosmic", "skull", "afd_", "flasher", "sideskirt02")
                                    )
                                    is_generic_addon = (
                                        "detachpart" in Path(gp).stem.lower()
                                        or "applique02" in Path(gp).stem.lower()
                                    ) and not has_skin_tok
                                    if (in_own_dir and not is_generic_addon) or has_skin_tok:
                                        geoms.add(gp)
                except Exception:
                    pass
            self._global_skin_geoms_cache = geoms - replaced_bases
            return self._global_skin_geoms_cache

    def _read_text(self, virtual_path: str) -> str | None:
        norm = normalize_pak_path(virtual_path)
        if not self.pak_repo.exists(norm):
            return None
        try:
            return self.pak_repo.read_bytes(norm).decode("utf-8", errors="ignore")
        except Exception:
            return None

    def _resolve_dds_streams(self, raw_dds_path: str) -> list[str]:
        norm = normalize_pak_path(raw_dds_path)
        if not norm:
            return []
        if not norm.endswith(".dds"):
            base, _ = norm.rsplit(".", 1) if "." in norm else (norm, "")
            norm = f"{base}.dds"
        if self.pak_repo.exists(norm):
            return [norm]
        streams: list[str] = []
        for idx in range(16):
            mip = f"{norm}.{idx}"
            if self.pak_repo.exists(mip):
                streams.append(mip)
            elif idx > 0 and streams:
                break
        return streams

    def _resolve_asset_root_and_cdf(
        self,
        vehicle_record: dict[str, Any],
    ) -> tuple[str, str | None, str, list[str]]:
        """Locate (asset_root, base_cdf_path, variant_stem, warnings)."""
        warnings: list[str] = []
        vtag = str(vehicle_record.get("vehicle_tag") or vehicle_record.get("tag") or "").strip()
        stem = re.sub(r"_hull\d*$", "", vtag, flags=re.I)
        stem_low = stem.lower()
        stem_norm = _norm_token(stem)
        vclass = str(
            vehicle_record.get("vehicle_class")
            or (vehicle_record.get("vehicle_fields") or {}).get("vehicleclass")
            or ""
        ).strip().lower()

        asset_root = ""
        preferred_cdf: str | None = None

        # 1. Verified explicit alias map
        def _dir_has_models(dir_vp: str) -> bool:
            entries = self.pak_repo.find(prefix=f"{dir_vp}/")
            return any(
                (e.name.endswith(".cdf") or e.name.endswith(".cga")) and "/cutscene/" not in e.name
                for e in entries
            )

        if vtag in _VEHICLE_ALIASES:
            alias_root, alias_cdf = _VEHICLE_ALIASES[vtag]
            if _dir_has_models(alias_root):
                asset_root = alias_root
                if alias_cdf and self.pak_repo.exists(f"{alias_root}/{alias_cdf}"):
                    preferred_cdf = f"{alias_root}/{alias_cdf}"

        # 2. Catalog asset_root_hint
        if not asset_root:
            hint = normalize_pak_path(str(vehicle_record.get("asset_root_hint") or "")).rstrip("/")
            if hint and _dir_has_models(hint):
                asset_root = hint

        # 3. Direct class/stem directory
        if not asset_root and vclass:
            cand = f"objects/vehicles/{vclass}/{stem_low}"
            if _dir_has_models(cand):
                asset_root = cand

        # 4. Normalized directory or material/CDF match across objects/vehicles/
        if not asset_root:
            for d in self._get_vehicle_dirs():
                if _norm_token(d.split("/")[-1]) == stem_norm and _dir_has_models(d):
                    asset_root = d
                    break

        if not asset_root:
            all_cdfs = self.pak_repo.find(prefix="objects/vehicles/", suffix=".cdf")
            for e in all_cdfs:
                if "/cutscene/" in e.name or "vehicles_common" in e.name:
                    continue
                if stem_norm and stem_norm in _norm_token(e.name.rsplit("/", 1)[-1]):
                    cand_dir = "/".join(e.name.split("/")[:4])
                    if _dir_has_models(cand_dir):
                        asset_root = cand_dir
                        preferred_cdf = e.name
                        break

        if not asset_root:
            all_mtls = self.pak_repo.find(prefix="objects/vehicles/", suffix=".mtl")
            for e in all_mtls:
                if f"/materials/{stem_low}/" in e.name or f"/materials/skin_{stem_low}_" in e.name:
                    cand_dir = "/".join(e.name.split("/")[:4])
                    if _dir_has_models(cand_dir):
                        asset_root = cand_dir
                        break

        if not asset_root:
            # Final fallback: check skin GeometrySubstitutions in vehicle_record
            for sk in vehicle_record.get("skins", []) or []:
                for sub in sk.get("geometry_substitutions", []) or []:
                    for k in ("normal", "target", "damaged", "destroyed"):
                        p = normalize_pak_path(str(sub.get(k) or ""))
                        if p.startswith("objects/vehicles/") and "vehicles_common" not in p:
                            asset_root = "/".join(p.split("/")[:4])
                            break
                    if asset_root:
                        break
                if asset_root:
                    break

        if not asset_root:
            warnings.append(f"未能在 PAK 索引中定位 {vtag} 的车辆资源根目录。")
            return f"objects/vehicles/{vclass or 'unknown'}/{stem_low}", None, stem_low, warnings

        # Pick best base CDF inside asset_root
        if not preferred_cdf:
            cdfs = [
                e.name
                for e in self.pak_repo.find(prefix=f"{asset_root}/", suffix=".cdf")
                if "/cutscene/" not in e.name and "/skingeometry/" not in e.name
            ]
            # Filter out auxiliary sub-CDFs (sideskirt, phys, chain, antenna, etc.)
            top_cdfs = [
                c
                for c in cdfs
                if c.count("/") == 4
                and not any(
                    Path(c).name.startswith(pfx)
                    for pfx in ("sideskirt", "phys", "chain", "antenna", "cage_", "g_")
                )
                and "_skinned" not in Path(c).stem
            ]
            pool = top_cdfs or cdfs
            if pool:
                def _cdf_score(cdf_vp: str) -> tuple[int, int, str]:
                    fn = Path(cdf_vp).stem.lower()
                    score = 0
                    if "--" in fn:
                        score += 50
                        sv = fn.split("--", 1)[1]
                        sv_norm = _norm_token(sv)
                        if sv == stem_low or (stem_norm and sv_norm == stem_norm):
                            score += 250
                        elif stem_low in sv or (stem_norm and stem_norm in sv_norm):
                            score += 120
                    if stem_low in fn or (stem_norm and stem_norm in _norm_token(fn)):
                        score += 100
                    if _CDF_SKIN_RE.search(fn):
                        score -= 120
                    return (-score, len(fn), cdf_vp)

                preferred_cdf = sorted(pool, key=_cdf_score)[0]

        variant_stem = stem_low
        if preferred_cdf:
            cdf_stem = Path(preferred_cdf).stem.lower()
            if "--" in cdf_stem:
                variant_stem = cdf_stem.split("--", 1)[1]
        if vtag == "FV4201-Mk11_Hull01":
            variant_stem = "chieftainmk11"
        elif vtag == "T-62M_Hull01":
            variant_stem = "t-62m"
        return asset_root, preferred_cdf, variant_stem, warnings

    def _resolve_configuration(
        self,
        vehicle_record: dict[str, Any],
        skin_tag: str,
        module_tags: Sequence[str] | None,
        *,
        module_only: bool = False,
    ) -> dict[str, Any]:
        return self._configuration_from_rules(vehicle_record, skin_tag, module_tags,
                                              self._get_native_rules(), module_only)

    @staticmethod
    def preview_inputs(vehicle_tag, mode, skin_tag, module_tags, vehicle_record=None):
        """Use the same effective choices as resolve(), even for bare API calls."""
        vehicle = vehicle_record or _preview_catalog().get(vehicle_tag, {"vehicle_tag": vehicle_tag})
        cfg = AssetResolver._configuration_from_rules(
            vehicle, skin_tag, list(module_tags or []), _native_config(), mode == "armor")
        # Wreck-only skin replacements, retirements and explicit extras remain
        # independent. Never put an ordinary repaint in the model identity.
        if mode == "armor" or not (
            (vehicle_tag, skin_tag) in _WRECK_SKIN_ADDITIONS
            or any(s["_is_skin"] == "1" and (
                s["damaged"] or s["destroyed"] or s["replace"] or s["normal"].endswith("emptygeo.cgf")
            ) for s in cfg["substitutions"])
            or ((cfg["nr_veh"].get("remove_components") or {}).get("skin_remove") or {}).get(skin_tag)
        ):
            skin_tag = "__default__"
        return skin_tag, sorted(set(cfg["active_modules"]))

    @staticmethod
    def _configuration_from_rules(
        vehicle_record: dict[str, Any], skin_tag: str, module_tags: Sequence[str] | None,
        nr: dict[str, Any], module_only: bool,
    ) -> dict[str, Any]:
        """Determine active modules, forced LinkType=0 modules, substitutions, and honest C-class warnings."""
        vtag = str(vehicle_record.get("vehicle_tag") or vehicle_record.get("tag") or "").strip()
        modules = list(vehicle_record.get("modules", []) or [])
        mod_by_tag = {str(m.get("tag")): m for m in modules if m.get("tag")}
        skins = list(vehicle_record.get("skins", []) or [])
        skin_by_tag = {str(s.get("skin_tag")): s for s in skins if s.get("skin_tag")}

        warnings: list[str] = []
        active: list[str] = []
        active_set: set[str] = set()

        def _add_active(tag: str) -> None:
            if tag and tag not in active_set:
                active_set.add(tag)
                active.append(tag)

        if module_tags is None:
            seen_wg: set[str] = set()
            # Default modules take priority within mutually exclusive weapon groups.
            for m in modules:
                if m.get("disabled"):
                    continue
                if m.get("is_default") or m.get("default"):
                    wg = m.get("weapon_group")
                    if wg:
                        if wg in seen_wg:
                            continue
                        seen_wg.add(str(wg))
                    _add_active(str(m["tag"]))
            for m in modules:
                if m.get("disabled"):
                    continue
                if m.get("native_installed"):
                    wg = m.get("weapon_group")
                    if wg and str(wg) in seen_wg:
                        continue
                    if wg:
                        seen_wg.add(str(wg))
                    _add_active(str(m["tag"]))
        else:
            seen_wg_explicit: dict[str, str] = {}
            for raw_tag in module_tags:
                t = str(raw_tag).strip()
                if not t:
                    continue
                m = mod_by_tag.get(t)
                wg = m.get("weapon_group") if m else None
                if wg:
                    wg_str = str(wg)
                    if wg_str in seen_wg_explicit:
                        warnings.append(
                            f"互斥武器组 {wg_str} 同时收到多个选择，保留 {t} 并忽略 {seen_wg_explicit[wg_str]}。"
                        )
                        active = [x for x in active if x != seen_wg_explicit[wg_str]]
                        active_set.discard(seen_wg_explicit[wg_str])
                    seen_wg_explicit[wg_str] = t
                _add_active(t)
            # Keep base B modules unless superseded by an exclusive weapon group choice.
            for m in modules:
                if m.get("disabled"):
                    continue
                if (m.get("classification_code") == "B" and not m.get("selection_review_pending")
                        and (m.get("is_default") or m.get("default"))):
                    wg = m.get("weapon_group")
                    if wg and str(wg) in seen_wg_explicit:
                        continue
                    _add_active(str(m["tag"]))

        # Skin resolution and LinkType=0/1/2 forced & linked modules
        norm_skin_tag = skin_tag or "__default__"
        skin_rec = skin_by_tag.get(norm_skin_tag)
        if norm_skin_tag != "__default__" and skin_rec is None:
            warnings.append(f"未在车辆目录找到涂装 {norm_skin_tag}，按默认涂装处理。")

        nr_veh = (nr.get("vehicles") or {}).get(vtag) or {}
        nr_linked = nr_veh.get("linked_bundles") or {}

        forced_modules: list[str] = []
        if skin_rec and not skin_rec.get("is_default_skin"):
            for fm in skin_rec.get("forced_modules", []) or []:
                fm_s = str(fm).strip()
                if fm_s and fm_s not in forced_modules:
                    forced_modules.append(fm_s)
                    _add_active(fm_s)
            for fm in _SKIN_LINK0_RULES.get(f"{vtag}::{norm_skin_tag}", []):
                if fm not in forced_modules:
                    forced_modules.append(fm)
                    _add_active(fm)
            for lb in nr_linked.get(norm_skin_tag, []) or []:
                fm = str(lb.get("bundle") or "").strip()
                if fm and int(lb.get("link_type", 0)) == 0 and fm not in forced_modules:
                    forced_modules.append(fm)
                    _add_active(fm)

        if module_only and skin_rec:
            blocked = set(skin_rec.get("excluded_modules") or ()) - set(forced_modules)
            active = [t for t in active if t not in blocked]
            active_set = set(active)
            # Retain equipped modules and their recursive rules, but never apply
            # the paint's own CDF/CGF substitutions or component removals.
            skin_rec = None

        # Mirrors the workbench's exclusive selection, even for an API request
        # carrying a visible choice displaced by a forced, non-visual skin slot.
        pinned_groups = {
            mod_by_tag[t]["weapon_group"] for t in forced_modules
            if mod_by_tag.get(t, {}).get("weapon_group")
        }
        if pinned_groups:
            active = [t for t in active if t in forced_modules or
                      mod_by_tag.get(t, {}).get("weapon_group") not in pinned_groups]
            active_set = set(active)

        if vtag in REQUIRED_VARIANT_GROUPS:
            # A forced skin wins. Both Object 225 options are listed as stock,
            # but only the exhaust was installed in the recorded configuration.
            default_tag, variants = REQUIRED_VARIANT_GROUPS[vtag]
            chosen = next((t for t in forced_modules if t in variants), None)
            if chosen is None:
                chosen = next((str(t).strip() for t in reversed(module_tags or [])
                               if str(t).strip() in variants), default_tag)
            active = [t for t in active if t not in variants or t == chosen]
            active_set = set(active)
            _add_active(chosen)

        # Only ForceGrantAndEquip (0) equips another module. DependsOnToEquip
        # (1) is a requirement and ForceGrant (2) grants availability, not an
        # equipped mesh. Walk newly forced modules too; _add_active breaks cycles.
        active_index = 0
        while active_index < len(active):
            t = active[active_index]
            active_index += 1
            rule = _NON_SKIN_MODULE_RULES.get(f"{vtag}::{t}")
            if rule:
                for fm in rule.get("force", []):
                    if fm not in forced_modules:
                        forced_modules.append(fm)
                        _add_active(fm)
            for lb in nr_linked.get(t, []) or []:
                fm = str(lb.get("bundle") or "").strip()
                ltype = int(lb.get("link_type", -1))
                if not fm:
                    continue
                if ltype == 0:
                    if fm not in forced_modules:
                        forced_modules.append(fm)
                        _add_active(fm)
        for t in active:
            for lb in nr_linked.get(t, []) or []:
                if int(lb.get("link_type", -1)) == 1 and lb.get("bundle") not in active_set:
                    warnings.append(f"模块 {t} 的装备依赖 {lb.get('bundle')} 未选中；未自动装备依赖部件。")

        # Build confirmation summary, native RemoveComponents, GeometrySubstitutions & role gating
        a_mods: list[str] = []
        b_mods: list[str] = []
        c_mods: list[str] = []
        removed_components: set[str] = set()
        substitutions: list[dict[str, str]] = []

        nr_rem = nr_veh.get("remove_components") or {}
        if module_tags is None and vtag not in MODEL_GROUPS:
            for rc in nr_rem.get("default_remove") or []:
                removed_components.update(_norm_comp_tokens(str(rc)))
        nr_mod_rem = nr_rem.get("module_remove") or {}
        # A hidden, fixed stock module can still remove original components.
        # The workbench omits review-only tags from its explicit request. Apply
        # just the matching stock removals without exposing or selecting it.
        stock_removals = set(nr_rem.get("default_remove") or ())
        if stock_removals:
            for m in modules:
                if (m.get("classification_code") == "B" and m.get("selection_review_pending")
                        and m.get("is_default") and m.get("native_installed")
                        and not m.get("weapon_group") and not m.get("disabled")
                        and m["tag"] not in active_set):
                    for rc in stock_removals.intersection(nr_mod_rem.get(m["tag"]) or ()):
                        removed_components.update(_norm_comp_tokens(str(rc)))
        nr_skin_rem = nr_rem.get("skin_remove") or {}
        nr_mod_subs = nr_veh.get("non_skin_geometry_substitutions") or {}
        active_set = set(active)

        def _norm_sub_entry(sub_raw: dict[str, Any], is_skin: bool = False) -> dict[str, str]:
            raw_part = str(sub_raw.get("part") or sub_raw.get("part_name") or "").strip()
            raw_target = str(sub_raw.get("target") or "").strip()
            raw_replace = str(sub_raw.get("geometry_to_replace") or sub_raw.get("replace") or "").strip()
            if not raw_part and raw_target and "/" not in raw_target and "\\" not in raw_target and "." not in raw_target:
                raw_part = raw_target
            elif not raw_replace and raw_target and ("/" in raw_target or "\\" in raw_target or "." in raw_target):
                raw_replace = raw_target
            return {
                "component": str(sub_raw.get("component") or "").strip(),
                "part": raw_part,
                "normal": _strip_gamesdk_prefix(str(sub_raw.get("normal") or sub_raw.get("geometry") or "")),
                "damaged": _strip_gamesdk_prefix(str(sub_raw.get("damaged") or sub_raw.get("damaged_geometry") or "")),
                "destroyed": _strip_gamesdk_prefix(str(sub_raw.get("destroyed") or sub_raw.get("destroyed_geometry") or "")),
                "empty": _strip_gamesdk_prefix(str(sub_raw.get("empty") or "")),
                "replace": _strip_gamesdk_prefix(raw_replace),
                "material": _strip_gamesdk_prefix(str(sub_raw.get("material") or "")),
                "_is_skin": "1" if is_skin else "0",
            }

        for t in active:
            m = mod_by_tag.get(t, {})
            code = str(m.get("classification_code") or "")
            if not code:
                if (
                    t in _BOXER_RIWP_WEAPON_MAP
                    or f"{vtag}::{t}" in _NON_SKIN_MODULE_RULES
                    or t in nr_mod_subs
                    or t in nr_mod_rem
                    or t == "AMX-30B2-Brenus_Armor_ERA"
                ):
                    code = "A"
                else:
                    code = "C"
            if code == "A":
                a_mods.append(t)
            elif code == "B":
                b_mods.append(t)
            else:
                c_mods.append(t)
                has_rule = (f"{vtag}::{t}" in _NON_SKIN_MODULE_RULES) or (t in nr_mod_subs) or (t in nr_mod_rem)
                if not has_rule and not (m.get("is_default") or m.get("default")):
                    warnings.append(
                        f"模块 {t} 属于 C 类待确认项（未取得完整 XML 正文），未编造额外几何绑定。"
                    )

            for rc in nr_mod_rem.get(t) or []:
                removed_components.update(_norm_comp_tokens(str(rc)))
            for sub in nr_mod_subs.get(t) or []:
                substitutions.append(_norm_sub_entry(sub, is_skin=False))

            rule = _NON_SKIN_MODULE_RULES.get(f"{vtag}::{t}")
            if rule:
                for rc in rule.get("remove", []):
                    removed_components.update(_norm_comp_tokens(str(rc)))
                for sub in rule.get("subs", []):
                    substitutions.append(_norm_sub_entry(sub, is_skin=False))

        # Collect inactive upgrade substitution geometries so unequipped upgrade parts never leak in Step 7/12
        active_sub_geoms = {
            _strip_gamesdk_prefix(str(s.get(k) or ""))
            for s in substitutions
            for k in ("normal", "damaged", "destroyed")
            if s.get(k) and not str(s.get(k)).endswith("emptygeo.cgf")
        }
        inactive_upgrade_sub_geoms: set[str] = set()
        for mod_tag, subs_list in nr_mod_subs.items():
            if mod_tag not in active_set:
                for s in subs_list or []:
                    for k in ("normal", "damaged", "destroyed", "geometry", "damaged_geometry", "destroyed_geometry"):
                        gp = _strip_gamesdk_prefix(str(s.get(k) or ""))
                        if gp and gp not in active_sub_geoms and not gp.endswith("emptygeo.cgf"):
                            inactive_upgrade_sub_geoms.add(gp)
        for rule_key, rule in _NON_SKIN_MODULE_RULES.items():
            if rule_key.startswith(f"{vtag}::"):
                mod_tag = rule_key.split("::", 1)[1]
                if mod_tag not in active_set:
                    for s in rule.get("subs", []):
                        for k in ("normal", "damaged", "destroyed"):
                            gp = _strip_gamesdk_prefix(str(s.get(k) or ""))
                            if gp and gp not in active_sub_geoms and not gp.endswith("emptygeo.cgf"):
                                inactive_upgrade_sub_geoms.add(gp)

        # Native role-level default vs upgrade-only gating (71 vehicles upgrade leak guard)
        def_roles: dict[str, list[str]] = nr_veh.get("default_part_roles") or {}
        upg_parts_map: dict[str, dict[str, Any]] = nr_veh.get("upgrade_only_parts") or {}
        active_role_fields: dict[str, set[str]] = {
            role: {str(v) for v in vals}
            for role, vals in def_roles.items()
            if vals
        }
        inactive_upg_fields: dict[str, set[str]] = {}
        active_cannon_parts: list[str] = list(def_roles.get("CannonPart") or [])
        all_cannon_parts: set[str] = set(active_cannon_parts)
        for mtag, uinfo in upg_parts_map.items():
            flds = (uinfo or {}).get("fields") or {}
            if mtag in active_set:
                for fk, fv in flds.items():
                    if fv:
                        active_role_fields.setdefault(fk, set()).add(str(fv))
                        if fk == "CannonPart":
                            active_cannon_parts.append(str(fv))
                            all_cannon_parts.add(str(fv))
            else:
                for fk, fv in flds.items():
                    if fv:
                        inactive_upg_fields.setdefault(fk, set()).add(str(fv))
                        if fk == "CannonPart":
                            all_cannon_parts.add(str(fv))
        if vtag == "Object225_Hull01":
            role = next(_OBJ225_ROLES[t] for t in active if t in _OBJ225_ROLES)
            active_role_fields["CountermeasurePart"] = {role}
            inactive_upg_fields["CountermeasurePart"] = set(_OBJ225_ROLES.values()) - {role}
        # Also reflect explicit non-default CannonPart choice from decoded modules in vehicles_343
        explicit_cannons: list[str] = []
        for t in active:
            m = mod_by_tag.get(t) or {}
            cp = m.get("cannon_part") or ((upg_parts_map.get(t) or {}).get("fields") or {}).get("CannonPart")
            if cp and m.get("weapon_group"):
                explicit_cannons.append(str(cp))
        if STOCK_VISUAL_MODULES.get(vtag) in active_set and def_roles.get("CannonPart"):
            active_cannon_parts = list(def_roles["CannonPart"])
        elif explicit_cannons:
            active_cannon_parts = explicit_cannons
            if vtag in REQUIRED_VARIANT_GROUPS:
                active_role_fields["CannonPart"] = set(explicit_cannons)
                inactive_upg_fields["CannonPart"] = all_cannon_parts - set(explicit_cannons)

        # A complete alternative replaces just its own roles, leaving unrelated
        # equipment (e.g. a separately selected appearance upgrade) untouched.
        if vtag in MODEL_GROUPS:
            for option in MODEL_GROUPS[vtag]:
                if option not in active_set:
                    continue
                for field, role in mod_by_tag.get(option, {}).get("model_part_roles", {}).items():
                    if role:
                        active_role_fields[field] = {role}
                        inactive_upg_fields.setdefault(field, set()).discard(role)

        if skin_rec and not skin_rec.get("is_default_skin"):
            for rc in nr_skin_rem.get(norm_skin_tag) or []:
                removed_components.update(_norm_comp_tokens(str(rc)))
            sk_subs = list(skin_rec.get("geometry_substitutions") or [])
            # Supplement with native_rules_343 skin_geometry_substitutions (e.g. missing DestroyedGeometry/Material)
            nr_sk_subs = (nr_veh.get("skin_geometry_substitutions") or {}).get(norm_skin_tag) or []
            seen_sk_keys = {
                (_strip_gamesdk_prefix(str(s.get("normal") or s.get("geometry") or "")), str(s.get("target") or s.get("part") or "").lower())
                for s in sk_subs
            }
            for nsub in nr_sk_subs:
                nkey = (_strip_gamesdk_prefix(str(nsub.get("normal") or "")), str(nsub.get("target") or nsub.get("part") or "").lower())
                if nkey not in seen_sk_keys:
                    sk_subs.append(nsub)
            for sub in sk_subs:
                substitutions.append(_norm_sub_entry(sub, is_skin=True))
            eff = str(skin_rec.get("skin_effect_type") or "")
            if eff == "unconfirmed" and not sk_subs:
                warnings.append(
                    f"涂装 {norm_skin_tag} 为待确认项（未找到已解码涂装几何替换），将仅检查材质目录是否存在。"
                )

        return {
            "active_modules": active,
            "forced_modules": forced_modules,
            "a_modules": a_mods,
            "b_modules": b_mods,
            "c_modules": c_mods,
            "skin_record": skin_rec,
            "removed_components": removed_components,
            "substitutions": substitutions,
            "inactive_upgrade_sub_geoms": inactive_upgrade_sub_geoms,
            "active_role_fields": active_role_fields,
            "inactive_upg_fields": inactive_upg_fields,
            "active_cannon_parts": active_cannon_parts,
            "all_cannon_parts": all_cannon_parts,
            "nr_veh": nr_veh,
            "warnings": warnings,
        }

    def _node_world_matrices(self, vp: str) -> dict[str, list[float]]:
        from .geometry_converter import GeometryConverter
        if not vp or not self.pak_repo.exists(vp):
            return {}
        return {n["name"].strip().lower(): n["world_matrix"] for n in GeometryConverter.parse_cga_nodes(Path(vp), data=self.pak_repo.read_bytes(vp))}

    @staticmethod
    def _rigid_matrix(matrix: Sequence[float]) -> list[float]:
        # Strip exporter dummy scale, preserving the verified rotation and position.
        out = list(matrix)
        for col in range(3):
            scale = math.sqrt(sum(out[row * 4 + col] ** 2 for row in range(3)))
            if scale > 1e-8:
                for row in range(3):
                    out[row * 4 + col] /= scale
        return out

    def _parse_cdf(self, cdf_vp: str, _ancestors: frozenset[str] = frozenset()) -> tuple[str | None, str | None, list[dict[str, Any]]]:
        """Parse a .cdf -> (model_file_vp, model_material_hint, attachments)."""
        if cdf_vp in _ancestors:
            raise ValueError(f"Cyclic CDF attachment: {cdf_vp}")
        text = self._read_text(cdf_vp)
        if not text:
            return None, None, []
        try:
            root = ET.fromstring(text)
        except ET.ParseError:
            return None, None, []

        model_el = root.find("Model")
        model_file = normalize_pak_path(model_el.get("File", "")) if model_el is not None else ""
        model_mtl = normalize_pak_path(model_el.get("Material", "")) if model_el is not None else ""

        attachments: list[dict[str, Any]] = []
        for att in root.findall("./AttachmentList/Attachment"):
            binding = normalize_pak_path(att.get("Binding", ""))
            if not binding:
                continue
            aname = (att.get("AName") or "").strip()
            bone = (att.get("BoneName") or aname or "root").strip()
            pos_raw = (att.get("Position") or "0,0,0").split(",")
            rot_raw = (att.get("Rotation") or "1,0,0,0").split(",")
            try:
                pos = [float(x) for x in pos_raw[:3]] if len(pos_raw) >= 3 else [0.0, 0.0, 0.0]
                rot = [float(x) for x in rot_raw[:4]] if len(rot_raw) >= 4 else [1.0, 0.0, 0.0, 0.0]
            except ValueError:
                pos, rot = [0.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0]
            mat = _quat_pos_to_mat4(rot, pos)

            resolved_model = binding
            resolved_mtl = normalize_pak_path(att.get("Material", ""))
            child_atts: list[dict[str, Any]] = []
            if binding.endswith(".cdf"):
                c_model, c_mtl, child_atts = self._parse_cdf(binding, _ancestors | {cdf_vp})
                if c_model:
                    resolved_model = c_model
                if c_mtl and not resolved_mtl:
                    resolved_mtl = c_mtl

            attachments.append(
                {
                    "part_id": aname or bone or Path(resolved_model).stem,
                    "binding_path": binding,
                    "source_path": resolved_model,
                    "material_hint": resolved_mtl,
                    "parent_node": bone,
                    "transform_matrix": mat,
                }
            )
            child_nodes = self._node_world_matrices(resolved_model) if child_atts else {}
            for catt in child_atts:
                c_sp = normalize_pak_path(str(catt.get("source_path") or ""))
                if not c_sp or c_sp == resolved_model:
                    continue
                from .geometry_converter import _mat4_mul, _IDENTITY_4X4 as _IDENTITY4
                child_mat = catt.get("transform_matrix") or list(_IDENTITY4)
                if all(abs(a - b) < 1e-5 for a, b in zip(child_mat, _IDENTITY4)):
                    child_mat = child_nodes.get(str(catt.get("parent_node", "")).lower(), child_mat)
                attachments.append(
                    {
                        "part_id": f"{aname or bone}_{catt.get('part_id') or Path(c_sp).stem}",
                        "binding_path": catt.get("binding_path") or c_sp,
                        "source_path": c_sp,
                        "material_hint": catt.get("material_hint") or resolved_mtl,
                        "parent_node": bone,
                        "transform_matrix": _mat4_mul(mat, self._rigid_matrix(child_mat)),
                    }
                )
        return (model_file or None), (model_mtl or None), attachments

    def _parse_cdf_sockets(self, cdf_vp: str) -> list[dict[str, Any]]:
        """Parse empty-Binding Attachment sockets (e.g. radar_socket01) from a .cdf."""
        text = self._read_text(cdf_vp)
        if not text:
            return []
        try:
            root = ET.fromstring(text)
        except ET.ParseError:
            return []
        sockets: list[dict[str, Any]] = []
        for att in root.findall("./AttachmentList/Attachment"):
            binding = normalize_pak_path(att.get("Binding", ""))
            if binding:
                continue
            aname = (att.get("AName") or "").strip()
            bone = (att.get("BoneName") or aname or "root").strip()
            pos_raw = (att.get("Position") or "0,0,0").split(",")
            rot_raw = (att.get("Rotation") or "1,0,0,0").split(",")
            try:
                pos = [float(x) for x in pos_raw[:3]] if len(pos_raw) >= 3 else [0.0, 0.0, 0.0]
                rot = [float(x) for x in rot_raw[:4]] if len(rot_raw) >= 4 else [1.0, 0.0, 0.0, 0.0]
            except ValueError:
                pos, rot = [0.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0]
            sockets.append(
                {
                    "part_id": aname or bone,
                    "parent_node": bone,
                    "transform_matrix": _quat_pos_to_mat4(rot, pos),
                }
            )
        return sockets

    @staticmethod
    def _is_skin_only_file(
        vp: str,
        veh_stem: str = "",
        variant_stem: str = "",
        in_cdf: bool = False,
    ) -> bool:
        low = vp.lower()
        for m in _SKIN_FILE_MARKERS:
            if m == "camonet" and in_cdf:
                continue
            if m in low:
                m_clean = m.strip("_/")
                if m_clean and (m_clean in veh_stem or m_clean in variant_stem):
                    continue
                return True
        if (
            re.search(r"_sf(?:_|\.)", low)
            and "sf" not in veh_stem
            and "sf" not in variant_stem
        ):
            return True
        if (
            "t-55-enigma" in low
            and "enigma" not in veh_stem
            and "enigma" not in variant_stem
        ):
            return True
        return False

    def _pick_sub_geom(self, sub: dict[str, str], mode: ExtractMode) -> str:
        if mode == "wreck":
            for k in ("destroyed", "damaged"):
                val = _strip_gamesdk_prefix(sub.get(k) or "")
                if val and (val.endswith("emptygeo.cgf") or self.pak_repo.exists(val)):
                    return val
            if sub.get("_is_skin") == "1":
                norm_val = _strip_gamesdk_prefix(sub.get("normal") or "")
                if norm_val.endswith("emptygeo.cgf"):
                    return norm_val
                return ""
        val = _strip_gamesdk_prefix(sub.get("normal") or "")
        return val

    @staticmethod
    def _is_physics_proxy_only_meta(meta: dict[str, Any]) -> bool:
        """Return True for a root + $physics_proxy-only node hierarchy.

        This node-name heuristic does not prove that the asset lacks a render
        mesh; use _is_collision_only_geometry_meta for that distinction.
        """
        nodes = [str(n).lower() for n in (meta.get("nodes") or [])]
        if len(nodes) < 2:
            return False
        children = nodes[1:]
        return any("$physics_proxy" in n for n in children) and all(
            "$physics_proxy" in n or n.startswith("$lod") for n in children
        )

    @staticmethod
    def _is_collision_only_geometry_meta(meta: dict[str, Any]) -> bool:
        """Return True only for a valid CryEngine asset with no render-mesh stream."""
        return bool(meta.get("has_cry_chunks")) and not bool(meta.get("has_render_mesh"))

    @staticmethod
    def _active_variant_tokens(veh_stem: str, variant_stem: str) -> set[str]:
        tokens: set[str] = set()
        for raw in (veh_stem, variant_stem):
            if not raw:
                continue
            low = raw.lower()
            tokens.add(low)
            nt = _norm_token(low)
            if nt:
                tokens.add(nt)
            for sub in re.split(r"[-_\s]+", low):
                if not sub:
                    continue
                if sub in {"140", "120", "152", "155", "t40", "hifv", "mk11", "agds", "pz87", "slep", "revo", "azur", "atdu", "btn"} or len(sub) >= 4:
                    tokens.add(sub)
        for compound, extra in (
            ("challenger1hussein", "hussein"),
            ("challenger1falcon", "falcon"),
            ("leopard2pz87", "pz87"),
            ("leopard2a4revo", "revo"),
            ("merkava4m", "merkava4m"),
            ("chieftainmk11", "mk11"),
            ("kastet", "ztm-1"),
            ("zubr-psp", "spike"),
            ("agds", "oerlikon35mm"),
        ):
            if compound in (variant_stem or "").lower() or compound in (veh_stem or "").lower():
                tokens.add(extra)
        if "zubr" in (veh_stem or "").lower() and (variant_stem or "").lower() == "atgm":
            tokens.add("spike")
        return tokens

    @staticmethod
    def _is_foreign_sibling_variant(
        vp: str,
        veh_stem: str,
        variant_stem: str,
        sibling_variants: set[str],
        extra_active_tokens: set[str] | None = None,
    ) -> bool:
        """Return True when a file in a shared vehicle directory belongs to a different sibling variant."""
        fn = Path(vp).stem.lower().strip()
        active_tokens = AssetResolver._active_variant_tokens(veh_stem, variant_stem)
        if extra_active_tokens:
            active_tokens.update(extra_active_tokens)
        if variant_stem == "rh202" and "atgm" in fn:
            return True
        if "_40mm_" in fn and "t40" not in variant_stem and "t40" not in veh_stem and "leclerc" in fn:
            return True
        if ("_upgrade" in fn or "02upgrade" in fn) and "upgrade" not in variant_stem and "upgrade" not in veh_stem and "tiran6" not in fn:
            return True
        dir_stem = Path(vp).parent.name.lower()
        specific_active = [
            t
            for t in active_tokens
            if len(t) >= 3 and t not in {"hull", "tank", "main"} and not (t == dir_stem and t != variant_stem)
        ]
        for sib in sibling_variants:
            if not sib or len(sib) < 2:
                continue
            sib_norm = _norm_token(sib)
            if any(sib == act or sib in act or sib_norm == act for act in active_tokens):
                continue
            # Never reject a file tagged with the active vehicle's own variant token (e.g. m1a1_turret_agds, xm1a3_cannonbase_m1a2_xm360e1)
            if any(
                t not in sib
                and sib not in t
                and f"{t}-{sib}" not in fn
                and re.search(rf"{'(?:^|[_-])' if t != dir_stem else '[_-]'}{re.escape(t)}(?:[_-]|$)", fn)
                for t in specific_active
            ):
                continue
            if re.search(rf"(?:^|[_-]){re.escape(sib)}(?:[_-]|$)", fn):
                return True
        return False

    @staticmethod
    def _cga_world_pos(meta: dict[str, Any], node_low: str) -> list[float]:
        np = meta.get("node_parent") or {}
        pos_m = meta.get("node_pos_m") or {}
        cur: str | None = node_low
        tot = [0.0, 0.0, 0.0]
        seen: set[str] = set()
        while cur and cur not in seen:
            seen.add(cur)
            p = pos_m.get(cur)
            if p:
                tot = [tot[i] + p[i] for i in range(3)]
            cur = np.get(cur)
        return tot

    def _should_reanchor_world_baked_cgf(
        self,
        vp: str,
        anchor: str,
        anchor_meta: dict[str, Any],
    ) -> bool:
        """Detect vehicle-world pre-baked CGFs attached to non-zero CGA nodes (preventing 2x translation)."""
        if not vp.endswith(".cgf") or anchor.lower() in ("root", "hull"):
            return False
        if anchor.lower() == "smoke_caps" and vp in {
                "objects/vehicles/lt/pl-01/pl-01_smokecaps_turret.cgf",
                "objects/vehicles/lt/pl-01/pl-01_th4_smokecaps_turret_th4.cgf"}:
            # The absolute-looking local Z is relative to the turret. Vanguard
            # supplies this anchor explicitly through its skin substitution.
            return False
        cw = self._cga_world_pos(anchor_meta, anchor.lower())
        if max(abs(cw[0]), abs(cw[1]), abs(cw[2])) <= 0.3:
            return False
        meta = self._get_cry_meta(vp)
        if self._is_physics_proxy_only_meta(meta):
            return False
        bb = meta.get("bbox_m")
        visible_positions = {
            name: pos for name, pos in (meta.get("node_pos_m") or {}).items()
            if not name.startswith("$")
        }
        lpos_max = max(
            (max(abs(x) for x in pos) for pos in visible_positions.values()),
            default=0.0,
        )
        if "_nodest" in Path(vp).stem.lower():
            return False
        if any(sum(cw[i] * pos[i] for i in range(3)) < -0.35 for pos in visible_positions.values()):
            return False
        if lpos_max >= 0.35:
            # An X/Y offset alone does not make a vehicle-world mesh. AMX-50's
            # barrel and Centauro's APS have near-zero source Z, while their
            # authored sockets are >1 m above it. Dropping the socket puts
            # them at ground level. Check the complete frame before the old
            # offset heuristic; other world-baked cases retain their path.
            if (bb and cw[2] > 1.0 and max(abs(bb[0][2]), abs(bb[1][2])) < 0.5
                    and max((abs(m[11]) for name, m in self._node_world_matrices(vp).items()
                             if not name.startswith("$")), default=0.0) < 0.5):
                return False
            # A mesh may contain the socket's local transform, relative to its
            # turret (Type96 ERA). The builders cancel that duplication; it is
            # not a vehicle-world transform and must retain the CGA anchor.
            anchor_local = (anchor_meta.get("node_pos_m") or {}).get(anchor.lower())
            if anchor_local and any(
                math.dist([matrix[3], matrix[7], matrix[11]], anchor_local) < 0.08
                for name, matrix in self._node_world_matrices(vp).items()
                if not name.startswith("$")
            ):
                return False
            return True
        if lpos_max >= 0.1 or not bb:
            return False
        cx, cy, cz = ((bb[0][i] + bb[1][i]) * 0.5 for i in range(3))
        full_hull = bb[0][0] < -1.0 and bb[1][0] > 1.0 and bb[0][2] > 0.5 and (bb[1][1] - bb[0][1]) > 4.0
        same_axis = sum(
            1 for idx_a, (c_w, c_b) in enumerate(zip(cw, (cx, cy, cz)))
            if abs(c_w) > 0.4 and abs(c_b) > 0.6 and c_w * c_b > 0.4 and bb[0][idx_a] * bb[1][idx_a] > 0.0
        )
        world_baked = (cw[2] >= 1.48 and bb[0][2] >= 1.48) or same_axis >= 2
        return full_hull or world_baked

    def _is_baked_world_cgf(self, vp: str) -> bool:
        """True when a non-proxy CGF is modeled at baked vehicle coordinates rather than local origin."""
        meta = self._get_cry_meta(vp)
        if self._is_physics_proxy_only_meta(meta):
            return False
        bb = meta.get("bbox_m")
        if not bb:
            return False
        cx = abs((bb[0][0] + bb[1][0]) * 0.5)
        cy = abs((bb[0][1] + bb[1][1]) * 0.5)
        cz = abs((bb[0][2] + bb[1][2]) * 0.5)
        return max(cx, cy, cz) > 0.45 or (bb[1][2] - bb[0][2] > 0.25 and bb[0][2] > 0.05)

    def _infer_anchor_and_category(
        self,
        vp: str,
        node_set: set[str],
        atgm_mount_node: str | None = None,
    ) -> tuple[str | None, str]:
        """Infer CGA anchor node and part category from CryEngine vehicle filename conventions."""
        stem = Path(vp).stem.lower().strip()
        stem_clean = re.sub(r"(_damaged|_broken)$", "", stem)

        source_key = normalize_pak_path(vp)
        source_anchor = _SOURCE_ATTACHMENT_ANCHORS.get(source_key)
        if source_anchor in node_set:
            return source_anchor, _SOURCE_ATTACHMENT_CATEGORIES.get(source_key, "attachment")

        # Taifun's missile01..04 are children of cannonbase02. The launcher CGFs
        # omit the numeric suffix, but their tube mouths match those child
        # sockets in the second weapon's frame, not the primary autocannon frame.
        if normalize_pak_path(vp).startswith("objects/vehicles/afv/taifun-vdv/"):
            launcher_anchor = {
                "taifun-vdv_cannon_launcher": "cannon02",
                "taifun-vdv_cannonbase_launcher": "cannonbase02",
            }.get(stem_clean)
            if launcher_anchor in node_set:
                return launcher_anchor, "cannon"

        # VBL Ingwe's ATGM is its primary weapon, not a second launcher.
        # Both rigid pieces have authored primary cannon/cannonbase sockets.
        if vp.startswith("objects/vehicles/afv/vbl/"):
            for role in ("cannonbase", "cannon"):
                if stem_clean == f"vblswb_{role}_atgm" and role in node_set:
                    return role, "cannon"

        if "sight_gunner" in stem_clean or "sightgunner" in stem_clean or "sight_commander" in stem_clean:
            for s_key in ("sight_gunner", "sightgunner", "sight_commander"):
                if s_key in stem_clean and s_key in node_set and not self._is_physics_proxy_only_meta(self._get_cry_meta(vp)):
                    return s_key, "attachment"
            return None, "attachment"

        if "--lattice" in stem_clean or stem_clean.endswith("_lattice"):
            return ("hull", "attachment") if ("hull" in node_set and self._is_baked_world_cgf(vp)) else (None, "attachment")

        if re.match(r"^object\d+$", stem_clean):
            return ("hull", "attachment") if ("hull" in node_set and self._is_baked_world_cgf(vp)) else (None, "attachment")

        if "_nodest_" in stem_clean or stem_clean.endswith("_nodest") or re.search(r"_nodest\d+_", stem_clean):
            m_nd_idx = re.search(r"_nodest(\d+)", stem_clean)
            nd_idx = m_nd_idx.group(1) if m_nd_idx else ""
            if "cannon02" in stem_clean:
                for nc in ("cannon02_nodest", "cannonbase02_nodest"):
                    if nc in node_set:
                        return nc, "nodest"
            if "cannon_atgm" in stem_clean or "_atgm" in stem_clean:
                for nc in ("cannon_atgm_nodest", "cannon02_nodest", "cannonbase02_nodest"):
                    if nc in node_set:
                        return nc, "nodest"
            for target_part, base_node in (
                ("cannonbase", "cannonbase_nodest"),
                ("turret", "turret_nodest"),
                ("hull", "hull_nodest"),
            ):
                if target_part in stem_clean:
                    cands_nd: list[str] = []
                    if nd_idx:
                        cands_nd.extend([f"{base_node}{nd_idx}", f"{base_node}{int(nd_idx):02d}"])
                    cands_nd.append(base_node)
                    for nc in cands_nd:
                        if nc in node_set:
                            return nc, "nodest"
            if "hull_nodest" in node_set and "turret" not in stem_clean and "cannonbase" not in stem_clean and "_atgm" not in stem_clean and "cannon02" not in stem_clean:
                return "hull_nodest", "nodest"
            return None, "nodest"

        m_era = re.search(r"_era(\d+)_(?:[a-z0-9-]+_)?(hull|turret|cannonbase)", stem_clean)
        if m_era:
            idx, region = m_era.group(1), m_era.group(2)
            for cand in (
                f"{region}_armor_era{idx}",
                f"{region}_armor_era{int(idx):02d}",
                f"{region}_era{idx}",
                f"{region}_era{int(idx):02d}",
            ):
                if cand in node_set:
                    return cand, "era"
            return None, "era"

        m_era_any = re.search(r"_era(\d+)(?:_|$)", stem_clean)
        if m_era_any and "_turret" not in stem_clean and "_hull" not in stem_clean and "_cannonbase" not in stem_clean:
            idx = m_era_any.group(1)
            for region in ("hull", "turret"):
                for cand in (
                    f"{region}_armor_era{idx}",
                    f"{region}_armor_era{int(idx):02d}",
                    f"{region}_era{idx}",
                    f"{region}_era{int(idx):02d}",
                ):
                    if cand in node_set:
                        return cand, "era"
            return None, "era"

        if ("_era_" in stem_clean or re.search(r"_era\d*$", stem_clean)) and "_cage" not in stem_clean and "_detachpart" not in stem_clean and "_detachedpart" not in stem_clean:
            region = "turret" if "_turret" in stem_clean else ("cannonbase" if "_cannonbase" in stem_clean else "hull")
            for cand in (f"{region}_armor_era", f"{region}_era", "era"):
                if cand in node_set:
                    return cand, "era"
            if "era_applique" in stem_clean and region in node_set and self._is_baked_world_cgf(vp):
                return region, "attachment"
            return None, "era"

        if "_cage" in stem_clean:
            m_cg = re.search(r"_cage(\d+)", stem_clean)
            idx = m_cg.group(1) if m_cg else "01"
            regs = [r for r in ("cannonbase", "turret", "hull") if f"_{r}" in stem_clean] or ["turret", "hull", "cannonbase"]
            for reg in regs:
                for cand in (
                    f"{reg}_armor_cage{idx}",
                    f"{reg}_armor_cage{int(idx):02d}",
                    f"{reg}_armor_cage01",
                    f"{reg}_armor_cage",
                    f"{reg}_cage{idx}",
                    f"{reg}_cage",
                ):
                    if cand in node_set:
                        return cand, "cage"
            for reg in regs:
                if reg in node_set and self._is_baked_world_cgf(vp):
                    return reg, "attachment"
            return None, "cage"

        if "_aps" in stem_clean:
            if "merkava4_aps2" in stem_clean and "turret_aps" in node_set:
                return "turret_aps", "aps"
            m_aps = re.search(r"_aps(\d+)", stem_clean)
            regs = [r for r in ("cannonbase02", "turret", "hull", "cannonbase") if f"_{r}" in stem_clean] or ["turret", "hull"]
            for reg in regs:
                cands_aps: list[str] = []
                if m_aps:
                    aps_idx = int(m_aps.group(1))
                    cands_aps.extend([
                        f"{reg}_aps{aps_idx}",
                        f"{reg}_aps{aps_idx:02d}",
                        f"{reg}_armor_aps{aps_idx}",
                        f"{reg}_armor_aps{aps_idx:02d}",
                    ])
                cands_aps.extend([
                    f"{reg}_aps",
                    f"{reg}_aps2",
                    f"{reg}_aps01",
                    f"{reg}_aps_hard",
                    f"{reg}_aps_soft",
                    f"{reg}_armor_aps",
                ])
                for cand in cands_aps:
                    if cand in node_set:
                        return cand, "aps"
            if "cannonbase02" in stem_clean and "cannonbase02" in node_set:
                return "cannonbase02", "aps"
            for reg in regs:
                if reg in node_set and self._is_baked_world_cgf(vp):
                    return reg, "attachment"
            return None, "aps"

        if any(k in stem_clean for k in ("spacedstock", "spasedstock", "spacestock", "_applique")):
            m_sp = re.search(r"(?:spacedstock|spasedstock|spacestock|applique)(\d+)", stem_clean)
            idx = m_sp.group(1) if m_sp else "01"
            regs = [r for r in ("cannonbase", "turret", "hull") if f"_{r}" in stem_clean] or ["hull", "turret", "cannonbase"]
            for reg in regs:
                for cand in (
                    f"{reg}_armor_spaced_stock{idx}",
                    f"{reg}_armor_spaced_stock{int(idx):02d}",
                    f"{reg}_armor_spaced_stock{int(idx)}",
                    f"{reg}_armor_spaced_stock01",
                    f"{reg}_armor_spaced_stock02",
                    f"{reg}_armor_spaced{idx}",
                    f"{reg}_armor_spaced",
                    f"{reg}_spaced_stock01",
                    f"{reg}_spacedstock",
                    f"{reg}_armor_applique{idx}",
                    f"{reg}_armor_applique",
                    f"{reg}_applique",
                    f"applique{idx}",
                    f"applique{int(idx):02d}",
                ):
                    if cand in node_set:
                        return cand, "attachment"
            for reg in regs:
                if reg in node_set:
                    return reg, "attachment"
            return None, "attachment"

        if "_sideskirt" in stem_clean or "sideskirt" in stem_clean:
            m_ss = re.search(r"sideskirts?(\d+)", stem_clean)
            reg = "turret" if "_turret" in stem_clean or "turret_sideskirt" in stem_clean else "hull"
            if m_ss:
                idx = m_ss.group(1)
                for cand in (
                    f"{reg}_sideskirt{idx}",
                    f"{reg}_sideskirt{int(idx):02d}",
                    f"{reg}_armor_sideskirt{idx}",
                    f"{reg}_armor_sideskirt{int(idx):02d}",
                    f"sideskirt{int(idx)}",
                    f"sideskirt{int(idx):02d}",
                ):
                    if cand in node_set:
                        return cand, "attachment"
                return None, "attachment"
            if reg == "turret":
                if "turret_sideskirt" in node_set:
                    return "turret_sideskirt", "attachment"
                if "turret" in node_set and self._is_baked_world_cgf(vp):
                    return "turret", "attachment"
                return None, "attachment"
            if "hull" in node_set:
                return "hull", "attachment"
            return None, "attachment"

        if "_smokecaps" in stem_clean or "_smocecaps" in stem_clean:
            m_sc_idx = re.search(r"_(?:smokecaps|smocecaps)(\d+)", stem_clean)
            sc_cands: list[str] = []
            if m_sc_idx:
                sci = m_sc_idx.group(1)
                sc_cands.extend([f"smoke_caps{sci}", f"smoke_caps{int(sci):02d}"])
            if "_hull" in stem_clean and "_turret" not in stem_clean:
                if "hull_smokecaps" in node_set:
                    return "hull_smokecaps", "attachment"
                if "smoke_caps" in node_set:
                    bb = self._get_cry_meta(vp).get("bbox_m")
                    if bb:
                        cy = abs((bb[0][1] + bb[1][1]) * 0.5)
                        cz = abs((bb[0][2] + bb[1][2]) * 0.5)
                        if cy < 0.5 and cz < 0.5:
                            return "smoke_caps", "attachment"
                return ("hull" if "hull" in node_set else None), "attachment"
            for cand in (*sc_cands, "smoke_caps", "smoke_grenade", "turret" if "_turret" in stem_clean else "hull"):
                if cand in node_set:
                    return cand, "attachment"
            return None, "attachment"

        m_ne = re.search(r"_(noeffect\d+)", stem_clean)
        if m_ne:
            if m_ne.group(1) in node_set:
                return m_ne.group(1), "attachment"
            if not self._is_baked_world_cgf(vp):
                return None, "attachment"

        if "_log_" in stem_clean and "log" in node_set:
            return "log", "attachment"

        if "_cable_" in stem_clean and "cable" in node_set:
            return "cable", "attachment"

        if "_noeffect" in stem_clean or "_fixedparts" in stem_clean or "_woodenlog" in stem_clean or "_misc" in stem_clean or stem_clean.endswith(("_misc", "hullmisc", "turretmisc")) or "_cable_" in stem_clean:
            for reg in ("cannonbase", "turret", "hull"):
                if f"_{reg}" in stem_clean or f"{reg}misc" in stem_clean:
                    for cand in (f"{reg}_misc", reg):
                        if cand in node_set:
                            return cand, "attachment"
            for cand in ("hull_misc", "turret_misc", "hull", "turret"):
                if cand in node_set:
                    return cand, "attachment"
            return None, "attachment"

        m_cdoor = re.search(r"(cannon_door\d+)$", stem_clean)
        if m_cdoor and m_cdoor.group(1) in node_set:
            return m_cdoor.group(1), "door"

        m_ht = re.search(r"_hatch(\d*)", stem_clean)
        if m_ht:
            idx = m_ht.group(1)
            regs = [r for r in ("cannonbase", "turret", "hull") if f"_{r}" in stem_clean] or ["turret", "hull", "cannonbase"]
            cands: list[str] = []
            if idx:
                cands.extend([f"hatch{idx}", f"hatch{int(idx):02d}"])
            cands.append("hatch")
            for reg in regs:
                cands.append(f"{reg}_hatch")
            for cand in cands:
                if cand in node_set:
                    return cand, "door"
            return None, "door"

        m_anim = re.search(r"_(animated\d+)$", stem_clean)
        if m_anim:
            return (m_anim.group(1) if m_anim.group(1) in node_set else None), "attachment"

        if "_detachpart" in stem_clean or "_detachedpart" in stem_clean:
            for reg in ("cannonbase", "cannon", "turret", "hull"):
                if f"_{reg}" in stem_clean and reg in node_set:
                    return reg, "attachment"
            if "hull" in node_set:
                return "hull", "attachment"
            return None, "attachment"

        m_ant = re.search(r"(?:^|_)antenna(\d*)", stem_clean)
        if m_ant:
            idx = m_ant.group(1)
            cands_ant = ([f"antenna{idx}", f"antenna{int(idx):02d}"] if idx else []) + ["antenna01", "turret", "hull"]
            for cand in cands_ant:
                if cand in node_set:
                    return cand, "attachment"
            return None, "attachment"

        if "_radar" in stem_clean:
            if "_target" in stem_clean:
                return None, "attachment"
            for cand in ("radar", "radar01", "turret_radar", "turret02", "turret", "hull"):
                if cand in node_set:
                    return cand, "attachment"
            return None, "attachment"

        if "_shellejector" in stem_clean or "_shellject" in stem_clean:
            for cand in ("shells_extractor", "turret", "cannonbase", "hull"):
                if cand in node_set:
                    return cand, "attachment"
            return None, "attachment"

        # Machineguns, coax guns, ammo belts, gun pods (must precede _cannon/_cannonbase/_turret)
        if (
            re.search(r"(?:^|_)(?:coax(?:gun)?|machinegun|machingun|belt|mgs?|pktm|guns?(?:0?\d)?)(?:_|\d|$)", stem_clean)
            and "gunner" not in stem_clean
        ):
            if "_cannonbase_" in stem_clean or stem_clean.endswith("_cannonbase"):
                for cand in ("cannonbase", "turret"):
                    if cand in node_set:
                        return cand, "ordnance"
            if "_cannon_" in stem_clean:
                for cand in ("cannon", "cannonbase"):
                    if cand in node_set:
                        return cand, "ordnance"
            if "_coax" in stem_clean:
                for cand in ("cannon02", "cannonbase02", "cannon", "turret"):
                    if cand in node_set:
                        return cand, "ordnance"
            if "guns02" in stem_clean and "turret02" in node_set:
                return "turret02", "ordnance"
            if stem_clean.endswith("_base") and "cannonbase02" in node_set:
                return "cannonbase02", "ordnance"
            meta = self._get_cry_meta(vp)
            bb = meta.get("bbox_m")
            if bb:
                ctr = [(bb[0][i] + bb[1][i]) * 0.5 for i in range(3)]
                if (abs(ctr[0]) > 0.7 or abs(ctr[2]) > 0.7) and "turret" in node_set:
                    if "_turret" in stem_clean or "cannon02" not in node_set or "pereh_machinegun" in stem_clean:
                        return "turret", "ordnance"
            for cand in ("cannon02", "cannonbase02", "turret_misc", "turret", "cannonbase", "hull"):
                if cand in node_set:
                    return cand, "ordnance"
            return None, "ordnance"

        # Launchers, launcher caps, missile mounts, ATGM launcher pods
        if "_misslemount" in stem_clean or "_missilemount" in stem_clean:
            mm_meta = self._get_cry_meta(vp)
            if not mm_meta.get("bbox_m") or self._is_physics_proxy_only_meta(mm_meta):
                return None, "ordnance"
            cands_mm = ["missilemount", "cannonbase02"] + (["turret"] if self._is_baked_world_cgf(vp) else [])
            for cand in cands_mm:
                if cand in node_set:
                    return cand, "ordnance"
            return None, "ordnance"

        if "brimstone_launcher" in stem_clean:
            for cand in ("cannon03_new", "cannonbase03", "cannon02", "turret"):
                if cand in node_set:
                    return cand, "ordnance"
        if "javeline_launcher" in stem_clean or "javelin_launcher" in stem_clean:
            for cand in ("cannon02", "cannonbase02", "turret"):
                if cand in node_set:
                    return cand, "ordnance"
        if "smoke_launcher" in stem_clean or "smokelauncher" in stem_clean:
            reg = "hull" if "_hull" in stem_clean else "turret"
            for cand in ("smoke_caps", reg):
                if cand in node_set:
                    return cand, "attachment"
            return None, "attachment"
        if "_launcher_basement" in stem_clean:
            for cand in ("cannonbase", "turret"):
                if cand in node_set:
                    return cand, "ordnance"
        if "_launcher_cannonbase" in stem_clean:
            for cand in ("cannonbase04", "cannonbase02", "cannonbase", "turret"):
                if cand in node_set:
                    return cand, "ordnance"
        if "launcher_sight" in stem_clean or "_piston" in stem_clean or "miscparts" in stem_clean or "staticparts" in stem_clean:
            if "_piston" in stem_clean:
                cands_ls = ["piston_turret"] + (["turret"] if self._is_baked_world_cgf(vp) else [])
            else:
                cands_ls = ["turret"]
            for cand in cands_ls:
                if cand in node_set:
                    return cand, "attachment"
            return None, "attachment"
        if "_cannon_atgm" in stem_clean or "_cannonatgm" in stem_clean or "_atgm_launcher" in stem_clean or "_launcher_atgm" in stem_clean or "_milan" in stem_clean or (
            re.search(r"(?:^|_)atgm(?:_|$)", stem_clean)
            and not re.search(r"(?:^|[_-])(?:missilecap|missile|missie|missle|rocket)\d*(?:_|\d|$)", stem_clean)
        ):
            if self._is_physics_proxy_only_meta(self._get_cry_meta(vp)):
                return None, "ordnance"
            if "pereh_" in stem_clean:
                prefer: tuple[str, ...] = ("cannon", "cannonbase", "turret")
            else:
                base_pref = ["cannon02", "cannonbase02", "additionalbarrel", "turret02", "cannonbase", "cannon", "turret"]
                if atgm_mount_node and atgm_mount_node in node_set:
                    prefer = (atgm_mount_node,) + tuple(x for x in base_pref if x != atgm_mount_node)
                else:
                    prefer = tuple(base_pref)
            for cand in prefer:
                if cand in node_set:
                    return cand, "ordnance"
            return None, "ordnance"
        if (
            re.search(r"(?:^|_)(?:launcher|launchercaps)(?:_|\d|$)", stem_clean)
            and not re.search(r"(?:^|[_-])(missilecap|missile|missie|missle|rocket)\d+(?:_|\.|$)", stem_clean)
        ):
            regs = [
                r
                for r in ("cannon02", "cannonbase02", "cannonbase", "cannon", "turret")
                if f"_{r}" in stem_clean
            ]
            if stem_clean.endswith("_turret_launcher") or "launchercaps" in stem_clean:
                cands = ["launchercaps", "launcher", "cannon02", "cannonbase02", "missilemount"]
                if self._is_baked_world_cgf(vp):
                    cands.append("turret")
            else:
                cands = (
                    [f"{r}" for r in regs]
                    if regs
                    else ["cannon02", "cannonbase02", "missilemount", "turret"]
                )
            for cand in cands:
                if cand in node_set:
                    return cand, "ordnance"
            return None, "ordnance"
        if stem_clean.endswith("_rockets") and "_cannon_" not in stem_clean and "_cannonbase_" not in stem_clean:
            for r in ("cannonbase", "cannon", "turret"):
                if f"_{r}" in stem_clean and r in node_set:
                    return r, "ordnance"
            return ("turret" if "turret" in node_set else None), "ordnance"

        # Numbered missiles, rockets, missile caps
        m_msl = re.search(
            r"(?:^|[_-])(missilecap|missile|missie|missle|rocket)(\d+)(?:_|\.|$)",
            stem_clean,
        ) or re.search(
            r"(?:^|[_-])(missile|missie|missle|rocket)(?:_[a-z0-9-]+)?_(\d+)$",
            stem_clean,
        )
        if m_msl:
            kind_tok, idx_str = m_msl.group(1), m_msl.group(2)
            idx_int = int(idx_str)
            if "javelin_missile" in stem_clean and "missile03" in node_set and idx_int in (1, 2):
                idx_int += 2
            if stem_clean.endswith("_front"):
                front_cand = f"missile{idx_int:02d}_front"
                return (front_cand if front_cand in node_set else None), "ordnance"
            prefixes = ["missilecap"] if kind_tok == "missilecap" else (["rocket", "missile"] if kind_tok == "rocket" else ["missile"])
            for pref in prefixes:
                for cand in (f"{pref}{idx_int}", f"{pref}{idx_int:02d}"):
                    if cand in node_set:
                        return cand, "ordnance"
            return None, "ordnance"

        # Unnumbered missile / rocket assets
        if re.search(r"(?:^|[_-])(?:missile|missie|missle|rocket)(?:_|$)", stem_clean):
            if self._is_physics_proxy_only_meta(self._get_cry_meta(vp)):
                return None, "ordnance"
            if "qn-502c" in stem_clean and "missile25" in node_set:
                return "missile25", "ordnance"
            for cand in ("missile01", "missile", "rocket01", "rocket"):
                if cand in node_set:
                    return cand, "ordnance"
            return None, "ordnance"

        if "_cannonbase" in stem_clean:
            m_cb = re.search(r"_(cannonbase\d+)(?:_|$)", stem_clean)
            if m_cb and m_cb.group(1) in node_set:
                return m_cb.group(1), "cannon"
            return ("cannonbase" if "cannonbase" in node_set else "turret"), "cannon"

        if "_cannon" in stem_clean or stem_clean.endswith("_autocannon"):
            m_cn = re.search(r"_(cannon\d+)(?:_|$)", stem_clean)
            if m_cn and m_cn.group(1) in node_set:
                return m_cn.group(1), "cannon"
            if m_cn and m_cn.group(1) + "_new" in node_set:
                # Some CGAs rename the numbered socket, while the CGF keeps
                # its original number (ZBD-100's left launcher, cannon03_new).
                return m_cn.group(1) + "_new", "cannon"
            if stem_clean.endswith("_autocannon") and "cannon02" in node_set:
                return "cannon02", "cannon"
            return ("cannon" if "cannon" in node_set else "cannonbase"), "cannon"

        if "_turret" in stem_clean or "turretbase" in stem_clean or "turretsight" in stem_clean:
            m_tr = re.search(r"_(turret\d+)(?:_|$)", stem_clean)
            if m_tr:
                t_node = m_tr.group(1)
                if t_node in node_set:
                    return t_node, "attachment"
                return ("turret" if "turret" in node_set else None), "attachment"
            is_turret_subpart = any(
                tok in stem_clean
                for tok in (
                    "ejectionport", "_attach_", "_eyes_", "turretbase", "smokecups", "smokelaucher",
                    "smokemortero", "turret_smoke", "turretsight", "_sight_", "sight_",
                    "_sensor", "_box", "_bag", "_glass", "_props_", "_canonbase_",
                )
            ) or stem_clean.endswith(("_eyes", "_turret_armor", "_turret_spacedarmor", "_turret_smoke", "_turret_sensor", "_turret_box", "_turret_bag", "_turret_glass"))
            t_cat = "attachment" if is_turret_subpart else "turret"
            return ("turret" if "turret" in node_set else "hull"), t_cat

        return None, "attachment"

    def _parse_chrparams(self, chrparams_vp: str) -> dict[str, Any]:
        """Parse a CryEngine .chrparams file to resolve #filepath and existing .caf/.anm clip paths."""
        text = self._read_text(chrparams_vp)
        if not text:
            return {"caf_open": None, "caf_close": None, "caf_files": []}
        try:
            root = ET.fromstring(text)
        except ET.ParseError:
            return {"caf_open": None, "caf_close": None, "caf_files": []}

        base_dir = ""
        caf_files: list[str] = []
        caf_open: str | None = None
        caf_close: str | None = None

        for anim_el in root.findall(".//Animation"):
            name = (anim_el.get("name") or "").strip().lower()
            raw_path = normalize_pak_path(anim_el.get("path") or "")
            if not raw_path:
                continue
            if name == "#filepath":
                base_dir = raw_path.rstrip("/")
                continue
            if name.startswith("$") or not raw_path.endswith((".caf", ".anm")):
                continue
            full_vp = f"{base_dir}/{raw_path}" if base_dir and not raw_path.startswith("animations/") else raw_path
            if not self.pak_repo.exists(full_vp):
                continue
            if full_vp not in caf_files:
                caf_files.append(full_vp)
            if caf_open is None and ("open" in name or "open" in Path(full_vp).stem.lower()):
                caf_open = full_vp
            if caf_close is None and ("close" in name or "close" in Path(full_vp).stem.lower()):
                caf_close = full_vp

        return {"caf_open": caf_open, "caf_close": caf_close, "caf_files": caf_files}

    def _is_redundant_or_misanchored_full_hull_armor(
        self,
        vp: str,
        anchor: str,
        cat: str,
        anchor_meta: dict[str, Any],
        node_set: set[str],
    ) -> bool:
        """Detect full-hull symmetrical armor wraps wrongly anchored to elevated/off-center point nodes."""
        if cat not in ("aps", "era", "cage"):
            return False
        fn = Path(vp).stem.lower()
        if re.search(r"(?:_aps|_era|_cage)\d+", fn):
            return False
        meta = self._get_cry_meta(vp)
        bbox_m = meta.get("bbox_m")
        if not bbox_m:
            return False
        bmin, bmax = bbox_m
        width_x = bmax[0] - bmin[0]
        length_y = bmax[1] - bmin[1]
        is_sym_full_hull = width_x > 2.5 and length_y > 5.0 and bmin[0] < -1.0 and bmax[0] > 1.0
        if not is_sym_full_hull:
            return False
        apos = (anchor_meta.get("node_pos_m") or {}).get(anchor.lower())
        if apos and (apos[2] > 1.7 or abs(apos[0]) > 0.35 or abs(apos[1]) > 0.5):
            return True
        if any(n.startswith("hull_armor_era0") for n in node_set) and any(
            m.lower().endswith("_hull") for m in meta.get("materials", [])
        ):
            return True
        return False

    def _score_variant_match(
        self,
        vp: str,
        variant_stem: str,
        veh_stem: str,
        extra_active_tokens: set[str] | None = None,
    ) -> int:
        """Score how well a CGF filename matches the target vehicle variant in shared folders."""
        fn = Path(vp).stem.lower()
        fn_norm = _norm_token(fn)
        score = 0
        toks = self._active_variant_tokens(veh_stem, variant_stem)
        if extra_active_tokens:
            toks.update(extra_active_tokens)
        primary_toks = {variant_stem, veh_stem, _norm_token(variant_stem), _norm_token(veh_stem)}
        if extra_active_tokens:
            primary_toks.update(extra_active_tokens)
            primary_toks.update(_norm_token(t) for t in extra_active_tokens)
        for tok in toks:
            if not tok or tok == "hull":
                continue
            t_norm = _norm_token(tok)
            is_primary = tok in primary_toks
            if re.search(rf"(?:^|[_-]){re.escape(tok)}(?:[_-]|$)", fn) or fn.endswith(tok):
                score += 30 if is_primary else 25
            elif t_norm and len(t_norm) >= 4 and t_norm in fn_norm:
                score += 12 if is_primary else 10
        if "_damaged" in fn or "_broken" in fn:
            score += 5
        return score

    def _resolve_mtl_for_key(
        self,
        mtl_hint: str,
        asset_root: str,
        veh_stem: str,
        skin_id: str | None,
        mode: ExtractMode,
        all_mtls: list[str],
        skin_mtl_dir: str | None = None,
        variant_stem: str = "",
    ) -> tuple[list[str], str | None]:
        """Resolve an embedded material name/path to (overridden_base_mtls, effective_mtl_vp)."""
        hint_norm = normalize_pak_path(mtl_hint)
        if hint_norm and not hint_norm.endswith(".mtl"):
            hint_norm = f"{hint_norm}.mtl"

        # The shared suspension/tread CHRs embed M1A2_Hull. M1A1 AIM's
        # authored hull family uses the same Wheels/Tracks slots and source
        # UV textures, with its own wheel paint/camo. Preserve the old hint as
        # a slot-map alias so imported CHR materials receive that family too.
        shared_hint_alias = None
        if veh_stem == "xm1-fsed" and asset_root == "objects/vehicles/mbt/m1a1" and Path(hint_norm).stem == "m1a2_hull":
            shared_hint_alias = hint_norm
            hint_norm = f"{asset_root}/m1a1_hull.mtl"

        # Build ordered candidate variant base MTL folder names (fixes all 36 VARIANT_BASE_MTL_COVERAGE_GAP vehicles)
        var_dirs: list[str] = []
        seen_vd: set[str] = set()
        for vd in (
            *(_VARIANT_BASE_MTL_DIR_ALIASES.get(veh_stem, ())),
            veh_stem,
            variant_stem,
        ):
            if vd and vd not in seen_vd:
                seen_vd.add(vd)
                var_dirs.append(vd)
        target_norms = {_norm_token(x) for x in (veh_stem, variant_stem) if x}
        mat_pfx = f"{asset_root}/materials/"
        for m in all_mtls:
            if m.startswith(mat_pfx) and "/base/" in m:
                parts_m = m[len(mat_pfx) :].split("/")
                if len(parts_m) >= 3 and parts_m[1] == "base":
                    d_name = parts_m[0]
                    if d_name not in seen_vd and _norm_token(d_name) in target_norms:
                        seen_vd.add(d_name)
                        var_dirs.append(d_name)

        def _find_var_base_mtl(stem_name: str, suffix_dmg: bool = False) -> str | None:
            fn_target = f"{stem_name}.mtl".lower()
            for vd in var_dirs:
                cand_p = f"{asset_root}/materials/{vd}/base/{fn_target}"
                if self.pak_repo.exists(cand_p):
                    return cand_p
            if suffix_dmg:
                for vd in var_dirs:
                    pfx_vd = f"{asset_root}/materials/{vd}/base/"
                    hit = next((m for m in all_mtls if m.startswith(pfx_vd) and Path(m).name.lower() == fn_target), None)
                    if hit:
                        return hit
            return None

        base_aliases: list[str] = [shared_hint_alias] if shared_hint_alias else []
        if "/" in hint_norm and self.pak_repo.exists(hint_norm):
            mtl_stem = Path(hint_norm).stem
            var_hit = _find_var_base_mtl(mtl_stem) if "/skin_" not in hint_norm else None
            if var_hit:
                base_mtl = var_hit
                base_aliases.append(var_hit)
            else:
                base_mtl = hint_norm
            base_aliases.append(hint_norm)
        else:
            mtl_stem = Path(hint_norm).stem if hint_norm else ""
            explicit_alias = _CDF_MTL_PATH_ALIASES.get(hint_norm)
            if explicit_alias and explicit_alias in all_mtls and self.pak_repo.exists(explicit_alias):
                base_mtl = explicit_alias
                base_aliases.extend((hint_norm, explicit_alias))
            else:
                base_mtl = None
            base_candidates: list[str] = []
            if base_mtl is None:
                for vd in var_dirs:
                    base_candidates.append(f"{asset_root}/materials/{vd}/base/{mtl_stem}.mtl")
                base_candidates.extend([
                    f"{asset_root}/{mtl_stem}.mtl",
                    f"objects/vehicles/vehicles_common/{mtl_stem}.mtl",
                ])
                for c in base_candidates:
                    if self.pak_repo.exists(c):
                        base_aliases.append(c)
                base_mtl = base_aliases[0] if base_aliases else None
            if base_mtl is None and mtl_stem:
                base_mtl = next(
                    (m for m in all_mtls if Path(m).stem.lower() == mtl_stem.lower() and "/skin_" not in m and "/materials/" not in m),
                    None,
                )
                if base_mtl is None:
                    base_mtl = next(
                        (
                            m for m in all_mtls
                            if Path(m).stem.lower() == mtl_stem.lower()
                            and "/skin_" not in m
                            and ("/base/" not in m or any(f"/materials/{vd}/base/" in m for vd in var_dirs))
                        ),
                        None,
                    )
                if base_mtl:
                    base_aliases.append(base_mtl)

        if base_mtl is None:
            return [], None

        effective = base_mtl
        base_stem = Path(base_mtl).stem.lower()

        # These intact meshes embed a damaged MTL name in the source file:
        # KNIFV/VN-17 suspension slot 2, Object195 hatch slot 1. Their intact
        # MTLs retain the identical slot and AO/ID/weight UV atlas, while the
        # damaged materials enable damaged01 CAMO_AS_COLOR. Resolve the intact
        # family BEFORE skin selection, retaining the embedded name as alias.
        if mode != "wreck" and base_mtl in {
            "objects/vehicles/afv/knifv-nlos/knifv-nlos_hull_damaged.mtl",
            "objects/vehicles/afv/vn-17/vn-17_hull_damaged.mtl",
            "objects/vehicles/mbt/object195/object195_turret_damaged.mtl",
        }:
            intact_mtl = base_mtl.removesuffix("_damaged.mtl") + ".mtl"
            if self.pak_repo.exists(intact_mtl):
                base_aliases.append(base_mtl)
                base_mtl = effective = intact_mtl
                base_stem = Path(base_mtl).stem.lower()

        if mode == "wreck":
            # Never keep skin_* intact MTLs in wreck mode
            if "/skin_" in base_mtl:
                non_skin = next((b for b in base_aliases if "/skin_" not in b), None)
                if non_skin:
                    base_mtl = non_skin
                    effective = non_skin
                    base_stem = Path(base_mtl).stem.lower()
            dmg_stem = base_stem if base_stem.endswith("_damaged") else f"{base_stem}_damaged"
            dmg_var = _find_var_base_mtl(dmg_stem, suffix_dmg=True)
            dmg_cand = f"{asset_root}/{dmg_stem}.mtl"
            if dmg_var:
                effective = dmg_var
            elif self.pak_repo.exists(dmg_cand):
                effective = dmg_cand
            else:
                dmg_hit = next((m for m in all_mtls if Path(m).stem.lower() == dmg_stem and "/skin_" not in m), None)
                if dmg_hit:
                    effective = dmg_hit
        else:
            skin_dir_norm = normalize_pak_path(skin_mtl_dir or "").rstrip("/")
            if (asset_root == "objects/vehicles/td/zubr" and skin_dir_norm
                    and not base_mtl.startswith(asset_root + "/") and "/materials/skin_" in skin_dir_norm):
                # Enforcer's two shared models own their own same-skin folder.
                # Prefer an exact material there to a same-role hull-directory fallback.
                owner_dir = base_mtl.rsplit("/", 1)[0] + "/materials/" + Path(skin_dir_norm).name
                if any(p.startswith(f"{owner_dir}/{base_stem}_skin_") for p in all_mtls):
                    skin_dir_norm = owner_dir
            if skin_dir_norm:
                dir_mtls = [
                    m for m in all_mtls
                    if m.startswith(f"{skin_dir_norm}/") and not Path(m).stem.lower().endswith("_damaged")
                ]
                direct_hits = [
                    m for m in dir_mtls
                    if Path(m).stem.lower() == base_stem
                    or Path(m).stem.lower().replace("_sskin_", "_skin_").startswith(f"{base_stem}_skin_")
                ]
                if not direct_hits:
                    # Cross-directory swap (e.g. ampv-30_hull -> ampv-30_lv_hull)
                    base_role = base_stem
                    for pfx in (Path(base_mtl).parts[3] if len(Path(base_mtl).parts) > 3 else "", veh_stem):
                        if pfx and base_stem.startswith(f"{pfx}_"):
                            base_role = base_stem[len(pfx) + 1 :]
                            break
                    if base_role:
                        role_re = re.compile(rf"^.+_{re.escape(base_role)}(?:_skin_.+)?$")
                        direct_hits = [
                            m for m in dir_mtls
                            if role_re.match(Path(m).stem.lower())
                            # All three Warfighter net CDFs name the same
                            # cutout material. The livery suffix on the body
                            # atlas repeats CNAD2021 without replacing the net.
                            and not (base_mtl == "objects/vehicles/mbt/type99a/type99a_cnad2021.mtl"
                                     and Path(m).stem.lower().endswith("_skin_type99a2_cnad2021"))
                            # A terminal "turret" in spaced_armor_turret
                            # names an attachment, not the main turret atlas.
                            and not (base_role in {"hull", "turret", "cannon"}
                                     and Path(m).stem.lower().split("_skin_", 1)[0]
                                     .endswith(f"_spaced_armor_{base_role}"))
                        ]
                # The AX rigid cover has its own L55 UV set and atlas. A
                # single RM130 skin in the directory is not its replacement.
                separate_uv = (mode == "intact" and
                    base_mtl == "objects/vehicles/mbt/leopard2-140/leopard2a7_cannon_l55.mtl")
                if not direct_hits and not separate_uv and "_cannon_" in base_stem and "cannon02" not in base_stem:
                    cannon_mtls = [
                        m for m in dir_mtls
                        if "_cannon_" in Path(m).stem.lower() or Path(m).stem.lower().endswith("_cannon")
                    ]
                    if len(cannon_mtls) == 1:
                        direct_hits = cannon_mtls
                if direct_hits:
                    effective = sorted(direct_hits, key=len)[0]
                    # The CDF binds the short-named MTL to hullnet only
                    # (slot 3 = Net). Embedded Turret meshes need the
                    # skin-family MTL (slot 3 = Track), not the shorter file.
                    if base_mtl == "objects/vehicles/td/bmpt-2025/bmpt-2025_turret.mtl" and Path(skin_dir_norm).name in {
                        "skin_bmpt-2025_desert", "skin_bmpt-2025_woodland",
                    }:
                        family_mtl = f"{skin_dir_norm}/{base_stem}_{Path(skin_dir_norm).name}.mtl"
                        if family_mtl in direct_hits:
                            effective = family_mtl
            if effective == base_mtl and skin_id:
                skin_low = skin_id.lower()
                skin_hits = [
                    m
                    for m in all_mtls
                    if (f"/skin_{skin_low}/" in m or f"/skin_{skin_low}_" in m)
                    and (Path(m).stem.lower() == base_stem or Path(m).stem.lower().replace("_sskin_", "_skin_").startswith(f"{base_stem}_skin_"))
                ]
                if skin_hits:
                    effective = sorted(skin_hits, key=len)[0]

        overridden = [b for b in base_aliases if b != effective]
        return overridden, effective

    def _fix_texture_path(self, raw_tex: str, asset_root: str) -> str | None:
        """Resolve shorthand or mis-rooted vehicle texture paths (e.g. brenus_sentinel/sideskrt_base_color.tif)."""
        norm = normalize_pak_path(raw_tex)
        if not norm:
            return None
        dds_norm = norm if norm.endswith(".dds") else (norm.rsplit(".", 1)[0] + ".dds" if "." in norm else norm + ".dds")

        # 1. Cross-class typo like objects/vehicles/mbt/vt-5/... -> objects/vehicles/lt/vt-5/...
        fixed = self._fix_palette_path(dds_norm, asset_root)
        if fixed:
            return fixed

        # 2. Shorthand relative path inside <asset_root>/textures/ (e.g. brenus_sentinel/sideskrt_base_color.dds)
        fname = Path(dds_norm).name
        parent_tok = Path(dds_norm).parent.name.lower()
        cands: list[str] = []
        for entry in self.pak_repo.find(prefix=f"{asset_root}/textures/"):
            p = entry.name
            base_p = p[:-2] if p.endswith(".0") else p
            if base_p.endswith(f"/{fname}") and (p.endswith(".dds") or p.endswith(".dds.0")):
                if base_p not in cands:
                    cands.append(base_p)
        if not cands:
            return None
        if len(cands) == 1 or not parent_tok:
            return cands[0]
        # Prefer folder matching shorthand parent token (e.g. brenus_sentinel -> skin_amx-30b2-brenus_sentinel)
        ranked = sorted(cands, key=lambda c: (0 if parent_tok in c else 1, len(c), c))
        return ranked[0]

    def _collect_mtl_dependencies(
        self,
        material_files: list[str],
        asset_root: str,
        mode: ExtractMode,
        palette_overrides: dict[str, str],
        universal_textures: set[str],
    ) -> None:
        """Inspect active .mtl files to pull id.xml palettes, layer .mtls, detail libs, and DDS streams."""
        visited: set[str] = set()
        queue: list[str] = list(material_files)
        detail_indices: set[int] = set()
        if mode == "wreck":
            detail_indices.add(11)

        while queue:
            mtl_vp = normalize_pak_path(queue.pop(0))
            if not mtl_vp or mtl_vp in visited:
                continue
            visited.add(mtl_vp)
            text = self._read_text(mtl_vp)
            if not text:
                continue
            try:
                root = parse_material_xml(text)
            except ET.ParseError:
                continue

            from .material_xml import resolve_enigma_smoke_maps
            resolve_enigma_smoke_maps(root, mtl_vp, self.pak_repo.exists)
            # Textures
            for tex_el in root.iter("Texture"):
                raw_tex = (tex_el.get("File") or "").strip()
                if not raw_tex:
                    continue
                norm_tex = normalize_pak_path(raw_tex)
                streams = self._resolve_dds_streams(norm_tex)
                if not streams and not norm_tex.startswith("objects/"):
                    streams = self._resolve_dds_streams(f"{asset_root}/{norm_tex}")
                if not streams:
                    fixed_tex = self._fix_texture_path(norm_tex, asset_root)
                    if fixed_tex:
                        dds_orig = norm_tex if norm_tex.endswith(".dds") else (norm_tex.rsplit(".", 1)[0] + ".dds" if "." in norm_tex else norm_tex + ".dds")
                        palette_overrides[dds_orig] = fixed_tex
                        if norm_tex != dds_orig:
                            palette_overrides[norm_tex] = fixed_tex
                        streams = self._resolve_dds_streams(fixed_tex)
                for s in streams:
                    universal_textures.add(s)

            # LayeredConfig palette id.xml & layer .mtls (keep at_materials in universal_textures so TexturePipeline doesn't bake them as standalone meshes)
            for lc in root.iter("LayeredConfig"):
                file_el = lc.find("File")
                if file_el is not None:
                    raw_pal = normalize_pak_path(file_el.get("Val", ""))
                    if raw_pal:
                        if self.pak_repo.exists(raw_pal):
                            universal_textures.add(raw_pal)
                        else:
                            # Fix legacy class/folder typos such as VT-5's mbt/vt-5 -> lt/vt-5
                            fixed = self._fix_palette_path(raw_pal, asset_root)
                            if fixed:
                                palette_overrides[raw_pal] = fixed
                                universal_textures.add(fixed)
                for item in lc.findall("./Layers/Item"):
                    mat_el = item.find("Material")
                    if mat_el is not None:
                        layer_mtl = normalize_pak_path(mat_el.get("Val", ""))
                        if layer_mtl:
                            if not layer_mtl.endswith(".mtl"):
                                layer_mtl = f"{layer_mtl}.mtl"
                            if self.pak_repo.exists(layer_mtl) and layer_mtl not in visited:
                                universal_textures.add(layer_mtl)
                                queue.append(layer_mtl)

            # Detail library indices in PublicParams
            for pp in root.iter("PublicParams"):
                for attr in ("SurfaceIndex", "NormalIndex"):
                    val = pp.get(attr)
                    if val is not None:
                        try:
                            idx = int(val)
                            if idx >= 0:
                                detail_indices.add(idx)
                        except ValueError:
                            pass

        # Resolve detail library textures (0..11)
        for idx in sorted(detail_indices):
            meta_entry = self.detail_lib_meta.get(str(idx)) if self.detail_lib_meta else None
            candidates: list[str] = []
            if isinstance(meta_entry, dict):
                for k in ("diffuse_path", "normal_path"):
                    if meta_entry.get(k):
                        candidates.append(str(meta_entry[k]))
            name = _DEFAULT_DETAIL_NAMES.get(idx)
            if name:
                candidates.append(f"textures/layered_lib/{name}.dds")
                candidates.append(f"textures/layered_lib/{name}_nm.dds")
            for cand in candidates:
                for s in self._resolve_dds_streams(cand):
                    universal_textures.add(s)

        if mode == "wreck":
            for s in self._resolve_dds_streams("textures/layered_lib/damaged01.dds"):
                universal_textures.add(s)

    def _fix_palette_path(self, broken_vp: str, asset_root: str) -> str | None:
        parts = broken_vp.split("/")
        if len(parts) >= 5 and parts[0] == "objects" and parts[1] == "vehicles":
            tail = "/".join(parts[4:])
            cand = f"{asset_root}/{tail}"
            if self.pak_repo.exists(cand):
                return cand
        return None

    def _static_skin_flags(
        self, vehicle: str, skin: str, model: str, customization: dict[str, Any],
        parts: list[AttachmentSpec],
    ) -> tuple[list[AttachmentSpec], dict[str, str], set[str]]:
        """Resolve supported stock flag assemblies at rest, one design per cloth.

        Slot counts and designs come from SkinCustomizations. These supported
        models have an antenna mount for the static reconstruction. Pole and
        cloth remain independent instances. No procedural offset or animation.
        """
        from .geometry_converter import _mat4_mul
        root = "objects/vehicles/vehicles_common/flags"
        existing_pole = "objects/vehicles/vehicles_common/antenna_short.chr"
        replacing: set[str] = set()
        sockets_for_slot: dict[int, str] = {}
        if (vehicle == "T-72B_Hull01" and skin == "T-72B_Myanmar-T-72S_Skin_Bundle"
                and model == "objects/vehicles/mbt/t-72b/t-72b--t-72b.cga"):
            expected = ("", "Flag_Event_BP11_14")
            pole = "flag_skinned"
            sockets_for_slot[2] = "flag02"
        elif (vehicle == "T-72M1_Hull01" and skin == "T-72M1_Wittmann_Skin_Bundle"
              and model == "objects/vehicles/mbt/t-72b/t-72b--t-72m1.cga"):
            expected = ("", "Flag_Event_Fall23")
            pole = "flag_skinned"
            sockets_for_slot[2] = "flag02"
        elif (vehicle == "BMP-1P_Hull01" and skin == "BMP-1P_SpetsNaz_Skin_Bundle"
              and model == "objects/vehicles/afv/bmp-1p/bmp-1p--bmp-1p.cga"):
            expected = ("Flag_Skin_BMP-1P_Spetsnaz", "_ClearDecal")
            pole = "flag_short_skinned"
            replacing = {"antenna01"}
        elif vehicle == "Object490_Hull01" and model.endswith("/object490--object490.cga"):
            expected = {
                "Object490_BattlePass03_Skin_Bundle": ("_ClearDecal", "Flag_Skin_BP3_001"),
                "Object490_BattlePass03-Rare_Skin_Bundle": ("Flag_Skin_BP3_002", "Flag_Skin_BP3_002"),
            }.get(skin)
            pole = "flag_short_skinned"
        elif (vehicle == "Challenger2_Hull01" and skin == "Challenger2_FaughBallaghBP10_Skin_Bundle"
              and model.rpartition("/")[0] == "objects/vehicles/mbt/challenger2b-140"):
            expected = ("", "Flag_Event_BP10_007")
            pole = "flag_med_skinned"
            replacing = {"antenna02"}
        elif (vehicle == "Challenger2-140_Hull01" and skin == "Challenger2-140_VictoryDay_Skin_Bundle"
              and model == "objects/vehicles/mbt/challenger2b-140/challenger2b-140--challenger2b-140.cga"):
            expected = ("Flag_Country_UK", "_ClearDecal")
            pole = "flag_short_skinned"
            replacing = {"antenna01"}
        elif (vehicle == "M1A2_Hull01" and skin == "M1A2_VictoryDay_Skin_Bundle"
              and model == "objects/vehicles/mbt/m1a2/m1a2--m1a2.cga"):
            # Bastogne has a single short pole on antenna02 in its own CDF.
            # Slot 1 is explicitly cleared, despite the shared CGA socket.
            expected = ("_ClearDecal", "Flag_Country_USA")
            pole = "flag_short_skinned"
            replacing = {"antenna02"}
        elif (vehicle == "B1Centauro_Hull01" and skin == "B1Centauro_BattlePass03_Skin_Bundle"
              and model == "objects/vehicles/td/b1centauro/b1centauro--otomelara105vrcc.cga"):
            expected = ("_ClearDecal", "Flag_Skin_BP3_001")
            pole = "flag_short_skinned"
            replacing = {"antenna02"}
        elif (vehicle == "BMD-2M_Hull01" and skin == "BMD-2M_LabourDay_Skin_Bundle"
              and model == "objects/vehicles/afv/bmd-2/bmd-2--bmd-2m.cga"):
            expected = ("Flag_Skin_LabourDay_001", "Flag_Skin_LabourDay_001")
            pole = "flag_short_skinned"
            replacing = {"antenna01"}
            sockets_for_slot[2] = "flag02"
        elif (vehicle == "Challenger1_Hull01" and skin == "Challenger1_SP18_Skin_Bundle"
              and model == "objects/vehicles/mbt/challenger1/challenger1--challenger1.cga"):
            # The special CDF retains antenna01 only. The free antenna02
            # socket is coincident with flag01 on this CGA.
            expected = ("_ClearDecal", "Flag_Country_Ireland")
            pole = "flag_short_skinned"
        elif (vehicle == "FV510_Hull01" and skin == "FV510_BattlePass03_Skin_Bundle"
              and model == "objects/vehicles/afv/fv510/fv510--rarden.cga"):
            expected = ("_ClearDecal", "Flag_Skin_BP3_001")
            pole = "flag_short_skinned"
            sockets_for_slot[2] = "flag02"
        elif (vehicle == "Leopard2_Hull01" and skin == "Leopard2_Leopard2A4CZ_Skin_Bundle"
              and model == "objects/vehicles/mbt/leopard2/leopard2--leopard2.cga"):
            expected = ("", "Flag_Event_Fall23")
            pole = "flag_short_skinned"
            replacing = {"antenna02"}
        elif (vehicle == "T-14_Hull01" and skin == "T-14_VictoryDay_Skin_Bundle"
              and model == "objects/vehicles/mbt/t-14armata/t-14armata--t-14armata.cga"):
            # The flag CDF supplies exactly one short antenna. The second
            # decoration slot is explicitly cleared despite a second socket.
            expected = ("Flag_Country_USSR", "_ClearDecal")
            pole = "flag_short_skinned"
            replacing = {"antenna01"}
        elif (vehicle == "T249_Hull01" and skin == "T249_Gunslinger_Skin_Bundle"
              and model == "objects/vehicles/afv/t249/t249--t249gunslinger.cga"):
            # Only the first flag slot is set. Keep antenna02. The other
            # Gunslinger catalog entry has its own customization record.
            expected = ("Flag_Event_USIndependenceDay_Texas", "")
            pole = "flag_short_skinned"
            replacing = {"antenna01"}
        elif (vehicle == "B1Centauro120_Hull01" and skin == "B1Centauro120_Ibis_Skin_Bundle"
              and model == "objects/vehicles/td/b1centauro/b1centauro--hitfact.cga"):
            # Ibis' props mesh is separate from its second customization slot.
            # Replace only the short pole at the original Hitfact CDF transform.
            expected = ("", "Flag_Common_Pirates_010")
            pole = "flag_short_skinned"
            replacing = {"antenna02"}
        elif (vehicle == "T-90_Hull01" and skin == "T-90-BP3_Skin_Bundle"
              and model == "objects/vehicles/mbt/t-90/t-90--t-90.cga"):
            expected = ("Flag_Skin_BP3_001", "_ClearDecal")
            pole = "flag_skinned"
            existing_pole = "objects/vehicles/vehicles_common/antenna01.chr"
            replacing = {"antenna01"}
        elif (vehicle == "M60A3-SLEP_Hull01" and skin == "M60A3-SLEP_PA2021_Skin_Bundle"
              and model == "objects/vehicles/mbt/m60a3/m60a3--slep.cga"):
            # The CDF has two long antennae. Replace only slot two and
            # keep the full-size flag CDF's own flagA attachment transform.
            expected = ("", "Flag_Event_Anniversary2021")
            pole = "flag_skinned"
            existing_pole = "objects/vehicles/vehicles_common/antenna_long.chr"
            replacing = {"antenna02"}
        elif (vehicle == "MPF-LT_Hull01" and skin == "MPF-LT_M10-Booker_Skin_Bundle"
              and model == "objects/vehicles/lt/mpf-lt/mpf-lt--mpf.cga"):
            expected = ("Flag_Event_BP11_11", "Flag_Event_Anniversary2021")
            # The standard flag CDF is the closest counterpart to the two
            # long antenna01 instances. Reuse each CDF transform verbatim.
            pole = "flag_skinned"
            existing_pole = "objects/vehicles/vehicles_common/antenna01.chr"
            replacing = {"antenna01", "antenna02"}
        else:
            return [], {}, set()
        keys = tuple(customization.get(key) or "" for key in ("flag1", "flag2"))
        if not expected or keys != expected:
            return [], {}, set()
        designs = {
            f"skin_flag{idx}_cloth": f"objects/vehicles/textures_universal/flags_vehicles/{key.lower()}.dds"
            for idx, key in enumerate(keys, 1) if key not in ("", "_ClearDecal")
        }
        if keys == ("Flag_Skin_BMP-1P_Spetsnaz", "_ClearDecal"):
            # The decal record's artwork includes the TankerDay prefix.
            designs["skin_flag1_cloth"] = "objects/vehicles/textures_universal/flags_vehicles/flag_tankerday_skin_bmp-1p_spetsnaz.dds"
        mtl = f"{root}/flags.mtl"
        cdf = f"{root}/{pole}.cdf"
        if not all(self.pak_repo.exists(k) for k in (*designs.values(), mtl, cdf, f"{root}/flag01_skinned.cdf")):
            return [], {}, set()
        stock, _, children = self._parse_cdf(cdf)
        cloth = next((x for x in children if x["part_id"].lower() == "flaga"
                      and x["source_path"] == f"{root}/flag01_skinned.chr"), None)
        if (stock != f"{root}/{pole}.chr" or not cloth or not cloth.get("transform_matrix")
                or not self.pak_repo.exists(stock) or not self.pak_repo.exists(cloth["source_path"])):
            return [], {}, set()
        result = []
        sockets = self._node_world_matrices(model)
        for idx, key in enumerate(keys, 1):
            if key in ("", "_ClearDecal"):
                continue
            socket = sockets_for_slot.get(idx, f"antenna{idx:02d}")
            existing = [p for p in parts if p.part_id.lower() == socket]
            if socket in replacing:
                if (len(existing) != 1 or existing[0].source_path != existing_pole
                        or existing[0].parent_node.lower() != socket or not existing[0].transform_matrix):
                    return [], {}, set()
                source = existing[0].transform_matrix
            else:
                if existing or socket not in sockets:
                    return [], {}, set()
                source = sockets[socket]
            matrix = self._rigid_matrix(source)
            result.append(AttachmentSpec(f"skin_flag{idx}_pole", stock, socket, matrix,
                                         notes="Static pole on source socket", material_hint=mtl, explicit_placement=True))
            result.append(AttachmentSpec(f"skin_flag{idx}_cloth", cloth["source_path"], socket,
                                         _mat4_mul(matrix, self._rigid_matrix(cloth["transform_matrix"])),
                                         notes=f"Static flagA: {key}", material_hint=mtl, explicit_placement=True))
        return result, designs, replacing

    def resolve(
        self,
        vehicle_record: dict[str, Any],
        mode: ExtractMode = "intact",
        skin_tag: str = "",
        module_tags: Sequence[str] | None = None,
    ) -> ResolvedAssetPlan:
        """Resolve complete assets, attachments, materials, animations, and physics sources."""
        if mode not in ("intact", "armor", "wreck"):
            raise ValueError(f"Unsupported mode: {mode!r}")

        vtag = str(vehicle_record.get("vehicle_tag") or vehicle_record.get("tag") or "").strip()
        if not vtag:
            raise ValueError("vehicle_record must contain 'vehicle_tag' or 'tag'")

        eff_skin_tag = (skin_tag or "").strip() or str(vehicle_record.get("default_skin_tag") or "__default__")
        raw_co = self.cosmetic_overrides.get(eff_skin_tag)
        cosmetic_override: dict[str, Any] | None = dict(raw_co) if isinstance(raw_co, dict) else None
        skin_mtl_dir = normalize_pak_path(str((cosmetic_override or {}).get("skin_mtl_dir") or "")).rstrip("/")
        # Bundle titles differ from their authored material directory names.
        special_palette = {
            ("VBL-TOW_Hull01", "VBL-TOW_BastilleDay_Skin_Bundle"): "afv/vbl/materials/skin_vbl-tow_barkhane",
            ("BWP-1_Hull01", "BWP-1_Skin_Camo"): "afv/bwp-1/materials/skin_bwp-1_basecamo",
            ("M60-2000_Hull01", "__default__"): "mbt/m60a3/materials/skin_m60-2000_basecamo",
            ("M60-2000_Hull01", "M60-2000_Default_Skin_Bundle"): "mbt/m60a3/materials/skin_m60-2000_basecamo",
        }.get((vtag, eff_skin_tag))
        if special_palette and mode == "intact":
            skin_mtl_dir = "objects/vehicles/" + special_palette
            if cosmetic_override is not None:
                cosmetic_override["skin_mtl_dir"] = skin_mtl_dir
        if mode in ("wreck", "armor"):
            # Neither output uses an intact paint palette.
            cosmetic_override = None
            skin_mtl_dir = ""

        veh_stem = re.sub(r"_hull\d*$", "", vtag, flags=re.I).lower()
        asset_root, base_cdf, variant_stem, warnings = self._resolve_asset_root_and_cdf(vehicle_record)
        if (vtag == "BMPT-Proto_Hull01" and base_cdf == "objects/vehicles/td/bmpt/bmpt--bmptprototype.cdf"
                and skin_mtl_dir and cosmetic_override is not None):
            # The separate bmptprototype directory is the earlier layout.
            # These five-slot families and the shared CGA use the new charts.
            suffix = {
                "BMPT-Proto_NYCN_Skin_Bundle": ("skin_bmpt-proto_nycn", "hull_nycncamo"),
                "BMPT-Proto_Reap_Skin_Bundle": ("skin_group_reaper", "hull_reapercamo"),
            }.get(eff_skin_tag)
            if suffix:
                palette, diffuse = suffix
                origin = f"{asset_root}/materials/{palette}"
                pattern = f"{asset_root}/textures/new/hull/{diffuse}.dds"
                if (self.pak_repo.exists(f"{origin}/bmpt_hull_{palette}.mtl")
                        and (self.pak_repo.exists(pattern) or self.pak_repo.exists(pattern + ".0"))):
                    skin_mtl_dir = origin
                    cosmetic_override.update(skin_mtl_dir=origin, pattern_dds=pattern)
        cfg = self._resolve_configuration(vehicle_record, skin_tag=eff_skin_tag,
                                          module_tags=module_tags, module_only=mode == "armor")
        if mode == "armor":
            eff_skin_tag = "__default__"
        warnings.extend(cfg["warnings"])

        active_modules: list[str] = cfg["active_modules"]
        active_set = set(active_modules)
        appearance_choice, reserved = selected_model(vtag, active_set)
        inactive_files = inactive_slot_files(vtag, active_set)
        if appearance_choice.cdf:
            base_cdf = f"{asset_root}/{appearance_choice.cdf}"
            variant_stem = Path(appearance_choice.cdf).stem.partition("--")[2]
        removed_components: set[str] = cfg["removed_components"]
        substitutions: list[dict[str, str]] = cfg["substitutions"]
        t4_stock = (vtag == "Leclerc-Termi_Hull01"
                    and "Leclerc-Termi_Armor_Applique01" not in active_set)
        if t4_stock:
            # Hellbeast replaces seven installed ERA blocks and adds an applique detail.
            substitutions = [sub for sub in substitutions
                             if not sub.get("part", "").lower().startswith("hull_armor_era")
                             and not sub.get("normal", "").endswith("/leclerct4_hull_wraith_applique.cgf")]
        # An ERA substitution replaces an *installed* hard APS. Its replace
        # path is also the stock part, in the second Challenger directory.
        # The legacy directory contains an unrelated 56-face box and APS2.
        samurai_aps = (vtag == "Challenger2_Hull01" and
                       eff_skin_tag == "Challenger2_S6TH_Skin_Bundle")
        ch2_family = (vtag == "Challenger2-BTN_Hull01" or
                      (vtag == "Challenger2_Hull01" and eff_skin_tag == "__default__")
                      or (mode == "wreck" and vtag == "Challenger2_Hull01" and
                          eff_skin_tag in {"Challenger2_S6TH_Skin_Bundle",
                                           "Challenger2_FaughBallaghBP10_Skin_Bundle"}))
        ch2_era = vtag == "Challenger2-BTN_Hull01" or "Challenger2_Armor_ERA" in active_set
        ch2_enabled = vtag == "Challenger2-BTN_Hull01" or "Challenger2_Armor_APS" in active_set
        ch2_root = "objects/vehicles/mbt/challenger2b-140"
        ch2_panel = ("challenger2b-140_aps2_turret_challenger2b-140" if ch2_era
                     else "challenger2_aps_turret_challenger2")
        ch2_path = f"{ch2_root}/{ch2_panel}" + ("_damaged.cgf" if mode == "wreck" else ".cgf")
        ch2_family = ch2_family and self.pak_repo.exists(ch2_path)
        m8_120 = vtag in {"M8_Hull01", "M8-BTN_Hull01"}
        m8_suffix = "_damaged.cgf" if mode == "wreck" else ".cgf"
        m8_outer_fit = m8_120 and all(
            self.pak_repo.exists(f"{asset_root}/m8_applique{num}_turret{m8_suffix}")
            for num in ("03", "04"))
        # ERA substitutes the installed APS. It does not equip one. The
        # intact Samurai CDF supplies its own socket and skin when equipped.
        if ch2_family or (samurai_aps and not ch2_enabled):
            substitutions = [s for s in substitutions if not (
                s.get("component") == "aps_hard"
                and s.get("replace") == f"{ch2_root}/challenger2_aps_turret_challenger2.cgf"
                and s.get("_is_skin") != "1")]
        if (mode == "intact" and vtag == "Wilk-XC-8_Hull01"
                and eff_skin_tag == "Wilk-XC-8_S7TH_Skin_Bundle"):
            # Revenant supplies replacements for two optional assemblies.
            # A replacement by socket alone must not install its missing parent.
            optional = {
                "wilk_aps_hull_mummy.cgf": "Wilk-XC-8_Armor_APS",
                "aps_skinned_mummy.chr": "Wilk-XC-8_Armor_APS",
                "wilk_aps_piston02_mummy.cgf": "Wilk-XC-8_Armor_APS",
                "wilk_cage01_hull_mummy.cgf": "Wilk-XC-8_Armor_Applique",
            }
            substitutions = [s for s in substitutions
                             if not (required := optional.get(Path(s.get("normal") or "").name))
                             or required in active_set]
        if (mode == "wreck" and vtag == "Msta-S_Hull01"
                and eff_skin_tag == "Msta-S_BattlePass06_Skin_Bundle"
                and asset_root == "objects/vehicles/spg/msta-s"):
            # BP6 specifies the damaged hull and barrel but leaves slot 06
            # blank. Both source files use the same 386 UV triangles. Never
            # infer an asset for a declared removal or an unrelated bundle.
            original = f"{asset_root}/msta-s_turret_battlepass6.cgf"
            damaged = f"{asset_root}/msta-s_turret_battlepass6_damaged.cgf"
            if (self.pak_repo.exists(f"{asset_root}/msta-s_bp6_damaged.mtl")
                    and all((entry := self.pak_repo.get_entry(name)) is not None
                            and entry.crc & 0xffffffff == crc for name, crc in (
                                (original, 0x7242278a), (damaged, 0x2e15ebfe)))):
                substitutions = [
                    dict(sub, destroyed=damaged)
                    if (sub.get("_is_skin") == "1" and sub.get("normal") == original
                        and sub.get("part", "").lower() == "noeffect06"
                        and not (sub.get("destroyed") or sub.get("damaged")))
                    else sub for sub in substitutions
                ]
        if appearance_choice.cdf:
            # VBL Mad Max declares two replacements. Only one can match the
            # selected base. ZUBR variant removals also apply to skin props.
            substitutions = [
                sub for sub in substitutions
                if not (sub.get("replace", "").endswith(".cdf")
                        and sub["replace"] != base_cdf and sub["normal"].endswith(".cdf"))
                and not (sub.get("part", "").lower() in removed_components)
            ]
        skin_rec: dict[str, Any] | None = cfg["skin_record"]
        inactive_upgrade_sub_geoms: set[str] = cfg["inactive_upgrade_sub_geoms"]
        active_role_fields: dict[str, set[str]] = cfg["active_role_fields"]
        inactive_upg_fields: dict[str, set[str]] = cfg["inactive_upg_fields"]
        active_cannon_parts: list[str] = cfg["active_cannon_parts"]
        all_cannon_parts: set[str] = cfg["all_cannon_parts"]
        nr_veh: dict[str, Any] = cfg["nr_veh"]
        nr_all = self._get_native_rules()
        base_paint_rgb: list[int] | None = nr_veh.get("base_paint_rgb")
        can_install_base_paint: bool = bool(nr_veh.get("can_install_base_paint", True))

        # The newer A and AB CDFs share the 22,706-vertex T-72B hull.
        # Each has its own sight, hatch and ERA sockets and appearance tables.
        if vtag == "T-72A_Hull01":
            family = "objects/vehicles/mbt/t-72b"
            subtype = "t-72ab" if "T-72A_Armor_ERA" in active_set else "t-72a"
            primary = f"{family}/t-72b--{subtype}.cdf"
            if self.pak_repo.exists(primary):
                asset_root, base_cdf, variant_stem = family, primary, subtype
                folder = {"T-72A_PromoOtr_Skin_Bundle": "skin_t-72a_promootr",
                          "T-72A_Snow_Skin_Bundle": "skin_group_ice",
                          "T-72A_RUAN18_Skin_Bundle": "skin_t-72ab_ruan18"}.get(eff_skin_tag)
                if folder and mode == "intact":
                    skin_mtl_dir = f"{family}/materials/{folder}"
                    if cosmetic_override is not None:
                        cosmetic_override["skin_mtl_dir"] = skin_mtl_dir

        # These appearances have a complete render family in a second
        # directory. Mixing the old component scan with the replacement CGA
        # gives two suspension pairs and maps the new UVs to the old atlas.
        challenger_family = False
        t80bv_family = False
        samurai_cdf = ""
        if mode == "intact" and vtag == "Challenger2_Hull01" and eff_skin_tag in {
            "Challenger2_S6TH_Skin_Bundle", "Challenger2_FaughBallaghBP10_Skin_Bundle",
        }:
            family = "objects/vehicles/mbt/challenger2b-140"
            samurai = eff_skin_tag == "Challenger2_S6TH_Skin_Bundle"
            key = "challenger2_s6th" if samurai else "challenger2_faughballaghbp10"
            palette = f"{family}/materials/skin_{key}"
            family_base = "challenger2cage" if active_role_fields.get("CagePart") else "challenger2"
            primary = f"{family}/challenger2b-140--{family_base}.cdf"
            special = f"{family}/challenger2b-140--challenger2_s6th.cdf" if samurai else next((
                q["normal"] for q in substitutions if q.get("replace") == primary
                and q.get("normal", "").endswith("_faughballagh.cdf")
            ), "")
            if (special and self.pak_repo.exists(primary) and self.pak_repo.exists(special)
                    and self.pak_repo.exists(f"{palette}/challenger2b-140_hull_skin_{key}.mtl")):
                asset_root, base_cdf, variant_stem = family, primary, "challenger2b-140"
                skin_mtl_dir = palette
                challenger_family = True
                if samurai:
                    samurai_cdf = special
                # A skin can declare one CDF per equipment level. Apply
                # only the one whose replacement target is actually active.
                substitutions = [q for q in substitutions if not (
                    q.get("normal", "").endswith("_faughballagh.cdf") and q.get("replace") != primary)]
        if mode == "intact" and vtag == "T-80B_Hull01" and eff_skin_tag == "T-80B_WW2PM_Skin_Bundle":
            family = "objects/vehicles/mbt/t-80bv"
            primary = f"{family}/t-80bv--t-80bv.cdf"
            palette = f"{family}/materials/skin_t-80b_ww2pm"
            if (any(q.get("normal") == primary for q in substitutions) and self.pak_repo.exists(primary)
                    and self.pak_repo.exists(f"{palette}/t-80bv_hull_skin_t-80b_ww2pm.mtl")):
                # This folder deliberately shares running gear with T-80B.
                parents = [asset_root, *(vehicle_record.get("parent_asset_roots") or [])]
                vehicle_record = dict(vehicle_record, parent_asset_roots=list(dict.fromkeys(parents)))
                asset_root, variant_stem, skin_mtl_dir = family, "t-80bv", palette
                t80bv_family = True
        # Both ordinary CDFs are explicit replacement targets in the Faugh
        # bundle. They and the BTN CDF point to the same 120 mm character,
        # not to the legacy body or to the ATDU CDF in this directory.
        ch2_paired = False
        if ch2_family:
            base = ("challenger2_btn" if vtag == "Challenger2-BTN_Hull01" else
                    "challenger2cage" if ch2_era else "challenger2")
            primary = f"{ch2_root}/challenger2b-140--{base}.cdf"
            painted = eff_skin_tag == "Challenger2-BTN_Skin_Camo" and mode == "intact"
            suffix = "_skin_challenger2-btn_btn-camo" if painted else ""
            palette = f"{ch2_root}/materials/" + (suffix[1:] if painted else "challenger2/base")
            required = [primary, f"{ch2_root}/challenger2b-140--challenger2.cga",
                        f"{ch2_root}/challenger2b-140_turret_challenger2b-140.cgf"]
            if mode == "wreck":
                required.extend([f"{ch2_root}/challenger2b-140--challenger2b-140_damaged.cga",
                                 f"{ch2_root}/challenger2b-140_turret_challenger2b-140_damaged.cgf",
                                 f"{ch2_root}/challenger2b-140_spaced_armor_damaged.mtl"])
            else:
                required.extend(f"{palette}/challenger2b-140_{name}{suffix}.mtl" for name in (
                    "hull", "turret_challenger2b", "spaced_armor", "spaced_armor_turret", "cannon_l30a1"))
            if all(self.pak_repo.exists(path) for path in required):
                asset_root, base_cdf, variant_stem = ch2_root, primary, "challenger2b-140"
                skin_mtl_dir = palette
                challenger_family = ch2_paired = True
        if cosmetic_override and (challenger_family or t80bv_family):
            cosmetic_override["skin_mtl_dir"] = skin_mtl_dir

        if (mode == "intact" and vtag == "M8-BTN_Hull01" and eff_skin_tag == "M8-BTN_Skin_Camo"
                and asset_root == "objects/vehicles/lt/m8" and cosmetic_override
                and skin_mtl_dir == "objects/vehicles/lt/m8thunderboltblockii/materials/skin_m8-btn_bnt-camo"):
            # The legacy bundle has only three MTLs and a different slot
            # layout. The active M8 CGFs use APS/Glass in slots 6/7, not
            # broken panels. Prefer the complete palette beside this CGA.
            palette = f"{asset_root}/materials/skin_m8-btn_bnt-camo"
            if all(self.pak_repo.exists(f"{palette}/m8_{part}_skin_m8-btn_bnt-camo.mtl")
                   for part in ("hull", "turret", "cannon_xm291", "spaced_armor", "spaced_armor_turret")):
                skin_mtl_dir = palette
                cosmetic_override["skin_mtl_dir"] = palette

        # Extract skin identifier for material/folder matching (154 native aliases + fallback)
        skin_id: str | None = None
        if mode != "wreck" and skin_rec and not skin_rec.get("is_default_skin"):
            st = str(skin_rec.get("skin_tag") or eff_skin_tag)
            sc_entry = (nr_veh.get("skin_customizations") or {}).get(st) or {}
            nr_aliases = nr_all.get("skin_id_aliases") or {}
            skin_id = (
                str(sc_entry.get("skin") or "").strip()
                or _SKIN_ID_ALIASES.get(st)
                or nr_aliases.get(st)
                or re.sub(r"_skin_bundle$", "", st, flags=re.I)
            )

        # Current PAK M1A1 AIM families retain the legacy XM1-FSED inventory
        # IDs. Select the authored Liberty/FEP/Australian MTLs; do not recolor
        # prototype textures or substitute a native RGB approximation.
        if vtag == "XM1-FSED_Hull01":
            variant_stem = "m1a1aim"
            if mode != "wreck":
                aim_skin = {
                    "__default__": "m1a1-aim_liberty",
                    "XM1-FSED_LionDance_Skin_Bundle": "m1a1-fep_bp11",
                    "XM1-FSED_Australian_Skin_Bundle": "xm1-fsed_australian",
                }.get(eff_skin_tag)
                if aim_skin:
                    skin_id = aim_skin
                    skin_mtl_dir = f"{asset_root}/materials/skin_{aim_skin}"

        excluded_assets: list[dict[str, str]] = []
        excluded_set: set[str] = set()

        def _exclude(path: str, reason: str) -> None:
            norm = normalize_pak_path(path)
            if norm and norm not in excluded_set:
                excluded_set.add(norm)
                excluded_assets.append({"path": norm, "reason": reason})

        # The A6 applique switches the turret role too. BTN supplies the
        # same kit as stock. The 2E CDF retains the A6 body and matches the
        # two tilted antenna sockets. A skin may still override this CDF.
        a6_2e = (asset_root == "objects/vehicles/mbt/leopard2a6" and (
            (vtag == "Leopard2A6_Hull01"
             and "Leopard2A6_Turret02" in active_role_fields.get("TurretPart", ())
             and "Leopard2A6_Applique" in active_role_fields.get("SpacedArmorPart", ()))
            or (vtag == "Leopard2A6-BTN_Hull01"
                and "Leopard2A6-BTN_Applique" in active_role_fields.get("SpacedArmorPart", ()))))
        if a6_2e:
            base_cdf = f"{asset_root}/leopard2a6--leopard2e.cdf"

        # 1. Hull CDF substitution (e.g. Type10 BP5, M1 Up, PL-01 CN2024)
        effective_cdf = samurai_cdf or base_cdf
        wreck_body = ""
        for sub in substitutions:
            comp = (sub.get("component") or "").lower()
            part = (sub.get("part") or "").lower()
            cand = self._pick_sub_geom(sub, mode)
            if (mode == "wreck" and (comp == "hull" or part == "hull")
                    and cand.endswith(".cga") and self.pak_repo.exists(cand)):
                # A destroyed CGA is the main model, not an extra attachment.
                # A dedicated normal CDF supplies its skeleton (TH4). If the
                # normal body is unchanged, leave intact-only decorations out.
                wreck_body = cand
                paired = _strip_gamesdk_prefix(sub.get("normal") or "")
                if paired.endswith(".cdf") and self.pak_repo.exists(paired):
                    paired_model = self._parse_cdf(paired)[0]
                    previous_model = self._parse_cdf(effective_cdf)[0] if effective_cdf else ""
                    if paired_model and paired_model != previous_model:
                        cand = paired
            # Sentinel names the whole CDF "HullModel". Its S05 CDF keeps
            # the same CGA and supplies three complete, vehicle-specific
            # mounts, including both positions in the stock CDF.
            sentinel = (
                mode == "intact" and vtag == "M1128Stryker_Hull01" and part == "hullmodel"
                and cand == "objects/vehicles/td/m1128/m1128--strykermgs_s05.cdf"
                and self.pak_repo.exists(cand)
                and self._parse_cdf(cand)[0] == "objects/vehicles/td/m1128/m1128--strykermgs.cga"
            )
            if (comp == "hull" or part == "hull" or sentinel) and cand.endswith(".cdf"):
                if effective_cdf and effective_cdf != cand:
                    _exclude(effective_cdf, f"Replaced by hull CDF substitution ({cand})")
                effective_cdf = cand

        # Compatibility reconstruction for the regional Jungle King entry.
        # Both regional MTLs bind the same National Day atlas on Render 1.
        # Only the EU bundle survived in the old substitution table. Reuse
        # just the shared Rainforest CDF, retaining all CN material choices.
        if (mode == "intact" and vtag == "T-72B3-NoSkin_Hull01"
                and eff_skin_tag == "T-72B3-NoSkin_Rainforest22CN_Skin_Bundle"
                and effective_cdf == base_cdf
                and base_cdf == "objects/vehicles/mbt/t72b3/t72b3--t72b3.cdf"):
            rainforest = f"{asset_root}/t72b3--t72b3_rainforest.cdf"
            regional_mtl = f"{asset_root}/materials/skin_t72b3_rainforest22cn/t72b3_spaced_armor_skin_t72b3_rainforest22cn.mtl"
            if self.pak_repo.exists(rainforest) and self.pak_repo.exists(regional_mtl):
                _exclude(base_cdf, "Replaced by shared Jungle King render assembly")
                effective_cdf = rainforest

        # The GAU-8 directory includes both the retired skirt rig and the
        # current Magach chassis. The latter supplies the wheel centres,
        # track skins, hull attachment charts and the damaged body as a set.
        if (vtag == "M48-GAU-8_Hull01" and mode in {"intact", "wreck"}
                and effective_cdf == "objects/vehicles/afv/m48-gau8/m48-gau8--gau8.cdf"
                and not wreck_body and all(self.pak_repo.exists(f"{asset_root}/{f}") for f in (
                    "m48--magach-5.cdf", "m48--magach-5.cga", "m48--magach-5_damaged.cga",
                    "magach-5_hull.mtl", "magach-5_hull_damaged.mtl"))):
            effective_cdf = f"{asset_root}/m48--magach-5.cdf"

        # 2. Parse primary CDF for main_model_path & AttachmentList
        cdf_model: str | None = None
        cdf_hull_mtl: str | None = None
        cdf_attachments: list[dict[str, Any]] = []
        cdf_sockets: list[dict[str, Any]] = []
        if effective_cdf and self.pak_repo.exists(effective_cdf):
            cdf_model, cdf_hull_mtl, cdf_attachments = self._parse_cdf(effective_cdf)
            cdf_sockets = self._parse_cdf_sockets(effective_cdf)
        if base_cdf and effective_cdf and effective_cdf != base_cdf and self.pak_repo.exists(base_cdf):
            base_cga_old, _, base_attachments = self._parse_cdf(base_cdf)
            if samurai_cdf and active_role_fields.get("CagePart"):
                # The dedicated side skirts live in S6TH. The rear flexible
                # panel keeps the upgrade CDF's authored offset from the hull.
                cdf_attachments = [*cdf_attachments, *(
                    a for a in base_attachments if a["part_id"].lower() == "cage_skinned"
                    and not any(x["part_id"].lower() == "cage_skinned" for x in cdf_attachments)
                )]
            if base_cga_old and base_cga_old != cdf_model:
                _exclude(base_cga_old, f"Superseded by hull CDF substitution ({effective_cdf})")
            if (mode == "intact" and vtag == "Challenger2-140_Hull01"
                    and effective_cdf.endswith("/challenger2b-140--challenger2b-140_vicday.cdf")
                    and not any(a["source_path"].endswith("/cage_hull_skinned.chr") for a in cdf_attachments)):
                # Desert Rat keeps the ATDU rear frame and its local CHR but
                # omits the nested CDF attachment. Restore its authored matrix.
                cdf_attachments = [*cdf_attachments, *(
                    a for a in base_attachments if a["part_id"].lower() == "cage_skinned"
                    and a["source_path"].endswith("/cage_hull_skinned.chr")
                )]

        # Fallback if no CDF exists; also merge main_root (cross-directory chassis like AMPV-30-Reaper-LV) and skin_mtl_dir
        all_dir_files: list[str] = [e.name for e in self.pak_repo.find(prefix=f"{asset_root}/")]
        seen_dir_files = set(all_dir_files)
        main_root = (
            "/".join(cdf_model.split("/")[:4])
            if cdf_model and cdf_model.count("/") >= 4 and not cdf_model.startswith(f"{asset_root}/")
            else asset_root
        )
        if main_root != asset_root:
            for e in self.pak_repo.find(prefix=f"{main_root}/"):
                if e.name not in seen_dir_files:
                    seen_dir_files.add(e.name)
                    all_dir_files.append(e.name)
        all_mtls = [p for p in all_dir_files if p.endswith(".mtl")]
        if reserved:
            # Keep unrelated files in the normal role scan. Reserve both intact
            # and wreck versions, otherwise a sibling can re-enter the plan.
            all_dir_files = [p for p in all_dir_files if re.sub(
                r"_(damaged_prop|damaged|broken|destroyed)(?=\.(?:cgf|chr)$)", "",
                p.removeprefix(asset_root + "/")) not in reserved]
            for shared_root in sorted({p.rsplit("/", 1)[0] for p, _ in appearance_choice.files if p.startswith("objects/")}):
                all_mtls.extend(e.name for e in self.pak_repo.find(prefix=shared_root + "/", suffix=".mtl"))
        parent_roots_early = [normalize_pak_path(r).rstrip("/") for r in (vehicle_record.get("parent_asset_roots") or []) if r]
        if parent_roots_early:
            seen_m = set(all_mtls)
            for proot in parent_roots_early:
                for e in self.pak_repo.find(prefix=f"{proot}/", suffix=".mtl"):
                    if e.name not in seen_m:
                        seen_m.add(e.name)
                        all_mtls.append(e.name)
        if skin_mtl_dir:
            seen_m = set(all_mtls)
            for e in self.pak_repo.find(prefix=f"{skin_mtl_dir}/", suffix=".mtl"):
                if e.name not in seen_m:
                    seen_m.add(e.name)
                    all_mtls.append(e.name)

        if not cdf_model:
            cgas = [
                p for p in all_dir_files
                if p.endswith(".cga") and "_damaged" not in p and "/cutscene/" not in p and "/skingeometry/" not in p
            ]
            if cgas:
                cdf_model = sorted(cgas, key=lambda p: (-self._score_variant_match(p, variant_stem, veh_stem), len(p)))[0]

        if vtag == "ST1_Hull01" and cdf_model == f"{asset_root}/st1--st1.cga":
            cdf_model = f"{asset_root}/zbl-09--st1.cga"
            cdf_hull_mtl = (f"{asset_root}/zbl-09_hull_damaged.mtl" if mode == "wreck"
                            else f"{asset_root}/materials/st1/base/zbl-09_hull.mtl")
        intact_main_cga = cdf_model or ""
        main_model_path = intact_main_cga

        # Wreck mode switches main model to _damaged.cga when available (including normalized stem fallback)
        if wreck_body:
            main_model_path = wreck_body
        elif mode == "wreck" and intact_main_cga:
            dmg_cga = re.sub(r"\.(cga|cgf)$", r"_damaged.\1", intact_main_cga)
            if self.pak_repo.exists(dmg_cga):
                main_model_path = dmg_cga
            else:
                intact_cga_norm = _norm_token(Path(intact_main_cga).stem)
                alt_dmg_cga = next(
                    (
                        f for f in all_dir_files
                        if f.endswith("_damaged.cga")
                        and "/cutscene/" not in f
                        and _norm_token(Path(f).stem[:-len("_damaged")]) == intact_cga_norm
                    ),
                    None,
                )
                shared = _SHARED_WRECK_BODIES.get(intact_main_cga)
                if (vtag in {"T-72A_Hull01", "T-72-Wilk_Hull01", "T-72M1_Hull01"}
                        and intact_main_cga.startswith("objects/vehicles/mbt/t-72b/t-72b--")):
                    shared = "objects/vehicles/mbt/t-72b/t-72b--t-72b_damaged.cga"
                if ch2_paired and intact_main_cga == f"{ch2_root}/challenger2b-140--challenger2.cga":
                    # The paired bodies share all 23,853 LOD0 hull faces and UVs.
                    shared = f"{ch2_root}/challenger2b-140--challenger2b-140_damaged.cga"
                sibling = _FAMILY_WRECK_BODIES.get((vtag, Path(intact_main_cga).name))
                # Source geometry: M1 stock and Wataha share the damaged
                # body; T-80UM1 shares 39,222 UV+XYZ faces with its parent.
                if (vtag == "KTO-Rosomak-M1_Hull01" and intact_main_cga ==
                        "objects/vehicles/afv/kto-rosomak-m1/kto-rosomak-m1--kto-rosomak-m1.cga"):
                    shared = "objects/vehicles/afv/kto-rosomak/kto-rosomak--kto-rosomak_damaged.cga"
                if (vtag == "T-80UM_Hull01" and intact_main_cga ==
                        "objects/vehicles/mbt/t-80um1/t-80um1--t-80um1.cga"):
                    shared = "objects/vehicles/mbt/t-80u/t-80u--t-80u_damaged.cga"
                if sibling:
                    shared = f"{intact_main_cga.rpartition('/')[0]}/{sibling}"
                if alt_dmg_cga:
                    main_model_path = alt_dmg_cga
                elif shared and self.pak_repo.exists(shared):
                    main_model_path = shared
                    warnings.append(f"同源车体兼容重建，保留本车骨架和材质：{shared}")
                else:
                    warnings.append(f"未找到 {intact_main_cga} 对应的 _damaged.cga，残骸主车体回退完好几何。")

        # A damaged character can have its own CDF, including an explicit
        # attachment even when that socket is absent from the reduced CGA.
        # Preserve the original skeleton for the other placements. Do not
        # discover attachments from a different vehicle in the same folder.
        damaged_cdf_active = False
        if (mode == "wreck" and not cdf_attachments and main_model_path in {
                "objects/vehicles/afv/ebrc-jaguar/jaguar--jaguar_damaged.cga",
                "objects/vehicles/afv/lynxskyranger/lynxskyranger--lynxskyranger_damaged.cga",
        } and main_model_path.startswith(asset_root + "/")):
            damaged_cdf = main_model_path[:-4] + ".cdf"
            if self.pak_repo.exists(damaged_cdf):
                body, material, mounts = self._parse_cdf(damaged_cdf)
                if (body == main_model_path and mounts
                        and all(self.pak_repo.exists(a["source_path"]) for a in mounts)):
                    effective_cdf = damaged_cdf
                    cdf_attachments = mounts
                    cdf_hull_mtl = material or cdf_hull_mtl
                    cdf_sockets = self._parse_cdf_sockets(damaged_cdf)
                    damaged_cdf_active = True

        if mode == "wreck":
            native_body_materials = {
                ("KTO-Rosomak-M1_Hull01", "objects/vehicles/afv/kto-rosomak/kto-rosomak--kto-rosomak_damaged.cga"):
                    "objects/vehicles/afv/kto-rosomak/kto-rosomak_hull_damaged.mtl",
                ("BMPT-Proto_Hull01", "objects/vehicles/td/bmpt/bmpt--bmptprototype_damaged.cga"):
                    "objects/vehicles/td/bmpt/bmptprototype_hull_damaged.mtl",
                ("T-80UM_Hull01", "objects/vehicles/mbt/t-80u/t-80u--t-80u_damaged.cga"):
                    "objects/vehicles/mbt/t-80u/t-80u_hull_damaged.mtl",
            }
            body_material = native_body_materials.get((vtag, main_model_path))
            if body_material and self.pak_repo.exists(body_material):
                cdf_hull_mtl = body_material
        # Read anchor nodes from intact CGA (or main_model_path)
        anchor_meta = self._get_cry_meta(intact_main_cga or main_model_path)
        node_set: set[str] = set(anchor_meta.get("node_set", set()))
        if not node_set and main_model_path:
            node_set = set(self._get_cry_meta(main_model_path).get("node_set", set()))

        parts: list[AttachmentSpec] = []
        added_part_keys: set[tuple[str, str, tuple[float, ...]]] = set()
        material_hints: list[str] = []
        if cdf_hull_mtl:
            material_hints.append(cdf_hull_mtl)

        def _add_part(spec: AttachmentSpec) -> None:
            norm = normalize_pak_path(spec.source_path)
            if not norm or norm.endswith("emptygeo.cgf") or norm in excluded_set:
                return
            # These secondary CDF models carry only exporter helpers (void_*).
            # Their real CGF/CHR attachments have already been expanded from
            # the CDF and keep their original assembly transforms.
            if (mode == "intact" and vtag == "T-14-152_Hull01"
                    and norm.startswith("objects/vehicles/mbt/t-14armata/skingeometry/koschei/")
                    and Path(norm).name in {"koschei_hull_cloth.cga", "koschei_turret_cloth.cga",
                                            "koschei_cannon_cloth.cga", "needle.cga"}
                    and all(str(n).lower().startswith("void_") or str(n).lower() == Path(norm).stem
                            for n in self._get_cry_meta(norm).get("nodes", ()))):
                _exclude(norm, "Nested skin CDF export helper; cloth and rigid attachments retained")
                return
            key = (norm, spec.parent_node.lower(), tuple(spec.transform_matrix or []))
            if key in added_part_keys:
                return
            added_part_keys.add(key)
            spec.source_path = norm
            parts.append(spec)
            if spec.material_hint and spec.material_hint not in material_hints:
                material_hints.append(spec.material_hint)
            meta = self._get_cry_meta(norm)
            for m in meta.get("materials", []):
                if m not in material_hints:
                    material_hints.append(m)

        if main_model_path:
            _add_part(
                AttachmentSpec(
                    part_id=Path(main_model_path).stem,
                    source_path=main_model_path,
                    parent_node="root",
                    transform_matrix=None,
                    category="main",
                    visible=True,
                    material_hint=cdf_hull_mtl or None,
                )
            )

        # 3. Index substitutions and inactive skin-only geometries
        # S7TH02 lists both replacements on one socket and repeats the ERA
        # payload on a second socket with the same world transform.
        if (vtag == "M60A1_Hull01" and eff_skin_tag == "M60A1_S7TH02_Skin_Bundle" and mode == "intact"):
            era_on = "M60A1_Armor_ERA" in active_set
            def applies_to_m60a1(row):
                leaf = Path(row.get("normal") or "").name
                if leaf == "m60a1_detachparts_turret_s7th02.cgf":
                    return not era_on
                if leaf == "m60a1_detachparts_turret_era_s7th02.cgf":
                    return era_on and bool(row.get("replace"))
                if leaf.startswith("m60a3_era") and leaf.endswith("_turret_s7th02.cgf"):
                    return era_on
                return True
            substitutions = [r for r in substitutions if applies_to_m60a1(r)]
        sub_by_target: dict[str, dict[str, str]] = {}
        sub_by_replace: dict[str, dict[str, str]] = {}
        sub_dests: set[str] = set()
        physics_only_geoms: list[str] = []
        for sub in substitutions:
            for key_name in ("component", "part"):
                val = (sub.get(key_name) or "").lower()
                if val:
                    sub_by_target[val] = sub
            rep = sub.get("replace") or ""
            if rep:
                sub_by_replace[rep] = sub
            dest = self._pick_sub_geom(sub, mode)
            if dest and not dest.endswith("emptygeo.cgf"):
                sub_dests.add(dest)

        # Draco's radar substitution reuses the *only* intact shell. Two
        # different CGFs exist for the destroyed state only. Excluding the
        # shared intact file would remove the entire stock upper body.
        if (mode == "intact" and vtag == "B1Draco_Hull01"
                and main_model_path == "objects/vehicles/td/b1draco/b1draco--b1draco.cga"
                and "turret" in node_set and "turret" not in sub_by_target):
            inactive_upgrade_sub_geoms = inactive_upgrade_sub_geoms - {
                "objects/vehicles/td/b1draco/b1draco_turret_b1draco.cgf",
            }

        local_inactive_skin_geoms: set[str] = set()
        local_replaced_bases: set[str] = set()
        norm_skin_tag = eff_skin_tag or "__default__"
        for sk in vehicle_record.get("skins", []) or []:
            if sk.get("is_default_skin") or sk.get("skin_tag") == norm_skin_tag:
                continue
            for gsub in sk.get("geometry_substitutions", []) or []:
                for rk in ("geometry_to_replace", "replace", "target"):
                    rp = normalize_pak_path(str(gsub.get(rk) or ""))
                    if rp and "/" in rp and not rp.endswith("emptygeo.cgf"):
                        local_replaced_bases.add(rp)
                for gk in ("normal", "damaged", "destroyed", "geometry", "damaged_geometry", "destroyed_geometry"):
                    gp = normalize_pak_path(str(gsub.get(gk) or ""))
                    if gp and gp not in sub_dests and not gp.endswith("emptygeo.cgf"):
                        gp_stem = Path(gp).stem.lower()
                        has_sk_tok = self._is_skin_only_file(gp) or any(
                            tok in gp_stem
                            for tok in ("skin", "camo", "decal", "masterskin", "_us21", "_th3", "_th4", "_s6th", "_s7th", "_ac20", "_hw21", "_nd20", "_ny20", "2020", "2021", "2022", "2023", "2024", "2025", "2026", "war_pig", "mastering", "children", "cosmic", "skull", "afd_", "flasher")
                        )
                        is_generic_addon = ("detachpart" in gp_stem) and not has_sk_tok
                        if not is_generic_addon:
                            local_inactive_skin_geoms.add(gp)
        local_inactive_skin_geoms -= local_replaced_bases
        cdf_att_paths = {
            normalize_pak_path(str(a.get("source_path") or ""))
            for a in cdf_attachments
            if a.get("source_path")
        }
        barracuda_net = "objects/vehicles/mbt/leopard2a5/leopard2a5_cannonbase01_barracuda.cgf"
        barracuda_inner = (
            "objects/vehicles/mbt/leopard2a5/leopard2a5_cannonbase_leopard2a5_l44.cgf"
            if mode == "intact" and vtag == "Leopard2A5_Hull01"
            and eff_skin_tag == "Leopard2A5_Barracuda_Skin_Bundle" and barracuda_net in cdf_att_paths
            else None
        )
        inactive_skin_geoms: set[str] = {
            gp
            for gp in (self._get_global_skin_geoms() | local_inactive_skin_geoms | _SOURCE_SKIN_ONLY_GEOMETRIES)
            if gp and gp not in sub_dests and gp not in cdf_att_paths
        }
        extra_active_tokens: set[str] = set()
        if intact_main_cga and "--" in Path(intact_main_cga).stem.lower():
            main_var_tok = Path(intact_main_cga).stem.lower().split("--", 1)[1]
            if main_var_tok and main_var_tok == Path(asset_root).name.lower():
                extra_active_tokens.add(main_var_tok)
        if "agds" in variant_stem and "missile01" in node_set:
            extra_active_tokens.add("atgm")

        # Derive active vs inactive weapon-caliber tokens from CannonPart for weapon-group switching
        def _extract_cannon_tokens(cpart: str) -> set[str]:
            toks_c: set[str] = set()
            low_c = cpart.lower()
            for m_cal in re.findall(r"(?:^|[_-])(\d+mm|\d+cal|xm\d+e?\d*|2a\d+m?\d*|l\d+a?\d*)(?=[_-]|$)", low_c):
                toks_c.add(m_cal)
                toks_c.update(_CALIBER_ALIAS_MAP.get(m_cal, ()))
            m_cn = re.search(r"_(cannon\d+)$", low_c)
            if m_cn:
                toks_c.add(m_cn.group(1))
            return toks_c

        active_cannon_tokens: set[str] = set()
        for cp in active_cannon_parts:
            active_cannon_tokens.update(_extract_cannon_tokens(cp))
        all_cannon_tokens: set[str] = set()
        for cp in all_cannon_parts:
            all_cannon_tokens.update(_extract_cannon_tokens(cp))
        inactive_cannon_tokens = all_cannon_tokens - active_cannon_tokens
        extra_active_tokens.update(active_cannon_tokens)
        # A caliber is not a weapon identity (L11A5, RUAG and M256 are all
        # 120 mm). Prefer the explicit model in the active source module name
        # when that exact token also occurs in a candidate geometry filename.
        weapon_model_tokens: set[str] = set()
        for module in vehicle_record.get("modules", []) or []:
            if module.get("kind") == 0 and module.get("tag") in set(active_cannon_parts) | set(cfg["active_modules"]):
                weapon_model_tokens.update(t.lower() for t in re.findall(
                    r"\b(?:L\d{1,3}(?:A\d+)?|M\d{2,4}(?:A\d+)?(?:E\d+)?|2A\d+[A-Z]?\d*|RH\d+|D-\d+[A-Z0-9-]*|CN\d+[A-Z0-9-]*)\b",
                    str(module.get("name") or ""), re.I))

        def _matches_weapon_model(path: str) -> bool:
            stem = Path(path).stem.lower()
            # Suffixes such as l30a1sfii retain the same weapon identity;
            # numeric variants such as l7a3 versus l7 remain distinct.
            return any(re.search(rf"(?:^|[_-]){re.escape(t)}(?:[_-]|$|[a-z]{{2,}}(?:[_-]|$))", stem) for t in weapon_model_tokens)
        # Prefer the caliber explicitly selected by the module over a broad
        # alias (XM1A3 140mm used to tie with the 120mm XM360E1 alias).
        selected_calibers = {
            m.group(1) for cp in active_cannon_parts
            if (m := re.search(r"(?:^|[_-])(\d{2,3})mm(?:[_-]|$)", cp.lower()))
        }

        # 4. Process CDF AttachmentList (antennas, sideskirts, common props)
        def _find_wreck_variant(orig_vp: str) -> str | None:
            for suf in ("_damaged", "_broken", "_destroyed"):
                cand_w = re.sub(r"\.(cgf|cga|chr)$", rf"{suf}.\1", orig_vp)
                if cand_w != orig_vp and self.pak_repo.exists(cand_w):
                    return cand_w
            ext = Path(orig_vp).suffix.lower()
            orig_norm = _norm_token(Path(orig_vp).stem)
            for suf in ("_damaged", "_broken", "_destroyed"):
                for f in all_dir_files:
                    if f.endswith(f"{suf}{ext}") and "/cutscene/" not in f:
                        if _norm_token(Path(f).stem[:-len(suf)]) == orig_norm:
                            return f
            return None

        a6_panel = (f"{asset_root}/leopard2a6_applique01_turret_leopard2e"
                    + ("_damaged.cgf" if mode == "wreck" else ".cgf")) if a6_2e else None
        if a6_2e and mode == "wreck":
            # Nomad also names this shared shell as its destroyed substitute.
            inactive_skin_geoms.discard(f"{asset_root}/leopard2a6_turret_leopard2e_damaged.cgf")
        detached_poles = ()
        excluded_cdf_instances: list[tuple[str, str, str]] = []
        skin_wreck_mounts = set()
        if mode == "wreck":
            from .wreck_attachments import skin_wreck_mounts_for
            skin_wreck_mounts.update(skin_wreck_mounts_for(
                vtag, eff_skin_tag, main_model_path, effective_cdf, cdf_attachments, self.pak_repo))
        if (mode == "wreck" and vtag == "Leopard2A6_Hull01"
                and eff_skin_tag == "Leopard2A6_MadMax_Skin_Bundle"
                and main_model_path == f"{asset_root}/leopard2a6--leopard2a6_damaged.cga"):
            # The destroyed substitution points to a bare CGA. Its CDF
            # counterpart owns three independent mounts with damaged CGFs.
            # Keep the destroyed body, not the intact CDF's main model.
            nomad_cdf = f"{asset_root}/leopard2a6--leopard2a6madmax.cdf"
            if self.pak_repo.exists(nomad_cdf):
                _, _, mounts = self._parse_cdf(nomad_cdf)
                bound = {a["source_path"] for a in cdf_attachments}
                for att in mounts:
                    src = att["source_path"]
                    if src != f"{asset_root}/leopard2a6madmax_applique01_{att['parent_node'].lower()}.cgf":
                        continue
                    damage = _find_wreck_variant(src)
                    if damage and damage not in bound and src not in bound and self.pak_repo.exists(damage):
                        skin_wreck_mounts.add(damage)
                        cdf_attachments = [*cdf_attachments, att]
        # Mad Max explicitly replaces the destroyed model with a bare CGA.
        # Its intact skin CDF has the same unsupported pole as the factory CDF.
        lav600_intact_mounts = (
            vtag == "LAV-600_Hull01" and eff_skin_tag == "LAV-600_MadMax_Skin_Bundle"
            and effective_cdf == f"{asset_root}/lav-600--madmax.cdf"
            and main_model_path == f"{asset_root}/lav-600--madmax_damaged.cga")
        if mode == "wreck" and not damaged_cdf_active and (effective_cdf == base_cdf or lav600_intact_mounts):
            detached_poles = _DETACHED_WRECK_POLES.get((vtag, Path(main_model_path).name), ())
            if a6_2e and main_model_path == f"{asset_root}/leopard2a6--leopard2a6_damaged.cga":
                detached_poles = ("antenna01", "antenna02")
        for att in cdf_attachments:
            aname_low = att["part_id"].lower()
            bone_low = att["parent_node"].lower()
            sp = att["source_path"]
            if (challenger_family and not active_role_fields.get("CagePart")
                    and effective_cdf == f"{asset_root}/challenger2b-140--challenger2b-140_faughballagh.cdf"
                    and aname_low in {"antenna04", "cage_skinned"}
                    and att.get("transform_matrix") is not None
                    and all(abs(att["transform_matrix"][j]) < 1e-6 for j in (3, 7, 11))):
                # Unplaced entries in the stock CDF. Do not blacklist the
                # source shared by the three correctly placed instances.
                continue
            if (_norm_comp_tokens(aname_low) & removed_components) or (_norm_comp_tokens(bone_low) & removed_components):
                _exclude(sp, f"Removed by module RemoveComponents ({att['part_id']})")
                continue
            # A part mounted on the turret is not the turret being replaced.
            # Match the attachment identity, not every sibling sharing its bone.
            sub = sub_by_replace.get(sp) or sub_by_target.get(aname_low)
            # Do not overwrite inner CDF attachments with the primary hull CDF substitution itself
            if sub and ((sub.get("component") or "").lower() == "hull" or (sub.get("part") or "").lower() == "hull") and self._pick_sub_geom(sub, mode).endswith(".cdf") and bone_low != "hull":
                sub = None
            if sub:
                cand = self._pick_sub_geom(sub, mode)
                if cand.endswith("emptygeo.cgf"):
                    _exclude(sp, f"Replaced with emptygeo.cgf by substitution ({att['part_id']})")
                    continue
                if cand and cand != sp and not cand.endswith(".cdf"):
                    _exclude(sp, f"Substituted by {cand}")
                    sp = cand
            elif mode == "wreck":
                w_sp = _find_wreck_variant(sp)
                same_pole = bone_low == aname_low or (vtag, aname_low, bone_low) in {
                    ("Stridsvagn2000_Hull01", "antenna01", "antenn01"),
                    ("Strela-10_Hull01", "antenna01", "antenna1"),
                }
                if (not w_sp and same_pole and aname_low in detached_poles
                        and sp.startswith("objects/vehicles/vehicles_common/antenna")
                        and sp.endswith(".chr") and sp not in sub_dests
                        and bone_low not in self._get_cry_meta(main_model_path).get("node_set", ())):
                    excluded_cdf_instances.append((sp, aname_low, bone_low))
                    continue
                if w_sp:
                    _exclude(sp, f"Replaced by wreck geometry ({w_sp})")
                    sp = w_sp
            if not self.pak_repo.exists(sp):
                if sp.endswith("/doors_skined.chr"):
                    alt_sp = sp[:-len("doors_skined.chr")] + "door_skinned.chr"
                    if self.pak_repo.exists(alt_sp):
                        sp = alt_sp
                if not self.pak_repo.exists(sp):
                    _exclude(sp, f"CDF attachment missing in PAK ({att['part_id']})")
                    continue
            active_skin_cdf = mode != "wreck" and effective_cdf != base_cdf
            if (sp not in sub_dests and sp not in skin_wreck_mounts and not active_skin_cdf
                    and self._is_skin_only_file(sp, veh_stem, variant_stem, in_cdf=(mode == "intact"))):
                _exclude(sp, "Inactive skin-exclusive attachment excluded")
                continue
            cloth_physics = active_skin_cdf and sp.endswith("_physical_skinned.chr") and not self._is_physics_proxy_only_meta(self._get_cry_meta(sp))
            if mode != "wreck" and sp not in sub_dests and not cloth_physics and _NON_INTACT_ASSET_RE.search(Path(sp).name):
                _exclude(sp, "Non-intact attachment excluded")
                continue
            if mode == "wreck" and _ALWAYS_EXCLUDED_GEOM_RE.search(Path(sp).name):
                _exclude(sp, "Proxy/map_asset excluded in wreck mode")
                continue
            if att.get("material_hint") and att["material_hint"] not in material_hints:
                material_hints.append(att["material_hint"])
            is_door_att = "door" in aname_low or "door" in Path(sp).name.lower() or "ramp" in Path(sp).name.lower()
            att_parent = att["parent_node"]
            att_mat = att["transform_matrix"]
            cdf_local = att_mat is not None and (
                (damaged_cdf_active and sp == att["source_path"])
                or (mode == "intact" and (effective_cdf, sp) in _CDF_LOCAL_RENDER_BINDINGS
                    and bone_low == "turret")
            )
            if not cdf_local and self._should_reanchor_world_baked_cgf(sp, att_parent, anchor_meta):
                att_parent = "root"
                att_mat = None
            if is_door_att and bone_low == "animated01" and att_mat is not None:
                apos = (anchor_meta.get("node_pos_m") or {}).get("animated01")
                if apos and all(abs(att_mat[idx] - apos[i]) < 0.05 for i, idx in enumerate((3, 7, 11))):
                    att_mat = None
            _add_part(
                AttachmentSpec(
                    part_id=att["part_id"],
                    source_path=sp,
                    parent_node=att_parent,
                    transform_matrix=att_mat,
                    category="door" if is_door_att else "attachment",
                    visible=True,
                    material_hint=att.get("material_hint") or None,
                    explicit_placement=cdf_local,
                )
            )

        # Place the chosen source files before generic role recovery. A file
        # can be instanced at several distinct named nodes in the same CGA.
        for filename, socket in appearance_choice.files:
            path = filename if filename.startswith("objects/") else f"{asset_root}/{filename}"
            if path in sub_by_replace or path in sub_dests or path in cdf_att_paths:
                continue
            if mode == "wreck":
                for suffix in ("_damaged", "_destroyed", "_broken", "_damaged_prop"):
                    candidate = path[:-4] + suffix + path[-4:]
                    if self.pak_repo.exists(candidate):
                        path = candidate
                        break
            if (filename == "vblswb_missile_vblswb.cgf" and socket not in node_set
                    and Path(intact_main_cga or "").stem == "vblswb--towmadmax"):
                # The dedicated skin skeleton omits this stock socket.
                continue
            if socket != "root" and socket not in node_set:
                warnings.append(f"外观配置节点不存在：{socket} ({filename})")
                continue
            if not self.pak_repo.exists(path):
                warnings.append(f"外观配置资源不存在：{path}")
                continue
            if socket.startswith("missile") or "_machinegun" in filename:
                category = "ordnance"
            elif socket.endswith("_aps"):
                category = "aps"
            elif "_nodest" in socket:
                category = "nodest"
            elif "_armor_cage" in socket:
                category = "cage"
            else:
                category = ("turret" if socket == "turret" else
                            "cannon" if socket.startswith("cannon") else "attachment")
            instance = Path(path).stem
            if socket.startswith("missile"):
                instance += "__" + socket
            _add_part(AttachmentSpec(instance, path, socket, None, category, True))

        # 5. Special rule: Brenus ERA & T-90M-Proryv ERA02/03 gating
        is_brenus = vtag == "AMX-30B2-Brenus_Hull01"
        brenus_era_active = "AMX-30B2-Brenus_Armor_ERA" in active_set
        is_t90m = vtag == "T-90M-Proryv_Hull01"
        t90m_layer = (2 if "T-90M-Proryv_Armor_ERA03" in active_set else
                      1 if "T-90M-Proryv_Armor_ERA02" in active_set else 0)
        has_cdf_physbags_turret = any(
            sp.parent_node.lower() == "turret" and "physbags" in Path(sp.source_path).stem.lower()
            for sp in parts
        )
        has_cdf_physbags_hull = any(
            sp.parent_node.lower() == "hull" and "physbags_hull" in Path(sp.source_path).stem.lower()
            for sp in parts
        )
        has_cdf_cable = any(sp.parent_node.lower() == "cable" for sp in parts)

        # 6. Special rule: Boxer RIWP 5 weapon selection (30mm cannon barrel coexists with Cannon01..05 launcher pods)
        is_boxer_riwp = vtag == "Boxer-Tracked_Hull01"
        selected_boxer_cannon = next((t for t in active_modules if t in _BOXER_RIWP_WEAPON_MAP), None)
        if is_boxer_riwp and not selected_boxer_cannon:
            selected_boxer_cannon = "Boxer-Tracked_Cannon02"

        hybrid = is_boxer_riwp and selected_boxer_cannon == "Boxer-Tracked_Cannon05"
        tos_variant = None
        if vtag == "TOS-1M_Hull01":
            tos_variant = next(_TOS_VARIANTS[t] for t in active_modules if t in _TOS_VARIANTS)

        # Precompute shared CGA parent of missile01..N nodes when it is a dedicated mount (e.g. turret_misc02 on Pantsir-S1)
        node_parents_map: dict[str, str] = anchor_meta.get("node_parent") or {}
        cga_msl_parents = {
            node_parents_map[n.lower()]
            for n in (anchor_meta.get("nodes") or [])
            if re.match(r"^missile\d+$", n.lower()) and n.lower() in node_parents_map
        }
        shared_msl_misc_parent = (
            next(iter(cga_msl_parents))
            if len(cga_msl_parents) == 1 and re.match(r"^turret_misc\d*$", next(iter(cga_msl_parents)))
            else None
        )
        raw_msl01_parent = node_parents_map.get("missile01") or (
            next(iter(cga_msl_parents)) if len(cga_msl_parents) == 1 else None
        )
        atgm_mount_node = (
            raw_msl01_parent
            if raw_msl01_parent
            and raw_msl01_parent in {"cannon03", "cannonbase", "cannonbase02", "missilemount", "turret02", "turret_misc02", "cannon02", "additionalbarrel"}
            else None
        )

        # Precompute sibling variant stems present in the shared vehicle folder (e.g. it-1, tiran6, mmev, t40, bmpt-2017)
        sibling_variants: set[str] = set()
        for cf in all_dir_files:
            if not cf.endswith(".cdf") or "/cutscene/" in cf:
                continue
            cstem = Path(cf).stem.lower()
            if "--" in cstem:
                sv = cstem.split("--", 1)[1]
                sibling_variants.add(sv)
                sibling_variants.add(sv.replace("_", ""))
        if "t-62" in (asset_root or "") or any("it-1_" in f for f in all_dir_files):
            sibling_variants.update({"it-1", "tiran6"})
        if any("t-55-enigma" in f for f in all_dir_files):
            sibling_variants.add("t-55-enigma")
        if any("bmd-1p" in f for f in all_dir_files):
            sibling_variants.add("bmd-1p")
        if any("type59-ii" in f for f in all_dir_files):
            sibling_variants.add("type59-ii")
        if any("chieftainmk11" in f for f in all_dir_files):
            sibling_variants.add("chieftainmk11")
        if any("challenger2-sf_" in f for f in all_dir_files):
            sibling_variants.add("challenger2-sf")
        if "challenger1" in (asset_root or ""):
            sibling_variants.update({"hussein", "falcon"})
        if "m1a1" in (asset_root or ""):
            if "agds" not in veh_stem and "agds" not in variant_stem:
                sibling_variants.add("oerlikon35mm")
            if "aim" not in veh_stem and "aim" not in variant_stem:
                sibling_variants.add("m1a1aim")
        if "m1a2" in (asset_root or "") and "sep" not in veh_stem and "sep" not in variant_stem and "m1a2c" not in variant_stem:
            sibling_variants.add("sep")
        if "m1a2" in (asset_root or "") and "archangel" not in veh_stem and "archangel" not in variant_stem:
            sibling_variants.add("archangel")
        if "leclerc" in (asset_root or "") and "t40" not in veh_stem and "t40" not in variant_stem:
            sibling_variants.add("40mm")
        if any("m8-mgm-166" in f for f in all_dir_files):
            sibling_variants.update({"m8-mgm-166", "mgm166"})

        # 7. Scan vehicle folder CGFs by anchor role
        cgfs = [p for p in all_dir_files if p.endswith(".cgf") and "/cutscene/" not in p]
        # SFII's current materials use the shared B-140 UV layout. Its old
        # one-piece CGF instead packs the two marked side panels into different
        # UV islands. The SF-specific DetachParts supplies the complementary
        # fittings for the shared body, without the ATDU roof platform.
        street_pair: set[str] = set()
        if (mode in ("intact", "armor") and vtag == "Challenger2-SFII_Hull01"
                and main_model_path == "objects/vehicles/mbt/challenger2b-140/challenger2b-140--challenger2-sfii.cga"):
            pair = {f"{asset_root}/challenger2b-140_turret_challenger2b-140.cgf",
                    f"{asset_root}/challenger2-sf_detachparts_turret_challenger2b-140.cgf"}
            if mode == "armor":
                # This shell shares its edges with the current body. Neither
                # the previous one-piece SF proxy nor the alternative stock02
                # panel matches that seam. Use the pair as a unit.
                pair.add(f"{asset_root}/challenger2b-140_spacedstock01_turret_challenger2b-140.cgf")
            if pair.issubset(cgfs) and not pair.intersection(sub_by_replace):
                street_pair = pair
                # The SFII flexible strip ends at the rear edge of this
                # shared rigid shell. The two CGAs use the same local frame.
                shell = f"{asset_root}/challenger2b-140_cannonbase_challenger2b-140_l30a1.cgf"
                if shell in cgfs and shell not in sub_by_replace:
                    street_pair.add(shell)
        cdf_cgf_sources = {sp.source_path for sp in parts if sp.source_path.endswith(".cgf")}
        cdf_sideskirt_slots: set[int] = set()
        for cs in cdf_cgf_sources:
            m_css = re.search(r"sideskirts?(\d+)", Path(cs).stem.lower())
            if m_css:
                cdf_sideskirt_slots.add(int(m_css.group(1)))
        role_candidates: dict[tuple[str, str, str], list[str]] = {}
        excluded_sibling_cgfs: list[tuple[str, str]] = []

        # XM1A3 uses the M1A2 turret shell AND these complementary accessory
        # meshes. Their source geometry contains the cupola/sights/MG/spare
        # wheel and rear rack, in turret-local coordinates. Keep exact names:
        # admitting every M1A2 detachparts variant also adds alternative panels.
        # Skin substitutions identify the corresponding misc sockets (Archangel
        # turret_misc, BP8 turret_misc03); normal substitution/removal gating
        # below must still run for these shared assets.
        xm1a3_shared_accessories = {
            # Loader's gun between the two glass shields on detachparts03.
            # Archangel replaces this socket and has no such shield assembly.
            **({f"{asset_root}/m1a2_guns_turret.cgf": "turret_misc02"} if mode == "intact" else {}),
            f"{asset_root}/m1a2_detachparts03_turret_m1a2.cgf": "turret_misc",
            f"{asset_root}/m1a2_detachparts_01_turret.cgf": "turret_misc03",
            # SEP detachparts contains the two launcher bodies. Archangel
            # replaces this misc group together with the roof accessories.
            f"{asset_root}/m1a2_detachparts_turret_sep.cgf": "turret_misc",
            # Archangel source substitution explicitly replaces this SEP mesh.
            f"{asset_root}/m1a2_smokecaps_turret_sep.cgf": "smoke_caps",
            # Same turret mesh family and first APS socket as M1A2. The
            # second slot uses XM1A3's own mesh and is gated independently.
            f"{asset_root}/m1a2_aps_turret_m1a2.cgf": "turret_aps",
        } if vtag == "XM1A3_Hull01" else {}

        # Some native armor modules declare ERA through SpacedArmorPart,
        # not ERAPart (Challenger 1/2). Respect that source role when deciding
        # whether separately modeled ERA is equipped.
        upgrade_era_roles = active_role_fields.get("ERAPart", set()) | {
            role for role in active_role_fields.get("SpacedArmorPart", set())
            if re.search(r"(?:^|_)era(?:_|$)", role, re.I)
        }
        inactive_era_roles = inactive_upg_fields.get("ERAPart", set()) | {
            role for role in inactive_upg_fields.get("SpacedArmorPart", set())
            if re.search(r"(?:^|_)era(?:_|$)", role, re.I)
        }
        # M1A2C and XM1A3 share these authored armor families. The native role
        # identifies ARAT/TuskV3; the CGFs embed distinct matching MTLs (including
        # the Polish skin's ARAT camo). Do not replace them with old M1A2 ERA.
        shared_abrams_era = None
        sep_v2_body = (vtag in {"M1A2-SEP-v2_Hull01", "M1A2-SEP-v2-BTN_Hull01"}
                       and Path(intact_main_cga).name.lower() == "m1a2--m1a2c.cga")
        if sep_v2_body or vtag == "XM1A3_Hull01":
            if any("tuskv3" in role.lower() for role in upgrade_era_roles):
                shared_abrams_era = "tuskv3"
            elif any("arat" in role.lower() for role in upgrade_era_roles):
                shared_abrams_era = "arat"
        upgrade_cage_roles = active_role_fields.get("CagePart", set())
        inactive_cage_roles = inactive_upg_fields.get("CagePart", set())
        upgrade_aps_roles = active_role_fields.get("APSPart", set())
        inactive_aps_roles = inactive_upg_fields.get("APSPart", set())
        upgrade_spaced_roles = active_role_fields.get("SpacedArmorPart", set())
        inactive_spaced_roles = inactive_upg_fields.get("SpacedArmorPart", set())
        hussein_model = (vtag == "Al-Hussein_Hull01"
                         and intact_main_cga == "objects/vehicles/mbt/challenger1/challenger1--challenger1hussein.cga")
        hussein_intact = mode == "intact" and hussein_model
        hussein_wreck = (mode == "wreck" and hussein_model
                         and f"{asset_root}/challenger1_cannon_l50-ruag_damaged.cgf" in cgfs)
        era_suffix = "_broken.cgf" if hussein_wreck else ".cgf"
        hussein_era = ((hussein_intact or hussein_wreck)
                       and "Al-Hussein_ERA" in upgrade_era_roles
                       and "Al-Hussein_ERA_SpacedArmor" in upgrade_spaced_roles
                       and f"{asset_root}/challenger1hussein_era01_hull{era_suffix}" in cgfs
                       and f"{asset_root}/challenger1_era01_turret_hussein{era_suffix}" in cgfs)
        hussein_pair = (hussein_intact
                        and f"{asset_root}/challenger1_cannon_l50-ruag.cgf" in cgfs
                        and self.pak_repo.exists(f"{asset_root}/cannon_l50-ruag_skinned.chr"))
        upgrade_turret_active = any(
            "turret02" in v.lower() or "upgrade" in v.lower()
            for v in active_role_fields.get("TurretPart", set())
        ) or ("upgrade" in variant_stem or "upgrade" in veh_stem)

        wreck_canon_norms: set[str] = set()
        if mode == "wreck":
            for p_w in cgfs:
                fn_w = Path(p_w).name.lower()
                if _TEST_ASSET_RE.search(fn_w) or _ALWAYS_EXCLUDED_GEOM_RE.search(fn_w):
                    continue
                if p_w in inactive_skin_geoms or p_w in inactive_upgrade_sub_geoms:
                    continue
                m_ws = re.match(r"^(.+?)(_damaged_prop|_damaged|_broken|_destroyed)\.cgf$", fn_w)
                if m_ws:
                    wreck_canon_norms.add(_norm_token(m_ws.group(1)))

        # The Falcon CDF, rigid support and both the stock and promo
        # atlases use the L50-120 layout. The directory also contains
        # the distinct Challenger 1 and Hussein assemblies.
        falcon_pair = (
            vtag == "Challenger1-Falc_Hull01"
            and intact_main_cga == "objects/vehicles/mbt/challenger1/challenger1--challenger1falcon.cga"
            and f"{asset_root}/challenger1_cannon_l50-120.cgf" in cgfs
            and (mode != "wreck" or f"{asset_root}/challenger1_cannon_l50-120_damaged.cgf" in cgfs)
        )
        # Shared directories also contain complete kits from other configurations.
        # A matching socket alone does not select those kits.
        sibling_kits = set()
        if not active_role_fields.get("SpacedArmorPart"):
            if vtag in {"T-62_Hull01", "Tiran6_Hull01"}:
                sibling_kits.update(("t-62m_applique_hull", "t-62m_applique_turret"))
            if vtag == "T-55_Hull01":
                sibling_kits.add("object155_applique01_hull")
        if vtag == "Type79_Hull01" and not active_role_fields.get("ERAPart"):
            sibling_kits.update(f"type69-ii_era{n:02d}_{suffix}"
                                for n in range(1, 5) for suffix in ("hull", "turret_type69-era"))
        for p in sorted(cgfs):
            if p in sub_dests or p in cdf_cgf_sources:
                continue
            # Filter before collecting physics-only CGFs, including the cage proxies.
            if t4_stock and re.fullmatch(
                    r"(?:g_applique_hull_azur|leclerc_(?:applique|cage|nodest)_(?:hull|turret)_azur"
                    r"(?:_damaged)?|leclerc_era(?:0[1-9]|1[0-5])_hull(?:_.*)?"
                    r"|leclerct4_hull_wraith_applique)\.cgf", Path(p).name):
                _exclude(p, "T4 stock hull without AZUR")
                continue
            if (sibling_kits and p not in sub_by_replace
                    and Path(p).stem.removesuffix("_damaged").removesuffix("_broken") in sibling_kits):
                _exclude(p, "unselected sibling kit in shared directory")
                continue
            physics_anchor = ARMOR_ONLY_BINDINGS.get((vtag, Path(p).name)) if mode == "armor" else None
            if a6_2e and re.fullmatch(
                    r"leopard2a6_(?:noeffect0[123]_|nodest_|spacedstock0[12]_)?turret_leopard2a6(?:_damaged)?\.cgf",
                    Path(p).name):
                _exclude(p, "2E turret kit replaces the A6 basket, gear and physical shell")
                continue
            if not a6_2e and Path(p).name == "leopard2a6_applique01_turret_leopard2e_proxy.cgf":
                physics_anchor = None
            if vtag == "BMD-2_Hull01" and not intact_main_cga.endswith("/bmd-2--bmd-2m.cga"):
                physics_anchor = None
            # The IT-1 shares a directory with the T-62. Its own hull, turret
            # and launcher do not select the siblings' gun or applique kits.
            if p not in sub_by_replace and (
                (vtag == "IT-1_Hull01" and intact_main_cga.endswith("/t-62--it-1.cga")
                 and Path(p).stem.removesuffix("_damaged") in {
                     "t-62_cannon_u-5ts", "tiran6_cannon_u-5ts", "t-62m_applique_hull", "t-62m_applique_turret"})
                or (vtag == "IT-1_Hull01" and Path(p).name == "it-1_missile01.cgf"
                    and mode != "wreck" and f"{asset_root}/it-1_missile_combined.cgf" in cgfs)
                or (vtag == "ZBL-09_Hull01" and Path(p).name == "zbl-09_noeffect01_turret_armor.cgf")
                or (vtag in {"AMX-13-DCA_Hull01", "Magach-6B_Hull01"}
                    and Path(p).name in {"amx-13-dca_turret02.cgf", "magach-6b_turret02_magach-6b.cgf"}
                    and not any(t.lower().endswith("turret02") for t in active_role_fields.get("TurretPart", ()))
                    and p.replace("_turret02", "_turret") in cgfs)
            ):
                continue
            if (physics_anchor and physics_anchor in node_set and p not in sub_by_replace
                    and p not in inactive_skin_geoms and p not in inactive_upgrade_sub_geoms
                    and p not in excluded_set):
                info = self._get_cry_meta(p)
                # Explicitly paired proxies may also include a dummy render mesh.
                paired_proxy = (
                    vtag in {"Leopard2_Hull01", "Leopard2A4Evo_Hull01", "Leopard2A4Revo_Hull01"}
                    and p.startswith("objects/vehicles/mbt/leopard2/") and p.endswith("_proxy.cgf")
                ) or (vtag, p) in {
                    ("OA-82-Jarmila-2_Hull01", "objects/vehicles/afv/oa-82-jarmilla/oa-82-jarmilla_noeffect01_cannonbase_oa-82-jarmilla_59recoilless.cgf"),
                    ("Merkava-IIB_Hull01", "objects/vehicles/mbt/merkava-iib/merkava-iib_applique01_turret_merkava-iib_proxy.cgf"),
                    ("Merkava-IIC_Hull01", "objects/vehicles/mbt/merkava-iib/merkava-iic_applique01_turret_merkava-iic_proxy.cgf"),
                }
                if info.get("has_physics") and (paired_proxy or self._is_collision_only_geometry_meta(info)):
                    physics_only_geoms.append(p)
                    continue
            family_path = re.sub(r"_(?:broken|damaged)\.cgf$", ".cgf", p) if mode == "wreck" else p
            # Shared directories contain several distinct vehicle assemblies.
            # Keep explicit CDF/substitution sources ahead of the directory scan.
            if p not in sub_by_replace and family_path not in sub_by_replace:
                if (vtag in {"Leopard2_Hull01", "Leopard2A4Evo_Hull01", "Leopard2A4Revo_Hull01"}
                        and asset_root == "objects/vehicles/mbt/leopard2"
                        and family_path not in sub_dests and family_path not in cdf_att_paths
                        and Path(family_path).name in {
                            "leopard2_pz87_spacedstock01_turret.cgf", "leopard2_pz87_spacedstock02_turret.cgf",
                            "leopard2_pz87_detachparts2_hull.cgf",
                        }):
                    # Pz 87's rear cylinder and turret envelopes belong to a
                    # different rig. Armor also enumerates visible plan parts,
                    # independently of physics_sources. Filter at the source.
                    alternate = ("leopard2_applique01_turret_leopard2" if vtag != "Leopard2A4Revo_Hull01"
                                 else "leopard2a4revo_applique02_turret_leopard2a4revo")
                    if (f"{asset_root}/{alternate}.cgf" in cgfs
                            and f"{asset_root}/{alternate}_proxy.cgf" in cgfs):
                        _exclude(p, "Unbound Pz 87 sibling on an A4 layout with its own assembly")
                        continue
                if (vtag == "Leopard2A4Revo_Hull01"
                        and intact_main_cga == "objects/vehicles/mbt/leopard2/leopard2--leopard2a4revo.cga"
                        and family_path == f"{asset_root}/leopard2a4revo_detachparts_cannonbase_leopard2a4revo.cgf"
                        and family_path not in sub_dests and family_path not in cdf_att_paths
                        and "cannonbase_misc02" not in sub_by_target
                        and f"{asset_root}/leopard2a4revo_detachparts_cannon_leopard2a4revo.cgf" in cgfs):
                    # Wallbreaker places the replacement at cannonbase_misc02.
                    # Inferring it at cannonbase adds it again, 576 mm behind.
                    _exclude(p, "Wallbreaker-only replacement on stock A4 Revolution")
                    continue
                if (falcon_pair and family_path not in sub_dests and family_path not in cdf_att_paths
                        and Path(family_path).name in {
                            "challenger1_cannon_l50-ruag.cgf", "challenger1_cannon_l11a5.cgf",
                            "challenger1_cannon_l30a1.cgf", "challenger1_detachparts_turret_challenger1.cgf",
                        }):
                    _exclude(p, "Different shared Challenger 1 assembly on Falcon")
                    continue
                if (vtag == "BMPT-Proto_Hull01" and intact_main_cga == "objects/vehicles/td/bmpt/bmpt--bmptprototype.cga"
                        and family_path not in sub_dests and family_path not in cdf_att_paths
                        and Path(family_path).name in {
                            "bmpt_cannon_2a42.cgf", "bmpt_cannon02_2a42.cgf", "bmpt_cannonbase_bmpt_2a42.cgf",
                            "bmpt_atgm_missile01.cgf", "bmpt_missile01.cgf", "bmpt_missile02.cgf",
                            "bmpt_missile03.cgf", "bmpt_missile04.cgf", "bmpt_nodest_cannon_atgm.cgf",
                            "bmpt_2017_detachparts_hull.cgf", "bmpt_2017_detachparts_turret.cgf",
                        }):
                    _exclude(p, "Incompatible twin or 2017 attachment on the Prototype rig")
                    continue
                if ((hussein_pair or hussein_wreck)
                        and family_path == f"{asset_root}/challenger1_cannonbase_challenger1falcon_l50-120.cgf"):
                    # This rigid shape belongs to the Falcon assembly. Its
                    # atlas conflicts with the Hussein L50-RUAG skin.
                    _exclude(p, "Falcon-only cover on Al-Hussein's L50-RUAG assembly")
                    continue
                if (hussein_era and p not in sub_dests and p not in cdf_att_paths
                        and p in {f"{asset_root}/challenger1_applique01_hull.cgf",
                                  f"{asset_root}/challenger1_applique01_children_hull.cgf",
                                  f"{asset_root}/challenger1_detachparts_turret_challenger1.cgf"}):
                    # The generic panel uses the Challenger 1 UV atlas, while
                    # both Hussein paints map slot 3 to the dedicated 99 pieces.
                    # Its companion basket also intersects the upper row,
                    # including on the matching set of _broken meshes.
                    _exclude(p, "Shared Challenger 1 accessory overlaps the Al-Hussein ERA set")
                    continue
                if (mode == "intact" and vtag == "M2020_Hull01"
                        and p in {f"{asset_root}/cheonma(m2020)_cannon02.cgf",
                                  f"{asset_root}/cheonma(m2020)_cannonbase02.cgf"}):
                    _exclude(p, "Optional roof assembly not fitted to the static Cheonma-2")
                    continue
                if (mode == "wreck" and vtag == "LynxSkyranger_Hull01"
                        and main_model_path == f"{asset_root}/lynxskyranger--lynxskyranger_damaged.cga"
                        and re.fullmatch(r"lynxskyranger_era(?:0[2-9]|[12]\d|3[01])_hull(?:_stage[123])?\.cgf", Path(p).name)):
                    _exclude(p, "Broken NERA built into the damaged hull replaces the intact panel")
                    continue
                if (vtag == "Leclerc-T40_Hull01"
                        and intact_main_cga == "objects/vehicles/mbt/leclerc/leclerc--t40.cga"
                        and family_path in {
                            f"{asset_root}/leclerc_applique_turret_azur.cgf",
                            f"{asset_root}/leclerc_cage_turret_azur.cgf",
                            f"{asset_root}/leclerc_detachparts_turret.cgf",
                        }):
                    _exclude(p, "Base/AZUR upper assembly on the dedicated T40 rig")
                    continue
                if (vtag == "MMEV_Hull01"
                        and intact_main_cga == "objects/vehicles/td/m1128/m1128--mmev.cga"
                        and ((family_path == f"{asset_root}/m1128_aps_hull.cgf"
                              and not active_role_fields.get("APSPart"))
                             or (family_path == f"{asset_root}/m1128_era_cage01_hull.cgf"
                                 and not active_role_fields.get("CagePart")
                                 and not active_role_fields.get("ERAPart"))
                             or (family_path == f"{asset_root}/m1128_applique01_hull.cgf"
                                 and not active_role_fields.get("SpacedArmorPart")))):
                    _exclude(p, "Unselected MGS hull option on the MMEV rig")
                    continue
            if (mode in ("intact", "wreck") and vtag == "Type10_Hull01"
                    and eff_skin_tag == "Type10_BattlePass05_Skin_Bundle"
                    and asset_root == "objects/vehicles/mbt/type10"
                    and p not in sub_by_replace and family_path not in sub_by_replace
                    and (f"{asset_root}/type10_bp5parts_hull" + ("_damaged" if mode == "wreck" else "") + ".cgf")
                    in sub_dests
                    and re.fullmatch(r"type10_(?:detachpart0[12]|noeffect0[1-6])_turret_type10\.cgf",
                                     Path(family_path).name)):
                # BP5 omits the stock rear basket. Its six loose bags follow
                # the same basket, not the decorated BP5 surfaces below it.
                _exclude(p, "Type10 BP5 replaces stock rack and rack contents")
                continue
            if (vtag == "Leopard2-Pz87-140_Hull01"
                    and asset_root == "objects/vehicles/mbt/leopard2"
                    and family_path.rpartition("/")[0] == asset_root
                    and Path(family_path).name in _PZ87_SIBLING_CGFS
                    and not (upgrade_cage_roles or upgrade_spaced_roles)
                    and p not in sub_by_replace and family_path not in sub_by_replace
                    and f"{asset_root}/leopard2_pz87_detachparts_hull.cgf" in cgfs):
                _exclude(p, "Pz87 has dedicated fittings, no shared Leopard 2 add-on assembly")
                continue
            if (vtag == "T-15-Kinzhal_Hull01"
                    and intact_main_cga == "objects/vehicles/td/t-15/t-15--kinzhal.cga"
                    and family_path == "objects/vehicles/td/t-15/t-15_cannon_atgm.cgf"
                    and p not in sub_by_replace
                    and "objects/vehicles/td/t-15/t-15_turret_kinzhal.cgf" in cgfs):
                # The shared two-sided HIFV mesh is authored about the centre.
                # The Kinzhal shell already contains its single offset frame
                # and the two local instances are children of that shell.
                # Its own physics-only file stays in ARMOR_ONLY_BINDINGS.
                _exclude(p, "Shared HIFV geometry conflicts with the dedicated Kinzhal frame")
                continue
            if vtag == "Type625E_Hull01" and p not in sub_by_replace:
                # This exact copy of the Jaguar rear overlay has no host on
                # either Type625E body. All 32 islands float free. It contains
                # no physics, and the turret overlay is an unrelated local mesh.
                if (mode in ("intact", "wreck")
                        and p == "objects/vehicles/td/type625e/type625e_smokecaps_hull.cgf"
                        and p not in sub_dests and p not in cdf_att_paths
                        and hashlib.sha256(self.pak_repo.read_bytes(p)).hexdigest()
                        == "729b08db33d86c36cb7beb385bdc7ef13c9e3ef24561043ca2960502659ca62b"):
                    _exclude(p, "Jaguar rear overlay has no matching Type625E surface")
                    continue
                # These are byte-identical Jaguar files (including the
                # embedded material and node names). Its separate moving
                # subassembly has no equivalent hinge tree on this CGA.
                # Do not reject shared assets based on an MTL name alone.
                if re.fullmatch(
                        r"objects/vehicles/td/type625e/type625e_(?:cannon02_(?:door|(?:door)?servo[ab][12]|sleeve|stand)|atgm_type625e)\.cgf",
                        family_path):
                    _exclude(p, "Unbound Jaguar spare with no matching Type625E assembly")
                    continue
            if (vtag == "Type100-CSV_Hull01"
                    and p == "objects/vehicles/mbt/type100-csv/type100-csv_smokecaps_turret.cgf"
                    and f"{asset_root}/type100-csv_turret.cgf" in cgfs):
                # The turret's 1,104-face slot already carries this pair.
                # The one smoke_caps socket is on the hull, at the rear.
                _exclude(p, "Turret has embedded caps, rear socket belongs to the hull")
                continue
            # The common directory also contains Kinzhal's local-space
            # accessory. On the HIFV rig NoEffect01 is a zero placeholder
            # below the body; only the Kinzhal rig has the offset socket.
            if (vtag == "T-15_Hull01" and family_path == "objects/vehicles/td/t-15/t-15_noeffect01_hull.cgf"
                    and p not in sub_by_replace):
                _exclude(p, "Kinzhal accessory has no matching placement on the HIFV body")
                continue
            if (vtag == "Abrams-AGDS_Hull01"
                    and family_path == "objects/vehicles/mbt/m1a1/m1a1_smokecaps_turret_m1a1.cgf"):
                _exclude(p, "The AGDS turret has its own cap mesh")
                continue
            if (mode in ("intact", "wreck") and vtag == "Leclerc-Termi_Hull01"
                    and Path(intact_main_cga).name.lower() == "leclerc--t4-140.cga"
                    and family_path == "objects/vehicles/mbt/leclerc/leclerc_applique_turret_azur.cgf"
                    and p not in sub_by_replace):
                # T4 shares the AZUR hull kit, but this separate mesh adds
                # the AZUR rear platform and roof assembly to the T4 top.
                _exclude(p, "AZUR rear/roof accessory does not belong to the T4 turret")
                continue
            if (vtag == "B1Centauro155_Hull01" and not upgrade_aps_roles
                    and family_path == "objects/vehicles/td/b1centauro/b1centauro_aps_hull.cgf"):
                _exclude(p, "Shared optional hull mesh: FH70 has no corresponding upgrade or CDF attachment")
                continue
            if (mode == "armor" and vtag == "KF41_Hull01"
                    and p == "objects/vehicles/afv/kf41/lynxskyranger_spacedstock01_cannonbase.cgf"
                    and "cannonbase_armor_spaced_stock" in node_set
                    and "cannonbase_armor_spaced_stock01" not in node_set
                    and p not in sub_by_replace
                    and "objects/vehicles/afv/kf41/kf41_cannon.cgf" in cgfs):
                # The numbered shell fits the Skyranger mesh. KF41 has the
                # unnumbered socket and its own 38 faces already occur in
                # KF41_cannon. The similarly named shared hull pieces stay.
                _exclude(p, "Skyranger numbered physics shell has no matching KF41 socket")
                continue
            if (vtag == "KF41_Hull01" and "missilemount" not in node_set
                    and family_path in {
                        "objects/vehicles/afv/kf41/lynxskyranger_atgm_launcher.cgf",
                        "objects/vehicles/afv/kf41/lynxskyranger_sight_gunner.cgf",
                    }):
                # Byte-identical Lynx turret copies. The KF41 CGA has neither
                # the Lynx mount nor its raised sight socket. Keep shared hull files.
                _exclude(p, "Skyranger sibling turret geometry without its source mount")
                continue
            if p in _SOURCE_ANIMATION_SCENE_GEOMETRIES:
                _exclude(p, "Animation authoring CGF duplicates separately assembled source parts")
                continue
            if mode != "wreck" and p in {
                "objects/vehicles/td/pereh/pereh_cannonbase.cgf",
                "objects/vehicles/mbt/bmt-72-140/bmt-72-140_nodest_cannonbase.cgf",
            }:
                # qwe_default slot 0 placeholders, superseded by Pereh's
                # UV-authored fakecannon or BMT's CHR/spacedstock cover.
                # physics_sources remains independent of the visible assembly.
                _exclude(p, "Source placeholder superseded by authored render mesh")
                continue
            fn = Path(p).name.lower()
            stem_fn = Path(p).stem.lower()
            family_name = stem_fn.removesuffix("_damaged").removesuffix("_broken")
            if (vtag == "K-153_Hull01" and mode == "intact"
                    and eff_skin_tag != "K-153_CNAA2021_Skin_Bundle"
                    and p == "objects/vehicles/afv/k153/k153_detachparts_hull.cgf"):
                # All eight faces are rear-window decals. The ordinary hull
                # and Rubber Duck tables also contain the ChinaAA print.
                _exclude(p, "Awakening rear-window artwork belongs only to CNAA2021")
                continue
            if p not in sub_dests and p not in cdf_att_paths and p not in sub_by_replace:
                if (mode == "armor" and vtag in {"Challenger2_Hull01", "Challenger2-BTN_Hull01"}
                        and p == "objects/vehicles/mbt/challenger2/challenger2_detachparts_hull.cgf"
                        and _matches_source_crcs(self.pak_repo, ((p, 0x1d5c9b69),))):
                    # Only the two rear drums have physics in this file.
                    # Intact rendering retains its unrelated side and front fittings.
                    _exclude(p, "Rear drum GHD outside the Challenger 2 hull fit")
                    continue
                if (m8_outer_fit and family_name in {"m8_applique01_turret", "m8_applique02_turret"}):
                    # 04 carries the same inner shell as 02 without its pair
                    # of pods. 01 is a separate perforated shell with a third
                    # pair. Only 03 lines up with the selected caps.
                    _exclude(p, "M8 120 uses the 04 backing and the 03 outer turret set")
                    continue
                if (m8_120
                        and family_name == "m8_cannon_xm35"
                        and self.pak_repo.exists(p.replace("_xm35", "_xm291"))):
                    # The 120 configurations and their painted atlases are
                    # paired with XM291. XM8 shares the folder and uses XM35.
                    _exclude(p, "XM8 barrel on an M8 120 configuration")
                    continue
                if ch2_family and family_name in {"challenger2_aps_turret_challenger2",
                                                  "challenger2b-140_aps_turret_challenger2b-140",
                                                  "challenger2b-140_aps2_turret_challenger2b-140",
                                                  "challenger2_aps2_turret_challenger2"}:
                    _exclude(p, "Challenger 2 uses the paired APS from the upgrade replacement table")
                    continue
                if (vtag == "NGAFV_Hull01" and family_name == "ngafv_applique01_hull"
                        and "NGAFV_ERA" in upgrade_era_roles and not upgrade_spaced_roles):
                    _exclude(p, "Unselected exterior shell covers the NERA panels")
                    continue
                if (vtag in {"M8_Hull01", "M8-BTN_Hull01"}
                        and family_name in {"m8_noeffect01_turret", "m8_noeffect02_turret",
                                            "m8_smokecaps_turret", "m8_smokecaps_turret02"}
                        and self.pak_repo.exists(f"{asset_root}/m8_smokecaps_turret03.cgf")):
                    _exclude(p, "Loose stowage or lower-level cover on the level 3 M8")
                    continue
                if vtag == "Merkava-IV_Hull01" and family_name == "merkava4_aps2_turret":
                    _exclude(p, "Mk.4 uses the standard APS assembly, not the alternative APS2")
                    continue
                if (vtag == "Leclerc-AZUR_Hull01" and "Leclerc-AZUR_Armor_Applique01" not in active_set
                        and family_name in {"g_applique_hull_azur", "leclerc_applique_hull_azur",
                                            "leclerc_cage_hull_azur", "leclerc_nodest_hull_azur",
                                            "leclerc_applique_turret_azur", "leclerc_cage_turret_azur",
                                            "leclerc_nodest_turret_azur"}):
                    _exclude(p, "Leclerc base configuration uses stock skirts and stock physics")
                    continue
                if (vtag in {"M1A2-SEP-v2_Hull01", "M1A2-SEP-v2-BTN_Hull01"}
                        and family_name == "m1a2_noeffect01_turret_m1a2"):
                    _exclude(p, "Shared loose stowage outside the selected M1A2C fit")
                    continue
            if (vtag == "M8-MGM-166_Hull01"
                    and "M8-MGM-166_Applique_L2" in upgrade_spaced_roles
                    and Path(family_path).name in {"m8_applique03_hull.cgf", "m8_detachparts_applique03_hull.cgf"}
                    and p not in sub_by_replace):
                # L2 keeps the 01 and 02 panels and original front fittings.
                # The third set adds a wider shell and a second row of lights.
                _exclude(p, "Shared M8 level-3 overlay excluded for the MGM-166 level-2 configuration")
                continue
            if vtag == "M8-MGM-166_Hull01" and fn.startswith("m8_") and any(token in fn for token in ("_cannon", "_turret")):
                _exclude(p, "LOSAT has its own missile turret; shared M8 gun-tank turret/cannon parts are inactive")
                continue
            stem_canon_w = re.sub(r"(_damaged_prop|_damaged|_broken|_destroyed)$", "", stem_fn)
            if (vtag == "Wiesel1_Hull01" and Path(intact_main_cga).name == "wiesel1--rmk25.cga"
                    and stem_canon_w in {"wiesel1_cannon_rh202", "wiesel1_turret_e6-ii-a1",
                                         "wiesel1_cannonbase_e6-ii-a1_rh202"}):
                _exclude(p, "RMK25 uses the second joint chain, not the shared RH202 assembly")
                continue
            if vtag == "M60A1_Hull01" and fn in {
                    "m60a3_detachparts02_hull.cgf", "m60a3_detachparts_turret_m60a3.cgf",
                    "m60a3_detachparts_era_turret_m60a3.cgf"}:
                _exclude(p, "M60A1 has its own turret fittings and an integrated second hull set")
                continue
            if (vtag == "M60A1_Hull01" and fn == "m60a1_detachparts_turret_m60a1.cgf"
                    and ("M60A1_Armor_ERA" in active_set or
                         (mode == "intact" and eff_skin_tag == "M60A1_S7TH02_Skin_Bundle"))):
                _exclude(p, "Alternate M60A1 turret attachment selected")
                continue
            if stem_canon_w in inactive_files:
                _exclude(p, "Inactive visual module slot")
                continue
            if ("VN20_Armor_Turret02" in active_set and
                    re.fullmatch(r"vn20_(?:era\d+|cage|spacedstock01)_turret", stem_canon_w)):
                _exclude(p, "VN20 first turret only")
                continue
            if (vtag == "T-80BVM_Hull01" and "T-80BVM_Armor_ERA" not in active_set and
                    re.fullmatch(r"t-80bvm_era2\d\d_hull", stem_canon_w)):
                _exclude(p, "T-80BVM secondary layer not selected")
                continue
            if (mode == "intact" and vtag == "MMEV_Hull01"
                    and p == "objects/vehicles/td/m1128/m1128_cannon_ik.cgf"
                    and main_model_path == f"{asset_root}/m1128--mmev.cga"
                    and node_parents_map.get("cannon02") == "cannonbase02"
                    and p not in sub_by_replace and p not in inactive_skin_geoms
                    and p not in inactive_upgrade_sub_geoms):
                # Despite the suffix this is a 1,952-triangle render mesh
                # authored for M1128_Turret_MMEV, not a rig helper.
                _add_part(AttachmentSpec(Path(p).stem, p, "cannon02", None, "cannon", True))
                continue
            if _ALWAYS_EXCLUDED_GEOM_RE.search(fn):
                _exclude(p, "Proxy/hitbox/map_asset geometry excluded")
                continue
            m_pss = re.search(r"sideskirts?(\d+)", fn)
            if m_pss and int(m_pss.group(1)) in cdf_sideskirt_slots:
                _exclude(p, "Superseded by CDF sideskirt attachment")
                continue
            is_dmg = fn.endswith(("_damaged.cgf", "_broken.cgf", "_destroyed.cgf", "_damaged_prop.cgf"))
            if mode != "wreck" and (is_dmg or _NON_INTACT_ASSET_RE.search(fn)):
                _exclude(p, "Non-intact/proxy/damaged asset excluded in intact/armor mode")
                continue
            if _TEST_ASSET_RE.search(fn):
                _exclude(p, "Test/unequipped geometry excluded")
                continue
            if p in inactive_skin_geoms or p in inactive_upgrade_sub_geoms or self._is_skin_only_file(p, veh_stem, variant_stem):
                continue
            if ("_upgrade" in stem_canon_w or "02upgrade" in stem_canon_w) and not upgrade_turret_active and "tiran6" not in fn:
                _exclude(p, "Inactive upgrade-variant geometry excluded")
                continue
            retain_centre = False
            if (mode == "wreck" and vtag == "Type625E_Hull01"
                    and p == "objects/vehicles/td/type625e/type625e_detach_suspension.cgf"
                    and not ({p, p[:-4] + "_damaged.cgf"} &
                             (set(sub_by_replace) | sub_dests | cdf_att_paths))):
                from .wreck_attachments import use_centre_suspension
                retain_centre = use_centre_suspension(self.pak_repo, main_model_path, p)
            if mode == "wreck" and not is_dmg and not retain_centre:
                if (
                    self.pak_repo.exists(p[:-4] + "_damaged.cgf")
                    or self.pak_repo.exists(p[:-4] + "_broken.cgf")
                    or self.pak_repo.exists(p[:-4] + "_destroyed.cgf")
                    or _norm_token(stem_fn) in wreck_canon_norms
                ):
                    _exclude(p, "Superseded by wreck geometry")
                    continue
            m_nd_sc = re.search(r"_(nodest|smokecaps)(\d+)_", fn)
            if m_nd_sc:
                kind_ns, idx_ns = m_nd_sc.group(1), m_nd_sc.group(2)
                if kind_ns == "smokecaps":
                    has_ns_node = f"smoke_caps{idx_ns}" in node_set or f"smoke_caps{int(idx_ns):02d}" in node_set
                else:
                    nd_part = "cannonbase" if "cannonbase" in fn else ("turret" if "turret" in fn else "hull")
                    has_ns_node = f"{nd_part}_nodest{idx_ns}" in node_set or f"{nd_part}_nodest{int(idx_ns):02d}" in node_set
                if not has_ns_node:
                    continue
            sibling_extra_tokens = extra_active_tokens - active_cannon_tokens
            if (p == "objects/vehicles/afv/ampv-30/ampv-30--lattice.cgf"
                    and Path(intact_main_cga).name == "ampv-30--ampv-30.cga"
                    and "hull_lattice" in node_set):
                _exclude(p, "Identical hull_lattice geometry is already embedded in the main CGA")
                continue
            if asset_root == "objects/vehicles/afv/vbl":
                model = next((m for m in ("atgm", "rh202", "tow")
                              if re.search(rf"(?:^|_){m}(?:_|\.|$)", fn)), "")
                if model and model not in Path(intact_main_cga).stem.lower():
                    _exclude(p, "CGF weapon model differs from active VBL CDF")
                    continue
            # XM1A3's optional 120 mm module is represented by the shared
            # M1A2 M256 mesh. Preserve that one alias for sibling filtering;
            # broad caliber aliases would re-admit unrelated 2A46/M68 parts.
            if veh_stem == "xm1a3" and "m256" in active_cannon_tokens:
                sibling_extra_tokens.add("m256")
            if veh_stem == "xm247" and "smokecaps" in fn and "gau8" in fn:
                _exclude(p, "Sibling M48-GAU8 smoke-cap mesh excluded; XM247 mesh is present")
                continue
            if vtag == "XM1A3_Hull01" and fn == "m1a2_smokecaps_turret_m1a2.cgf":
                _exclude(p, "XM1A3 source smoke substitution identifies the SEP base mesh")
                continue
            if vtag == "M1A2-SEP-v2_Hull01" and fn == "m1a2_smokecaps_turret_sep.cgf":
                _exclude(p, "M1A2C launcher bodies use the M1A2 cap positions, not the SEP/XM1A3 positions")
                continue
            # The SEP CGA shares all 16 hull sockets with XM1A3. The second
            # bank is the outer layer of TuskV3 only. Match the damaged
            # counterpart through the same role, never a turret namesake.
            era_family = Path(family_path).name if sep_v2_body else fn
            shared_armor = bool(shared_abrams_era and re.fullmatch(
                rf"xm1a3_era0[1-8]_{shared_abrams_era}_hull\.cgf", era_family))
            if sep_v2_body and shared_abrams_era == "tuskv3":
                outer = re.fullmatch(r"xm1a3_era(09|1[0-6])_tuskv3_hull\.cgf", era_family)
                if outer and f"hull_armor_era{outer[1]}" in node_set:
                    shared_armor = True
            if shared_abrams_era and (re.fullmatch(r"m1a2_era0[1-8]_hull\.cgf", era_family)
                    or (re.fullmatch(r"xm1a3_era0[1-8]_(?:arat|tuskv3)_hull\.cgf", era_family) and not shared_armor)):
                _exclude(p, f"Native ERA role selects shared {shared_abrams_era} armor family")
                continue
            if (ch2_paired and mode == "armor" and fn == "challenger2b-140_nodest_turret_challenger2b-140.cgf"
                    and f"{asset_root}/challenger2_nodest_turret_challenger2.cgf" in cgfs):
                _exclude(p, "ATDU roof proxy extends beyond the Challenger 2 turret")
                continue
            if (ch2_paired and mode == "wreck" and fn.startswith("challenger2b-140_cage01_turret_")
                    and f"{asset_root}/challenger2b-140_applique01_turret_challenger2_damaged.cgf" in cgfs):
                # The short intact cheeks stop at the rear basket. The wreck
                # applique already includes the basket (Cage slot 2) as well.
                _exclude(p, "Challenger 2 wreck applique includes its own rear cage")
                continue
            if (challenger_family and fn in {"challenger2-sf_detachparts_turret_challenger2b-140.cgf",
                                             "challenger2-sf_detachparts_turret_challenger2b-140_damaged.cgf",
                                             "challenger2b-140_detachparts_turret_challenger2b-140_damaged.cgf",
                                             "challenger2b-140_detachparts_turret_challenger2b-140.cgf"}):
                _exclude(p, "SFII and ATDU roof assemblies are not fitted to the standard Challenger 2 skins")
                continue
            if street_pair and fn in {"challenger2-sf_turret_challenger2-sf.cgf",
                                       "challenger2b-140_detachparts_turret_challenger2b-140.cgf"}:
                _exclude(p, "SFII uses shared body with SF-specific fittings and matching UVs")
                continue
            if (mode == "intact" and vtag == "Challenger2-140_Hull01"
                    and fn == "challenger2b-140_applique01_turret_challenger2.cgf"
                    and f"{asset_root}/challenger2b-140_cage01_turret_challenger2b-140.cgf" in cgfs
                    and "CagePart" in active_role_fields):
                _exclude(p, "ATDU cage already includes its side panels. The short Challenger 2 overlay covers the skin decals.")
                continue
            if (vtag == "Challenger2-140_Hull01"
                    and Path(intact_main_cga).name == "challenger2b-140--challenger2b-140.cga"
                    and fn in {"challenger2-sf_detachparts_turret_challenger2b-140.cgf",
                               "challenger2b-140_cage01_turret_challenger2.cgf",
                               "challenger2b-140_spacedstock01_turret_challenger2.cgf"}):
                _exclude(p, "ATDU source turret uses Challenger2b-140 accessories/cage, not SF or base Challenger2 alternatives")
                continue
            if (asset_root == "objects/vehicles/mbt/m1a1" and "agds" not in variant_stem
                    and (fn == "m1a1_cannon_atgm.cgf" or
                         (mode == "wreck" and vtag in {"M1A1_Hull01", "M1A1-Storm_Hull01"}
                          and fn == "m1a1_cannon_atgm_damaged.cgf"))):
                _exclude(p, "AGDS ATGM mesh uses Oerlikon35mm material; not an M256 attachment")
                continue
            shared_misc_anchor = xm1a3_shared_accessories.get(p)
            agds_body = (vtag == "Abrams-AGDS_Hull01"
                         and family_path == "objects/vehicles/mbt/m1a1/m1a1_spacedstock01_hull.cgf")
            # The Kastet and Scorpion 90 hull CGAs have the same 14,282
            # triangles, UVs and positions. The different upper assembly
            # should not suppress the individual shared lower-body CGFs.
            kastet_body = (
                vtag == "FV101-Kastet_Hull01"
                and intact_main_cga == "objects/vehicles/lt/scorpion90/scorpion90--kastet.cga"
                and Path(family_path).stem in {"scorpion90_detachparts01_hull",
                                               "scorpion90_detachparts02_hull",
                                               "scorpion90_spacedstock01_hull",
                                               "scorpion90_noeffect02_hull"})
            # The SFII also shares the B-140 rigid shell in its damaged
            # layout. No SFII-specific replacement is present in this body.
            street_wreck_shell = (
                mode == "wreck" and vtag == "Challenger2-SFII_Hull01"
                and main_model_path == "objects/vehicles/mbt/challenger2b-140/challenger2b-140--challenger2-sfii_damaged.cga"
                and p == f"{asset_root}/challenger2b-140_cannonbase_challenger2b-140_l30a1_damaged.cgf"
                and p not in sub_by_replace and family_path not in sub_by_replace)
            a6_peer = a6_2e and re.fullmatch(
                r"leopard2a6_(?:nodest_|spacedstock0[12]_|applique01_)?turret_leopard2e\.cgf",
                Path(family_path).name)
            if (not kastet_body and not street_wreck_shell and p not in street_pair and not a6_peer
                    and not shared_misc_anchor and not shared_armor and not agds_body
                    and self._is_foreign_sibling_variant(p, veh_stem, variant_stem, sibling_variants,
                                                        extra_active_tokens=sibling_extra_tokens)):
                excluded_sibling_cgfs.append((p, f"Sibling variant asset excluded for {variant_stem or veh_stem}"))
                continue
            if is_brenus and "_era" in fn and not brenus_era_active:
                _exclude(p, "Brenus ERA not active")
                continue
            if is_t90m:
                m_t90e = re.match(r"t-90m_era(\d+)_", fn)
                if m_t90e:
                    era_idx = int(m_t90e.group(1))
                    # Source EraVer1 contains the common meshes. EraVer2 and
                    # EraVer3 have mutually exclusive 100 / 200 socket sets.
                    if era_idx >= 100 and era_idx // 100 != t90m_layer:
                        _exclude(p, "T-90M inactive variant layer")
                        continue
            if fn == "amx-30b_detachpart_turret_amx-30b.cgf" and has_cdf_physbags_turret:
                _exclude(p, "Superseded by CDF physbags_skinned.chr on turret")
                continue
            if fn == "merkava4m_noeffect01_hull.cgf" and has_cdf_physbags_hull:
                _exclude(p, "Superseded by CDF physbags_hull_skinned.chr on hull")
                continue
            if "_cable_" in fn and has_cdf_cable:
                _exclude(p, "Superseded by CDF cable attachment")
                continue
            # Object 225 uses two independent render meshes. Native emptygeo
            # targets only the caps, and the other CGF lacks a NoEffect04 token.
            if (vtag == "Object225_Hull01" and _OBJ225_GRENADES not in active_set
                    and stem_canon_w in {"object225_turret_smokemortero", "object225_turret_smokecaps"}):
                _exclude(p, "Object 225 exhaust option hides the complete smoke model")
                continue
            if tos_variant:
                rack, template, sockets = tos_variant
                if stem_canon_w.startswith("tos-1m_cannon_") and stem_canon_w != rack:
                    _exclude(p, "Other TOS-1M module variant")
                    continue
                if stem_canon_w.startswith(("tos-1m_missile", "tos-1m_real_missile")):
                    if mode == "wreck" or stem_canon_w != template:
                        _exclude(p, "Not the selected TOS-1M static display template")
                        continue
                    # Suffix 01/02 identifies a mesh type, not a socket index.
                    for index in sockets:
                        socket = f"missile{index:02d}"
                        if socket in node_set:
                            _add_part(AttachmentSpec(f"{template}__{socket}", p, socket,
                                                     None, "ordnance", True))
                        else:
                            warnings.append(f"TOS-1M 缺少模型节点 {socket}")
                    continue
                if stem_canon_w == "tos-1m_aps_hard" and "TOS-1M_Armor_hardAPS" not in active_set:
                    _exclude(p, "Inactive TOS-1M hard APS proxy")
                    continue
            if is_boxer_riwp:
                m_bc = re.match(r"boxertracked_cannon0([1-5])\.cgf$", fn)
                if m_bc:
                    want_fn = _BOXER_RIWP_WEAPON_MAP[selected_boxer_cannon][0]
                    if fn != want_fn:
                        # The hybrid contains the same 3,506-face port rack as
                        # 03, but only its starboard half has MeshPhysicsData.
                        if (hybrid and mode == "armor" and fn == "boxertracked_cannon03.cgf"
                                and f"{asset_root}/{want_fn}" in cgfs and "cannon02" in node_set):
                            physics_only_geoms.append(p)
                            continue
                        _exclude(p, f"Unselected Boxer RIWP weapon ({selected_boxer_cannon} active)")
                        continue
                m_bm = re.match(r"boxertracked_missile(\d+)\.cgf$", fn)
                if m_bm:
                    allowed_missiles = _BOXER_RIWP_MISSILE_MAP.get(selected_boxer_cannon, set())
                    if hybrid and mode == "wreck":
                        allowed_missiles = {45, 46, 47, 48}
                    if int(m_bm.group(1)) not in allowed_missiles:
                        _exclude(p, f"Unselected Boxer RIWP missile ({selected_boxer_cannon} active)")
                        continue

            anchor, cat = self._infer_anchor_and_category(p, node_set, atgm_mount_node=atgm_mount_node)
            # The Armata roof MG uses the second recoil controller. Its filename
            # would otherwise put it inside the main gun.
            if (mode in ("intact", "armor") and vtag in {"T-14_Hull01", "T-14-BTN_Hull01", "T-14-152_Hull01"}
                    and p == "objects/vehicles/mbt/t-14armata/t-14armata_cannon_mg.cgf"
                    and "cannon02" in node_set):
                anchor = "cannon02"
            # Gepard's right KDA mesh is called cannon02, but both its CGA
            # socket and its ANM controller are cannon03. The damaged pair
            # is already combined in gepard_cannon_damaged.cgf.
            if (mode in ("intact", "armor") and vtag == "Gepard_Hull01"
                    and p == "objects/vehicles/mbt/gepard/gepard_cannon02.cgf"
                    and "cannon03" in node_set and "cannon02" not in node_set):
                anchor, cat = "cannon03", "attachment"
            if (vtag == "M60A3-SLEP_Hull01" and intact_main_cga == "objects/vehicles/mbt/m60a3/m60a3--slep.cga"
                    and "M60A3-SLEP_Cage" in active_role_fields.get("CagePart", ())
                    and p not in sub_dests and p not in cdf_att_paths):
                # The shared folder also supplies the ordinary A3's optional
                # M60A3_ERA kit. The SLEP stock role selects its own two
                # shells; it has no such upgrade. Leave any explicit override.
                if (not upgrade_era_roles
                        and re.fullmatch(r"m60a3_era\d+_(?:hull|(?:turret|cannonbase)_m60a3)", stem_canon_w)
                        and f"{asset_root}/m60a3_slep_hull.cgf" in cgfs
                        and f"{asset_root}/m60a3_slep_turret_m60a3.cgf" in cgfs):
                    _exclude(p, "Shared M60A3 ERA module is absent from this SLEP configuration")
                    continue
                # SLEP's spaced-armor meshes occupy the two cage sockets.
                # The turret cage and the full, separately textured turret
                # do not compete for the same slot.
                cage = {"m60a3_slep_turret_m60a3": "turret_armor_cage01",
                        "m60a3_slep_hull": "hull_armor_cage01"}.get(stem_canon_w)
                if cage in node_set:
                    anchor, cat = cage, "attachment"
            if p == a6_panel:
                anchor, cat = "turret_armor_spaced01", "attachment"
            if (vtag == "CATTB_Hull01"
                    and intact_main_cga == "objects/vehicles/mbt/cattb/cattb--cattb.cga"
                    and {"noeffect04", "noeffect05", "noeffect07"} <= node_set):
                if fn in _CATTB_REAR_PROPS:
                    anchor, cat = _CATTB_REAR_PROPS[fn], "attachment"
                elif fn == "cattb_noeffect04_turret_cattb.cgf" and "noeffect06" not in node_set:
                    _exclude(p, "Mirror prop without its own CATTB socket; 04 already carries a different mesh")
                    continue
            if tos_variant and stem_canon_w in _TOS_ATTACHMENTS:
                anchor, cat = _TOS_ATTACHMENTS[stem_canon_w]
                if upgrade_aps_roles and stem_canon_w.endswith("_sensor"):
                    anchor = "cannonbase_aps" if stem_canon_w == "tos-1m_cannonbase_sensor" else "turret_aps"
                    cat = "aps"
                if anchor not in node_set:
                    _exclude(p, f"Missing TOS-1M attachment node {anchor}")
                    continue
            if is_boxer_riwp and re.fullmatch(r"boxertracked_cannon0[1-5]\.cgf", fn) and "cannon02" in node_set:
                # The five selectable missile pods share the cannon02 socket;
                # their filenames are loadout numbers, not CGA bone numbers.
                anchor, cat = "cannon02", "cannon"
            if shared_misc_anchor:
                anchor, cat = (shared_misc_anchor, "attachment") if shared_misc_anchor in node_set else (None, "attachment")
            if hybrid and mode == "intact" and fn in {"boxertracked_missile43.cgf", "boxertracked_missile44.cgf"}:
                # The 47/48 files contain just the caps. These CGA sockets
                # coincide with 43/44 but belong to the selected weapon.
                anchor = "missile47" if fn.endswith("43.cgf") else "missile48"
            if (vtag == "CV90120-Ghost_Hull01" and mode != "wreck" and "turretsight" in node_set
                    and p == "objects/vehicles/lt/cv90120-t-ghost/cv90120_turret02_cv90120-t ghost.cgf"):
                anchor, cat = "turretsight", "attachment"
            if (
                vtag == "XM1A3_Hull01"
                and fn in {
                    "xm1a3_noeffect01_turret_m1a2.cgf",
                    "xm1a3_noeffect02_turret_m1a2.cgf",
                    "xm1a3_noeffect03_turret_m1a2.cgf",
                }
                and f"{asset_root}/xm1a3_noeffect01_turret_xm1a3.cgf" in seen_dir_files
            ):
                # The complete turret-local XM1A3 stowage group replaces the
                # old separately posed props. Combining both sets causes the
                # reported rear-box intersections. Keep the rack/roof meshes;
                # skin replacement of NoEffect01 must also remove its contents.
                _exclude(p, "Superseded by complete XM1A3 NoEffect01 accessory group")
                continue
            if (
                "_smokecaps_hull" in fn
                and "hull" in node_set
                and vtag not in ("MMEV_Hull01", "Type100-CSV_Hull01")
                and any(
                    "smokecaps" in Path(other).stem.lower()
                    and "turret" in Path(other).stem.lower()
                    for other in cgfs
                )
            ):
                # Some shared vehicle folders define a separate CGF for hull
                # and turret launchers but expose only one (turret) smoke_caps
                # node. Keep the explicitly named hull instance on the hull.
                anchor, cat = "hull", "attachment"
            # Epocha is a separate CGA layout. The unnumbered turret and
            # legacy cannon02 use the other CGA and the non-Epocha atlas.
            # Their wreck filenames must not outrank the matching mesh.
            if (vtag == "BMP-Kurganets-25_Hull01"
                    and Path(intact_main_cga or main_model_path).name in {
                        "kurganec25--kurganec25epocha.cga", "kurganec25--kurganec25epochabp6.cga"}
                    and p not in sub_dests and p not in cdf_att_paths):
                if fn in {"kurganec25_turret.cgf", "kurganec25_turret_damaged.cgf",
                          "kurganec25_cannon02.cgf", "kurganec25_cannon02_damaged.cgf"}:
                    _exclude(p, "Different Kurganec25 CGA and turret material family")
                    continue
                if fn in {"kurganec25_turret02.cgf", "kurganec25_turret02_damaged.cgf"}:
                    anchor, cat = "turret", "turret"
            # MMEV's smoke_caps belongs to hull; MGS's belongs to cannonbase.
            # The two shared files are alternative socket-local assemblies,
            # not a second launcher at the hull origin.
            if vtag in {"MMEV_Hull01", "M1128Stryker_Hull01"}:
                wrong_caps = ("m1128_turret_smokecaps.cgf" if vtag == "MMEV_Hull01"
                              else "m1128_smokecaps_hull.cgf")
                if fn == wrong_caps:
                    _exclude(p, "Smoke assembly belongs to the other M1128/MMEV CGA")
                    continue
            if (
                shared_msl_misc_parent
                and anchor == "cannon02"
                and cat == "ordnance"
                and re.search(r"(?:^|_)launcher\d*\.cgf$", fn)
                and shared_msl_misc_parent in node_set
            ):
                anchor = shared_msl_misc_parent
            if (
                cat == "ordnance"
                and anchor in ("cannon02", "cannonbase02")
                and "turret" in node_set
                and "launcher" in fn
            ):
                awpos = self._cga_world_pos(anchor_meta, anchor)
                l_bb = self._get_cry_meta(p).get("bbox_m")
                if (
                    abs(awpos[0]) > 0.4
                    and l_bb
                    and l_bb[0][0] < -0.5
                    and l_bb[1][0] > 0.5
                    and abs(l_bb[0][0] + l_bb[1][0]) < 0.25
                ):
                    anchor = "turret"
            if is_boxer_riwp and re.match(r"boxertracked_cannon0([1-5])\.cgf$", fn):
                anchor, cat = ("cannon02" if "cannon02" in node_set else "cannon"), "cannon"
            if not anchor:
                continue
            m_ne_fn = re.search(r"_(noeffect\d+)", Path(p).stem.lower())
            if m_ne_fn and m_ne_fn.group(1) != anchor.lower() and anchor.lower() in ("hull_misc", "hull"):
                awpos_ne = self._cga_world_pos(anchor_meta, anchor.lower())
                bb_ne = self._get_cry_meta(p).get("bbox_m")
                if max(abs(awpos_ne[0]), abs(awpos_ne[1]), abs(awpos_ne[2])) < 0.05 and bb_ne and bb_ne[0][2] < -0.1:
                    _exclude(p, f"Orphaned {m_ne_fn.group(1)} without CGA node would sink at origin")
                    continue
            if fn.startswith("door_skinned") and any(c.endswith("door_skinned.chr") for c in all_dir_files):
                _exclude(p, "Superseded by animated door_skinned.chr")
                continue
            if fn == "launcher.cgf" and any(Path(c).name.lower() == "launcher.chr" for c in all_dir_files):
                _exclude(p, "Superseded by animated launcher.chr")
                continue
            if mode != "armor" and self._is_redundant_or_misanchored_full_hull_armor(p, anchor, cat, anchor_meta, node_set):
                _exclude(p, f"Redundant or mis-anchored full-hull {cat} wrap on {anchor}")
                continue
            if (_norm_comp_tokens(anchor) & removed_components) or (
                m_ne_fn and (_norm_comp_tokens(m_ne_fn.group(1)) & removed_components)
            ):
                _exclude(p, f"Component {anchor} removed by RemoveComponents")
                continue

            # Native default=0 upgrade gating (71 vehicles / 526 parts leak prevention)
            if not self._is_physics_proxy_only_meta(self._get_cry_meta(p)):
                if not upgrade_era_roles and inactive_era_roles and ("_cage" not in stem_canon_w or not upgrade_cage_roles) and (cat == "era" or re.search(r"_era\d*_", fn) or stem_canon_w.endswith("_era")):
                    _exclude(p, "Inactive upgrade ERA excluded in stock/default configuration")
                    continue
                has_tier2_era_active = any(
                    re.search(r"(?:era_?[23]|era0[23]|applique)", r.lower())
                    for r in active_role_fields.get("ERAPart", set())
                )
                if upgrade_era_roles and inactive_era_roles and not has_tier2_era_active and cat == "era" and re.search(r"_era(?:2\d\d|3\d|_applique)", stem_canon_w):
                    _exclude(p, "Inactive tier-2/3 upgrade ERA excluded")
                    continue
                if not upgrade_cage_roles and inactive_cage_roles and (cat == "cage" or "_cage" in stem_canon_w):
                    _exclude(p, "Inactive upgrade Cage excluded in stock/default configuration")
                    continue
                if (
                    upgrade_cage_roles
                    and any("cage02" in r.lower() for r in inactive_cage_roles)
                    and not any("cage02" in r.lower() for r in upgrade_cage_roles)
                    and "_cage02" in stem_canon_w
                ):
                    _exclude(p, "Inactive upgrade Cage02 excluded")
                    continue
                if not upgrade_aps_roles and inactive_aps_roles and (cat == "aps" or "_aps" in stem_canon_w):
                    _exclude(p, "Inactive upgrade APS excluded in stock/default configuration")
                    continue
                # Both stock02 CGFs complete stock physical surfaces. The
                # actual applique option still follows SpacedArmorPart.
                a6_stock_physics = (mode == "armor" and vtag == "Leopard2A6_Hull01"
                                    and p in {
                                        "objects/vehicles/mbt/leopard2a6/leopard2a6_spacedstock02_hull.cgf",
                                        "objects/vehicles/mbt/leopard2a6/leopard2a6_spacedstock02_turret_leopard2a6.cgf",
                                    })
                mephisto_physics = (mode == "armor" and vtag == "VCAC-Mephisto_Hull01"
                                     and p == "objects/vehicles/td/mephisto/mephisto_spacedstock02_cannonbase_mephisto.cgf"
                                     and "cannonbase_armor_spaced_stock02" in node_set)
                # The second BMP-2M side mesh is the source side of the
                # upgrade swap. Only the cage version belongs to the upgrade.
                bmp_stock = (mode == "intact" and vtag == "BMP-2M_Hull01"
                             and p == "objects/vehicles/afv/bmp-2m/bmp-2m_applique02_hull.cgf"
                             and "BMP-2M_Armor_Applique01" not in active_set
                             and "applique02" in node_set and p not in sub_by_replace)
                if inactive_spaced_roles and not (a6_stock_physics or mephisto_physics or bmp_stock) and any(k in stem_canon_w for k in ("_applique", "_spacedstock02", "_era_applique", "_spaced01")):
                    has_def_app = any("applique" in ds.lower() or "era_spaced" in ds.lower() for ds in upgrade_spaced_roles)
                    if (
                        not upgrade_spaced_roles
                        or (("_applique" in stem_canon_w or "_era_applique" in stem_canon_w) and not has_def_app)
                        or ("_spacedstock02" in stem_canon_w and not any("02" in ds for ds in upgrade_spaced_roles))
                        or ("_spaced01" in stem_canon_w and not any("01" in ds or "spaced" in ds.lower() for ds in upgrade_spaced_roles))
                    ):
                        _exclude(p, "Inactive upgrade SpacedArmor/Applique excluded")
                        continue

            if mode == "wreck" and "_nodest" in fn:
                meta_nd = self._get_cry_meta(p)
                bb_nd = meta_nd.get("bbox_m")
                if bb_nd and bb_nd[0][2] > 1.0 and not meta_nd.get("has_physics"):
                    _exclude(p, "World-baked non-physics _nodest excluded in wreck mode")
                    continue

            # Replace if substitution targets this file or anchor
            sub = sub_by_replace.get(p) or sub_by_target.get(anchor.lower())
            if (t4_stock and sub and p == f"{asset_root}/leclerc_sideskirt_hull_stock.cgf"
                    and self._pick_sub_geom(sub, mode).endswith("/leclerc--t4-140_s7th.cdf")):
                sub = None
            if (sub and mode == "intact" and anchor.lower() == "hull"
                    and p not in sub_by_replace
                    and p in _CDF_RETAINED_HULL_CGFS.get(effective_cdf, ())
                    and self._pick_sub_geom(sub, mode) == effective_cdf):
                sub = None
            if (sub and mode == "wreck" and vtag == "Type10_Hull01"
                    and eff_skin_tag == "Type10_BattlePass05_Skin_Bundle"
                    and p == "objects/vehicles/mbt/type10/type10_sideskirt_hull_damaged.cgf"
                    and p not in sub_by_replace and anchor.lower() == "hull"
                    and self._pick_sub_geom(sub, mode) == f"{asset_root}/type10--type10_damaged.cga"):
                # The BP5 damaged hull accessory does not contain the separate
                # 6580-face side mesh. The replacement is only the main CGA.
                sub = None
            # Barracuda's CDF already mounts the 150-face transparent net.
            # Its forward mesh includes the original 308 faces, but the
            # net alone has no rigid inner base. Retain the latter only.
            if (sub and p == barracuda_inner and p not in sub_by_replace
                    and self._pick_sub_geom(sub, mode) == barracuda_net):
                sub = None
            # S7TH replaces the main turret mesh. The separate 724-face
            # window assembly occupies its own part of the same skin atlas.
            if (sub and mode == "intact" and p not in sub_by_replace
                    and effective_cdf == "objects/vehicles/mbt/k2/k2kraken--k2kraken.cdf"
                    and p == "objects/vehicles/mbt/k2/k2_detachparts_turret_k2.cgf"
                    and self._pick_sub_geom(sub, mode) == "objects/vehicles/mbt/k2/k2_turret_krakenk2.cgf"):
                sub = None
            if sub:
                cand = self._pick_sub_geom(sub, mode)
                if cand.endswith("emptygeo.cgf"):
                    _exclude(p, f"Substituted by emptygeo.cgf on {anchor}")
                    continue
                if cand and cand != p:
                    _exclude(p, f"Substituted by {cand}")
                    continue

            # Sub-slot key prevents different variants in shared folders from colliding or multiplying on hull/turret
            slot_key = Path(p).stem if normalize_pak_path(p) in _SOURCE_ATTACHMENT_ANCHORS else ""
            fn_slot = f"{stem_canon_w}.cgf"
            m_det = re.search(r"(detach(?:ed)?parts(?:_era)?\d*|detach(?:ed)?part_[a-z0-9]+)", fn_slot)
            if m_det:
                slot_key = m_det.group(1)
            elif "_eyes_" in fn_slot or fn_slot.endswith("_eyes.cgf"):
                slot_key = "eyes"
            elif "sideskirt" in fn_slot:
                m_ss = re.search(r"sideskirts?(\d+)", fn_slot)
                reg_ss = "turret" if "turret" in fn_slot else "hull"
                slot_key = f"sideskirt_{reg_ss}_{m_ss.group(1)}" if m_ss else f"sideskirt_{reg_ss}"
            elif any(k in fn_slot for k in ("spacedstock", "spasedstock", "spacestock", "applique")):
                m_sp = re.search(r"((?:spacedstock|spasedstock|spacestock|applique)\d*)", fn_slot)
                slot_key = m_sp.group(1) if m_sp else "spacedstock"
                if "turret02" in fn_slot:
                    slot_key = f"{slot_key}_turret02"
            elif "smokecaps" in fn_slot or "smocecaps" in fn_slot or "smokecups" in fn_slot or "smokelauncher" in fn_slot or "smokelaucher" in fn_slot or "smoke_launcher" in fn_slot or "smokemortero" in fn_slot or fn_slot.endswith("_turret_smoke.cgf"):
                m_sc_slot = re.search(r"(?:smokecaps|smocecaps)(\d+)", fn_slot)
                if "smokelauncher" in fn_slot or "smokelaucher" in fn_slot or "smoke_launcher" in fn_slot:
                    slot_key = "smokelauncher"
                elif m_sc_slot and (f"smoke_caps{m_sc_slot.group(1)}" in node_set or f"smoke_caps{int(m_sc_slot.group(1)):02d}" in node_set):
                    slot_key = f"smokecaps{int(m_sc_slot.group(1)):02d}"
                elif "turret02" in fn_slot:
                    slot_key = "smokecaps_turret02"
                elif "_hull" in fn_slot and "_turret" not in fn_slot:
                    slot_key = "smokecaps_hull"
                else:
                    slot_key = "smokecaps"
            elif is_boxer_riwp and re.match(r"boxertracked_cannon0([1-5])\.cgf$", fn_slot):
                slot_key = "launcher"
            elif "ejectionport" in fn_slot:
                slot_key = "ejectionport"
            elif "_attach_" in fn_slot:
                slot_key = "attach"
            elif "turretbase" in fn_slot:
                slot_key = "turretbase"
            elif "turretsight" in fn_slot or "sight_gunner" in fn_slot or "sightgunner" in fn_slot or "sight_commander" in fn_slot or "_sight_turret" in fn_slot:
                if "sight_commander" in fn_slot:
                    slot_key = "sight_commander"
                elif "sight_gunner" in fn_slot or "sightgunner" in fn_slot:
                    slot_key = "sight_gunner"
                else:
                    slot_key = "sight"
            elif "_turret_sensor" in fn_slot:
                slot_key = "sensor"
            elif "_turret_box" in fn_slot:
                slot_key = "box"
            elif "_turret_bag" in fn_slot:
                slot_key = "bag"
            elif "_turret_glass" in fn_slot:
                slot_key = "glass"
            elif "_props_turret" in fn_slot:
                slot_key = "props"
            elif fn_slot.endswith(("_turret_armor.cgf", "_turret_spacedarmor.cgf")):
                slot_key = "turret_armor"
            elif "_canonbase_" in fn_slot:
                slot_key = "canonbase"
            elif "shellejector" in fn_slot or "shellject" in fn_slot:
                slot_key = "shellejector"
            elif "_coax" in fn_slot:
                slot_key = "coax"
            elif "machinegun" in fn_slot or "machingun" in fn_slot or "_belt" in fn_slot or "_pktm" in fn_slot or "_turret_gun" in fn_slot or re.search(r"(?:^|_)(?:mgs?|pktm)(?:_|\.|$)", fn_slot):
                slot_key = "machinegun_belt" if "_belt" in fn_slot else ("machinegun_nsvt" if "nsvt" in fn_slot else "machinegun")
            elif re.search(r"(?:^|_)guns?(?:0?\d)?(?:_|\.|$)", fn_slot) and "gunner" not in fn_slot:
                slot_key = "guns_added" if "added" in fn_slot else "guns"
            elif any(k in fn_slot for k in ("_cannon_atgm", "_cannonatgm", "_atgm_launcher", "_launcher_atgm", "_milan")) or (cat == "ordnance" and re.search(r"(?:^|_)atgm(?:_|\.|$)", fn_slot)):
                slot_key = "milan" if "_milan" in fn_slot else "cannon_atgm"
            elif any(k in fn_slot for k in ("_misslemount", "_missilemount")):
                slot_key = "missilemount"
            elif any(k in fn_slot for k in ("launcher", "miscparts", "staticparts", "_piston")):
                if fn_slot.startswith("pantsir-s1_launcher"):
                    slot_key = "launcher"
                else:
                    m_l = re.search(
                        r"((?:brimstone|javelin[e]?)_launcher|launcher\d*(?:_[a-z0-9_]+)?|launchercaps(?:_[a-z0-9_]+)?|piston\d+|miscparts|staticparts)",
                        fn_slot,
                    )
                    slot_key = m_l.group(1) if m_l else "launcher"
            elif cat == "ordnance" and fn_slot.endswith("_rockets.cgf"):
                slot_key = "rockets"
            elif re.search(r"(?:^|_)(?:noeffect\d*|fixedparts|woodenlog|_misc)(?:_|\.|$)", fn_slot) or fn_slot.endswith("_misc.cgf"):
                m_ne2 = re.search(r"(noeffect\d*|fixedparts|woodenlog|misc\d*)", fn_slot)
                slot_key = m_ne2.group(1) if m_ne2 else "misc"
            elif "_radar" in fn_slot:
                slot_key = Path(fn_slot).stem
            elif re.search(r"(?:^|_)antenna\d*", fn_slot):
                m_a2 = re.search(r"antenna(\d*)", fn_slot)
                slot_key = f"antenna{m_a2.group(1) or '01'}"
            elif cat == "nodest" and "_era" in fn_slot:
                slot_key = "nodest_era"
            elif cat == "aps":
                m_ap2 = re.search(r"_aps(\d+)", fn_slot)
                if m_ap2 and int(m_ap2.group(1)) >= 2:
                    slot_key = f"aps{int(m_ap2.group(1)):02d}"
                elif "aps_soft" in fn_slot:
                    slot_key = "aps_soft"
            elif cat == "era" and ("era_applique" in fn_slot or re.search(r"_era3\d", fn_slot) or ("_inner" in fn_slot and "_inner_relikt" not in fn_slot) or "_base" in fn_slot):
                m_e3 = re.search(r"(era_applique\d*|era\d+)", fn_slot)
                if "_inner" in fn_slot and "_inner_relikt" not in fn_slot:
                    slot_key = "era_inner"
                elif "_base" in fn_slot:
                    slot_key = "era_base"
                else:
                    slot_key = m_e3.group(1) if m_e3 else "era_extra"
            elif re.search(r"_(cannon\d+|cannonbase\d+|turret\d+|autocannon)(?:_|\.|$)", fn_slot):
                m_subp = re.search(r"_(cannon\d+|cannonbase\d+|turret\d+|autocannon)(?:_([a-z0-9]+))?(?:_|\.|$)", fn_slot)
                if m_subp:
                    base_tok, sub_tok = m_subp.group(1), (m_subp.group(2) or "")
                    if base_tok in ("cannon02", "cannon03", "cannon04", "cannonbase02", "turret02", "autocannon") and base_tok in node_set:
                        if sub_tok and re.search(r"(?:door|servo|stand|sleeve)", sub_tok):
                            slot_key = f"{base_tok}_{sub_tok}"
                        else:
                            slot_key = base_tok
            elif "_cannon_recoil" in fn_slot:
                slot_key = "cannon_recoil"
            if anchor == "turret" and cat == "turret" and not slot_key:
                dir_pfx = Path(p).parent.name.lower()
                if fn_slot == f"{dir_pfx}_turret_{dir_pfx}.cgf" and any(Path(c).name.lower().startswith(f"{dir_pfx}_turret.") for c in cgfs):
                    slot_key = "turret_addon"
            role_candidates.setdefault((anchor, cat, slot_key), []).append(p)

        has_cannon02_cands = "cannon02" in node_set and any(
            a == "cannon02" and c == "cannon" for a, c, _ in role_candidates
        )
        for (anchor, cat, _slot_key), cands in sorted(role_candidates.items()):
            if len(cands) == 1:
                chosen = cands[0]
            else:
                prefer_cannon01 = anchor == "cannon" and cat == "cannon" and has_cannon02_cands
                is_cannon_role = cat == "cannon" or "cannon" in anchor.lower()

                def _cannon_pref_rank(xp: str) -> int:
                    if (vtag == "B1Centauro_Hull01"
                            and Path(intact_main_cga).name in {"b1centauro--otomelara105.cga", "b1centauro--otomelara105vrcc.cga"}
                            and Path(xp).name in {"b1centauro_cannon_l52.cgf", "b1centauro_cannon_l52_damaged.cgf"}):
                        return -3
                    # HITFACT has a longer local mesh behind this pivot. Only
                    # L45 reaches this turret. FH70 / OtoMelara have their own
                    # CDFs, separate covers and different skin atlas layouts.
                    if (vtag == "B1Centauro120_Hull01"
                            and Path(intact_main_cga).name == "b1centauro--hitfact.cga"
                            and Path(xp).name in {"b1centauro_cannon_l45.cgf", "b1centauro_cannon_l45_damaged.cgf"}):
                        return -3
                    if not is_cannon_role or not active_cannon_tokens:
                        return 0
                    # Leopard 2AX retains "-140" in the vehicle identifier.
                    # The active 130mm module, misc mesh and skin atlas family
                    # are RM130. Do not rank the numeric vehicle suffix first.
                    if (vtag == "Leopard2A7-140_Hull01"
                            and "Leopard2A7-140_130mm_Cannon01" in active_cannon_parts
                            and xp in {"objects/vehicles/mbt/leopard2-140/leopard2a7_cannon_rm130.cgf",
                                       "objects/vehicles/mbt/leopard2-140/leopard2a7_cannon_rm130_damaged.cgf"}):
                        return -3
                    if _matches_weapon_model(xp):
                        return -2
                    xs = Path(xp).stem.lower()
                    # Verified XM1A3 module identities: ATACS 140mm and M256
                    # 120mm. Other families need weapon-model identity, not
                    # caliber alone (e.g. Challenger L11 vs RUAG both 120mm).
                    if veh_stem == "xm1a3" and any(re.search(rf"(?:^|[_-]){cal}(?:mm)?(?:[_-]|$)", xs) for cal in selected_calibers):
                        return -1
                    hit_act = any(re.search(rf"(?:^|[_-]){re.escape(t)}(?:[_-]|$)", xs) for t in active_cannon_tokens)
                    hit_inact = any(re.search(rf"(?:^|[_-]){re.escape(t)}(?:[_-]|$)", xs) for t in inactive_cannon_tokens)
                    if hit_act and not hit_inact:
                        return 0
                    if hit_inact and not hit_act:
                        return 2
                    return 1

                # Both names sort into turret_aps. The APS_turret file contains
                # only the collision stream. Only the enabled upgrade has a
                # visible Turret_APS counterpart, on the same original socket.
                preferred_wreck_attachment = None
                if (mode == "wreck" and vtag == "T-80BVM_Hull01"
                        and anchor == "turret_aps" and "T-80BVM_APS" in upgrade_aps_roles):
                    from .wreck_attachments import visible_upgrade_source
                    preferred_wreck_attachment = visible_upgrade_source(
                        self.pak_repo, main_model_path, cands)
                ranked = sorted(
                    cands,
                    key=lambda x: (
                        # AX's own A6-named CGFs bind the A7 sheets. The 120
                        # variant is a complete remote gun station.
                        -int(vtag == "Leopard2A7-140_Hull01" and x ==
                             "objects/vehicles/mbt/leopard2-140/leopard2a6_aps_turret_leopard2a6"
                             + ("_damaged.cgf" if mode == "wreck" else ".cgf")),
                        -int(x == preferred_wreck_attachment),
                        -int(mode == "wreck" and vtag == "ShotKalDalet_Hull01" and Path(x).name in
                             {"shotkal_turret_damage.cgf", "shotkal_cannon_damage.cgf"}),
                        0 if (mode == "wreck" and Path(x).stem.lower().endswith(("_damaged", "_broken", "_destroyed", "_damaged_prop"))) else (1 if mode == "wreck" else 0),
                        # A broken-state fragment can refer to NoDraw slots
                        # 2/6/7, while the matching *_damaged mesh supplies
                        # the actual wreck surface (including combined sets).
                        -int(mode == "wreck" and (vtag, x) in {
                            ("VBR_Hull01", "objects/vehicles/afv/vbr/vbr_aps_hull_damaged.cgf"),
                            ("CV90-Mk4_Hull01", "objects/vehicles/afv/cv90-mk4/cv90-mk4_aps_turret_mk4_damaged.cgf"),
                            ("ZTQ-15_Hull01", "objects/vehicles/lt/ztq-15/ztq-15_aps_turret_ztq-15_damaged.cgf"),
                            ("ZTQ-15_Hull01", "objects/vehicles/lt/ztq-15/ztq-15_era01_hull_damaged.cgf"),
                            ("ZTQ-15_Hull01", "objects/vehicles/lt/ztq-15/ztq-15_era01_turret_ztq-15_damaged.cgf"),
                        }),
                        # Samurai uses the Challenger 2 CGA inside the ATDU
                        # directory. Its upgrade replaces this precise model.
                        # The short ATDU box floats on the Samurai skeleton.
                        -int(mode == "intact" and vtag == "Challenger2_Hull01"
                             and eff_skin_tag == "Challenger2_S6TH_Skin_Bundle"
                             and "Challenger2_APS" in upgrade_aps_roles
                             and main_model_path == "objects/vehicles/mbt/challenger2b-140/challenger2b-140--challenger2.cga"
                             and x == "objects/vehicles/mbt/challenger2b-140/challenger2_aps_turret_challenger2.cgf"),
                        # Both have 1,676 triangles. The shorter _gun name
                        # embeds the unrelated MGM-166 turret material.
                        -int(vtag in {"M8_Hull01", "M8-BTN_Hull01"}
                             and x == "objects/vehicles/lt/m8/m8_turret_machinegun.cgf"),
                        # This family's detached fragment has an extra node
                        # translation into the hull. The matching damaged asset
                        # uses the intact socket directly on the wreck.
                        -int(mode == "wreck" and vtag in {"BMPT-72-BTN_Hull01", "BMPT-72_Hull01"}
                             and x == "objects/vehicles/td/bmpt-72/bmpt-72_aps_turret_bmpt-72_damaged.cgf"
                             and self._get_cry_meta(x).get("has_render_mesh")),
                        # A destroyed SFII body and the ATDU live in the same
                        # folder. Select the authored variant before length ties.
                        -int(mode == "wreck" and (
                            ((ch2_paired or vtag == "Challenger2-140_Hull01") and x.endswith(
                                "/challenger2b-140_turret_challenger2b-140_damaged.cgf"))
                            or (vtag == "Challenger2-SFII_Hull01" and x.endswith((
                                "/challenger2b-140_turret_challenger-sfii_damaged.cgf",
                                "/challenger2-sf_aps_turret_challenger2-sf_broken.cgf",
                                "/challenger2-sf_aps_turret_challenger2-sf_damaged.cgf"))))),
                        # The shorter Challenger 2 siblings omit the SFII
                        # fittings. Its hull MTL slot 1 uses detachparts_sfii.
                        -int(mode == "armor" and vtag == "Challenger2-SFII_Hull01"
                             and x.endswith("/challenger2-sf_nodest_hull.cgf")),
                        -int(mode in ("intact", "armor") and vtag == "Challenger2-SFII_Hull01"
                             and (x.endswith("/challenger2-sf_detachparts_hull.cgf")
                                  or ("Challenger2-SFII_APS" in upgrade_aps_roles
                                      and x.endswith("/challenger2-sf_aps_turret_challenger2-sf.cgf")))),
                        # XM1A3's selected native ERA role names TuskV3;
                        # shortest-filename ranking otherwise picks ARAT for
                        # shared hull slots 01..08, with the wrong MTL family.
                        (0 if "tuskv3" in Path(x).stem.lower() else 1)
                        if vtag == "XM1A3_Hull01" and cat == "era"
                        and any("tuskv3" in role.lower() for role in upgrade_era_roles) else 0,
                        _cannon_pref_rank(x),
                        -self._score_variant_match(x, variant_stem, veh_stem, extra_active_tokens=extra_active_tokens),
                        (0 if re.search(r"_cannon01(?:_|$)", Path(x).stem.lower()) else 1) if prefer_cannon01 else 0,
                        0 if re.search(r"(?:missile|missle|rocket)0?1(?:_|\.|$)", Path(x).stem.lower()) else 1,
                        1 if "_rcm" in Path(x).stem.lower() else 0,
                        len(x),
                        x,
                    ),
                )
                chosen = ranked[0]
                for other in ranked[1:]:
                    _exclude(other, f"Non-selected variant for anchor {anchor} (chose {Path(chosen).name})")
            eff_cat = "wreck_broken" if (mode == "wreck" and chosen.lower().endswith("_broken.cgf")) else ("attachment" if (cat == "turret" and _slot_key) else cat)
            explicit_anchor = _SOURCE_ATTACHMENT_ANCHORS.get(chosen)
            final_anchor = anchor
            # Select the variant first. Splitting the candidate group by its
            # parent here would also add the inactive launcher02 mesh.
            if (mode == "armor" and vtag == "T-64BV-2022-2023_Hull01"
                    and chosen == "objects/vehicles/mbt/t-64bv-2022-2023/t-64bv-2022-2023_spacedstock01_turret.cgf"
                    and "turret" in node_set and chosen not in sub_dests and chosen not in cdf_att_paths):
                # All three physics groups were exported in the parent frame.
                # The raised socket offsets the shared 44 faces by 518.5 mm.
                final_anchor = "turret"
            elif (mode == "armor" and vtag == "BMPT-2025_Hull01"
                    and chosen == "objects/vehicles/td/bmpt-2025/bmpt-2025_nodest_cannon_atgm.cgf"
                    and "cannonbase_nodest" in node_set):
                # The 56-face GHD is the central cover. Its rear edge meets
                # the base panel there, not at the similarly named side rig.
                final_anchor = "cannonbase_nodest"
            elif (mode == "wreck" and chosen == "objects/vehicles/td/pantsir-s1/pantsir-s1_launcher01_damaged.cgf"
                    and "turret_misc02" in node_set and atgm_mount_node == "turret_misc02"):
                final_anchor = "turret_misc02"
            elif (mode in {"intact", "wreck"} and vtag == "Namer-IFV_Hull01"
                  and chosen == "objects/vehicles/afv/namer/namer_smokecaps_turret.cgf"
                  and "smoke_caps01" in node_set):
                # Two distinct frames. The unsuffixed socket is at the
                # hull origin. All six upper islands mate with socket 01.
                final_anchor = "smoke_caps01"
            elif explicit_anchor != anchor and self._should_reanchor_world_baked_cgf(chosen, anchor, anchor_meta):
                final_anchor = "root"
            _add_part(
                AttachmentSpec(
                    Path(chosen).stem,
                    chosen,
                    final_anchor,
                    None,
                    eff_cat,
                    True,
                )
            )

        # 7a. Recover missing core turret/cannon/cannonbase from shared-folder siblings or parent_asset_roots
        chrs_early = [p for p in all_dir_files if p.endswith(".chr") and "/cutscene/" not in p]
        has_own_cannon_chr = any(
            "cannon" in Path(c).name.lower()
            and "cannonbase" not in Path(c).name.lower()
            and "cannonbaseskinned" not in Path(c).name.lower()
            and not self._is_skin_only_file(c, veh_stem, variant_stem)
            for c in chrs_early
        )
        has_own_cb_chr = any(
            ("cannonbase" in Path(c).name.lower() or "cannonbaseskinned" in Path(c).name.lower())
            and not self._is_skin_only_file(c, veh_stem, variant_stem)
            for c in chrs_early
        )
        missing_core_roles: list[tuple[str, str]] = []
        if "turret" in node_set and not any(sp.parent_node.lower() == "turret" and sp.category == "turret" for sp in parts):
            missing_core_roles.append(("turret", "turret"))
        if "cannon" in node_set and not any(
            sp.parent_node.lower() == "cannon"
            and "detachpart" not in Path(sp.source_path).stem.lower()
            for sp in parts
        ) and not has_own_cannon_chr:
            missing_core_roles.append(("cannon", "cannon"))
        hussein_included = (hussein_wreck and any(
            sp.source_path == f"{asset_root}/challenger1_cannon_l50-ruag_damaged.cgf" for sp in parts
        ))
        if ("cannonbase" in node_set and not has_own_cb_chr and not hussein_included
                and not any(sp.parent_node.lower() == "cannonbase" for sp in parts)):
            missing_core_roles.append(("cannonbase", "cannon"))
        if (
            "smoke_caps" in node_set
            and "smoke_caps" not in removed_components
            and "smoke_caps" not in sub_by_target
            and not any(sp.parent_node.lower() == "smoke_caps" for sp in parts)
        ):
            missing_core_roles.append(("smoke_caps", "attachment"))

        var_mtl_stems: set[str] = set()
        if missing_core_roles and variant_stem:
            var_mtl_pfx = f"{asset_root}/materials/{variant_stem}/base/"
            for m in all_mtls:
                if m.startswith(var_mtl_pfx):
                    var_mtl_stems.add(Path(m).stem.lower())

        recovered_sib_paths: set[str] = set()
        if missing_core_roles and excluded_sibling_cgfs:
            sib_role_cands: dict[tuple[str, str], list[str]] = {}
            for sp_sib, _reason in excluded_sibling_cgfs:
                fn_s = Path(sp_sib).name.lower()
                # Base Challenger has an L11A5 skinned sleeve and its own
                # spaced mantlet. Falcon's rigid L50 mount is not a missing part.
                if variant_stem == "challenger1" and "cannonbase_challenger1falcon" in fn_s:
                    continue
                if vtag == "MMEV_Hull01" and "cannonbase_strykermgs_m68a1e4" in fn_s:
                    continue
                if any(k in fn_s for k in ("detachpart", "ejectionport", "camonet", "_camo", "_upgrade", "brenus")):
                    continue
                anc_s, cat_s = self._infer_anchor_and_category(sp_sib, node_set, atgm_mount_node=atgm_mount_node)
                if anc_s and (anc_s, cat_s) in missing_core_roles and not re.search(r"_(cannon0\d|cannonbase0\d|turret0\d|atgm)", fn_s):
                    if anc_s == "smoke_caps" and any(k in fn_s for k in ("smokecaps", "smocecaps")):
                        sib_role_cands.setdefault((anc_s, cat_s), []).append(sp_sib)
                    elif anc_s != "smoke_caps":
                        sib_role_cands.setdefault((anc_s, cat_s), []).append(sp_sib)
            for role_key in list(missing_core_roles):
                cands_s = sib_role_cands.get(role_key)
                if not cands_s:
                    continue
                def _matches_var_mtl(path_str: str) -> int:
                    st = Path(path_str).stem.lower()
                    return 0 if any(st.startswith(ms) or ms in st for ms in var_mtl_stems) else 1
                ranked_s = sorted(
                    cands_s,
                    key=lambda x: (
                        _matches_var_mtl(x),
                        0 if Path(x).stem.lower().startswith(f"{Path(asset_root).name.lower()}_") else 1,
                        0 if re.search(rf"_{re.escape(Path(asset_root).name.lower())}(?:_|\.)", Path(x).name.lower()) else 1,
                        -self._score_variant_match(x, variant_stem, veh_stem, extra_active_tokens=extra_active_tokens),
                        len(x),
                        x,
                    ),
                )
                chosen_s = ranked_s[0]
                recovered_sib_paths.add(chosen_s)
                _add_part(AttachmentSpec(Path(chosen_s).stem, chosen_s, role_key[0], None, role_key[1], True))
                missing_core_roles.remove(role_key)

        for sp_sib, reason_s in excluded_sibling_cgfs:
            if sp_sib not in recovered_sib_paths:
                _exclude(sp_sib, reason_s)

        if vtag == "T-80UM_Hull01" and parent_roots_early and mode != "wreck":
            # The damaged MTL hides the entire 452-face support. The 8
            # glass faces have no attachment to the damaged CGA on their own.
            gta_vp = "objects/vehicles/mbt/t-80u/t-80u_gta-18.cgf"
            if self.pak_repo.exists(gta_vp) and "hull" in node_set:
                _add_part(AttachmentSpec("t-80u_gta-18", gta_vp, "hull", None, "attachment", True))

        if missing_core_roles and parent_roots_early:
            proot_role_cands: dict[tuple[str, str], list[str]] = {}
            for proot in parent_roots_early:
                proot_name = Path(proot).name.lower()
                proot_sibs = sibling_variants - {proot_name}
                for e in self.pak_repo.find(prefix=f"{proot}/", suffix=".cgf"):
                    ep = e.name
                    fn_e = Path(ep).name.lower()
                    if "/cutscene/" in ep or ep in excluded_set:
                        continue
                    if mode != "wreck" and (fn_e.endswith(("_damaged.cgf", "_broken.cgf")) or _NON_INTACT_ASSET_RE.search(fn_e)):
                        continue
                    if _TEST_ASSET_RE.search(fn_e) or ep in inactive_skin_geoms or self._is_skin_only_file(ep, proot_name, proot_name):
                        continue
                    if self._is_foreign_sibling_variant(ep, proot_name, proot_name, proot_sibs):
                        continue
                    if any(k in fn_e for k in ("woodenlog", "detachpart", "smokecaps", "ejectionport")):
                        continue
                    anc_p, cat_p = self._infer_anchor_and_category(ep, node_set, atgm_mount_node=atgm_mount_node)
                    if anc_p in ("turret", "cannon", "cannonbase") and (anc_p, cat_p) in missing_core_roles and not re.search(r"_(cannon0\d|cannonbase0\d|turret0\d|atgm)", fn_e):
                        proot_role_cands.setdefault((anc_p, cat_p), []).append(ep)
            for role_key in list(missing_core_roles):
                cands_p = proot_role_cands.get(role_key)
                if not cands_p:
                    continue
                ranked_p = sorted(
                    cands_p,
                    key=lambda x: (
                        -self._score_variant_match(x, Path(x).parent.name.lower(), variant_stem),
                        len(x),
                        x,
                    ),
                )
                chosen_p = ranked_p[0]
                _add_part(AttachmentSpec(Path(chosen_p).stem, chosen_p, role_key[0], None, role_key[1], True))
                missing_core_roles.remove(role_key)

        # 7b. Instantiate single/few centered missile templates onto unbound CGA missileNN nodes
        jaguar_rig = (vtag == "EBRC-Jaguar_Hull01"
                      and all(f"missile{i:02d}" in node_set for i in range(1, 13)))
        # IT-1: M02..M05 pivot the four vanes on the single combined mesh.
        # The two other child sockets also belong to that same instance.
        if mode != "wreck" and not is_boxer_riwp and not tos_variant and not jaguar_rig and vtag != "IT-1_Hull01":
            cga_missile_nodes = [
                n.lower()
                for n in (anchor_meta.get("nodes") or [])
                if re.match(r"^missile\d+$", n.lower())
                and not (vtag == "Type100-CSV_Hull01" and n.lower() in {"missile01", "missile02"})
            ]
            if cga_missile_nodes:
                bound_missiles = {
                    sp.parent_node.lower(): sp
                    for sp in parts
                    if sp.category == "ordnance" and re.match(r"^missile\d+$", sp.parent_node.lower())
                }
                parent_cids: dict[str, int] = anchor_meta.get("node_parent_cid") or {}
                cid_groups: dict[int, list[str]] = {}
                for mn in cga_missile_nodes:
                    cid_groups.setdefault(parent_cids.get(mn, -1), []).append(mn)

                def _is_centered_missile(sp_item: AttachmentSpec) -> bool:
                    meta = self._get_cry_meta(sp_item.source_path)
                    bb = meta.get("bbox_m")
                    if not bb:
                        return True
                    cx = (bb[0][0] + bb[1][0]) * 0.5
                    cy = (bb[0][1] + bb[1][1]) * 0.5
                    return abs(cx) < 0.25 and abs(cy) < 0.70

                distinct_bound_files = {Path(sp.source_path).name.lower() for sp in bound_missiles.values()}
                has_individual_missile_suite = len(bound_missiles) >= 3 and len(distinct_bound_files) >= 3
                bound_wpos_list = [
                    self._cga_world_pos(anchor_meta, bn)
                    for bn in bound_missiles
                ]

                def _shares_bound_wpos(tnode: str) -> bool:
                    tw = self._cga_world_pos(anchor_meta, tnode)
                    return any(
                        math.sqrt(sum((tw[i] - bw[i]) ** 2 for i in range(3))) < 0.02
                        for bw in bound_wpos_list
                    )

                for _pcid, grp_nodes in cid_groups.items():
                    if has_individual_missile_suite:
                        break
                    unbound = [n for n in grp_nodes if n not in bound_missiles]
                    bound_in_grp = [bound_missiles[n] for n in grp_nodes if n in bound_missiles]
                    if not unbound or not bound_in_grp:
                        continue
                    centered = [sp for sp in bound_in_grp if _is_centered_missile(sp)]
                    if not centered:
                        continue
                    if len(bound_in_grp) <= 2 or any(
                        not re.search(r"(?:missile|missle|rocket)\d+", Path(sp.source_path).stem.lower())
                        for sp in centered
                    ):
                        tmpl = centered[0]
                        for target_node in unbound:
                            if _shares_bound_wpos(target_node):
                                continue
                            _add_part(
                                AttachmentSpec(
                                    f"{Path(tmpl.source_path).stem}__{target_node}",
                                    tmpl.source_path,
                                    target_node,
                                    None,
                                    "ordnance",
                                    True,
                                    notes="Multi-node missile instance",
                                )
                            )
                # Single-pod-file fallback across twin pods (e.g. Kornet-EM cannonbase + cannonbase02)
                if len(bound_missiles) == 1:
                    sole_sp = next(iter(bound_missiles.values()))
                    if _is_centered_missile(sole_sp):
                        bound_cids = {cid for cid, g in cid_groups.items() if any(n in bound_missiles for n in g)}
                        # Only expand into sibling turret/cannonbase pods (avoid hull VLS or door subnodes)
                        for pcid, grp_nodes in cid_groups.items():
                            if pcid in bound_cids:
                                continue
                            # Check if unbound count looks like a symmetric launcher pod (<= len(bound_grp) + 4)
                            for target_node in grp_nodes:
                                if target_node not in bound_missiles and target_node in node_set:
                                    # Guard: skip if node is scaled down / hidden effect slot like missile25+ on QN-506
                                    if int(target_node.replace("missile", "")) <= 12:
                                        _add_part(
                                            AttachmentSpec(
                                                f"{Path(sole_sp.source_path).stem}__{target_node}",
                                                sole_sp.source_path,
                                                target_node,
                                                None,
                                                "ordnance",
                                                True,
                                                notes="Multi-node twin-pod missile instance",
                                            )
                                        )
                elif not bound_missiles and "T-15" in vtag:
                    warnings.append(
                        f"{vtag}: CGA defines missile nodes ({', '.join(sorted(set(cga_missile_nodes))[:4])}) "
                        "but no standalone missile CGF exists in PAK."
                    )

        if (mode == "intact" and vtag == "MMEV_Hull01"
                and main_model_path == "objects/vehicles/td/m1128/m1128--mmev.cga"):
            # Two banks of seven equal apertures. 01..06 use different
            # full-size meshes. 07 is the only small template in the PAK.
            template = f"{asset_root}/m1128_missile07_turret_mmev.cgf"
            sockets = [f"missile{j:02d}" for j in range(7, 21)]
            small_parts = [sp for sp in parts if sp.parent_node in sockets]
            if (len(small_parts) == 1 and small_parts[0].source_path == template
                    and small_parts[0].parent_node == sockets[0]
                    and not small_parts[0].explicit_placement and not small_parts[0].transform_matrix
                    and template not in sub_dests and template not in sub_by_replace
                    and all(node_parents_map.get(k) == "cannonbase" for k in sockets)
                    and any(sp.source_path == f"{asset_root}/m1128_cannon_adats.cgf" for sp in parts)):
                for socket in sockets[1:]:
                    parts.append(replace(small_parts[0], part_id=f"{Path(template).stem}__{socket}",
                                         parent_node=socket))

        if (vtag == "QN-506_Hull01" and mode in {"intact", "wreck"}
                and asset_root == "objects/vehicles/td/qn-506"):
            # The first CGA branch contains *two* rim sizes. 01..20 match
            # the small template, 21..24 the larger one and its rear disk.
            # 25..28 belong to the hull. Copying those disks there overlaps
            # both pairs and intersects the already modeled hull recesses.
            small = f"{asset_root}/qn-506_missile_qn-201_trimmed.cgf"
            large = f"{asset_root}/qn-506_missile_qn-502c_trimmed.cgf"
            rows = [sp for sp in parts if sp.source_path in (small, large)]
            if (set(sp.source_path for sp in rows) == {small, large}
                    and {small, large}.isdisjoint(sub_dests | cdf_att_paths)
                    and all(not sp.explicit_placement and sp.transform_matrix is None for sp in rows)
                    and all(node_parents_map.get(f"missile{j:02d}") == ("cannonbase02" if j <= 24 else "hull")
                            for j in range(1, 29))):
                if (mode == "intact" and main_model_path == f"{asset_root}/qn-506--zpt-99.cga"
                        and {sp.parent_node for sp in rows} == {f"missile{j:02d}" for j in range(1, 29)}
                        and len(rows) == 28):
                    parts = [sp for sp in parts if sp.source_path not in (small, large)]
                    for vp, count, start in [(small, 20, 1), (large, 4, 21)]:
                        base = next(sp for sp in rows if sp.source_path == vp)
                        for j in range(start, start + count):
                            socket = f"missile{j:02d}"
                            pid = Path(vp).stem + (f"__{socket}" if j != start else "")
                            parts.append(replace(base, part_id=pid, parent_node=socket))
                elif (mode == "wreck" and main_model_path == f"{asset_root}/qn-506--zpt-99_damaged.cga"
                      and any(sp.source_path == f"{asset_root}/qn-506_cannon_atgm_broken.cgf" for sp in parts)
                      and not any(n.startswith("missile") for n in self._get_cry_meta(main_model_path).get("node_set", ()))):
                    # No such sockets survive. A leftover glass primitive from
                    # one intact template otherwise remains inside the body.
                    parts = [sp for sp in parts if sp.source_path not in (small, large)]
                    for vp in (small, large):
                        _exclude(vp, "Damaged QN-506 has no matching instance sockets")

        if vtag == "BMP-Kurganets-25_Hull01" and mode in {"intact", "wreck"}:
            # In the Epocha skeleton 01..04 and 05..12 are two disjoint
            # instance rows. The four similarly suffixed pieces belong to
            # another branch: together they reproduce exactly 5,683 faces
            # of the combined static mesh, including their texture corners.
            prefix = f"{asset_root}/kurganec25epocha_"
            pieces = {f"{prefix}cannon03_missile{j:02d}.cgf": n for j, n in
                      enumerate(("cannonbase02", "missile17", "missile14", "missile15"), 1)}
            templates = {f"{prefix}missile01.cgf": range(1, 5), f"{prefix}missile02.cgf": range(5, 13)}
            combined = prefix + "cannon03.cgf"
            needed = set(pieces) | set(templates) | {combined}
            by_path = {sp.source_path: sp for sp in parts if sp.visible and sp.source_path in needed}
            sockets = {f"missile{n:02d}": "cannon02" if n < 5 else "missile17" for n in range(1, 13)}
            sockets.update(missile14="missile17", missile15="missile17", missile17="cannon03",
                           cannon03="cannonbase02")
            if (needed == set(by_path) and needed.isdisjoint(sub_dests | cdf_att_paths)
                    and all(node_parents_map.get(n) == parent for n, parent in sockets.items())
                    and all(not sp.explicit_placement and sp.transform_matrix is None for sp in by_path.values())):
                omitted = {combined} if mode == "intact" else set(pieces)
                parts = [sp for sp in parts if sp.source_path not in omitted]
                for vp in sorted(omitted):
                    _exclude(vp, "Equivalent combined / articulated Epocha representation")
                if mode == "intact":
                    for vp, target in pieces.items():
                        by_path[vp].parent_node = target
                for vp, indices in templates.items():
                    template = by_path[vp]
                    template.parent_node = f"missile{indices.start:02d}"
                    for n in indices[1:]:
                        socket = f"missile{n:02d}"
                        _add_part(replace(template, part_id=f"{template.part_id}__{socket}",
                                          parent_node=socket, notes="Epocha repeated source socket"))
        if mode == "wreck" and vtag in _WRECK_INSTANCE_GROUPS:
            mesh, carrier, start, end = _WRECK_INSTANCE_GROUPS[vtag]
            sockets = [f"missile{i:02d}" for i in range(start, end + 1)]
            parents = anchor_meta.get("node_parent", {})
            positions = anchor_meta.get("node_pos_m", {})
            occupied = [sp for sp in parts if sp.parent_node.lower() in sockets]
            if (len(occupied) == 1 and occupied[0].visible
                    and occupied[0].source_path == f"{asset_root}/{mesh}"
                    and occupied[0].parent_node.lower() == sockets[0]
                    and any(sp.visible and sp.source_path == f"{asset_root}/{carrier}"
                            and all(parents.get(n) == sp.parent_node.lower() for n in sockets)
                            for sp in parts)
                    and all(n in positions for n in sockets)
                    and len({tuple(positions[n]) for n in sockets}) == len(sockets)):
                for target in sockets[1:]:
                    _add_part(replace(occupied[0], part_id=f"{Path(mesh).stem}__{target}",
                                      parent_node=target, notes="Distinct wreck mesh instance"))

        # 8. Scan .chr files (suspension, treads, skinned cannon/cannonbase, rear doors/ramps)
        def _is_garage_tread(name_str: str) -> bool:
            s = name_str.lower().strip()
            return "tread" in s and ("garage" in s or "garazh" in s or "garag" in s or "tread_g_" in s or s.endswith("_g"))

        def _is_tread_chr(name_str: str) -> bool:
            s = name_str.lower().strip()
            return "tread_" in s or "treads_" in s or "garage_tread" in s or _is_garage_tread(s)

        def _tread_slot_key(name_str: str) -> str:
            s = name_str.lower().strip()
            side = "left" if "left" in s else ("right" if "right" in s else s)
            m_idx = re.search(r"(?:left|right)(\d+)", s)
            return f"{side}_{m_idx.group(1)}" if m_idx else side

        chrs = [p for p in all_dir_files if p.endswith(".chr") and "/cutscene/" not in p]
        if vtag == "Wiesel1_Hull01" and Path(intact_main_cga).name == "wiesel1--rmk25.cga":
            chrs = [p for p in chrs if Path(p).name != "cannonbase_e6-ii-a1_rh202_skinned.chr"]
        if vtag == "M8-MGM-166_Hull01":
            for shared in [p for p in chrs if "cannon" in Path(p).name.lower()]:
                _exclude(shared, "LOSAT missile turret does not use the shared M8 gun mantlet CHR")
            chrs = [p for p in chrs if "cannon" not in Path(p).name.lower()]
        if vtag == "M-51_Hull01":
            # M-51 has no chassis CHRs of its own. Its 95 common hull/wheel/
            # tread nodes match M-50's source matrices; its Hull MTL retains
            # the corresponding Wheels/Tracks slots. Reuse only the chassis,
            # never import M-50's turret/cannon or whole material family.
            for stem, category in (("suspension_left", "suspension"), ("suspension_right", "suspension"),
                                   ("tread_left", "tread"), ("tread_right", "tread")):
                shared = f"objects/vehicles/mbt/m-50/{stem}.chr"
                damaged = shared[:-4] + "_damaged.chr"
                if mode == "wreck" and self.pak_repo.exists(damaged):
                    shared = damaged
                if self.pak_repo.exists(shared):
                    _add_part(AttachmentSpec(stem, shared, "hull", None, category, True,
                                             notes="M-50 shared chassis; source hull/wheel transforms match M-51",
                                             material_hint="objects/vehicles/mbt/m-51/m-51_hull.mtl"))
        parent_roots = parent_roots_early
        if parent_roots:
            has_own_tread = any(_is_tread_chr(Path(p).stem) for p in chrs)
            has_own_susp = any(("suspension_" in Path(p).stem.lower() or "susspension_" in Path(p).stem.lower()) for p in chrs)
            has_own_cb_any = (
                any(("cannonbase" in Path(p).stem.lower() or "cannonbaseskinned" in Path(p).stem.lower()) and not self._is_skin_only_file(p, veh_stem, variant_stem) for p in chrs)
                or any(sp.parent_node.lower() == "cannonbase" for sp in parts)
                or (variant_stem == "challenger1" and has_own_cannon_chr)
                # Both the separate intact pair and the single damaged mesh
                # are complete. Do not fall back to the Chieftain directory.
                or hussein_pair or hussein_included
            )
            has_own_cn_any = (
                any("cannon" in Path(p).stem.lower() and "cannonbase" not in Path(p).stem.lower() and "cannonbaseskinned" not in Path(p).stem.lower() and not self._is_skin_only_file(p, veh_stem, variant_stem) for p in chrs)
                or any(sp.parent_node.lower() == "cannon" for sp in parts)
            )
            if not has_own_tread or not has_own_susp or not has_own_cb_any or not has_own_cn_any:
                seen_chrs = set(chrs)
                for proot in parent_roots:
                    for e in self.pak_repo.find(prefix=f"{proot}/", suffix=".chr"):
                        if "/cutscene/" in e.name or e.name in seen_chrs:
                            continue
                        pfn = Path(e.name).stem.lower().strip()
                        if self._is_skin_only_file(e.name, Path(proot).name.lower(), variant_stem):
                            continue
                        is_susp_cand = "suspension_" in pfn or "susspension_" in pfn
                        is_cb_cand = "cannonbase" in pfn or "cannonbaseskinned" in pfn
                        is_cn_cand = "cannon" in pfn and not is_cb_cand
                        if (
                            (not has_own_tread and _is_tread_chr(pfn))
                            or (not has_own_susp and is_susp_cand)
                            or (not has_own_cb_any and is_cb_cand)
                            or (not has_own_cn_any and is_cn_cand)
                        ):
                            seen_chrs.add(e.name)
                            chrs.append(e.name)
        chr_set_lower = {p.lower() for p in chrs}
        has_garage_treads = any(_is_garage_tread(Path(p).stem) for p in chrs)
        dmg_tread_slots = {
            _tread_slot_key(Path(p).stem)
            for p in chrs
            if _is_tread_chr(Path(p).stem)
            and Path(p).name.lower().endswith(("_damaged.chr", "_destroyed.chr", "_broken.chr"))
        }
        dmg_cannon_chr_roles = {
            ("cannonbase" if ("cannonbase" in Path(p).name.lower() or "cannonbaseskinned" in Path(p).name.lower()) else "cannon")
            for p in chrs
            if ("cannon" in Path(p).name.lower() or "cannonbaseskinned" in Path(p).name.lower())
            and Path(p).name.lower().endswith(("_damaged.chr", "_destroyed.chr", "_broken.chr"))
        }
        cannon_chr_groups: dict[str, list[str]] = {}
        tread_chr_groups: dict[str, list[str]] = {}
        for p in sorted(chrs):
            if p in sub_dests:
                continue
            if p in cdf_att_paths and any(sp.source_path == p for sp in parts):
                # Active CDF attachments have already passed the render-mesh
                # and equipment gates. A later directory/name scan must not
                # invalidate physical cloth (T-72 Ural PLID2020) as a proxy.
                continue
            p_stem = Path(p).stem.lower().strip()
            fn = f"{p_stem}.chr"
            if (falcon_pair and p not in cdf_att_paths and p not in sub_by_replace
                    and fn in {"cannon_l11a5_skinned.chr", "cannon_l30a1_skinned.chr", "cannon_l50-ruag_skinned.chr"}):
                _exclude(p, "Sibling cloth does not fit the Falcon L50-120 atlas")
                continue
            if (vtag == "Leclerc-T40_Hull01"
                    and p == "objects/vehicles/mbt/leclerc/cannon_120mm_skinned.chr"
                    and p not in cdf_att_paths and p not in sub_by_replace):
                _exclude(p, "Shared Leclerc skin mesh does not match the T40 assembly")
                continue
            if (mode == "intact" and vtag == "Challenger2-140_Hull01"
                    and p in {
                        "objects/vehicles/mbt/challenger2b-140/cannon_l30a1_skinned.chr",
                        "objects/vehicles/mbt/challenger2b-140/cannon_l30a1sfii_skinned.chr",
                    }
                    and any(q.visible and q.source_path == f"{asset_root}/challenger2b-140_cannon_140.cgf"
                            for q in parts)):
                # Directory inference was fitting the other variant's corrugated
                # overlay through the selected rigid mesh. The separate flexible
                # cannonbase_skin seam and explicit CDF bindings are unaffected.
                _exclude(p, "L30A1-only sleeve conflicts with the selected ATDU mesh")
                continue
            if (challenger_family and p == f"{asset_root}/cage_hull_skinned.chr"
                    and (not active_role_fields.get("CagePart") or any(
                        q.visible and q.source_path.endswith("/cage_hull_skinned_faughaballagh.chr")
                        for q in parts))):
                _exclude(p, "Unbound common cage is not part of this Challenger 2 configuration")
                continue
            if (vtag == "Challenger2-SFII_Hull01" and mode in ("intact", "wreck")
                    and p == "objects/vehicles/mbt/challenger2b-140/cage_hull_skinned.chr"
                    and not upgrade_cage_roles):
                _exclude(p, "ATDU-only rear frame CHR without a Streetfighter CDF attachment")
                continue
            if (
                p in inactive_skin_geoms
                or p in inactive_upgrade_sub_geoms
                or self._is_skin_only_file(p, veh_stem, variant_stem)
                or "crew_" in fn
                or _TEST_ASSET_RE.search(fn)
            ):
                continue
            if fn.endswith("_low.chr") and (p[:-8] + ".chr").lower() in chr_set_lower:
                _exclude(p, "Prefer high-detail .chr over _low.chr")
                continue
            if p in sub_by_replace:
                _exclude(p, f"Substituted by {sub_by_replace[p].get('normal')}")
                continue
            chr_override = next((d for d in sub_dests if d.endswith(".chr") and Path(d).stem.lower().strip().startswith(p_stem + "_")), None)
            if chr_override:
                _exclude(p, f"Substituted by {chr_override}")
                continue
            is_dmg_chr = fn.endswith("_damaged.chr") or fn.endswith("_destroyed.chr") or fn.endswith("_broken.chr")
            if mode != "wreck" and (is_dmg_chr or _NON_INTACT_ASSET_RE.search(fn)):
                _exclude(p, "Non-intact/proxy/destroyed CHR excluded")
                continue
            if mode == "wreck" and _ALWAYS_EXCLUDED_GEOM_RE.search(fn):
                _exclude(p, "Proxy/map_asset CHR excluded")
                continue
            if _is_tread_chr(p_stem):
                tslot = _tread_slot_key(p_stem)
                if mode == "wreck":
                    if not is_dmg_chr and (
                        tslot in dmg_tread_slots
                        or self.pak_repo.exists(p[:-4] + "_damaged.chr")
                        or self.pak_repo.exists(p[:-4] + "_destroyed.chr")
                    ):
                        _exclude(p, f"Superseded by wreck tread for {tslot}")
                        continue
                    _add_part(AttachmentSpec(Path(p).stem.strip(), p, "hull", None, "tread", True))
                else:
                    if has_garage_treads and not _is_garage_tread(p_stem):
                        _exclude(p, "Prefer garage tread mesh over battle tread mesh")
                        continue
                    tread_chr_groups.setdefault(tslot, []).append(p)
            elif "suspension_" in fn or "susspension_" in fn:
                _add_part(AttachmentSpec(Path(p).stem.strip(), p, "hull", None, "suspension", True))
            elif "radar" in fn:
                if (mode in ("intact", "wreck") and vtag == "M48-GAU-8_Hull01"
                        and p == "objects/vehicles/afv/m48-gau8/radar_skinned.chr"
                        and p not in cdf_att_paths and p not in sub_dests):
                    # Shared folder: this CHR references XM247_turret. The M48
                    # already includes its own dish in the selected geometry.
                    _exclude(p, "XM247-specific CHR in shared M48 folder")
                    continue
                if asset_root == "objects/vehicles/mbt/m1a1" and "agds" not in variant_stem and fn == "radar_skinned.chr":
                    _exclude(p, "Shared radar uses M1A1_Turret_AGDS; not an M1A1/AIM attachment")
                    continue
                if "m1128" in (asset_root or "") and "mmev" not in veh_stem and "mmev" not in variant_stem:
                    continue
                if any(sp.source_path == p or sp.source_path == (p[:-4] + ".cgf") or sp.part_id.lower() == p_stem for sp in parts):
                    continue
                radar_sock = next((sk for sk in cdf_sockets if "radar" in sk["part_id"].lower()), None)
                if radar_sock and radar_sock["parent_node"].lower() in node_set:
                    _add_part(
                        AttachmentSpec(
                            Path(p).stem.strip(),
                            p,
                            radar_sock["parent_node"],
                            radar_sock["transform_matrix"],
                            "attachment",
                            True,
                        )
                    )
                else:
                    radar_parent = "radar" if "radar" in node_set else ("turret" if "turret" in node_set else "root")
                    _add_part(AttachmentSpec(Path(p).stem.strip(), p, radar_parent, None, "attachment", True))
            elif "aps" in fn:
                if not upgrade_aps_roles and inactive_aps_roles:
                    _exclude(p, "Inactive upgrade APS .chr excluded")
                    continue
                if any(sp.source_path == p or sp.source_path == (p[:-4] + ".cgf") or sp.part_id.lower() == p_stem for sp in parts):
                    continue
                bb_aps = self._get_cry_meta(p).get("bbox_m")
                if bb_aps and bb_aps[0][0] < -1.0 and bb_aps[1][0] > 1.0 and bb_aps[0][2] > 0.5:
                    _add_part(AttachmentSpec(Path(p).stem.strip(), p, "root", None, "aps", True))
                elif "turret_aps" in node_set:
                    _add_part(AttachmentSpec(Path(p).stem.strip(), p, "turret_aps", None, "aps", True))
                elif "hull_aps" in node_set:
                    _add_part(AttachmentSpec(Path(p).stem.strip(), p, "hull_aps", None, "aps", True))
                elif "turret" in node_set:
                    _add_part(AttachmentSpec(Path(p).stem.strip(), p, "turret", None, "attachment", True))
            elif "sideskirt" in fn:
                if any(sp.source_path == p or sp.source_path == (p[:-4] + ".cgf") or sp.part_id.lower() == p_stem for sp in parts):
                    continue
                m_ss_chr = re.search(r"sideskirts?(\d+)", p_stem)
                if m_ss_chr:
                    ss_idx = int(m_ss_chr.group(1))
                    ss_parent = next(
                        (
                            c for c in (f"hull_sideskirt{ss_idx:02d}", f"hull_sideskirt{ss_idx}", f"sideskirt{ss_idx:02d}", f"sideskirt{ss_idx}")
                            if c in node_set
                        ),
                        None,
                    )
                    if ss_parent:
                        _add_part(AttachmentSpec(Path(p).stem.strip(), p, ss_parent, None, "attachment", True))
                elif "turret" in fn and "turret_sideskirt" in node_set:
                    _add_part(AttachmentSpec(Path(p).stem.strip(), p, "turret_sideskirt", None, "attachment", True))
                elif "hull_sideskirt" in node_set:
                    _add_part(AttachmentSpec(Path(p).stem.strip(), p, "hull_sideskirt", None, "attachment", True))
            elif fn.startswith("chains_") or "antenna" in fn:
                if any(
                    sp.source_path == p
                    or sp.source_path == (p[:-4] + ".cgf")
                    or sp.part_id.lower() == p_stem
                    or ("antenna" in fn and sp.source_path.endswith(".chr") and Path(sp.source_path).stem.lower().strip() == p_stem)
                    for sp in parts
                ):
                    continue
                if fn.startswith("chains_"):
                    ch_meta = self._get_cry_meta(p)
                    ch_positions = list((ch_meta.get("node_pos_m") or {}).values())
                    if not any(max(abs(v) for v in pos) > 0.1 for pos in ch_positions) and p_stem not in node_set:
                        _exclude(p, "Unanchored local-origin chains .chr without CGA socket")
                        continue
                ch_parent = ("antenna01" if "antenna01" in node_set else ("turret" if "turret" in node_set else "root")) if "antenna" in fn else ("turret" if "turret" in node_set else ("hull" if "hull" in node_set else "root"))
                _add_part(AttachmentSpec(Path(p).stem.strip(), p, ch_parent, None, "attachment", True))
            elif any(tok in fn for tok in ("machinegun", "machingun", "launcher")):
                matching_cgf = p[:-4] + ".cgf"
                if any(sp.source_path == matching_cgf for sp in parts):
                    _exclude(p, "Superseded by matching .cgf already resolved in parts")
                    continue
                chr_meta = self._get_cry_meta(p)
                chr_positions = list((chr_meta.get("node_pos_m") or {}).values())
                has_baked_offset = any(max(abs(v) for v in pos) > 0.1 for pos in chr_positions)
                if has_baked_offset:
                    mg_parent = "root"
                elif "cannon02" in node_set:
                    mg_parent = "cannon02"
                elif "turret" in node_set:
                    mg_parent = "turret"
                else:
                    mg_parent = "root"
                _add_part(AttachmentSpec(Path(p).stem, p, mg_parent, None, "ordnance", True))
            elif "cannon" in fn or "cannonbaseskinned" in fn:
                if asset_root == "objects/vehicles/afv/vbl":
                    model = "rh202" if "rh202" in fn else ("tow" if "tow" in fn else "")
                    if model and model not in Path(intact_main_cga).stem.lower():
                        _exclude(p, "CHR weapon model differs from active VBL CDF")
                        continue
                grp = "cannonbase_chr" if ("cannonbase" in fn or "cannonbaseskinned" in fn) else "cannon_chr"
                role_nm = "cannonbase" if grp == "cannonbase_chr" else "cannon"
                if mode == "wreck" and not is_dmg_chr and role_nm in dmg_cannon_chr_roles:
                    _exclude(p, f"Superseded by wreck {role_nm} .chr")
                    continue
                cannon_chr_groups.setdefault(grp, []).append(p)
            elif any(tok in fn for tok in ("door", "ramp", "gate")):
                # Skip upgrade-only door_skinned02.chr unless substituted by an active module/skin
                if re.search(r"door(?:_skinned)?0[2-9]", fn):
                    continue
                if any(sp.category == "door" and sp.source_path.endswith(".chr") and Path(sp.source_path).stem.lower().startswith(p_stem) for sp in parts):
                    continue
                chr_meta = self._get_cry_meta(p)
                chr_positions = list((chr_meta.get("node_pos_m") or {}).values())
                has_baked_offset = any(max(abs(v) for v in pos) > 0.1 for pos in chr_positions)
                if has_baked_offset:
                    door_parent = "root"
                elif "animated01" in node_set:
                    door_parent = "animated01"
                else:
                    _exclude(p, "Unbaked door/ramp .chr skipped when animated01 socket absent")
                    continue
                _add_part(AttachmentSpec(Path(p).stem, p, door_parent, None, "door", True))
            elif "cage" in fn:
                if any(sp.source_path == p or sp.source_path == (p[:-4] + ".cgf") or sp.part_id.lower() == p_stem for sp in parts):
                    continue
                if not upgrade_cage_roles and inactive_cage_roles:
                    _exclude(p, "Inactive upgrade Cage .chr excluded")
                    continue
                chr_meta = self._get_cry_meta(p)
                chr_positions = list((chr_meta.get("node_pos_m") or {}).values())
                has_baked_offset = any(max(abs(v) for v in pos) > 0.1 for pos in chr_positions)
                chr_bb = chr_meta.get("bbox_m")
                if has_baked_offset or (chr_bb and chr_bb[0][0] < -1.0 and chr_bb[1][0] > 1.0 and chr_bb[0][2] > 0.5):
                    cg_parent = "root"
                elif "turret" in fn and "turret_armor_cage01" in node_set:
                    cg_parent = "turret_armor_cage01"
                elif "turret" in fn and "turret" in node_set:
                    cg_parent = "turret"
                elif "hull_armor_cage01" in node_set:
                    cg_parent = "hull_armor_cage01"
                else:
                    cg_parent = "hull" if "hull" in node_set else "root"
                _add_part(AttachmentSpec(Path(p).stem.strip(), p, cg_parent, None, "cage", True))
            elif cdf_sockets and p_stem.endswith("_skinned"):
                sock_base = p_stem[:-len("_skinned")]
                matched_sock = next(
                    (
                        sk for sk in cdf_sockets
                        if sk["part_id"].lower() == f"{sock_base}_socket"
                        or sk["part_id"].lower().startswith(f"{sock_base}_socket")
                    ),
                    None,
                )
                if matched_sock and not any(sp.source_path == p or sp.part_id.lower() == p_stem for sp in parts):
                    chr_meta = self._get_cry_meta(p)
                    chr_positions = list((chr_meta.get("node_pos_m") or {}).values())
                    has_baked_offset = any(max(abs(v) for v in pos) > 0.1 for pos in chr_positions)
                    sock_parent = "root" if has_baked_offset else matched_sock["parent_node"]
                    sock_mat = None if has_baked_offset else matched_sock["transform_matrix"]
                    _add_part(AttachmentSpec(Path(p).stem.strip(), p, sock_parent, sock_mat, "attachment", True))

        for _slot, tcands in sorted(tread_chr_groups.items()):
            ranked_tr = sorted(
                tcands,
                key=lambda x: (
                    0 if _is_garage_tread(Path(x).stem) else 1,
                    1 if self._is_foreign_sibling_variant(x, veh_stem, variant_stem, sibling_variants) else 0,
                    -self._score_variant_match(x, variant_stem, veh_stem),
                    0 if "_garage" in Path(x).stem.lower() else 1,
                    len(x),
                    x,
                ),
            )
            chosen_tr = ranked_tr[0]
            for other_tr in ranked_tr[1:]:
                _exclude(other_tr, f"Non-selected tread variant for {_slot} (chose {Path(chosen_tr).name})")
            _add_part(AttachmentSpec(Path(chosen_tr).stem.strip(), chosen_tr, "hull", None, "tread", True))

        for grp, cands in sorted(cannon_chr_groups.items()):
            if (vtag == "FV101-Kastet_Hull01" and Path(intact_main_cga).name == "scorpion90--kastet.cga"
                    and any(Path(sp.source_path).stem.removesuffix("_damaged") == "scorpion90_cannon_ztm-1"
                            for sp in parts)):
                # The directory also contains the different FV101-90 assembly.
                sibling = f"{asset_root}/cannon_cockerillmk3_skinned.chr"
                if sibling in cands and sibling not in sub_dests and sibling not in cdf_att_paths:
                    _exclude(sibling, "FV101-90 cover does not fit the Kastet CDF")
                    cands = [p for p in cands if p != sibling]
                    if not cands:
                        continue
            if hussein_included and grp == "cannon_chr":
                # The damaged asset already includes the 128-face sleeve. A
                # directory fallback would put an intact sibling CHR over it.
                for other in cands:
                    _exclude(other, "Hussein damaged mesh includes its own sleeve")
                continue
            if (vtag == "B1Centauro120_Hull01" and grp == "cannonbase_chr"
                    and Path(intact_main_cga).name == "b1centauro--hitfact.cga"
                    and any(Path(p.source_path).name in {"b1centauro_cannon_l45.cgf", "b1centauro_cannon_l45_damaged.cgf"}
                            for p in parts)):
                cands = [p for p in cands if Path(p).name not in {
                    "cannonbase_fh70_l39_skinned.chr", "cannonbase_otomelara105_l52_skinned.chr"}]
                if not cands:
                    continue
            # Skip directory scan if CDF AttachmentList already provided this .chr role,
            # or if a non-proxy cannonbase CGF is already attached on cannonbase.
            if any(
                sp.source_path.endswith(".chr")
                and ("cannonbase" in Path(sp.source_path).name.lower() or "cannonbaseskinned" in Path(sp.source_path).name.lower()) == (grp == "cannonbase_chr")
                and ("cannon" in Path(sp.source_path).name.lower())
                for sp in parts
            ):
                continue
            # Boxer CHR contains ammunition belts/bullets, complementary to its
            # rigid mount. A skin socket alone is insufficient: other vehicles
            # retain obsolete mantlet CHRs (e.g. Chieftain 800).
            complementary_cover = asset_root in {
                "objects/vehicles/mbt/object195", "objects/vehicles/lt/pt-76",
                "objects/vehicles/mbt/type99a",
            } and "cannonbase_skin" in node_set
            complementary_belt = is_boxer_riwp and "cannonbase_skin" in node_set
            # Source-paired flexible covers / ammunition feeds: their bind
            # origin matches this CGA's cannonbase_skin, and their geometry is
            # complementary to the rigid mount (not an alternative mount).
            # Keep this identity check: some other folders retain obsolete CHRs.
            paired_cover = {
                # The damaged source incorporates exactly the 504 CHR
                # triangles plus the 3,154 triangles of the intact CGF.
                "t-80bvm--t-80bvm.cga": "cannonbase_skinned.chr" if mode == "intact" else "",
                "challenger2b-140--challenger2b-140.cga": "cannonbase_challenger2_l30a1_skinned.chr",
                "b1centauro--fh70.cga": "cannonbase_fh70_l39_skinned.chr",
                "m60--m60.cga": "cannonbase_m60_m68_skinned.chr",
                "bmp-3--bmp-3m.cga": "cannonbase_bmp-3m_2a70_skinned.chr",
                "leopard1--leopard1_1a1.cga": "cannonbase_leopard1_l7a3_skinned.chr",
                "ampv-30-lv--ampv-30-lv.cga": "cannonbase_skinned.chr",
                "ampv-30--ampv-30.cga": "cannonbase_skinned.chr",
                # The loose rigid 643-face mesh is already in the main
                # render CGF. The CHR instead matches the 185-face damage
                # sleeve and the dedicated skin joint.
                "bmp-2m--bmp-2m.cga": "cannonbase_skinned.chr" if mode == "intact" else "",
                "jaguar--jaguar.cga": "cannonbase_skinned.chr",
                # The two flexible triangles meet the restored rigid base.
                "leopard2a5--leopard2a5.cga": "cannonbase_skinned.chr" if barracuda_inner else "",
                "leclerc--t4-140.cga": "cannonbase_120mm_skinned.chr",
                "merkava4--merkava4.cga": "cannonbase_skinned.chr",
                "merkava4--skindeserthunter.cga": "cannonbase_skinned.chr",
            }.get(Path(intact_main_cga).name.lower())
            if mode == "intact" and grp == "cannonbase_chr":
                # These CHRs supply the flexible part of a composite mesh.
                # The source rigs use distinct atlas islands for the rigid
                # CGF. Several damaged meshes already contain both pieces.
                sleeve = {
                    ("Type96B_Hull01", "type96b--96b.cga"): "cannonbase_96b_skinned.chr",
                    ("VBR_Hull01", "vbr--vbr.cga"): "cannonbase_vbr_arx20_skinned.chr",
                    ("Arjun_Hull01", "arjun mk-1--arjun mk-1a.cga"): "cannonbase_skinned.chr",
                    ("B1Centauro_Hull01", "b1centauro--otomelara105.cga"): "cannonbase_otomelara105_l52_skinned.chr",
                    ("B1Centauro_Hull01", "b1centauro--otomelara105vrcc.cga"): "cannonbase_otomelara105_l52_skinned.chr",
                    ("BWP-2000_Hull01", "bwp2000--bwp2000.cga"): "cannonbase_skinned.chr",
                    ("CV90105-TML_Hull01", "cv90105--cv90105-tml.cga"): "cannonbase_skined.chr",
                    ("ELKE_Hull01", "elke--hull.cga"): "cannonbase_skinned.chr",
                    ("HSTV-L_Hull01", "hstv-l--hstv-l.cga"): "cannonbase_skinned.chr",
                    ("Leclerc-Proto_Hull01", "leclercprototype--tsc.cga"): "cannonbase_skinned.chr",
                    ("Leopard2_Hull01", "leopard2--leopard2.cga"): "cannonbase_skinned.chr",
                    ("Olifant-Mk2_Hull01", "olifant-mk2--hull.cga"): "cannonbase_skinned.chr",
                    ("PTZ-89_Hull01", "type89chinese--hull.cga"): "cannonbaseskinned.chr",
                    ("T-64BV_Hull01", "t-64bv--t-64bv.cga"): "g_cannonbase_skinned.chr",
                    ("TAM2-IP_Hull01", "tam-2cip--tam-2cip.cga"): "cannonbase_skinned.chr",
                    ("Type89_Hull01", "type89--type89.cga"): "cannonbase_skinned.chr",
                    ("Type90_Hull01", "type90--type90.cga"): "cannonbase_skinned.chr",
                    ("ZBD-04A_Hull01", "zbd-04a--zbd-04a.cga"): "cannonbase_skinned.chr",
                    ("BMD-4_Hull01", "bmd-4--bakhcha-u.cga"): "cannonbase_bakhcha-u_2a70_skinned.chr",
                    ("BMP-3_Hull01", "bmp-3--bmp-3.cga"): "cannonbase_bmp-3_2a70_skinned.chr",
                    ("BVP-M2_Hull01", "bvp-m2--hull.cga"): "g_cannonbase_skinned.chr",
                    ("DFSV_Hull01", "teledynedfsv--teledynedfsv.cga"): "cannonbase_teledynedfsv_m65_skinned.chr",
                    ("DFSV_Hull01", "teledynedfsv--bp4.cga"): "cannonbase_teledynedfsv_m65_skinned.chr",
                    ("FV101-Kastet_Hull01", "scorpion90--kastet.cga"): "cannonbase_ztm-1_skinned.chr",
                    ("Centurion-AVRE_Hull01", "centurion-avre--centurion-avre.cga"): "cannonbase_skinned.chr",
                    ("Marder-2-IFV_Hull01", "marder2ifv--marder2ifv.cga"): "cannonbase_marder2ifv_rh-503_skinned.chr",
                    ("Kampfpanzer70_Hull01", "mbt-70-german--mbt-70-german.cga"): "cannonbase-mbt-70-german-skinned.chr",
                    ("MBT-70_Hull01", "mbt-70--mbt-70.cga"): "cannonbase_mbt-70_xm-150e5_skinned.chr",
                    ("MBT-70_Hull01", "mbt-70--mbt-70-bp4.cga"): "cannonbase_mbt-70_xm-150e5_skinned.chr",
                    ("Object287_Hull01", "object287--object287.cga"): "cannonbase_skinned.chr",
                    ("Object787_Hull01", "object787--object787.cga"): "cannonbase_skinned.chr",
                    ("T-72B_Hull01", "t-72b--t-72b.cga"): "cannonbase_skinned.chr",
                    ("XM1_Hull01", "xm1--xm1.cga"): "cannonbase_xm1_l52m68_skinned.chr",
                    ("ZBL-09_Hull01", "zbl-09--zbl-09.cga"): "cannonbase_skinned.chr",
                    ("BMP-2_Hull01", "bmp-2--bmp-2.cga"): "cannonbase_bmp-2_2a42_skinned.chr",
                    ("Leopard1A5_Hull01", "leopard1a5--leopard1a5.cga"): "cannonbase_leopard1a5_l7a3_skinned.chr",
                    ("M60A2_Hull01", "m60a2--m60a2.cga"): "cannonbase_m60a2_xm162e1_skinned.chr",
                    ("Magach-6B_Hull01", "magach-6b--magach-6b.cga"): "cannonbase_skinned.chr",
                    ("OT-64Cobra_Hull01", "ot-64-cobra--ot-64-cobra.cga"): "cannonbase_ot-64-cobra_2a42_skinned.chr",
                    ("Type74_Hull01", "type74--type74.cga"): "cannonbase_skinned.chr",
                    ("AMX-30B2_Hull01", "amx-30b--amx-30b.cga"): "cannonbase_amx30b_skinned.chr",
                    ("AMX-30B2-Brenus_Hull01", "amx-30b--amx-30b.cga"): "cannonbase_amx30b_skinned.chr",
                    ("Centurion-MK11_Hull01", "centurion-mk11--centurion-mk11.cga"): "cannonbase_skinned.chr",
                    ("OF-40_Hull01", "of-40--of-40.cga"): "cannonbase_of-40_otomelara52_skinned.chr",
                    ("T-55M1_Hull01", "t-55am--t-55am.cga"): "cannonbase_t-55am_d-10t2s_skinned.chr",
                    ("T-62M_Hull01", "t-62--t-62.cga"): "cannonbase_t-62m_u-5ts_skinned.chr",
                    ("Leopard1_Hull01", "leopard1--leopard1.cga"): "cannonbase_leopard1_l7a3_skinned.chr",
                    ("LAV-150_Hull01", "lav-150--lav-150.cga"): "cannonbase_lav-150_oerlikon_skinned.chr",
                    ("M-51_Hull01", "m-51--m-51.cga"): "cannonbase_skinned.chr",
                    ("M-50_Hull01", "m-50--m-50.cga"): "cannonbase_skinned.chr",
                    ("T-64_Hull01", "t-64--t-64.cga"): "cannonbase_t-64_d-68_skinned.chr",
                    ("TR-85M1_Hull01", "tr85-m1--tr85-m1.cga"): "cannonbase_a308_tr85-m1_skinned.chr",
                }.get((vtag, Path(intact_main_cga).name.lower()))
                if sleeve and f"{asset_root}/{sleeve}" in cands:
                    paired_cover = sleeve
                    if vtag in {"CV90105-TML_Hull01", "HSTV-L_Hull01"} and "cannonbase" in node_set:
                        # These two are authored in body coordinates without a skin helper.
                        complementary_cover = True
            if (hussein_pair and grp == "cannon_chr"
                    and any(sp.source_path == f"{asset_root}/challenger1_cannon_l50-ruag.cgf"
                            for sp in parts)):
                paired_cover = "cannon_l50-ruag_skinned.chr"
            if (mode == "intact" and vtag == "ZTZ-20_Hull01" and grp == "cannon_chr"
                    and eff_skin_tag == "ZTZ-20_TJ101_Skin_Bundle"
                    and f"{asset_root}/cannon_skinned_tj101.chr" in cands):
                # Its 528 UV triangles include all 24 original ones. The loose
                # net CGF repeats the sheet with an unrelated child offset.
                paired_cover = "cannon_skinned_tj101.chr"
            if paired_cover and "cannonbase_skin" in node_set and any(Path(x).name == paired_cover for x in cands):
                complementary_cover = True
            if (street_pair and grp == "cannonbase_chr"
                    and any(Path(x).name == "cannonbase_challenger2_l30a1_skinned.chr" for x in cands)):
                complementary_cover = True
            if grp == "cannonbase_chr" and not (complementary_belt or complementary_cover) and any(
                sp.category == "cannon"
                and sp.parent_node.lower() == "cannonbase"
                and sp.source_path.endswith(".cgf")
                and "cannonbase" in Path(sp.source_path).stem.lower()
                and not any(
                    m.lower().strip() in ("qwe_default", "default", "1_default") or m.lower().startswith("material #")
                    for m in self._get_cry_meta(sp.source_path).get("materials", [])
                )
                for sp in parts
            ):
                for dropped in cands:
                    _exclude(dropped, "Superseded by cannonbase .cgf")
                continue
            ranked = sorted(
                cands,
                key=lambda x: (
                    -int(bool(paired_cover) and Path(x).name == paired_cover),
                    # Match the active rigid mantlet's model suffix before the
                    # vehicle stem (PT-76 Model1/Model2 have different covers).
                    -int(any(Path(x).stem.removesuffix("_skinned") in {
                                 Path(sp.source_path).stem.removeprefix(veh_stem + "_"),
                                 Path(sp.source_path).stem.removeprefix(Path(asset_root).name + "_"),
                             }
                             for sp in parts if sp.parent_node.lower() == "cannonbase" and sp.source_path.endswith(".cgf"))),
                    -int(_matches_weapon_model(x)),
                    -self._score_variant_match(x, variant_stem, veh_stem),
                    1 if Path(x).name.lower().startswith("g_") else 0,
                    len(x),
                    x,
                ),
            )
            chosen = ranked[0]
            for other in ranked[1:]:
                _exclude(other, f"Non-selected variant for {grp} (chose {Path(chosen).name})")
            local_mount = None
            if (hussein_pair and paired_cover == "cannon_l50-ruag_skinned.chr"
                    and chosen == f"{asset_root}/{paired_cover}" and "cannon_skin" in node_set):
                # Vertices are socket-local. The CHR helper retains an older
                # frame. The CGA and both ends of the matching rigid mesh
                # agree with the damaged mesh's continuous seam.
                local_mount = self._node_world_matrices(intact_main_cga).get("cannonbase")
            _add_part(AttachmentSpec(
                Path(chosen).stem, chosen, "cannonbase" if local_mount is not None else "root",
                local_mount, "cannon", True, explicit_placement=local_mount is not None,
            ))
            if grp == "cannonbase_chr":
                kept_parts: list[AttachmentSpec] = []
                for sp in parts:
                    if (
                        sp.category == "cannon"
                        and sp.parent_node.lower() == "cannonbase"
                        and sp.source_path.endswith(".cgf")
                        and "cannonbase" in Path(sp.source_path).stem.lower()
                        and any(
                            m.lower().strip() in ("qwe_default", "default", "1_default")
                            or m.lower().startswith("material #")
                            for m in self._get_cry_meta(sp.source_path).get("materials", [])
                        )
                    ):
                        _exclude(sp.source_path, f"Superseded by {Path(chosen).name} replacing placeholder material")
                    else:
                        kept_parts.append(sp)
                parts[:] = kept_parts

        # 9. Apply all active substitutions explicitly (including non-hull sub-CDFs and strict overlap cleanup)
        boxer_decal_key = _BOXER_RIWP_WEAPON_MAP[selected_boxer_cannon][2] if is_boxer_riwp and selected_boxer_cannon else None
        # Skin cannon covers can list several mutually exclusive calibers.
        # Gate only groups whose source paths differ in this caliber suffix;
        # secondary weapons and unrelated decorations remain independent.
        skin_cannon_groups: dict[str, set[str]] = {}
        for sub in substitutions:
            dest = self._pick_sub_geom(sub, mode)
            match = re.search(r"_cannon_(\d{2,3})(?=\D|$)", Path(dest).stem.lower())
            if sub.get("_is_skin") == "1" and match:
                group = re.sub(r"_cannon_\d{2,3}(?=\D|$)", "_cannon_{caliber}", dest)
                skin_cannon_groups.setdefault(group, set()).add(match.group(1))

        def _retire_superseded_parts(new_cand: str, target_anchor: str, target_cat: str,
                                     rep_path: str, declared_part: str) -> None:
            rep_norm = normalize_pak_path(rep_path)
            anc_low = target_anchor.lower()
            is_new_cb_chr = new_cand.endswith(".chr") and "cannonbase" in Path(new_cand).stem.lower()
            # Retire a flexible skin without swallowing an adjacent rigid
            # cover. Both pairs have separate UVs and common source frames.
            rigid_companion = barracuda_inner if new_cand == barracuda_net else None
            if mode == "intact" and declared_part.lower() == "cannonbase_skin":
                if (vtag == "OF-40_Hull01" and new_cand == "objects/vehicles/mbt/of-40/cannonbase_of-40_barracuda_skinned.chr"):
                    rigid_companion = f"{asset_root}/of-40_cannonbase_of-40_otomelara52.cgf"
                if vtag == "Object195_Hull01" and "cannonbase_skin" in node_set and (
                        new_cand == "objects/vehicles/mbt/object195/cannonbase_skinned_bp6.chr"):
                    rigid_companion = "objects/vehicles/mbt/object195/object195_cannonbase_object195.cgf"
                elif vtag == "K2-BlackPanther_Hull01" and (
                        new_cand == "objects/vehicles/mbt/k2/cannonbase_k2_kraken_skinned.chr"):
                    rigid_companion = "objects/vehicles/mbt/k2/k2_cannonbase_k2_120mm.cgf"
            is_excl_role = target_cat in ("turret", "cannon", "aps") or anc_low in (
                "turret", "cannon", "cannonbase", "smoke_caps", "turret_aps", "hull_aps", "cannon02", "cannonbase02"
            )
            # A cosmetic point may be missing from the render CGA. Inferring
            # its parent only locates the decoration, it does not authorize
            # retiring every structural mesh on that parent. Explicit replace
            # still applies (e.g. Vanguard replaces just the detachparts).
            if re.fullmatch(r"noeffect\d+|(?:hull|turret|cannonbase)_misc\d*", declared_part.lower()):
                is_excl_role = False
            kept: list[AttachmentSpec] = []
            for sp in parts:
                if sp.category == "main":
                    kept.append(sp)
                    continue
                if (mode == "intact" and vtag == "T-15-Kinzhal_Hull01"
                        and new_cand == "objects/vehicles/td/t-15/door_bp8_skinned.chr"
                        and sp.source_path == "objects/vehicles/td/t-15/door_skinned.chr"
                        and sp.parent_node.lower() == anc_low == "animated01"):
                    # BP8 declares the socket without a replace path. This is
                    # the complete skinned door, including the original glass.
                    _exclude(sp.source_path, "BP8 skinned door supersedes the stock door")
                    continue
                if rep_norm and sp.source_path == rep_norm:
                    _exclude(sp.source_path, f"Replaced by substitution ({Path(new_cand).name})")
                    continue
                if (rigid_companion and sp.source_path == rigid_companion
                        and sp.parent_node.lower() == "cannonbase"):
                    kept.append(sp)
                    continue
                # A replacement cloth/skin CHR has no CGF physics. Keep the
                # separately bound physics shell unless explicitly replaced above.
                if (mode == "armor" and is_new_cb_chr and sp.source_path.endswith(".cgf")
                        and "cannonbase" in Path(sp.source_path).stem.lower()
                        and self._get_cry_meta(sp.source_path).get("has_physics")):
                    kept.append(sp)
                    continue
                if is_new_cb_chr and "cannonbase" in Path(sp.source_path).stem.lower() and sp.source_path not in sub_dests and sp.source_path not in cdf_att_paths:
                    _exclude(sp.source_path, f"Superseded by {Path(new_cand).name}")
                    continue
                if is_excl_role and sp.parent_node.lower() == anc_low and sp.category == target_cat and sp.source_path != new_cand and sp.source_path not in sub_dests and sp.source_path not in cdf_att_paths and not sp.notes.startswith("Applied via non-hull CDF"):
                    _exclude(sp.source_path, f"Superseded on {target_anchor} by {Path(new_cand).name}")
                    continue
                kept.append(sp)
            parts[:] = kept

        for idx, sub in enumerate(substitutions):
            cand = self._pick_sub_geom(sub, mode)
            if not cand or cand.endswith("emptygeo.cgf"):
                continue
            match = re.search(r"_cannon_(\d{2,3})(?=\D|$)", Path(cand).stem.lower())
            if sub.get("_is_skin") == "1" and match and selected_calibers:
                group = re.sub(r"_cannon_\d{2,3}(?=\D|$)", "_cannon_{caliber}", cand)
                alternatives = skin_cannon_groups.get(group, set())
                if len(alternatives) > 1 and alternatives & selected_calibers and match.group(1) not in selected_calibers:
                    _exclude(cand, "Unselected weapon caliber skin attachment")
                    continue
            comp = (sub.get("component") or "").strip()
            part = (sub.get("part") or "").strip()
            if wreck_body and cand == wreck_body and "hull" in (part.lower(), comp.lower()):
                continue
            if (mode == "intact" and vtag == "T-15-Kinzhal_Hull01"
                    and eff_skin_tag == "T-15-Kinzhal_CN_ArmyDay_Skin_Bundle"
                    and part in {"usid_hull", "usid_turret"} and part not in node_set
                    and cand == f"objects/vehicles/afv/t249/t249_{part}.cgf"):
                # The regional record references two T249-only sockets.
                # Neither exists on this CGA. Falling back by filename both
                # floats the props and wrongly removes the original turret.
                _exclude(cand, "Foreign T249 skin geometry has no USID mount on this CGA")
                continue
            if cand.endswith(".cdf"):
                if (comp.lower() == "hull" or part.lower() == "hull") or cand == effective_cdf:
                    continue
                if not self.pak_repo.exists(cand):
                    warnings.append(f"几何替换子 CDF 在 PAK 中不存在：{cand}")
                    continue
                c_model, c_mtl, c_atts = self._parse_cdf(cand)
                from .geometry_converter import _mat4_mul, _IDENTITY_4X4 as _IDENTITY4
                assembly_anchor = (part or comp or "root").lower()
                # The needle CDF replaces that same MG. Resolve the socket
                # before composing either the metal or the cloth transform.
                if (mode == "intact" and vtag == "T-14-152_Hull01" and "cannon02" in node_set
                        and cand == "objects/vehicles/mbt/t-14armata/skingeometry/koschei/needle/needle.cdf"
                        and normalize_pak_path(sub.get("replace") or "") == "objects/vehicles/mbt/t-14armata/t-14armata_cannon_mg.cgf"):
                    assembly_anchor = "cannon02"
                if assembly_anchor not in node_set:
                    if assembly_anchor.startswith("flag"):
                        # Optional flag substitutions are not an instruction to
                        # spawn the complete reusable pole at vehicle origin.
                        _exclude(cand, f"Optional flag socket {assembly_anchor} absent in selected CGA")
                        continue
                    assembly_anchor = self._infer_anchor_and_category(c_model or cand, node_set)[0] or "root"
                vehicle_nodes = self._node_world_matrices(intact_main_cga or main_model_path)
                assembly_matrix = self._rigid_matrix(vehicle_nodes.get(assembly_anchor, list(_IDENTITY4)))
                child_nodes = self._node_world_matrices(c_model or "")
                sub_targets_cdf: list[tuple[str, str, list[float] | None, str | None]] = []
                if c_model and self.pak_repo.exists(c_model):
                    sub_targets_cdf.append((c_model, part or comp or "", None, c_mtl))
                for ca in c_atts:
                    c_sp = normalize_pak_path(str(ca.get("source_path") or ""))
                    if c_sp and self.pak_repo.exists(c_sp):
                        sub_targets_cdf.append((c_sp, ca.get("parent_node") or part or comp or "", ca.get("transform_matrix"), ca.get("material_hint")))
                for c_sp, c_anc_raw, c_mat, c_mhint in sub_targets_cdf:
                    # CDF children live in the sub-character's coordinates. Never
                    # guess a vehicle hull/turret bone from the child filename.
                    local_attach = c_mat or list(_IDENTITY4)
                    if c_sp != c_model and all(abs(a - b) < 1e-5 for a, b in zip(local_attach, _IDENTITY4)):
                        local_attach = child_nodes.get(str(c_anc_raw).lower(), local_attach)
                    cdf_world = _mat4_mul(assembly_matrix, self._rigid_matrix(local_attach))
                    _, c_cat = self._infer_anchor_and_category(c_sp, node_set)
                    if c_mhint and c_mhint not in material_hints:
                        material_hints.append(c_mhint)
                    # Child meshes of one CDF are complementary, even when names
                    # infer the same turret/cannon role. Retire only its source.
                    if c_sp == c_model:
                        _retire_superseded_parts(c_sp, assembly_anchor, c_cat,
                                                 sub.get("replace") or "", part or comp)
                    _add_part(
                        AttachmentSpec(
                            part_id=f"{part or comp or 'sub'}_{Path(c_sp).stem}",
                            source_path=c_sp,
                            parent_node=assembly_anchor,
                            transform_matrix=cdf_world,
                            category=c_cat,
                            visible=True,
                            notes="Applied via non-hull CDF substitution",
                            material_hint=c_mhint or None,
                            explicit_placement=True,
                        )
                    )
                continue
            if not self.pak_repo.exists(cand):
                warnings.append(f"几何替换目标在 PAK 中不存在：{cand}")
                continue
            # Some skins point GeometrySubstitutions at collision-only CGFs
            # (for example *_saw_proxy and BattlePass *_proxy assets). Keep
            # only files with a valid CryEngine chunk table but no render-mesh
            # stream out of scene parts; node names alone are insufficient.
            # Armor extraction still needs their physics source.
            cand_meta = self._get_cry_meta(cand)
            if self._is_collision_only_geometry_meta(cand_meta):
                if mode == "armor" and cand_meta.get("has_physics"):
                    physics_only_geoms.append(cand)
                else:
                    _exclude(cand, "Skin substitution has no render-mesh stream; excluded from render parts")
                continue
            if is_boxer_riwp and boxer_decal_key and "xm5-warhawk_skin_decal_" in cand:
                if f"_{boxer_decal_key}.cgf" not in cand:
                    _exclude(cand, f"Unselected Boxer RIWP weapon decal ({boxer_decal_key} active)")
                    continue
            anchor = part or comp or ""
            if anchor.lower() not in node_set:
                inferred_anchor, cat = self._infer_anchor_and_category(cand, node_set)
                if inferred_anchor:
                    anchor = inferred_anchor
                elif cand.endswith(".chr"):
                    anchor = "root"
                elif self._is_baked_world_cgf(cand):
                    anchor = "root"
                elif "hull" in node_set and not anchor:
                    anchor = "hull"
                else:
                    # Drop unanchored skin ornament that has no CGA bone and isn't world-baked (e.g. M1A2_MadMax saw_proxy)
                    _exclude(cand, f"Substitution target anchor {anchor or '?'} missing in CGA")
                    continue
            else:
                _, cat = self._infer_anchor_and_category(cand, node_set)
            if cand.endswith(".chr") and any(tok in Path(cand).name.lower() for tok in ("door", "ramp", "gate")):
                cat = "door"
            if cand.endswith(".chr") and any(max(abs(v) for v in pos) > 0.1 for pos in (self._get_cry_meta(cand).get("node_pos_m") or {}).values()):
                anchor = "root"
            elif (mode == "wreck" and vtag == "M48-GAU-8_Hull01"
                  and cand == "objects/vehicles/afv/m48-gau8/m48-gau8_th4_turret_gau8_damaged.cgf"
                  and "turret" in node_set and (part or comp) == "turret_misc"):
                # TH4 retains a subset of the original ornament in turret space.
                # Its asymmetric bounding box is not a baked world translation.
                anchor = "turret"
            elif self._should_reanchor_world_baked_cgf(cand, anchor, anchor_meta):
                anchor = "root"
            _retire_superseded_parts(cand, anchor, cat, sub.get("replace") or "", part or comp)
            # Two unrelated skins substitute the same untextured 2 cm helper
            # sphere for removed geometry. Keep the retirement above. A Hull
            # material fallback would otherwise draw a dot below the model.
            if (mode == "intact"
                    and cand == "objects/vehicles/mbt/challenger2b-140/challenger2b-140_nothing.cgf"
                    and (vtag, eff_skin_tag, part) in {
                        ("Challenger2_Hull01", "Challenger2_FaughBallaghBP10_Skin_Bundle", "turret_aps"),
                        ("T-80B_Hull01", "T-80B_WW2PM_Skin_Bundle", "smoke_caps"),
                    }):
                _exclude(cand, "Untextured Nothing substitution marker, original part retired")
                continue
            local_chr_mount = None
            if (mode == "intact" and vtag == "M1A2_Hull01"
                    and cand == "objects/vehicles/mbt/m1a2/m1a2_afd_turret_stars.cgf"
                    and anchor.lower() == "noeffect06"):
                # The star's high local Z misleads the world-bounds heuristic.
                local_chr_mount = self._node_world_matrices(main_model_path).get("noeffect06")
            if (cand, anchor.lower()) in {
                ("objects/vehicles/mbt/m1a2/clock_archangel_skinned.chr", "animated02"),
                ("objects/vehicles/mbt/m1a2/wings_archangel_skinned.chr", "animated01"),
                ("objects/vehicles/mbt/k2/k2_turret_kraken_skinned.chr", "animated01"),
                ("objects/vehicles/mbt/k2/k2_kraken_blind_skinned.chr", "animated02"),
            }:
                # Identity CHR node/root with turret-local vertices. Absolute
                # child-joint positions do not make this vehicle-space geometry.
                # Pin the source CGA placement for both render paths rather than
                # letting their generic skinned-bounds heuristics disagree.
                local_chr_mount = self._node_world_matrices(main_model_path).get(anchor.lower())
            _add_part(
                AttachmentSpec(
                    part_id=part or comp or f"sub_{idx}_{Path(cand).stem}",
                    source_path=cand,
                    parent_node=anchor,
                    transform_matrix=local_chr_mount,
                    category=cat,
                    visible=True,
                    notes="Applied via GeometrySubstitutions",
                    material_hint=sub.get("material") or None,
                    # This flat star is in turret-local space. Its high local
                    # Z is not a vehicle-space offset to strip in the builders.
                    explicit_placement=(local_chr_mount is not None or (
                        cand == "objects/vehicles/lt/m8/m8_mgm166_turret_masterskin.cgf"
                        and anchor.lower() == "noeffect03")),
                )
            )

        # The 9P157-2 NoEffect04 replacement exports the *entire* skirt.
        # The optional module changes a local area, not the rest of the shell.
        # Only reconstruct the stock fallback when no explicit panel won.
        if (vtag == "Khrizantema-9P157-2_Hull01" and mode in {"intact", "wreck"}
                and asset_root == "objects/vehicles/td/khrizantema"):
            skirt_base = asset_root + "/khrizantema_sideskirt"
            plain_damage = skirt_base + "01_hull_damaged.cgf"
            module_damage = skirt_base + "01_radar_hull_damaged.cgf"
            skin_panel = skirt_base + "02_hull.cgf"
            stock_panel = skirt_base + "01_hull.cgf"
            damaged_body = asset_root + "/khrizantema--khrizantema_damaged.cga"
            standard_body = asset_root + "/khrizantema--khrizantema.cga"
            if (eff_skin_tag == "__default__"
                    and main_model_path == (damaged_body if mode == "wreck" else standard_body)
                    and "Khrizantema-9P157-2_Ability_Radar" not in active_modules
                    and "noeffect04" not in removed_components
                    and not any(p.source_path in {stock_panel, skin_panel, plain_damage, module_damage}
                                or p.part_id.lower() == "noeffect04" for p in parts)):
                panel = plain_damage if mode == "wreck" else stock_panel
                if self.pak_repo.exists(panel):
                    _add_part(AttachmentSpec(
                        part_id="NoEffect04", source_path=panel, parent_node="root",
                        category="attachment", notes="Stock panel shared with the module variant",
                    ))
            # node_set intentionally uses the intact reference skeleton.
            damaged_nodes = (self._get_cry_meta(damaged_body).get("node_set", set())
                             if mode == "wreck" and main_model_path == damaged_body else set())
            if (damaged_nodes and "animated01" not in damaged_nodes
                    and any(p.source_path in {plain_damage, module_damage} for p in parts)):
                # Both damaged panels have their own static cover. The forced
                # BP6 module includes all 10,777 plain panel triangles (XYZ/UV)
                # and the unique detail. Keep it once, never bind a live CHR
                # to the destroyed CGA's missing animated01.
                redundant = {asset_root + "/radar_skinned.chr"}
                if (eff_skin_tag == "Khrizantema-9P157-2_BattlePass06_Skin_Bundle"
                        and any(p.source_path == module_damage and p.parent_node == "root" for p in parts)
                        and any(p.source_path == plain_damage and p.parent_node == "hull_misc"
                                and p.transform_matrix is None for p in parts)):
                    redundant.add(plain_damage)
                for part_spec in list(parts):
                    if part_spec.source_path in redundant:
                        parts.remove(part_spec)
                        _exclude(part_spec.source_path, "Already part of the static damaged panel")

        # Render-only additions must not replace structural geometry or
        # duplicate a mesh selected by a newer CDF/substitution record.
        if mode in ("intact", "wreck"):
            additions = _WRECK_SKIN_ADDITIONS if mode == "wreck" else _SKIN_RENDER_ADDITIONS
            for anchor, path in additions.get((vtag, eff_skin_tag), ()):
                if (anchor in node_set and self.pak_repo.exists(path)
                        and not any(p.source_path == path for p in parts)):
                    _add_part(AttachmentSpec(
                        part_id=Path(path).stem, source_path=path, parent_node=anchor,
                        explicit_placement=True, notes="Skin-specific local render mesh",
                    ))

        if (vtag == "Msta-S_Hull01" and mode in ("intact", "wreck")
                and eff_skin_tag == "__default__" and "hull" in node_set):
            suffix = "_damaged" if mode == "wreck" else ""
            rear = f"{asset_root}/msta-s_detachpart_hull_bp6{suffix}.cgf"
            if (main_model_path == f"{asset_root}/msta-s--msta-s{suffix}.cga"
                    and self.pak_repo.exists(rear) and rear not in sub_by_replace
                    and not any(q.source_path == rear for q in parts)):
                _add_part(AttachmentSpec(Path(rear).stem, rear, "hull",
                                         explicit_placement=True, notes="Stock rear hull insert"))

        if (vtag == "Object195_Hull01" and mode in ("intact", "wreck")
                and eff_skin_tag != "Object195_BattlePass06_Skin_Bundle"
                and "hull" in node_set):
            suffix = "_damaged" if mode == "wreck" else ""
            deck = f"{asset_root}/object195_detachparts_bp6{suffix}.cgf"
            if (main_model_path == f"{asset_root}/object195--object195{suffix}.cga"
                    and self.pak_repo.exists(deck) and not any(q.source_path == deck for q in parts)):
                # The damaged stream is shared verbatim, including its
                # registered one-face seam cut against the hull.
                deck_id = Path(deck).stem if mode == "wreck" else "object195_rear_deck"
                _add_part(AttachmentSpec(deck_id, deck, "hull",
                                         explicit_placement=True, notes="Shared engine deck in hull coordinates"))

        if (mode == "intact" and vtag == "M8-MGM-166_Hull01"
                and main_model_path == "objects/vehicles/lt/m8/m8--m8-mgm-166.cga"):
            cap = f"{asset_root}/m8-mgm-166_missilecap.cgf"
            ports = [f"missile{n:02d}" for n in range(1, 13)]
            if (self.pak_repo.exists(cap) and all(port in node_set for port in ports)
                    and cap not in sub_dests and cap not in cdf_att_paths
                    and not any(q.source_path == cap for q in parts)):
                # One source instance closes both ends of a tube. The three
                # different internal models and the outer doors are separate.
                for port in ports:
                    _add_part(AttachmentSpec("cap_" + port, cap, port, explicit_placement=True,
                                             notes="Paired tube end caps on authored sockets"))

        # These static links are authored in hull space, with no namesake
        # socket. They require the corresponding visible part set. Never
        # reinstate a source explicitly removed by a substitution.
        if "hull" in node_set and ((mode == "intact" and (is_t90m or jaguar_rig))
                                   or (mode == "wreck" and is_t90m)):
            selected_files = {p.source_path for p in parts if p.visible}
            links = []
            if (jaguar_rig and main_model_path == "objects/vehicles/afv/ebrc-jaguar/jaguar--jaguar.cga"
                    and all(f"{asset_root}/suspension_{side}.chr" in selected_files
                            for side in ("left", "right"))):
                # The two CHRs carry the moving arms. The central carrier
                # does not duplicate their triangles and uses the same atlas.
                links.append("jaguar_detach_suspension.cgf")
            if (is_t90m and main_model_path == "objects/vehicles/mbt/t-90m/t-90m--t-90m.cga"
                    and f"{asset_root}/t-90m_era01_hull.cgf" in selected_files):
                # The legacy sidescirt combines 5,619 + 1,232 faces from
                # these pieces. Keep the separate originals; only Ver3
                # continues the panel past their four opposing seam faces.
                links.append("t-90m_era_base_hull.cgf")
                if t90m_layer == 2 and f"{asset_root}/t-90m_era201_hull.cgf" in selected_files:
                    links.append("t-90m_ver3_era_base.cgf")
            if (mode == "wreck" and is_t90m
                    and main_model_path == "objects/vehicles/mbt/t-90m/t-90m--t-90m_damaged.cga"
                    and f"{asset_root}/t-90m_era01_hull_broken.cgf" in selected_files):
                # Both wreck-specific panels retain the original hull frame.
                # The third layout uses a shorter, 1,858-face rear extension.
                links.append("t-90m_era_base_hull_damaged.cgf")
                if t90m_layer == 2 and f"{asset_root}/t-90m_era201_hull_broken.cgf" in selected_files:
                    links.append("t-90m_ver3_era_base_damaged.cgf")
            for filename in links:
                path = f"{asset_root}/{filename}"
                if (path not in sub_by_replace and path not in sub_dests
                        and not any(p.source_path == path for p in parts) and self.pak_repo.exists(path)):
                    _add_part(AttachmentSpec(
                        part_id=Path(path).stem, source_path=path, parent_node="hull",
                        explicit_placement=True, notes="Source hull-space assembly",
                    ))

        # Jaguar's 01..10 nodes animate different meshes in the source
        # turret_left_down ANM. Only 11 and 12 share the terminal mesh.
        if jaguar_rig:
            animated_mounts = {
                "jaguar_cannon02_servob1": 1, "jaguar_cannon02_servoa1": 2,
                "jaguar_cannon02_sleeve": 3, "jaguar_cannon02_door": 4,
                "jaguar_cannon02_doorservoa2": 5, "jaguar_cannon02_doorservoa1": 6,
                "jaguar_cannon02": 7, "jaguar_cannon02_servob2": 8,
                "jaguar_cannon02_servoa2": 9, "jaguar_cannon02_stand": 10,
                "jaguar_missile": 11,
            }
            for part in parts:
                socket = animated_mounts.get(part.part_id.removesuffix("_damaged"))
                if socket and part.source_path.endswith(f"/{part.part_id}.cgf") and not part.transform_matrix:
                    part.parent_node = f"missile{socket:02d}"

        # These CGAs contain two independent branches, but only a single
        # authored set of these meshes. Use the second socket's transform
        # (including animations), never a reflected mesh or a fixed offset.
        # Resolve after substitutions so a removed source stays removed.
        twin_meshes = {
            "Kornet-D1_Hull01": {
                "kornet-d1_turret_kornet-d1.cgf": ("turret", "turret02"),
                "kornet-d1_cannon_kornet-d1.cgf": ("cannon", "cannon02"),
                **{f"kornet-d1_missile{i:02d}_cannon_kornet-d1.cgf":
                   (f"missile{i:02d}", f"missile{i+4:02d}") for i in range(1, 5)},
            },
            "KornetEM_Hull01": {
                "kornet-em_turret.cgf": ("turret", "turret02"),
                "kornet-em_cannon.cgf": ("cannon", "cannon02"),
                "kornet-em_hatch.cgf": ("hatch", "hatch02"),
            },
            "EBRC-Jaguar_Hull01": {"jaguar_missile.cgf": ("missile11", "missile12")} if jaguar_rig else {},
        }.get(vtag)
        if twin_meshes:
            occupied = {x.parent_node.lower() for x in parts}
            for part in list(parts):
                pair = twin_meshes.get(Path(part.source_path).name.replace("_damaged.cgf", ".cgf"))
                if not pair or part.parent_node.lower() != pair[0] or part.transform_matrix:
                    continue
                dest = pair[1]
                if dest in node_set and dest not in occupied:
                    _add_part(replace(part, part_id=f"{part.part_id}__{dest}", parent_node=dest,
                                      notes=f"Second CGA instance of {part.part_id}"))
                    occupied.add(dest)

        if (samurai_cdf and effective_cdf == samurai_cdf
                and main_model_path == f"{asset_root}/challenger2b-140--challenger2.cga"):
            # The original S6TH offsets for 02 and 03 miss the current mesh.
            # Its unique 04 on the roof already has the correct transform.
            sockets = self._node_world_matrices(main_model_path)
            for pole in parts:
                if (pole.part_id in {"antenna02", "antenna03"} and pole.part_id in sockets
                        and pole.source_path == "objects/vehicles/vehicles_common/antenna_short.chr"
                        and pole.transform_matrix is not None):
                    pole.parent_node = pole.part_id
                    pole.transform_matrix = self._rigid_matrix(sockets[pole.part_id])
                    pole.explicit_placement = True
                    pole.notes = "S6TH antenna on current Challenger 2 CGA socket"

        # Victory Day declares an obsolete 01/05 pair, but uses the same
        # ATDU CGA and the exact same turret mesh as stock. Its two current
        # mounts are 01/02. Keep the CDF instance IDs and the dedicated decals.
        if (mode == "intact" and vtag == "Challenger2-140_Hull01"
                and eff_skin_tag == "Challenger2-140_VictoryDay_Skin_Bundle"
                and effective_cdf == f"{asset_root}/challenger2b-140--challenger2b-140_vicday.cdf"
                and main_model_path == f"{asset_root}/challenger2b-140--challenger2b-140.cga"
                and any(p.visible and p.source_path == f"{asset_root}/challenger2b-140_turret_challenger2b-140.cgf"
                        for p in parts)):
            sockets = self._node_world_matrices(main_model_path)
            poles = {p.part_id: p for p in parts if p.visible and p.transform_matrix is not None
                     and p.source_path == "objects/vehicles/vehicles_common/antenna_short.chr"}
            if (set(poles) == {"antenna01", "antenna05"} and "antenna05" not in sockets
                    and {"antenna01", "antenna02"}.issubset(sockets)):
                for part_id, socket in (("antenna01", "antenna01"), ("antenna05", "antenna02")):
                    pole = poles[part_id]
                    pole.parent_node = socket
                    pole.transform_matrix = self._rigid_matrix(sockets[socket])
                    pole.explicit_placement = True
                    pole.notes = "Victory Day antenna on shared ATDU CGA socket"

        if (vtag == "BMPT-Proto_Hull01" and intact_main_cga == "objects/vehicles/td/bmpt/bmpt--bmptprototype.cga"):
            # One repeated mesh, four sockets on cannon02. The CGFs at
            # 05–11 are different children and must retain their own pivots.
            template = next((p for p in parts if p.source_path == f"{asset_root}/bmptprototype_missile01.cgf"
                             and p.parent_node == "missile01" and p.visible and not p.explicit_placement), None)
            if template and all(f"missile{n:02d}" in node_set for n in range(1, 5)):
                for n in range(2, 5):
                    socket = f"missile{n:02d}"
                    if not any(p.parent_node == socket for p in parts):
                        _add_part(replace(template, part_id=f"bmptprototype_{socket}", parent_node=socket))
        if (vtag == "BMPT_Hull01" and intact_main_cga == "objects/vehicles/td/bmpt/bmpt--bmpt.cga"):
            for p in parts:
                if (p.source_path == f"{asset_root}/bmpt_2017_detachparts_turret.cgf"
                        and not p.explicit_placement and p.parent_node == "root"):
                    p.parent_node = "turret"
        # The M60-2000 CDF supplies a hull and an M1A1-compatible upper rig.
        # Both of its dedicated upper material sets live in the M1A1 tree.
        # Keep the M60 CGA, sockets, suspension, hull and cosmetic overrides.
        hybrid_tables: dict[str, tuple[str, str]] = {}
        if (vtag == "M60-2000_Hull01" and intact_main_cga == "objects/vehicles/mbt/m60a3/m60--2000.cga"
                and "M60-2000_120mm_Cannon01" in active_set and "M60-2000_Armor_Turret01" in active_set):
            shared = "objects/vehicles/mbt/m1a1"
            neon = mode == "intact" and eff_skin_tag == "M60-2000_Neon_Skin_Bundle"
            tables = "m60-2000_neon" if neon else "m60-2000_basecamo"
            upper = [
                ("m1a1_turret_m1a1", "turret", "turret"),
                ("m1a1_detachparts_turret_m1a1", "turret", "attachment"),
                ("m1a1_cannon_m256", "cannon", "cannon"),
                ("m1a1_cannonbase_m1a1_m256", "cannonbase", "cannon"),
                ("m1a1_smokecaps_turret_m1a1", "smoke_caps", "attachment"),
                ("m1a1_cage_turret_m1a1", "turret_armor_cage01", "cage"),
                ("m1a1_spacedstock01_turret_m1a1", "turret_armor_spaced_stock01", "attachment"),
                ("m1a1_spacedstock01_cannonbase_m1a1_m256", "cannonbase_armor_spaced_stock01", "attachment"),
                ("m1a1_nodest_turret_m1a1", "turret_nodest", "nodest"),
            ]
            if not neon:  # Neon explicitly clears NoEffect01 through NoEffect04.
                upper.extend((f"m1a1_noeffect{n:02d}_turret_m1a1", f"noeffect{n:02d}", "attachment")
                             for n in range(1, 5))
            mounted = []
            for stem, socket, role in upper:
                damaged = f"{shared}/{stem}_damaged.cgf"
                mesh = damaged if mode == "wreck" and self.pak_repo.exists(damaged) else f"{shared}/{stem}.cgf"
                if socket not in node_set or not self.pak_repo.exists(mesh):
                    break
                mounted.append(AttachmentSpec(Path(mesh).stem, mesh, socket, None, role, True))
            if len(mounted) == len(upper):
                obsolete = {"m60a1_detachparts_turret_m60a1", "m60a1_detachparts_era_turret_m60a1",
                            "m60a3_turret_m60a3", "m60a3_turret_m60a3_damaged", "m60a3_turret_smokecaps",
                            "cannon_m68a1_skinned", "cannonbase_m60a3_m68_skinned"}
                for old_part in list(parts):
                    if (old_part.source_path.startswith(asset_root + "/") and Path(old_part.source_path).stem in obsolete
                            and old_part.source_path not in sub_dests and old_part.source_path not in cdf_att_paths):
                        parts.remove(old_part)
                        _exclude(old_part.source_path, "M60-2000 uses its dedicated cross-directory upper assembly")
                material_hints[:] = [m for m in material_hints if not Path(m).stem.lower().startswith(
                    ("m60a3_turret_m60a3", "m60a3_cannon_m68"))]
                for upper_part in mounted:
                    _add_part(upper_part)
                for stem in ("m1a1_spaced_armor", "m1a1_spaced_armor_turret", "m1a1_turret_m1a1", "m1a1_cannon_m256"):
                    base = f"{shared}/{stem}.mtl"
                    target = base
                    if mode == "intact":
                        target = f"{shared}/materials/skin_{tables}/{stem}_skin_{tables}.mtl"
                    elif mode == "wreck" and self.pak_repo.exists(f"{shared}/{stem}_damaged.mtl"):
                        target = f"{shared}/{stem}_damaged.mtl"
                    if self.pak_repo.exists(target):
                        hybrid_tables[stem] = hybrid_tables[stem + "_damaged"] = (base, target)
        paired_sources: dict[str, str] = {}
        # Dedicated variant meshes which compete with a generic mesh on the
        # same CGA. Never displace an explicit CDF or substitution target.
        if vtag in {"Tiran6_Hull01", "T-55_Hull01", "NGAFV_Hull01", "M8_Hull01", "M8-BTN_Hull01"}:
            def _variant_component(name, socket, role, replace=()):
                base = f"{asset_root}/{name}"
                damaged = base + "_damaged.cgf"
                mesh = damaged if mode == "wreck" and self.pak_repo.exists(damaged) else base + ".cgf"
                if (socket not in node_set or not self.pak_repo.exists(mesh)
                        or mesh in sub_dests or mesh in cdf_att_paths):
                    return
                removing = [s for s in parts if s.source_path == mesh or
                            Path(s.source_path).stem.removesuffix("_damaged") in replace]
                if any(s.source_path in sub_dests or s.source_path in cdf_att_paths for s in removing):
                    return
                for sp in removing:
                    parts.remove(sp)
                    if sp.source_path != mesh:
                        _exclude(sp.source_path, "variant-specific replacement")
                excluded_set.discard(mesh)
                excluded_assets[:] = [e for e in excluded_assets if e["path"] != mesh]
                parts.append(AttachmentSpec(Path(mesh).stem, mesh, socket, None, role, True))

            if vtag == "NGAFV_Hull01" and mode in {"intact", "wreck"}:
                # No hull_sideskirt joint. The original vertices are in hull
                # space. The BP5 side art uses hull slot 5 on this CGF.
                _variant_component("ngafv_sideskirt01_hull", "hull", "attachment")
            if (vtag in {"M8_Hull01", "M8-BTN_Hull01"} and "smoke_caps03" in node_set
                    and any("m8_applique03_turret" in s.source_path for s in parts)):
                _variant_component("m8_smokecaps_turret03", "smoke_caps03", "attachment")
            if vtag == "Tiran6_Hull01" and intact_main_cga.endswith("/t-62--t-62.cga"):
                _variant_component("tiran6_tiranprops_hull", "hull", "attachment")
                _variant_component("tiran6_tiranprops_turret", "turret", "attachment")
                _variant_component("tiran6_gun01_cannobase", "cannonbase_misc", "attachment")
                _variant_component("tiran6_spacedstock01_turret_tiran6", "turret_armor_spaced_stock01",
                                   "attachment", ("t-62_spacedstock01_turret_t-62",))
                if active_role_fields.get("ERAPart"):
                    _variant_component("tiran6_upgradeparts_hull", "hull", "attachment")
                else:
                    _variant_component("tiran6_stockparts_hull", "hull", "attachment")
                    _variant_component("tiran6_stockparts_turret", "turret", "attachment")
            elif mode == "intact" and eff_skin_tag == "T-55_KPz_Skin_Bundle":
                _variant_component("object155_turret_t-55_kpz", "turret", "turret",
                                   ("object155_turret_t-55", "object155_turret_object155"))
        if vtag == "PT-76_Hull01" and mode == "wreck":
            paired_sources[f"{asset_root}/cannonbase_pt-76_d-56t-model1_skinned.chr"] = (
                f"{asset_root}/pt-76_cannonbase_pt-76_d-56t-model1_damaged.cgf")
        if (mode == "wreck" and vtag in {"T92_Hull01", "T92LT_Hull01"}
                and main_model_path == "objects/vehicles/lt/t92/t92--t92_damaged.cga"):
            # The damaged turret includes the right assembly in a rotated
            # pose (507 matching triangles), separate from the left copy.
            paired_sources[f"{asset_root}/t92_cannon_coax.cgf"] = f"{asset_root}/t92_turret_t92_damaged.cgf"
        if (vtag in {"BMPT_Hull01", "BMPT-2017_Hull01"} and asset_root == "objects/vehicles/td/bmpt"
                and mode in ("intact", "wreck")):
            # The four distinct socket meshes form a complete set. The
            # independent template is a second object on just socket 01.
            family = "bmpt-2017" if vtag == "BMPT-2017_Hull01" else "bmpt"
            group = [f"{asset_root}/{family}_missile{n:02d}.cgf" for n in range(1, 5)]
            if all(any(p.source_path == f and p.visible and p.parent_node == f"missile{n:02d}"
                       for p in parts) for n, f in enumerate(group, 1)):
                paired_sources[f"{asset_root}/bmpt_atgm_missile01.cgf"] = group[0]
        if mode in ("intact", "wreck"):
            if vtag == "CV90105-TML_Hull01" and asset_root == "objects/vehicles/lt/cv90105-tml":
                # The 840-face replacement combines the 480 stock faces
                # and all 360 fastener faces. Only drop the loose copy.
                paired_sources[f"{asset_root}/cv90105_detachparts_turret_cv90105-tlm.cgf"] = (
                    f"{asset_root}/cv90105_smokecaps01_cv90105-tlm.cgf")
            if vtag == "BMP-2M_Hull01":
                shell = f"{asset_root}/bmp-2m_turret{'_damaged' if mode == 'wreck' else ''}.cgf"
                # The turret embeds both side assemblies. The loose legacy
                # file has 23,904 UV triangles in common, is offset by the
                # unrelated rear node and takes a different atlas. Preserve
                # the four independent socket inserts and the upgrade slots.
                paired_sources[f"{asset_root}/bmp-2m_cannon01.cgf"] = shell
                if mode == "intact":
                    paired_sources[f"{asset_root}/bmp-2m_cannonbase.cgf"] = f"{asset_root}/bmp-2m_cannon.cgf"
                # No separate coax joint. Only option 03 uses this socket.
                # Its combined damaged CGF also embeds all 2024 support faces.
                if "coax" not in node_set and "bmp-2m_30mm_cannon03" not in {s.lower() for s in active_set}:
                    paired_sources[f"{asset_root}/bmp-2m_coax.cgf"] = shell
                if mode == "wreck":
                    paired_sources[f"{asset_root}/bmp-2m_cannonbase03_damaged.cgf"] = (
                        f"{asset_root}/bmp-2m_cannon03_damaged.cgf")
            if vtag == "XK3_Hull01" and mode == "intact":
                # Both CGFs have the same 1,704 faces and UVs. Only slot 1
                # receives the Tiger Claw pattern and survives the damage MTL.
                paired_sources[f"{asset_root}/xk3_smokecaps_turret.cgf"] = f"{asset_root}/xk3_turret_smoke.cgf"
            if vtag == "ZTZ-20_Hull01":
                # The loose copy has the same 1,376 UV triangles as the
                # animated CGF but an obsolete tilt on its file root.
                if mode == "intact":
                    paired_sources[f"{asset_root}/ztz-20_cannon02_missile07.cgf"] = f"{asset_root}/ztz-20_cannon02_launcher.cgf"
            if vtag == "ELKE_Hull01" and asset_root == "objects/vehicles/lt/elke":
                if mode == "wreck":
                    # Both right tracks have identical 33,620 faces. The
                    # left/right pair remains complete without this loose copy.
                    paired_sources[f"{asset_root}/tread_game_right_damaged.chr"] = f"{asset_root}/tread_right_damaged.chr"
                # The loose object floats away from its 2,328 matching UV
                # faces. The sleeve in the damaged CGF is already combined.
                peer = "elke_cannonbase_damaged.cgf" if mode == "wreck" else "cannonbase_skinned.chr"
                paired_sources[f"{asset_root}/elke_sight_gunner.cgf"] = f"{asset_root}/{peer}"
            if vtag == "FV510_Hull01" and asset_root == "objects/vehicles/afv/fv510":
                # Two versions of the same animated door. The 01 variant
                # includes the applique and is paired with the fitted kit.
                extra, peer = "door01_skinned", "door_skinned"
                if any(part.source_path == f"{asset_root}/fv510_era_applique01_hull.cgf" for part in parts):
                    extra, peer = peer, extra
                paired_sources[f"{asset_root}/{extra}.chr"] = f"{asset_root}/{peer}.chr"
            if vtag == "Challenger1_Hull01" and mode == "intact":
                # The dedicated substitution and the generic alternative
                # both occupy the same slot on the upgraded vehicle.
                paired_sources[f"{asset_root}/challenger1_applique01_children_hull.cgf"] = (
                    f"{asset_root}/challenger1-s7th02_applique01_hull.cgf")
            if vtag == "VCAC-Mephisto_Hull01" and asset_root == "objects/vehicles/td/mephisto":
                if all(any(p.source_path == f"{asset_root}/mephisto_missile{n:02d}_turret_mephisto.cgf"
                           and p.parent_node == f"missile{n:02d}" and p.visible for p in parts)
                       for n in range(1, 5)):
                    paired_sources[f"{asset_root}/mephisto_atgm_missile.cgf"] = (
                        f"{asset_root}/mephisto_missile01_turret_mephisto.cgf")
            if vtag == "Leopard2_Hull01" and asset_root == "objects/vehicles/mbt/leopard2":
                suffix = "_damaged.cgf" if mode == "wreck" else ".cgf"
                paired_sources[f"{asset_root}/leopard2_detachparts02_hull{suffix}"] = (
                    f"{asset_root}/leopard2_detachparts_hull{suffix}")
            if vtag == "NM-142_Hull01" and mode == "intact" and Path(intact_main_cga).name == "nm-142-atgm--nm-142-atgm.cga":
                # The CGA contains every triangle. Its 828 Gear faces use the
                # original Gear island, flattened onto Hull in the spare CGF.
                paired_sources[f"{asset_root}/nm-142-atgm_detachparts_hull.cgf"] = intact_main_cga
            if vtag == "M60A3-SLEP_Hull01" and Path(intact_main_cga).name == "m60a3--slep.cga":
                # The smaller sets are embedded in the corresponding larger
                # meshes on this variant. Keep the fallback if the peer is absent.
                paired_sources[f"{asset_root}/m60a3_detachparts02_hull.cgf"] = (
                    f"{asset_root}/m60a3_detachparts01_hull.cgf")
                paired_sources[f"{asset_root}/m60a3_detachparts_era_turret_m60a3-slep.cgf"] = (
                    f"{asset_root}/m60a3_detachparts_turret_m60a3-slep.cgf")
            if vtag == "Merkava-IIC_Hull01" and Path(intact_main_cga).name == "merkava-iib--merkava-iib.cga":
                # The IIB set fits its IIB caps. The IIC uses its own pair
                # on the front sockets. Keeping both leaves the IIB pieces
                # suspended at the sides of the turret.
                end = "_damaged.cgf" if mode == "wreck" else ".cgf"
                paired_sources[f"{asset_root}/merkava-iib_detachparts_hull{end}"] = (
                    f"{asset_root}/merkava-iic_detachparts_turret{end}")
            paired_sources = {p: q for p, q in paired_sources.items()
                              if p not in sub_dests and p not in sub_by_replace and p not in cdf_att_paths}
            if vtag == "Puma_Hull01":
                # The spare combines 11,480 faces from one node and 2,909
                # from the other, with a stale offset on the second section.
                # Keep the combined fallback if either real component is absent.
                end = "_damaged" if mode == "wreck" else ""
                primary = f"{asset_root}/puma_cannonbase{end}.cgf"
                other = f"{asset_root}/puma_cannon02{end}.cgf"
                spare = f"{asset_root}/puma_cannonbase02.cgf"
                if (any(p.visible and p.source_path == other for p in parts)
                        and spare not in sub_dests and spare not in cdf_att_paths):
                    paired_sources[spare] = primary
            if vtag == "Type99B_Hull01":
                # All 4,022 intact faces and all 2,521 wreck faces are in
                # the main CGA; the loose damaged version uses the Hull UVs.
                end = "_damaged" if mode == "wreck" else ""
                spare = f"{asset_root}/ztz99b_sideskirt_hull{end}.cgf"
                if (main_model_path == f"{asset_root}/ztz99b--ztz99b{end}.cga"
                        and spare not in sub_dests and spare not in cdf_att_paths):
                    paired_sources[spare] = main_model_path
            if vtag == "T-90M-Proryv_Hull01":
                # On this family each loose Inner is a full copy of the
                # intact outer mesh (matching UV corners and CGA parent).
                # A broken skin must not receive an intact overlay either.
                for part in parts:
                    path = part.source_path
                    if (re.fullmatch(r"t-90m_era(?:(?:1[3-9]|2[0-4])_hull|(?:2[3-9]|3\d|4[0-3])_turret)_inner\.cgf", Path(path).name)
                            and path not in sub_dests and path not in cdf_att_paths):
                        peer = path.removesuffix("_inner.cgf") + ("_broken.cgf" if mode == "wreck" else ".cgf")
                        if any(q.source_path == peer and q.parent_node == part.parent_node for q in parts):
                            paired_sources[path] = peer
        if vtag == "CRAB_Hull01" and mode != "armor":
            # The only loose set names CRAB_Turret_ATGM and sits in front
            # of the shorter CRAB turret with no contact.
            suffix = "_damaged" if mode == "wreck" else ""
            spare = f"{asset_root}/crab_turret_smokecaps.cgf"
            if spare not in sub_dests and spare not in cdf_att_paths:
                paired_sources[spare] = f"{asset_root}/crab_turret_crab{suffix}.cgf"
        if mode == "intact" and vtag == "M1-TTB_Hull01":
            # Both selectable templates contain exactly the same 244 UV
            # triangles. Keep the separate source on the wreck only.
            for stem in ("m1-ttb_cannon_xm360", "m1-ttb_cannon_xm360e1"):
                integrated = f"{asset_root}/{stem}.cgf"
                if any(sp.visible and sp.source_path == integrated for sp in parts):
                    paired_sources[f"{asset_root}/m1-ttb_coax.cgf"] = integrated
                    break
        if (mode == "intact" and vtag == "ASCOD-LT-105_Hull01"
                and asset_root == "objects/vehicles/lt/ascodlt-105"):
            # Only the stock pair is coincident. The CHR follows the source rig
            # and all 609 of its UV triangles also occur in the damaged CGF.
            rigid = f"{asset_root}/ascodlt-105_cannonbase.cgf"
            if rigid not in sub_dests and rigid not in cdf_att_paths:
                paired_sources[rigid] = f"{asset_root}/g_cannonbase_skinned.chr"
        if vtag == "Bulsae-6_Hull01" and mode != "armor":
            # All 20 faces match the CGA sight_commander internal proxy.
            paired_sources[f"{asset_root}/bulsae-6_sight_commander.cgf"] = main_model_path
            if mode == "intact":
                selected = {Path(p.source_path).name for p in parts if p.visible}
                if {"bulsae-6_cannon_atgm.cgf", "turret_cap.cgf", "cannon_skinned.chr",
                        *(f"cannon_door{n}.cgf" for n in range(1, 9))} <= selected:
                    # Combined static pose: 8,616 + 840 + 8 x 136 faces
                    # already present on the individual animated parents.
                    paired_sources[f"{asset_root}/bulsae-6_cannon.cgf"] = f"{asset_root}/bulsae-6_cannon_atgm.cgf"
                    paired_sources[f"{asset_root}/tread_g_left.chr"] = f"{asset_root}/cannon_skinned.chr"
            elif main_model_path == f"{asset_root}/bulsae-6--hull_damaged.cga":
                # The wreck has a baked folded cover and one dedicated
                # damaged assembly. The moving intact instances float above it.
                for name in ("bulsae-6_cannonbase.cgf", "bulsae-6_cannon_atgm.cgf",
                             "cannon_skinned.chr", "turret_cap.cgf",
                             *(f"cannon_door{n}.cgf" for n in range(1, 9)),
                             *(f"aft-10_missile{n:02}.cgf" for n in range(1, 9))):
                    paired_sources[f"{asset_root}/{name}"] = f"{asset_root}/bulsae-6_cannon_damaged.cgf"
                paired_sources[f"{asset_root}/tread_g_left.chr"] = main_model_path
        if (vtag == "T-64BV-2022-2023_Hull01" and mode in {"intact", "armor"}
                and asset_root == "objects/vehicles/mbt/t-64bv-2022-2023"):
            # Same UVs on 4,306 visible faces. Use the single render mesh;
            # only the combined physics source carries both extra groups.
            cover = f"{asset_root}/t-64bv-2022-2023_turret_armor.cgf"
            combined = f"{asset_root}/t-64bv-2022-2023_spacedstock01_turret.cgf"
            extra, keep = (combined, cover) if mode == "intact" else (cover, combined)
            if extra not in sub_dests and extra not in sub_by_replace and extra not in cdf_att_paths:
                paired_sources[extra] = keep
        if vtag == "BM-2T-Stalker_Hull01" and asset_root == "objects/vehicles/afv/stalker":
            # The CGA has one articulated chain (05/06/07), not a socket
            # for the older two-sided assembly. The damaged CGF is the
            # baked, single-chain variant (76 + 132 + 11,658 UV triangles).
            stem = f"{asset_root}/2t-stalker_"
            if mode == "wreck":
                pairs = [(f"missile{n:02d}", "cannonatgm_damaged") for n in (5, 6, 7)]
            else:
                pairs = [("cannonatgm", "missile07"), ("cannonbase02", "missile05")]
            # The 90-face loose graphic is an alternative to the 56-face
            # native cover on missile01. The CDF did not request this item.
            pairs.append(("atgm_missile01", "missile01"))
            for loose, retained in pairs:
                path = f"{stem}{loose}.cgf"
                if path not in sub_dests and path not in sub_by_replace and path not in cdf_att_paths:
                    paired_sources[path] = f"{stem}{retained}.cgf"
        if mode == "intact" and vtag == "T-80BVM_Hull01":
            paired_sources[f"{asset_root}/t-80bvm_cannon_coax.cgf"] = f"{asset_root}/t-80bvm_cannon_machinegun.cgf"
        if (vtag == "WPB-Anders_Hull01" and mode in {"intact", "wreck"}
                and asset_root == "objects/vehicles/lt/anders"):
            # The 184-face skinned pair is the combined version of the two
            # loose 92-face pieces. Only suppress the fallback duplicates.
            for stem in ("anders_aps_piston", "anders_aps_piston2"):
                loose = f"{asset_root}/{stem}.cgf"
                if loose not in sub_dests and loose not in cdf_att_paths:
                    paired_sources[loose] = f"{asset_root}/aps_skinned.chr"
        if vtag == "MMEV_Hull01" and mode in {"intact", "wreck"}:
            # 02 includes all six stock primitives AND a 1,312-face support.
            # The bare file leaves the independent cap mesh floating.
            suffix = "_damaged.cgf" if mode == "wreck" else ".cgf"
            spare = f"{asset_root}/m1128_detachparts_hull{suffix}"
            keep_path = f"{asset_root}/m1128_detachparts02_hull{suffix}"
            if spare not in sub_dests and spare not in cdf_att_paths and any(
                p.source_path == keep_path and p.visible and p.parent_node == "hull" for p in parts
            ):
                paired_sources[spare] = keep_path
            # An unbound MGS-specific pole can be inferred after all three
            # common CDF rods are correctly omitted from this damaged body.
            if mode == "wreck" and main_model_path == f"{asset_root}/m1128--strykermgs_damaged.cga":
                loose = f"{asset_root}/antenna_short.chr"
                if loose not in sub_dests and loose not in cdf_att_paths:
                    paired_sources[loose] = f"{asset_root}/m1128_turret_mmev_damaged.cgf"
        if m8_120 and mode in {"intact", "wreck"}:
            # The lower lamp file also contains two 512-face smoke pods.
            # Both pierce the 03 hull. The raised fittings supply the lamps
            # and the selected turret already carries the matching pods.
            lower = f"{asset_root}/m8_detachparts_hull{m8_suffix}"
            upper = f"{asset_root}/m8_detachparts_applique03_hull.cgf"
            shell = f"{asset_root}/m8_applique03_hull{m8_suffix}"
            caps = f"{asset_root}/m8_smokecaps_turret03.cgf"
            m8_mounts = {(s.source_path, s.parent_node) for s in parts if s.visible}
            if (lower not in sub_dests and lower not in sub_by_replace and lower not in cdf_att_paths
                    and not any(s.explicit_placement for s in parts if s.source_path == lower)
                    and {(lower, "hull"), (upper, "hull_armor_spaced_stock01"),
                         (shell, "hull_armor_spaced_stock01"), (caps, "smoke_caps03")} <= m8_mounts
                    and _matches_source_crcs(self.pak_repo, (
                        (lower, 0x07408df2 if mode == "wreck" else 0x52ad7174),
                        (shell, 0xeef43ff3 if mode == "wreck" else 0xaa967fe1),
                        (upper, 0x51c17ea2), (caps, 0x5904a5b3)))):
                paired_sources[lower] = upper
        if m8_120 and not m8_outer_fit:
            # All 3,076 triangles (2,974 damaged) and all three physical
            # surfaces of the 04 file also exist in the 02 file.
            suffix = "_damaged.cgf" if mode == "wreck" else ".cgf"
            extra = f"{asset_root}/m8_applique04_turret{suffix}"
            base = f"{asset_root}/m8_applique02_turret{suffix}"
            if extra not in sub_dests and extra not in cdf_att_paths:
                for part in parts:
                    if part.source_path == extra and any(
                        other.source_path == base and other.visible
                        and part.parent_node == other.parent_node
                        and part.transform_matrix == other.transform_matrix for other in parts
                    ):
                        paired_sources[extra] = base
        if vtag == "M60A3_Hull01" and Path(intact_main_cga).name == "m60a3--m60a3.cga":
            paired_sources[f"{asset_root}/m60a3_detachparts02_hull.cgf"] = f"{asset_root}/m60a3_detachparts01_hull.cgf"
            paired_sources[f"{asset_root}/m60a1_detachparts_era_turret_m60a1.cgf"] = f"{asset_root}/m60a3_detachparts_turret_m60a3.cgf"
        if vtag == "IT-1_Hull01" and intact_main_cga.endswith("/t-62--it-1.cga"):
            paired_sources[f"{asset_root}/cannonbase_t-62_u-5ts_skinned.chr"] = main_model_path
        if (mode == "intact" and vtag == "Seongun-915_Hull01" and eff_skin_tag == "__default__"
                and main_model_path == "objects/vehicles/mbt/seongun-915/seongun-915--seongun-915.cga"):
            # The unnamed 12-face shell incorrectly receives the Glass atlas.
            # Eleven faces intersect the textured CHR. Keep the standard
            # physics plan and the separate BP5 appearance rule intact.
            shell = f"{asset_root}/seongun-915_nodest_cannonbase.cgf"
            cover = f"{asset_root}/cannonbase_skinned.chr"
            if (shell not in cdf_att_paths and shell not in sub_dests
                    and any(p.source_path == shell for p in parts)
                    and any(p.source_path == cover and p.visible and p.parent_node == "root" for p in parts)
                    and self._get_cry_meta(shell).get("materials") == ["default"]
                    and _matches_source_crcs(self.pak_repo, (
                        (main_model_path, 0x421b9b15), (shell, 0xc6ca95ed), (cover, 0x7e45bc28)))):
                for part in parts[:]:
                    if (part.source_path == shell and part.parent_node == "cannonbase_nodest"
                            and not part.explicit_placement and not part.material_hint
                            and part.transform_matrix is None):
                        parts.remove(part)
                        _exclude(shell, "Unassigned NoDest box intersects the selected skinned cover")
        if (mode == "wreck" and vtag == "T-90_Hull01"
                and main_model_path == "objects/vehicles/mbt/t-90/t-90--t-90_damaged.cga"):
            # The damaged side panel has lost the support at 05. Its five
            # neighbours (including 08 on the opposite side) still meet the hull.
            loose = f"{asset_root}/t-90_era05_hull_damaged.cgf"
            if (loose not in cdf_att_paths and loose not in sub_dests
                    and effective_cdf == base_cdf and not damaged_cdf_active
                    and "hull_armor_era05" not in self._get_cry_meta(main_model_path).get("node_set", ())
                    and _matches_source_crcs(self.pak_repo, (
                        (main_model_path, 0x76991fc4), (loose, 0xbc1241b3),
                        (intact_main_cga, 0x7f7f3877)))):
                for part in parts[:]:
                    if (part.source_path == loose and part.parent_node == "hull_armor_era05"
                            and not part.explicit_placement and part.transform_matrix is None):
                        parts.remove(part)
                        _exclude(loose, "Unattached panel over an opening in the damaged side skirt")
        # These placeholder meshes duplicate authored render geometry after
        # applying the actual source frames (gray28 source/triangle checks).
        # Gate on the selected counterpart: a shared socket or placeholder
        # material alone is not enough to remove a real attachment.
        if mode != "wreck":
            source_duplicates = {
                "objects/vehicles/afv/bmp-2m/bmp-2m_aps_turret.cgf":
                    "objects/vehicles/afv/bmp-2m/bmp-2m_smokecaps_turret.cgf",
                "objects/vehicles/td/bulsae-6/bulsae-6_cannonbase.cgf":
                    "objects/vehicles/td/bulsae-6/cannon_skinned.chr",
                "objects/vehicles/mbt/bmt-72-140/bmt-72-140--lattice.cgf":
                    "objects/vehicles/mbt/bmt-72-140/bmt-72-140--hull.cga",
            }
            source_duplicates.update(paired_sources)
            if mode == "intact":
                if vtag == "K21-XC-8_Hull01":
                    # The three low-poly covers use grid UVs with the Hull atlas.
                    # The CGA already carries both complete sides and their skin
                    # UVs. Keep explicit geometry substitutions independent.
                    for n in ("01", "02", "03"):
                        cover = f"objects/vehicles/lt/k21-xc8/k21-xc8_sideskirt{n}_hull.cgf"
                        if cover not in sub_by_replace and cover not in sub_dests and cover not in cdf_att_paths:
                            source_duplicates[cover] = "objects/vehicles/lt/k21-xc8/k21-xc8--hull.cga"
                if vtag == "KF51-Panther_Hull01":
                    # Both files contain the same 1,676 faces. Only the
                    # node-bound CGF selects the non-overlapping turret atlas.
                    spare = "objects/vehicles/mbt/kf51-panther/launcher.chr"
                    if spare not in sub_dests and spare not in cdf_att_paths:
                        source_duplicates[spare] = "objects/vehicles/mbt/kf51-panther/kf51-panther_cannon02.cgf"
                source_duplicates.update({
                    # The turret includes all 890 cage triangles with the
                    # same UVs, including the Frost variant's correct ID map.
                    "objects/vehicles/mbt/oplot/bm-oplot_cage01_turret_bm-oplot.cgf":
                        "objects/vehicles/mbt/oplot/bm-oplot_turret_bm-oplot.cgf",
                    "objects/vehicles/mbt/leopard2-140/g_applique_turret_leopard2a7-140.cgf":
                        "objects/vehicles/mbt/leopard2-140/leopard2a7_applique01_turret_leopard2a7-140.cgf",
                    "objects/vehicles/afv/kf41/kf41_cannonbase.cgf":
                        "objects/vehicles/afv/kf41/kf41_cannon.cgf",
                    # Both KF41 base files are subsets including UVs, even though
                    # the second one also carries a stale child translation.
                    "objects/vehicles/afv/kf41/kf41_cannonbase02.cgf":
                        "objects/vehicles/afv/kf41/kf41_cannon02.cgf",
                    "objects/vehicles/mbt/leclerc/cannon_120mm_skinned.chr":
                        "objects/vehicles/mbt/leclerc/cannon_wraith_skinned.chr",
                    "objects/vehicles/mbt/merkava-iv/merkava4m_applique01_hull.cgf":
                        "objects/vehicles/mbt/merkava-iv/merkava4m_applique01-bp8_hull.cgf",
                })
            if jaguar_rig and mode == "intact":
                # The spare Y-aligned mesh has no third socket. The two
                # Z-aligned meshes match the rotated 11/12 terminal frames.
                source_duplicates["objects/vehicles/afv/ebrc-jaguar/jaguar_atgm_jaguar.cgf"] = (
                    "objects/vehicles/afv/ebrc-jaguar/jaguar_missile.cgf")
            selected_sources = {sp.source_path for sp in parts if sp.visible}
            if mode == "intact" and vtag == "KornetEM_Hull01":
                # Both short variants are subsets of the complete mesh
                # (5,778 shared faces per side). Guard each side separately.
                for suffix in ("", "02"):
                    if any(sp.parent_node == "cannon" + suffix and sp.visible
                           and sp.source_path.endswith("/kornet-em_cannon.cgf") for sp in parts):
                        source_duplicates[f"objects/vehicles/afv/kornet-em/kornet-em_cannonbase{suffix}.cgf"] = (
                            "objects/vehicles/afv/kornet-em/kornet-em_cannon.cgf")
            # These straight poles coincide with common CDF antennas. In
            # Desert Rat the CDF moves the pair, but filename inference still
            # puts both spare meshes at the original vehicle's first socket.
            # Never discard a declared instance, or the curved K21 geometry.
            if samurai_cdf:
                source_duplicates[f"{asset_root}/challenger2b-140_detachparts_hull.cgf"] = (
                    f"{asset_root}/challenger2_s6th_detachparts_hull.cgf")
            loose_antennas: set[str] = set()
            # Faugh a Ballagh switches to a CDF in a sibling directory.
            antenna_dir = (effective_cdf or "").rpartition("/")[0]
            if mode == "intact" and antenna_dir in {
                "objects/vehicles/mbt/challenger2b-140",
                "objects/vehicles/td/amx-10p-pac90",
                "objects/vehicles/td/m1134",
            }:
                common_file = "antenna01.chr" if antenna_dir.endswith("/m1134") else "antenna_short.chr"
                cdf_sockets = {
                    sp.parent_node.lower() for sp in parts
                    if sp.visible and sp.transform_matrix is not None
                    and sp.source_path == f"objects/vehicles/vehicles_common/{common_file}"
                }
                if antenna_dir.endswith("/challenger2b-140"):
                    if ("antenna01" in cdf_sockets or samurai_cdf) and len(cdf_sockets) >= 2:
                        loose_antennas.update((f"{antenna_dir}/g_antenna03.cgf",
                                               f"{antenna_dir}/antenna03_skinned.chr"))
                else:
                    for socket in cdf_sockets & {"antenna01", "antenna02", "antenna03"}:
                        loose_antennas.add(f"{antenna_dir}/g_{socket}.cgf")
                loose_antennas.difference_update(cdf_att_paths, sub_dests)
            retained_parts = []
            ww2_overlay = "objects/vehicles/mbt/t-80b/t-80b_ww2_turret.cgf"
            ww2_bound = t80bv_family and any(
                q.visible and q.part_id.lower() == "noeffect01" and q.source_path == ww2_overlay
                for q in parts)
            titan_windows = (
                mode == "intact" and vtag == "KornetEM_Hull01"
                and any(q.visible and q.part_id.lower() == "noeffect09"
                        and q.source_path == "objects/vehicles/afv/kornet-em/kornet-em_detachparts02_hull.cgf"
                        for q in parts)
            )
            ax_hidden: dict[str, str] = {}
            if (mode == "intact" and vtag == "Leopard2A7-140_Hull01"
                    and "Leopard2A7_140_Applique" in upgrade_spaced_roles):
                # AX uses the complete sideskirt_2 assembly, including lights.
                # The inferred sideskirt_1 variant intersects it across the
                # entire body. The CGA's actual lattice is independent.
                ax_visible = {q.source_path for q in parts if q.visible}
                if f"{asset_root}/leopard2a7_applique01_hull.cgf" in ax_visible:
                    ax_hidden[f"{asset_root}/leopard2a7_detachparts_hull.cgf"] = (
                        "Alternate base panel superseded by the selected AX Applique hull")
                # These two single-slot shells have default material names,
                # extreme planar UVs and intersect the visible assembly.
                # Don't infer a Glass_emissive surface from slot zero.
                if f"{asset_root}/leopard2a7_applique01_turret_leopard2a7-140.cgf" in ax_visible:
                    # The upper assembly already includes the hatch lids and
                    # window surrounds (12,700 of 12,999 roof corners coincide
                    # to 1 mm). Keep the structural turret_2 mesh beneath it.
                    ax_hidden[f"{asset_root}/leopard2a7_detachparts_turret_leopard2a7-140.cgf"] = (
                        "Alternate aplique_1 exterior overlaps the active AX aplique_2 assembly")
                    for filename, placeholder in (
                        ("leopard2a7_spacedstock01_turret_leopard2a7-140.cgf", "14 - Default"),
                        ("leopard2a7_spacedstock02_turret_leopard2a7-120.cgf", "15 - Default"),
                    ):
                        path = f"{asset_root}/{filename}"
                        if path in ax_visible and self._get_cry_meta(path).get("materials") == [placeholder]:
                            ax_hidden[path] = "AX overlapping placeholder shell without a visible material"
                if ("Leopard2A7-140_130mm_Cannon01" in active_cannon_parts and {
                        f"{asset_root}/leopard2a7_cannon_rm130.cgf",
                        f"{asset_root}/leopard2a7_misc01_cannonbase_leopard2a7-140_rm130.cgf",
                        f"{asset_root}/leopard2a7_applique01_cannonbase_leopard2a7-140_140.cgf",
                }.issubset(ax_visible)):
                    ax_hidden[f"{asset_root}/leopard2a7_cannonbase_leopard2a7-120_l55.cgf"] = (
                        "Sibling L55 cover intersects the selected AX RM130 and Applique parts")
            for sp in parts:
                if (sp.source_path in ax_hidden and not sp.explicit_placement and not sp.notes
                        and sp.source_path not in sub_dests and sp.source_path not in cdf_att_paths):
                    _exclude(sp.source_path, ax_hidden[sp.source_path])
                    continue
                # Titan's explicit louvres include the front trim. The optional
                # 01 set would poke through them. Rear ports belong to the CGA.
                if (titan_windows and not sp.explicit_placement and not sp.notes
                        and sp.source_path == "objects/vehicles/afv/kornet-em/kornet-em_detachparts01_hull.cgf"):
                    _exclude(sp.source_path, "Titan NoEffect09 replaces the inferred front window set")
                    continue
                if (ww2_bound and sp.source_path == ww2_overlay and sp.part_id == "t-80b_ww2_turret"
                        and sp.transform_matrix is None):
                    # The same forty faces have already been attached by name.
                    continue
                if (sp.source_path in loose_antennas and sp.transform_matrix is None
                        and not sp.explicit_placement and not sp.notes):
                    _exclude(sp.source_path, "Inferred spare antenna, complete CDF assembly already present")
                    continue
                counterpart = source_duplicates.get(sp.source_path)
                if counterpart and counterpart in selected_sources:
                    reason = ("Alternate mesh without another CGA socket, using"
                              if sp.source_path.endswith("/jaguar_atgm_jaguar.cgf")
                              else "Source render duplicate of")
                    _exclude(sp.source_path, f"{reason} {Path(counterpart).name}")
                else:
                    retained_parts.append(sp)
            parts[:] = retained_parts

        if mode == "wreck":
            # Stock fallback CGFs can be complete placeholders or copies of
            # the selected damaged stream. Leave explicit replacements alone.
            duplicates = paired_sources.copy()
            # Wreck meshes with the complete surviving surface already
            # embedded. The sibling must be selected and no substitution or
            # active CDF may explicitly request the separate source.
            if vtag == "BMD-1P_Hull01":
                duplicates[f"{asset_root}/bmd-1_cannon_atgm_damaged.cgf"] = f"{asset_root}/bmd-1p_cannon_atgm_damaged.cgf"
                duplicates[f"{asset_root}/bmd-1_atgm_missile.cgf"] = f"{asset_root}/bmd-1p_cannon_atgm_damaged.cgf"
            if vtag == "WZ-501_Hull01":
                duplicates[f"{asset_root}/wz-501_atgm_missile.cgf"] = f"{asset_root}/wz-501_cannonbase_damaged.cgf"
                duplicates[f"{asset_root}/wz-501_cannon_atgm.cgf"] = f"{asset_root}/wz-501_cannonbase_damaged.cgf"
            merged_wreck_parts = {
                "T-80U_Hull01": (
                    ("t-80u_cannon02", "t-80u_turret_damaged.cgf"),),
                "TAM2-IP_Hull01": (
                    ("tam-2cip_turret02_tam-2cip", "tam-2cip_turret_tam-2cip_damaged.cgf"),
                    ("tam-2cip_cannon02", "tam-2cip_turret_tam-2cip_damaged.cgf")),
                "Type16-MCV_Hull01": (
                    ("type-16_cage01_turret_damaged", "type-16_turret_type-16_damaged.cgf"),),
                "Type89_Hull01": (
                    ("type89_spacedstock01_hull", "type89--type89_damaged.cga"),),
                "Type96A_Hull01": (
                    ("type96_detachparts_hull", "type96--type96_damaged.cga"),),
                "ZBD-04A_Hull01": (
                    ("zbd-04a_sideskirt_hull", "zbd-04a--zbd-04a_damaged.cga"),),
                "C13-TUA_Hull01": (
                    ("c13-tua_hatch01", "c13-tua--c13-tua_damaged.cga"),),
                "M60A3-SLEP_Hull01": (
                    ("m60a3_detachparts_turret_m60a3-slep", "m60a3_turret_m60a3_slep_damaged.cgf"),
                    ("m60a3_detachparts01_turret_m60a3", "m60a3_turret_m60a3_slep_damaged.cgf")),
                "Object287_Hull01": (
                    ("object287_cannon_damaged", "object287_turret_damaged.cgf"),
                    ("missile02", "object287_cannonbase_damaged.cgf"),
                    ("missile03", "object287_cannonbase_damaged.cgf"),
                    ("missile04", "object287_cannonbase_damaged.cgf")),
                "Seongun-915_Hull01": (
                    ("seongun-915_cannon02_missile01", "seongun-915_cannon02_damaged.cgf"),),
                # All 8,264 chart triangles in the combined damaged piece
                # are also present in the main damaged CGF. Do not add the
                # independent articulated pieces from the intact reference.
                "FV721_Hull01": (
                    ("fv721-fox_cannon_milan_damaged", "fv721-fox_turret_fv721-fox_damaged.cgf"),
                    ("fv721-fox_cannon02_milan", "fv721-fox_turret_fv721-fox_damaged.cgf"),
                    ("fv721-fox_missile_milan", "fv721-fox_turret_fv721-fox_damaged.cgf")),
                "M2Bradley-AAWS-H_Hull01": (
                    ("bradley_spacedstock01_hull", "bradley--aaws-h_damaged.cga"),),
                "BTR-82A_Hull01": (
                    ("btr-82a_cannon02_basement", "btr-82a_cannon02_damaged.cgf"),),
                "Gepard_Hull01": (
                    ("gepard_smoke_launcher", "gepard_turret_damaged.cgf"),),
                "K21_Hull01": (
                    ("k21-s6_missile01", "k21-s6_cannon_atgm_damaged.cgf"),),
                "KTO-Rosomak-M1_Hull01": (
                    ("kto-rosomak-m1_cannon_mk-44_damaged", "kto-rosomak-m1_cannonbase_kto-rosomak-m1_mk-44_damaged.cgf"),
                    ("kto-rosomak-m1_cage01_hull_damaged", "kto-rosomak-m1_cage02_hull_damaged.cgf"),
                    ("kto-rosomak-m1_applique01_hull_m1_damaged", "kto-rosomak-m1_applique02_hull_m1_damaged.cgf")),
                "Leopard2A4Evo_Hull01": (
                    ("leopard2_detachparts02_hull_damaged", "leopard2a4evo_detachparts_hull_damaged.cgf"),),
                "Leopard2A4Revo_Hull01": (
                    ("leopard2_detachparts02_hull_damaged", "leopard2_detachparts_hull_damaged.cgf"),
                    ("leopard2a4revo_detachparts_cannon_leopard2a4revo_damaged",
                     "leopard2a4revo_detachparts_cannonbase_leopard2a4revo_damaged.cgf")),
                "M1128Stryker_Hull01": (
                    ("m1128_detachparts_hull_damaged", "m1128_detachparts02_hull_damaged.cgf"),),
            }
            for extra, integrated in merged_wreck_parts.get(vtag, ()):
                duplicates[f"{asset_root}/{extra}.cgf"] = f"{asset_root}/{integrated}"
            # The damaged export contains these sleeves/doors in their final
            # pose. Compare with the actually selected parent, not its mere
            # presence on disk. Keep independent damaged CHRs and overrides.
            integrated_skins = {
                "Type16-MCV_Hull01": ("cannon_skinned", "type-16_cannon_l52_damaged.cgf"),
                "Type89_Hull01": ("door_skinned", "type89--type89_damaged.cga"),
                "Type90_Hull01": ("cannon_skinned", "type90_cannon_l44_damaged.cgf"),
                "ZBD-04A_Hull01": ("door_skinned", "zbd-04a--zbd-04a_damaged.cga"),
                "C13-TUA_Hull01": ("door_skinned", "c13-tua--c13-tua_damaged.cga"),
                "EE-18-Sucuri-II_Hull01": ("cannon_skinned", "sucuri_cannon_damaged.cgf"),
                "LAV-600_Hull01": ("cannon_l7a3_skinned", "lav-600_cannon_l7a3_damaged.cgf"),
                "Merkava-IIC_Hull01": ("cannon_m68_skinned", "merkava-iib_cannonbase_merkava-iib_m68_damaged.cgf"),
                "EE-T1-Osorio_Hull01": ("cannon_skinned", "ee-t1-osorio_cannon_damaged.cgf"),
                "Seongun-915_Hull01": ("cannonbase_skinned", "seongun-915_cannon_damaged.cgf"),
            }
            if vtag in integrated_skins:
                loose, integrated = integrated_skins[vtag]
                duplicates[f"{asset_root}/{loose}.chr"] = f"{asset_root}/{integrated}"
            # Specific bind-pose panels from the intact reference CDF, not
            # replacement meshes from a damaged CDF. The static CGA already
            # has the deformed vehicle sides. TAM retains the two other panels.
            embedded_panels = {
                ("Type89_Hull01", "type89--type89_damaged.cga"): tuple(
                    (f"hull_sideskirt{j:02d}", f"sideskirt{j:02d}.chr", None) for j in range(1, 5)),
                ("TAM2-IP_Hull01", "tam-2cip--tam-2cip_damaged.cga"): tuple(
                    (f"hull_sideskirt{j:02d}", f"tam-2cip_sideskirt{j:02d}_hull.cgf",
                     "tam-2cip_detachparts_hull_damaged.cgf") for j in (1, 4)),
                ("Seongun-915_Hull01", "seongun-915--seongun-915_damaged.cga"): (
                    ("physparts_hull", "physparts_hull_skinned.chr", None),),
            }.get((vtag, Path(main_model_path).name), ())
            panel_mounts = set()
            if embedded_panels and not damaged_cdf_active and effective_cdf == base_cdf:
                damaged_nodes = self._get_cry_meta(main_model_path).get("node_set", ())
                for instance, file_name, owner in embedded_panels:
                    mount = "hull_sideskirt01" if instance == "physparts_hull" else instance
                    if mount not in damaged_nodes:
                        src = f"{asset_root}/{file_name}"
                        panel_mounts.add((instance, src, mount))
                        duplicates[src] = f"{asset_root}/{owner}" if owner else main_model_path
            # Independent intact attachments left in mid-air by a missing
            # support on these damaged assemblies (triangle contact audit).
            lost_supports = {
                "M2Bradley_Hull01": (
                    ("m2bradley_cannonbase02", "m2bradley_turret_m2bradley_damaged.cgf"),
                    ("m2bradley_detachparts01_hull", "m2bradley--m2bradley_damaged.cga")),
                "CV90-Mk4_Hull01": (
                    ("cv90-mk4_sight_turret_mk4", "cv90-mk4_turret_mk4_damaged.cgf"),),
                "Pereh_Hull01": (
                    ("pereh_cannonbase", "pereh_turret_damaged.cgf"),
                    ("pereh_smokecaps", "pereh_turret_damaged.cgf")),
                "RDF-LT-Ares_Hull01": (
                    ("rdf-lt-ares_smokecaps", "rdf-lt-ares_turret_damaged.cgf"),),
                "T-64BV-2022-2023_Hull01": (
                    ("t-64bv-2022-2023_spacedstock01_turret", "t-64bv-2022-2023_turret_damaged.cgf"),),
                "BM-2T-Stalker_Hull01": (
                    ("2t-stalker_cannonbase02", "2t-stalker_turret_damaged.cgf"),),
            }
            lost_paths = set()
            if (vtag in {"T-62_Hull01", "Tiran6_Hull01"}
                    and main_model_path == "objects/vehicles/mbt/t-62/t-62--t-62_damaged.cga"
                    and _matches_source_crcs(self.pak_repo, (
                        (main_model_path, 0xdcd1b1ca),
                        (f"{asset_root}/t-62_detachparts02_turret.cgf", 0x6543c680),
                        (f"{asset_root}/t-62_turret_t-62_damaged.cgf", 0x6e087de4),
                        (f"{asset_root}/t-62_spaced_armor_damaged.mtl", 0xf5d9cd8d)))):
                # Slot 2 is NoDraw in this damaged table. The 72 remaining
                # glass triangles no longer touch a supporting shell.
                glass = f"{asset_root}/t-62_detachparts02_turret.cgf"
                duplicates[glass] = f"{asset_root}/t-62_turret_t-62_damaged.cgf"
                lost_paths.add(glass)
                panel_mounts.add(("detachparts02_turret", glass, "turret"))
                if (vtag == "Tiran6_Hull01"
                        and "antenna01" not in self._get_cry_meta(main_model_path).get("node_set", ())):
                    pole = "objects/vehicles/vehicles_common/antenna_short.chr"
                    duplicates[pole] = f"{asset_root}/tiran6_tiranprops_turret_damaged.cgf"
                    lost_paths.add(pole)
                    panel_mounts.add(("antenna01", pole, "antenna01"))
            if (vtag == "M1128Stryker_Hull01" and main_model_path == f"{asset_root}/m1128--strykermgs_damaged.cga"):
                # The shared CDF poles were removed. Do not infer a second
                # local CHR at the same unsupported position on this wreck.
                leftover = f"{asset_root}/antenna_short.chr"
                if leftover not in cdf_att_paths and leftover not in sub_dests:
                    duplicates[leftover] = f"{asset_root}/m1128_turret_strykermgs_damaged.cgf"
                    lost_paths.add(leftover)
            for extra, parent in lost_supports.get(vtag, ()):
                path = f"{asset_root}/{extra}.cgf"
                duplicates[path] = f"{asset_root}/{parent}"
                lost_paths.add(path)
            # The original pole has no base on the selected damaged turret.
            if (vtag == "ST1_Hull01"
                    and any(Path(p.source_path).name == "zbl-09_turret_st1_damaged.cgf" and p.visible for p in parts)):
                parts[:] = [p for p in parts if not (
                    p.part_id == "antenna01" and p.parent_node == "antenna01"
                    and p.source_path == "objects/vehicles/vehicles_common/antenna_short.chr"
                    and p.source_path not in sub_dests and not p.explicit_placement)]
            # The common removal pass below protects explicit CDF and module
            # bindings and rechecks that the replacement is still visible.
            duplicates.update(self._wreck_animated_overlay(vtag, main_model_path, parts))
            if vtag == "CV90120-Ghost_Hull01":
                # Damaged sibling is an isolated Box001 placeholder only
                # 3.6 mm wide, 545 mm from the nearest visible surface.
                duplicates[f"{asset_root}/cv90120_turret_machinegun_damaged.cgf"] = main_model_path
            if vtag in {"M8_Hull01", "M8-BTN_Hull01"}:
                # The damaged turret lost the upper mounting frame.
                for name in ("m8_turret_machinegun.cgf", "m8_turret_gun.cgf"):
                    duplicates[f"{asset_root}/{name}"] = f"{asset_root}/m8_turret_damaged.cgf"
            if (vtag == "ZBD-100_Hull01" and main_model_path == "objects/vehicles/afv/zbd-100/zbd-100--zbd-100_damaged.cga"):
                # The rear door is already open in the damaged body (845
                # surface triangles). The intact glass has no separate frame.
                duplicates[f"{asset_root}/door_skinned.chr"] = main_model_path
                selected = {p.source_path: p for p in parts if p.visible}
                files = sorted((*_ZBD_WRECK_FRAMES, "zbd-100_cannon02_damaged.cgf", "zbd-100_cannon03_damaged.cgf"))
                paths = [f"{asset_root}/{name}" for name in files]
                if all(p in selected and p not in sub_dests and p not in cdf_att_paths for p in paths):
                    signatures = "".join(hashlib.sha256(self.pak_repo.read_bytes(p)).hexdigest() for p in paths)
                    if hashlib.sha256(signatures.encode("ascii")).hexdigest() == _ZBD_WRECK_PAIR_HASH:
                        for name, frame in _ZBD_WRECK_FRAMES.items():
                            part = selected[f"{asset_root}/{name}"]
                            part.transform_matrix = list(frame)
                            part.explicit_placement = True
                            part.notes = "Static transform from paired intact/damaged UV island"
            if vtag == "K21-XC-8_Hull01" and main_model_path.endswith("/k21-xc8--hull_damaged.cga"):
                for num in ("01", "02", "03"):
                    duplicates[f"{asset_root}/k21-xc8_sideskirt{num}_hull.cgf"] = main_model_path
            elif vtag == "EBRC-Jaguar_Hull01" and jaguar_rig:
                duplicates[f"{asset_root}/jaguar_atgm_jaguar.cgf"] = f"{asset_root}/jaguar_missile.cgf"
            elif vtag == "KF51-Panther_Hull01":
                duplicates[f"{asset_root}/launcher.chr"] = f"{asset_root}/kf51-panther_cannon02_damaged.cgf"
            elif vtag == "KornetEM_Hull01":
                # The damaged assemblies already contain deformed copies of
                # both rigid bind meshes. Never overlay their straight versions.
                full = f"{asset_root}/kornet-em_cannon_damaged.cgf"
                for suffix in ("", "02"):
                    if any(sp.visible and sp.source_path == full and sp.parent_node == "cannon" + suffix
                           for sp in parts):
                        duplicates[f"{asset_root}/kornet-em_cannonbase{suffix}.cgf"] = full
                # NoEffect09 has an explicit DestroyedGeometry on Titan only.
                # Keep the regular damaged window set on the other appearances.
                titan = f"{asset_root}/kornet-em_detachparts02_hull_damaged.cgf"
                if titan in sub_dests:
                    duplicates[f"{asset_root}/kornet-em_detachparts01_hull_damaged.cgf"] = titan
                else:
                    duplicates[titan] = main_model_path
            if damaged_cdf_active and vtag == "EBRC-Jaguar_Hull01":
                # Both stock CHRs are entirely contained in the CDF suspension.
                for side in ("left", "right"):
                    duplicates[f"{asset_root}/suspension_{side}.chr"] = (
                        f"{asset_root}/jaguar_detach_suspension_damaged.cgf")
            embedded_lynx = None
            if damaged_cdf_active and vtag == "LynxSkyranger_Hull01":
                stage3 = f"{asset_root}/lynxskyranger_era01_hull_stage3.cgf"
                duplicates[f"{asset_root}/lynxskyranger_era01_hull.cgf"] = stage3
                # The wreck has no ERA01 socket. The damaged hull already
                # includes all 824 faces. Reapplying the intact CDF rotation
                # turns this panel across the hull and out through its side.
                if (main_model_path == f"{asset_root}/lynxskyranger--lynxskyranger_damaged.cga"
                        and "hull_armor_era01" not in self._get_cry_meta(main_model_path).get("node_set", ())
                        and _matches_source_crcs(self.pak_repo, (
                            (effective_cdf, 674994842), (main_model_path, 4189103634),
                            (stage3, 2801707231)))):
                    embedded_lynx = ("era01", stage3, "hull_armor_era01")
                    duplicates[stage3] = main_model_path
            if vtag == "KF41_Hull01":
                # These two stock files also occur on the wreck. The small
                # duplicate carries an additional obsolete child transform.
                duplicates[f"{asset_root}/kf41_cannonbase02.cgf"] = f"{asset_root}/kf41_cannon02.cgf"
            if vtag == "KNIFV-NLOS_Hull01":
                # The damaged CGF holds the complete 720-face static state.
                # The stock animated bind pose repeats the same UVs at a
                # different height. Its damaged CHR is a ten-face stub.
                for name in ("aps_skinned.chr", "aps_skinned_damaged.chr"):
                    duplicates[f"{asset_root}/{name}"] = f"{asset_root}/knifv-nlos_aps_damaged.cgf"
            if ((ch2_paired or vtag in {"Challenger2-140_Hull01", "Challenger2-SFII_Hull01"})
                    and any(p.part_id == "antenna01" and p.parent_node == "antenna01"
                            and p.source_path == "objects/vehicles/vehicles_common/antenna_short.chr"
                            for p in parts)):
                # The loose CGF and CHR both sit inside the same CDF pole.
                for stem in ("g_antenna03.cgf", "antenna03_skinned.chr"):
                    duplicates[f"{asset_root}/{stem}"] = "objects/vehicles/vehicles_common/antenna_short.chr"
            if vtag == "BMT-72-140_Hull01":
                path = f"{asset_root}/bmt-72-140_nodest_cannonbase.cgf"
                if self._get_cry_meta(path).get("materials") == ["qwe_default"]:
                    duplicates[path] = f"{asset_root}/cannonbase_skinned.chr"
            if vtag in {"KF51-Panther_Hull01", "Pantsir-S1_Hull01"}:
                for side in ("left", "right"):
                    duplicates[f"{asset_root}/suspension_{side}.chr"] = f"{asset_root}/suspension_{side}_damaged.chr"
            if vtag == "Object490_Hull01":
                # The four two-face damaged markers are below the model's
                # origin. Each has a complete, separate destroyed track.
                for side in ("left", "left2", "right", "right2"):
                    duplicates[f"{asset_root}/tread_{side}_damaged.chr"] = f"{asset_root}/tread_{side}_destroyed.chr"
            if vtag == "Leopard2A7-140_Hull01" and "Leopard2A7_140_Applique" in upgrade_spaced_roles:
                outer = f"{asset_root}/leopard2a7_applique01_turret_leopard2a7-140_damaged.cgf"
                duplicates[f"{asset_root}/g_applique_turret_leopard2a7-140.cgf"] = outer
                for stem_ax, placeholder in (
                    ("leopard2a7_spacedstock01_turret_leopard2a7-140", "14 - Default"),
                    ("leopard2a7_spacedstock02_turret_leopard2a7-120", "15 - Default"),
                ):
                    path = f"{asset_root}/{stem_ax}.cgf"
                    if self._get_cry_meta(path).get("materials") == [placeholder]:
                        duplicates[path] = outer
            # These damaged meshes have the corresponding independent piece
            # baked into them. The UV triangle sets survive even when the
            # damaged vertices move. Only use an actually selected substitute.
            if vtag == "AMPV-30-Reaper-LV_Hull01":
                duplicates[f"{asset_root}/door_skinned.chr"] = f"{asset_root}/ampv-30-lv--ampv-30-lv_damaged.cga"
                for name in ("cannonbase_skinned.chr", "ampv-30_lv_cannonbase.cgf"):
                    duplicates[f"{asset_root}/{name}"] = f"{asset_root}/ampv-30_lv_cannon_damaged.cgf"
            elif vtag == "Puma_Hull01":
                # hull_damaged already contains the open rear ramp. The
                # independent intact CHR closes the aperture a second time.
                duplicates[f"{asset_root}/door_skinned.chr"] = f"{asset_root}/puma--puma_damaged.cga"
            elif vtag == "RST-V-Shadow_Hull01":
                duplicates[f"{asset_root}/shadow_cannon_jav.cgf"] = f"{asset_root}/shadow_turret_jav_damaged.cgf"
            elif vtag == "Type10_Hull01":
                duplicates[f"{asset_root}/cannon_skinned.chr"] = f"{asset_root}/type10_cannon_l44_damaged.cgf"
            elif vtag == "Type100-CSV_Hull01":
                for name in ("type100-csv_turretsight.cgf", "type100-csv_aps_turret_damaged.cgf", "radar_skinned.chr"):
                    duplicates[f"{asset_root}/{name}"] = f"{asset_root}/type100-csv_turret_damaged.cgf"
            elif vtag == "Type625E_Hull01":
                # 8,384 + 1,323 + 3,342 UV triangles are already merged.
                # The loose damaged CGF is the 1,130-face Jaguar spare.
                for name in ("type625e_cannon02.cgf", "type625e_cannon_damaged.cgf"):
                    duplicates[f"{asset_root}/{name}"] = f"{asset_root}/type625e_cannonbase_damaged.cgf"
                duplicates[f"{asset_root}/type625e_turretsight.cgf"] = f"{asset_root}/type625e_turret_damaged.cgf"
            elif vtag in {"Type99A_Hull01", "Type99A2_Hull01", "Type99A2-BTN_Hull01", "Type99A2-140_Hull01"}:
                # The damaged 4,116-face mesh already contains the rigid
                # sight (624) and the complete flexible cover (3,492).
                for cover in ("cannonbase_skinned.chr", "cannonbase_140-atacs_skinned.chr"):
                    duplicates[f"{asset_root}/{cover}"] = f"{asset_root}/type99a_cannonbase_damaged.cgf"
                if vtag != "Type99A_Hull01":
                    duplicates[f"{asset_root}/type99a_aps_turret_broken.cgf"] = f"{asset_root}/type99a_turret_damaged.cgf"
            elif vtag == "Type99B_Hull01":
                duplicates[f"{asset_root}/ztz99b_cannon02.cgf"] = f"{asset_root}/ztz99b_turret_damaged.cgf"
            elif vtag == "VN20_Hull01":
                # Only the damaged variant spells "02" as "_02". Its 734
                # triangles match the upgrade UV/index streams. The first
                # detail may arrive through the late damaged substitution.
                if ("VN20_Turret01" in active_role_fields.get("TurretPart", ())
                        and "VN20_100mm_Cannon01" in active_role_fields.get("CannonPart", ())):
                    duplicates[f"{asset_root}/vn20_cannon_02_damaged.cgf"] = f"{asset_root}/vn20_cannon_damaged.cgf"
                # The stock CDF still has a door binding. Only the damaged
                # body contains its complete 623-face copy, including glass.
                duplicates[f"{asset_root}/door_skinned.chr"] = f"{asset_root}/vn20--vn20_damaged.cga"
                # Both stock and upgrade damaged supports contain only
                # $physics_proxy nodes. Never leave the intact trim floating.
                for side, base in (("", "01"), ("_left_02", "02"), ("_right_02", "02")):
                    support = f"{asset_root}/vn20_launcher_{base}_damaged.cgf"
                    if not self._get_cry_meta(support).get("has_render_mesh"):
                        duplicates[f"{asset_root}/vn20_launchercaps{side}.cgf"] = support
            elif vtag == "XK3_Hull01":
                duplicates[f"{asset_root}/aps_skinned.chr"] = f"{asset_root}/xk3_aps_turret_damaged.cgf"
                duplicates[f"{asset_root}/aps_skinned_damaged.chr"] = f"{asset_root}/xk3_aps_turret_damaged.cgf"
            elif vtag == "ZTZ-100_Hull01":
                # The damaged parent includes the entire 4,452-face island
                # in its deformed pose. The intact rigid file creates a
                # second, displaced instance. Keep the parent and its UVs.
                duplicates[f"{asset_root}/ztz-100_cannon02.cgf"] = f"{asset_root}/ztz-100_turret_damaged.cgf"
            elif vtag == "ZTZ-20_Hull01":
                # All detachable child assemblies are embedded in the damaged
                # turret, with all corresponding UV triangles and vertices.
                body = f"{asset_root}/ztz-20_turret_damaged.cgf"
                for j in (1, 2, 3, 4, 5, 6, 8):
                    stem = "ztz-20_cannon02" if j >= 5 else "ztz-20"
                    duplicates[f"{asset_root}/{stem}_missile{j:02d}_damaged.cgf"] = body
                duplicates[f"{asset_root}/ztz-20_cannon02_launcher_damaged.cgf"] = body
                duplicates[f"{asset_root}/ztz-20_cannon02_missile07.cgf"] = body
            elif vtag == "BMP-2M_Hull01":
                # The damaged surface no longer carries the intact sockets.
                for name in ("bmp-2m_smokecaps_turret.cgf", "bmp-2m_aps_turret.cgf"):
                    duplicates[f"{asset_root}/{name}"] = f"{asset_root}/bmp-2m_turret_damaged.cgf"
            # The original caps still have renderable material slots after
            # damage. Only these damaged parents lose every matching surface.
            unsupported_caps = {
                "Kampfpanzer70_Hull01": ("mbt-70-german_smokecaps_turret.cgf", "mbt-70-german_turret_mbt-70-german_damaged.cgf"),
                "KornetEM_Hull01": ("kornet-em_smokecaps_hull.cgf", "kornet-em--kornet_damaged.cga"),
                "Leclerc-Termi_Hull01": ("leclerc_smokecaps_turret_t4-140.cgf", "leclerc_turret_t4-140_damaged.cgf"),
            }.get(vtag)
            unsupported_path = None
            if unsupported_caps:
                overlay, parent = unsupported_caps
                unsupported_path = f"{asset_root}/{overlay}"
                duplicates[unsupported_path] = f"{asset_root}/{parent}"
            if duplicates:
                present = {spec.source_path for spec in parts if spec.visible}
                keep = []
                for spec in parts:
                    path = spec.source_path
                    merged_door = (vtag == "VN20_Hull01" and spec.part_id == "door_socket"
                                   and path == "objects/vehicles/td/vn20/door_skinned.chr"
                                   and main_model_path == f"{asset_root}/vn20--vn20_damaged.cga")
                    embedded_panel = (not spec.explicit_placement and
                                      (spec.part_id, path, spec.parent_node) in panel_mounts)
                    lynx_panel = (spec.part_id, path, spec.parent_node) == embedded_lynx
                    if (duplicates.get(path) in present and path not in sub_by_replace
                            and path not in sub_dests and (path not in cdf_att_paths or merged_door
                                                          or embedded_panel or lynx_panel)):
                        reason = ("Detached intact attachment on" if path in lost_paths or path == unsupported_path
                                  else "Redundant wreck overlay on")
                        _exclude(path, f"{reason} {Path(duplicates[path]).name}")
                    else:
                        keep.append(spec)
                parts[:] = keep

        if (mode == "intact" and vtag == "Bulsae-6_Hull01"
                and f"{asset_root}/bulsae-6_cannon.cgf" in paired_sources
                and any(p.parent_node == "cannon_skinned" and p.visible for p in parts)):
            # Keep the hangar CHR in the source plan only. The CGA already
            # carries turret_casing_battle and the articulated CGFs supply
            # the deployed geometry for the preview and Blender.
            for part in parts:
                if part.source_path == f"{asset_root}/cannon_skinned.chr":
                    part.visible = False
                    part.notes += " | Alternate hangar pose, hidden in deployed layout"

        # Devastator has two *effect-only* meshes. Their source GeometryBeam
        # requires scene depth, vertex fading and view direction. Rendering the
        # long cones as ordinary GLB surfaces also breaks camera framing.
        # Keep the source references in the plan. Both scene builders skip them.
        if (mode == "intact" and vtag == "Object490_Hull01"
                and eff_skin_tag == "Object490_BattlePass03-Rare_Skin_Bundle"):
            for part in parts:
                if part.source_path in {
                    "objects/vehicles/mbt/object490/object490_hull_battlepass03_rare_light.cgf",
                    "objects/vehicles/mbt/object490/object490_turret_battlepass03_rare_light.cgf",
                }:
                    part.visible = False
                    part.notes += " | GeometryBeam FX only, hidden in static views"

        flag_designs: dict[str, str] = {}
        flag_config = (nr_veh.get("skin_customizations") or {}).get(eff_skin_tag) or {}
        # Use the actual slots for dispatch. The exact rig, design and skin
        # checks live together in _static_skin_flags, with no second vehicle list.
        if mode == "intact" and any(flag_config.get(k) not in (None, "", "_ClearDecal")
                                    for k in ("flag1", "flag2")):
            flags, flag_designs, replace_poles = self._static_skin_flags(
                vtag, eff_skin_tag, main_model_path, flag_config, parts)
            if flags and flag_designs and not any(p.source_path in excluded_set for p in flags):
                if replace_poles:
                    parts[:] = [p for p in parts if p.part_id.lower() not in replace_poles]
                for flag in flags:
                    _add_part(flag)
                cosmetic_override = dict(cosmetic_override or {}, static_flag_diffuse=next(iter(flag_designs.values())))
                if len(set(flag_designs.values())) > 1:
                    cosmetic_override["static_flag_instances"] = flag_designs
            else:
                flag_designs = {}

        # 10. Resolve only active .mtl files referenced by parts/CDF/substitutions; keep overridden base MTLs in palette_overrides only.
        for sub in substitutions:
            sub_mtl = (sub.get("material") or "").strip()
            if sub_mtl and sub_mtl not in material_hints:
                material_hints.append(sub_mtl)

        material_files: list[str] = []
        palette_overrides: dict[str, str] = {}
        resolved_material_hints: dict[str, str] = {}
        seen_mtls: set[str] = set()

        def _add_mtl(vp: str) -> None:
            norm = normalize_pak_path(vp)
            if norm and norm not in seen_mtls and self.pak_repo.exists(norm):
                seen_mtls.add(norm)
                material_files.append(norm)

        keep_broken_table = False
        if mode == "wreck" and asset_root == "objects/vehicles/mbt/object195":
            keep_broken_table = uses_object195_broken_palette(self.pak_repo, {
                part.source_path: {
                    Path(normalize_pak_path(m)).stem
                    for m in self._get_cry_meta(part.source_path).get("materials", [])
                } for part in parts
            })
        rough_rider = {}
        if (vtag == "M60A3-SLEP_Hull01" and mode == "intact"
                and eff_skin_tag == "M60A3-SLEP_PA2021_Skin_Bundle"):
            # PA2021 is its own five-slot prop material, not a second hull
            # skin. The cross-directory mesh also has a named skin table.
            rough_rider = {
                "m60a3_pa2021": f"{asset_root}/m60a3_pa2021.mtl",
                "m1a2_cannon_m256": "objects/vehicles/mbt/m1a2/materials/skin_m60a3-slep_pa2021/"
                                    "m1a2_cannon_m256_skin_m60a3-slep_pa2021.mtl",
            }
        # In the 0.600.1 CGA, material 1554 is used only by the internal
        # breech proxy. Retain its physics table without importing VRCC paint.
        breech_only = (
            vtag == "ZTZ-99B_Hull01"
            and main_model_path == "objects/vehicles/mbt/ztz-99b_2026/ztz-99b--ztz-99b.cga"
            and _matches_source_crcs(self.pak_repo, ((main_model_path, 3353480526),))
        )
        for hint in material_hints:
            if breech_only and mode == "intact" and Path(normalize_pak_path(hint)).stem == "centauro-2_hull":
                continue
            if rough_rider:
                token = Path(normalize_pak_path(hint)).stem
                target = rough_rider.get(token)
                if target and self.pak_repo.exists(target):
                    _add_mtl(target)
                    resolved_material_hints[normalize_pak_path(hint)] = target
                    if token == "m1a2_cannon_m256":
                        palette_overrides[f"objects/vehicles/mbt/m1a2/{token}.mtl"] = target
                    continue
            if hybrid_tables and Path(normalize_pak_path(hint)).stem in hybrid_tables:
                base, target = hybrid_tables[Path(normalize_pak_path(hint)).stem]
                _add_mtl(target)
                resolved_material_hints[normalize_pak_path(hint)] = target
                if base != target:
                    palette_overrides[base] = target
                continue
            if keep_broken_table and Path(normalize_pak_path(hint)).stem == "object195_spaced_armor":
                # Resolve before collecting texture dependencies, so the invalid
                # foreign slot cannot redirect unrelated mip or palette requests.
                original = asset_root + "/object195_spaced_armor.mtl"
                _add_mtl(original)
                resolved_material_hints[normalize_pak_path(hint)] = original
                continue
            if flag_designs and Path(normalize_pak_path(hint)).stem.lower() == "flags":
                # The CDF provides the full path. A global basename lookup
                # would otherwise load SU-152's unrelated Victory Day material.
                cloth_mtl = "objects/vehicles/vehicles_common/flags/flags.mtl"
                _add_mtl(cloth_mtl)
                resolved_material_hints[normalize_pak_path(hint)] = cloth_mtl
                continue
            overridden_bases, eff_m = self._resolve_mtl_for_key(
                hint, asset_root, veh_stem, skin_id, mode, all_mtls, skin_mtl_dir=skin_mtl_dir, variant_stem=variant_stem
            )
            if not eff_m:
                h_stem = Path(normalize_pak_path(hint)).stem.lower().strip()
                is_placeholder = (
                    not h_stem
                    or h_stem.startswith("material #")
                    or bool(re.match(r"^\d+\s*-", h_stem))
                    or h_stem in ("default", "qwe_default", "1_default")
                )
                if not is_placeholder:
                    alt_stems = [h_stem]
                    if "spaced_armor" in h_stem and "_spaced_armor" not in h_stem:
                        alt_stems.append(h_stem.replace("spaced_armor", "_spaced_armor"))
                    if h_stem.endswith("_decal"):
                        alt_stems.append(h_stem[:-6])
                    for ast in alt_stems:
                        local_hit = next(
                            (m for m in all_mtls if Path(m).stem.lower() == ast and "/skin_" not in m and not m.endswith("_damaged.mtl")),
                            None,
                        )
                        if local_hit:
                            eff_m = local_hit
                            break
                    if not eff_m:
                        global_mtls = self._get_global_vehicle_mtls_by_stem()
                        for ast in alt_stems:
                            if ast in global_mtls:
                                eff_m = global_mtls[ast]
                                break
            if eff_m:
                _add_mtl(eff_m)
                resolved_material_hints[normalize_pak_path(hint)] = eff_m
                for base_m in overridden_bases:
                    palette_overrides[base_m] = eff_m

        # Deduplicate stem collisions (e.g. Merkava-III merkava4_turret.mtl vs materials/merkava-ivm/base/merkava4_turret.mtl)
        by_stem_dedup: dict[str, list[str]] = {}
        for mf in material_files:
            by_stem_dedup.setdefault(Path(mf).stem.lower(), []).append(mf)
        if any(len(v) > 1 for v in by_stem_dedup.values()):
            drop_mtls: set[str] = set()
            for st_low, mlist in by_stem_dedup.items():
                if len(mlist) <= 1:
                    continue
                mlist_sorted = sorted(
                    mlist,
                    key=lambda m: (
                        0 if skin_mtl_dir and m.startswith(f"{skin_mtl_dir}/") else 1,
                        0 if f"/materials/{variant_stem}/base/" in m else 1,
                        0 if m.startswith(f"{asset_root}/") else 1,
                        0 if "/materials/" not in m else 1,
                        len(m),
                        m,
                    ),
                )
                winner = mlist_sorted[0]
                for loser in mlist_sorted[1:]:
                    drop_mtls.add(loser)
                    palette_overrides[loser] = winner
            material_files = [m for m in material_files if m not in drop_mtls]

        # Fallback only if embedded hints yielded zero MTLs (e.g. minimal mock files in unit tests)
        if not material_files:
            for m in sorted(all_mtls):
                if "/cutscene/" in m:
                    continue
                if "/skin_" in m:
                    if mode == "wreck":
                        continue
                    in_skin_dir = bool(skin_mtl_dir and m.startswith(f"{skin_mtl_dir}/"))
                    if not in_skin_dir and not (skin_id and (f"/skin_{skin_id.lower()}/" in m or f"/skin_{skin_id.lower()}_" in m)):
                        continue
                if mode != "wreck" and m.endswith("_damaged.mtl"):
                    continue
                if m in palette_overrides:
                    continue
                if (
                    m.count("/") == 4
                    or (f"/materials/{veh_stem}/base/" in m)
                    or (skin_mtl_dir and m.startswith(f"{skin_mtl_dir}/"))
                    or (skin_id and f"/skin_{skin_id.lower()}" in m)
                ):
                    _add_mtl(m)

        for spec in parts:
            # May Sale ships a separate atlas in the vehicle root. The CDF
            # flags and both ornaments name it, even with both flag slots clear.
            if (mode == "intact" and vtag == "M-60T-Sabra_Hull01"
                    and asset_root == "objects/vehicles/mbt/m60tsabra"
                    and Path(spec.source_path).name in {
                        "flag_maysale_skinned.chr", "m60tsabra_maysale_hull.cgf", "m60tsabra_maysale_turret.cgf"}):
                atlas = f"{asset_root}/m60tsabra_maysale.mtl"
                if (self.pak_repo.exists(atlas)
                        and any(Path(m).stem.lower() == "m60tsabra_maysale"
                                for m in self._get_cry_meta(spec.source_path).get("materials", ()))):
                    _add_mtl(atlas)
                    spec.material_hint = atlas
                    continue
            if spec.material_hint:
                hint = normalize_pak_path(spec.material_hint)
                hint = resolved_material_hints.get(hint, hint)
                seen_hint: set[str] = set()
                while hint in palette_overrides and hint not in seen_hint:
                    seen_hint.add(hint)
                    hint = palette_overrides[hint]
                spec.material_hint = hint
        # CDF and GeometrySubstitutions can declare the same instance twice.
        # Compare only identical source, socket and resolved material, with an
        # independently equivalent world matrix. Keep different sockets,
        # materials and skinned placement conventions; never vertex-dedup ERA.
        from .geometry_converter import _IDENTITY_4X4
        node_world = self._node_world_matrices(intact_main_cga or main_model_path)
        if (vtag == "Object787_Hull01" and mode == "wreck"
                and main_model_path == "objects/vehicles/mbt/object787/object787--object787_damaged.cga"
                and "turret_armor_era12" in node_world):
            # Matched UV islands show opposite 20 mm Y translations of the
            # support and detail. Carry the detail with its damaged support.
            # See pages456_54_20261215/page6/mount_delta6.json.
            detail = f"{asset_root}/object787_era12_turret_broken.cgf"
            holder = f"{asset_root}/object787_turret_applique_damaged.cgf"
            pair = [p for p in parts if p.visible and p.source_path in (holder, detail)]
            if (len(pair) == 2 and detail not in sub_dests and detail not in cdf_att_paths
                    and {(p.source_path, p.parent_node) for p in pair}
                    == {(holder, "applique01"), (detail, "turret_armor_era12")}
                    and all(not p.explicit_placement and p.transform_matrix is None for p in pair)
                    and _matches_source_crcs(self.pak_repo, (
                        (main_model_path, 0xc2c6f59c), (intact_main_cga, 0x0f175605),
                        (holder, 0xa39bcc1f), (detail, 0x2a4f494c)))):
                target = next(p for p in pair if p.source_path == detail)
                # The CGF root repeats the socket's 15-degree rotation.
                # Explicit placement composes that root in both exporters.
                root = self._node_world_matrices(detail).get(Path(detail).stem)
                if root is not None:
                    from .geometry_converter import _mat4_inv_rigid, _mat4_mul
                    frame = list(node_world[target.parent_node])
                    frame[7] -= 0.040
                    target.transform_matrix = _mat4_mul(frame, _mat4_inv_rigid(root))
                    target.explicit_placement = True
        if (vtag in ("Type99A2_Hull01", "Type99A2-BTN_Hull01", "Type99A2-140_Hull01")
                and "turret" in node_world):
            from .geometry_converter import _mat4_inv_rigid, _mat4_mul
            for spec in parts:
                rule = _TYPE99A_GROUPS.get(Path(spec.source_path).name)
                if not rule or spec.parent_node != "turret" or spec.transform_matrix is not None:
                    continue
                child, expected = rule
                if hashlib.sha256(self.pak_repo.read_bytes(spec.source_path)).hexdigest() != expected:
                    continue
                nodes = self._node_world_matrices(spec.source_path)
                root = nodes.get(Path(spec.source_path).stem)
                if root and child in nodes:
                    # Explicit GLB/Blender placement composes the full mesh
                    # node. The physics reader has already removed the file
                    # root, so only its relative group remains in that mode.
                    relative = nodes[child]
                    if mode == "armor":
                        relative = _mat4_mul(_mat4_inv_rigid(root), relative)
                    spec.transform_matrix = _mat4_mul(node_world["turret"], _mat4_inv_rigid(relative))
                    spec.explicit_placement = True
        if (vtag == "VN20_Hull01" and mode == "wreck"
                and main_model_path == "objects/vehicles/td/vn20/vn20--vn20_damaged.cga"
                and "smoke_caps" in node_world and "turret_armor_cage01" in node_world):
            # All ten stock sockets on the damaged model are lower by the
            # same amount as the Z difference of these two CGA nodes. The
            # second configuration has a different receiver and stays put.
            detail = f"{asset_root}/vn20_smokecaps_01.cgf"
            holder = f"{asset_root}/vn20_turret_damaged.cgf"
            if (any(s.source_path == holder and s.visible for s in parts)
                    and hashlib.sha256(self.pak_repo.read_bytes(holder)).hexdigest()
                    == "04d9e68859ae071302465252ce905eba16226a52f7792b712b9b2c2a90a0d508"):
                for spec in parts:
                    if (spec.source_path != detail or spec.parent_node != "smoke_caps"
                            or spec.explicit_placement or spec.transform_matrix is not None):
                        continue
                    frame = list(node_world["smoke_caps"])
                    height = node_world["turret_armor_cage01"][11]
                    if (abs(height - frame[11] + 0.13007262) < 1e-5
                            and hashlib.sha256(self.pak_repo.read_bytes(detail)).hexdigest()
                            == "40113d9926121d4507ba69613bee99c20f66a182254f12743e6ded4fdf783782"):
                        frame[11] = height
                        spec.transform_matrix = frame
                        spec.explicit_placement = True
        if vtag == "BMP-2M_Hull01" and "turret" in node_world:
            if mode == "wreck":
                _bmp2m_wreck_overlays(self.pak_repo, parts, node_world, main_model_path)
            # Only the intact support CGFs add a translated authoring child.
            # Both their raw streams and the damage equivalents already share
            # the NoDest frame. Preserve the moving mesh's independent parent.
            from .geometry_converter import _mat4_inv_rigid, _mat4_mul
            supports = {
                f"{asset_root}/bmp-2m_cannonbase02.cgf": "atgm_ataka_base",
                f"{asset_root}/bmp-2m_cannonbase03.cgf": "g_turret001",
            }
            for spec in parts:
                child = supports.get(spec.source_path)
                if not child or spec.transform_matrix is not None or spec.parent_node != "turret":
                    continue
                frame = self._node_world_matrices(spec.source_path).get(child)
                if frame:
                    spec.transform_matrix = _mat4_mul(node_world["turret"], _mat4_inv_rigid(frame))
                    spec.explicit_placement = True
        if vtag == "B1Centauro120_Hull01" and "hull_aps" in node_world:
            # Both source variants store this single group already centred
            # on the socket. Applying the mesh node a second time carries
            # the rear pair outside the body. Cancel only that child frame
            # in the instance prefix, including the shared physics instance.
            from .geometry_converter import _mat4_inv_rigid, _mat4_mul
            for spec in parts:
                if (spec.parent_node.lower() != "hull_aps" or spec.transform_matrix is not None
                        or spec.source_path not in {
                            "objects/vehicles/td/b1centauro/b1centauro_aps_hull.cgf",
                            "objects/vehicles/td/b1centauro/b1centauro_aps_hull_broken.cgf"}):
                    continue
                child = "g_aps_hull_broken" if spec.source_path.endswith("_broken.cgf") else "g_aps_hull"
                mesh_frame = self._node_world_matrices(spec.source_path).get(child)
                if mesh_frame:
                    spec.transform_matrix = _mat4_mul(node_world["hull_aps"], _mat4_inv_rigid(mesh_frame))
                    spec.explicit_placement = True
        if ch2_family and ch2_enabled and "turret_aps" in node_world:
            # Follow the selected CDF's complete skeleton, including on the
            # reduced wreck. Never transplant the socket between characters.
            frame = node_world["turret_aps"]
            if frame:
                excluded_set.discard(ch2_path)
                excluded_assets[:] = [e for e in excluded_assets if e["path"] != ch2_path]
                parts[:] = [s for s in parts if s.source_path != ch2_path]
                table = f"{ch2_root}/challenger2b-140_spaced_armor" + (
                    "_damaged.mtl" if mode == "wreck" else ".mtl")
                if mode == "intact":
                    # Both APS meshes use slots 0/4/10. The generic donor
                    # table has different layer settings, and the old BTN
                    # material without the skin_ prefix hides slot 10.
                    specific = (f"{ch2_root}/materials/skin_challenger2-btn_btn-camo/"
                                "challenger2b-140_spaced_armor_skin_challenger2-btn_btn-camo.mtl"
                                if eff_skin_tag == "Challenger2-BTN_Skin_Camo" else
                                f"{ch2_root}/materials/challenger2/base/challenger2b-140_spaced_armor.mtl")
                    if self.pak_repo.exists(specific):
                        table = specific
                _add_mtl(table)
                parts.append(AttachmentSpec("aps_hard", ch2_path, "turret_aps", frame, "aps",
                                            True, explicit_placement=True, material_hint=table))
        unique_instances: list[AttachmentSpec] = []
        instance_matrices: dict[tuple[str, str, str], list[list[float]]] = {}
        for spec in parts:
            key = (spec.source_path, spec.parent_node.lower(), spec.material_hint or "")
            matrix = spec.transform_matrix or node_world.get(spec.parent_node.lower(), list(_IDENTITY_4X4))
            can_merge = spec.source_path.endswith((".cgf", ".cga"))
            if can_merge and any(all(abs(a-b) < 1e-5 for a,b in zip(matrix, old))
                                 for old in instance_matrices.get(key, [])):
                warnings.append(f"Merged duplicate assembly instance: {spec.source_path} @ {spec.parent_node}")
                continue
            instance_matrices.setdefault(key, []).append(list(matrix))
            unique_instances.append(spec)
        parts = unique_instances
        # Compare only final transforms. Type 99A2 and BMP-2M recover placements above.
        if mode == "wreck":
            from .wreck_attachments import protected_overlays, select_overlays
            protected = protected_overlays(vtag, eff_skin_tag, sub_by_replace, sub_dests)
            if vtag == "VCAC-Mephisto_Hull01" and "hatch02" in node_world:
                from .wreck_attachments import mephisto_hatch_transfer
                pair = mephisto_hatch_transfer(self.pak_repo, main_model_path, effective_cdf, parts, protected)
                if pair:
                    from .geometry_converter import _mat4_mul
                    target, motion = pair
                    target.transform_matrix = _mat4_mul(motion, node_world["hatch02"])
                    target.explicit_placement = True
            suppressed = select_overlays(vtag, main_model_path, effective_cdf, parts, self, protected)
            if suppressed:
                # Suppression removes a single mounted instance, whereas the
                # converter reads excluded_assets as a file-wide exclusion.
                remaining = [spec for spec in parts if spec.part_id not in suppressed]
                in_use = {normalize_pak_path(spec.source_path) for spec in remaining if spec.source_path}
                for spec in parts:
                    if spec.part_id in suppressed and normalize_pak_path(spec.source_path) not in in_use:
                        _exclude(spec.source_path, suppressed[spec.part_id])
                parts[:] = remaining
        from .vehicle_fitments import reconcile
        reconcile(self, vtag, mode, eff_skin_tag or "", active_set, asset_root, parts,
                  excluded_assets, excluded_set, material_files, palette_overrides, _add_mtl, node_world)
        # Include the exact donor for missing or obsolete template slots so
        # offline conversion and texture baking share the same source MTL.
        for mtl in list(material_files):
            if mtl in SOURCE_MISSING_SLOTS:
                _add_mtl(SOURCE_MISSING_SLOTS[mtl][0])
            elif mode == "intact" and mtl in SOURCE_RENDER_SLOTS:
                donor = SOURCE_RENDER_SLOTS[mtl][0]
                # Overrides already include their original source in both
                # pipelines. Do not bake the entire base library a second time.
                if donor not in palette_overrides:
                    _add_mtl(donor)
        primary_base_mtl = next((m for m in material_files if "_hull" in Path(m).stem.lower()), material_files[0] if material_files else None)
        unburned_wreck_mtls = (
            [m for m in material_files if not Path(m).stem.lower().endswith("_damaged")]
            if mode == "wreck"
            else []
        )

        universal_textures_set: set[str] = set()
        from .vehicle_fitments import skin_charts
        if mode == "intact":
            for chart in skin_charts(vtag, eff_skin_tag).values():
                universal_textures_set.update(self._resolve_dds_streams(chart))
        for flag_diffuse in set(flag_designs.values()):
            universal_textures_set.update(self._resolve_dds_streams(flag_diffuse))
        self._collect_mtl_dependencies(
            material_files=[p for p in material_files if p != "objects/vehicles/td/centauro-2/centauro-2_hull.mtl"]
                           if breech_only else material_files,
            asset_root=asset_root,
            mode=mode,
            palette_overrides=palette_overrides,
            universal_textures=universal_textures_set,
        )
        pattern_dds = normalize_pak_path(str((cosmetic_override or {}).get("pattern_dds") or ""))
        if pattern_dds and mode != "wreck":
            for ds in self._resolve_dds_streams(pattern_dds):
                universal_textures_set.add(ds)

        # 11. Animations: split .anm into recoil_animations vs special_animations; collect all .chrparams/.caf into chr_animations
        animation_files: list[str] = []
        recoil_animations: list[str] = []
        special_animations: list[dict[str, Any]] = []
        seen_anims: set[str] = set()

        def _add_anim(vp: str) -> None:
            norm = normalize_pak_path(vp)
            if norm and norm not in seen_anims and self.pak_repo.exists(norm):
                seen_anims.add(norm)
                animation_files.append(norm)

        def _classify_anm_kind(fn_low: str) -> str:
            # "swingfire" in the FV438 model name is not an ATGM fire event.
            if re.search(r"_cannon\d*_recoil\.anm$", fn_low):
                return "recoil"
            if "headlight" in fn_low:
                return "headlight"
            if "camera" in fn_low and ("rise" in fn_low or "up" in fn_low or "down" in fn_low):
                return "camera_rise"
            if "_aps" in fn_low or fn_low.endswith("aps.anm"):
                return "aps"
            if "atgm" in fn_low and "reload" in fn_low:
                return "atgm_reload"
            if "atgm" in fn_low and "fire" in fn_low:
                return "atgm_fire"
            if "launcher" in fn_low:
                return "launcher_deploy"
            if "turret" in fn_low and ("down" in fn_low or "up" in fn_low or "fold" in fn_low):
                return "turret_fold"
            if "recoil" in fn_low and not any(k in fn_low for k in ("turret_left", "turret_down", "reload", "fire")):
                return "recoil"
            return "special"

        anim_model = appearance_choice.cdf or intact_main_cga or main_model_path
        # These alternate CGAs keep the base vehicle's cannon asset and
        # cannonbase -> cannon chain but have no dedicated recoil controller.
        recoil_model = anim_model
        if (Path(anim_model).stem.lower() in {
            "m48--magach-5_bf22", "pl-01--cn2024", "t72b3--t72b3_dotf2025",
            "vn-17--vn-17_iwd", "teledynedfsv--bp4", "m1--m1_up",
            "mbt-70--mbt-70-bp4", "rdf-lt--bp4", "leopard1--leopard1_1a1",
        } and base_cdf and not any(
            p.endswith("_recoil.anm") and "/cutscene/" not in p and _matches_vehicle_anm(p, anim_model)
            for p in all_dir_files
        )):
            recoil_model = base_cdf

        for p in sorted(all_dir_files):
            if p.endswith(".animevents") and "/cutscene/" not in p:
                _add_anim(p)
            elif p.endswith(".anm") and "/cutscene/" not in p:
                fn = Path(p).name.lower()
                if not _matches_vehicle_anm(fn, recoil_model if fn.endswith("_recoil.anm") else anim_model):
                    continue
                if tos_variant:
                    clip = re.fullmatch(r"tos-1m--tos-1m_cannon(\d+)_recoil\.anm", fn)
                    if clip and int(clip.group(1)) not in tos_variant[2]:
                        continue
                if is_boxer_riwp and selected_boxer_cannon and "recoil" in fn:
                    want_anm = _BOXER_RIWP_WEAPON_MAP[selected_boxer_cannon][1]
                    if fn != want_anm:
                        continue
                _add_anim(p)
                anm_kind = _classify_anm_kind(fn)
                if anm_kind == "recoil":
                    recoil_animations.append(p)
                else:
                    special_animations.append({"path": p, "kind": anm_kind, "name": Path(p).stem})

        def _classify_chr_action_kind(spec_item: AttachmentSpec) -> str:
            fn_low = Path(spec_item.source_path).name.lower()
            if spec_item.category == "door" or any(k in fn_low for k in ("door", "ramp", "gate")):
                return "door"
            if "radar" in fn_low:
                return "radar"
            if "aps" in fn_low:
                return "aps"
            if "aim" in fn_low:
                return "aim"
            if "anped" in fn_low:
                return "anped"
            if "wings" in fn_low:
                return "wings"
            if "deathray" in fn_low:
                return "deathray"
            if "smokecaps" in fn_low or "smoke" in fn_low:
                return "smokecaps"
            if "cannon" in fn_low:
                return "cannon_skinned"
            if "saw" in fn_low:
                return "saw"
            if "clock" in fn_low:
                return "clock"
            return "special"

        door_animations: list[dict[str, Any]] = []
        chr_animations: list[dict[str, Any]] = []
        for spec in parts:
            if not spec.source_path.endswith((".chr", ".cga")):
                continue
            chrparams_vp = f"{spec.source_path.rsplit('.', 1)[0]}.chrparams"
            if not self.pak_repo.exists(chrparams_vp):
                continue
            _add_anim(chrparams_vp)
            parsed_cp = self._parse_chrparams(chrparams_vp)
            for cf in parsed_cp["caf_files"]:
                _add_anim(cf)
            action_kind = _classify_chr_action_kind(spec)
            entry_cp = {
                "part_id": spec.part_id,
                "chr_path": spec.source_path,
                "chrparams_path": chrparams_vp,
                "parent_node": spec.parent_node,
                "action_kind": action_kind,
                "caf_open": parsed_cp["caf_open"],
                "caf_close": parsed_cp["caf_close"],
                "caf_files": parsed_cp["caf_files"],
            }
            chr_animations.append(entry_cp)
            if action_kind == "door":
                door_animations.append(
                    {
                        "part_id": spec.part_id,
                        "chr_path": spec.source_path,
                        "chrparams_path": chrparams_vp,
                        "parent_node": spec.parent_node,
                        "caf_open": parsed_cp["caf_open"],
                        "caf_close": parsed_cp["caf_close"],
                        "caf_files": parsed_cp["caf_files"],
                    }
                )

        # 12. Physics sources (armor mode) / anchor recovery CGA (wreck mode)
        physics_sources: list[str] = []
        seen_phys: set[str] = set()
        # Some physical-only meshes live in a shared family directory. Use
        # the resolved visible assembly (or the native role for the integrated
        # Boxer part) even when the generic nodest/cage scan adds the source.
        if mode == "armor":
            bound_meshes = {Path(part.source_path).name for part in parts}
            required_peers = {
                ("Leopard2_Hull01", "leopard2_applique01_cannonbase_leopard2_l044_proxy.cgf"):
                    "leopard2_applique01_cannonbase_leopard2_l44.cgf",
                ("Leopard2_Hull01", "leopard2_applique01_turret_leopard2_proxy.cgf"):
                    "leopard2_applique01_turret_leopard2.cgf",
                ("Merkava-IIB_Hull01", "merkava-iib_applique01_turret_merkava-iib_proxy.cgf"):
                    "merkava-iib_applique01_turret_merkava-iib.cgf",
                ("K21_Hull01", "k21-s6_missile01_proxy.cgf"): "k21-s6_missile01.cgf",
                ("K21_Hull01", "k21-s6_spacedstock_cannonbase02.cgf"): "k21-s6_cannon_atgm.cgf",
                ("Leopard2A4Evo_Hull01", "leopard2_applique01_cannonbase_leopard2_l044_proxy.cgf"):
                    "leopard2_applique01_cannonbase_leopard2_l44.cgf",
                ("Leopard2A4Evo_Hull01", "leopard2_applique01_turret_leopard2_proxy.cgf"):
                    "leopard2_applique01_turret_leopard2.cgf",
                ("Leopard2A4Revo_Hull01", "leopard2a4revo_applique02_cannonbase_leopard2a4revo_proxy.cgf"):
                    "leopard2a4revo_applique02_cannonbase_leopard2a4revo.cgf",
                ("Leopard2A4Revo_Hull01", "leopard2a4revo_applique02_turret_leopard2a4revo_proxy.cgf"):
                    "leopard2a4revo_applique02_turret_leopard2a4revo.cgf",
                ("Ajax_Hull01", "ajax_cage_armor_hull.cgf"): "ajax_cage_hull.cgf",
                ("Merkava-IIC_Hull01", "merkava-iic_applique01_turret_merkava-iic_proxy.cgf"):
                    "merkava-iic_applique01_turret_merkava-iic.cgf",
                ("Type89_Hull01", "type89_cannon_atgm.cgf"): "type89_missile.cgf",
                ("BVP-M2_Hull01", "bvp-m2_cannonproxy_atgm.cgf"): "bvp-m2_cannon_atgm.cgf",
                ("C13-TUA_Hull01", "c13-tua_nodest_cannon.cgf"): "c13-tua_cannon.cgf",
                ("FV101-Kastet_Hull01", "scorpion90_cannon_ztm-1_atgm.cgf"): "scorpion90_cannon_ztm-1.cgf",
                ("Object287_Hull01", "object287_missile_proxy.cgf"): "object287_missile.cgf",
                ("Object787_Hull01", "object787_nodest_cannon.cgf"): "object787_cannonbase.cgf",
                ("Sabre_Hull01", "fv107_cannon_atgm.cgf"): "fv107_turret_sabre.cgf",
                ("LynxSkyranger_Hull01", "lynxskyranger_cannon_atgm.cgf"): "lynxskyranger_atgm_launcher.cgf",
                ("ZTZ-20_Hull01", "ztz-20_cannon02_proxy.cgf"): "ztz-20_cannon02_launcher.cgf",
            }

        def _add_phys(vp: str) -> None:
            norm = normalize_pak_path(vp)
            if mode == "armor":
                binding = (vtag, Path(norm).name)
                peer = required_peers.get(binding)
                if peer and peer not in bound_meshes:
                    return
                if binding == ("Boxer-CRV_Hull01", "boxercrv_aps.cgf") and "Boxer-CRV_APS" not in upgrade_aps_roles:
                    return
            if norm and norm not in seen_phys and norm not in excluded_set and self.pak_repo.exists(norm):
                seen_phys.add(norm)
                physics_sources.append(norm)

        if mode == "armor":
            for p in physics_only_geoms:
                # Keep these out of render parts without declaring them absent
                # from the armor plan. Never undo a separate explicit exclusion.
                _add_phys(p)
                if p in seen_phys:
                    for hint in self._get_cry_meta(p).get("materials", ()):
                        name = Path(normalize_pak_path(hint)).stem
                        if name:
                            base = f"{asset_root}/{name}.mtl"
                            _add_mtl(palette_overrides.get(base, base))
            for spec in parts:
                if spec.source_path.endswith((".cga", ".cgf")):
                    _add_phys(spec.source_path)
            # Ensure all matching nodest/armor CGFs with physics chunks are included (strictly gated against skin/sibling/orphan leaks)
            for p in sorted(cgfs):
                fn = Path(p).name.lower()
                if (
                    fn.endswith(("_damaged.cgf", "_broken.cgf", "_destroyed.cgf"))
                    or _TEST_ASSET_RE.search(fn)
                    or p in inactive_skin_geoms
                    or p in inactive_upgrade_sub_geoms
                    or self._is_skin_only_file(p, veh_stem, variant_stem)
                    or self._is_foreign_sibling_variant(p, veh_stem, variant_stem, sibling_variants, extra_active_tokens=extra_active_tokens)
                ):
                    continue
                if is_brenus and "_era" in fn and not brenus_era_active:
                    continue
                if any(k in fn for k in ("_nodest_", "_spacedstock", "_cage", "_era", "_aps", "_applique")):
                    anc_chk, _ = self._infer_anchor_and_category(p, node_set, atgm_mount_node=atgm_mount_node)
                    if not anc_chk and not self._is_baked_world_cgf(p):
                        continue
                    meta = self._get_cry_meta(p)
                    if meta.get("has_physics"):
                        _add_phys(p)
        elif mode == "wreck" and intact_main_cga and intact_main_cga != main_model_path:
            # Provide intact main CGA in physics_sources so wreck_pipeline can recover full anchor transforms.
            _add_phys(intact_main_cga)

        return ResolvedAssetPlan(
            vehicle_tag=vtag,
            mode=mode,
            skin_tag=eff_skin_tag,
            active_modules=active_modules,
            asset_root=asset_root,
            main_model_path=main_model_path,
            cdf_path=effective_cdf,
            parts=parts,
            excluded_assets=excluded_assets,
            excluded_cdf_instances=excluded_cdf_instances,
            material_files=material_files,
            palette_overrides=palette_overrides,
            animation_files=animation_files,
            physics_sources=physics_sources,
            universal_textures=sorted(universal_textures_set),
            warnings=warnings,
            confirmation_summary={
                "a_modules": cfg["a_modules"],
                "b_modules": cfg["b_modules"],
                "c_modules": cfg["c_modules"],
                "forced_modules": cfg["forced_modules"],
            },
            door_animations=door_animations,
            cosmetic_override=cosmetic_override,
            base_paint_rgb=base_paint_rgb,
            can_install_base_paint=can_install_base_paint,
            primary_base_mtl=primary_base_mtl,
            unburned_wreck_mtls=unburned_wreck_mtls,
            recoil_animations=recoil_animations,
            special_animations=special_animations,
            chr_animations=chr_animations,
        )
