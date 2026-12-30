"""Reconcile static overlaps in the converter's temporary mesh bundles.

Only temporary converter GLBs may be reduced. An attachment remains present
wherever its original UV triangles are absent from the higher priority mesh.
"""
from __future__ import annotations

from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import struct
from typing import Any

import numpy as np

from .wreck_islands import WRECK_ISLAND_VEHICLES, disconnected_masks
from .wreck_placements import POSE_VEHICLES, align_wreck_details


# Audited wreck groups only. Intact vehicles have a separate list of
# rigid hull pairs. The physics layout never goes through this pass.
_CORNER_AUDITED = frozenset(vid + "_Hull01" for vid in (
    # Paired static wreck and CHR streams may straddle the quantized UV
    # shortlist. Check all corners again at the original tolerances.
    "Bulsae-6", "Challenger2-BTN", "Challenger2", "CRAB", "NGAFV", "K-153",
    "BMP-Kurganets-25", "Leclerc-AZUR", "Leclerc-T40", "Leopard2A6", "Leopard2A6-BTN",
    "M1-TTB", "M1A2-SEP-v2", "M1A2-SEP-v2-BTN", "M8", "M8-BTN", "Merkava-IV",
    "Otomatic", "PzH2000", "PLZ-05", "QN-506", "MMEV", "T-80BVM", "T-90MS", "T-90MS-BTN",
    "T249", "Type99A", "VT-5", "WPB-Anders", "ZTL-11", "ZTQ-15", "Sprut-SD-2S25",
    "Derivatsiya-2S38", "Khrizantema-9P157-2", "Al-Hussein", "AMX-10RCR", "AS-90", "ASCOD-LT-105",
))
_AUDITED = _CORNER_AUDITED | frozenset(vid + "_Hull01" for vid in (
    "BMPT-2025", "KornetEM", "AFT-10", "Altay", "AMPV-30", "B1Centauro155",
    "BMT-72-140", "CATTB", "Challenger2-140", "Challenger2-SFII", "M2020",
    "EBRC-Jaguar", "K2-BlackPanther", "K21-XC-8", "KF41", "KF51-Panther",
    "Leclerc-Termi", "Leopard2A7-140", "LynxSkyranger", "M8-MGM-166", "Merkava-IVM",
    "MPF-LT", "Object195", "Pantsir-S1", "Abrams-X", "Borsuk-IFV", "EMBT",
    "KNIFV-NLOS", "Object490", "Object640-NoSkin", "Namer-IFV",
    # Static second-page assemblies. Equal UVs alone do not qualify:
    # _covered_faces also checks winding and all three placed corners.
    "Leopard2-Pz87-140", "PL-01", "AMPV-30-Reaper-LV", "RST-V-Shadow", "Puma", "Stridsvagn2000",
    "T-14-BTN", "T-14", "T-14-152", "T-15", "T-15-Kinzhal", "T-90M-Proryv",
    "TOS-1M", "Type10", "Type100-CSV", "Type99A2", "Type99A2-BTN", "Type99A2-140",
    "VN20", "XK3", "XM1A3", "XM2001-Crusader", "ZTZ-100", "ZTZ-20", "Msta-S",
    "AS21", "B1Centauro120", "B1Draco", "BM-Oplot", "BMPT-72-BTN", "BMPT-72", "Boxer-CRV",
))

# Meshes with separate MTL labels but the same authored atlas, or a
# dedicated grid already present in the primary damaged body.
_SAME_SHEET = {
    "BMT-72-140_Hull01": (("bmt-72-140_hull_damaged__4__aps_hard",
                          "bmt-72-140_spaced_armor_damaged__4__aps_hard"),),
    "EBRC-Jaguar_Hull01": (("jaguar_cannon_damaged__4__cannon",
                           "jaguar_turret_damaged__4__cannon"),),
    "KNIFV-NLOS_Hull01": (("knifv-nlos_cannon_damaged__2__sight_commander",
                          "knifv-nlos_spaced_armor_damaged__2__sight_commander"),),
    "Object490_Hull01": (("object490_hull_damaged__0__hull",
                         "object490_spaced_armor_damaged__4__aps"),),
    "AMPV-30_Hull01": (("ampv-30_hull_damaged__1__turret",
                       "ampv-30_hull_damaged__9__gear"),),
}


# A subset of a damaged parent is also present in a separate file. Exact
# filename and material roles limit each comparison. Only the three named
# families below repack solid surfaces on different UV charts.
# (overlay stem, retained stem, overlay material, retained material, repacked)
_SUSPENSION = ("suspension_left", "suspension_right")
_CHALLENGER_SUSPENSION = {
    "Challenger2-140_Hull01": "challenger2b-140--challenger2b-140_damaged",
    "Challenger2-SFII_Hull01": "challenger2b-140--challenger2-sfii_damaged",
}
_INTACT_SURFACE_PARENTS = {
    "t-64a_applique01_hull": "hull_armor_spaced_stock01",
    "c13-tua_applique01_hull": "hull_armor_spaced_stock01",
    "m60a3_detachparts_turret_m60a3-slep": "turret",
    "m60a3_detachparts_turret_m60a3": "turret_misc",
    "m60a3_detachparts_era_turret_m60a3": "turret_misc02",
    "fv510_applique01_hull": "hull_armor_spaced_stock01",
    "c1_detachparts02_hull": "hull_misc",
    "btr-82a_cage_hull": "hull_armor_cage01",
    "btr-82a_applique01_hull": "hull_armor_spaced_stock01",
    "leopard2_detachparts_turret_leopard2": "turret",
    "leopard2_turret_leopard2": "turret",
    "k153_cannon": "cannon",
    "k153_turret": "turret",
    "kurganec25epocha_cannon02": "cannon02",
    "m1a2_cannonbase_m1a2_m256": "cannonbase",
    "war_pig_cannonbase": "camo_net03",
    "t-80bvm_cannon_coax": "turret",
    "t-80bvm_cannon_machinegun_upgrade": "turret",
    "khrizantema_detachparts_hull": "hull_misc02",
    "khrizantema_sideskirt01_hull": "root",
    "khrizantema_sideskirt02_hull": "hull_misc",
    "challenger2_applique01_hull": "hull_armor_spaced_stock01",
    **{f"challenger2_era{n:02}_hull": f"hull_armor_era{n:02}" for n in range(1, 11)},
    **{f"challenger1_sideskirt{n:02}_hull": f"hull_sideskirt{n:02}" for n in range(1, 9)},
    **{f"kurganec25_era{n:02}_hull": f"hull_armor_era{n:02}" for n in range(1, 16)},
    "kurganec25_turret02": "turret",
    "kurganec25epocha_smokecups_turret": "turret",
    "leclerc_bastilleday21_hull_era": "hull_armor_era01",
    "leopard2a6_unityday_turret_gunsight": "noeffect07",
    "leopard2a6_turret_leopard2a6": "turret",
    "ztq-15_detachparts_turret_ztq-15": "turret",
    "ztq-15_turret_ztq-15": "turret",
    "challenger2_applique_turret": "turret_armor_spaced_stock01",
    **{f"challenger2_era{n:02}_turret_challenger2": f"turret_armor_era{n:02}" for n in range(1, 5)},
    "kurganec25_aps_hull": "hull_aps",
    "g_applique_hull_azur": "hull_armor_spaced_stock01",
    **{f"leclerc_era{n:02}_hull": f"hull_armor_era{n:02}" for n in range(2, 16)},
    "t-80bvm_era06_hull": "hull_armor_era06",
    "leclerc_applique_hull_azur_bastilleday21": "hull_armor_spaced02",
    "leclerc_applique_turret_azur": "turret_armor_spaced_stock01",
    "leclerc_applique_turret_bastilleday21": "turret_armor_spaced_stock01",
    "leclerc_bastilleday21_hull": "root",
    "leopard2a6_unityday_turret_leopard2a6": "turret_misc",
    "leopard2a6_unityday_turret_leopard2a6e": "turret_misc02",
    "merkava4_applique01_hull": "hull_armor_spaced_stock01",
    "t-80bvm_spacedstock01_hull": "hull_armor_spaced_stock01",
    "t-80bvm_spacedstock02_hull": "hull_armor_spaced_stock02",
    "t-80bvm_cage02_hull": "hull_armor_cage01",
    "type100-csv_hullmisc": "hull_misc",
}
_INTACT_EMBEDDED = {
    "M60A3_Hull01": tuple(("m60a3_detachparts_turret_m60a3","m60a3_detachparts_era_turret_m60a3",k,k,"coincident_chart" if k=="Track" else False)
                           for k in ("Turret","Glass","Track")),
    "T-64A_Hull01": (("t-64a_detachparts_hull","t-64a_applique01_hull","SideSkirts","Applique",True),),
    "FV101-Kastet_Hull01": (
        # 01 retains the authored tool atlas. 02 repeats that whole island
        # on the hull chart, plus two groups using the same hull UVs.
        ("scorpion90_detachparts02_hull", "scorpion90_detachparts01_hull", "Cannon", "Hull", "kastet_uv"),
        ("scorpion90_detachparts02_hull", "scorpion90_detachparts01_hull", "Hull", "Hull", "kastet_uv"),
        ("scorpion90_detachparts02_hull", "scorpion90_detachparts01_hull", "Turret", "Gear", "kastet_tool"),
    ),
    # Preserve the upgrade's surface on the shared area, and the rest of
    # the separately mapped stock attachment. Only same-facing corners.
    "C13-TUA_Hull01": (
        ("c13-tua_detachparts01_hull", "c13-tua_applique01_hull", "Gear", "Applique", "c13_skin"),),
    "Seongun-915_Hull01": (
        ("seongun-915_detachparts_hull", "seongun-915--seongun-915", "Hull", "Hull", False),),
    "M60A3-SLEP_Hull01": (
        # Rough Rider declares both turret_misc meshes. Preserve their
        # instances and the extra 156 triangles on the SLEP-specific model.
        *(( "m60a3_detachparts_era_turret_m60a3", "m60a3_detachparts_turret_m60a3",
            slot, slot, "coincident_chart") for slot in ("Track", "Turret", "Glass")),
        *(( "m60a3_detachparts_turret_m60a3-slep", "m60a3_detachparts_turret_m60a3",
            slot, slot, False) for slot in ("Track", "Gear"))),
    "FV510_Hull01": (
        ("fv510_era_applique01_hull", "fv510_applique01_hull", "ERA", "Applique", "fv_kit"),),
    "Challenger1_Hull01": (
        ("challenger1_detachparts_hull", "challenger1_detachparts02_hull", "Hull", "Hull", False),),
    "Leopard2_Hull01": (
        ("leopard2_detachparts_turret_leopard2", "leopard2_turret_leopard2", "Turret", "Turret", False),
        ("leopard2_detachparts_hull", "leopard2--leopard2", "Hull", "Hull", False)),
    "SBS-Pindad_Hull01": (
        ("pindad_detachparts01_hull", "pindad--rockets", "Hull", "Hull", "coincident_chart"),),
    "C1_Hull01": (("c1_detachparts01_hull", "c1_detachparts02_hull", "Gear", "Gear", False),),
    "Challenger1-Falc_Hull01": (
        ("challenger1_detachparts_hull", "challenger1_detachparts02_hull", "Hull", "Hull", False),),
    "BTR-82A_Hull01": (
        ("btr-82a_cage_hull", "btr-82a_applique01_hull", "Applique", "Applique", "coincident_chart"),),
    "Leopard2A4Evo_Hull01": (
        ("leopard2_detachparts_turret_leopard2", "leopard2_turret_leopard2", "Turret", "Turret", False),
        ("leopard2_detachparts02_hull", "leopard2a4evo_detachparts_hull", "Hull", "Hull", False),
        ("leopard2_detachparts02_hull", "leopard2a4evo_detachparts_hull", "Gear", "Gear", False),
        ("leopard2_detachparts02_hull", "leopard2a4evo_detachparts_hull", "Glass_emissive", "Glass_emissive", "coincident_chart")),
    "Leopard2A4Revo_Hull01": (
        ("leopard2_detachparts02_hull", "leopard2a4revo_detachparts_hull", "Hull", "Hull", False),
        ("leopard2_detachparts02_hull", "leopard2a4revo_detachparts_hull", "Gear", "Gear", False)),
    "M1128Stryker_Hull01": (
        *(( "m1128_detachparts_hull", "m1128_detachparts02_hull", slot, slot,
             "coincident_chart" if slot in {"Glass_emissive", "Glass"} else False)
          for slot in ("SideSkirts", "Glass_emissive", "Glass", "GlassMirror", "Gear", "Hull")),
        ("m1128_detachparts02_hull", "m1128--strykermgs", "Hull", "Hull", False)),
    # The K153 mount belongs with the stationary turret, not its moving
    # sibling. War Pig explicitly supplies the trim on the net attachment.
    "K-153_Hull01": (("k153_cannon", "k153_turret", "Turret", "Turret", False),),
    "M1A2-SEP-v2_Hull01": (
        ("m1a2_cannonbase_m1a2_m256", "war_pig_cannonbase", "Cannon", "Cannon", False),),
    "Al-Hussein_Hull01": (
        ("challenger1hussein_detachparts02_hull", "challenger1hussein_detachparts_hull",
         "SideSkirts", "SideSkirts", False),
        ("challenger1hussein_detachparts_hull", tuple(f"challenger1_sideskirt{n:02}_hull"
                                                       for n in range(1, 9)), "SideSkirts", "SideSkirts", False)),
    "Challenger2-BTN_Hull01": (
        ("challenger2_applique01_hull", tuple(f"challenger2_era{n:02}_hull"
                                             for n in range(1, 11)), "ERA", "ERA", False),
        ("challenger2_applique_turret", tuple(f"challenger2_era{n:02}_turret_challenger2"
                                              for n in range(1, 5)), "ERA", "ERA", False),),
    "BMP-Kurganets-25_Hull01": (
        ("kurganec25_turret02", "kurganec25epocha_cannon02", "Turret", "Turret", False),
        ("kurganec25_sideskirt_hull", ("kurganec25_detachparts_hull", "kurganec25_aps_hull",
                                       *(f"kurganec25_era{n:02}_hull" for n in range(1, 16))),
         "SideSkirts", "ERA", False),
        ("kurganec25epocha_smokecups_turret", "kurganec25_turret02", "Turret", "Turret", False)),
    "Leclerc-AZUR_Hull01": (
        # The module and the Tropicalisé family can each supply these
        # surfaces. Keep individual panel instances with their own sockets.
        # BP21's right panels name the same six maps Era_RightSide; still
        # require matching corners, UVs and winding for each face.
        ("g_applique_hull_azur", ("leclerc_applique_hull_azur_bastilleday21", "leclerc_bastilleday21_hull_era",
                                  *(f"leclerc_era{n:02}_hull" for n in range(2, 16))),
         "Applique", ("Applique", "Era_RightSide"), False),
        ("leclerc_bastilleday21_hull_era", "leclerc_bastilleday21_hull", "APS Broken", "APS Broken", False),
        ("leclerc_bastilleday21_hull_era", "leclerc_bastilleday21_hull", "Cage", "Cage", False),
        ("g_applique_hull_azur", "leclerc_applique_hull_azur_bastilleday21", "Bars", "Bars", False),
        ("leclerc_applique_turret_azur", "leclerc_applique_turret_bastilleday21", "Applique", "Applique", False),
        ("leclerc_sideskirt_hull_stock", "leclerc_bastilleday21_hull", "SideSkirts", ("SideSkirt", "Applique"), False)),
    "Leopard2A6_Hull01": (
        ("leopard2a6_turret_leopard2a6", "leopard2a6_unityday_turret_gunsight", "Turret", "Turret", False),
        ("leopard2a6_unityday_turret_leopard2a6e", "leopard2a6_unityday_turret_leopard2a6", "UnityDay", "UnityDay", False),
        ("leopard2a6_unityday_turret_leopard2a6e", "leopard2a6_unityday_turret_leopard2a6", "Net1", "Net1", False)),
    "Merkava-IV_Hull01": (
        ("merkava4_applique01_hull", "merkava4--merkava4", "SideSkirts", "SideSkirts", False),),
    "MMEV_Hull01": (("m1128_detachparts02_hull", "m1128--mmev", "Hull", "Hull", False),),
    "ZTQ-15_Hull01": (("ztq-15_detachparts_turret_ztq-15", "ztq-15_turret_ztq-15", "Turret", "Turret", False),),
    "T-80BVM_Hull01": (
        ("t-80bvm_era06_hull", "t-80bvm--t-80bvm", "Glass", "Glass", False),
        ("t-80bvm_cannon_coax", "t-80bvm_cannon_machinegun_upgrade", "Cannon", "Cannon", False),
        ("t-80bvm_spacedstock02_hull", ("t-80bvm_spacedstock01_hull", "t-80bvm_cage02_hull"),
         "Applique", "Applique", False),),
    "Leopard2-Pz87-140_Hull01": (
        # ShenWei and stock carry the same 36 faces at this joint. Only
        # remove triangles with matching positions, orientation and UVs.
        ("leopard2_pz87_detachparts_hull", ("leopard2--leopard2pz87", "leopard2-leopard2pz87-shenwei"),
         "ERA", "Hull", False),
        ("leopard2_detachparts02_hull", "leopard2_pz87_detachparts_hull", "Hull", "ERA", False),
        ("leopard2_detachparts02_hull", "leopard2_pz87_detachparts_hull", "Gear", "Gear", False),
        ("leopard2_detachparts02_hull", "leopard2_pz87_detachparts_hull",
         "Glass_emissive", "APS Broken", "pz_glass")),
    "PL-01_Hull01": (("pl-01_detachparts_hull", "pl-01--pl-01", "Hull", "Hull", False),),
    "Type100-CSV_Hull01": (
        ("type100-csv_hullmisc", "type100-csv--type100-csv", "Hull_UV2", "Hull_UV2", False),),
    "Khrizantema-9P157-2_Hull01": (
        ("khrizantema_detachparts_hull", "khrizantema--khrizantema", "Hull", "Hull", False),
        *((skirt, "khrizantema--khrizantema", "SideSkirts", "Hull", "rear_fitting")
          for skirt in ("khrizantema_sideskirt01_hull", "khrizantema_sideskirt02_hull"))),
}
# The ERA upgrade selects the same source pair as the Hades factory variant.
_INTACT_EMBEDDED["Challenger2_Hull01"] = _INTACT_EMBEDDED["Challenger2-BTN_Hull01"]
_EMBEDDED = {
    "TR-85M1_Hull01": (("tr85-m1_cannonbase_a308_tr85-m1","tr85-m1_cannon_a308_damaged","Cannon","Cannon",False),),
    "M60A3_Hull01": (
        ("m60a3_detachparts01_hull","m60a3--m60a3_damaged","Hull","Hull",False),
        *_INTACT_EMBEDDED["M60A3_Hull01"]),
    "T-64A_Hull01": (
        ("t-64a_applique02_hull","t-64a_applique01_hull_damaged","Applique","Applique",False),
        ("t-64a_applique02_turret_t-64a","t-64a_applique01_turret_t-64a_damaged","Applique","Applique","coincident_chart"),
        ("t-64a_detachparts_hull_damaged","t-64a_applique01_hull_damaged","Sideskirts","Applique",True)),
    "Type96_Hull01": (("type96_detachparts_turret","type96_turret_damaged","Turret","Turret",False),),
    "ZBL-09_Hull01": (("zbl-09_detachparts_hull","zbl-09--zbl-09_damaged","Hull","Hull",False),),
    **{tag:((
        ("t-72m1_detachparts01_hull_damaged","t-72b--t-72m1","Hull","Hull",False),
        ("t-72m1_spacedstock02_hull","t-72m1_detachparts01_hull_damaged","ERA_T72M4CZ","DetachParts",False),
    ) if tag=="T-72M1_Hull01" else (
        ("t-72b_era17_hull_broken", "t-72b_era14_hull_broken", "ERA", "ERA", "challenger_sheet"),
    ) if tag=="T-72A_Hull01" else ()) + tuple(("t-72b_detachparts_hull",
             ("t-72b_detachparts01_hull_damaged","t-72b--t-72b_damaged","t-72m1_detachparts01_hull_damaged","t-72b--t-72m1",
              "t-72a_detachparts01_hull_damaged", "t-72m2wilk_detachparts01_hull_damaged"),
             k, ("Hull","Turret","Glass","Gear","DetachParts","SideSkirts"),False)
             for k in ("Hull","Turret","Glass","Gear","DetachParts","SideSkirts"))
        for tag in ("T-72B_Hull01","T-72M1_Hull01","T-72A_Hull01","T-72-Wilk_Hull01")},
    "FV101-Kastet_Hull01": (
        ("scorpion90_detachparts01_hull_damaged", "scorpion90--scorpion90_damaged",
         "Hull", "Hull", "kastet_uv"),),
    "C13-TUA_Hull01": (
        ("c13-tua_detachparts01_hull_damaged", "c13-tua_applique01_hull_damaged",
         "Hull", "Applique", "c13_skin"),),
    "T-90_Hull01": (
        ("t-90_detachparts02_hull", "t-90--t-90_damaged", "Hull", "Hull", False),),
    "Type89_Hull01": (
        ("type89_smokecaps_turret_type89", "type89_turret_type89_damaged",
         "Turret", "Turret", False),),
    "Type96A_Hull01": (
        ("type96_detachparts_turret", "type96_turret_damaged", "Turret", "Turret", False),),
    "M60A3-SLEP_Hull01": (
        ("m60a3_detachparts01_hull", "m60a3--m60a3_damaged", "Hull", "Hull", False),),
    "EE-T1-Osorio_Hull01": (
        ("ee-t1-osorio_cage_turret", "ee-t1-osorio_turret_damaged", "Turret", "Turret", False),),
    "CV90105-TML_Hull01": (
        ("cv90105_detachparts_hull01_damaged", "cv90105--cv90105-tml_damaged",
         "Hull", "Hull", "coincident_chart"),),
    "FV510_Hull01": (
        ("fv510_era_applique01_hull", "fv510_applique01_hull_damaged", "ERA", "Applique", "fv_kit"),
        ("fv510--rarden_damaged", "fv510_spacedstock01_hull", "Hull", "Gear", "fv_gear")),
    "B1Centauro_Hull01": (
        ("b1centauro_detachparts_hull_damaged", "b1centauro--otomelara105_damaged", "Hull", "Hull", False),
        ("b1centauro_detachparts_turret_otomelara105_damaged", "b1centauro_turret_otomelara105_damaged", "Turret", "Turret", False)),
    "Leclerc-Proto_Hull01": (
        ("leclercprototype_applique01_hull", "leclercprototype_sideskirt_hull_damaged", "ERA", "ERA", False),),
    "M-60T-Sabra_Hull01": (
        ("m60tsabra_detachparts01_turret", "m60tsabra_turret_damaged", "Turret", "Turret", False),),
    "Leopard2_Hull01": (
        ("leopard2_detachparts_hull_damaged", "leopard2--leopard2_damaged", "Hull", "Hull", False),
        ("leopard2_detachparts_hull_damaged", "leopard2--leopard2_damaged", "Glass", "Glass", "coincident_chart")),
    "BMPT-Proto_Hull01": (
        ("bmptprototype_detachpart_hull", "bmpt--bmptprototype_damaged", "Hull", "Cannon", False),
        ("bmptprototype_detachpart_hull", "bmpt--bmptprototype_damaged", "Glass", "Glass", "shared_glass")),
    "BMPT-2017_Hull01": (
        ("bmpt-2017_detachparts_turret_bmpt-2017", "bmpt-2017_turret_bmpt-2017_damaged", "Turret", "Turret", False),
        ("bmpt_detachpart_hull", "bmpt--bmpt_damaged", "Hull", "Hull", False)),
    "BMPT_Hull01": (("bmpt_detachpart_hull", "bmpt--bmpt_damaged", "Hull", "Hull", False),),
    "C1_Hull01": _INTACT_EMBEDDED["C1_Hull01"],
    "BTR-82A_Hull01": (
        ("btr-82a_cage_hull_damaged", "btr-82a_applique01_hull_damaged", "Applique", "Applique", "coincident_chart"),),
    "CV90-Mk4_Hull01": (
        ("cv90-mk4_cannonbase_xm913_mk4", "cv90-mk4_cannon_xm913_damaged", "Cannon", "Cannon", False),),
    "Leopard2A4Evo_Hull01": (
        ("leopard2a4evo_detachparts_hull_damaged", "leopard2--leopard2_damaged", "Hull", "Hull", False),
        ("leopard2a4evo_detachparts_hull_damaged", "leopard2--leopard2_damaged", "Glass", "Glass", "coincident_chart")),
    "Leopard2A4Revo_Hull01": (
        ("leopard2_detachparts_hull_damaged", "leopard2--leopard2_damaged", "Hull", "Hull", False),
        ("leopard2_detachparts_hull_damaged", "leopard2--leopard2_damaged", "Glass", "Glass", "coincident_chart")),
    "M1128Stryker_Hull01": (
        ("m1128_detachparts02_hull_damaged", "m1128--strykermgs_damaged", "SideSkirts", "Hull", False),),
    "M1A2_Hull01": (("m1a2_detachparts_01_hull", "m1a2--m1a2_damaged", "Hull", "Hull", False),),
    "SBS-Pindad_Hull01": (
        ("pindad_detachparts01_hull_damaged", "pindad--rockets_damaged", "Hull", "Hull", "coincident_chart"),),
    "T-90-Burlak_Hull01": (
        ("t-90_detachparts02_hull", "t-90--t-90_damaged", "Hull", "Hull", False),
        ("t-90_aps_turret_burlak_broken", "t-90_turret_burlak_damaged", "Turret", "Turret", False),),
    # All three T-90A versions need the 184-face second chart, and T-90SA
    # references 02 as a replacement source. Only Hull is embedded.
    "T-90A_Hull01": (
        ("t-90_detachparts02_hull", "t-90--t-90_damaged", "Hull", "Hull", False),),
    # The ordinary damage asset repeats 722 faces on the larger mesh.
    # Standard UV equality already removes 706 copies. The independent
    # 16-face strip has the UVs of both the intact and TH4 source meshes.
    "Object490_Hull01": (("object490_cannonbase_object490_2a73_damaged",
                          "object490_cannon_2a73_damaged", "Cannon", "Cannon", "object490_seam"),),
    "Khrizantema-9P157-2_Hull01": tuple(
        (skirt, "khrizantema--khrizantema_damaged", "SideSkirts", "Hull", "rear_fitting")
        for skirt in ("khrizantema_sideskirt01_hull_damaged",
                      "khrizantema_sideskirt01_radar_hull_damaged")),
    **{tag + "_Hull01": (
        ("challenger2_cage01_turret_challenger2", "challenger2_applique_turret_challenger2_damaged",
         "ERA", "ERA", "challenger_sheet"),) for tag in ("Challenger2", "Challenger2-BTN")},
    # The very same wheel triangles were also merged into the Hull slot.
    # Prefer the actual wheel chart on those corners.
    **{tag + "_Hull01": ((body, _SUSPENSION, "Hull", "Wheels", False),)
       for tag, body in (("M8", "m8--m8_damaged"), ("M8-BTN", "m8--m8_damaged"),
                         ("ZTQ-15", "ztq-15--ztq-15_damaged"), ("AMX-10RCR", "amx-10-rcr--amx-10-rcr_damaged"),
                         ("AS-90", "as-90--as-90_damaged"))},
    "VT-5_Hull01": (
        ("vt-5--vt5_damaged", _SUSPENSION, "Hull", "Wheels", False),
        ("cannonbase_skinned", "vt-5_turret_vt5_damaged", "Cannon", "Cannon", False),
        *((f"vt-5_era{n:02}_hull_broken", "vt-5--vt5_damaged", "ERA", "Hull", False)
          for n in range(1, 11))),
    "ZTL-11_Hull01": (
        ("ztl-11--ztl-11_damaged", _SUSPENSION, "Hull", "Wheels", False),
        ("cannonbase_skinned", "ztl-11_cannon_damaged", "Cannon", "Cannon", False)),
    "K-153_Hull01": (("k153_cannonbase_damaged", "k153_turret_damaged", "Cannon", "Cannon", False),),
    "M1-TTB_Hull01": (("m1-ttb_cannonbase_ttb_damaged", "m1-ttb_turret_ttb_damaged", "Turret", "Turret", False),),
    "T-80BVM_Hull01": (
        ("t-80bvm_cannonbase_machinegun_machinegun_damaged", "t-80bvm_cannonbase_machinegun_upgrade_damaged",
         "Machinegun", "Cannon", False),),
    # Whole loose meshes were repacked into the damaged slots. In these
    # exact pairs UVs changed, but all three oriented positions are retained.
    "Leclerc-AZUR_Hull01": (
        ("leclerc_smokecaps_turret_leclerc", "leclerc_turret_leclerc_damaged", "Turret", "Turret", True),),
    **{f"{vid}_Hull01": (
        ("leopard2a6_detachparts02_hull", "leopard2a6--leopard2a6_damaged", "Hull", "Hull", True),)
       for vid in ("Leopard2A6", "Leopard2A6-BTN")},
    "NGAFV_Hull01": (
        ("ngafv_detachparts_hull_damaged", "ngafv_bp5parts_hull_damaged", "Hull", "Hull", False),),
    "BMP-Kurganets-25_Hull01": (
        ("kurganec25epocha_cannon02", "kurganec25_turret02_damaged", "Turret", "Turret", False),
        ("kurganec25epocha_cannon03", "kurganec25_turret02_damaged", "SideSkirts", "Turret", False),
        ("kurganec25_sideskirt_hul_damaged", ("kurganec25_detachparts_hull",
                                             "kurganec25_aps_hull_broken", "kurganec25_era03_hull_broken",
                                             "kurganec25_era04_hull_broken"),
         "SideSkirts", "ERA", False),),
    "MMEV_Hull01": (
        ("m1128_detachparts02_hull_damaged", "m1128--strykermgs_damaged", "SideSkirts", "Hull", False),),
    "Derivatsiya-2S38_Hull01": (
        ("derivatsiya_aps_turret_derivatsiya_broken", "derivatsiya_turret_derivatsiya-2s38_damaged",
         "APS", "Turret", False),
        ("derivatsiya_aps_turret_derivatsiya_broken", "derivatsiya_turret_derivatsiya-2s38_damaged",
         "Glass", "Glass", False)),
    "Leopard2-Pz87-140_Hull01": (
        ("leopard2_detachparts02_hull_damaged", "leopard2_pz87_detachparts_hull_damaged", "Hull", "ERA", False),
        ("leopard2_detachparts02_hull_damaged", "leopard2_pz87_detachparts_hull_damaged", "Glass", "Glass", "pz_glass"),
        ("leopard2_pz87_detachparts_hull_damaged", "leopard2--leopard2pz87", "ERA", "Hull", False)),
    "BM-Oplot_Hull01": (
        ("bm-oplot_cage01_turret_bm-oplot_damaged", "bm-oplot_turret_bm-oplot_damaged", "Cage", "Turret", False),
        ("bm-oplot_era11_hull_broken", "bm-oplot--bm-oplot_damaged", "Applique", "Hull", False)),
    "BMP-2M_Hull01": (
        ("bmp-2m_applique02_hull_cage", "bmp-2m--bmp-2m_damaged", "Hull", "Hull", False),),
    "Stridsvagn2000_Hull01": (
        ("cannon_skinned", "strv2000_cannon_npzk-140_damaged", "Cannon", "Cannon", "strv_v"),),
    **{vehicle + "_Hull01": tuple((s, src, "Wheels", "Wheels", False) for s in _SUSPENSION)
       for vehicle, src in (
           ("Abrams-AGDS", "m1a1--m1a1_damaged"),
           ("RST-V-Shadow", "shadow--tow_damaged"),
           ("T-15", "t-15--t-15-hifv_damaged"),
           ("T-15-Kinzhal", "t-15--t-15-hifv_damaged"))},
    "Type10_Hull01": (
        ("type10_era01_hull", "type10--type10_damaged", "NERA_Hull_Prestine", "Hull", False),
        ("type10_era03_hull", "type10--type10_damaged", "NERA_Hull_Prestine", "Hull", False),
        *((f"type10_era{i:02d}_turret", "type10_turret_type10_damaged",
           "NERA_Turret_Prestine", "Turret", False) for i in range(1, 12))),
    "ZTZ-100_Hull01": (
        ("ztz-100_turret02", "ztz-100_turret_damaged", "Turret_UV2", "Turret_UV2", "tile_u"),),
    # Keep the matching wheel chart on the separate CHRs, rather than the
    # same triangles folded into the unrelated hull material.
    **{k: (("bmpt-72--bmpt-72_damaged", _SUSPENSION, "Hull", "Wheels", False),)
       for k in ("BMPT-72_Hull01", "BMPT-72-BTN_Hull01")},
    "KornetEM_Hull01": (
        ("kornet-em_hatch", "kornet-em_cannon_damaged", "Cannon", "Cannon", False),),
    "AFT-10_Hull01": (
        ("cannonbase_skinned", "aft-10_turret_aft-10_damaged", "Cannon", "Turret", False),),
    "AMPV-30_Hull01": tuple(
        (s, "ampv-30--ampv-30_damaged", "Wheels", "Wheels", True) for s in _SUSPENSION),
    "Challenger2-140_Hull01": (
        *((s, _CHALLENGER_SUSPENSION["Challenger2-140_Hull01"], "Wheels", "Hull", True) for s in _SUSPENSION),
        ("challenger2b-140_cage01_hull", "challenger2b-140_applique01_hull_damaged", "ERA", "ERA", False),
        ("cage_hull_skinned", "challenger2b-140_applique01_hull_damaged", "ERA", "ERA", False)),
    "Challenger2-SFII_Hull01": tuple(
        (s, _CHALLENGER_SUSPENSION["Challenger2-SFII_Hull01"], "Wheels", "Hull", True) for s in _SUSPENSION),
    # A few near-identical UVs land on opposite sides of the fast hash
    # boundary. Recheck these known source pairs with the spatial matcher;
    # do not relax the per-corner UV tolerance or the orientation test.
    "CATTB_Hull01": (
        ("cattb--cattb_detachparts_hull", "cattb--cattb_damaged", "Hull", "Hull", False),),
    "M8-MGM-166_Hull01": (
        ("suspension_right", "m8--m8_damaged", "Wheels", "Hull", False),),
    "Merkava-IVM_Hull01": (
        ("door_skinned", "merkava4--merkava4_damaged", "Hull", "Hull", False),
        ("merkava4m_sideskirt09_hull", "merkava4m_applique01_hull_damaged", "Applique", "Applique", False),
        ("merkava4m_sideskirt11_hull", "merkava4m_applique01_hull_damaged", "Applique", "Applique", False)),
    "Object640-NoSkin_Hull01": (
        ("object640_aps_turret_object640_broken", "object640_turret_object640_damaged",
         "APS", "Turret", False),),
    "KF41_Hull01": (
        ("kf41_sight_commander_damaged", "kf41_turret_damaged", "APS", "Turret", False),
        ("kf41_sight_commander_damaged", "kf41_turret_damaged", "Glass", "Glass", False)),
    "Leopard2A7-140_Hull01": (
        # Retain the dedicated module chart on the shared solid panels.
        # Do not combine the independently masked glass surfaces.
        ("leopard2a7_detachparts_turret_leopard2a7-140_damaged",
         "leopard2a7_applique01_turret_leopard2a7-140_damaged", "Turret", "Applique", True),),
    "Object195_Hull01": (
        ("object195_cannonbase_object195", "object195_cannon_object195_damaged",
         "Cannon", "Cannon", False),
        ("suspension_left", "object195--object195_damaged", "Wheels", "Wheels", False),
        ("sideskirts_skinned", "object195_sideskirts_hull_damaged", "SideSkirts", "SideSkirts", False),
        ("object195_cannon_object195-30mm", "object195_turret_object195_damaged", "Turret", "Turret", False)),
    "Abrams-X_Hull01": (
        ("abramsx_aps_turret", "abramsx_turret_damaged", "APS", "Turret", False),),
    "Borsuk-IFV_Hull01": (
        ("borsuk-ifv_aps_soft_damaged", "borsuk-ifv_turret_damaged", "Gear", "Turret", False),
        ("borsuk-ifv_aps_soft_damaged", "borsuk-ifv_turret_damaged", "Glass", "Glass", False)),
    "EMBT_Hull01": (
        ("embt_sideskirt_hull", "embt--embt_damaged", "SideSkirts", "Hull", False),),
    "Namer-IFV_Hull01": (
        ("chain_skinned", "namer--namer_damaged", "Hull", "Hull", False),),
}


_INTACT_EMBEDDED["FV101-90_Hull01"] = _INTACT_EMBEDDED["FV101-Kastet_Hull01"]
_EMBEDDED["FV101-90_Hull01"] = _EMBEDDED["FV101-Kastet_Hull01"]
# Same damaged CGA, suspension and hull cage; each rule requires both
# matching source stems and coincident surfaces. Keep legacy rules as fallback.
for _ch2_tag in ("Challenger2_Hull01", "Challenger2-BTN_Hull01"):
    _EMBEDDED[_ch2_tag] += _EMBEDDED["Challenger2-140_Hull01"]
_INTACT_SURFACE_PARENTS.update({
    "object155_detachparts_turret_object155": "turret",
    "object155_turret_t-55": "turret",
    "object155_turret_t-55_kpz": "turret",
    "tiran6_tiranprops_turret": "turret",
    "tiran6_stockparts_turret": "turret",
    "t-62_detachparts_turret": "turret",
    "t-62_turret_t-62": "turret",
    "t-62m_applique_hull": "hull_armor_spaced_stock01",
    "t-62m_applique_turret": "turret_armor_spaced_stock01",
    "type80_applique01_hull": "hull_armor_spaced_stock01",
})
_INTACT_EMBEDDED.update({
    **{tag: tuple(("object155_detachparts02_hull", "object155_detachparts01_hull", slot, slot, False)
                  for slot in ("Hull", "Gear")) + tuple(
                      ("object155_detachparts_turret_object155",
                       ("object155_turret_t-55", "object155_turret_t-55_kpz"), slot, slot, False)
                      for slot in ("Hull", "Glass", "Decals"))
       for tag in ("T-55_Hull01", "T-55-Enigma_Hull01")},
    "T-62_Hull01": (
        ("t-62_detachparts_turret", "t-62_turret_t-62", "Turret", "Turret", "t62_uv"),),
    "Tiran6_Hull01": (
        ("t-62_detachparts_turret", ("t-62_turret_t-62", "tiran6_tiranprops_turret"),
         "Turret", "Turret", "t62_uv"),
        ("tiran6_stockparts_turret", "tiran6_tiranprops_turret", "TiranProps", "TiranProps", False),
        ("tiran6_stockparts_turret", "t-62_detachparts_turret", "Turret", "Turret", "t62_uv")),
    "Type74_Hull01": (("type74_detachparts01_hull", "type74--type74", "Hull", "Hull", False),),
    "T-62M_Hull01": (
        ("t-62_detachparts_hull", "t-62m_applique_hull", "Hull", "Hull", False),
        ("t-62_detachparts_hull", "t-62m_applique_hull", "Gear", "Gear", False),
        ("t-62_detachparts_turret", ("t-62m_applique_turret", "t-62_turret_t-62"), "Turret", "Turret", "t62_uv")),
    "Type80-II_Hull01": (("type80_applique01_hull", "type80--type80", "SideSkirts", "SideSkirts", False),),
    "LAV-150-90_Hull01": (
        ("object001", "lav-150-90--lav-300", "Hull", "Hull", False),
        ("object001", "lav-150-90--lav-300", "Glass_emissive", "Glass_emissive", "coincident_chart")),
})
_EMBEDDED.update({
    "Tiran6_Hull01": (
        ("t-62_detachparts_hull_damaged", "t-62--t-62_damaged", "Hull", "Hull", False),
        ("tiran6_stockparts_turret", "tiran6_tiranprops_turret_damaged", "Render 1", "Render 1", False)),
    "T-55_Hull01": tuple(("object155_detachparts_turret_object155_damaged",
                           "object155_turret_t-55_damaged", slot, slot, False)
                          for slot in ("Hull", "Glass")),
    "T-62_Hull01": (("t-62_detachparts_hull_damaged", "t-62--t-62_damaged", "Hull", "Hull", False),),
    "XM247_Hull01": (("xm247_detachparts_hull_damaged", "m48--xm247_damaged", "Guns", "Guns", False),),
    "M60A1_Hull01": (("m60a3_detachparts01_hull", "m60a3--m60a3_damaged", "Hull", "Hull", False),),
    "T-62M_Hull01": (("t-62_detachparts_hull_damaged", "t-62--t-62_damaged", "Hull", "Hull", False),),
    "Type80-II_Hull01": (("type80_applique01_hull_damaged", "type80--type80_damaged", "SideSkirts", "SideSkirts", False),),
    "LAV-150-90_Hull01": (
        ("object001", "lav-150-90--lav-300_damaged", "Hull", "Hull", False),
        ("object001", "lav-150-90--lav-300_damaged", "Glass", "Glass", "coincident_chart")),
})


def _matched_triangles(positions, uv, ref_positions, ref_uv, repacked):
    """Check all three corners, orientation and (unless repacked) UVs.

    A 4 mm grid is used only to shortlist centroids. Search both adjacent
    half-cells on each axis. Final distances use the original coordinates.
    """
    match = np.zeros(len(positions), dtype=bool)
    eps = .002
    grid = defaultdict(list)
    cells = np.floor(ref_positions.mean(axis=1) / (2 * eps)).astype("i")
    for index, key in enumerate(cells.tolist()):
        grid[tuple(key)].append(index)

    centers = positions.mean(axis=1)
    lows = np.floor((centers - eps) / (2 * eps)).astype("i").tolist()
    highs = np.floor((centers + eps) / (2 * eps)).astype("i").tolist()
    pairs = []
    for i, (lo, hi) in enumerate(zip(lows, highs)):
        for x in range(lo[0], hi[0] + 1):
            for y in range(lo[1], hi[1] + 1):
                for z in range(lo[2], hi[2] + 1):
                    candidates = grid.get((x, y, z))
                    if candidates and len(candidates) <= 512:
                        pairs.extend((i, j) for j in candidates)
    for start in range(0, len(pairs), 32768):
        a, b = np.asarray(pairs[start:start+32768], dtype=np.int64).T
        source = positions[a]
        target = ref_positions[b]
        n = np.cross(source[:, 1]-source[:, 0], source[:, 2]-source[:, 0])
        m = np.cross(target[:, 1]-target[:, 0], target[:, 2]-target[:, 0])
        aligned = (n*m).sum(1) > .98 * np.linalg.norm(n, axis=1) * np.linalg.norm(m, axis=1)
        for shift in (0, 1, 2):
            delta = source - np.roll(target, shift, axis=1)
            ok = aligned & ((delta * delta).sum(2).max(1) <= eps ** 2)
            if repacked in ("kastet_uv", "kastet_tool"):
                ok &= np.abs(delta).max(axis=(1, 2)) <= 1e-6
                if repacked == "kastet_uv":
                    ok &= np.abs(uv[a] - np.roll(ref_uv[b], shift, axis=1)).max((1, 2)) <= 1e-5
            elif repacked in ("coincident_chart", "shared_glass", "c13_skin"):
                # Same material, separate exports with repacked UV islands.
                # All three corners and the orientation must coincide.
                ok &= np.abs(delta).max(axis=(1, 2)) <= 1e-5
            elif repacked in ("fv_kit", "fv_gear"):
                # The dedicated base parts retain the stock UV islands.
                # Only remove their second copy on the kit / damaged shell.
                limit = .0001 if repacked == "fv_kit" else .000001
                ok &= (delta * delta).sum(2).max(1) <= limit ** 2
            elif repacked == "rear_fitting":
                # Closed, disconnected island repeated on the skirt's own
                # chart. Require coincident world corners on both copies.
                ok &= (delta * delta).sum(2).max(1) <= 1e-12
            elif repacked == "object490_seam":
                ok &= (delta * delta).sum(2).max(1) <= 1.e-12
                difference = np.abs(uv[a] - np.roll(ref_uv[b], shift, axis=1)).max(axis=2)
                ok &= ((difference <= 1.e-6).sum(axis=1) == 2)
                ok &= np.abs(difference.max(axis=1) - .01099437) < 1.e-6
            elif repacked == "challenger_sheet":
                # Same damaged ERA material, small rounding differences in
                # the CGF streams. This is only a comparison, never a UV edit.
                ok &= (delta * delta).sum(2).max(1) <= 1e-6
                ok &= np.abs(uv[a] - np.roll(ref_uv[b], shift, axis=1)).max((1, 2)) <= .00035
            elif repacked == "pz_glass":
                # The two authored Illum slots share all seven maps. Only
                # identical physical corners on this chart may have UV drift.
                ok &= (delta * delta).sum(2).max(1) <= 1e-10
                ok &= np.abs(uv[a] - np.roll(ref_uv[b], shift, axis=1)).max((1, 2)) <= .006
            elif repacked == "strv_v":
                # UV island rescaled between the CHR and damaged CGF. This
                # is only a correspondence test, never a UV edit.
                chart = uv[a].copy()
                chart[:, :, 1] = chart[:, :, 1] * .99852238 - .00196945
                ok &= np.abs(chart - np.roll(ref_uv[b], shift, axis=1)).max((1, 2)) <= 4e-6
            elif repacked == "t62_uv":
                # One chart is quantized to four decimals. Compare the 130
                # turret and 162 applique faces without editing their UVs.
                ok &= np.abs(delta).max((1, 2)) <= 1e-5
                ok &= np.abs(uv[a] - np.roll(ref_uv[b], shift, axis=1)).max((1, 2)) <= .0000501
            elif repacked == "tile_u":
                # One complete U tile on this specific repeating atlas.
                # A single shift must agree at all three corners.
                duv = uv[a] - np.roll(ref_uv[b], shift, axis=1)
                duv[:, :, 0] -= np.rint(duv[:, :1, 0])
                ok &= np.abs(duv).max(axis=(1, 2)) <= 1e-5
            elif not repacked:
                ok &= (np.abs(uv[a] - np.roll(ref_uv[b], shift, axis=1)).max(axis=(1, 2)) <= 1e-5)
            match[a[ok]] = True
    return match


# Only these static nodes repeat another mesh in the same rest frame.
# Require an identical material instance, winding, coordinates and UVs.
# Counts constrain the edit to the verified source revision.
_STATIC_SHEETS = {
    "AMPV-30_Hull01": (
        ("ampv-30--ampv-30", "hull_lattice", "ampv-30--ampv-30", "hull", "turret", 7, 47, 7),
    ),
    "EMBT_Hull01": tuple(
        ("embt_lattice", f"g_hull_lattice00{i}", "embt_lattice", "g_hull_lattice006", "lattice", 52, 52, 52)
        for i in (7, 8, 9)
    ),
    "M2020_Hull01": tuple(
        ("cheonma(m2020)_sideskirt", "g_sideskirt", "cheonma(m2020)--cheonma(m2020)", "hull", slot, count, base, shared)
        for slot, count, base, shared in (
            ("hull", 4175, 4175, 4175), ("glass clear", 4, 4, 4), ("glass", 44, 132, 4)
        )
    ),
}


def _identical_corners(row, ref):
    """Match cyclic permutations only. Keep reversed faces and distinct UV islands."""
    def corners(r):
        idx = r["indices"]
        data = np.concatenate((r["xyz"], r["uv"]), axis=1).astype("<f4")[idx]
        data[data == 0] = 0  # normalise signed zero
        normal = r["normals"] @ r["basis"].T
        normal /= np.maximum(np.linalg.norm(normal, axis=1, keepdims=True), 1e-12)
        return data, normal[idx]

    a, na = corners(row)
    b, nb = corners(ref)
    if a.shape == b.shape and np.array_equal(a, b):
        return ((na * nb).sum(axis=2) >= .9999).all(axis=1)
    index = defaultdict(list)
    for shift in range(3):
        for tri, n in zip(np.roll(b, shift, axis=1), np.roll(nb, shift, axis=1)):
            index[tri.tobytes()].append(n)
    return np.asarray([any(np.all((n * m).sum(axis=1) >= .9999)
                           for m in index.get(t.tobytes(), ())) for t, n in zip(a, na)], dtype=bool)


def _static_sheet_masks(tag, rows, cuts):
    rules = _STATIC_SHEETS.get(tag)
    if not rules:
        return
    groups = defaultdict(list)
    uses = Counter()
    for row in rows:
        part = row["part"]
        uses[Path(part.glb_path), row["mesh"], row["prim"]] += 1
        if (part.has_skinning or part.explicit_placement or part.attach_transform is not None
                or (part.category != "main" and part.parent_node != "hull")
                or row.get("normals") is None):
            continue
        slot = row["key"].rsplit("__", 1)[-1].lower()
        groups[Path(part.source_path).stem.lower(), row.get("node_name"), slot].append(row)
    for name, node, ref_name, ref_node, slot, size, ref_size, common in rules:
        targets = groups.get((name, node, slot), ())
        refs = groups.get((ref_name, ref_node, slot), ())
        if len(targets) != 1 or len(refs) != 1:
            continue
        row, ref = targets[0], refs[0]
        path = Path(row["part"].glb_path)
        key = row["mesh"], row["prim"]
        if (uses[path, *key] != 1 or row["key"] != ref["key"]
                or len(row["indices"]) != size or len(ref["indices"]) != ref_size):
            continue
        mask = _identical_corners(row, ref)
        if int(mask.sum()) == common:
            cuts[path][key] = mask


def _embedded_masks(tag, rows, cuts, *, intact=False):
    rules = (_INTACT_EMBEDDED if intact else _EMBEDDED).get(tag)
    if not rules:
        return
    groups = defaultdict(list)
    occurrences = Counter()
    agreed = {}
    for r in rows:
        name = Path(r["part"].source_path).stem.lower()
        occurrences[Path(r["part"].glb_path), r["mesh"], r["prim"]] += 1
        if intact:
            part = r["part"]
            anchor = _INTACT_SURFACE_PARENTS.get(name, "hull")
            if tag == "M60A3_Hull01":
                # Stock M60A3 uses different sockets than SLEP. The active ERA
                # substitution owns the shared surface, not the whole assembly.
                anchor = {"m60a3_detachparts_turret_m60a3": "turret",
                          "m60a3_detachparts_era_turret_m60a3": "turret_misc"}.get(name,anchor)
            cdf_turret = (tag == "T-62_Hull01" and name == "t-62_detachparts_turret"
                          and part.parent_node == "turret")
            if (part.has_skinning or part.explicit_placement
                    or (part.attach_transform is not None and not cdf_turret)
                    or (part.category != "main" and part.parent_node != anchor)):
                continue
        groups[name, r["key"].rsplit("__", 1)[-1].lower()].append(r)
    for own, base, src_name, dst_name, repacked in rules:
        targets = base if isinstance(base, tuple) else (base,)
        slots = dst_name if isinstance(dst_name, tuple) else (dst_name,)
        refs = [row for name in targets for slot in slots for row in groups.get((name, slot.lower()), ())]
        if not refs:
            continue
        for r in groups.get((own, src_name.lower()), ()):
            path = Path(r["part"].glb_path)
            key = r["mesh"], r["prim"]
            indices = r["indices"]
            combined = np.zeros(len(indices), dtype=bool)
            for ref in refs:
                other = Path(ref["part"].glb_path)
                if repacked in ("challenger_sheet", "coincident_chart") and r["key"] != ref["key"]:
                    continue
                if path == other:
                    continue
                ix = ref["indices"]
                cut = cuts.get(other, {}).get((ref["mesh"], ref["prim"]))
                if cut is not None:
                    ix = ix[~cut]
                if repacked == "object490_seam":
                    if (len(indices) != 1364 or len(ix) != 16 or len(ref["indices"]) != 722
                            or r["key"] != ref["key"] or len(refs) != 1
                            or any(p.explicit_placement or p.attach_transform is not None
                                   for p in (r["part"], ref["part"]))):
                        continue
                if len(ix):
                    combined |= _matched_triangles(
                        r["xyz"][indices], r["uv"][indices], ref["xyz"][ix], ref["uv"][ix], repacked)
            if repacked == "object490_seam" and combined.sum() != 16:
                combined[:] = False
            if repacked == "t62_uv":
                expected = ((62, 62) if own == "tiran6_stockparts_turret" else
                            (992, {"T-62_Hull01": 130, "Tiran6_Hull01": 332}.get(tag, 292)))
                if (len(indices), int(combined.sum())) != expected:
                    combined[:] = False
            if repacked in ("kastet_uv", "kastet_tool"):
                counts = ((len(indices), len(refs[0]["indices"]), int(combined.sum()))
                          if len(refs) == 1 else ())
                expected = {(98, 98, 98)} if repacked == "kastet_tool" else {
                    (156, 2687, 156), (1208, 2687, 240), (615, 13996, 249)}
                if counts not in expected:
                    combined[:] = False
            if repacked in ("fv_kit", "fv_gear"):
                expected = (4232, 222) if repacked == "fv_kit" else (18530, 134)
                if (len(indices), int(combined.sum())) != expected:
                    combined[:] = False
            if repacked == "shared_glass" and (len(indices) != 20 or not combined.all()):
                combined[:] = False
            if repacked == "c13_skin" and (len(indices), int(combined.sum())) not in {
                    (526, 74), (587, 50)}:
                combined[:] = False
            if repacked == "rear_fitting" and combined.any():
                # The 34 faces form an isolated island of 24 positions. An
                # unrelated seam or a partial contact must stay untouched.
                used = indices[combined]
                if (len(used) != 34 or len(np.unique(r["xyz"][used.ravel()], axis=0)) != 24
                        or np.intersect1d(used, indices[~combined]).size):
                    combined[:] = False
            agreed.setdefault((path, *key), []).append(combined)
    # One converted file can have multiple placements. A face must be
    # covered in every one of them before changing the shared index stream.
    for instance, masks in agreed.items():
        if len(masks) != occurrences[instance]:
            continue
        mask = np.logical_and.reduce(masks)
        if not mask.any() or mask.sum() < min(4, len(mask)):
            continue
        path, mesh, prim = instance
        cuts[path][mesh, prim] = mask | cuts[path].get((mesh, prim), False)


def _sheet(tag: str, key: str) -> str:
    name = key.lower()
    for names in _SAME_SHEET.get(tag, ()):
        if name in names:
            return names[0]
    return name


def _uv_keys(uv: np.ndarray) -> np.ndarray:
    # A shortlist only. Always verify all three position/UV pairs afterwards.
    codes = np.ascontiguousarray(np.rint(uv.astype(np.float64) * 100000).astype("<i4"))
    return np.sort(codes.view("<u8").reshape(-1, 3), axis=1).view("V24").ravel()


def _covered_faces(
    xyz: np.ndarray, uv: np.ndarray, centers: np.ndarray, keys: np.ndarray,
    reference: tuple[np.ndarray, ...],
) -> np.ndarray:
    """Require matching winding, UV correspondence and all three world points."""
    other, tex, other_centers, ordered, lookup = reference
    out = np.zeros(len(xyz), dtype=bool)
    left = np.searchsorted(ordered, keys)
    count = np.searchsorted(ordered, keys, side="right") - left
    # The Centauro sheet repeats a single UV triangle 246 times. Limit work
    # on collapsed input without excluding those spatially separate copies.
    count[count > 512] = 0
    hits = np.flatnonzero(count)
    if not len(hits):
        return out
    if len(hits) > 1 and count[hits].sum() > 262144:
        for chunk in np.array_split(hits, 2):
            out[chunk] = _covered_faces(xyz[chunk], uv[chunk], centers[chunk], keys[chunk], reference)
        return out
    offsets = count[hits]
    local = np.repeat(hits, offsets)
    where = np.arange(len(local)) + np.repeat(left[hits] - (offsets.cumsum() - offsets), offsets)
    remote = lookup[where]
    # Half precision source coordinates, sampled against full-precision CHR
    # positions. Threshold applies in metres and is never an alignment offset.
    eps = 0.002
    close = np.max(np.abs(centers[local] - other_centers[remote]), axis=1) <= eps
    local, remote = local[close], remote[close]
    if not len(local):
        return out
    a, b = xyz[local], other[remote]
    normal_a = np.cross(a[:, 1] - a[:, 0], a[:, 2] - a[:, 0])
    normal_b = np.cross(b[:, 1] - b[:, 0], b[:, 2] - b[:, 0])
    facing = (normal_a * normal_b).sum(axis=1) >= 0
    local, remote = local[facing], remote[facing]
    for shift in (0, 1, 2):
        delta = xyz[local] - np.roll(other[remote], shift, axis=1)
        same = (np.square(delta).sum(axis=2).max(axis=1) <= eps ** 2)
        same &= (np.abs(uv[local] - np.roll(tex[remote], shift, axis=1)).max(axis=(1, 2)) <= 1e-5)
        out[local[same]] = True
    return out


def _priority(row: dict[str, Any]) -> tuple[int, int]:
    part = row["part"]
    stem = Path(part.source_path).stem.lower()
    rank = 0 if part.category == "main" else 1 if stem.endswith(("_damaged", "_destroyed")) else 2
    return rank, -len(row["indices"])


def _overlays(tag: str, rows: list[dict[str, Any]]) -> dict[Path, dict[tuple[int, int], np.ndarray]]:
    """Generate masks by rendered primitive, including only independent instances."""
    refs = defaultdict(list)
    cuts = defaultdict(dict)
    instances = Counter((Path(r["part"].glb_path), r["mesh"], r["prim"]) for r in rows)
    for row in sorted(rows, key=_priority):
        part = row["part"]
        path = Path(part.glb_path)
        ix = row["indices"]
        if not len(ix):
            continue
        sheet = _sheet(tag, row["key"])
        xyz, uv = row["xyz"][ix], row["uv"][ix]
        low, high = xyz.min(axis=(0, 1)), xyz.max(axis=(0, 1))
        centers = xyz.mean(axis=1)
        keys = _uv_keys(uv)
        mask = np.zeros(len(ix), dtype=bool)
        mesh, prim = row["mesh"], row["prim"]
        if instances[path, mesh, prim] == 1:
            for rpath, rmesh, lo, hi, data in refs[sheet]:
                if path == rpath and mesh == rmesh:
                    continue
                if np.any(high + 0.002 < lo) or np.any(hi + 0.002 < low):
                    continue
                if tag in _CORNER_AUDITED:
                    # Limit the slower spatial check to the shared region.
                    # Use placed coordinates, never mesh or object names alone.
                    take = np.flatnonzero(~mask & (centers >= lo - .002).all(axis=1)
                                          & (centers <= hi + .002).all(axis=1))
                    other = np.flatnonzero((data[2] >= low - .002).all(axis=1)
                                           & (data[2] <= high + .002).all(axis=1))
                    if len(take) and len(other):
                        mask[take] |= _matched_triangles(
                            xyz[take], uv[take], data[0][other], data[1][other], False)
                else:
                    mask |= _covered_faces(xyz, uv, centers, keys, data)
                if mask.all():
                    break
        if mask.sum() < min(4, len(mask)):
            mask[:] = False
        if mask.any():
            cuts[path][mesh, prim] = mask
        if not mask.all():
            keep = ~mask
            order = np.argsort(keys[keep])
            data = (xyz[keep], uv[keep], centers[keep], keys[keep][order], order)
            refs[sheet].append((path, mesh, low, high, data))
    _embedded_masks(tag, rows, cuts)
    return cuts


def _append_indices(doc, binary, accessor, indices):
    from .preview_builder import _pad4
    record = dict(doc["accessors"][accessor])
    if record["componentType"] not in (5121, 5123, 5125) or "sparse" in record:
        raise ValueError("Unsupported index layout in converted wreck")
    blob = indices.astype({5121: "u1", 5123: "<u2", 5125: "<u4"}[record["componentType"]]).tobytes()
    binary.extend(b"\0" * (-len(binary) % 4))
    record.update(bufferView=len(doc["bufferViews"]), byteOffset=0, count=int(indices.size),
                  min=[int(indices.min())], max=[int(indices.max())])
    doc["bufferViews"].append(dict(buffer=0, byteOffset=len(binary), byteLength=len(blob), target=34963))
    binary.extend(_pad4(blob))
    doc["accessors"].append(record)
    return len(doc["accessors"]) - 1


def _trim_converted(path: Path, cuts: dict[tuple[int, int], np.ndarray]) -> None:
    from .preview_builder import _read_glb, _read_accessor_array, _pad4

    doc, raw = _read_glb(path)
    binary = bytearray(_pad4(raw))
    for j, mesh in enumerate(doc["meshes"]):
        kept = []
        for k, prim in enumerate(mesh["primitives"]):
            cut = cuts.get((j, k))
            if cut is None:
                kept.append(prim)
                continue
            if cut.all():
                continue
            accessor = prim["indices"]
            index = _read_accessor_array(doc, raw, accessor).reshape(-1, 3)[~cut].reshape(-1)
            prim["indices"] = _append_indices(doc, binary, accessor, index)
            kept.append(prim)
        mesh["primitives"] = kept
    remap = {j: k for k, j in enumerate(j for j, m in enumerate(doc["meshes"]) if m["primitives"])}
    for nd in doc["nodes"]:
        if "mesh" in nd:
            old = nd.pop("mesh")
            if old in remap:
                nd["mesh"] = remap[old]
    doc["meshes"] = [doc["meshes"][j] for j in remap]
    if not doc["meshes"]:
        raise ValueError("Cannot save empty mesh bundle")
    _write_converted(path, doc, binary)


def _write_converted(path, doc, binary):
    from .preview_builder import _pad4
    doc["buffers"][0]["byteLength"] = len(binary)
    js = _pad4(json.dumps(doc, separators=(",", ":"), ensure_ascii=False).encode(), b" ")
    path.write_bytes(struct.pack("<4sIII4s", b"glTF", 2, 28 + len(js) + len(binary), len(js), b"JSON")
                     + js + struct.pack("<I4s", len(binary), b"BIN\0") + binary)


def _agds_surviving_island(geometry: Any, source_dir: Path, work_dir: Path) -> dict[str, int]:
    """The original CGF combines two sides. The damaged parent keeps one.

    Match the actual asset pair, then check the converted topology before
    changing either the index stream or its frame. The matrix is from the
    602 UV-matched parent faces (903 held-out corners within 1.17 mm).
    """
    from .preview_builder import _read_glb, _read_accessor_array

    root = "objects/vehicles/mbt/m1a1/"
    overlay = root + "m1a1_smokecaps_turret_agds.cgf"
    parent = root + "m1a1_turret_agds_damaged.cgf"
    chosen = [p for p in geometry.parts if p.visible and p.source_path == overlay]
    if len(chosen) != 1 or not any(p.visible and p.source_path == parent for p in geometry.parts):
        return {}
    part = chosen[0]
    path = Path(part.glb_path)
    if (part.explicit_placement or part.attach_transform is not None or part.parent_node != "smoke_caps"
            or not path.resolve().is_relative_to(work_dir.resolve())
            or sum(Path(p.glb_path) == path for p in geometry.parts) != 1):
        return {}
    for name, digest in (
        (parent, "08c2b6a5fe36961a04079fb90b276802b9c3aca8c7185db54398c6f9b42d4752"),
        (overlay, "2e7c3a00446763663c27cd55110bc9a8b1101da6c6c5931f90c0c9a66477917b"),
    ):
        source = source_dir / name
        if not source.is_file() or hashlib.sha256(source.read_bytes()).hexdigest() != digest:
            return {}
    doc, buf = _read_glb(path)
    if len(doc["meshes"]) != 1 or len(doc["meshes"][0]["primitives"]) != 1:
        return {}
    prim = doc["meshes"][0]["primitives"][0]
    if "indices" not in prim or prim.get("mode", 4) != 4:
        return {}
    triangles = _read_accessor_array(doc, buf, prim["indices"]).reshape(-1, 3)
    positions = _read_accessor_array(doc, buf, prim["attributes"]["POSITION"])
    x = positions[triangles, 0]
    remove = (x < 0).all(axis=1)
    if len(triangles) != 408 or remove.sum() != 204 or not (x[~remove] > 0).all():
        return {}
    _trim_converted(path, {(0, 0): remove})
    part.attach_transform = [
        0.999999911, -0.000387649, 0.000165082, -0.004771292,
        0.000280688, 0.905126567, 0.425142117, 0.182382574,
        -0.000314226, -0.425142032, 0.905126595, 1.954200091,
        0.0, 0.0, 0.0, 1.0,
    ]
    part.explicit_placement = True
    return {part.part_id: int(remove.sum())}


def _collapsed_reverse_pairs(xyz, ix):
    """Zero-area triangles with a second, oppositely wound copy of the same indices."""
    mask = np.zeros(len(ix), dtype=bool)
    a, b, c = xyz[ix].transpose(1, 0, 2)
    flat = np.flatnonzero((np.cross(b - a, c - a) == 0).all(axis=1))
    pairs = defaultdict(list)
    for n in flat:
        face = ix[n]
        if len(set(face)) == 3:
            pairs[tuple(sorted(face))].append(n)
    for copies in pairs.values():
        if len(copies) == 2:
            left, right = (np.roll(ix[n], -np.argmin(ix[n])) for n in copies)
            if np.array_equal(left, right[[0, 2, 1]]):
                mask[copies] = True
    return mask


def _seongun_suspension_mask(rows, cuts, source_dir):
    """Keep the two UV-mapped copies of the 62 suspension islands in the wreck."""
    root = "objects/vehicles/mbt/seongun-915/"
    names = ("seongun-915--seongun-915_damaged.cga", "suspension_left.chr", "suspension_right.chr")
    found = []
    for name, count, parent in zip(names, (1352, 676, 676), ("root", "hull", "hull")):
        matches = [r for r in rows if r["part"].source_path == root + name
                   and r["key"] == "seongun-915_hull_damaged__2__Wheels" and len(r["indices"]) == count]
        if len(matches) != 1:
            return
        r = matches[0]
        p = r["part"]
        if p.parent_node != parent or p.explicit_placement or p.attach_transform is not None:
            return
        found.append(r)
    main, left, right = found
    # The embedded mesh has a single UV coordinate. Both dedicated sides
    # must still have their authored coordinates and the same rest bounds.
    def used(r, key):
        return r[key][r["indices"].ravel()]
    if any(len(np.unique(used(r, "uv"), axis=0)) != n for r, n in zip(found, (1, 150, 182))):
        return
    a = used(main, "xyz")
    b = np.vstack([used(left, "xyz"), used(right, "xyz")])
    if max(np.max(np.abs(a.min(0) - b.min(0))), np.max(np.abs(a.max(0) - b.max(0)))) > .016:
        return
    try:
        sources = b"".join(hashlib.sha256((source_dir / root / n).read_bytes()).digest() for n in names)
    except OSError:
        return
    if hashlib.sha256(sources).hexdigest() != "47f43281821de35495e408b8de4945c53cc8101388a9f946ee48337961360c08":
        return
    cuts[Path(main["part"].glb_path)][main["mesh"], main["prim"]] = np.ones(1352, dtype=bool)


def _challenger_rear_drums(rows, cuts):
    """Remove the paired tank shells and their straps, not the entire CGF."""
    source = "objects/vehicles/mbt/challenger2/challenger2_detachparts_hull.cgf"
    group = [r for r in rows if r["part"].source_path == source
             and r["part"].parent_node == "hull" and r["part"].part_id == "challenger2_detachparts_hull"]
    if sorted(len(r["indices"]) for r in group) != [640, 1696, 4544]:
        return
    # World glTF +Z points aft. The next island ends at 1.69 m.
    pending = []
    for r in group:
        tri = r["xyz"][r["indices"]]
        count = len(tri)
        suffix, per_side = {640: ("__5__Applique", 0), 1696: ("__2__Cage", 848),
                            4544: ("__1__Gear", 700)}[count]
        if not r["key"].endswith(suffix):
            return
        aft = tri[:, :, 2] > 3.8
        mask = aft.all(axis=1)
        if np.any(mask != aft.any(axis=1)) or int(mask.sum()) != 2 * per_side:
            return
        if per_side:
            x = tri[mask, :, 0]
            if ((x.max(axis=1) < 0).sum() != per_side or
                    (x.min(axis=1) > 0).sum() != per_side):
                return
            pending.append((r, mask))
    for row, mask in pending:
        cuts[Path(row["part"].glb_path)][row["mesh"], row["prim"]] = mask


def _khrizantema_radar_cover(rows, cuts):
    # The damaged hull carries the bent lid, latch, two hinges and eight
    # fasteners. Both replacement skirts also bake in the open pose, with
    # the same UV islands. Do not touch the radar or its independent mount.
    root = "objects/vehicles/td/khrizantema/khrizantema"
    if not any(r["part"].source_path == root + "--khrizantema_damaged.cga"
               and r["key"].endswith("__5__SideSkirts") and len(r["indices"]) == 460 for r in rows):
        return
    for r in rows:
        if (r["part"].source_path not in {root + "_sideskirt01_hull_damaged.cgf",
                                          root + "_sideskirt01_radar_hull_damaged.cgf"}
                or not r["key"].endswith("__5__SideSkirts")):
            continue
        # glTF world coordinates. Require complete disconnected islands.
        tri = r["xyz"][r["indices"]]
        inside = ((tri > (-1.10, 2.08, -.41)) & (tri < (-.20, 2.18, .61))).all(axis=2)
        mask = inside.all(axis=1)
        if mask.sum() == 400 and np.array_equal(mask, inside.any(axis=1)):
            target = cuts[Path(r["part"].glb_path)]
            k = r["mesh"], r["prim"]
            target[k] = mask | target.get(k, False)




def _seat_fittings(path, name):
    """Move only the intersecting LOD0 material, leaving sockets and armor intact."""
    from .preview_builder import _read_accessor_array, _read_glb, _pad4
    # S7TH02: inverse socket rotation of the first clear outward offset
    # (45/40/13 mm at 1 mm resolution). GLB coordinates are X,Z,-Y.
    specs = {
        "m60a3_era01_turret_s7th02": ([272,3016], 3016, (0,-.028925,-.034472)),
        "m60a3_era02_turret_s7th02": ([540,1120], 1120, (0,-.025712,-.030642)),
        "m60a3_era04_turret_s7th02": ([532,3108], 3108, (-.003365,-.005307,-.01138)),
        "m60a3_turret_m60a3": ([80,99,444,12257], 444, (0,-.020,0)),
        "kornet-em_missle01": ([40,142], 40, None),
    }
    if name not in specs:
        return
    expected, count, delta = specs[name]
    doc, raw = _read_glb(path)
    for mesh in doc["meshes"]:
        prims = mesh["primitives"]
        counts = [doc["accessors"][p["indices"]]["count"] // 3 for p in prims]
        if counts.count(count) != 1 or not set(expected).issubset(counts):
            continue
        prim = prims[counts.index(count)]
        old = prim["attributes"]["POSITION"]
        xyz = _read_accessor_array(doc, raw, old).astype("<f4", copy=True)
        idx = np.unique(_read_accessor_array(doc, raw, prim["indices"]))
        if delta is None:
            # Two flat endcaps, aligned to the rims on BTR-82A_Cannon02.
            z = xyz[idx, 2]
            if not np.allclose([z.min(), z.max()], [-.51660,.62891], atol=.001):
                continue
            xyz[idx, 2] = np.where(z > 0, .6021, -.5984)
            xyz[idx, 1] += .0047
        else:
            xyz[idx] += delta
        binary = bytearray(_pad4(raw))
        doc["bufferViews"].append(dict(buffer=0,byteOffset=len(binary),byteLength=xyz.nbytes,target=34962))
        binary.extend(xyz.tobytes())
        prim["attributes"]["POSITION"] = len(doc["accessors"])
        doc["accessors"].append(dict(bufferView=len(doc["bufferViews"])-1, componentType=5126,
                                     count=len(xyz), type="VEC3", min=xyz.min(0).tolist(), max=xyz.max(0).tolist()))
        _write_converted(path, doc, binary)
        return


def _fitment_faces(tag, geometry, work_dir):
    """Limit operations to the converted LOD0 parts in this build."""
    from .preview_builder import _read_glb
    both_usmc = tag == "M60A1_Hull01" and any(
        p.visible and p.glb_path and Path(p.source_path).stem == "m60a1_detachparts_turret_era_s7th02"
        for p in geometry.parts)
    report = {}
    visited = set()
    for part in geometry.parts:
        name = Path(part.source_path).stem
        rangefinder = tag == "T-62_Hull01" and name == "t-62_cannonbase_t-62_u-5ts"
        seat = ((tag == "BTR-82A_Hull01" and name == "kornet-em_missle01")
                or (both_usmc and name.startswith("m60a3_")))
        digits = tag == "Type96B_Hull01" and name in {
            "type96b_era02_turret", "type96b_era03_turret", "type96b_era05_turret", "type96b_era06_turret"}
        usmc = both_usmc and name == "m60a1_detachparts_turret_s7th02"
        if not (rangefinder or digits or usmc or seat) or not part.visible or not part.glb_path:
            continue
        path = Path(part.glb_path)
        if path in visited or not path.resolve().is_relative_to(work_dir.resolve()):
            continue
        visited.add(path)
        if seat:
            _seat_fittings(path, name)
            continue
        doc, _ = _read_glb(path)
        cuts = {}
        for j, mesh in enumerate(doc["meshes"]):
            counts = [doc["accessors"][p["indices"]]["count"] // 3 for p in mesh["primitives"]]
            if digits and len(counts) == 2 and counts.count(2) == 1:
                # Keep the complete plate and the selected independent decal.
                cuts[j, counts.index(2)] = np.ones(2, dtype=bool)
            if usmc and sorted(counts) == [24, 433, 6368]:
                # Same positions and UVs as the co-mounted rear assembly.
                # Retain the independent 6368 side triangles.
                for n in (24, 433):
                    cuts[j, counts.index(n)] = np.ones(n, dtype=bool)
            if rangefinder and sorted(counts) == [184, 634]:
                cuts[j, counts.index(634)] = np.ones(634, dtype=bool)
        if cuts:
            _trim_converted(path, cuts)
            report[part.part_id] = sum(int(m.sum()) for m in cuts.values())
    return report


def reconcile_static_surfaces(tag: str, geometry: Any, textures: Any, work_dir: Path,
                              *, source_dir: Path | None = None, mode: str = "wreck") -> dict[str, int]:
    from .wreck_attachments import catalog as wreck_layouts, mixed_masks
    from .stock_surfaces import STOWAGE
    stock = (mode == "wreck" and source_dir is not None
             and any(p.source_path in STOWAGE for p in getattr(geometry, "parts", ())))
    layout = wreck_layouts().get(tag, {}) if mode == "wreck" else {}
    has_subsets = any(layout.get(k) for k in ("subsets", "same_draw", "coincident", "embedded_supports"))
    if mode == "intact":
        if tag in {"Type96B_Hull01", "T-62_Hull01", "M60A1_Hull01", "BTR-82A_Hull01"}:
            return _fitment_faces(tag, geometry, work_dir)
        if (tag not in _INTACT_EMBEDDED and tag not in _STATIC_SHEETS
                and tag not in {"Object195_Hull01", "M8_Hull01", "M8-BTN_Hull01"}):
            return {}
    elif mode != "wreck" or (tag != "Seongun-915_Hull01" and tag not in _AUDITED and tag not in _EMBEDDED
                             and tag not in WRECK_ISLAND_VEHICLES and tag not in POSE_VEHICLES
                             and tag != "KornetEM_Hull01" and not has_subsets and not stock):
        return {}
    if not getattr(geometry, "parts", None):
        return {}
    from .preview_builder import PreviewBuilder

    report = {}
    if tag == "Abrams-AGDS_Hull01" and source_dir is not None:
        report.update(_agds_surviving_island(geometry, source_dir, work_dir))
    if mode == "wreck" and tag in POSE_VEHICLES and source_dir is not None:
        align_wreck_details(tag, geometry.parts, source_dir, work_dir, _write_converted)
    rows: list[dict[str, Any]] = []
    PreviewBuilder._assemble_pbr_glb(geometry, textures, mode, None, [], surface_rows=rows)
    if mode == "wreck" and tag in _AUDITED:
        cuts = _overlays(tag, rows)
    else:
        cuts = defaultdict(dict)
        _embedded_masks(tag, rows, cuts, intact=mode == "intact")
        if mode == "intact":
            _static_sheet_masks(tag, rows, cuts)
            if tag in {"Challenger2_Hull01", "Challenger2-BTN_Hull01"}:
                _challenger_rear_drums(rows, cuts)
    if mode == "wreck" and tag == "Khrizantema-9P157-2_Hull01":
        _khrizantema_radar_cover(rows, cuts)
    if mode == "wreck" and source_dir is not None:
        disconnected_masks(tag, rows, cuts, source_dir)
        if tag == "Seongun-915_Hull01":
            _seongun_suspension_mask(rows, cuts, source_dir)
    # Blender discards one copy of these zero-area reversed pairs. Apply the
    # same cut to both exports. A genuine two-sided surface must stay intact.
    collapsed_sources = {
        "BMP-Kurganets-25_Hull01": {
            "objects/vehicles/afv/kurganec-25/kurganec25_aps_hull.cgf",
            "objects/vehicles/afv/kurganec-25/kurganec25_aps_hull_broken.cgf",
        },
        "Borsuk-IFV_Hull01": {
            "objects/vehicles/afv/borsuk-ifv/borsuk-ifv_sideskirt_damaged.cgf",
        },
    }
    # Kurganets uses the collapsed pairs in the intact stream as well. Borsuk's
    # verified cut belongs to its damaged stream only.
    if tag in collapsed_sources and (mode == "wreck" or tag == "BMP-Kurganets-25_Hull01"):
        for row in rows:
            if row["part"].source_path.lower() not in collapsed_sources[tag]:
                continue
            if mode == "intact" and not row["part"].source_path.lower().endswith("/kurganec25_aps_hull.cgf"):
                continue
            mask = _collapsed_reverse_pairs(row["xyz"], row["indices"])
            if mode == "intact" and (
                len(mask) != 3612 or np.flatnonzero(mask).tolist() != [1536, 1537, 2230, 2231]
            ):
                continue
            if tag == "Borsuk-IFV_Hull01" and (
                len(mask) != 9233 or np.flatnonzero(mask).tolist() != [5768, 5769, 5926, 5927]
            ):
                continue
            if mask.any():
                key = row["mesh"], row["prim"]
                subset = cuts[Path(row["part"].glb_path)]
                subset[key] = mask | subset.get(key, False)
    if tag in {"M8_Hull01", "M8-BTN_Hull01"}:
        # Fallback for explicitly retained or unrecognized lower fittings.
        # Only trim duplicate lamps here. The resolver handles the verified
        # 1,024-face pair of hull pods on the standard 03 assembly.
        def lamp_group(stem):
            return [r for r in rows if r["part"].source_path == "objects/vehicles/lt/m8/" + stem + ".cgf"]
        upper = lamp_group("m8_detachparts_applique03_hull")
        lower = lamp_group("m8_detachparts_hull" + ("_damaged" if mode == "wreck" else ""))
        expected = [192, 1024, 1486] if mode == "wreck" else [72, 196, 1024, 1514]
        if (sorted(len(r["indices"]) for r in upper) == [56, 72, 196, 1514]
                and sorted(len(r["indices"]) for r in lower) == expected):
            def centre(group, count):
                r = next(r for r in group if len(r["indices"]) == count)
                return r["xyz"][r["indices"]].mean(axis=(0, 1))
            delta = centre(upper, 1514) - centre(lower, expected[-1])
            if np.allclose(delta, [0, .11, 0], atol=.005):
                for r in lower:
                    if len(r["indices"]) != 1024:
                        cuts[Path(r["part"].glb_path)][r["mesh"], r["prim"]] = np.ones(
                            len(r["indices"]), dtype=bool)
    if tag == "Object195_Hull01" and mode == "intact":
        # The shared file has two disconnected islands at opposite ends.
        # Only the BP6 skin uses the front decoration. glTF +Z points aft.
        for row in rows:
            part = row["part"]
            if (part.part_id != "object195_rear_deck" or not part.source_path.endswith(
                    "/object195_detachparts_bp6.cgf")):
                continue
            tri = row["xyz"][row["indices"]]
            front = tri[:, :, 2].max(axis=1) < -3.0
            if ((len(front), int((~front).sum())) in {(528, 94), (2107, 1386)}
                    and tri[~front, :, 2].min() > 2.5):
                cuts[Path(part.glb_path)][row["mesh"], row["prim"]] = front
    if has_subsets and source_dir is not None:
        mixed_masks(tag, rows, cuts, source_dir)
    if tag == "KornetEM_Hull01" and mode == "wreck" and any(
            r["part"].source_path.endswith("/kornet-em_detachparts02_hull_damaged.cgf")
            and r["part"].part_id.lower() == "noeffect09" for r in rows):
        for row in rows:
            if (not row["part"].source_path.endswith("/kornet-em--kornet_damaged.cga")
                    or row["node_name"] != "hull_damaged" or len(row["indices"]) != 10642):
                continue
            # Two closed 40-face ports protrude through Titan's front blinds.
            # Check both component bounds and connectivity before cutting.
            ix = row["indices"]
            mask = np.zeros(len(ix), dtype=bool)
            for start, side in ((5878, -1), (7901, 1)):
                p = row["xyz"][ix[start:start + 40].ravel()]
                if (np.all(p[:, 0] * side > 1.0) and np.all((p[:, 1] > 1.60) & (p[:, 1] < 1.82))
                        and np.all((p[:, 2] < -.33) & (p[:, 2] > -.52))):
                    mask[start:start + 40] = True
            if mask.sum() == 80 and not np.intersect1d(ix[mask], ix[~mask]).size:
                subset = cuts[Path(row["part"].glb_path)]
                key = row["mesh"], row["prim"]
                subset[key] = mask | subset.get(key, False)
    if stock:
        import zlib
        for row in rows:
            part = row["part"]
            expected = STOWAGE.get(part.source_path)
            if not expected or expected[1:] != (row["key"], len(row["indices"])):
                continue
            source = source_dir / part.source_path
            if source.is_file() and zlib.crc32(source.read_bytes()) == expected[0]:
                cuts[Path(part.glb_path)][row["mesh"], row["prim"]] = np.ones(expected[2], dtype=bool)
    by_path = Counter(Path(p.glb_path) for p in geometry.parts)
    visible_faces = Counter()
    placements = defaultdict(set)
    for row in rows:
        path = Path(row["part"].glb_path)
        placements[path].add(id(row["part"]))
        visible_faces[path] += len(row["indices"])
    kept = []
    written = set()
    for part in geometry.parts:
        path = Path(part.glb_path)
        subset = cuts.get(path)
        shared_hatch = (tag == "KornetEM_Hull01" and Path(part.source_path).name == "kornet-em_hatch.cgf"
                        and len(placements[path]) == by_path[path] == 2)
        if (not subset or (by_path[path] != 1 and not shared_hatch)
                or not path.resolve().is_relative_to(work_dir.resolve())):
            kept.append(part)
            continue
        removed = sum(int(mask.sum()) for mask in subset.values())
        report[part.part_id] = removed
        if removed * by_path[path] < visible_faces[path]:
            if path not in written:
                _trim_converted(path, subset)
                written.add(path)
            kept.append(part)
    geometry.parts = kept
    return report
