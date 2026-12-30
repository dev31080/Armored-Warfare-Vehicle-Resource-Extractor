"""Model combinations whose CGF names alone cannot identify the selected Upgrade.

Only the named files belong to a variant. Unlisted parts, skin substitutions
and the full, non-visual equipment state remain with AssetResolver.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import PurePosixPath


@dataclass(frozen=True)
class ModelChoice:
    files: tuple[tuple[str, str], ...] = ()
    cdf: str = ""


def _choice(*pairs: tuple[str, str], cdf: str = "") -> ModelChoice:
    return ModelChoice(tuple((p if "." in PurePosixPath(p).name else p + ".cgf", node)
                             for p, node in pairs), cdf)


def _pair(first: str, second: str) -> tuple[ModelChoice, ModelChoice]:
    return _choice((first, "cannon")), _choice((second, "cannon"))


# Installed option first, even when more than one item is listed as stock.
# Some pre-existing groups already resolve by part roles and require no file overrides.
GROUP_SUFFIXES = {
    "Leopard2AV": ("105mm_Cannon01", "120mm_Cannon02"),
    "Kampfpanzer70": ("152mm_Cannon01", "120mm_Cannon02"),
    "XM1A3": ("140mm_Cannon01", "120mm_Cannon02"),
    "M-95-Degman": ("125mm_Cannon02", "120mm_Cannon01"),
    "T-14-BTN": ("125mm_Cannon01", "152mm_Cannon02"),
    "Type99A2-BTN": ("125mm_Cannon01", "140mm_Cannon02"),
    "M1-TTB": ("120mm_Cannon01", "120mm_Cannon02"),
    "CV90120-Ghost": ("120mm_Cannon01", "120mm_Cannon02"),
    "AS-90": ("155mm_Cannon01", "155mm_Cannon02"),
    "ZTL-11": ("105mm_Cannon01", "125mm_Cannon01"),
    "K21": ("40mm_Cannon01", "40mm_Cannon02"),
    "BTR-82A": ("30mm_Cannon01", "30mm_Cannon02"),
    "BMP-2M": ("30mm_Cannon01", "30mm_Cannon02", "30mm_Cannon03"),
    "ZUBR-PSP": ("Armor_Turret01", "Armor_Turret02"),
    "VBL-TOW": ("Armor_Turret01", "Armor_Turret02"),
    "BVP-M-80A": ("Armor_Turret01", "Armor_Turret02", "Armor_Turret03"),
    "ASCOD-LT-105": ("Armor_Turret01", "Armor_Turret02"),
    "VN20": ("Armor_Turret01", "Armor_Turret02"),
    "CV90105-TML": ("Armor_Smoke_Grenades01", "Armor_Smoke_Grenades02"),
    "T-90MS": ("Armor_APS01", "Armor_APS02"),
    "T-90MS-BTN": ("Armor_APS01", "Armor_APS02"),
    "Object292": ("Armor_APS02", "Armor_APS01"),
    "XM8": ("Armor_Turret01", "Armor_Applique"),
    "T-90M-Proryv": ("Armor_Turret01", "Armor_ERA02", "Armor_ERA03"),
    "T-80BVM": ("Armor_Turret01", "Armor_Applique01", "Armor_ERA"),
}
MODEL_GROUPS = {name + "_Hull01": tuple(name + "_" + suffix for suffix in suffixes)
                for name, suffixes in GROUP_SUFFIXES.items()}

_WILK = "objects/vehicles/td/wwowilk/wwowilk_"
_M1134 = "objects/vehicles/td/m1134/m1134_"


def _bvm_top(upgrade: bool) -> ModelChoice:
    # Both upgraded modules declare Turret02. The five matching meshes use
    # the same CGA. The two top pieces are authored in the turret frame.
    suffix = "_upgrade" if upgrade else ""
    parts = [(f"t-80bvm_{name}{suffix}", node) for name, node in (
        ("turret", "turret"), ("nodest_turret", "turret_nodest"),
        ("smokecaps", "smoke_caps"), ("cannonbase_machinegun", "turret"),
        ("cannon_machinegun", "turret"),
    )]
    if upgrade:
        parts.append(("t-80bvm_cage_turret", "turret_armor_cage01"))
    return _choice(*parts)


_MODELS = {
    "T-80BVM": (_bvm_top(False), _bvm_top(True), _bvm_top(True)),
    # XM8 level III adds three panels to the level II assembly.
    "XM8": (_choice(), _choice(
        ("xm8_applique03_hull", "hull_armor_spaced_stock01"),
        ("xm8_detachparts_applique03_hull", "hull_armor_spaced_stock01"),
        ("xm8_applique03_turret_xm8", "turret_armor_spaced_stock01"),
    )),
    "M1-TTB": _pair("m1-ttb_cannon_xm360", "m1-ttb_cannon_xm360e1"),
    # Both Ghost variants use the same lower CGA frame as the pitch helper.
    # The unnumbered socket on this skeleton belongs to the roof assembly.
    "CV90120-Ghost": (_choice(("cv90120-t_cannon_l50-ruag", "cannon02")),
                     _choice(("cv90120-t_cannon_l47", "cannon02"))),
    "ZTL-11": _pair("ztl-11_cannon", "ztl-11_cannon_lrg"),
    "T-14-BTN": tuple(_choice(
        ("t-14armata_cannon_" + suffix, "cannon"),
        ("t-14armata_cannonbase_t-14armata_" + suffix, "cannonbase"),
    ) for suffix in ("2a82-1m", "2a83")),
    "Type99A2-BTN": (
        # Both guns use the same rigid sight and the matching flexible
        # cover with its two cables. The old ATACS CHR has a different bind.
        _choice(("type99a_cannon", "cannon"), ("cannonbase_skinned.chr", "root")),
        _choice(("type99a_cannon_140-atacs", "cannon"), ("cannonbase_skinned.chr", "root")),
    ),
    "K21": (
        _choice(("k21-s6_cannon", "cannon"), ("k21-s6_cannonbase", "cannonbase"),
                cdf="k21-s6--k21-s6.cdf"),
        _choice(("k21-s6_cannon02", "cannon"), ("k21-s6_cannonbase02", "cannonbase"),
                cdf="k21-s6--k21-s6-pip.cdf"),
    ),
    "BTR-82A": (
        _choice(),
        _choice(("btr-82a_cannon02", "cannon02"), ("btr-82a_cannon02_basement", "cannonbase02")),
    ),
    # The shared primary mesh has no numeric suffix. 01 is a separate
    # accessory. The numbered caps are templates for two distinct socket sets.
    "BMP-2M": (
        _choice(),
        # The supports are authored in turret coordinates (same local
        # vertices as NoDest). Only the moving sections use the two pivots.
        _choice(("bmp-2m_cannon02", "cannon03_new"), ("bmp-2m_cannonbase02", "turret"),
                ("bmp-2m_missile02", "missile05"), ("bmp-2m_missile02", "missile06"),
                ("bmp-2m_nodest_cannon02", "cannonbase_nodest")),
        _choice(("bmp-2m_cannon03", "cannon02"), ("bmp-2m_cannonbase03", "turret"),
                ("bmp-2m_nodest_cannon03", "cannonbase_nodest")),
    ),
    # The source CDFs contain the skeleton, the shared turrets live next to
    # the Enforcer overrides in two other vehicle folders.
    "ZUBR-PSP": (
        _choice((_WILK + "turret_ct-cv", "turret"),
                (_WILK + "cannonbase_ct-cv_105mm", "cannonbase"),
                (_WILK + "cannon_105mm", "cannon"),
                ("zubr_smokecaps_turret_ct-cv", "smoke_caps"), cdf="zubr--ct-cv.cdf"),
        _choice((_M1134 + "turret_m1134", "turret"), ("zubr_cannon_tow", "cannon"),
                ("zubr_smokecaps_turret_atgm", "smoke_caps"), cdf="zubr--atgm.cdf"),
    ),
    "VN20": (
        _choice(("vn20_turret", "turret"), ("vn20_cannon", "cannon"),
                ("cannonbase_skinned_01.chr", "cannonbase_skin"),
                ("vn20_launcher_01", "cannon02"), ("vn20_launchercaps", "missile01"),
                ("vn20_sight_commander_01", "sight_commander"), ("vn20_sight_gunner_01", "sight_gunner"),
                ("vn20_smokecaps_01", "smoke_caps"), ("vn20_nodest_turret01", "turret_nodest"),
                ("vn20_cage_hull", "hull_armor_cage01"), cdf="vn20--vn20.cdf"),
        _choice(("vn20_turret02", "turret"), ("vn20_cannon02", "cannon"),
                ("vn20_cannonbase", "cannonbase"), ("vn20_launcher_02", "cannon02"),
                ("vn20_launchercaps_left_02", "missile01"), ("vn20_launchercaps_right_02", "missile02"),
                ("vn20_sight_commander_02", "sight_commander"), ("vn20_smokecaps_02", "smoke_caps"),
                ("vn20_nodest_turret02", "turret_nodest"), ("vn20_cage_02_hull", "hull_armor_cage01"),
                cdf="vn20up--vn20up.cdf"),
    ),
    "VBL-TOW": (
        _choice(("vblswb_turret_tow", "turret"), ("vblswb_cannon_tow", "cannon"),
                ("vblswb_missile_vblswb", "missile01"), ("cannon_tow_skinned.chr", "root"),
                ("vblswb_nodest_cannonbase_tow_tow", "cannonbase_nodest"),
                ("vblswb_nodest_turret_tow", "turret_nodest"), cdf="vblswb--tow.cdf"),
        _choice(("vblswb_turret_rh202", "turret"), ("vblswb_cannon_rh202", "cannon"),
                ("vblswb_cannonbase_rh202", "cannonbase"), ("cannonbase_rh202_skinned.chr", "root"),
                ("vblswb_nodest_turret_rh202", "turret_nodest"), cdf="vblswb--rh202.cdf"),
    ),
    "ASCOD-LT-105": (
        _choice(("ascodlt-105_turret", "turret"), ("ascodlt-105_cannon", "cannon"),
                ("ascodlt-105_cannonbase", "cannonbase"), ("g_cannonbase_skinned.chr", "cannonbase_skin"),
                ("ascodlt-105_smokecaps_turret", "smoke_caps"), ("ascodlt-105_nodest_turret", "turret_nodest"),
                ("ascodlt-105_spacedstock01_turret01", "turret_armor_spaced_stock01"),
                ("ascodlt-105_spacedstock_cannonbase", "cannonbase_armor_spaced_stock01"),
                cdf="ascodlt-105--otomelaral52.cdf"),
        _choice(("ascodlt-105_turret02", "turret"), ("ascodlt-105_cannon02", "cannon"),
                ("ascodlt-105_cannonbase02", "cannonbase"), ("g_cannonbase02_skinned.chr", "cannonbase_skin"),
                ("ascodlt-105_smokecaps_turret02", "smoke_caps"), ("ascodlt-105_nodest_turret02", "turret_nodest"),
                ("ascodlt-105_spacedstock01_turret02", "turret_armor_spaced_stock01"),
                ("ascodlt-105_spacedstock_cannonbase02", "cannonbase_armor_spaced_stock01"),
                ("ascodlt-105_aps_cannonbase02", "cannonbase_aps"), cdf="ascodlt-105--m68a1e4.cdf"),
    ),
    "BVP-M-80A": (
        _choice(("m-80a_turret_m86", "turret"), ("m-80a_cannon_30mm", "cannon"),
                ("m-80a_cannonbase_m-80_30mm", "cannonbase"), ("m-80a_smokecaps_turret_30mm", "smoke_caps"),
                ("m-80a_spacedstock01_cannonbase_m-80_30mm", "cannonbase_armor_spaced_stock01"),
                ("m-80a_spacedstock01_turret_m86", "turret_armor_spaced_stock01"),
                ("m-80a_nodest01_cannonbase_m-80_30mm", "cannonbase_nodest"),
                ("m-80a_nodest_turret_m86", "turret_nodest"), ("m-80a_cannon_atgm", "turret02"),
                ("m-80a_atgm_missile", "missile01"), ("m-80a_atgm_missile", "missile02"),
                cdf="m-80a--m-80a.cdf"),
        _choice(("m-80a_turret_foka", "turret"), ("m-80a_cannon_30mm_foka", "cannon"),
                ("m-80a_cannonbase_30mm_foka", "cannonbase"), ("m-80a_smokecaps_turret_foka", "smoke_caps"),
                ("m-80a_spacedstock01_cannonbase_30mm_foka", "cannonbase_armor_spaced_stock01"),
                ("m-80a_spacedstock01_turret_foka", "turret_armor_spaced_stock01"),
                ("m-80a_nodest_turret_foka", "turret_nodest"), cdf="m-80a--m-80a-foka.cdf"),
        _choice(("m-80a_turret_launcher", "turret"), ("m-80a_cannon_launcher", "cannon"),
                ("m-80a_smokecaps_turret_launcher", "smoke_caps"),
                ("m-80a_nodest_cannon_launcher", "cannonbase_nodest"),
                ("m-80a_nodest_turret_launcher", "turret_nodest"),
                *(("m-80a_atgm_missile2", f"missile{i:02}") for i in range(1, 7)),
                cdf="m-80a--m-80a-launcher.cdf"),
    ),
}

_COMMON = {
    # Both CDFs carry hull_aps and the default APS role. The asset prefix
    # also names a sibling CDF, so generic sibling matching drops this part.
    "ASCOD-LT-105": _choice(("ascodlt-105_aps_hull", "hull_aps")),
    "BMP-2M": _choice(("bmp-2m_cannon", "cannon"), ("bmp-2m_cannon01", "cannon02"),
                      *(("bmp-2m_missile01", f"missile{i:02}") for i in range(1, 5))),
}

# Other variants live next to the selected family but have no selectable entry here.
_OTHER = {
    # All 149 unique positions occur on the full applique mesh. The spare
    # same-stem CHR is also superseded when the upgraded CGF is in use.
    "T-80BVM": ("t-80bvm_applique001.cgf", "t-80bvm_cannonbase_machinegun.chr"),
    "ZUBR-PSP": ("zubr_turret_spike.cgf", "zubr_cannon_spike.cgf", "zubr_nodest_turret_spike.cgf",
                 *(f"zubr_missilecap{i:02}_turret_spike.cgf" for i in range(1, 5))),
    "VBL-TOW": ("vblswb_turret_atgm.cgf", "vblswb_cannonbase_atgm.cgf", "vblswb_cannon_atgm.cgf",
                "vblswb_missile01_atgm.cgf", "vblswb_atgm_missile01.cgf"),
    "K21": ("k21-s6-pip_cannonbase.cgf",),
    "Type99A2-BTN": ("type99a_cannon_l55.cgf", "cannonbase_140-atacs_skinned.chr"),
    "VN20": ("adunok_ags17/adunok_ags17_cannon.cgf", "adunok_ags17/adunok_ags17_turret.cgf"),
}

# An APS Part usually gates a family. In these folders the same family
# contains two independently selectable slots, or two alternative renders.
# Values name the installed upgrade tags allowed to contribute each file.
_SLOTS = {
    "M1A2": {
        "m1a2_aps_turret_m1a2": ("Armor_APS",),
        "xm1a3_aps02_turret_m1a2": (),
    },
    "M1A2-SEP-v2": {
        "m1a2_aps_turret_m1a2": ("Armor_APS",),
        "m1a2_aps02_turret_m1a2c": ("Armor_APS02_Overprogression",),
    },
    "XM1A3": {
        "m1a2_aps_turret_m1a2": ("Armor_APS",),
        "xm1a3_aps02_turret_m1a2": ("Armor_APS_G", "Armor_APS02_Overprogression"),
    },
    "M1-TTB": {
        "m1-ttb_aps01_turret_ttb": ("Armor_APS01",),
        "m1-ttb_aps02_turret_ttb": ("Armor_APS02_Overprogression",),
    },
    "Object292": {
        "object292_aps_soft": ("Armor_APS02",),
        "object292_aps_hard": ("Armor_APS01",),
    },
    **{name: {
        "t-90ms_aps_turret_t-90ms": ("Armor_APS01",),
        "t-90ms_aps2_turret_t-90ms": ("Armor_APS02",),
    } for name in ("T-90MS", "T-90MS-BTN")},
    # A disabled slot must also exclude the other two CDF families. Otherwise
    # the generic fallback can re-fill the empty socket with a sibling mesh.
    **{name: {
        f"leclerc_aps{index}_turret_{family}": ((f"Armor_APS{index}",) if family == suffix else ())
        for family in ("leclerc", "t40", "t4-140") for index in ("01", "02")
        if not (name == "Leclerc-Termi" and family == suffix and index == "01")
    } for name, suffix in (("Leclerc-AZUR", "leclerc"), ("Leclerc-T40", "t40"),
                           ("Leclerc-Termi", "t4-140"))},
}

# These upgrades have numbered part references but no alternate full mesh.
# The similarly numbered CGFs are a copy of the paired geometry or a small
# accessory. Keep the actual upgrade in the loadout and reuse the stock visual.
STOCK_VISUAL_MODULES = {
    "AMX-13-DCA_Hull01": "AMX-13-DCA_30mm_Cannon03",
    "CV90105-TML_Hull01": "CV90105-TML_105mm_Cannon02",
    "TAM2-IP_Hull01": "TAM2-IP_105mm_Cannon02",
}

VARIANT_CACHE_TAGS = frozenset(MODEL_GROUPS) | set(STOCK_VISUAL_MODULES) | {k + "_Hull01" for k in _SLOTS} | {
    "Wiesel1_Hull01", "MPF-LT_Hull01", "Boxer-CRV_Hull01",
}


def inactive_slot_files(vtag: str, active: set[str]) -> set[str]:
    name = vtag.removesuffix("_Hull01")
    return {stem for stem, tags in _SLOTS.get(name, {}).items()
            if not any(name + "_" + tag in active for tag in tags)}


def selected_model(vtag: str, active: set[str]) -> tuple[ModelChoice, set[str]]:
    """Return the active files and the exact paths reserved from the generic scan."""
    name = vtag.removesuffix("_Hull01")
    choices = _MODELS.get(name)
    if not choices:
        return ModelChoice(), set()
    tags = MODEL_GROUPS[vtag]
    selected = next((choice for tag, choice in zip(tags, choices, strict=True) if tag in active), choices[0])
    common = _COMMON.get(name, ModelChoice()).files
    reserved = {p for option in choices for p, _ in option.files}
    reserved.update(p for p, _ in common)
    reserved.update(_OTHER.get(name, ()))
    return ModelChoice(common + selected.files, selected.cdf), reserved
