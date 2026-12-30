"""Static wreck UV charts. The intact material can identify a layout, never its paint."""
from __future__ import annotations

import copy
import hashlib
from pathlib import Path

import numpy as np


_CHANNELS = ("Diffuse", "Bumpmap", "LayerWeights", "LayerIndices")
_DAMAGE = "textures/layered_lib/damaged01"
_TYPE99 = ("Type99A2_Hull01", "Type99A2-BTN_Hull01", "Type99A2-140_Hull01")

# Source chart, source slot, currently misbound ID and verified UV layout.
# Only the four layout channels and corresponding palette file come from the
# original mesh. Retain the vehicle's damaged Custom texture, shader, tint,
# public parameters and damage layers. Recheck both paths on new data.
_LAYOUTS = {
    "Puma_Hull01": (
        "afv/puma/puma_cannon", 4, "mbt/amx-40/textures/new/cannon/id",
        "afv/puma/textures/default/m_cannon/id"),
    "T-90M-Proryv_Hull01": (
        "mbt/t-90m/t-90m_hull", 2, "mbt/amx-40/textures/new/wheels/id",
        "mbt/t-90m/textures/wheels/id"),
    "ZTZ-100_Hull01": (
        "mbt/ztz-100/ztz-100_hull", 2, "lt/mpf-lt/textures/new/wheels/id",
        "mbt/ztz-100/textures/wheels/id"),
    "AS21_Hull01": (
        "afv/as-21/as-21_hull", 5, "mbt/m60tsabra/textures/new/hull/id",
        "vehicles_common/armchair/id"),
    **{t: ("mbt/type99a/type99a_turret", 0, "mbt/type99a/textures/new/turret/id",
           "vehicles_common/smokegrenades/commontype/id") for t in _TYPE99},
}
# A second chart inside a single submesh. The extra bake is used only on
# the signed UV runs in _ISLANDS below. Both jobs use the wreck pipeline.
_EXTRA = {
    "AMPV-30-Reaper-LV_Hull01": (
        "afv/ampv-30_lv/ampv-30_lv_turret", 2, "afv/ampv-30_lv/textures/turret/turret_id",
        "afv/ampv-30_lv/textures/beltammo/belt_ammo_id", "ampv-30_lv_cannon_damaged__4__Cannon"),
    "B1Centauro120_Hull01": (
        "td/b1centauro/b1centauro_turret_hitfact", 0, "td/b1centauro/textures/new/turret1/id",
        "td/b1centauro/textures/new/cannon2/id", "b1centauro_turret_hitfact_damaged__1__Turret"),
}


def _norm(path):
    return (path or "").replace("\\", "/").lower()


def _textures(mat):
    return {e.get("Map"): _norm(e.get("File")).rsplit(".", 1)[0]
            for e in mat.findall("./Textures/Texture")}


def _items(mat):
    return {q.find("LayerKey").get("Val"): q for q in mat.findall("./LayeredConfig/Layers/Item")
            if q.find("LayerKey") is not None}


def _slot(load, path, idx):
    root = load("objects/vehicles/" + path + ".mtl")
    entries = root.findall("./SubMaterials/Material") if root is not None else []
    return entries[idx] if idx < len(entries) else None


def _layout(tag, damaged, load):
    """Return a private, compatible damage material or keep the original on mismatch."""
    chart, idx, old, new = (_LAYOUTS.get(tag) or _EXTRA[tag])[:4]
    before = _textures(damaged)
    if (before.get("Custom") != _DAMAGE
            or before.get("LayerIndices") != "objects/vehicles/" + old):
        return None
    source = _slot(load, chart, idx)
    if source is None:
        return None
    original = _textures(source)
    xml = source.find("./LayeredConfig/File")
    if (original.get("LayerIndices") != "objects/vehicles/" + new
            or xml is None or _norm(xml.get("Val")) != "objects/vehicles/" + new + ".xml"
            or not all(original.get(ch) and before.get(ch) for ch in _CHANNELS)):
        return None
    result = copy.deepcopy(damaged)
    cfg = result.find("LayeredConfig")
    if cfg is None or cfg.find("File") is None or cfg.find("Layers") is None:
        return None
    for tx in result.findall("./Textures/Texture"):
        ch = tx.get("Map")
        if ch in _CHANNELS:
            tx.set("File", original[ch] + ".tif")
    cfg.find("File").set("Val", xml.get("Val"))
    layers = cfg.find("Layers")
    existing = _items(result)

    def supply(key, ref, source_key=None):
        if ref is None or key in existing:
            return
        item = _items(ref).get(source_key or key)
        if item is not None:
            copied = copy.deepcopy(item)
            copied.find("LayerKey").set("Val", key)
            layers.append(copied)
            existing[key] = copied

    # For the two wheel charts the old, unrelated damaged palette has a
    # different case for BasePaint. Bind the exact key used by the new XML.
    # T-90M's two base layers correspond by the two palette IDs, 1 and 2.
    if tag in ("T-90M-Proryv_Hull01", "ZTZ-100_Hull01"):
        supply("BasePaint", damaged, "Basepaint")
        if tag == "T-90M-Proryv_Hull01":
            supply("base_00FF01", damaged, "base_FF0000")
            supply("base_01FFFF", damaged, "base_00FFFF")
        else:
            # The damage table has the three matching base keys. The only
            # absent scratch layer uses the shared damaged wheel definition.
            supply("RubberScratch", _slot(load, "afv/zbd-100/zbd-100_hull_damaged", 2))
    elif tag == "Puma_Hull01":
        base = _slot(load, chart + "_damaged", 3)
        for key in ("BasePaint", "RubberScratch", "base_0000FF", "base_00FFFF"):
            supply(key, base)
        supply("base_007FFF", _slot(load, "afv/puma/puma_turret_damaged", 4))
    elif tag == "AS21_Hull01":
        # Exact common armchair chart and all six damaged layer bindings.
        ref = _slot(load, "td/type625e/type625e_hull_damaged", 3)
        if (ref is None or _textures(ref).get("Custom") != _DAMAGE
                or any(_textures(ref).get(k) != original[k] for k in _CHANNELS)
                or set(_items(ref)) != set(_items(source))):
            return None
        cfg.remove(layers)
        cfg.append(copy.deepcopy(ref.find("./LayeredConfig/Layers")))
        existing = _items(result)
    elif tag == "AMPV-30-Reaper-LV_Hull01":
        supply("base_BC0000", _slot(load, "afv/ampv-30_lv/ampv-30_lv_spaced_armor_damaged", 3))
        # No separate burnt chart exists. Use the damage base layers for
        # the corresponding palette lanes; never read the intact gold paint.
        supply("base_FFBB00", damaged, "base_0000FF")
        supply("RubberScratch", damaged, "Scratch")
    elif tag == "B1Centauro120_Hull01":
        ref = _slot(load, "td/b1centauro/b1centauro_cannon_l45_damaged", 4)
        supply("base_FF007F", ref)
        supply("base_7F7FFF", damaged, "base_0000FF")
    if not all(key in existing for key in _items(source) if key.startswith("base_")):
        return None
    return result


def _damage_chart(source, damage, aliases=None):
    """Use the recorded UV maps, while retaining the local wreck's paint layers."""
    if (source is None or damage is None or source.get("Shader") != "AT_LayeredPaint"
            or damage.get("Shader") != "AT_LayeredPaint" or _textures(damage).get("Custom") != _DAMAGE):
        return None
    result = copy.deepcopy(damage)
    maps = _textures(source)
    if (not all(maps.get(k) for k in ("Diffuse", "LayerWeights", "LayerIndices"))
            or source.find("LayeredConfig/File") is None or result.find("LayeredConfig/File") is None
            or _norm(source.find("LayeredConfig/File").get("Val")) != maps["LayerIndices"] + ".xml"):
        return None
    for tx in result.findall("Textures/Texture"):
        key = tx.get("Map")
        if key in _CHANNELS:
            if maps.get(key):
                tx.set("File", maps[key] + ".tif")
            elif key == "Bumpmap":
                result.find("Textures").remove(tx)
    result.find("LayeredConfig/File").set("Val", maps["LayerIndices"] + ".xml")
    layers = result.find("LayeredConfig/Layers")
    old = _items(damage)
    for key in _items(source):
        if key in old:
            continue
        original = (aliases or {}).get(key)
        if original in old:
            item = copy.deepcopy(old[original])
            item.find("LayerKey").set("Val", key)
            layers.append(item)
        elif key.startswith("base_"):
            return None
    return result


def intact_layer_peers(tag, path, slot, palette):
    """Local compatibility for missing library members of particular intact charts.

    Keep the original palette, weights and material parameters. A returned
    path is only a candidate: a readable authored layer always wins.
    """
    root = "objects/vehicles/mbt/"
    keys = {}
    # Exact old chart, key and obsolete library member. Weights stay with
    # the selected skin. Do not globally translate tankgrunt (two roles).
    if (tag, Path(path).name, slot, palette.removeprefix(root)) in {
        ("T-80B_Hull01","t-80bv_hull_skin_t-80b_ww2pm.mtl",8,"t-80bv/textures/new/hull/id.xml"),
        ("T-80B_Hull01","t-80bv_spacedarmor_skin_t-80b_ww2pm.mtl",3,"t-80bv/textures/new/era/id.xml"),
        ("T-80B_Hull01","t-80bv_turret_t-80bv_skin_t-80b_ww2pm.mtl",9,"t-80bv/textures/new/era/id.xml"),
        ("T-64A_Hull01","t-64a_spacedarmor.mtl",8,"t-64a/textures/new/applique_02/id.xml"),
        ("T-64A_Hull01","t-64a_spacedarmor_skin_t-64a_promohunter.mtl",8,"t-64a/textures/new/applique_02/id.xml"),
        ("T-72Ural_Hull01","t-72_turret_t-72_skin_t-72_victory.mtl",0,"t-72/textures/new/turret/id.xml"),
        ("T-72Ural_Hull01","t-72_turret_t-72_skin_t-72_victory.mtl",1,"t-72/textures/new/turret/id.xml"),
        ("BMD-2_Hull01","bmd-2m_turret_bmd-2m_skin_bmd-2_be.mtl",4,"objects/vehicles/afv/bmd-2/textures/new/cannon/id.xml"),
    }:
        keys = {"Dirt": ("tankdirt_00","dirt_01"), "Scratch": ("tankbaremetal_00","scratch_01"),
                "RubberRaw": ("tankgrunt_00","rubberraw_01"), "RubberScratch": ("tankgrunt_00","rubberscratch_01"),
                "base_FFFF00": ("paint_black_01","paintblack_01")}
    if (tag == "Merkava-I_Hull01" and Path(path).name == "merkava-i_spacedarmor.mtl"
            and slot == 2 and palette == root + "merkava-iib/textures/new/cage/id.xml"):
        keys = {"Dirt": ("tankdirt_00","dirt_01"), "base_FF00FF": ("tankpaint_00","paint_rolled_02"),
                "RubberRaw": ("rubber_raw_01","rubberraw_01")}
    if tag == "RDF-LT_Hull01" and slot in (0, 1):
        base = "objects/vehicles/lt/rdf-lt/"
        # Factory, Neon and Claw use the same layer-index atlas. Keep each
        # skin's own palette XML, which has a different, authored suffix.
        part, chart = ("hull", "hull") if slot == 0 else ("turret_rdf-lt", "turret")
        if any(path == base + f"materials/skin_rdf-lt_{skin}/rdf-lt_{part}_skin_rdf-lt_{skin}.mtl"
               and palette == base + f"textures/new/{chart}/id_{suffix}.xml"
               for skin, suffix in (("dragonboat", "dragboat"), ("battlepass04", "bp4"))):
            if slot == 0:
                keys["RubberScratch"] = ("rubber_scratch_01", "rubberscratch_01")
            else:
                keys["Scratch"] = ("tankbaremetal_00", "scratch_03")
    elif (tag == "M113-ACAV_Hull01" and slot == 4
          and path == "objects/vehicles/td/m113a1/m113a1_cannon_m40.mtl"
          and palette == "objects/vehicles/td/m113a1/textures/new/cannon/id.xml"):
        # Obsolete tankpaint entry, use the same intact-library compatibility
        # as the other FF00FF layers. Keep the local chart and all weights.
        keys["base_FF00FF"] = ("tankpaint_00", "paint_rolled_02")
    elif (tag == "Leopard2AV_Hull01" and slot == 2
            and path in {root + "leopard2av/leopard2av_hull.mtl",
                         root + "leopard2av/materials/skin_leopard2av_nycn/leopard2av_hull_skin_leopard2av_nycn.mtl"}
            and palette == root + "leopard2av/textures/new/wheels/id.xml"):
        keys["RubberScratch"] = ("rubber_scratch_01", "rubberscratch_01")
    elif (tag == "VickersMk7_Hull01" and slot == 4
            and path.startswith(root + "vickersmk7/") and Path(path).name in {
                "vickersmk7_cannon.mtl", "vickersmk7_cannon_skin_vickersmk7_vanquisher.mtl"}
            and palette == root + "vickersmk7/textures/new/cannon/id.xml"):
        # Both intact tables use rolled 02 on their other painted IDs.
        # The damaged chart also assigns a rolled layer to this exact key.
        keys["base_FF007F"] = ("tankpaint_00", "paint_rolled_02")
    elif (tag == "Merkava-IIB_Hull01" and slot == 2
            and path.startswith(root + "merkava-iib/") and Path(path).name in {
                "merkava-iib_spacedarmor.mtl", "merkava-iib_spacedarmor_skin_merkava-iib_nycn.mtl"}
            and palette == root + "merkava-iib/textures/new/cage/id.xml"):
        # The shared intact IIC chart names rolled 02 for FF00FF.
        keys = {"base_FF00FF": ("tankpaint_00", "paint_rolled_02"),
                "RubberRaw": ("rubber_raw_01", "rubberraw_01"),
                "Dirt": ("tankdirt_00", "dirt_01"), "Scratch": ("tankbaremetal_00", "scratch_01")}
    elif (tag == "Merkava-IIC_Hull01" and slot == 2
          and path == root + "merkava-iib/materials/merkava-iic/base/merkava-iib_spacedarmor.mtl"
          and palette == root + "merkava-iib/textures/new/cage/id.xml"):
        keys = {"RubberRaw": ("rubber_raw_01", "rubberraw_01"), "Dirt": ("tankdirt_00", "dirt_01")}
    elif tag == "Olifant-Mk2_Hull01" and path.startswith(root + "olifant-mk2/"):
        chart = {
            ("olifant-mk2_hull.mtl", 0): "hull", ("olifant-mk2_hull.mtl", 2): "wheels",
            ("olifant-mk2_hull.mtl", 4): "tread_garage", ("olifant-mk2_cannon.mtl", 4): "cannon",
            ("olifant-mk2_spaced_armor.mtl", 2): "sideskirt",
        }.get((Path(path).name, slot))
        if chart and palette == f"{root}olifant-mk2/textures/{chart}/id.xml":
            # Base 00FFFF is rubberraw_01 on wheels and sideskirts. The
            # same tank's turret table supplies the current Dirt/Scratch pair.
            keys = {"base_00FFFF": ("rubber_raw_01", "rubberraw_01"),
                    "RubberScratch": ("rubber_scratch_01", "rubberscratch_01"),
                    "Dirt": ("tankdirt_00", "dirt_01"), "Scratch": ("tankbaremetal_00", "scratch_01")}
    if ((tag == "LAV-150-90_Hull01" and "/td/lav-150-90/" in path
            and Path(path).name.startswith(("lav-150-90_hull", "lav-150-90_turret_lav-300"))
            and slot in (0, 1, 2) and "/td/lav-150-90/" in palette)
            or (tag == "Type80-II_Hull01" and Path(path).name == "type80_hull.mtl"
                and slot == 2 and palette == root+"type80/textures/new/wheels/id.xml")):
        keys = {"RubberRaw": ("rubber_raw_01","rubberraw_01"), "Scratch": ("tankbaremetal_00","scratch_01")}
    if (tag == "Centurion-MK11_Hull01" and slot == 2 and Path(path).name == "centurion-mk11_turret_damaged.mtl"
            and palette == root+"centurion-mk11/textures/add_parts/id.xml"):
        keys = {"base_BBBBFF": ("cloth_8","cloth_2")}
    return {k: (f"materials/at_materials/{old}.mtl", f"materials/at_materials/{new}.mtl")
            for k, (old, new) in keys.items()}


def legacy_layer_slot(tag, mode, path, slot, mat, load, exists):
    """Resolve obsolete map sets only against verified, still present UV charts.

    The skin uses a stock seat chart. For the wreck, use the damaged
    atlas only after proving the two source slots share the same layout.
    Never substitute when even one original map returns.
    """
    if (tag == "Otomatic_Hull01" and mode == "intact" and slot == 1
            and mat.get("Name") == "Radar"
            and _textures(mat).get("Diffuse") == "objects/vehicles/mbt/vt-4/textures/new/applique/ao_d"):
        # The radar is a separate CHR on the intact model. Its UV islands
        # occupy the same chart as the radar embedded in the damaged turret.
        prefix = "td/otomatic/"
        peers = {"otomatic_spaced_armor": "otomatic_turret",
                 "materials/skin_otomatic_candy-party/otomatic_spaced_armor_skin_otomatic_candy-party":
                 "materials/skin_otomatic_candy-party/otomatic_turret_skin_otomatic_candy-party"}
        peer_path = peers.get(path.removeprefix("objects/vehicles/" + prefix).removesuffix(".mtl"))
        peer = _slot(load, prefix + peer_path, 1) if peer_path else None
        if (peer is not None and _textures(peer).get("Diffuse") ==
                "objects/vehicles/td/otomatic/textures/new/turret/ao_d"
                and exists(_textures(peer)["LayerIndices"] + ".xml")):
            result = copy.deepcopy(peer)
            result.set("Name", "Radar")
            return result
    if (mode == "intact" and tag == "VBL-TOW_Hull01" and slot in (4, 9)
            and path.endswith("/skin_vbl-tow_madmax/vblswb_hull_skin_vbl-tow_madmax.mtl")):
        peer = _slot(load, "afv/vbl/materials/vbl-tow/base/vblswb_hull", slot)
        ref = mat.find("LayeredConfig/File")
        chart = _textures(mat).get("LayerIndices", "")
        if (peer is not None and ref is not None and chart.endswith("/id")
                and _norm(ref.get("Val")) == chart+"-madmax.xml"
                and not exists(chart+"-madmax.xml") and exists(chart+".xml")
                and all(_textures(peer).get(k) == _textures(mat).get(k) for k in _CHANNELS)):
            result = copy.deepcopy(mat)
            result.find("LayeredConfig/File").set("Val", chart+".xml")
            target = result.find("LayeredConfig/Layers")
            if target is not None and not len(target):
                target.extend(copy.deepcopy(peer.findall("LayeredConfig/Layers/Item")))
            return result
    if (mode == "intact" and tag in {"Type59-IIA_Hull01", "Type69_Hull01", "Type59_Hull01"}
            and slot == 0 and Path(path).name in {
            "type59_cannon_type59-ii.mtl", "type59_cannon_type59-rifled_skin_type59_legend.mtl"}):
        # These two slot records reference an M60A2 palette, but all the
        # weight, ID and AO streams come from the Type 59 hull atlas.
        legend = "_legend" in path
        peer = _slot(load, "mbt/type59/" + ("materials/skin_type59_legend/type59_hull_skin_type59_legend"
                                           if legend else "type59_hull"), 0)
        ref = mat.find("LayeredConfig/File")
        if (peer is not None and ref is not None and "/m60a2/" in _norm(ref.get("Val"))
                and all(_textures(peer).get(k) == _textures(mat).get(k) for k in ("LayerWeights","LayerIndices","Diffuse"))
                and exists(_textures(peer)["LayerIndices"]+".xml")):
            return copy.deepcopy(peer)
    if mode == "wreck" and slot == 0 and (tag,path) in {
            ("Magach-6B_Hull01","objects/vehicles/mbt/magash6b/magach-6b_turret_damaged.mtl"),
            ("Magach-5_Hull01","objects/vehicles/mbt/magash5/magach-5_turret_damaged.mtl")}:
        # The plural directory contains the four original maps, in the same
        # slot on the intact partner. Preserve all the damaged paint layers.
        old = "objects/vehicles/mbt/shotkaldalet/texture/new/turret/"
        peer = _slot(load, path.removeprefix("objects/vehicles/").removesuffix("_damaged.mtl"), 0)
        maps = _textures(mat)
        if (peer is not None and maps.get("LayerIndices") == old+"id"
                and not exists(old+"id.xml") and exists(_textures(peer)["LayerIndices"]+".xml")
                and all(maps.get(k,"").startswith(old) and not exists(maps[k]+".dds")
                        and _textures(peer).get(k) == maps[k].replace("/texture/","/textures/")
                        and exists(_textures(peer)[k]+".dds") for k in _CHANNELS)):
            result = copy.deepcopy(mat)
            for tx in result.findall("Textures/Texture"):
                if tx.get("Map") in _CHANNELS:
                    tx.set("File", _textures(peer)[tx.get("Map")]+".tif")
            result.find("LayeredConfig/File").set("Val", _textures(peer)["LayerIndices"]+".xml")
            return result
    gear = {
        ("BWP-1_Hull01","wreck","bwp-1_hull_damaged.mtl",8):
            ("afv/bwp-1/bwp-1_hull","bwp-1_aps_damaged_d","afv/bwp-1/bwp-1_hull_damaged",0),
        ("BMP-1_Hull01","wreck","bmp-1_hull_damaged.mtl",5):
            ("afv/bmp-1/bmp-1_hull","bmp-1_sideskirts_damaged_d","td/type625e/type625e_hull_damaged",3),
        ("OF-40_Hull01","wreck","of-40_turret_of-40_damaged.mtl",4):
            ("mbt/of-40/of-40_turret_of-40","of-40_cannon_destroyed_d","mbt/of-40/of-40_turret_of-40_damaged",1),
        ("Taifun_Hull01","wreck","taifunii_hull_damaged.mtl",9):
            ("td/taifunii/taifunii_hull", "sprut_sd_hull_d", "afv/bmd-2/bmd-2_hull_damaged",9),
        ("BMP-2_Hull01","wreck","bmp-2_hull_damaged.mtl",5):
            ("afv/bmp-2/bmp-2_hull","bmp-2_sideskirt_damaged_d","td/type625e/type625e_hull_damaged",3),
        ("T-72A_Hull01","intact","t-72a_spaced_armor_skin_t-72a_promootr.mtl",1):
            ("mbt/t-72a/t-72a_spaced_armor","t-72_misc_d",None,0),
        ("T-72A_Hull01","intact","t-72a_spaced_armor_skin_group_ice.mtl",1):
            ("mbt/t-72a/t-72a_spaced_armor","t-72_misc_d",None,0),
        ("BMD-2_Hull01","intact","bmd-2m_turret_bmd-2m_skin_bmd-2_be.mtl",5):
            ("afv/bmd-2/materials/bmd-2m/base/bmd-2m_turret_bmd-2m","ao_d",None,0),
    }.get((tag,mode,Path(path).name,slot))
    if gear:
        stem,missing,peer,n = gear
        maps = _textures(mat)
        if (not maps.get("Diffuse","").endswith("/"+missing)
                or any(exists(maps[k]+".dds") for k in _CHANNELS if maps.get(k))):
            return None
        own = _slot(load,stem,slot)
        result = copy.deepcopy(own) if not peer else _damage_chart(own,_slot(load,peer,n))
        if (result is not None and result.get("Shader")=="AT_LayeredPaint"
                and exists(_textures(result).get("LayerIndices","")+".xml")
                and all(exists(_textures(result)[k]+".dds") for k in _CHANNELS if _textures(result).get(k))):
            result.set("Name",mat.get("Name"))
            return result
    if (mode == "wreck" and tag == "VT-4_Hull01" and slot == 2
            and path == "objects/vehicles/mbt/vt-4/vt-4_spaced_armor_damaged.mtl"):
        correct = "objects/vehicles/lt/vt-5/textures/new/aps/"
        bad = "objects/vehicles/mbt/vt-5/textures/new/aps/id.xml"
        ref = mat.find("./LayeredConfig/File")
        maps = _textures(mat)
        if (ref is not None and ref.get("Val", "").replace("\\", "/").lower() == bad
                and not exists(bad) and exists(correct + "id.xml")
                and all(maps.get(k) == correct + v for k, v in
                        (("LayerIndices", "id"), ("LayerWeights", "w"), ("Diffuse", "ao_d")))):
            copy_slot = copy.deepcopy(mat)
            copy_slot.find("./LayeredConfig/File").set("Val", correct + "id.xml")
            return copy_slot
    if (mode == "intact" and tag == "T-80UM_Hull01" and slot == 1
            and path == "objects/vehicles/mbt/t-80u/materials/skin_t-80um_defender/t-80u_spacedarmor_skin_t-80um_defender.mtl"):
        # The Defender 'dop' directory is absent. Both appearances bind
        # this slot to the very same parent CGF and its original UVs.
        old = "objects/vehicles/mbt/t-80u/textures/new/dop/"
        maps = _textures(mat)
        if (mat.get("Name") != "Gear" or mat.get("Shader") != "AT_LayeredPaint"
                or maps.get("LayerIndices") != old + "id_cosmos"
                or maps.get("Custom") != old + "dop_cosmos"
                or exists(old + "id_cosmos.xml")
                or any(exists(v + ".dds") for v in maps.values() if v.startswith(old))):
            return None
        source = _slot(load, "mbt/t-80u/t-80u_spacedarmor", 1)
        atlas = "objects/vehicles/textures_universal/universalprops/universal_props_shader/"
        if (source is None or source.get("Name") != "Gear"
                or source.get("Shader") != "AT_LayeredPaint" or not exists(atlas + "id.xml")
                or _textures(source).get("LayerIndices") != atlas + "id"
                or not all(exists(_textures(source).get(k, "") + ".dds") for k in _CHANNELS)):
            return None
        return copy.deepcopy(source)
    if (mode == "wreck" and tag == "T-64BV-2022-2023_Hull01" and slot == 2
            and path == "objects/vehicles/mbt/t-64bv-2022-2023/t-64bv-2022-2023_spaced_armor_turret_damaged.mtl"):
        # One damaged MTL samples its own AO as weights. Both neighbouring
        # MTLs refer to the same dedicated weights and the same palette.
        stem = "mbt/t-64bv-2022-2023/t-64bv-2022-2023_spaced_armor"
        original, other = _slot(load, stem + "_turret", 2), _slot(load, stem + "_damaged", 2)
        maps = _textures(mat)
        if (original is None or other is None or maps.get("Custom") != _DAMAGE
                or maps.get("LayerWeights") != maps.get("Diffuse")
                or not maps.get("Diffuse", "").endswith("/t-64bv-2022-2023_ao_damag")):
            return None
        expected = _textures(original).get("LayerWeights", "")
        if (not expected.endswith("/t-64bv-2022-2023_w") or not exists(expected + ".dds")
                or _textures(other).get("LayerWeights") != expected
                or any(_textures(r).get("LayerIndices") != maps.get("LayerIndices") for r in (original, other))):
            return None
        row = copy.deepcopy(mat)
        row.find("./Textures/Texture[@Map='LayerWeights']").set("File", expected + ".tif")
        return row
    if mode == "wreck" and tag == "EE-18-Sucuri-II_Hull01" and slot == 6:
        # All 48 UV triangles belong to the intact lens chart. The sibling
        # slot on the wreck supplies the damaged version of that same atlas.
        stem = "td/sucuri/sucuri_hull"
        old = "objects/vehicles/master_material/1024 x 1024"
        glass = "objects/vehicles/textures_universal/glass/glassatlas/glass_lights_atlas_"
        if (path != "objects/vehicles/" + stem + "_damaged.mtl" or mat.get("Name") != "Decals"
                or _textures(mat) != {"Diffuse": old} or exists(old + ".dds")):
            return None
        src = _slot(load, stem, 6)
        peer = _slot(load, stem + "_damaged", 7)
        if (src is None or src.get("Shader") != "Glass"
                or _textures(src).get("Diffuse") != glass + "transparent_d"
                or peer is None or peer.get("Name") != "Glass"
                or _textures(peer).get("Diffuse") != glass + "damaged_d"
                or not all(exists(p + ".dds") for p in _textures(peer).values())):
            return None
        result = copy.deepcopy(peer)
        result.set("Name", mat.get("Name"))
        return result
    if (mode == "wreck" and (tag, slot) in {("Wiesel1-HOT_Hull01", 8), ("BVP-M2_Hull01", 5)}):
        # These exact attachments keep their chart in both states. Their
        # legacy damaged tables refer to removed assets, including the BVP
        # seat mislabelled SideSkirts. Never reuse the intact paint as-is.
        if tag == "Wiesel1-HOT_Hull01":
            stem = "td/wiesel1tow/wiesel1tow_hull"
            old = "objects/vehicles/td/wiesel1/textures/wiesel1_base/wiesel1_base_damaged_"
            rel, ao, original, label = "smokegrenades/commontype/", "ao_d", "Guns", "Guns"
        else:
            stem = "afv/bvp-m2/bvp-m2_hull"
            old = "objects/vehicles/afv/bvp-m2/textures/bvp-m2_hull_destroyed_"
            rel, ao, original, label = "armchair/", "ao_d_gr", "Armchair02", "SideSkirts"
        if (path != "objects/vehicles/" + stem + "_damaged.mtl" or mat.get("Name") != label
                or mat.get("Shader") != "Illum" or _textures(mat) != {
                    "Diffuse": old + "d", "Specular": old + "s", "Bumpmap": old + "ddn"}
                or any(exists(t + ".dds") for t in _textures(mat).values())):
            return None
        src = _slot(load, stem, slot)
        common = "objects/vehicles/vehicles_common/" + rel
        channels = dict(zip(_CHANNELS, [common + key for key in (ao, "normal_ddn", "w", "id")]))
        return _shared_damage_mask(src, mat, original, channels, exists)
    if mode == "wreck" and tag in ("T-90_Hull01", "T-90A_Hull01", "T-90-Burlak_Hull01", "Marder-2-IFV_Hull01") and slot == 8:
        marder = tag == "Marder-2-IFV_Hull01"
        stem = "afv/marder2ifv/marder2ifv_hull" if marder else "mbt/t-90/t-90_hull"
        old = ("objects/vehicles/master_material/2048 x 2048" if marder
               else "objects/vehicles/mbt/t-90/textures/t-90_era_applique_destroyed_d")
        if (path != "objects/vehicles/" + stem + "_damaged.mtl"
                or mat.get("Name") != "Guns" or mat.get("Shader") != "Illum"
                or _textures(mat).get("Diffuse") != old or any(exists(t + ".dds") for t in _textures(mat).values())):
            return None
        source = _slot(load, stem, slot)
        base = _slot(load, stem + "_damaged", 0)
        atlas = "objects/vehicles/" + stem.rpartition("/")[0] + "/textures/new/" + ("door" if marder else "detachparts")
        if (source is None or _textures(source).get("LayerIndices") != atlas + "/id"
                or not exists(atlas + "/id.xml") or not exists(_DAMAGE + ".dds")
                or not all(exists(atlas + "/" + v + ".dds") for v in ("ao_d", "id", "w"))):
            return None
        aliases = {"Basepaint": "BasePaint", "Blackmask": "BlackMask"}
        if marder:
            aliases.update(base_800000="base_7E0000", base_8080FF="base_007EFF")
        row = _damage_chart(source, base, aliases)
        if row is not None:
            row.set("Name", mat.get("Name"))
        return row
    if mode == "intact" and tag == "BMP-3M-Drag125_Hull01" and slot == 4:
        root = "lt/bmp-3m-dragoon-125/"
        name = "bmp-3m-dragoon-125_hull"
        skin = "bmp-3m-drag125_dotfd"
        if (path != f"objects/vehicles/{root}materials/skin_{skin}/{name}_skin_{skin}.mtl"
                or mat.get("Name") != "Cannon" or mat.get("Shader") != "OEI_CustomPaintDecal"):
            return None
        old = f"objects/vehicles/{root}textures/bmp-3m-dragoon-125_cannon_"
        atlas = "objects/vehicles/vehicles_common/armchair/"
        source = _slot(load, root + name, slot)
        peers = (source,)
    elif mode == "wreck" and tag == "M2Bradley_Hull01" and slot == 8:
        stem = "afv/m2bradley/m2bradley_turret_m2bradley"
        if (path != f"objects/vehicles/{stem}_damaged.mtl"
                or mat.get("Name") != "Guns" or mat.get("Shader") != "Illum"):
            return None
        old = "objects/vehicles/afv/m2bradley/textures/m2_bradley_bmg71e_tow_damaged_"
        atlas = "objects/vehicles/afv/m2bradley/textures/new/turret/"
        source = _slot(load, stem + "_damaged", 1)
        if (source is None or _textures(source).get("Custom") != _DAMAGE
                or not exists(_DAMAGE + ".dds")):
            return None
        peers = (source, _slot(load, stem, 1), _slot(load, stem, slot))
    else:
        return None
    original = _textures(mat)
    for key, suffix in (("Diffuse", "d"), ("Bumpmap", "ddn"), ("Specular", "s")):
        if original.get(key) != old + suffix or exists(old + suffix + ".dds"):
            return None
    expected = dict(zip(_CHANNELS, (atlas + k for k in ("ao_d", "normal_ddn", "w", "id"))))
    for peer in peers:
        if (peer is None or peer.get("Shader") != "AT_LayeredPaint"
                or peer.find("LayeredConfig/File") is None
                or _norm(peer.find("LayeredConfig/File").get("Val")) != atlas + "id.xml"):
            return None
        maps = _textures(peer)
        if any(maps.get(k) != v for k, v in expected.items()):
            return None
    if not exists(atlas + "id.xml") or not all(exists(f + ".dds") for f in expected.values()):
        return None
    result = copy.deepcopy(source)
    result.set("Name", mat.get("Name"))
    return result


def missing_common_layout(tag, path, slot, damaged, load, exists):
    """Return a private copy of the common UV chart, with a wreck mask.

    The three Illum maps for the legacy slot were removed from the PAK.
    This exact render asset is reused in both modes with the same UVs.
    Keep a future archived replacement, even a partial one, authoritative.
    """
    if tag not in ("T-90MS_Hull01", "T-90MS-BTN_Hull01") or slot != 8:
        return None
    stem = "mbt/t-90ms/t-90ms_turret_t-90ms"
    if (path != "objects/vehicles/" + stem + "_damaged.mtl"
            or damaged.get("Name") != "Guns" or damaged.get("Shader") != "Illum"):
        return None
    expected = {ch: "objects/vehicles/mbt/t-90ms/textures/gun_damaged_" + suffix
                for ch, suffix in (("Diffuse", "d"), ("Specular", "s"), ("Bumpmap", "ddn"))}
    if _textures(damaged) != expected or any(exists(f + ".dds") for f in expected.values()):
        return None
    src = _slot(load, stem, slot)
    common = "objects/vehicles/vehicles_common/smokegrenades/commontype/"
    channels = dict(zip(_CHANNELS, [common + k for k in ("ao_d", "normal_ddn", "w", "id")]))
    return _shared_damage_mask(src, damaged, "Guns", channels, exists, check_palette=False)


def _shared_damage_mask(src, damaged, original_name, channels, exists, *, check_palette=True):
    palette = channels["LayerIndices"] + ".xml"
    if (src is None or src.get("Name") != original_name or src.get("Shader") != "AT_LayeredPaint"
            or _textures(src) != channels or src.find("LayeredConfig/File") is None
            or _norm(src.find("LayeredConfig/File").get("Val")) != palette
            or (check_palette and not exists(palette))
            or not all(exists(f + ".dds") for f in (*channels.values(), _DAMAGE))):
        return None
    import xml.etree.ElementTree as ET
    row = copy.deepcopy(src)
    row.set("Name", damaged.get("Name", original_name))
    row.set("Diffuse", damaged.get("Diffuse", src.get("Diffuse", "")))
    ET.SubElement(row.find("Textures"), "Texture", Map="Custom", File=_DAMAGE + ".tif")
    return row


def layout_for_slot(tag, path, slot, damaged, load):
    if (tag == "Puma_Hull01" and slot == 3
            and path == "objects/vehicles/afv/puma/puma_spaced_armor_damaged.mtl"):
        # The two damaged side slots share the m_hull2 atlas. ERA lacks
        # weights and six palette layers. Keep its own cast-metal layer.
        cage = _slot(load, "afv/puma/puma_spaced_armor_damaged", 2)
        chart = "objects/vehicles/afv/puma/textures/default/m_hull2/"
        tx = _textures(damaged)
        if (cage is None or damaged.get("Name") != "ERA" or cage.get("Name") != "Cage"
                or "LayerWeights" in tx or not tx.get("Custom", "").endswith("/black_mask")
                or _textures(cage).get("Custom") != _DAMAGE
                or _textures(cage).get("LayerWeights") != chart + "w"
                or any(_textures(el).get("LayerIndices") != chart + "id"
                       or _textures(el).get("Diffuse") != chart + "ao"
                       or el.find("./LayeredConfig/File") is None
                       or _norm(el.find("./LayeredConfig/File").get("Val")) != chart + "id.xml"
                       or el.find("PublicParams") is None
                       for el in (cage, damaged))):
            return None
        own, peer = _items(damaged), _items(cage)
        missing = {"base_00FF00", "base_00FFFF", "base_7B0000",
                   "base_FF0000", "base_FF007B", "base_FFFF00"}
        def defined(items):
            return {k for k, v in items.items() if v.find("Material") is not None
                    and v.find("Material").get("Val")}
        if (defined(own) != {"BasePaint", "Dirt", "Scratch", "base_0000FF"}
                or not missing <= defined(peer) or not missing <= own.keys()
                or any(not cage.find("PublicParams").get("CamoTiling" + a) for a in "UV")):
            return None
        result = copy.deepcopy(damaged)
        layers = result.find("./LayeredConfig/Layers")
        for i, item in enumerate(layers):
            key = item.find("LayerKey")
            if key is not None and key.get("Val") in missing:
                layers[i] = copy.deepcopy(peer[key.get("Val")])
        textures = result.find("Textures")
        textures.remove(textures.find("./Texture[@Map='Custom']"))
        for ch in ("LayerWeights", "Custom"):
            textures.append(copy.deepcopy(cage.find(f"./Textures/Texture[@Map='{ch}']")))
        for axis in ("CamoTilingU", "CamoTilingV"):
            result.find("PublicParams").set(axis, cage.find("PublicParams").get(axis))
        return result
    rule = _LAYOUTS.get(tag)
    if not rule or slot != rule[1] or path != "objects/vehicles/" + rule[0] + "_damaged.mtl":
        return None
    return _layout(tag, damaged, load)


def _instance_slots(tag, parts, specs, load):
    """Reuse a native damaged chart, limited to the affected part instances."""
    if tag == "TOS-1M_Hull01":
        paths = {"objects/vehicles/td/tos-1m/tos-1m_" + s + "_sensor.cgf"
                 for s in ("turret", "cannonbase")}
        target = "tos-1m_turret_damaged__1__Turret"
        previous, slot = "tos-1m_spaced_armor_damaged__4__APS", 4
        layouts = ("mbt/vt-4/textures/new/turret/id", "td/tos-1m/textures/g_turret/id")
    elif tag == "BMP-2M_Hull01":
        # Option 03 embeds a 2024-face support and the rest uses the same
        # four layout textures. Slot 1 belongs to the unrelated 02 artwork.
        paths = {"objects/vehicles/afv/bmp-2m/bmp-2m_cannon03_damaged.cgf"}
        target = "bmp-2m_cannon_damaged__2__sight_cannon02"
        previous, slot = "bmp-2m_cannon_damaged__1__Turret", 1
        layouts = ("afv/bmp-2m/textures/ataka-t/id", "afv/bmp-2m/textures/turret_parts_sight_cannon02/id")
    elif tag == "VN20_Hull01":
        paths = {f"objects/vehicles/td/vn20/vn20_era{i:02d}_hull_damaged.cgf" for i in range(16, 28)}
        target = "vn20_spaced_armor_damaged__8__Render 1"
        previous, slot = "vn20_spaced_armor_damaged__3__ERA", 3
        layouts = ("td/vn20/textures/era_hull/id", "td/vn20/textures/era_sideskirt/id")
    else:
        return
    for key, layout in zip((previous, target), layouts):
        spec = specs.get(key)
        if spec is None or spec.shader != "AT_LayeredPaint":
            return
        root = load(spec.source_mtl)
        entries = root.findall("./SubMaterials/Material") if root is not None else []
        if not 0 <= spec.slot_index < len(entries):
            return
        source = _textures(entries[spec.slot_index])
        if source.get("Custom") != _DAMAGE or source.get("LayerIndices") != "objects/vehicles/" + layout:
            return
    for part in parts:
        if (part.source_path in paths and len(part.material_slots) > slot
                and part.material_slots[slot] == previous and not part.material_override_slots):
            # Overrides are positional, not sparse. An empty entry hides that
            # slot in both builders (including the sensor's original glass).
            part.material_override_slots = list(part.material_slots[:slot]) + [target]


# Only the converted top-level primitives with these exact *ordered*
# TEXCOORD_0 corner streams can use the following intervals. Every marked
# triangle has an independent counterpart on the original source chart.
_ISLANDS = {
    "AMPV-30-Reaper-LV_Hull01": (
        "objects/vehicles/afv/ampv-30_lv/ampv-30_lv_cannon_damaged.cgf",
        "cannon_damaged/mesh", "ampv-30_lv_cannon_damaged__4__Cannon",
        "631d6d788f22b5d5c1913e8c5a8b1ec63a4f977d5b52e117303178c2b255ce86",
        ((760, 2736), (2740, 5535), (5539, 6047), (7205, 7207), (7435, 7437), (7463, 7465))),
    "B1Centauro120_Hull01": (
        "objects/vehicles/td/b1centauro/b1centauro_turret_hitfact_damaged.cgf",
        "g_turret_hitfact_damaged/mesh", "b1centauro_turret_hitfact_damaged__1__Turret",
        "bcc4196062f240db422f0747190862d8a7afa7b0deb11ea3f696558f8dab1e68", ((6499, 6571),)),
    "ZBD-100_Hull01": (
        "objects/vehicles/afv/zbd-100/zbd-100--zbd-100_damaged.cga",
        "hull_damaged/mesh", "zbd-100_hull_damaged__2__Wheels",
        "d57632e8cc3724c6a9bf8a2e2eedcbdf7ea7ed3db9cf6e87dc1a0351c6b29105", ((0, 56),)),
}


def _bind_faces(path, mesh_name, expected, signature, runs, get_key):
    """Partition only an index stream. Keep vertices, UVs and winding intact."""
    from .preview_builder import _read_glb, _read_accessor_array
    from .wreck_surfaces import _append_indices, _write_converted

    doc, raw = _read_glb(path)
    for mesh in doc["meshes"]:
        if mesh.get("name") != mesh_name:
            continue
        for prim in mesh["primitives"]:
            if ("material" not in prim or "indices" not in prim or "TEXCOORD_0" not in prim["attributes"]
                    or doc["materials"][prim["material"]].get("name") != expected):
                continue
            accessor = prim["indices"]
            indices = _read_accessor_array(doc, raw, accessor).reshape(-1, 3)
            uv = _read_accessor_array(doc, raw, prim["attributes"]["TEXCOORD_0"])
            if hashlib.sha256(uv[indices].astype("<f4").tobytes()).hexdigest() != signature:
                return False
            key = get_key()
            if not key:
                return False
            subset = np.zeros(len(indices), dtype=bool)
            for start, end in runs:
                subset[start:end] = True
            binary = bytearray(raw)
            if not subset.all():
                other = dict(prim)
                other["indices"] = _append_indices(doc, binary, accessor, indices[~subset])
                prim["indices"] = _append_indices(doc, binary, accessor, indices[subset])
                mesh["primitives"].append(other)
            prim["material"] = len(doc["materials"])
            doc["materials"].append({"name": key})
            _write_converted(path, doc, binary)
            return True
    return False


def repair_charts(plan, geometry, textures, pipeline, source_dir, work_dir, out_dir, resolution, warnings):
    """Apply overrides to the writable conversion only, before GLB and Blender diverge."""
    tag = plan.vehicle_tag
    if tag in ("BMPT_Hull01", "BMPT-2017_Hull01", "BMPT-Proto_Hull01"):
        # The cage CGF uses chart 9. Name matching alone redirects that
        # subset to an Advent Calendar illustration on damage slot 7.
        # Preserve slot 7 for all other instances that genuinely use it.
        stem = "td/bmpt/bmpt_spaced_armor"
        old_key = "bmpt_spaced_armor_damaged__7__ERA02"
        targets = [p for p in geometry.parts if p.source_path == "objects/vehicles/td/bmpt/bmpt_era_cage_hull.cgf"
                   and len(p.material_slots) > 7 and p.material_slots[7] == old_key and not p.material_override_slots]
        if not targets or old_key not in textures.materials:
            return
        def _read_bmpt(path):
            return pipeline._load_material_xml(path, source_dir)
        source = _slot(_read_bmpt, stem, 9)
        prior = _slot(_read_bmpt, stem + "_damaged", 7)
        if (source is None or prior is None
                or not _textures(source).get("LayerIndices", "").endswith("/sideskirts_2017syria/id")
                or not _textures(prior).get("LayerIndices", "").endswith("/calendar_item/id")):
            return
        xml = _damage_chart(source, _slot(_read_bmpt, stem + "_damaged", 2))
        if xml is None:
            return
        xml.set("Name", "ERA02")
        key = "bmpt_spaced_armor_damaged__9__ERA02_cage"
        spec = pipeline._process_layered_material(
            key, textures.materials[old_key].source_mtl, 9, "ERA02", xml, plan,
            source_dir, out_dir, resolution, 1, warnings)
        if spec is not None:
            spec.notes.append("Reconstructed wreck chart for the cage CGF, source subset 9")
            textures.materials[key] = spec
            for part in targets:
                part.material_override_slots = list(part.material_slots[:7]) + [key]
        return
    if tag not in _ISLANDS and tag not in ("TOS-1M_Hull01", "VN20_Hull01", "BMP-2M_Hull01"):
        return
    specs = textures.materials
    def load(p):
        return pipeline._load_material_xml(p, source_dir)

    _instance_slots(tag, geometry.parts, specs, load)
    if tag not in _ISLANDS:
        return
    path, mesh, expected, signature, runs = _ISLANDS[tag]

    def chart():
        if tag == "ZBD-100_Hull01":
            key = "zbd-100_hull_damaged__4__DescentBox"
            return key if key in specs and specs[key].shader == "AT_LayeredPaint" else None
        original = specs.get(expected)
        if original is None or expected != _EXTRA[tag][4]:
            return None
        root = load(original.source_mtl)
        entries = root.findall("./SubMaterials/Material") if root is not None else []
        if original.slot_index >= len(entries):
            return None
        xml = _layout(tag, entries[original.slot_index], load)
        if xml is None:
            return None
        key = expected + "_chart"
        spec = pipeline._process_layered_material(
            key, original.source_mtl, original.slot_index, original.material_name, xml, plan,
            source_dir, out_dir, resolution, 1, warnings)
        if spec is None:
            return None
        spec.notes.append("Reconstructed damaged UV chart: " + xml.find("./LayeredConfig/File").get("Val"))
        specs[key] = spec
        return key

    for part in geometry.parts:
        if part.source_path != path or not part.glb_path:
            continue
        converted = Path(part.glb_path)
        if converted.resolve().is_relative_to(Path(work_dir).resolve()):
            if not _bind_faces(converted, mesh, expected, signature, runs, chart):
                warnings.append(f"Retained source wreck slot: chart mismatch on {part.part_id}")
