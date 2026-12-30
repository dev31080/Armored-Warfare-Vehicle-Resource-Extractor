"""Canonicalize Cry material schema names without changing authored values.

Some shipped MTLs use lower-case element/attribute names, including NoDraw
submaterials. Values (notably LayerKey identifiers) remain case-sensitive.
"""
import xml.etree.ElementTree as ET
from copy import deepcopy

# Actual LOD0 subsets reference these missing tail slots. The donor is the
# source material for the same mesh/UV atlas, never a similarly colored part.
SOURCE_MISSING_SLOTS = {
    'objects/vehicles/mbt/t-62/materials/tiran6/base/t-62_cannon_u-5ts.mtl':
        ('objects/vehicles/mbt/t-62/t-62_cannon_u-5ts.mtl', 27, 'Cannon_Inner'),
    'objects/vehicles/mbt/challenger2/materials/skin_challenger2_faughballaghbp10/challenger2_spaced_armor_skin_challenger2_faughballaghbp10.mtl':
        ('objects/vehicles/mbt/challenger2b-140/challenger2b-140_spaced_armor.mtl', 29, 'Cage_Faughaballagh'),
    'objects/vehicles/mbt/challenger2b-140/materials/skin_challenger2_faughballaghbp10/challenger2b-140_spaced_armor_skin_challenger2_faughballaghbp10.mtl':
        ('objects/vehicles/mbt/challenger2b-140/challenger2b-140_spaced_armor.mtl', 29, 'Cage_Faughaballagh'),
}

# Some earlier skin libraries still have empty template entries where the
# current, identical LOD0 mesh uses a render slot. These are exact pairs,
# checked across appearances. Never enable arbitrary NoDraw/proxy surfaces.
# (index, expected empty name, base slot name, matching in-skin atlas index)
_RENDER_SLOT_RULES = {
    ('afv/boxertracked', 'boxertracked_cannon', 'boxer-trk_apocalyptic-survivors'):
        ((9, 'Gear', 'MG_Bullets', None),),
    ('afv/boxertracked', 'boxertracked_spaced_armor', 'boxer-trk_apocalyptic-survivors'):
        ((2, 'Cage', 'Cage', None),),
    ('afv/kf41', 'lynxskyranger_cannon', 'kf41_rua_leocat'):
        ((0, 'Hull', 'Cannon_coax_muze', 4),),
    ('afv/kf41', 'lynxskyranger_hull', 'kf41_rua_leocat'):
        ((1, 'Turret', 'Turret', None),),
    # Desert Hunter retains the original turret CGF and instances 52
    # ball chains with the original transforms. Slot 5 uses the turret atlas.
    ('mbt/merkava-iv', 'merkava4_turret', 'merkava-ivm_deserthunter'):
        ((4, 'Cannon', 'Cannon', None), (5, 'SideSkirts', 'SideSkirts', 1)),
    ('lt/k21-xc8', 'k21-xc8_hull', 'k21-xc-8_cyber'):
        ((4, 'Cannon', 'Cannon', None),),
    # Prime's front windows use slot 7. Its original rear glass still
    # references slot 6. Keep slot 9 hidden: it covers the exclusive sign.
    ('mbt/cattb', 'cattb_spaced_armor', 'cattb_battlepass04'):
        ((6, 'ERA Broken', 'Glass_Transparent', None),),
    # Preserve Frost's NoDraw prop slot where the gift meshes replace it.
    ('mbt/oplot', 'bm-oplot_hull', 'bm-oplot_ny'):
        ((8, 'Guns', 'Glass_transparent_colored', None),),
    ('mbt/oplot', 'bm-oplot_turret', 'bm-oplot_ny'):
        ((5, 'SideSkirts', 'Glass_transparent_colored', None),),
    **{('mbt/leopard2-140', 'leopard2a7_hull', 'leopard2a7-140_' + skin):
       ((4, 'Cannon', 'Lattice', None), (5, 'Decals', 'LatticeRound', None))
       for skin in ('ny2020', 'cns3wr')},
    **{('mbt/altay', 'altay_turret', 'altay_' + skin):
       ((5, 'SideSkirts', 'SideSkirts', 1),) for skin in ('azuregold', 'gold')},
    **{('mbt/altay', 'altay_hull', 'altay_' + skin):
       ((1, 'Turret', 'Turret', 0),) for skin in ('azuregold', 'gold')},
    # K2 LF2022 / PLID22 deliberately hide the 284-face cover in slot 6.
    # Leave the skin's NoDraw declaration intact.
}
SOURCE_RENDER_SLOTS = {
    f'objects/vehicles/{vehicle}/materials/skin_{skin}/{stem}_skin_{skin}.mtl':
        (f'objects/vehicles/{vehicle}/{stem}.mtl', rules)
    for (vehicle, stem, skin), rules in _RENDER_SLOT_RULES.items()
}

# Untouched, untextured templates whose library path is known in the
# current PAKs. A different palette on a future version must not be erased.
_EMPTY_TEMPLATE_PALETTES = {
    ('lynxskyranger_cannon_skin_kf41_rua_leocat.mtl', 0):
        'objects/vehicles/afv/boxercrv/textures/hull/id.xml',
    ('merkava4_turret_skin_merkava-ivm_deserthunter.mtl', 4):
        'objects/vehicles/mbt/challenger2b-140/textures/new/aps/id.xml',
    ('merkava4_turret_skin_merkava-ivm_deserthunter.mtl', 5):
        'objects/vehicles/mbt/merkava-iv/textures/new/turret/id.xml',
}

_TAGS = {s.lower(): s for s in (
    'Material SubMaterials Textures Texture TexMod PublicParams LayeredConfig '
    'File Layers Item LayerKey AlbedoAlpha SurfaceAlpha NormalsAlpha GlobalAlpha '
    'GlobalNormalScale SurfaceRotation NormalRotation TilingXMultiplier '
    'TilingYMultiplier ScrollingSpeed ScrollingRotation UVOffsetU UVOffsetV '
    'AdditiveBlending VertexDeform WaveX WaveY WaveZ').split()}
_ATTRS = {s.lower(): s for s in (
    'Name Shader MtlFlags GenMask StringGenMask SurfaceType MatTemplate Diffuse '
    'Specular Emissive Shininess Opacity HeatAmountScaled CloakAmount LayerAct '
    'Map File Val MipBias TexType Filter IsTileU IsTileV '
    'TexMod_TexGenType TexMod_RotateType TexMod_TexMod_UOscillatorType '
    'TexMod_TexMod_VOscillatorType').split()}

def normalize_material_xml(root: ET.Element) -> ET.Element:
    for element in root.iter():
        element.tag = _TAGS.get(element.tag.lower(), element.tag)
        # PublicParams names are shader declarations, not MTL structure.
        if element.tag != 'PublicParams':
            element.attrib = {_ATTRS.get(k.lower(), k): v for k, v in element.attrib.items()}
    return root

def resolve_enigma_smoke_maps(root: ET.Element, path: str, exists) -> None:
    """Resolve the singular Shot Kal directory on the two BP5 SmokeCaps slots."""
    if path not in {
        "objects/vehicles/td/pindad/materials/skin_sbs-pindad_battlepass05/pindad_turret_skin_sbs-pindad_battlepass05.mtl",
        "objects/vehicles/mbt/seongun-915/materials/skin_seongun-915_battlepass05/seongun-915_turret_skin_seongun-915_battlepass05.mtl",
    }:
        return
    slots = root.findall("./SubMaterials/Material")
    if len(slots) <= 8 or slots[8].get("Name") != "SmokeCaps":
        return
    slot = slots[8]
    old = "objects/vehicles/mbt/shotkaldalet/texture/new/turret/"
    new = "objects/vehicles/mbt/shotkaldalet/textures/new/turret/"
    palette = slot.find("LayeredConfig/File")
    if (palette is None or palette.get("Val") != old + "id.xml"
            or exists(old + "id.xml") or not exists(new + "id.xml")):
        return
    maps = {"Diffuse": "ao_d", "Bumpmap": "normal_ddn", "LayerWeights": "w", "LayerIndices": "id"}
    textures = {t.get("Map"): t for t in slot.findall("Textures/Texture")}
    for channel, stem in maps.items():
        if channel not in textures or textures[channel].get("File") != old + stem + ".tif":
            return
        if (any(exists(old + stem + ext) for ext in (".dds", ".dds.0"))
                or not any(exists(new + stem + ext) for ext in (".dds", ".dds.0"))):
            return
    # Keep the authored (empty) layer list. Do not import the donor's paint.
    palette.set("Val", new + "id.xml")
    for channel, stem in maps.items():
        textures[channel].set("File", new + stem + ".tif")


def parse_material_xml(data: str | bytes) -> ET.Element:
    return normalize_material_xml(ET.fromstring(data))


def uses_object195_broken_palette(pak_repo, embedded: dict[str, set[str]]) -> bool:
    """Only replace an inferred, incomplete wreck material. The broken meshes
    name their own full table. A future repaired or explicit binding wins.
    """
    root = "objects/vehicles/mbt/object195/"
    base = "object195_spaced_armor"
    damaged = base + "_damaged"
    if any(damaged in names for names in embedded.values()):
        return False
    if not any(path.startswith(root + "object195_era") and path.endswith("_hull_broken.cgf")
               and base in names for path, names in embedded.items()):
        return False
    missing = "objects/vehicles/mbt/ztq-15/textures/new/era/id.xml"
    if pak_repo.exists(missing):
        return False
    paths = [root + name + ".mtl" for name in (base, damaged)]
    if not all(pak_repo.exists(path) for path in paths):
        return False
    try:
        src, dst = [parse_material_xml(pak_repo.read_bytes(path)).findall("./SubMaterials/Material")
                    for path in paths]
    except (OSError, ET.ParseError, KeyError, ValueError):
        return False
    if (min(len(src), len(dst)) <= 6 or src[3].get("Name") != "ERA_Broken_Sides"
            or src[6].get("Name") != "ERA Broken_Front" or dst[6].get("Shader", "").lower() != "nodraw"
            or any(src[i].get("Shader", "").lower() != "at_layeredpaint" for i in (3, 6))):
        return False
    return any(f.get("Val", "").replace("\\", "/").lower() == missing for f in dst[3].iter("File"))

def _atlas_files(slot: ET.Element) -> tuple[str, str]:
    maps = {x.get('Map'): x.get('File', '').lower().replace('\\', '/')
            for x in slot.findall('./Textures/Texture')}
    return maps.get('Diffuse', ''), maps.get('LayerIndices', '')


def complete_source_slots(root: ET.Element, path: str, read_bytes, *,
                          restore_skin: bool = False) -> ET.Element:
    key = path.lower().replace('\\', '/')
    if restore_skin and key in SOURCE_RENDER_SLOTS:
        donor, rules = SOURCE_RENDER_SLOTS[key]
        slots = root.find('SubMaterials')
        data = read_bytes(donor)
        if slots is None or not data:
            return root
        base = parse_material_xml(data).findall('./SubMaterials/Material')
        for index, empty_name, base_name, skin_slot in rules:
            if index >= min(len(slots), len(base)):
                continue
            empty, source = slots[index], base[index]
            palette = empty.find('./LayeredConfig/File')
            slot_key = (key.rsplit('/', 1)[-1], index)
            expected = _EMPTY_TEMPLATE_PALETTES.get(slot_key)
            if expected:
                if palette is None or palette.get('Val', '').lower() != expected:
                    continue
            elif empty.find('LayeredConfig') is not None:
                continue
            glass = base_name in ('Glass_Transparent', 'Glass_transparent_colored') and (
                slot_key in {
                    ('cattb_spaced_armor_skin_cattb_battlepass04.mtl', 6),
                    ('bm-oplot_hull_skin_bm-oplot_ny.mtl', 8),
                    ('bm-oplot_turret_skin_bm-oplot_ny.mtl', 5),
                })
            if glass and not _atlas_files(source)[0].endswith('/glass_lights_atlas_transparent_d.tif'):
                continue
            if (empty.get('Name') != empty_name or empty.get('Shader') != 'NoDraw'
                    or empty.find('./Textures/Texture') is not None
                    or source.get('Name') != base_name
                    or source.get('Shader') != ('Glass' if glass else 'AT_LayeredPaint')):
                continue
            if skin_slot is not None:
                # Preserve the skin-specific weights and colour mask only
                # when the AO and ID maps refer to the same authored UV atlas.
                if (skin_slot >= len(slots) or slots[skin_slot].get('Shader') != 'AT_LayeredPaint'
                        or not all(_atlas_files(source)) or _atlas_files(slots[skin_slot]) != _atlas_files(source)):
                    continue
                source = slots[skin_slot]
            slots[index] = deepcopy(source)
            slots[index].set('Name', base_name)
        return root
    fallback = SOURCE_MISSING_SLOTS.get(key)
    if fallback is None:
        return root
    donor, index, name = fallback
    slots = root.find('SubMaterials')
    if slots is None or len(slots) != index:
        return root  # Never overwrite a slot subsequently authored by the game.
    data = read_bytes(donor)
    if data is None:
        return root
    source = parse_material_xml(data).findall('./SubMaterials/Material')
    if len(source) > index and source[index].get('Name') == name:
        slots.append(deepcopy(source[index]))
    return root
