"""Reviewed vehicle-specific assemblies. Keep skin/option and destroyed states separate."""
from pathlib import PurePosixPath as Path
import re


REVIEWED = {
    "BMPT-Proto", "BMPT-2017", "M2Bradley", "BTR-82A", "C1", "Centurion-AVRE",
    "Challenger1-Falc", "CV90-Mk4", "Gepard", "Griffin-50", "K21", "KTO-Rosomak-M1",
    "Leopard2A5", "Leopard2A4Revo", "M1128Stryker", "XM1-FSED", "XM8", "Marder-2-IFV",
    "Pereh", "BMPT", "SBS-Pindad", "ST1", "T-72B3-NoSkin", "T-80UM",
    "T-90-Burlak", "T-90A", "Type96B", "VBR", "VCAC-Mephisto", "VN-17",
    "Type9910", "B1Centauro", "BKM-1", "Challenger1", "CV90105-TML", "ELKE",
    "KTO-Rosomak", "Leopard2", "M1A1", "M60-2000", "T-80U", "Type89",
    "Type90", "VBLSWB", "Wiesel1-HOT", "ZUBR-PSP", "BMP-3", "C13-TUA",
    "EE-18-Sucuri-II", "DFSV", "FV101-Kastet", "Kampfpanzer70", "MBT-70", "Object287",
    "Seongun-915", "T-72B", "T-72-Wilk", "Type96", "XM1", "BMD-2",
    "FV4201", "FV4201-Mk11", "FV4201-Mk6-Promo", "ERC90-F4", "IT-1", "M60A3",
    "Rooikat76", "T-64A", "T-72Ural", "T-72A", "T-72M1", "Type74",
    "VBL-TOW", "Wiesel1", "AMX-30B2-Brenus", "BMD-1P", "BWP-1", "Centurion-MK11",
    "FV101-90", "LAV-150-90", "M60A1", "OA-82-Jarmila-2", "OF-40", "T-62M",
    "BMD-1", "FV4201-Mk2", "M108", "T-62", "PT-76", "M1A1-Storm",
}



def reconcile(resolver, tag, mode, skin, modules, root, parts, excluded, excluded_set,
              materials, overrides, add_mtl, nodes):
    """Apply exact source/slot corrections after the general selection and wreck pass."""
    from .asset_resolver import AttachmentSpec
    car = tag.removesuffix("_Hull01")
    live, wreck, armor = mode == "intact", mode == "wreck", mode == "armor"
    def has(suffix):
        return car + "_" + suffix in modules

    def file(name):
        if not name.endswith((".cga", ".cgf", ".chr", ".mtl")):
            name += ".cgf"
        return name if "/" in name else root + "/" + name

    def exclude(path):
        if path not in excluded_set:
            excluded_set.add(path)
            excluded.append(dict(path=path, reason="Inactive vehicle assembly or superseded attachment"))

    def restore(path):
        if path in excluded_set:
            excluded_set.discard(path)
            excluded[:] = [x for x in excluded if x["path"] != path]

    def drop(*names):
        paths = {file(n) for n in names}
        parts[:] = [p for p in parts if p.source_path not in paths]
        for path in sorted(paths):
            if resolver.pak_repo.exists(path):
                exclude(path)

    def remove(pattern):
        drop(*(p.source_path for p in parts if re.fullmatch(pattern, Path(p.source_path).stem)))

    def material(path, hint):
        if hint:
            target = file(hint + ".mtl") if not hint.endswith(".mtl") else file(hint)
            target = overrides.get(target, target)
            if resolver.pak_repo.exists(target):
                add_mtl(target)
                return target
        for raw in resolver._get_cry_meta(path).get("materials", ()):
            name = Path(raw.lower().replace("\\", "/")).stem
            folder = str(Path(path).parent)
            base = folder + "/" + name + ".mtl"
            if wreck and not name.endswith("_damaged"):
                damaged = folder + "/" + name + "_damaged.mtl"
                if resolver.pak_repo.exists(damaged):
                    base = damaged
            target = overrides.get(base, base)
            if target == base and live:
                target = next((m for m in materials if Path(m).stem.startswith(name + "_skin_")), base)
            if resolver.pak_repo.exists(target):
                add_mtl(target)
                return target
        return None

    def put(name, socket, role="attachment", *, hint=None, multiple=False, matrix=None):
        path = file(name)
        if not resolver.pak_repo.exists(path):
            return
        restore(path)
        ident = Path(path).stem
        if multiple:
            ident += "__" + socket
            parts[:] = [p for p in parts if not (p.source_path == path and p.parent_node == socket)]
        else:
            parts[:] = [p for p in parts if p.source_path != path]
        parts.append(AttachmentSpec(ident, path, socket, matrix, role, True,
                                    material_hint=material(path, hint),
                                    # Root CHRs have a source pose in the Cry node.
                                    explicit_placement=not (path.endswith(".chr") and socket == "root" and matrix is None)))

    def move(name, socket):
        for p in parts:
            if p.source_path == file(name):
                p.parent_node = socket
                p.transform_matrix = None
                p.explicit_placement = True

    def socket_origin(socket):
        # CGF already contains the socket rotation. Apply translation once.
        a = nodes[socket]
        return [1.,0.,0.,a[3], 0.,1.,0.,a[7], 0.,0.,1.,a[11], 0.,0.,0.,1.]

    def damaged(name):
        if wreck:
            for suffix in ("_damaged", "_broken"):
                if resolver.pak_repo.exists(file(name + suffix)):
                    return name + suffix
        return name

    if car in {"BMPT", "BMPT-Proto"}:
        # The 2017 directory prefix is shared. The six panel pivots match
        # the earlier rigs 1:1, but their socket numbering differs.
        first = 13 if car == "BMPT-Proto" else 1
        for ix in range(6):
            panel = f"bmpt-2017_era{ix+17:02d}_hull" + ("_broken" if wreck else "")
            put(panel, f"hull_armor_era{ix+first:02d}", "armor")
    if car in {"BMPT", "BMPT-2017"} and armor:
        move(("bmpt" if car == "BMPT" else "bmpt-2017") + "_nodest_cannon_atgm", "cannonbase_nodest")
    if car == "BMPT-2017" and live and "AC2021" in skin:
        put("bmpt_detachpart_hull", "hull")
    if car == "BKM-1":
        put(damaged("bkm-1_hull2"), "hull", "armor")

    if car in {"FV4201", "FV4201-Mk2", "FV4201-Mk6-Promo", "FV4201-Mk11"}:
        stillbrew = car in {"FV4201-Mk6-Promo", "FV4201-Mk11"} or has("Armor_Applique")
        if stillbrew:
            drop("chieftainmk5_detachparts_turret_chieftain", "chieftainmk5_nodest_turret_chieftain",
                 "chieftainmk11_nodest_turret_chieftainmk11")
        else:
            remove(r"chieftainmk5_(?:applique01_.*|nodest_turret_applique_chieftain)")
            drop("chieftainmk5_nodest_turret_applique_chieftain")
        if car == "FV4201-Mk6-Promo" and live:
            # The flexible joint's own CHR points to the netted barrel table.
            # Use the same UV-compatible material as both adjacent parts.
            for p in parts:
                if p.source_path == file("cannon_l11a5_skinned.chr"):
                    p.material_hint = material(p.source_path, "chieftainmk5_cannon_l11a5")
        if car in {"FV4201", "FV4201-Mk6-Promo"} and stillbrew and not wreck:
            drop("chieftainmk5_turret_smokecaps")
            put("chieftainmk5_turret_smokecaps_g", "smoke_caps")

    if car in {"Centurion-AVRE", "Centurion-MK11"}:
        put(damaged(root.split("/")[-1] + "_sideskirt01_hull"), "hull", "armor")
    if car == "Gepard" and not wreck:
        put("gepard_radar_target", "cannonbase02")
    if car == "T-90-Burlak":
        move(damaged("t-90_cannon_burlak_mg"), "cannon02")
    if car == "M2Bradley" and armor:
        put("m2bradley_cannon_atgm", "cannon02", "cannon")
    if car == "CV90-Mk4" and not wreck:
        # 03/04 are on the turret, 05/06 on additionalbarrel. They are
        # the two cylinder pairs of the folding launcher, not four rounds.
        parts[:] = [p for p in parts if not (p.source_path == file("cv90-mk4_missile01_turret_mk4")
                                             and p.parent_node in {"missile03","missile04","missile05","missile06"})]
        for j in range(1, 5):
            put(f"cv90-mk4_piston{j:02d}_turret_mk4", f"missile{j+2:02d}")
    if car == "K21" and not wreck:
        drop("k21-s6_cannon_atgm")
        put("k21-s6_missile04", "missile05", "missile", multiple=True)
    if car == "Type89" and not wreck:
        put("type89_missile", "missile02", "missile", multiple=True)
    if car == "FV101-Kastet" and not wreck:
        for n in ("missile01", "missile02"):
            put("scorpion90_" + n, n, "missile")
    if car == "FV101-90":
        remove(r"scorpion90_cannon_ztm-1.*")
        put(damaged("scorpion90_cannon_cockerillmk3"), "cannon", "cannon")
    if car == "C13-TUA":
        put(damaged("c13-tua_misslemount"), "cannon02")
        if armor:
            # The 212-face turret proxy shares the lower pivot and width
            # of g_mount. The separate upper GHD stays with the cannon.
            put("c13-tua_nodest02_turret_c13-tua", "cannon02", "armor")
    if car == "Object287" and not wreck:
        put("missile01", "missile01")
        move("object287_missile", "missile05")
    if car == "Seongun-915" and not wreck:
        drop("seongun-915_cannon02", "seongun-915_cannon02_missile01")
        put("seongun-915_cannon02upgrade", "cannon02", "cannon")
        for n in ("missile01", "missile02"):
            put("seongun-915_cannon02upgrade_missile01", n, "missile", multiple=True)
    if car == "VBLSWB" and not wreck:
        drop("vblswb_atgm_missile01", "vblswb_missile_vblswb")
        move("vblswb_turret_atgm", "turret")
        for j in range(1, 5):
            put("vblswb_missile01_atgm", f"missile{j:02d}", "missile", multiple=True)
    if car in {"Wiesel1-HOT", "Wiesel1"}:
        hot = car == "Wiesel1-HOT"
        kind = "hot" if hot else "atmtow"
        remove(r"wiesel1tow_.*" + ("atmtow" if hot else "hot") + ".*")
        if hot:
            remove(r"wiesel1tow_cannon_atgm.*|cannon_atgm_skinned")
        else:
            put(damaged("wiesel1tow_cannon_atgm"), "cannonbase", "cannon")
        base = "wiesel1tow_turret_" + kind + "_base"
        if not wreck or resolver.pak_repo.exists(file(base+"_damaged")):
            put(damaged(base), "hull")
    if car == "VickersMk7" and not has("Local_LongBarrel"):
        # The short L44 fits the native cannon socket directly. The coax
        # is already part of the Vickers mantlet, including the wreck.
        folder = "objects/vehicles/mbt/leopard2a5/"
        barrel = "leopard2a5_cannon_l44" + ("_damaged" if wreck else "")
        mtl = folder + barrel + ".mtl"
        if live and "Skin_Camo" in skin:
            mtl = (folder + "materials/skin_vickersmk7_vanquisher/"
                   "leopard2a5_cannon_l44_skin_vickersmk7_vanquisher.mtl")
        if resolver.pak_repo.exists(file(folder+barrel)) and "cannon" in nodes:
            drop("vickersmk7_cannon", "vickersmk7_cannon_damaged")
            frame = list(nodes["cannon"])
            if wreck:
                # Offset measured between the intact and damaged mantlet rims.
                frame[7] += .0335
                frame[11] += .0476
            put(folder+barrel, "cannon", "cannon", hint=mtl, matrix=frame)
    if car == "PT-76":
        model = "model1" if has("Local_Model1") else "model2"
        remove(r".*d-56t-model[12].*")
        put(damaged("pt-76_cannon_d-56t-" + model), "cannon", "cannon")
        put(damaged("pt-76_cannonbase_pt-76_d-56t-" + model), "cannonbase", "cannon")
        if live:
            put("cannonbase_pt-76_d-56t-" + model + "_skinned.chr", "root", "cannon")

    if car == "KTO-Rosomak":
        # SpacedArmor_Default uses the stock plates. The two M1 upgrades
        # also carry mirrors, the bow box and turret side panels.
        remove(r"kto-rosomak_applique01_(?:hull|turret_kto-rosomak)_m1(?:_damaged)?")
    if car == "KTO-Rosomak-M1":
        # Wataha explicitly replaces Armor_Spaced02 even without the module.
        level = "02" if has("Armor_Applique") or "_WTA_" in skin else "01"
        remove(r"kto-rosomak-m1_applique0[12]_hull_m1.*")
        put(damaged(f"kto-rosomak-m1_applique{level}_hull_m1"), "hull_armor_spaced_stock01", "armor")
    if car == "VBR":
        remove(r"vbr_(?:turret_vbr|detachparts_hull_vbr|cannon_arx20|cannonbase_vbr_arx20|nodest_.*vbr).*"
               r"|cannonbase_vbr_arx20_skinned|vbr_aps_hull(?:_damaged|_broken)?")
        put(damaged("vbr_turret_atgm"), "turret", "turret")
        put(damaged("vbr_cannonbase_atgm_mpcv"), "cannonbase", "cannon")
        if live:
            put("cannonbase_atgm_mpcv_skinned.chr", "root", "cannon")
        if armor:
            put("vbr_cannon_atgm", "cannon", "cannon")
        if has("Armor_APS"):
            remove("vbr_aps_hull_atgm.*")
            put(damaged("vbr_aps_hull_atgm"), "hull_aps", "armor")
    if car == "VCAC-Mephisto" and has("Armor_APS"):
        put(damaged("mephisto_aps_hull"), "hull_aps", "armor")
    if car == "C1" and has("Armor_APS") and has("Armor_Applique"):
        remove("c1_aps_hull.*")
        put(damaged("c1_aps01_hull"), "hull_aps", "armor")
    if car == "B1Centauro":
        remove("b1centauro_aps_hull.*")
    if car in {"XM1-FSED", "M1A1", "M1A1-Storm"}:
        remove("m1a1_detachparts_turret_m1a1.*")
    if car == "M1A1-Storm":
        # Keep the heavy gun integral to the Storm basket, and its own mantlet.
        drop(damaged("m1a1_cannonbase_m1a1_m256"))
        put(damaged("m1a1storm_cannonbase"), "cannonbase", "cannon")
    if car == "Challenger1-Falc":
        remove("challenger1_(?:applique01_hull|detachparts02_hull|era[0-9]+_hull).*")
    if car == "Challenger1":
        if not has("Armor_ERA"):
            remove("challenger1(?:-s7th02)?_(?:applique01.*|children_dekal|era[0-9]+_hull.*)")
        elif "ChildrensDay20" in skin and not wreck:
            # The 20 + 308 decal triangles are embedded in the themed CGF.
            drop("challenger1_applique01_hull", "challenger1_children_dekal")
            put("challenger1_applique01_children_hull", "hull", "armor")
    if car == "Griffin-50":
        remove("griffin_(?:applique|detachparts02)_hull.*")
        if not wreck:
            put("griffin_detachparts_hull", "hull")
    if car in {"Leopard2A4Revo", "Leopard2"}:
        remove(r"leopard2_(?:applique01|cage01|aps_turret_leopard2).*")
        if car == "Leopard2A4Revo":
            put(damaged("leopard2a4revo_aps_turret_leopard2a4revo"), "turret_aps", "armor")
            if live and "GUD18" in skin:
                # Wire and muzzle use the two L44 charts, but the skin's
                # Cannon Custom is a solid barrel finish, also over slot 2.
                raw = file("leopard2_cannon_l44.mtl")
                for p in parts:
                    if p.source_path == file("leopard2a4revo_detachparts_cannonbase_leopard2a4revo"):
                        add_mtl(raw)
                        p.material_hint = raw
                    elif p.source_path.startswith(root+"/leopard2_cannon") and raw in overrides:
                        p.material_hint = overrides[raw]
    if car == "XM8":
        remove("xm8_applique01_(?:hull|turret_xm8).*")
        if has("Armor_Applique"):
            remove("xm8_detachparts_hull.*")
    if car == "T-80UM":
        put("objects/vehicles/mbt/t-80u/t-80u_applique01_hull" + ("_damaged" if wreck else ""),
            "hull", "armor")
    if car == "Pereh" and armor:
        put("pereh_launcher_atgm_cannoncollision", "cannon02", "cannon")
    if car == "M108" and wreck:
        add_mtl(file("m108_hull.mtl"))
    if car == "ST1":
        add_mtl(file("st1_hull.mtl"))
    if car == "ST1" and live:
        put("cannonbase_skinned_st1.chr", "root", "cannon")
    if car == "Leopard2A5" and live:
        if "GUD20" in skin:
            put("leopard2a5_cannonbase_leopard2a5_l44", "cannonbase", "cannon")
        move("leopard2a5_turret_barracuda.chr", "turret")
    if car == "Type90" and live and "AC2020" in skin:
        put("type90_cannonbase_type90_l44", "cannonbase", "cannon")
    if car == "CV90105-TML":
        remove("griffin_50_bp7_.*")
    if car == "ELKE":
        remove("cv90105_.*")
        if wreck:
            # The damaged base is the same rear arm with the optic baked in.
            put("elke_cannonbase_damaged", "turret_misc", "cannon", matrix=list(nodes["turret_misc"]))
            # Register the damaged tube to the shared recoil sleeve & forward trunnions.
            frame = list(nodes["cannon"])
            frame[7] += .1796875
            frame[11] -= .1302185
            put("elke_cannon_damaged", "cannon", "cannon", matrix=frame)
        elif live:
            move("elke_cannonbase", "turret_misc")
        if not wreck:
            put("elke_turret_smokecaps", "smoke_caps")
    if car == "BMP-3" and has("Armor_ERA"):
        remove("bmp-3_detachparts_turret_bmp-3.*")
        # SpacedArmorPart = BMP-3_ERA_SpacedArmor, distinct from the
        # four breakable blocks and the rear cage. No separate damaged CGF.
        put("bmp-3_era_applique01_turret_bmp-3", "turret_armor_spaced01", "armor")
    if car == "ZUBR-PSP":
        remove("zubr_smoke(?:caps|launchers)_hull.*")
        if not wreck and has("Armor_Turret02"):
            for j in range(1, 5):
                put("objects/vehicles/td/m1134/m1134_missile_bgm-71a", f"missile{j:02d}", "missile", multiple=True)

    if car == "Pereh" and armor:
        for part in parts:
            for item in ("basement", "sight", "sight_antenna"):
                if part.source_path == file("pereh_launcher_" + item):
                    move("pereh_nodest_launcher_" + item, part.parent_node)
                    for ref in parts:
                        if ref.source_path == file("pereh_nodest_launcher_" + item):
                            ref.transform_matrix = part.transform_matrix
    if car == "EE-18-Sucuri-II" and not wreck:
        # The lower end of g_base is 32 cm below the bore.
        move("sucuri_gun01_base", "turret_misc")
    m1r = car == "T-72M1" and "PLID22" in skin
    modern_a = car == "T-72A" and root.endswith("/t-72b")
    if car in {"T-72M1", "T-72-Wilk"} or modern_a:
        if live and "hatch" in nodes:
            # Use the local port CGF, whose origin is on its hinge.
            port = "t-72a" if modern_a or m1r else "t-72m1"
            remove("t-72[abm1]+_ejectionport_.*")
            put(f"{port}_ejectionport_turret_{port}", "hatch", matrix=socket_origin("hatch"))
        if wreck:
            remove("t-72[abm1]+_ejectionport_.*|.*_smokecaps_turret.*")
        if car == "T-72M1":
            if "S7TH02" in skin:
                # The alternate CDF changes the main hull. Its only attachment
                # is still the common one, not the M1-specific fenders.
                put(damaged("t-72m1_detachparts01_hull"), "hull")
            if "Wittmann" not in skin and (wreck or not m1r):
                put(damaged("t-72a_detachparts01_turret_t-72a"), "turret_misc")
    if m1r and not wreck:
        # The M1R skin explicitly swaps the lamp for an empty marker and
        # substitutes the Wilk CHR for the A cover. Do not re-add either.
        drop("t-72b_cannon_ik", "cannonbase_t-72a_2a46m_skinned.chr")
    elif car in {"T-72B", "T-72M1"} and not wreck:
        put("t-72b_cannon_ik", "cannon02")
    if car in {"T-72M1", "T-72-Wilk"}:
        drop("cannonbase_skinned.chr")
        if car == "T-72M1":
            drop("t-72b_smokecaps_turret_t-72b")
            if not wreck:
                put("t-72a_smokecaps_turret_t-72a", "smoke_caps")
            if live and "Wittmann" not in skin and "PLID22" not in skin:
                put("t-72m1_noeffect01_turret_t-72m1", "turret")
            put(damaged("t-72a_cannonbase_t-72a_2a46m"), "cannonbase", "cannon")
        if live and not m1r:
            put(("cannonbase_t-72m2wilk" if car == "T-72-Wilk" else "cannonbase_t-72a_2a46m")
                + "_skinned.chr", "root", "cannon")
    if car == "Type96":
        remove("type96_(?:applique.*_turret|era[0-9]+_(?:turret|hull)).*")
    if car == "XM1" and wreck:
        drop("xm1_smokecaps_turret")
    if car == "BMD-2":
        remove("bmd-2m_.*")
        if wreck:
            drop("bmd-2_noeffect01_turret_b-30", "bmd-2_detachparts_hull",
                 "bmd-2_missile_bgm-71a", "bmd-2_smokecaps_turret")
        if armor:
            put("bmd-2_cannon_atgm", "cannon02", "cannon")
    if car == "ERC90-F4":
        remove("erc-90_aps_turret_erc-90.*")
    if car == "IT-1" and wreck:
        remove("it-1_(?:missile.*|wing.*)")
    if car == "M60A3" and has("Armor_ERA"):
        remove("m60a3_detachparts_turret_m60a3.*")
    if car == "M60A1" and "S7TH02" in skin and not wreck:
        if not has("Armor_ERA"):
            put("m60a1_detachparts_turret_era_s7th02", "turret_misc02")
        else:
            drop("m60a3_detachparts01_turret_m60a3", "m60a3_detachparts01_hull")
    if car == "T-64A" and has("Armor_ERA"):
        remove("t-64a_(?:detachparts_hull|detachparts_turret_t-64a|applique0[12]_(?:hull|turret_t-64a)).*")
        # Roof Applique 07-11 intersects the actual ERA 01 roof pack.
        remove("t-64a_era(?:0[789]|1[01])_turret_t-64a.*")
    if car == "T-72Ural" and "PLID2020" in skin and not has("Armor_Applique"):
        put(damaged("t-72_detachparts_hull"), "hull")
    if car == "T-72Ural" and has("Armor_Applique"):
        remove("t-72_detachparts_hull.*")
    if modern_a:
        if wreck:
            # 11948 shared triangles already use the common hull frame.
            # Cancel only the damaged CGF's non-reset root translation.
            put("t-72a_detachparts01_hull_damaged", "hull",
                matrix=[1.,0.,0.,-.01468044, 0.,1.,0.,.08405992, 0.,0.,1.,0., 0.,0.,0.,1.])
        era = has("Armor_ERA")
        if live:
            put("cannonbase_t-72a_2a46m_skinned.chr", "root", "cannon")
            hull_skin = overrides.get(file("t-72b_hull.mtl"), "")
            lamp_skin = hull_skin.replace("t-72b_hull_skin_", "t-72b_turret_skin_") if "_skin_" in hull_skin else None
            put("t-72b_cannon_ik", "cannon02", hint=lamp_skin)
        if era:
            # Turret02 has a single eight-tube cluster at the left socket.
            drop("t-72a_smokecaps_turret_t-72a")
            if not wreck:
                put("t-72b_smokecaps_turret_t-72b", "smoke_caps", hint=lamp_skin if live else None)
            # AB combines both turret accessory groups in a single component.
            remove("t-72a_detachparts0[12]_turret_.*")
            for j in range(1,26):
                socket = f"hull_armor_era{j:02d}"
                if socket in nodes:
                    # 01_damaged contains the complete bank, not block 01.
                    item = f"t-72b_era{j:02d}_hull" + ("_broken" if wreck else "")
                    put(item, socket, "era", matrix=None if armor else socket_origin(socket))
        elif live:
            put("t-72a_noeffect01_turret_t-72a", "noeffect02")
    if car == "AMX-30B2-Brenus" and wreck and not has("Armor_ERA"):
        for kind in ("turret", "hull", "cannonbase"):
            drop(f"amx-30b2-brenus_detachparts_{kind}_damaged")
            prefix = "amx-30b_" if kind == "cannonbase" else ""
            put(f"{prefix}amx-30b2_detachparts_{kind}_damaged", kind)
    if car == "BMD-1P":
        remove("bmd-1_(?:cannon_atgm.*|atgm_missile|turret_smokecaps|nodest_cannonbase_bmd-1p_2a28)")
        if armor:
            put("bmd-1p_cannon_atgm", "cannon02", "cannon")
    if car == "BMD-1" and armor:
        # File label says 1P, internal physics name says BMD-1. The mesh
        # matches the 1.07 m rail, not the offset post on 1P.
        drop("bmd-1p_cannon_atgm")
        put("bmd-1_nodest_cannonbase_bmd-1p_2a28", "cannon03", "cannon")
    if car == "LAV-150-90" and wreck:
        drop("lav-150-90_smokecaps_turret")
    if car == "OA-82-Jarmila-2":
        move("oa-82-jarmilla_noeffect01_hull", "hull")
    if car == "OF-40" and wreck:
        drop("cannonbase_of-40_otomelara52_skinned.chr")
        put("of-40_cannon_otomelara52_damaged", "cannon", "cannon")
        put("of-40_cannonbase_of-40_otomelara52_damaged", "cannonbase", "cannon")
    if car == "T-62M":
        drop("t-62_spacedstock01_turret_t-62")
        put("t-62_spacedstock01_turret_t-062m", "turret_armor_spaced_stock01", "armor")
        if wreck:
            drop("t-62_detachparts_turret", "t-62_detachparts02_turret", "t-62_turret_smokecaps")
    if car == "T-62":
        drop("t-62_turret_smokecaps")
        if live:
            put("cannonbase_t-62_u-5ts_skinned.chr", "root", "cannon")

    if car == "BTR-82A" and has("30mm_Cannon02") and live:
        for j in range(1, 5):
            put("objects/vehicles/afv/kornet-em/kornet-em_missle01", f"missile{j:02d}", "missile", multiple=True)
    if car == "T-72B3-NoSkin" and "DotF2025" in skin and live:
        # Keep the CDF instance key, else conversion adds a second copy.
        for p in parts:
            if p.source_path == file("dotf2025_turret1"):
                p.parent_node = "turret"
                p.transform_matrix = [1.,0.,0.,0., 0.,1.,0.,0., 0.,0.,1.,0., 0.,0.,0.,1.]
                p.explicit_placement = True
    if car == "T-90A" and live:
        move("t-90_camonet_turret_t-90a", "turret")
    if car == "T-80U" and live:
        move("t-80u_skid2021_hull", "hull_misc")
    if car == "Type74" and wreck:
        remove("type74_summermarathon_.*")
        put("type74_turret_damaged", "turret", "turret")
    if car in {"SBS-Pindad", "Type74"} and "BattlePass05" in skin and live:
        # BP5 occupies the stock detachable fittings. FX are not static parts.
        prefix = "pindad" if car == "SBS-Pindad" else "type74"
        drop(prefix + "_bp5enginefx", prefix + "_detachparts01_hull")
    if car == "Wiesel1":
        if wreck:
            drop("wiesel1tow_turret_smokecaps")
        elif live:
            for j in ("01", "02"):
                put(f"wiesel1tow_noeffect{j}_hull", "noeffect"+j, matrix=socket_origin("noeffect"+j))
    if car == "C13-TUA" and armor:
        put("c13-tua_spacedstock02_turret_c13-tua", "turret_armor_spaced_stock02", "armor")
    if car == "Type9910" and has("Armor_APS"):
        # JD-3 on Type99A has a pedestal. The short Type98 head alone
        # ends 136 mm above the plate beneath the 9910 APS socket.
        remove("type98_aps_turret_type98.*")
        put("objects/vehicles/mbt/type99a/type99a_aps_turret" + ("_broken" if wreck else ""),
            "turret_aps", "armor")

def skin_charts(tag, skin):
    if tag == "KTO-Rosomak_Hull01" and "Winged-Hussar" in skin:
        prefix = "objects/vehicles/afv/kto-rosomak/textures/new/0_skin/kto-rosomak-winged hussar_skin_bundle/bakeside1_kto_"
        return {3: prefix + "era_basecolor.dds", 5: prefix + "applique_basecolor.dds"}
    if tag == "VN-17_Hull01" and "IWD23" in skin:
        return {8: "objects/vehicles/afv/vn-17/textures/new/iwd2023/addedmesh/base_color.dds"}
    if tag == "Kampfpanzer70_Hull01" and "Kampfpanzer70Camo" in skin:
        return {1: "objects/vehicles/textures_universal/decals_signage/german/ironcross_decal.dds"}
    return {}

def apply_cross(rgb, data, chart):
    """Use the neutral iron cross on both sides, not the red-tinted variant."""
    import hashlib
    import numpy as np
    from .geometry_converter import _read_cry_chunks, _chunk_data_offset
    if hashlib.sha256(data).hexdigest() != "9d0ae9b039599c9b3171acdf9325f0981931133b0f564f39c0d72bc5f4f7c424":
        return
    ver, chunks = _read_cry_chunks(data)
    off = {cid: _chunk_data_offset(ver, o)+24 for t, _, o, cid, _ in chunks if t == 0xCCCC0016}
    pos = np.frombuffer(data, "<f2", 18255*4, offset=off[67]).reshape(-1,4)[:,:3].astype(float)
    uv = np.frombuffer(data, "<f4", 18255*2, offset=off[69]).reshape(-1,2)
    ix = np.frombuffer(data, "<u2", 56433, offset=off[70]).reshape(-1,3)
    h,w = rgb.shape[:2]
    # Slot 2 / 4 in turret space. Project on facing plate triangles only.
    # Width is a static approximation within the clear plate region.
    for center, frame in (
        ((-1.536,-.887,.446), ((.388,0,-.922),(-.922,0,-.388),(0,1,0))),
        ((1.385,-.151,.449), ((-.003,-.460,.888),(1,-.001,.003),(0,.888,.460))),
    ):
        local = ((pos-center) @ np.array(frame))[ix]
        normal = np.cross(local[:,1]-local[:,0], local[:,2]-local[:,0])
        ok = ((normal[:,2] > .55*np.linalg.norm(normal,axis=1))
              & (local.min(1) < (.19,.19,.05)).all(1) & (local.max(1) > (-.19,-.19,-.05)).all(1))
        for tri, xyz in zip(uv[ix[ok]],local[ok]):
            px=tri*(w,h)
            lo=np.maximum(np.floor(px.min(0)).astype(int),0)
            hi=np.minimum(np.ceil(px.max(0)).astype(int),(w,h))
            basis=px[1:]-px[0]
            if (hi<=lo).any() or abs(np.linalg.det(basis))<1e-6:
                continue
            yy,xx=np.mgrid[lo[1]:hi[1],lo[0]:hi[0]]
            bary=(np.stack((xx,yy),-1)+.5-px[0]) @ np.linalg.inv(basis)
            at=xyz[0]+bary @ (xyz[1:]-xyz[0])
            draw=((bary>=0).all(-1)&(bary.sum(-1)<=1)&(np.abs(at)<(.19,.19,.05)).all(-1))
            if not draw.any():
                continue
            x,y=xx[draw],yy[draw]
            u,v=(at[draw,:2]/(.38,-.38)+.5).T
            rgba=chart[(v*chart.shape[0]).astype(int),(u*chart.shape[1]/2).astype(int)]
            rgb[y,x] += rgba[:,3:4]*(rgba[:,:3]-rgb[y,x])
