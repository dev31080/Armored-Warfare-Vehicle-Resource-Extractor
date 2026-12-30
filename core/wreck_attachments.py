"""Narrow wreck-only overrides for verified meshes, never generic name filters.

The same file may legitimately be placed twice, or may be the only panel on
another body. The catalog describes observed *instances* and the visible
replacement in that layout. An unrecognized resource version retains the part.
"""
from __future__ import annotations

from collections import Counter
from functools import lru_cache
import json
from pathlib import Path


@lru_cache(maxsize=1)
def catalog() -> dict:
    path = Path(__file__).resolve().parents[1] / "data" / "wreck_attachments.json"
    if not path.is_file():
        return {}
    data = json.loads(path.read_text(encoding="utf-8"))
    if data.get("version") != 1:
        return {}
    return data["vehicles"]


def _same(spec, desc) -> bool:
    # Do not conflate a template and its second, independently placed instance.
    return (spec is not None and spec.visible and spec.source_path == desc["path"]
            and spec.parent_node == desc["parent"] and spec.category == desc["role"]
            and bool(spec.explicit_placement) == desc.get("explicit", False)
            and list(spec.transform_matrix or ()) == desc.get("matrix", []))


# The damaged replacement of these skins is a CGA, while its three extra
# meshes live on the corresponding CDF. Keep the CDF's own parents. Never
# import another skin's intact meshes or assign a guessed transform.
_SKIN_CDF_DAMAGE = {
    ("M1A2_Hull01", "M1A2_MadMax_Skin_Bundle"): (
        "objects/vehicles/mbt/m1a2",
        ("m1a2madmax--m1a2madmax.cdf", 3732837415),
        ("m1a2--m1a2_damaged.cga", 314105867),
        {"turret": ("m1a2madmax_turret", 445566472),
         "hull": ("m1a2madmax_applique01_hull", 1730533569),
         "cannon": ("m1a2madmax_cannon", 620644776)}),
    ("LAV-600_Hull01", "LAV-600_MadMax_Skin_Bundle"): (
        "objects/vehicles/td/lav-600",
        ("lav-600--madmax.cdf", 2611901006),
        ("lav-600--madmax_damaged.cga", 1551970097),
        {"turret": ("lav-600madmax_turret_applique", 998576530),
         "hull": ("lav-600madmax_hull_applique", 178318737),
         "cannon": ("lav-600madmax_cannon_applique", 852921756)}),
}


def _source_matches(repo, path, checksum):
    rec = repo.get_entry(path)
    return rec is not None and (rec.crc & 0xffffffff) == checksum


def visible_upgrade_source(repo, body, candidates):
    prefix = "objects/vehicles/mbt/t-80bvm/t-80bvm"
    proxy = prefix + "_aps_turret_damaged.cgf"
    mesh = prefix + "_turret_aps_damaged.cgf"
    if (body == prefix + "--t-80bvm_damaged.cga"
            and proxy in candidates and mesh in candidates
            and _source_matches(repo, body, 976327267)
            and _source_matches(repo, proxy, 231036912)
            and _source_matches(repo, mesh, 1822854724)
            and _source_matches(repo, prefix + "_spaced_armor_damaged.mtl", 3657407438)):
        return mesh
    return None


def skin_wreck_mounts_for(tag, skin, body, cdf, attachments, repo):
    config = _SKIN_CDF_DAMAGE.get((tag, skin))
    if not config:
        return set()
    root, frame, shell, allowed = config
    if (body != f"{root}/{shell[0]}" or cdf != f"{root}/{frame[0]}"
            or not _source_matches(repo, body, shell[1]) or not _source_matches(repo, cdf, frame[1])):
        return set()
    approved = set()
    for att in attachments:
        node = att["parent_node"].lower()
        if node not in allowed or att["part_id"].lower() != "applique_" + node:
            continue
        stem, checksum = allowed[node]
        path = f"{root}/{stem}_damaged.cgf"
        if att["source_path"] == f"{root}/{stem}.cgf" and _source_matches(repo, path, checksum):
            approved.add(path)
    return approved


def protected_overlays(tag, skin, replacements, destinations):
    protected = set(replacements) | set(destinations)
    if (tag == "T-14-152_Hull01" and skin in
            {"T-14-152_Koschei_Skin_Bundle", "T-14-152_OKOK_Skin_Bundle"}):
        root = "objects/vehicles/mbt/t-14armata"
        old = root + "/t-14armata_cannon_mg.cgf"
        sub = replacements.get(old, {})
        # This substitution supplies an intact skin only. _pick_sub_geom()
        # returns no wreck file; the same audited unsupported original remains.
        if (old not in destinations and sub.get("_is_skin") == "1"
                and sub.get("normal") == root + "/skingeometry/koschei/needle/needle.cdf"
                and not sub.get("destroyed") and not sub.get("damaged")):
            protected.discard(old)
    return protected


def _unmounted_boxer(tag, body, cdf, unique, actual, protected, repo):
    # 05 happens to hit a visible slot on the shared damaged MTL, but it is
    # for a different UV atlas. There is no 05 damaged object or socket, and
    # its remaining vertices do not meet the body. Other choices are unaffected.
    if tag != "Boxer-Tracked_Hull01" or "cannon02" in actual:
        return False
    root = "objects/vehicles/afv/boxertracked"
    part = root + "/boxertracked_cannon05.cgf"
    owner = root + "/boxertracked_turret_damaged.cgf"
    return (part not in protected and body == root + "/boxertracked--boxertracked_damaged.cga"
            and cdf == root + "/boxertracked--boxertracked.cdf"
            and _same(unique.get("boxertracked_cannon05"), dict(path=part, parent="cannon02", role="cannon"))
            and _same(unique.get("boxertracked_turret_damaged"), dict(path=owner, parent="turret", role="turret"))
            and _source_matches(repo, body, 1396340653) and _source_matches(repo, cdf, 3454002735)
            and _source_matches(repo, part, 2715709122) and _source_matches(repo, owner, 1078387984)
            and _source_matches(repo, root + "/boxertracked_cannon_damaged.mtl", 1625226865))


def use_centre_suspension(repo, body, part):
    # The other file is a byte-identical Jaguar assembly with its own sides.
    # The local damaged CDF has an explicitly empty suspension binding. Retain
    # the centre piece with the local pair of CHRs and the damaged wheel atlas.
    base = "objects/vehicles/td/type625e/"
    if (body != base + "type625e--type625e_damaged.cga"
            or part != base + "type625e_detach_suspension.cgf"):
        return False
    sources = (
        ("type625e--type625e_damaged.cga", 2253667183),
        ("type625e--type625e_damaged.cdf", 2979255528),
        ("type625e--type625e.cdf", 3262491517),
        ("type625e_detach_suspension.cgf", 2512653933),
        ("type625e_detach_suspension_damaged.cgf", 1611545247),
        ("type625e_hull_damaged.mtl", 928964320),
        ("suspension_left.chr", 2867293255),
        ("suspension_right.chr", 3257525756),
    )
    return all(_source_matches(repo, base + path, checksum)
               for path, checksum in sources)


def mephisto_hatch_transfer(repo, body, cdf, parts, protected):
    """Return the static damaged parent frame only for the measured pair.

    Parent geometry moved independently of the unchanged hatch mesh. Match
    the parent with corresponding UV triangles, then apply that rigid motion
    to the original socket. This is a static reconstruction, not an ANM pose.
    """
    prefix = "objects/vehicles/td/mephisto/mephisto"
    if body != prefix + "--mephisto_damaged.cga" or cdf != prefix + "--mephisto.cdf":
        return None
    child = prefix + "_hatch02_damaged.cgf"
    carrier = prefix + "_cannonbase_mephisto_damaged.cgf"
    children = [p for p in parts if p.source_path == child]
    parents = [p for p in parts if p.source_path == carrier]
    if len(children) != 1 or len(parents) != 1:
        return None
    target, owner = children[0], parents[0]
    if (target.part_id != "mephisto_hatch02_damaged" or target.parent_node != "hatch02"
            or owner.parent_node != "cannonbase"
            or any(p.explicit_placement or p.transform_matrix is not None or not p.visible
                   for p in (target, owner))):
        return None
    refs = {
        body: 2588654192, cdf: 2789320395, child: 1018977841, carrier: 178397925,
        prefix + "--mephisto.cga": 1510462119,
        prefix + "_cannonbase_mephisto.cgf": 1289264756,
        prefix + "_hatch02.cgf": 1162727634,
    }
    if protected.intersection(refs) or not all(_source_matches(repo, p, c) for p, c in refs.items()):
        return None
    return target, [
        0.9945610909080244, 0.019312934052894092, -0.10234865426622906, 0.29966687525299596,
        -2.431117362613811e-06, 0.9826626916432141, 0.18540235825523602, -0.5376903888809915,
        0.10415486760554782, -0.18439372286165756, 0.9773181255473006, -0.12310690889809939,
        0.0, 0.0, 0.0, 1.0
    ]


def select_overlays(tag, body, cdf, parts, resolver, protected):
    """Return {part_id: reason}. Only consumed by the wreck assembly pass."""
    layout = catalog().get(tag, {}).get("layouts", {}).get(body)
    if not layout or cdf not in layout["cdf"]:
        return {}
    checked = {}

    def known(path):
        if path not in checked:
            record = resolver.pak_repo.get_entry(path)
            checked[path] = (record is not None and
                             (record.crc & 0xffffffff) == layout["crc"].get(path))
        return checked[path]

    if not known(body) or not known(cdf):
        return {}
    ids = Counter(p.part_id for p in parts)
    unique = {p.part_id: p for p in parts if ids[p.part_id] == 1}
    # Check the actual CGA, not the donor skeleton used for static placement.
    actual = resolver._get_cry_meta(body).get("node_set")
    if not actual:
        return {}
    found = {}
    owners = set()
    for match in layout["pairs"]:
        if cdf not in match["cdf"]:
            continue
        a, b = match["part"], match["owner"]
        if a["parent"] in actual:
            continue
        cover = match.get("substituted_door")
        if cover:
            # An intact substitute door on these layouts would close the open
            # hull again. The damaged outer cover is a separate visible mesh.
            if (tag not in {"BMP-2M_Hull01", "BTR-82A_Hull01"} or a["id"] != "animated01"
                    or not a["path"].endswith("/door_skinned02.chr")
                    or a["path"] not in protected
                    or getattr(unique.get(a["id"]), "notes", "") != "Applied via GeometrySubstitutions"
                    or not _same(unique.get(cover["id"]), cover) or not known(cover["path"])):
                continue
            owners.add(cover["id"])
        elif a["path"] in protected:
            continue
        if not (_same(unique.get(a["id"]), a) and _same(unique.get(b["id"]), b)):
            continue
        if not (known(a["path"]) and known(b["path"])):
            continue
        owners.add(b["id"])
        found[a["id"]] = f"Wreck layout ({match['reason']}), retained {b['id']}"
    if _unmounted_boxer(tag, body, cdf, unique, actual, protected, resolver.pak_repo):
        owners.add("boxertracked_turret_damaged")
        found["boxertracked_cannon05"] = "Wreck layout (unmounted intact atlas), retained boxertracked_turret_damaged"
    # A companion must survive independently. Ambiguous chains fail open.
    return {pid: why for pid, why in found.items() if pid not in owners}

def refresh_wreck_preview(tag, skin, modules):
    """Only bump keys for confirmed changes to this effective wreck layout."""
    coverage = catalog().get(tag, {}).get("refresh", ())
    return coverage is True or [skin, list(modules)] in coverage


def _detached_back_panel(tag, rule, by_id, crc):
    """The five old shells have no separable draw after their support moves.

    These specific two-triangle backs have the exact boundaries of the outer
    section already captured by the damage mesh. A normal partial replacement
    must keep all non-repeated faces, including other independent draws.
    """
    if tag != "Seongun-915_Hull01" or rule["body_crc"] != 3459003810:
        return False
    p, owner = rule["part"], rule["owner"]
    approved = {
        "seongun-915_era13_hull_broken": (3288104673, 88),
        "seongun-915_era14_hull_broken": (2131536387, 44),
        "seongun-915_era15_hull_broken": (3144246381, 44),
        "seongun-915_era16_hull_broken": (3878460617, 44),
        "seongun-915_era17_hull_broken": (3493435965, 88),
    }
    if (approved.get(p["id"]) != (p["crc"], p["faces"])
            or owner["id"] != "seongun-915_era01_damaged" or owner["crc"] != 2251883904
            or rule["runs"] != [[0, p["faces"] // 44 * 42]]
            or crc("objects/vehicles/mbt/seongun-915/seongun-915_spaced_armor_damaged.mtl") != 999400613):
        return False
    for spec, role in ((p, "wreck_broken"), (owner, "era")):
        rows = by_id[spec["id"]]
        if len(rows) != 1:
            return False
        obj = rows[0]["part"]
        if (rows[0]["key"] != "seongun-915_spaced_armor_damaged__3__ERA"
                or str(rows[0].get("alpha_mode") or "OPAQUE").upper() != "OPAQUE"
                or obj.category != role or obj.explicit_placement or obj.attach_transform):
            return False
    return True


def refresh_wreck_details(tag, skin, modules):
    coverage = catalog().get(tag, {}).get("review_v50", ())
    return coverage is True or [skin, list(modules)] in coverage


def mixed_masks(tag, rows, cuts, source_dir):
    """Remove only recorded, independently verified subsets of mixed bundles.

    A part may contain both the old door or hatch geometry and unique detail.
    Match the actual post-filter UV corner order of both meshes and the
    original PAK bytes. Changed layouts and shared mesh instances stay intact.
    """
    import hashlib
    import zlib
    import numpy as np
    from collections import defaultdict
    data = catalog().get(tag, {})
    rules = data.get("subsets", ())
    if not (rules or data.get("same_draw") or data.get("coincident") or data.get("embedded_supports")):
        return
    by_id = defaultdict(list)
    uid = defaultdict(set)
    for row in rows:
        part = row["part"]
        by_id[part.part_id].append(row)
        uid[part.part_id].add(id(part))
    root = Path(source_dir).resolve()
    original = {}
    stream = {}

    def crc(path):
        if path not in original:
            real = (root / path).resolve()
            if not real.is_relative_to(root) or not real.is_file():
                return None
            original[path] = zlib.crc32(real.read_bytes()) & 0xffffffff
        return original[path]

    def collect(spec):
        name = spec["id"]
        if len(uid[name]) != 1:
            return None
        group = by_id[name]
        # The stock Kurganets deck restores two formerly hidden slots.
        # The existing side overlap proof covers only the original ERA
        # primitive. Retain all CRC, face-count and ordered UV checks on it.
        if (tag == "BMP-Kurganets-25_Hull01" and name == "kurganec25_detachparts_hull"
                and spec["faces"] == 6656 and len(group) > 1):
            group = [row for row in group if row["key"].lower().endswith("__3__era")]
            if len(group) != 1:
                return None
        part = group[0]["part"]
        if (part.source_path != spec["path"] or not part.visible
                or part.parent_node != spec["parent"] or crc(part.source_path) != spec["crc"]):
            return None
        if "role" in spec and (part.category != spec["role"] or part.explicit_placement
                               or list(part.attach_transform or ()) != spec.get("matrix", [])):
            return None
        if name not in stream:
            result = []
            seen = set()
            digest = hashlib.sha256()
            count = 0
            for row in group:
                pair = row["mesh"], row["prim"]
                if pair in seen:
                    return None
                seen.add(pair)
                p = Path(part.glb_path)
                ix = row["indices"]
                prior = cuts.get(p, {}).get(pair)
                remain = np.arange(len(ix)) if prior is None else np.flatnonzero(~prior)
                if not len(remain):
                    continue
                uv = row["uv"][ix[remain]]
                digest.update(np.ascontiguousarray(uv, dtype="<f4").tobytes())
                result.append((p, pair, len(ix), remain))
                count += len(remain)
            stream[name] = (digest.hexdigest(), count, result)
        digest, count, result = stream[name]
        return result if digest == spec["uv"] and count == spec["faces"] else None

    targets = set()
    owners = set()
    ready = []
    for rule in rules:
        a, b = rule["part"], rule["owner"]
        group = collect(a)
        if (not group or not collect(b) or not crc_matches_body(rule, by_id, crc)
                or a["id"] in targets or b["id"] in targets or a["id"] in owners):
            continue
        mask = np.zeros(a["faces"], dtype=bool)
        for start, length in rule["runs"]:
            if start < 0 or length <= 0 or start + length > len(mask):
                break
            mask[start:start+length] = True
        else:
            if not 0 < mask.sum() == rule["remove"] < len(mask):
                continue
            if _detached_back_panel(tag, rule, by_id, crc):
                mask[:] = True
            targets.add(a["id"])
            owners.add(b["id"])
            ready.append((group, mask))
    # Snapshot all annotated source ordinals before any new cut shifts them.
    from .wreck_repeated import prepare_details, add_details
    details = prepare_details(data, rows, cuts, crc, collect,
                              lambda r: crc_matches_body(r, by_id, crc))
    for group, mask in ready:
        offset = 0
        for path, key, length, remaining in group:
            add = mask[offset:offset+len(remaining)]
            offset += len(remaining)
            if add.any():
                changed = np.zeros(length, dtype=bool)
                changed[remaining[add]] = True
                cuts[path][key] = changed | cuts[path].get(key, False)
    add_details(details, cuts)


def crc_matches_body(rule, by_id, crc):
    body = rule["body"]
    return (any(rr[0]["part"].source_path == body for rr in by_id.values() if rr)
            and crc(body) == rule["body_crc"])
