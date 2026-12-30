"""Source-locked opaque triangles in the wreck renderer.

The same chart may deliberately occur on several parts. A matching texture,
part suffix or UV alone is never sufficient grounds for deleting a triangle.
"""
from pathlib import Path
import hashlib

import numpy as np

def repeats(xyz, uv, normals, ix):
    if len(ix) < 2:
        return np.empty(0, dtype=np.int64), np.empty(0, dtype=np.int64)
    # Vertex attributes must be identical. There is no spatial rounding.
    streams = (xyz, uv) if normals is None else (xyz, uv, normals)
    attributes = np.concatenate(streams, axis=1).astype("<f8", copy=False)
    if not np.isfinite(attributes).all():
        return np.empty(0, dtype=np.int64), np.empty(0, dtype=np.int64)
    attributes[attributes == 0] = 0.0
    packed = np.ascontiguousarray(attributes).view(
        np.dtype((np.void, attributes.shape[1] * 8))
    ).ravel()
    _, vid = np.unique(packed, return_inverse=True)
    keys = vid.ravel()[ix]
    xyz0, xyz1, xyz2 = xyz[ix].transpose(1, 0, 2)
    measurable = np.linalg.norm(np.cross(xyz1 - xyz0, xyz2 - xyz0), axis=1) > 1e-11
    valid = np.flatnonzero(measurable)
    row = keys[valid]
    # Normalize cyclic permutations, keeping opposite winding distinct.
    rotate = (row.argmin(axis=1)[:, None] + np.arange(3)) % 3
    norm = np.take_along_axis(row, rotate, axis=1).astype("<u4", copy=False)
    tags = np.ascontiguousarray(norm).view("V12").ravel()
    _, first, inverse = np.unique(tags, return_index=True, return_inverse=True)
    ref = valid[first[inverse.ravel()]]
    take = valid != ref
    return valid[take], ref[take]


def _opaque(row):
    return row.get("alpha_mode") == "OPAQUE"


def _identities(rows, cuts):
    entries = {}
    for row in rows:
        path = Path(row["part"].glb_path)
        key = row["mesh"], row["prim"]
        hidden = cuts.get(path, {}).get(key)
        ix = row["indices"]
        seq = np.arange(len(ix)) if hidden is None else np.flatnonzero(~hidden)
        entries.setdefault((path, key), []).append((row, seq))
    return entries


def _same_draw(rules, entries, crc):
    for pair, instances in entries.items():
        row, seq = instances[0]
        part = row["part"]
        rule = rules.get(part.source_path)
        if not rule or not part.visible or not len(seq) or not _opaque(row):
            continue
        expected = [r for r in rule["checks"] if r[0] == part.part_id and
                    r[1] == len(seq) and r[3] == row["key"]]
        if not expected or crc(part.source_path) != rule["crc"]:
            continue
        ix = row["indices"][seq]
        fingerprint = hashlib.sha256(np.ascontiguousarray(row["uv"][ix], dtype="<f4").tobytes()).hexdigest()
        # One shared primitive must be valid in every emitted instance.
        if any(not _opaque(other) or other["key"] != row["key"] or
               other["part"] is not part or not np.array_equal(seq, other_seq)
               for other, other_seq in instances):
            continue
        if row.get("normals") is None:
            continue
        discard, earlier = repeats(row["xyz"], row["uv"], row["normals"], ix)
        if not len(discard):
            continue
        digest = hashlib.sha256(np.asarray(earlier, dtype="<u4").tobytes()).hexdigest()
        if not any(r[2] == fingerprint and r[4] == len(discard) and r[5] == digest for r in expected):
            continue
        yield pair, len(row["indices"]), seq[discard], pair, seq[earlier]


def _lookup(entries, group, spec, index):
    for path, key, size, remaining in group:
        if index >= len(remaining):
            index -= len(remaining)
            continue
        if index < 0 or len(entries[path, key]) != 1:
            return None
        row = entries[path, key][0][0]
        if not _opaque(row) or row["key"] != spec["key"]:
            return None
        at = int(remaining[index])
        return (path, key), size, at, row["xyz"][row["indices"][at]]
    return None


def _same_winding(a, b):
    # Keep opposite faces and degenerate sheets. This tolerance only covers
    # transform roundoff between two known, separately authored source meshes.
    def normal(t):
        return np.cross(t[1] - t[0], t[2] - t[0])
    if np.dot(normal(a), normal(b)) <= 0:
        return False
    return any(np.linalg.norm(np.roll(b, j, axis=0) - a, axis=1).max() <= 2e-6
               for j in range(3))


def _support_range(entries, group, spec, runs, count):
    """Translate certified ranges on one draw, before any new masks."""
    if not group or not 0 < count <= spec["faces"]:
        return None
    mask = np.zeros(spec["faces"], dtype=bool)
    last = 0
    for start, width in runs:
        if start < last or width <= 0 or start + width > len(mask):
            return None
        last = start + width
        mask[start:last] = True
    if mask.sum() != count:
        return None
    base = 0
    for path, key, length, seq in group:
        local = mask[base:base + len(seq)]
        base += len(seq)
        if not local.any():
            continue
        instances = entries.get((path, key), ())
        if local.sum() != count or len(instances) != 1:
            return None
        row = instances[0][0]
        # BMP-1 uses the same cutout hull atlas on the baked and animated
        # door. Both sources and UV streams are checked by the collector.
        cutout_door = (spec.get("alpha") == "MASK" and row.get("alpha_mode") == "CLIP"
                       and spec["key"] == "bmp-1_hull_damaged__0__Hull" and spec.get("role") in ("door","main"))
        if not (cutout_door or _opaque(row)) or row["key"] != spec["key"]:
            return None
        return (path, key), length, seq[local]
    return None


def _embedded_supports(rules, entries, crc, collect, body_ok):
    """A complete UV/position island can be baked into a different damaged pose.

    Each side has its own ordinal pairs. No geometry is inferred from a similar
    file name or a visually matching counterpart on the opposite side.
    """
    for rule in rules:
        part, owner = rule["part"], rule["owner"]
        if part["path"] == owner["path"] or not body_ok(rule):
            continue
        if rule.get("check") == "oriented_shell":
            # The collector checks both source roles and authored placements.
            # Reject a changed material or reversed owner/overlay assignment.
            if (not part.get("role") or not owner.get("role")
                    or part["key"] != owner["key"]
                    or part["path"] == rule["body"]):
                continue
        elif (part["id"] not in ("suspension_left", "suspension_right")
              or part["parent"] != "hull" or owner["path"] != rule["body"]):
            continue
        materials = rule["materials"]
        if (part["key"] != owner["key"] and len(materials) != 2) or any(
                crc(p) != check for p, check in materials.items()):
            continue
        a = _support_range(entries, collect(part), part, rule["part_runs"], rule["match"])
        b = _support_range(entries, collect(owner), owner, rule["owner_runs"], rule["match"])
        if a and b:
            yield a[0], a[1], a[2], b[0], b[2]


def prepare_details(info, rows, cuts, crc, collect, body_ok):
    if not (info.get("same_draw") or info.get("coincident") or info.get("embedded_supports")):
        return []
    entries = _identities(rows, cuts)
    ready = list(_same_draw(info.get("same_draw", {}), entries, crc))
    for rule in info.get("coincident", []):
        if not body_ok(rule):
            continue
        a, b = rule["part"], rule["owner"]
        group, peer = collect(a), collect(b)
        if not group or not peer or a["path"] == b["path"]:
            continue
        trial = []
        for i, j in rule["indices"]:
            left = _lookup(entries, group, a, i)
            right = _lookup(entries, peer, b, j)
            if not left or not right or not _same_winding(left[3], right[3]):
                break
            trial.append((left[0], left[1], [left[2]], right[0], [right[2]]))
        else:
            ready.extend(trial)
    ready.extend(_embedded_supports(info.get("embedded_supports", ()), entries, crc, collect, body_ok))
    return ready


def add_details(ready, cuts):
    protected = {}
    for (path, key), size, remove, keep_at, keep in ready:
        owner = cuts.get(keep_at[0], {}).get(keep_at[1])
        if owner is not None and owner[keep].any():
            continue
        prior = protected.get((path, key))
        if prior is not None and np.intersect1d(prior, remove).size:
            continue
        mask = cuts.setdefault(path, {}).setdefault(key, np.zeros(size, dtype=bool))
        mask[remove] = True
        protected[keep_at] = np.union1d(protected.get(keep_at, np.empty(0, int)), keep)
