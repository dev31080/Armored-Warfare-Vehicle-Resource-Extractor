"""Adapt the four CRC-checked APS assets to the legacy Challenger turret."""
import zlib

_BODY = "objects/vehicles/mbt/challenger2/challenger2--challenger2"
_ROOT = "objects/vehicles/mbt/challenger2b-140/"
_PLAIN = _ROOT + "challenger2_aps_turret_challenger2"
_CAGE = _ROOT + "challenger2b-140_aps2_turret_challenger2b-140"

# Difference of the rear surfaces in the two turret frames, minus the
# difference already provided by turret_aps. See ch2_68 / planes.json.
_WALL_DY = 0.124598515
_CAGE_DY = 0.091720271
# Game XYZ offsets, derived independently at the two shoulder creases.
# Keep the original longitudinal station relative to the source turret.
# The outer vertex of each octagonal foot lands on the roof fold.
_ROOF = ((-0.08454910, -0.04499848, 0.08832703),
         ( 0.09489958, -0.04499848, 0.08857117))
_SOURCES = {
    _PLAIN + ".cgf": (0xB362348E, _WALL_DY, 4860),
    _PLAIN + "_damaged.cgf": (0x9D3E8CF3, _WALL_DY, 4892),
    _CAGE + ".cgf": (0xD8536660, _CAGE_DY, 4860),
    _CAGE + "_damaged.cgf": (0xEFC70B73, _CAGE_DY, 4860),
}


def rear_mount(tag, main, path, data):
    if tag not in ("Challenger2_Hull01", "Challenger2-BTN_Hull01"):
        return None
    if main not in (_BODY + ".cga", _BODY + "_damaged.cga"):
        return None
    entry = _SOURCES.get(path)
    if entry and zlib.crc32(data) == entry[0]:
        return (*entry[1:], path.endswith("_damaged.cgf"))
    return None


def _is_rear(y, z):
    # The nearby upper strip and lamps have their own seats.
    return (y < -2.67) | ((y < -2.50) & (z < 2.25))


# Static fit of the original surfaces in game XYZ, metres. Order is +X, -X.
# ch2_69/solve.py sweeps triangles to the first clear position, keeping a
# 0.12 mm seam along the sweep axis. The damaged left flank recedes.
_FRONT = {
    False: (((.07603446, 0, 0), (0, .02118336, -.01059168), .027),
            ((-.07805615, 0, 0), (0, .02677765, -.01338883), .051)),
    True: (((.06804777, 0, 0), (0, .02740249, -.01370125), .033),
           ((0, 0, -.01492531), (0, 0, -.03404055), 0.0)),
}
# Extra setback from the v63 rear plane and lift of the independent lamps.
_REAR = {
    (_WALL_DY, False): ((.00754933, .10796210), (.00457984, .11411783)),
    (_WALL_DY, True):  ((.00595366, .10536370), (.01579509, .11466988)),
    (_CAGE_DY, False): ((.00729090, .09616611), (.00143153, .10284674)),
    (_CAGE_DY, True):  ((.04909743, .09383326), (.01196163, .10294407)),
}


def _offsets(dy, damaged, side):
    outer, inner, _ = _FRONT[damaged][side]
    setback, lift = _REAR[dy, damaged][side]
    return (outer, inner, (0, dy - setback, 0),
            (0, .060 if dy == _WALL_DY else 0, lift), _ROOF[side])


def _crossing_island(points, indices, y):
    """Trace the component crossing the gap between the two front boxes.

    In the render mesh this is the cable. In the coarse physics mesh the
    outer box spans the gap instead. Weld only for classification.
    """
    import numpy as np
    ids, inverse = np.unique(indices, return_inverse=True)
    _, weld = np.unique(np.round(points[ids], 4), axis=0, return_inverse=True)
    tri = weld.ravel()[inverse.reshape(-1, 3)]
    mask = y[indices] < 1.916
    active = mask.any(1) & ~mask.all(1)
    used = np.zeros(len(ids), bool)
    while active.any():
        used[tri[active]] = True
        active = used[tri].any(1) & ~used[tri].all(1)
    return ids[used[weld.ravel()]]


def _regions(points, indices, physics):
    import numpy as np
    x, y, z = points.T
    # 0 outer, 1 inner, 2 rear, 3 lamp, 4 roof, 5 cable.
    group = np.select([y > 0, y > -1.7, _is_rear(y, z)], [1, 4, 2], default=3)
    front = indices[(y[indices] > 0).all(1)]
    if not len(front):
        return None
    island = _crossing_island(points, front, y)
    if physics:
        group[island] = 0
    else:
        group[(y > 0) & (y < 1.916)] = 0
        group[island] = 5
    group += 6 * (x < 0)
    face = group[indices]
    if np.any(face != face[:, :1]):
        return None
    return group


def fit_physics(vertices, faces, mount):
    if not len(faces) or not len(vertices):
        return vertices
    if len(mount) == 3:
        import numpy as np
        if mount[0] not in (_CAGE_DY, _WALL_DY):
            return vertices
        pts = np.array(vertices, dtype=float, copy=True)
        ix = np.asarray(faces, dtype=int)
        group = _regions(pts, ix, True)
        expect = [12, 42, 128, 26, 78, 0] * 2
        if group is None or np.bincount(group[ix[:, 0]], minlength=12).tolist() != expect:
            return vertices
        for side in (0, 1):
            for k, delta in enumerate(_offsets(mount[0], False, side)):
                pts[group == 6 * side + k] += delta
        return list(map(tuple, pts))
    # Legacy two-field callers have no source variant for the front fit.
    moved = [1 if _is_rear(y, z) else (2 if x > 0 else 3) if -1.7 < y < 0 else 0
             for x, y, z in vertices]
    kinds = [moved[i] for i, _, _ in faces]
    if [kinds.count(k) for k in (1, 2, 3)] != [256, 78, 78] or any(
            moved[a] != moved[b] or moved[a] != moved[c] for a, b, c in faces):
        return vertices
    offsets = ((0, 0, 0), (0, mount[0], 0), *_ROOF)
    return [tuple(v + d for v, d in zip(vertex, offsets[k])) for vertex, k in zip(vertices, moved)]


def _route(pts, mask, y, ends, normals, tangents):
    """Move the cable's two collars rigidly, flexing only the free span."""
    import numpy as np
    a, b, drop = ends
    # Convert game-space translations into glTF local axes.
    a, b = [np.array((x, z, -dy)) for x, dy, z in (a, b)]
    u = np.clip((y[mask, None] - 1.760) / .235, 0, 1)
    arc = np.array([0, -drop, 0])
    pts[mask] += a + (b-a)*u*u*(3-2*u) + arc*(4*u*(1-u))**2
    # Jacobian I + d(displacement)/d(local Z) in the last column.
    grad = -u*(1-u)*(6*(b-a) + 32*(1-2*u)*arc) / .235
    for stream, normal in ((normals, True), (tangents, False)):
        if stream is None:
            continue
        v = stream[mask, :3].astype(float)
        if normal:
            v[:, 2] -= (grad*v).sum(1) / (1+grad[:, 2])
        else:
            v += grad*v[:, 2:]
        stream[mask, :3] = v / np.maximum(np.linalg.norm(v, axis=1, keepdims=True), 1e-12)


def fit_visible(doc, raw, start, mount):
    """Move rigid islands once per shared buffer. Preserve UVs and indices."""
    import numpy as np
    if len(mount) != 3 or (mount[0], mount[2]) not in _REAR:
        return raw
    buf = bytearray(raw)

    def stream(idx, width):
        a = doc["accessors"][idx]
        v = doc["bufferViews"][a["bufferView"]]
        dtype = np.dtype({5121: "u1", 5123: "<u2", 5125: "<u4", 5126: "<f4"}[a["componentType"]])
        offset = start + v.get("byteOffset", 0) + a.get("byteOffset", 0)
        stride = v.get("byteStride", width * dtype.itemsize)
        return np.ndarray((a["count"], width), dtype, buf, offset, (stride, dtype.itemsize))

    groups, attributes = {}, {}
    for mesh in doc["meshes"]:
        for prim in mesh["primitives"]:
            pos = prim["attributes"]["POSITION"]
            attributes[pos] = prim["attributes"]
            groups.setdefault(pos, []).append(stream(prim["indices"], 1).reshape(-1, 3))
    edits = []
    full = False
    for key, groups_ix in groups.items():
        pts = stream(key, 3)
        # glTF local X,Z,-Y, relative to this CGA's turret_aps.
        y = 0.22532991 - pts[:, 2]
        ix = np.concatenate(groups_ix)
        if len(ix) > 10000:
            world = np.column_stack((pts[:, 0] - .270728, y, 2.701219 + pts[:, 1]))
            sel = _regions(world, ix, False)
            expect = [560, 770, mount[1]//2, 522, 2546, 252] * 2
            if sel is None or np.bincount(sel[ix[:, 0]], minlength=12).tolist() != expect:
                return raw
            full = True
            attrs = attributes[key]
            normals = stream(attrs["NORMAL"], 3) if "NORMAL" in attrs else None
            tangents = stream(attrs["TANGENT"], 4) if "TANGENT" in attrs else None
            damaged = mount[2]
            for side in (0, 1):
                for k, (dx, dy, dz) in enumerate(_offsets(mount[0], damaged, side)):
                    pts[sel == 6 * side + k] += (dx, dz, -dy)
                _route(pts, sel == 6 * side + 5, y, _FRONT[damaged][side], normals, tangents)
            doc["accessors"][key].update(min=pts.min(axis=0).tolist(), max=pts.max(axis=0).tolist())
            continue
        # The hidden, decimated LOD does not preserve the cable topology.
        sel = _is_rear(y, 2.70122 + pts[:, 1]).astype(np.uint8)
        roof = (y > -1.7) & (y < 0)
        sel[roof] = np.where(pts[roof, 0] > 0.27073, 2, 3)
        flags = sel[ix]
        if np.any(flags != flags[:, :1]):
            return raw
        edits.append((doc["accessors"][key], pts, sel))
    if not full:
        return raw
    for accessor, pts, sel in edits:
        pts[sel == 1, 2] -= mount[0]
        for k, (dx, dy, dz) in enumerate(_ROOF, 2):
            pts[sel == k] += (dx, dz, -dy)
        accessor["min"] = pts.min(axis=0).tolist()
        accessor["max"] = pts.max(axis=0).tolist()
    return bytes(buf)
