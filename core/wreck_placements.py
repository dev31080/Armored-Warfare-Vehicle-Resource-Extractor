"""Wreck-only rigid poses for disconnected groups in a shared static mesh.

The basis is the converter's *local* GLB space. Each row names a half-open
triangle interval and a rigid 3x4 matrix measured from a corresponding
damaged surface. See three_modes52_20261215/make_pose_rules.py and
placement_evidence.json for the source matches and holdout checks.
"""
from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Callable

import numpy as np


# Source detail, damaged holder, main CGA, fingerprint, independent groups.
# The main model is included because the local frame belongs to its socket.
_POSES = {
    'M113-Hellfire_Hull01': (
        'objects/vehicles/td/m113hellfire/m113_smokecaps.cgf',
        'objects/vehicles/td/m113hellfire/m113--m113_damaged.cga',
        'objects/vehicles/td/m113hellfire/m113--m113_damaged.cga',
        '335fce9fe9831fb4c9ba1d049009f438cc4706d0d608bccfac2be1d398409c7e',
        (
            (0, 192, (1.0, 0.0, 0.0, -0.081635793, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0)),
            (192, 384, (1.0, 0.0, 0.0, 0.088177924, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0)),
        ),
    ),
    'Derivatsiya-2S38_Hull01': (
        'objects/vehicles/afv/derivatsiya-2s38/derivatsiya_smokecaps_turret_2s38.cgf',
        'objects/vehicles/afv/derivatsiya-2s38/derivatsiya_turret_derivatsiya-2s38_damaged.cgf',
        'objects/vehicles/afv/derivatsiya-2s38/derivatsiya--derivatsiya-2s38_damaged.cga',
        '2c617bff4aeb71e96a14eacf7460f88e8c5448941d766dd34e2da03a2e1e45b8',
        (
            (88, 132, (0.947954466, -0.019108444, 0.317832027, -0.334576918, 0.030035867, 0.999112932, -0.029516032, 0.047729025, -0.316986083, 0.037526215, 0.947687505, -0.161231505)),
            (132, 176, (0.996224413, 0.077166258, 0.039777984, -0.085936025, -0.0730056, 0.992588661, -0.09714902, 0.053560114, -0.046979802, 0.09387821, 0.994474625, -0.083621805)),
            (220, 264, (0.964605326, -0.02232897, -0.262750799, -0.081117037, -0.022822429, 0.985600552, -0.167543095, -0.050996447, 0.262708397, 0.167609573, 0.95020594, -0.197849424)),
            (264, 308, (0.996234939, 0.008035412, -0.086321366, -0.049119288, 0.012684439, 0.971470121, 0.236822528, 0.137159229, 0.085761595, -0.237025815, 0.967710552, 0.12806887)),
            (308, 352, (0.997853076, 0.031409909, -0.05746874, -0.059062889, -0.045833382, 0.961714865, -0.270192192, -0.245150024, 0.04678183, 0.272246096, 0.961089758, -0.060509784)),
            (352, 396, (0.98911504, -0.002142259, 0.14712868, 0.13250632, -0.014715589, 0.993441032, 0.113394741, 0.101078382, -0.146406588, -0.114325529, 0.982595941, -0.040482774)),
            (396, 440, (0.924608472, 0.249279401, -0.288025959, -0.257696416, -0.191973622, 0.95803183, 0.212887628, 0.268401182, 0.329006537, -0.141544317, 0.933659416, -0.165520817)),
            (440, 484, (0.905237355, -0.414468987, 0.093599097, 0.28996078, 0.416887742, 0.908930733, -0.007038067, 0.202198298, -0.082158035, 0.045391437, 0.995585092, -0.056270059)),
        ),
    ),
    'Centauro-2_Hull01': (
        'objects/vehicles/td/centauro-2/centauro-2_turret_smokecaps.cgf',
        'objects/vehicles/td/centauro-2/centauro-2_turret_damaged.cgf',
        'objects/vehicles/td/centauro-2/centauro-2--centauro-2_damaged.cga',
        '0c28dd8522e9679e1fa753a27cec062ce7f53e54552a5b84fd3c72317ac18eba',
        (
            (0, 34, (0.348395913, 0.569159131, -0.744767193, 1.003281157, -0.479386926, 0.790966071, 0.380211586, 0.57873938, 0.805486476, 0.224567493, 0.548416792, -1.048270265)),
            (34, 68, (0.900903355, -0.423022973, 0.097080948, -0.033957969, 0.403694213, 0.898867058, 0.17049632, 0.519360742, -0.159386726, -0.11440969, 0.980564273, -0.181363138)),
            (68, 102, (0.900681086, -0.423379135, 0.097589396, -0.034349291, 0.403960971, 0.898712886, 0.170677132, 0.519744852, -0.159965985, -0.114303357, 0.980482344, -0.182235115)),
            (102, 136, (0.348145673, 0.569957724, -0.744273325, 1.003168203, -0.478785732, 0.790689104, 0.381542871, 0.57753934, 0.805952116, 0.223514949, 0.548162617, -1.048412993)),
            (136, 170, (0.998409446, -0.056377091, -0.000449117, 0.016300896, 0.056356662, 0.998207953, -0.020119892, 0.050366817, 0.001582613, 0.020062579, 0.999797474, -0.002700738)),
            (170, 204, (0.943959558, 0.218267549, 0.247587621, -0.007170095, -0.199506299, 0.974902161, -0.098807958, 0.261826934, -0.262940278, 0.043875426, 0.963813964, 0.382840081)),
            (204, 238, (0.998398128, -0.056575797, -0.000597793, 0.016304087, 0.056552026, 0.998193179, -0.020303821, 0.050706083, 0.001745417, 0.02023749, 0.999793677, -0.002527666)),
            (238, 272, (0.943526033, 0.219901159, 0.247794482, -0.007220533, -0.200760246, 0.974486326, -0.100357982, 0.264020917, -0.263541171, 0.044943088, 0.963600628, 0.383326105)),
            (272, 306, (0.913649654, -0.308491423, 0.26472127, -0.012202331, 0.313444242, 0.949292007, 0.024441625, 0.439105172, -0.258837818, 0.060644275, 0.964015174, -0.392136219)),
            (306, 340, (0.928153275, 0.372198195, 3.9823e-05, -0.004343073, -0.372060045, 0.927805843, 0.027343036, 0.509856399, 0.010140081, -0.025393345, 0.999626108, -0.0062939)),
            (340, 374, (0.913849869, -0.30818315, 0.264389037, -0.012074174, 0.312979935, 0.949433338, 0.02489772, 0.438433462, -0.258692824, 0.059995685, 0.964094674, -0.391654242)),
            (374, 408, (0.928092294, 0.372350229, -3.2624e-05, -0.004344115, -0.372214582, 0.92775655, 0.026908914, 0.510070049, 0.010049807, -0.024961813, 0.999637889, -0.006336686)),
            (408, 442, (0.99836767, -0.057109035, -0.00074377, 0.016565139, 0.057081436, 0.998154831, -0.020703698, 0.051560382, 0.001924766, 0.020627448, 0.999785379, -0.00242821)),
            (442, 476, (0.665550273, 0.609551212, -0.430685679, 0.150367139, -0.403755606, 0.779375626, 0.479119029, 0.735362279, 0.627713506, -0.144986043, 0.76482338, -0.936987578)),
            (476, 510, (0.998390615, -0.056708516, -0.0005698, 0.01653169, 0.056684773, 0.998179584, -0.020599878, 0.050998372, 0.001736951, 0.020534426, 0.999787638, -0.002648773)),
            (510, 544, (0.665732512, 0.609349413, -0.430689581, 0.150208067, -0.403251512, 0.779436644, 0.479444195, 0.734753493, 0.627844281, -0.145505363, 0.764617387, -0.937029244)),
        ),
    ),
}
POSE_VEHICLES = frozenset(_POSES)


def _transform_groups(pos: np.ndarray, norm: np.ndarray, indices: np.ndarray,
                      poses: tuple) -> bool:
    """Do not split an edge or move any vertex referenced outside its group."""
    assigned = np.zeros(len(indices), dtype=bool)
    edits = []
    for lo, hi, values in poses:
        if not 0 <= lo < hi <= len(indices) or assigned[lo:hi].any():
            return False
        verts = np.unique(indices[lo:hi])
        if (np.intersect1d(verts, indices[:lo]).size
                or np.intersect1d(verts, indices[hi:]).size):
            return False
        assigned[lo:hi] = True
        edits.append((verts, np.asarray(values, dtype=np.float64).reshape(3, 4)))
    for verts, matrix in edits:
        rot = matrix[:, :3]
        pos[verts] = pos[verts] @ rot.T + matrix[:, 3]
        norm[verts] = norm[verts] @ rot.T
    return True


def align_wreck_details(tag: str, parts: list, source_dir: Path, work_dir: Path,
                        write_glb: Callable) -> None:
    """Only edit the private converted copy. The fingerprint also prevents reapplying a pose."""
    from .preview_builder import _read_accessor_array, _read_glb

    if tag not in _POSES:
        return
    detail, holder, main, fingerprint, poses = _POSES[tag]
    visible = {item.source_path for item in parts if item.visible}
    if not {detail, holder, main}.issubset(visible):
        return
    matches = [part for part in parts if part.source_path == detail]
    if len(matches) != 1:
        return
    part = matches[0]
    path = Path(part.glb_path)
    if (part.parent_node != "smoke_caps" or part.explicit_placement
            or part.attach_transform is not None or part.has_skinning
            or sum(Path(p.glb_path) == path for p in parts) != 1
            or not path.resolve().is_relative_to(work_dir.resolve())):
        return
    try:
        head = b"".join(hashlib.sha256((source_dir / rel).read_bytes()).digest()
                        for rel in (detail, holder, main))
    except OSError:
        return
    doc, raw = _read_glb(path)
    if (len(doc["meshes"]) != 1 or len(doc["meshes"][0]["primitives"]) != 1
            or sum("mesh" in n for n in doc["nodes"]) != 1
            or any(set(n).intersection({"matrix", "translation", "rotation", "scale", "skin"})
                   for n in doc["nodes"])):
        return
    primitive = doc["meshes"][0]["primitives"][0]
    attrs = primitive["attributes"]
    if (set(attrs) != {"POSITION", "NORMAL", "TEXCOORD_0"} or "targets" in primitive
            or "indices" not in primitive or primitive.get("mode", 4) != 4):
        return
    blob = bytearray(raw)
    indices = _read_accessor_array(doc, blob, primitive["indices"]).reshape(-1, 3)
    pos, norm, uv = (_read_accessor_array(doc, blob, attrs[k])
                     for k in ("POSITION", "NORMAL", "TEXCOORD_0"))
    # Require the expected contiguous views. An interleaved layout would give
    # us a copy instead of the writable data, and must be rechecked separately.
    buf = np.frombuffer(blob, dtype=np.uint8)
    if not all(np.shares_memory(a, buf) for a in (pos, norm)):
        return
    current = head + indices.astype("<u4").tobytes() + pos.tobytes() + norm.tobytes() + uv.tobytes()
    if hashlib.sha256(current).hexdigest() != fingerprint:
        return
    if not _transform_groups(pos, norm, indices, poses):
        return
    for role, values in (("POSITION", pos), ("NORMAL", norm)):
        accessor = doc["accessors"][attrs[role]]
        if "min" in accessor or "max" in accessor or role == "POSITION":
            accessor.update(min=values.min(axis=0).tolist(), max=values.max(axis=0).tolist())
    write_glb(path, doc, blob)
