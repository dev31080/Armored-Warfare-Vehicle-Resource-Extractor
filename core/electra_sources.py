"""Read the selected ZTQ-15 effects from the same local depot as its vehicle."""
from pathlib import Path
import json
import struct
import zlib

import numpy as np

from .geometry_converter import _read_cry_chunks
from .material_xml import parse_material_xml
from .texture_pipeline import _save_png


def awakening_atlases(repo, warnings):
    """Use complete Chinese artwork only for the ZTQ-15 Awakening material pass."""
    from .pak_reader import PakArchive

    # The main depot also contains these exact names, without the printed
    # figure and lettering. Never mix pieces or change repository precedence.
    art = {}
    try:
        pack = PakArchive(repo.pak_root / "localization" / "ChineseS_ui.pak")
        entries = {e.name: e for e in pack.entries if "_chinaaa.dds." in e.name}
        for part, side in (("hull", 4096), ("turret", 4096), ("era", 2048)):
            path = f"objects/vehicles/lt/ztq-15/textures/new/{part}/{part}_chinaaa.dds"
            pieces = [entries[f"{path}.{i}"] for i in range(side.bit_length() - 4)]
            header, *levels = (repo.read_entry(e) for e in pieces)
            if (header[:4] != b"DDS " or header[84:88] != b"DXT1"
                    or struct.unpack_from("<II", header, 12) != (side, side)
                    or len(header) != 296 or struct.unpack_from("<I", header, 28)[0] != len(levels) + 3
                    or any(len(data) != 512 * 4**i for i, data in enumerate(levels))):
                raise ValueError(f"Unexpected DDS layout for {path}")
            art[path] = header[:128] + b"".join(reversed(levels)) + header[128:]
    except (OSError, KeyError, ValueError, struct.error, zlib.error) as exc:
        warnings.append(f"ZTQ-15 Awakening 国服图集不可用，沿用默认资源，人物与汉字可能缺失。{exc}")
        return {}
    return art


def _geometry(raw, *, wave=False):
    """One identity-transform Cry mesh, half4 positions in metres, indexed UVs."""
    chunks = {i: (t, j, size) for t, v, j, i, size in _read_cry_chunks(raw)[1]}
    mesh, = (j for t, j, _ in chunks.values() if t == 0xCCCC0000)
    h = struct.unpack_from("<22i", raw, mesh)

    def stream(index, kind, dtype, width, count):
        typ, offset, length = chunks[h[index]]
        _, semantic, n, stride = struct.unpack_from("<4i", raw, offset + 16)
        if (typ != 0xCCCC0016 or semantic != kind or n != count
                or stride != np.dtype(dtype).itemsize * width or 40 + stride*n > length):
            raise ValueError("Unexpected ZTQ15 particle mesh stream")
        return np.frombuffer(raw, dtype, n*width, offset+40).reshape(n, width)

    pos = stream(11, 0, "<f2", 4, h[6])[:, :3].astype("f")
    uv = stream(13, 2, "<f4", 2, h[6]).copy()
    uv[:, 1] = 1 - uv[:, 1]
    rgb = stream(14, 3, "u1", 4, h[6])
    tri = stream(16, 5, "<u2", 1, h[7]).reshape(-1, 3)
    if tri.max() >= len(pos):
        raise ValueError("Invalid ZTQ15 particle vertex index")
    result = dict(pos=pos, uv=uv, rgb=rgb, tri=tri)
    if wave:
        # IllumMeshParticle reconstructs the displaced normal from the two
        # signed short4 streams, not the smoothed CGF or Blender normals.
        tb = stream(17, 6, "<i2", 8, h[6]).astype("f") / 32767.
        np.clip(tb, -1, 1, out=tb)
        tb[:, :2] += 1.e-5
        tb[:, 5:7] -= 1.e-5
        axis = np.cross(tb[:, :3], tb[:, 4:7])
        length = np.linalg.norm(axis, axis=1, keepdims=True)
        if np.any(length < 1.e-8) or not np.all(np.abs(tb[:, 3]) == 1):
            raise ValueError("Invalid ZTQ15 railing tangent frame")
        result["axis"] = axis / length * tb[:, 3:4]
    return result


def _railing_wave(mtl):
    # Only the two observed railing variants have a confirmed vertex program.
    deform = mtl.find("VertexDeform")
    if deform is None or mtl.get("vertModifType") != "1" or deform.get("Type") != "1":
        return None
    wave = deform.find("WaveX")
    if wave is None or wave.get("Type") != "1":
        return None
    divider = float(deform.get("DividerX", 0))
    if divider <= 0 or float(wave.get("Level", 0)) or float(wave.get("Phase", 0)):
        raise ValueError("Unexpected ZTQ15 railing wave parameters")
    return dict(amplitude=float(wave.attrib["Amp"]), frequency=float(wave.attrib["Freq"]),
                divider=divider)


def prepare(pipeline, source_dir, textures_dir, work_dir):
    profile = Path(__file__).resolve().parents[1] / "data" / "electra.json"
    by_name = json.loads(profile.read_text(encoding="utf8"))["nodes"]
    nodes = by_name.values()
    rails = [r for key, r in by_name.items() if key.startswith(("hullRailings/root/", "turretRailings/root/"))
             and r["mesh"] and r["material"]]
    wave_meshes = {r["mesh"] for r in rails}
    wave_materials = {r["material"].lower() for r in rails}

    def read(path):
        raw = pipeline._read_virtual_bytes(path, source_dir)
        if not raw:
            raise FileNotFoundError(path)
        return raw

    arrays, materials, images = {}, {}, {}
    # Zero-alpha mesh parents only distribute smoke, they have no renderable surface.
    for path in sorted({r["mesh"] for r in nodes if r["mesh"] and r["alpha"]}):
        for name, values in _geometry(read(path), wave=path in wave_meshes).items():
            arrays[Path(path).stem + "_" + name] = values
    geometry = work_dir / "electra_geometry.npz"
    np.savez(geometry, **arrays)
    files = {r["texture"] for r in nodes if r["texture"]}
    for name in sorted({r["material"].lower() for r in nodes if r["material"]}):
        mtl = parse_material_xml(read(name + ".mtl"))
        textures = {}
        for tex in mtl.iter("Texture"):
            path = tex.get("File")
            files.add(path)
            textures[tex.get("Map")] = dict(slot=Path(path).stem.lower(),
                                           mod=next((x.attrib for x in tex.iter("TexMod")), {}))
        materials[name] = dict(diffuse=list(map(float, mtl.get("Diffuse").split(","))),
                               opacity=float(mtl.get("Opacity", "1")),
                               mask=mtl.get("StringGenMask", ""), textures=textures)
        if name in wave_materials:
            materials[name]["wave"] = _railing_wave(mtl)
    for path in sorted(files):
        slot = Path(path).stem.lower()
        rgba, _ = pipeline._load_dds_array(path, source_dir=source_dir, apply_srgb_decode=False)
        dest = textures_dir / ("Electra_" + slot + ".png")
        _save_png(dest, rgba)
        images[slot] = str(dest)
    return dict(geometry=str(geometry), materials=materials, images=images)
