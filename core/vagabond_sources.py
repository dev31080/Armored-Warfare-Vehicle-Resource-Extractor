"""Resolve Vagabond exhaust assets only for the matching vehicle and skin."""
import json
from pathlib import Path

import numpy as np

from .electra_sources import _geometry
from .material_xml import parse_material_xml
from .texture_pipeline import _save_png


def prepare(pipeline, source_dir, textures_dir, work_dir, tag, skin):
    depot = Path(__file__).resolve().parents[1] / "data"
    profile = json.loads((depot / "vagabond.json").read_text(encoding="utf8"))
    row = profile["vehicles"].get(tag)
    if not row or row["skin"] != skin:
        return None
    nodes = profile["nodes"]

    def read(path):
        raw = pipeline._read_virtual_bytes(path, source_dir)
        if not raw:
            raise FileNotFoundError(path)
        return raw

    material = parse_material_xml(read(nodes["3"]["material"].lower() + ".mtl"))
    diffuse = material.find("./Textures/Texture[@Map='Diffuse']")
    if diffuse is None:
        raise ValueError("Missing BP6 tube map")
    mod = diffuse.find("TexMod")
    if mod is None or mod.get("TexMod_UOscillatorType") != "2":
        raise ValueError("Expected linear BP6 tube UV motion")
    motion = float(mod.get("TexMod_UOscillatorRate", 0)) * float(mod.get("TexMod_UOscillatorAmplitude", 1))
    maps = {"tube": diffuse.attrib["File"], "arc": nodes["6"]["texture"]}
    mesh = _geometry(read(row["tubes"]))
    if row["sparkSurface"]:
        # Two other BP6 CGFs are header-only. Their emitters have no local surface.
        spark = _geometry(read(row["sparkSource"]))
        mesh.update({"spark_" + k: v for k, v in spark.items()})
        maps["kepshreds"] = nodes["11"]["texture"]
    path = work_dir / "vagabond_geometry.npz"
    np.savez(path, **mesh)
    images = {}
    for slot, src in maps.items():
        rgba, _ = pipeline._load_dds_array(src, source_dir=source_dir, apply_srgb_decode=False)
        dest = textures_dir / ("Vagabond_" + Path(src).stem.lower() + ".png")
        _save_png(dest, rgba)
        images[slot] = str(dest)
    return dict(vehicle=row, nodes=nodes, period=profile["period"], geometry=str(path),
                images=images, scroll=motion, opacity=float(material.get("Opacity", "1")),
                diffuse=[float(x) for x in material.attrib["Diffuse"].split(",")])
