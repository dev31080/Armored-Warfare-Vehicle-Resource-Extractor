"""Universal Blender 5.3 scene builder for intact, armor, and wreck vehicle exports.

Supports both:
1. Importable Python API: ``BlenderBuilder(blender_exe).build(manifest)``
2. Direct Blender headless execution:
   ``blender --background --factory-startup --python core/blender_builder.py -- <manifest.json>``
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import hashlib
import json
import math
from pathlib import Path
import re
import subprocess
import sys
import tempfile
from typing import Any


def _source_display_gain(scalar: dict[str, Any]) -> tuple[float, float, float]:
    """Use the same source-to-display units as the already baked diffuse branch."""
    raw = scalar.get("raw_diffuse_multiplier") or (1.0, 1.0, 1.0)
    baked = scalar.get("diffuse_multiplier") or raw
    if len(raw) != 3 or len(baked) != 3:
        raise ValueError("Source display multipliers must have three components")
    if any(not math.isfinite(float(v)) or float(v) <= 0 for v in raw):
        raise ValueError("Source display multiplier must be positive and finite")
    gain = tuple(float(baked[i]) / float(raw[i]) for i in range(3))
    if any(not math.isfinite(v) or v < 0 for v in gain):
        raise ValueError("Invalid baked display multiplier")
    return gain


def _wing_source_response_material(material: Any, scalar: dict[str, Any]) -> Any:
    """Isolate the verified wing rollout; never edit the shared body/clock material."""
    node = material.node_tree.nodes.get("Source Reflection")
    if node is None or not scalar.get("source_reflection"):
        return material
    gain = _source_display_gain(scalar)
    result = material.copy()
    result.name = material.name + " | Wings"
    node = result.node_tree.nodes.get("Source Reflection")
    node.node_tree = node.node_tree.copy()
    node.node_tree.name = "Source Reflection | Wings Display Units"
    tree = node.node_tree
    glossy = next(n for n in tree.nodes if n.bl_idname == "ShaderNodeBsdfAnisotropic")
    incoming = glossy.inputs["Color"].links[0].from_socket
    convert = tree.nodes.new("ShaderNodeVectorMath")
    convert.name = convert.label = "Source to Display Units"
    convert.operation = "MULTIPLY"
    convert.inputs[1].default_value = gain
    convert.location = (glossy.location.x - 230, glossy.location.y - 160)
    tree.links.new(incoming, convert.inputs[0])
    tree.links.new(convert.outputs[0], glossy.inputs["Color"])
    result["source_to_display_gain"] = gain
    result["source_to_display_reason"] = "Same baked/raw DiffuseMultiplier ratio for diffuse and reflection; no screenshot fit"
    return result


# CGA socket Y/Z -> centre of concentric hub rings in the intact mesh (m).
# Keep steering, suspension, CHR and static geometry at their native sockets.
# Measurements and independent variant checks: motion344_20261226/hubs.json.
_HUB_CENTRES = {
    "T-90MS-BTN_Hull01": {
        "wheel8": (-2.84684, 0.823959, -2.837333, 0.824155),
    },
    "T-90MS_Hull01": {
        "wheel8": (-2.84684, 0.823959, -2.837333, 0.824155),
    },
    "T249_Hull01": {
        "wheel1": (2.069598, 0.562607, 2.076269, 0.562151),
        "wheel8": (2.069598, 0.562607, 2.076269, 0.562151),
    },
    "PLZ-89_Hull01": {
        "wheel1": (2.89031, 0.652614, 2.907298, 0.665029),
        "wheel2": (2.149346, 0.449005, 2.149347, 0.439993),
        "wheel7": (-2.120652, 0.449006, -2.120651, 0.439994),
        "wheel10": (2.149346, 0.449005, 2.149347, 0.439993),
        "wheel9": (2.89031, 0.652614, 2.907298, 0.665029),
        "wheel15": (-2.120652, 0.449006, -2.120651, 0.439994),
    },
    "RDF-LT_Hull01": {
        "wheel4": (-0.072475, 0.365456, -0.072475, 0.359041),
    },
    "BMP-2_Hull01": {
        "wheel8": (-2.421427, 0.75143, -2.433951, 0.754927),
    },
    "M60A2_Hull01": {
        "wheel8": (-2.87289, 1.097367, -2.872982, 1.091883),
        "wheel16": (-2.87289, 1.097367, -2.872787, 1.091911),
    },
    "OT-64Cobra_Hull01": {
        "wheel3": (-1.064074, 0.522034, -1.064074, 0.514034),
        "wheel4": (-2.330811, 0.522034, -2.330811, 0.514034),
        "wheel8": (-2.330811, 0.522035, -2.328233, 0.514043),
        "wheel7": (-1.064074, 0.522034, -1.061494, 0.514042),
        "wheel6": (1.064074, 0.522034, 1.066654, 0.514042),
        "wheel1": (2.330811, 0.522034, 2.330811, 0.514034),
        "wheel5": (2.330812, 0.522034, 2.330812, 0.514034),
        "wheel2": (1.064074, 0.522034, 1.064074, 0.514034),
    },
    "Magach-5_Hull01": {
        "wheel8": (-2.915312, 1.025892, -2.910472, 1.023149),
        "wheel16": (-2.915312, 1.025892, -2.910461, 1.023149),
    },
    "M60_Hull01": {
        "wheel8": (-2.87289, 1.096283, -2.873491, 1.103967),
    },
    "M41_Hull01": {
        "wheel8": (2.32383, 0.777866, 2.331194, 0.777866),
        "wheel9": (1.63222, 0.397209, 1.639569, 0.397211),
        "wheel4": (-0.020607, 0.397209, -0.01325, 0.397202),
    },
}


def _safe_bone_name(name: str) -> str:
    """Blender bone identifiers hold at most 63 UTF-8 bytes, including prefixes."""
    raw = name.encode("utf-8")
    if len(raw) <= 63:
        return name
    suffix = "_" + hashlib.sha256(raw).hexdigest()[:12]
    prefix = raw[:63 - len(suffix)].decode("utf-8", errors="ignore")
    return prefix + suffix


@dataclass
class BlenderBuildResult:
    blend_path: Path
    validation_report: dict[str, Any]
    log_path: Path
    success: bool
    warnings: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "blend_path": str(self.blend_path),
            "validation_report": dict(self.validation_report),
            "log_path": str(self.log_path),
            "success": bool(self.success),
            "warnings": list(self.warnings),
        }


def _sanitize_slug(text: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "_", str(text).strip())
    return cleaned.strip("._") or "vehicle"


def _preserve_opposite_faces(parts: list[dict[str, Any]], temp: Path) -> list[dict[str, Any]]:
    """Separate reversed copies for Blender's importer, without modifying the converted GLB."""
    result = list(parts)
    for index, part in enumerate(parts):
        source = str(part.get("source_path", "")).lower()
        if source not in (
            "objects/vehicles/td/pereh/pereh--hull.cga",
            "objects/vehicles/td/pereh/pereh--hull_damaged.cga",
        ):
            continue
        path = Path(part.get("glb_path") or "")
        if not path.is_file():
            continue
        import numpy as np
        from .preview_builder import _read_glb, _read_accessor_array, _pad4
        from .wreck_surfaces import _append_indices, _write_converted
        doc, raw = _read_glb(path)
        binary = bytearray(_pad4(raw))
        changed = False
        for mesh in doc.get("meshes", []):
            prims = []
            for prim in mesh["primitives"]:
                if prim.get("mode", 4) != 4 or "indices" not in prim:
                    prims.append(prim)
                    continue
                accessor = prim["indices"]
                faces = _read_accessor_array(doc, raw, accessor).reshape(-1, 3)
                # The source contains adjacent non-degenerate pairs, with
                # identical indices in opposite winding. Blender's validation
                # silently drops one if both share the same vertex IDs.
                other = np.zeros(len(faces), dtype=bool)
                for j in np.flatnonzero((np.sort(faces[:-1]) == np.sort(faces[1:])).all(axis=1)):
                    a, b = faces[j], faces[j + 1]
                    if len(set(a)) == 3 and any(np.array_equal(a, np.roll(b[::-1], k)) for k in range(3)):
                        other[j + 1] = True
                if not other.any():
                    prims.append(prim)
                    continue
                for subset in (faces[~other], faces[other]):
                    prims.append(dict(prim, indices=_append_indices(doc, binary, accessor, subset.ravel())))
                changed = True
            mesh["primitives"] = prims
        if changed:
            clone = temp / f"import_{index}.glb"
            _write_converted(clone, doc, binary)
            result[index] = dict(part, glb_path=str(clone))
    return result


class BlenderBuilder:
    """Invokes Blender in background mode to assemble standardized .blend scenes."""

    def __init__(self, blender_exe: str | Path) -> None:
        self.blender_exe = Path(blender_exe)

    def build(
        self,
        manifest: dict[str, Any],
        log_path: Path | None = None,
        timeout_sec: int = 600,
    ) -> BlenderBuildResult:
        blend_out_path = Path(str(manifest["blend_out_path"])).resolve()
        blend_out_path.parent.mkdir(parents=True, exist_ok=True)

        validation_out_raw = manifest.get("validation_out_path")
        validation_out_path = (
            Path(str(validation_out_raw)).resolve()
            if validation_out_raw
            else blend_out_path.with_suffix(".validation.json")
        )
        validation_out_path.parent.mkdir(parents=True, exist_ok=True)

        resolved_log = (
            Path(log_path).resolve()
            if log_path is not None
            else blend_out_path.parent / f"{blend_out_path.stem}_blender.log"
        )
        resolved_log.parent.mkdir(parents=True, exist_ok=True)

        if not self.blender_exe.is_file():
            msg = f"Blender executable not found: {self.blender_exe}"
            resolved_log.write_text(msg + "\n", encoding="utf-8")
            return BlenderBuildResult(
                blend_path=blend_out_path,
                validation_report={"passed": False, "error": msg},
                log_path=resolved_log,
                success=False,
                warnings=[msg],
            )

        payload = dict(manifest)
        payload["blend_out_path"] = str(blend_out_path)
        payload["validation_out_path"] = str(validation_out_path)

        warnings: list[str] = []
        with tempfile.TemporaryDirectory(prefix="aw_blender_manifest_") as tmp_dir:
            manifest_path = Path(tmp_dir) / "manifest.json"
            if payload.get("geometry_parts"):
                payload["geometry_parts"] = _preserve_opposite_faces(payload["geometry_parts"], Path(tmp_dir))
            manifest_path.write_text(
                json.dumps(payload, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
            cmd = [
                str(self.blender_exe),
                "--background",
                "--factory-startup",
                "--python-exit-code",
                "1",
                "--python",
                str(Path(__file__).resolve()),
                "--",
                str(manifest_path),
            ]
            try:
                proc = subprocess.run(
                    cmd,
                    capture_output=True,
                    text=True,
                    encoding="utf-8",
                    errors="replace",
                    timeout=timeout_sec,
                    check=False,
                )
                log_text = (
                    f"COMMAND: {' '.join(cmd)}\n"
                    f"EXIT_CODE: {proc.returncode}\n"
                    f"--- STDOUT ---\n{proc.stdout}\n"
                    f"--- STDERR ---\n{proc.stderr}\n"
                )
                resolved_log.write_text(log_text, encoding="utf-8")
            except subprocess.TimeoutExpired as exc:
                msg = f"Blender build timed out after {timeout_sec}s"
                out_s = exc.stdout.decode("utf-8", errors="replace") if isinstance(exc.stdout, bytes) else (exc.stdout or "")
                err_s = exc.stderr.decode("utf-8", errors="replace") if isinstance(exc.stderr, bytes) else (exc.stderr or "")
                resolved_log.write_text(
                    f"COMMAND: {' '.join(cmd)}\nTIMEOUT: {timeout_sec}s\n--- STDOUT ---\n{out_s}\n--- STDERR ---\n{err_s}\n",
                    encoding="utf-8",
                )
                warnings.append(msg)
                return BlenderBuildResult(
                    blend_path=blend_out_path,
                    validation_report={"passed": False, "error": msg},
                    log_path=resolved_log,
                    success=False,
                    warnings=warnings,
                )

        validation_report: dict[str, Any] = {}
        if validation_out_path.is_file():
            try:
                validation_report = json.loads(validation_out_path.read_text(encoding="utf-8"))
                warnings.extend(str(w) for w in validation_report.get("warnings", []) if w)
            except Exception as exc:
                warnings.append(f"Failed to read Blender validation report: {exc}")

        if proc.returncode != 0:
            warnings.append(f"Blender exited with non-zero code {proc.returncode}; see {resolved_log}")
        if not blend_out_path.is_file():
            warnings.append(f"Expected .blend output missing: {blend_out_path}")

        success = proc.returncode == 0 and blend_out_path.is_file() and bool(validation_report.get("passed", True))
        return BlenderBuildResult(
            blend_path=blend_out_path,
            validation_report=validation_report,
            log_path=resolved_log,
            success=success,
            warnings=list(dict.fromkeys(warnings)),
        )


# ---------------------------------------------------------------------------
# Blender headless builder implementation (only runs inside Blender Python)
# ---------------------------------------------------------------------------

def _freeze_code(rig_name: str) -> str:
    return (
        'import bpy\n'
        'from pathlib import Path\n'
        'from mathutils import Matrix\n'
        f'rig = bpy.data.objects.get("{rig_name}")\n'
        'if bpy.context.object and bpy.context.object.mode != "OBJECT":\n'
        '    bpy.ops.object.mode_set(mode="OBJECT")\n'
        'deps = bpy.context.evaluated_depsgraph_get()\n'
        'prepared = []\n'
        'for o in list(bpy.data.objects):\n'
        '    if o.type == "MESH" and "source_asset" in o:\n'
        '        ev = o.evaluated_get(deps)\n'
        '        me = bpy.data.meshes.new_from_object(ev, preserve_all_data_layers=True, depsgraph=deps)\n'
        '        me.transform(ev.matrix_world)\n'
        '        prepared.append((o, me))\n'
        'for mat in bpy.data.materials:\n'
        '    if mat.use_nodes and mat.node_tree.animation_data:\n'
        '        for fc in list(mat.node_tree.animation_data.drivers):\n'
        '            path, idx = fc.data_path, fc.array_index\n'
        '            value = mat.node_tree.path_resolve(path)[idx]\n'
        '            mat.node_tree.driver_remove(path, idx)\n'
        '            mat.node_tree.path_resolve(path)[idx] = value\n'
        'world = bpy.context.scene.world\n'
        'if world and world.animation_data:\n'
        '    for fc in list(world.animation_data.drivers):\n'
        '        path, idx = fc.data_path, fc.array_index\n'
        '        if path.startswith((\'["Vehicle_Deform_\', \'["Electra_Deform_\', \'["SkinFX_Deform_\')):\n'
        '            world.driver_remove(path)\n'
        '            if path[2:-2] in world:\n'
        '                del world[path[2:-2]]\n'
        '        elif path.startswith(\'["FX_UV_\'):\n'
        '            value = world.path_resolve(path)[idx]\n'
        '            world.driver_remove(path, idx)\n'
        '            world.path_resolve(path)[idx] = value\n'
        'for o, me in prepared:\n'
        '    o.parent = None\n'
        '    if o.animation_data:\n'
        '        for fc in list(o.animation_data.drivers):\n'
        '            if fc.data_path == \'modifiers["Unified source skin"].show_viewport\':\n'
        '                o.driver_remove(fc.data_path)\n'
        '    o.modifiers.clear()\n'
        '    o.constraints.clear()\n'
        '    o.data = me\n'
        '    o.matrix_world = Matrix.Identity(4)\n'
        '    o.vertex_groups.clear()\n'
        'if rig:\n'
        '    bpy.data.objects.remove(rig, do_unlink=True)\n'
        'if bpy.data.filepath:\n'
        '    p = Path(bpy.data.filepath)\n'
        '    target = p.with_name(p.stem + "_Frozen.blend")\n'
        '    i = 1\n'
        '    while target.exists():\n'
        '        target = p.with_name(p.stem + f"_Frozen_{i}.blend")\n'
        '        i += 1\n'
        '    bpy.ops.wm.save_as_mainfile(filepath=str(target))\n'
    )


def _fx_module(name):
    # Blender launches this file as a script, outside the backend package.
    import importlib.util
    spec = importlib.util.spec_from_file_location(name + "_particles", Path(__file__).with_name(name + ".py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _skin_fx(rig, textures, load_image, warnings, action_curves, *, obsidian=False, electra=False, vagabond=False):
    module = _fx_module("hellbeast")
    if obsidian or electra or vagabond:
        skin = _fx_module("electra" if electra or vagabond else "obsidian_blade")
        if vagabond:
            _fx_module("vagabond").build(module, skin, rig, textures, load_image, action_curves)
            return
        skin.build(module, rig, textures, load_image, warnings, action_curves)
        return
    module.build(rig, textures, load_image, warnings, action_curves)


def _blender_main(manifest_path: Path) -> None:
    import bmesh
    import bpy
    from mathutils import Matrix, Vector

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    vehicle_tag = str(manifest.get("vehicle_tag") or "vehicle")
    skin_tag = str(manifest.get("skin_tag") or "").lower()
    nomad = skin_tag in {"leopard2a6_madmax_skin_bundle", "m1a2_madmax_skin_bundle",
                         "vbl-tow_madmax_skin_bundle"}
    vanguard = skin_tag in {"cattb_th04_skin_bundle", "m48-gau-8_th04_skin_bundle",
                            "object490_th04_skin_bundle", "pl-01_th04_skin_bundle"}
    vehicle_name = str(manifest.get("vehicle_name") or vehicle_tag)
    mode = str(manifest.get("mode") or "intact").lower()
    hellbeast = (mode == "intact" and vehicle_tag == "Leclerc-Termi_Hull01"
                 and skin_tag == "leclerc-termi_s7th_skin_bundle")
    obsidian = (mode == "intact" and vehicle_tag == "ZTZ-20_Hull01"
                and skin_tag == "ztz-20_obsidianblade_skin_bundle")
    electra = (mode == "intact" and vehicle_tag == "ZTQ-15_Hull01"
               and skin_tag in {"ztq-15_cnaa2021cn_skin_bundle", "ztq-15_cnaa2021_skin_bundle"}
               and bool(manifest.get("electra")))
    vagabond = mode == "intact" and bool(manifest.get("vagabond"))
    blend_out_path = Path(str(manifest["blend_out_path"])).resolve()
    textures_dir = Path(str(manifest.get("textures_dir") or blend_out_path.parent / "textures")).resolve()
    validation_out_path = Path(str(manifest.get("validation_out_path") or blend_out_path.with_suffix(".validation.json"))).resolve()
    options = dict(manifest.get("options") or {})
    pack_textures = bool(options.get("pack_textures", False))
    add_nla = bool(options.get("add_nla", mode == "intact"))

    warnings: list[str] = []
    rig_name = f"{_sanitize_slug(vehicle_tag)}_Rig"

    def mat4_from_list(vals: list[float] | None) -> Matrix:
        if not vals or len(vals) != 16:
            return Matrix.Identity(4)
        return Matrix([list(vals[0:4]), list(vals[4:8]), list(vals[8:12]), list(vals[12:16])])

    def parse_cry_node_matrices(cry_path: Path) -> dict[str, tuple[Matrix, Matrix]]:
        import struct

        out: dict[str, tuple[Matrix, Matrix]] = {}
        if not cry_path.is_file():
            return out
        data = cry_path.read_bytes()
        if len(data) < 20:
            return out
        chunks: list[tuple[int, int, int, int]] = []
        if data[:4] == b"CrCh":
            file_ver, num_chunks, table_off = struct.unpack_from("<III", data, 4)
            for i in range(num_chunks):
                off = table_off + i * 16
                if off + 16 > len(data):
                    break
                ctype_lo, cver, cid, _csize, coff = struct.unpack_from("<HHiII", data, off)
                chunks.append((ctype_lo + 0xCCCBF000, cver, coff, cid))
        elif data[:7] == b"CryTek\x00":
            _ftype, file_ver, table_off = struct.unpack_from("<III", data, 8)
            if table_off + 4 > len(data):
                return out
            num_chunks = struct.unpack_from("<I", data, table_off)[0]
            step = 16 if file_ver == 0x744 else 20
            for i in range(num_chunks):
                off = table_off + 4 + i * step
                if off + step > len(data):
                    break
                ctype, cver, coff, cid = struct.unpack_from("<IIIi", data, off)
                chunks.append((ctype, cver, coff, cid))
        else:
            return out

        hdr_skip = 16 if file_ver in (0x744, 0x745) else 0
        raw_nodes: dict[int, tuple[str, int, Matrix]] = {}
        for ctype, cver, coff, cid in chunks:
            if ctype != 0xCCCC000B or cver not in (0x823, 0x824):
                continue
            doff = coff + hdr_skip
            if doff + 148 > len(data):
                continue
            name = data[doff : doff + 64].split(b"\x00")[0].decode("utf-8", errors="replace").strip().lower()
            _obj_id, parent_id = struct.unpack_from("<2i", data, doff + 64)
            a = list(struct.unpack_from("<16f", data, doff + 84))
            a[15] = 1.0
            mat = Matrix([a[x : x + 4] for x in range(0, 16, 4)]).transposed()
            mat.translation *= 0.01
            raw_nodes[cid] = (name, parent_id, mat)

        world_cache: dict[int, Matrix] = {}

        def resolve_world(cid: int, visiting: set[int]) -> Matrix:
            if cid in world_cache:
                return world_cache[cid]
            _nm, pid, lmat = raw_nodes[cid]
            if pid in raw_nodes and pid != cid and pid not in visiting:
                visiting.add(cid)
                wmat = resolve_world(pid, visiting) @ lmat
                visiting.remove(cid)
            else:
                wmat = lmat.copy()
            world_cache[cid] = wmat
            return wmat

        for cid, (name, _pid, lmat) in raw_nodes.items():
            out[name] = (lmat, resolve_world(cid, set()))
        return out

    def _rot_only_3x3(mat: Matrix) -> Matrix:
        m3 = mat.to_3x3()
        c0 = m3.col[0].copy()
        c1 = m3.col[1].copy()
        c2 = m3.col[2].copy()
        if c0.length > 1e-8:
            c0.normalize()
        else:
            c0 = Vector((1.0, 0.0, 0.0))
        c2_proj = c0.cross(c1)
        if c2_proj.length > 1e-8:
            c2 = c2_proj.normalized()
            c1 = c2.cross(c0).normalized()
        elif c2.length > 1e-8:
            c2.normalize()
            c1 = c2.cross(c0).normalized()
        else:
            c1 = Vector((0.0, 1.0, 0.0))
            c2 = Vector((0.0, 0.0, 1.0))
        return Matrix((
            (c0.x, c1.x, c2.x),
            (c0.y, c1.y, c2.y),
            (c0.z, c1.z, c2.z),
        ))

    def _orthonormalize_rigid_m(mat: Matrix) -> Matrix:
        out = _rot_only_3x3(mat).to_4x4()
        out.translation = mat.translation.copy()
        return out

    def _mat3_max_diff(a: Matrix, b: Matrix) -> float:
        return max(abs(a[r][c] - b[r][c]) for r in range(3) for c in range(3))

    def _resolve_cgf_child_world(root_obj: Any) -> Matrix:
        queue: list[tuple[Any, Matrix]] = [(root_obj, root_obj.matrix_basis.copy())]
        while queue:
            cur, wm = queue.pop(0)
            if cur.type == "MESH" and "$lod" not in str(cur.name).lower() and not str(cur.name).startswith("Icosphere"):
                return wm
            for ch in cur.children:
                queue.append((ch, wm @ ch.matrix_basis))
        return root_obj.matrix_basis.copy()

    def _compute_cgf_root_placement(
        r_obj: Any,
        cga_local: Matrix | None,
        attach_world: Matrix,
        use_parent_obj: bool,
    ) -> Matrix:
        """Compute Pattern A/B/C matrix_basis for a CGF root object."""
        m_root = r_obj.matrix_basis.copy()
        w_cgf = _resolve_cgf_child_world(r_obj)
        r_root = _rot_only_3x3(m_root)
        r_wcgf = _rot_only_3x3(w_cgf)
        ident3 = Matrix.Identity(3)
        if _mat3_max_diff(r_root, ident3) <= 1e-3:
            rel_root = m_root
            if (cga_local is not None
                    and cga_local.translation.length > 0.2
                    and (w_cgf.translation - cga_local.translation).length < 1e-4):
                cancel = Matrix.Translation(-w_cgf.translation)
                rel_root = cancel @ m_root
        else:
            r_cga = _rot_only_3x3(cga_local) if cga_local is not None else ident3
            r_att = _rot_only_3x3(attach_world)
            cga_non_id = cga_local is not None and _mat3_max_diff(r_cga, ident3) > 1e-3
            att_non_id = _mat3_max_diff(r_att, ident3) > 1e-3
            if not cga_non_id and not att_non_id:
                rel_root = m_root
            else:
                err_root_cga = _mat3_max_diff(r_root, r_cga)
                err_root_att = _mat3_max_diff(r_root, r_att)
                err_w_cga = _mat3_max_diff(r_wcgf, r_cga)
                err_w_att = _mat3_max_diff(r_wcgf, r_att)
                min_root_err = min(err_root_cga if cga_non_id else 9.0, err_root_att if att_non_id else 9.0)
                min_w_err = min(err_w_cga if cga_non_id else 9.0, err_w_att if att_non_id else 9.0)
                if min_w_err < 0.08 and min_w_err + 1e-3 < min_root_err:
                    # Pattern B: internal root@child chain combines to match CGA_local/attach.
                    r_cancel = (
                        r_cga if (cga_non_id and (not att_non_id or err_w_cga <= err_w_att)) else r_att
                    ).to_4x4()
                    rel_root = r_cancel.inverted() @ m_root
                else:
                    # Pattern A/C & rotated-parent unreset CGF root: strip ONLY rotation/translation
                    # at unit scale so reciprocal root/child scale pairs remain intact.
                    # Also cancel baked child translation when w_cgf.t duplicates cga_local.t/attach_world.t (Type96 era01..06).
                    cancel_t = m_root.translation.copy()
                    w_t = w_cgf.translation
                    if (
                        cga_local is not None
                        and cga_local.translation.length > 0.2
                        and (w_t - cga_local.translation).length < 0.08
                    ) or (
                        attach_world.translation.length > 0.2
                        and (w_t - attach_world.translation).length < 0.08
                    ):
                        cancel_t = w_t.copy()
                    r_root_only = r_root.to_4x4()
                    r_root_only.translation = cancel_t
                    rel_root = r_root_only.inverted() @ m_root
        return rel_root if use_parent_obj else (attach_world @ rel_root)

    def _strip_unreset_cgf_child_translations(
        r_obj: Any,
        hull_obj: Any,
        attach_world: Matrix,
    ) -> None:
        """Strip unreset 3dsMax node translations on R==I CGFs (K1A1 spacedstock, KF51 era26..30)."""
        if hull_obj is None or hull_obj.type != "MESH":
            return
        if attach_world.translation.length > 1e-3 or r_obj.matrix_basis.translation.length > 1e-3:
            return
        ident3 = Matrix.Identity(3)
        if _mat3_max_diff(_rot_only_3x3(r_obj.matrix_basis), ident3) > 1e-2:
            return
        h_pts = [hull_obj.matrix_world @ Vector(v) for v in hull_obj.bound_box]
        h_min = Vector((min(p[0] for p in h_pts), min(p[1] for p in h_pts), min(p[2] for p in h_pts)))
        h_max = Vector((max(p[0] for p in h_pts), max(p[1] for p in h_pts), max(p[2] for p in h_pts)))

        bpy.context.view_layer.update()
        queue = [r_obj]
        while queue:
            cur = queue.pop(0)
            queue.extend(list(cur.children))
            if cur is r_obj or cur.type != "MESH":
                continue
            if "$lod" in str(cur.name).lower() or "$physics" in str(cur.name).lower():
                continue
            if _mat3_max_diff(_rot_only_3x3(cur.matrix_basis), ident3) > 1e-2:
                continue
            if cur.matrix_basis.translation.length <= 0.30:
                continue
            aft_pts = [cur.matrix_world @ Vector(v) for v in cur.bound_box]
            aft_min = Vector((min(p[0] for p in aft_pts), min(p[1] for p in aft_pts), min(p[2] for p in aft_pts)))
            aft_max = Vector((max(p[0] for p in aft_pts), max(p[1] for p in aft_pts), max(p[2] for p in aft_pts)))

            mw_zero = cur.matrix_world.copy()
            mw_zero.translation = attach_world.translation.copy()
            raw_pts = [mw_zero @ Vector(v) for v in cur.bound_box]
            raw_min = Vector((min(p[0] for p in raw_pts), min(p[1] for p in raw_pts), min(p[2] for p in raw_pts)))
            raw_max = Vector((max(p[0] for p in raw_pts), max(p[1] for p in raw_pts), max(p[2] for p in raw_pts)))

            fits_hull = (
                raw_min[2] >= h_min[2] - 0.10
                and raw_min[0] >= h_min[0] - 0.20
                and raw_max[0] <= h_max[0] + 0.20
                and raw_min[1] >= h_min[1] - 0.20
                and raw_max[1] <= h_max[1] + 0.20
            )
            out_of_hull = (
                (aft_min[2] < 0.05 and raw_min[2] > 0.20)
                or aft_min[2] < h_min[2] - 0.15
                or aft_min[0] < h_min[0] - 0.40
                or aft_max[0] > h_max[0] + 0.40
                or aft_min[1] < h_min[1] - 0.40
                or aft_max[1] > h_max[1] + 0.40
            )
            if fits_hull and out_of_hull:
                cur.matrix_basis.translation = Vector((0.0, 0.0, 0.0))

    def _strip_prebaked_world_cgf_attach(
        r_obj: Any,
        hull_obj: Any,
        attach_world: Matrix,
        part_id: str = "",
        parent_node: str = "",
    ) -> None:
        """Detach pre-baked vehicle-world CGFs anchored to non-zero CGA nodes (2x translation guard)."""
        if hull_obj is None or hull_obj.type != "MESH":
            return
        if parent_node.lower().startswith("turret_misc"):
            return
        if attach_world.translation.length <= 0.5:
            return
        ident3 = Matrix.Identity(3)
        if _mat3_max_diff(_rot_only_3x3(r_obj.matrix_basis), ident3) > 1e-2:
            return
        h_pts = [hull_obj.matrix_world @ Vector(v) for v in hull_obj.bound_box]
        h_min = Vector((min(p[0] for p in h_pts), min(p[1] for p in h_pts), min(p[2] for p in h_pts)))
        h_max = Vector((max(p[0] for p in h_pts), max(p[1] for p in h_pts), max(p[2] for p in h_pts)))

        bpy.context.view_layer.update()
        queue = [r_obj]
        while queue:
            cur = queue.pop(0)
            queue.extend(list(cur.children))
            if cur.type != "MESH":
                continue
            if "$lod" in str(cur.name).lower() or "$physics" in str(cur.name).lower():
                continue
            if _mat3_max_diff(_rot_only_3x3(cur.matrix_basis), ident3) > 1e-2:
                continue
            aft_pts = [cur.matrix_world @ Vector(v) for v in cur.bound_box]
            aft_min = Vector((min(p[0] for p in aft_pts), min(p[1] for p in aft_pts), min(p[2] for p in aft_pts)))
            aft_max = Vector((max(p[0] for p in aft_pts), max(p[1] for p in aft_pts), max(p[2] for p in aft_pts)))

            raw_pts = [p - attach_world.translation for p in aft_pts]
            raw_min = Vector((min(p[0] for p in raw_pts), min(p[1] for p in raw_pts), min(p[2] for p in raw_pts)))
            raw_max = Vector((max(p[0] for p in raw_pts), max(p[1] for p in raw_pts), max(p[2] for p in raw_pts)))
            raw_in_range = (
                raw_min[2] > 0.85
                and raw_max[2] <= 3.20
                and raw_min[0] >= h_min[0] - 0.50
                and raw_max[0] <= h_max[0] + 0.50
                and raw_min[1] >= h_min[1] - 0.50
                and raw_max[1] <= h_max[1] + 0.50
            )
            is_hull_or_noeffect = "_hull" in part_id.lower() or parent_node.lower().startswith(("hull", "noeffect"))
            aft_pushed_far = (
                aft_max[2] > max(float(h_max[2]), 2.5) + 1.0
                or (is_hull_or_noeffect and raw_max[2] <= h_max[2] + 0.25 and aft_min[2] > h_max[2] + 0.50)
                or aft_max[1] > h_max[1] + 1.50
                or aft_min[1] < h_min[1] - 1.50
                or aft_max[0] > h_max[0] + 1.00
                or aft_min[0] < h_min[0] - 1.00
            )
            if raw_in_range and aft_pushed_far:
                if r_obj.parent is not None:
                    r_rot_only = attach_world.to_3x3().to_4x4()
                    r_obj.parent = None
                    r_obj.matrix_basis = r_rot_only @ r_obj.matrix_basis
                else:
                    r_obj.matrix_basis.translation = r_obj.matrix_basis.translation - attach_world.translation
                break

    def build_cga_lookup(cga_nodes: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
        lookup: dict[str, dict[str, Any]] = {}
        same_name_children = {}
        for item in cga_nodes:
            name = str(item.get("name") or "").strip()
            if not name:
                continue
            key = str(item.get("name_lower") or name.lower()).strip()
            local_m = mat4_from_list(item.get("local_matrix"))
            if str(item.get("parent_name") or "").strip().lower() == key:
                # A same-named mesh is a child of the socket, not a second
                # definition of the socket. Keep their local poses separate.
                same_name_children[key] = local_m
                continue
            world_m = mat4_from_list(item.get("world_matrix")) if item.get("world_matrix") else local_m
            lookup[key] = {
                "name": name,
                "parent_name": (str(item["parent_name"]).strip().lower() if item.get("parent_name") else None),
                "local_matrix": local_m,
                "world_matrix": world_m,
            }
        for key, child_pose in same_name_children.items():
            if key in lookup:
                lookup[key]["child_local_matrix"] = child_pose
        return lookup

    _PROXY_PART_TOKENS = (
        "proxy",
        "physics",
        "collision",
        "nodraw",
        "decal_slot",
    )
    _GENERIC_MAT_NAME_RE = re.compile(r"^material(\d+)$", re.IGNORECASE)
    _CREW_TOKEN_RE = re.compile(r"(?:^|[/_-])crew(?:$|[/_-]|\d)")
    _ALPHA_CLIP_DOUBLE_SIDED_KEYS = ("track", "tread", "cage", "lattice", "net", "wire", "camonet")
    _WHEELED_VEHICLE_TAGS = frozenset({
        "AMX-10RCR_Hull01", "B1Centauro120_Hull01", "B1Centauro155_Hull01", "B1Centauro_Hull01",
        "B1Draco_Hull01", "BTR-82A_Hull01", "Boxer-CRV_Hull01", "Bulsae-6_Hull01", "CRAB_Hull01",
        "Centauro-2_Hull01", "Dragoon300-90_Hull01", "EBRC-Jaguar_Hull01", "EE-18-Sucuri-II_Hull01",
        "ERC90-F4_Hull01", "FV721_Hull01", "K-153_Hull01", "KTO-Rosomak-M1_Hull01", "KTO-Rosomak_Hull01",
        "KornetEM_Hull01", "LAV-150-90_Hull01", "LAV-150_Hull01", "LAV-300_Hull01", "LAV-600_Hull01",
        "M1128Stryker_Hull01", "M1134_Hull01", "MMEV_Hull01", "OA-82-Jarmila-2_Hull01", "OT-64Cobra_Hull01",
        "OT-65A_Hull01", "PTL02_Hull01", "RST-V-Shadow_Hull01", "Rooikat76_Hull01", "ST1_Hull01",
        "Sphinx_Hull01", "Taifun-VDV_Hull01", "Type16-MCV_Hull01", "Type625E_Hull01", "VBL-TOW_Hull01",
        "VBLSWB_Hull01", "VBR_Hull01", "VCAC-Mephisto_Hull01", "Wilk-XC-8_Hull01", "Wilk_Hull01",
        "ZBL-09_Hull01", "ZTL-11_Hull01", "ZUBR-PSP_Hull01", "Zhalo-S-2S14_Hull01",
    })
    _HYDROPNEUMATIC_VEHICLE_TAGS = frozenset({
        "BMD-1_Hull01", "BMD-2_Hull01", "MBT-70_Hull01", "BMD-4_Hull01", "Challenger2-140_Hull01",
        "AMX-10RCR_Hull01", "Kampfpanzer70_Hull01", "BMD-1P_Hull01", "BMD-2M_Hull01",
        "Sprut-SD-2S25_Hull01", "Object279_Hull01", "Object279-Victory_Hull01", "K1A1_Hull01",
        "Altay_Hull01", "Type90_Hull01", "Object490_Hull01", "RST-V-Shadow_Hull01", "M1-TTB_Hull01",
        "CATTB_Hull01", "K2-BlackPanther_Hull01", "Type10_Hull01", "Harimau_Hull01", "Type74_Hull01",
        "ZTQ-15_Hull01", "Kornet-D1_Hull01", "MPF-LT_Hull01", "Arjun_Hull01", "EBRC-Jaguar_Hull01",
        "XK3_Hull01", "ZBD-100_Hull01",
    })

    def extract_generic_mat_slot_index(raw_mat_name: str) -> int | None:
        m = _GENERIC_MAT_NAME_RE.match(str(raw_mat_name or "").strip())
        return int(m.group(1)) if m else None

    def is_proxy_or_collision_part(
        part_id: str,
        source_path: str,
        parent_node: str,
        category: str,
        raw_mat_names: list[str],
        *,
        has_real_uv: bool = False,
    ) -> bool:
        ident = f"{part_id} {source_path} {parent_node} {category}".lower()
        if any(tok in ident for tok in _PROXY_PART_TOKENS) or _CREW_TOKEN_RE.search(ident):
            return True
        if not has_real_uv and ("spacedstock" in ident or "armor_spaced_stock" in ident):
            return True
        for raw_name in raw_mat_names:
            low = str(raw_name or "").strip().lower()
            if not low or _GENERIC_MAT_NAME_RE.match(low):
                continue
            if any(tok in low for tok in ("proxy", "nodraw", "physics", "collision")):
                return True
        return False

    def pick_fallback_material_key(
        mat_specs: dict[str, dict[str, Any]],
        *,
        part_id: str,
        source_path: str,
        parent_node: str,
        category: str,
        slot_index_hint: int | None = None,
    ) -> str | None:
        hint = f"{part_id} {source_path} {category} {parent_node}".lower()
        want_tread = any(k in hint for k in ("tread", "track"))
        want_garage_tread = want_tread and any(k in hint for k in ("garage", "_g"))
        want_susp = any(k in hint for k in ("suspension", "wheel"))
        want_cannon = any(k in hint for k in ("cannon", "cannonbase", "gun", "mantlet", "barrel", "ordnance"))
        want_hull_explicit = "hull" in hint and "turret" not in hint
        want_turret = (
            not want_cannon
            and not want_tread
            and not want_susp
            and not want_hull_explicit
            and any(k in hint for k in ("turret", "aps", "cupola", "hatch", "optic", "sight", "radar", "mg", "launcher", "atgm"))
        )

        candidates: list[tuple[int, int, str]] = []
        for key, spec in mat_specs.items():
            shader_low = str(spec.get("shader", "") or "").strip().lower()
            mat_name_low = str(spec.get("material_name", "") or "").strip().lower()
            src_mtl_low = str(spec.get("source_mtl", "") or "").strip().lower()
            if shader_low == "nodraw" or any(tok in mat_name_low for tok in ("proxy", "nodraw", "physics", "collision")):
                continue
            score = 100
            is_glass_or_fx = any(tok in mat_name_low for tok in ("glass", "light", "emissive", "decal", "lattice", "cloth"))
            is_spaced_mtl = "spaced_armor" in src_mtl_low or "spacedarmor" in src_mtl_low
            is_antenna_mtl = "vehicles_common" in src_mtl_low or "antenna" in src_mtl_low
            if is_glass_or_fx:
                score += 80
            if is_spaced_mtl:
                score += 50
            if is_antenna_mtl:
                score += 40

            if want_tread:
                if "track" in mat_name_low or "tread" in mat_name_low or "track" in src_mtl_low or "tread" in src_mtl_low:
                    score -= 60
                    is_garage_mat = "garage" in mat_name_low or "_g" in mat_name_low
                    if want_garage_tread == is_garage_mat:
                        score -= 10
                elif "hull" in src_mtl_low or "hull" in mat_name_low:
                    score -= 30
            elif want_susp:
                if "hull" in src_mtl_low and "hull" in mat_name_low:
                    score -= 55
                elif "hull" in src_mtl_low or "wheels" in mat_name_low:
                    score -= 40
            elif want_cannon:
                if "cannon" in src_mtl_low or "cannon" in mat_name_low:
                    score -= 60
                elif "turret" in src_mtl_low or "turret" in mat_name_low:
                    score -= 45
                elif "hull" in src_mtl_low and "hull" in mat_name_low:
                    score -= 30
            elif want_turret:
                if "turret" in src_mtl_low or "turret" in mat_name_low:
                    score -= 60
                elif "hull" in src_mtl_low and "hull" in mat_name_low:
                    score -= 35
            else:
                if "hull" in src_mtl_low and "hull" in mat_name_low:
                    score -= 60
                elif "hull" in src_mtl_low:
                    score -= 40
                elif "turret" in src_mtl_low or "turret" in mat_name_low:
                    score -= 25

            slot_idx = int(spec.get("slot_index", 0) or 0)
            if slot_index_hint is not None and slot_idx == slot_index_hint and not is_glass_or_fx and not is_spaced_mtl and not is_antenna_mtl:
                score -= 80
            candidates.append((score, slot_idx, str(key)))

        if not candidates:
            return None
        candidates.sort(key=lambda item: (item[0], item[1], item[2]))
        return candidates[0][2]

    def resolve_material_key(
        mat: Any,
        face_mat_idx: int,
        mat_slots: list[str],
        mat_specs: dict[str, dict[str, Any]],
    ) -> str | None:
        if mat is not None:
            raw_key = re.sub(r"\.\d+$", "", mat.name)
            if raw_key in mat_specs:
                return raw_key
        if 0 <= face_mat_idx < len(mat_slots):
            slot_key = mat_slots[face_mat_idx]
            if slot_key in mat_specs:
                return slot_key
        return None

    def clear_and_init_scene() -> None:
        bpy.ops.wm.read_factory_settings(use_empty=True)
        scene = bpy.context.scene
        scene.unit_settings.system = "METRIC"
        scene.view_settings.view_transform = "AgX"
        try:
            scene.view_settings.look = "AgX - Medium High Contrast"
        except Exception:
            pass
        scene.view_settings.exposure = -0.7 if mode == "armor" else 0.0

    def import_geometry_parts(
        parts: list[dict[str, Any]],
        cga_lookup: dict[str, dict[str, Any]],
        mat_specs: dict[str, dict[str, Any]],
    ) -> tuple[Any, dict[str, Any], list[Any]]:
        title_suffix = "Wreck" if mode == "wreck" else "Vehicle"
        root_coll = bpy.data.collections.new(f"{vehicle_name} | {title_suffix}")
        bpy.context.scene.collection.children.link(root_coll)

        main_nodes: dict[str, Any] = {}
        ordered_parts = sorted(
            parts,
            key=lambda p: (0 if str(p.get("category", "")).lower() == "main" else 1),
        )

        for part in ordered_parts:
            if not part.get("visible", True):
                continue
            glb_path = Path(str(part.get("glb_path", "")))
            if not glb_path.is_file():
                warnings.append(f"Missing converted GLB skipped: {glb_path}")
                continue

            source_path = str(part.get("source_path") or glb_path.name)
            category = str(part.get("category") or "attachment")
            parent_node = str(part.get("parent_node") or "root")
            mat_slots = list(part.get("material_slots") or [])
            attach_t = part.get("attach_transform")

            before = set(bpy.data.objects)
            bpy.ops.import_scene.gltf(filepath=str(glb_path))
            new_objs = set(bpy.data.objects) - before
            # Match the preview: an LOD may be a mesh or a parent of meshes.
            # Filter only this import, before resolving sockets or binding the rig.
            excluded = set()
            for obj in new_objs:
                node = obj
                while node in new_objs:
                    if "$lod" in node.name.lower():
                        excluded.add(obj)
                        break
                    node = node.parent
            new_objs.difference_update(excluded)
            for obj in excluded:
                mesh = obj.data if obj.type == "MESH" else None
                bpy.data.objects.remove(obj, do_unlink=True)
                if mesh is not None and mesh.users == 0:
                    bpy.data.meshes.remove(mesh)
            if not new_objs:
                continue

            is_main = category.lower() == "main"
            is_chr = source_path.lower().endswith(".chr")
            chr_nodes: dict[str, tuple[Matrix, Matrix]] = {}
            if not is_main and is_chr:
                for cand_chr in (
                    glb_path.with_suffix(".chr"),
                    textures_dir.parent / "source" / source_path,
                ):
                    if cand_chr.is_file():
                        chr_nodes = parse_cry_node_matrices(cand_chr)
                        if chr_nodes:
                            break

            has_explicit_cdf_attach = bool(part.get("explicit_placement", False))
            if not is_main and is_chr and attach_t is not None:
                att_m_chk = mat4_from_list(attach_t)
                has_explicit_cdf_attach = (
                    has_explicit_cdf_attach or att_m_chk.translation.length > 1e-4
                    or _mat3_max_diff(_rot_only_3x3(att_m_chk), Matrix.Identity(3)) > 1e-4
                )

            has_vehicle_chr_pose = False
            chr_has_node_pose = False
            chr_max_bone_pos = 0.0
            roots: list[Any] = []
            for obj in new_objs:
                for c in list(obj.users_collection):
                    c.objects.unlink(obj)
                root_coll.objects.link(obj)

                orig_node = re.sub(r"\.\d+$", "", obj.name).strip().lower()
                is_socket_child = False
                if is_main and orig_node in cga_lookup:
                    pose = cga_lookup[orig_node]
                    is_socket_child = ("child_local_matrix" in pose and obj.parent is not None
                                       and re.sub(r"\.\d+$", "", obj.parent.name).strip().lower() == orig_node)
                    obj.matrix_basis = pose["child_local_matrix" if is_socket_child else "local_matrix"]
                elif not is_main and is_chr and not has_explicit_cdf_attach:
                    if orig_node in chr_nodes:
                        chr_local, chr_world = chr_nodes[orig_node]
                        if (
                            chr_world.translation.length > 0.05
                            or _mat3_max_diff(_rot_only_3x3(chr_world), Matrix.Identity(3)) > 1e-3
                        ):
                            if obj.parent in new_objs:
                                bpy.context.view_layer.update()
                                par_w = obj.parent.matrix_world
                                if par_w.translation.length > 0.05:
                                    obj.matrix_basis = par_w.inverted() @ chr_world
                                else:
                                    obj.matrix_basis = chr_local
                            else:
                                obj.matrix_basis = chr_world
                            chr_has_node_pose = True
                    if obj.type == "ARMATURE":
                        b_max = max((b.head_local.length for b in obj.data.bones), default=0.0)
                        if b_max > chr_max_bone_pos:
                            chr_max_bone_pos = b_max
                if is_main and not is_socket_child:
                    main_nodes[orig_node] = obj
                if obj.parent not in new_objs:
                    roots.append(obj)

                obj["source_asset"] = source_path
                obj["source_node"] = orig_node
                obj["attachment"] = parent_node
                obj["part_category"] = category
                obj["part_id"] = str(part.get("part_id") or "")

            if not is_main and is_chr and not has_explicit_cdf_attach:
                if chr_has_node_pose:
                    has_vehicle_chr_pose = True
                elif chr_max_bone_pos > 0.05:
                    p_low = parent_node.strip().lower()
                    cga_info_chr = cga_lookup.get(p_low)
                    att_len = 0.0
                    if attach_t is not None:
                        att_m_chr = mat4_from_list(attach_t)
                        att_len = att_m_chr.translation.length
                    if att_len < 1e-4 and cga_info_chr is not None:
                        att_len = cga_info_chr["world_matrix"].translation.length
                    parent_is_nonroot = p_low != "root" and att_len > 0.1
                    raw_pts_chr: list[Vector] = []
                    for m_obj in new_objs:
                        # The glTF importer adds a unit Icosphere for bone display.
                        # Its bounds span the origin even when the skinned part
                        # is already in vehicle space. Ignore it here as on export.
                        if (m_obj.type != "MESH" or "$lod" in m_obj.name.lower()
                                or m_obj.name.startswith("Icosphere")):
                            continue
                        raw_pts_chr.extend(m_obj.matrix_local @ Vector(v) for v in m_obj.bound_box)
                    if raw_pts_chr and parent_is_nonroot:
                        raw_min_z_chr = min(p[2] for p in raw_pts_chr)
                        raw_ctr_chr = Vector((
                            0.5 * (min(p[0] for p in raw_pts_chr) + max(p[0] for p in raw_pts_chr)),
                            0.5 * (min(p[1] for p in raw_pts_chr) + max(p[1] for p in raw_pts_chr)),
                            0.5 * (min(p[2] for p in raw_pts_chr) + max(p[2] for p in raw_pts_chr)),
                        ))
                        is_local_hinge = (
                            (raw_min_z_chr < 0.0 or raw_ctr_chr.length < 0.8)
                            and not (raw_min_z_chr > 0.3 or abs(raw_ctr_chr.y) > 1.0)
                        )
                        has_vehicle_chr_pose = not is_local_hinge
                    else:
                        has_vehicle_chr_pose = True

            if not is_main and not has_vehicle_chr_pose:
                p_low = parent_node.strip().lower()
                parent_obj = main_nodes.get(p_low)
                cga_info = cga_lookup.get(p_low)
                cga_local_raw = cga_info["local_matrix"] if cga_info else None
                cga_world_raw = cga_info["world_matrix"] if cga_info else None
                cga_local_m = _orthonormalize_rigid_m(cga_local_raw) if cga_local_raw is not None else None
                cga_world_m = _orthonormalize_rigid_m(cga_world_raw) if cga_world_raw is not None else None
                att_has_scale = (
                    cga_world_raw is not None
                    and any(abs(s - 1.0) > 1e-3 for s in cga_world_raw.to_scale())
                )
                if not att_has_scale and parent_obj is not None:
                    bpy.context.view_layer.update()
                    att_has_scale = any(abs(s - 1.0) > 1e-3 for s in parent_obj.matrix_world.to_scale())
                is_cgf_file = source_path.lower().endswith(".cgf")

                for r_obj in roots:
                    if (source_path.lower() == "objects/vehicles/mbt/strv-122/strv-122_smokecaps_turret.cgf"
                            and p_low == "smoke_caps" and cga_world_m is not None
                            and attach_t is None and not has_explicit_cdf_attach):
                        # This helper node has no imported mesh transform.
                        # Use its original CGA frame as in the GLB preview.
                        r_obj.parent = None
                        r_obj.matrix_basis = cga_world_m @ r_obj.matrix_basis
                    elif attach_t is not None:
                        attach_raw = mat4_from_list(attach_t)
                        is_identity_attach = (
                            attach_raw.translation.length < 1e-4
                            and max(
                                abs(attach_raw[i][j] - (1.0 if i == j else 0.0))
                                for i in range(3)
                                for j in range(3)
                            ) < 1e-4
                        )
                        attach_m = _orthonormalize_rigid_m(attach_raw)
                        if part.get("explicit_placement", False):
                            r_obj.parent = None
                            r_obj.matrix_basis = attach_m @ r_obj.matrix_basis
                        elif is_identity_attach and parent_obj is not None and not att_has_scale:
                            r_obj.parent = parent_obj
                            if is_cgf_file:
                                att_w = cga_world_m if cga_world_m is not None else _orthonormalize_rigid_m(parent_obj.matrix_world)
                                r_obj.matrix_basis = _compute_cgf_root_placement(
                                    r_obj, cga_local_m, att_w, use_parent_obj=True
                                )
                        elif is_identity_attach and (cga_world_m is not None or parent_obj is not None):
                            r_obj.parent = None
                            att_w = cga_world_m if cga_world_m is not None else _orthonormalize_rigid_m(parent_obj.matrix_world)
                            if is_cgf_file:
                                r_obj.matrix_basis = _compute_cgf_root_placement(
                                    r_obj, cga_local_m, att_w, use_parent_obj=False
                                )
                            else:
                                r_obj.matrix_basis = att_w @ r_obj.matrix_basis
                        else:
                            # CryEngine .cdf Position/Rotation are character-space (world-space) transforms.
                            # Keep attachment tag for unified skeleton binding without double-applying parent_obj.
                            r_obj.parent = None
                            if is_cgf_file:
                                r_obj.matrix_basis = _compute_cgf_root_placement(
                                    r_obj, cga_local_m, attach_m, use_parent_obj=False
                                )
                            else:
                                r_obj.matrix_basis = attach_m @ r_obj.matrix_basis
                    elif parent_obj is not None and not att_has_scale:
                        r_obj.parent = parent_obj
                        if is_cgf_file:
                            att_w = cga_world_m if cga_world_m is not None else _orthonormalize_rigid_m(parent_obj.matrix_world)
                            r_obj.matrix_basis = _compute_cgf_root_placement(
                                r_obj, cga_local_m, att_w, use_parent_obj=True
                            )
                    elif cga_world_m is not None or parent_obj is not None:
                        r_obj.parent = None
                        att_w = cga_world_m if cga_world_m is not None else _orthonormalize_rigid_m(parent_obj.matrix_world)
                        if is_cgf_file:
                            r_obj.matrix_basis = _compute_cgf_root_placement(
                                r_obj, cga_local_m, att_w, use_parent_obj=False
                            )
                        else:
                            r_obj.matrix_basis = att_w @ r_obj.matrix_basis

                    if is_cgf_file and not part.get("explicit_placement", False):
                        att_check = cga_world_m if cga_world_m is not None else (
                            parent_obj.matrix_world if parent_obj is not None else Matrix.Identity(4)
                        )
                        _strip_unreset_cgf_child_translations(r_obj, main_nodes.get("hull"), att_check)
                        _strip_prebaked_world_cgf_attach(
                            r_obj,
                            main_nodes.get("hull"),
                            att_check,
                            part_id=str(part.get("part_id") or ""),
                            parent_node=parent_node,
                        )

            for obj in list(new_objs):
                if obj.type != "MESH":
                    continue
                if obj.name.startswith("Icosphere") or not obj.data.materials:
                    for mk, mv in list(main_nodes.items()):
                        if mv == obj:
                            del main_nodes[mk]
                    bpy.data.objects.remove(obj, do_unlink=True)
                    continue

                # Map mesh material slots to canonical material keys and strip NoDraw/unmapped/proxy faces.
                slot_keys: list[str | None] = []
                any_mapped = False
                raw_mat_names: list[str] = []
                raw_names_per_slot: list[str] = []
                for idx, m in enumerate(obj.data.materials):
                    raw_name = re.sub(r"\.\d+$", "", m.name) if m is not None else ""
                    raw_names_per_slot.append(raw_name)
                    if raw_name:
                        raw_mat_names.append(raw_name)
                    mkey = resolve_material_key(m, idx, mat_slots, mat_specs)
                    override_slots = part.get("material_override_slots") or []
                    slot_match = re.search(r"__(\d+)__", raw_name)
                    slot_id = int(slot_match.group(1)) if slot_match else idx
                    if override_slots and 0 <= slot_id < len(override_slots):
                        mkey = override_slots[slot_id] if override_slots[slot_id] in mat_specs else None
                    if mkey is not None:
                        any_mapped = True
                        if mkey in mat_specs:
                            spec = mat_specs[mkey]
                            shader_low = str(spec.get("shader", "")).lower()
                            mat_name_low = str(spec.get("material_name", "")).lower()
                            if (
                                shader_low == "nodraw"
                                or (mode == "wreck" and mat_name_low.startswith("proxy"))
                                or "gunheat" in mat_name_low
                                or "barrelheat" in mat_name_low
                            ):
                                mkey = None
                    slot_keys.append(mkey)

                has_real_uv = False
                uv_layer = obj.data.uv_layers.active if obj.data.uv_layers else None
                if uv_layer and len(uv_layer.data):
                    u0, v0 = uv_layer.data[0].uv
                    for loop_uv in uv_layer.data[:256]:
                        if abs(loop_uv.uv[0] - u0) > 1e-5 or abs(loop_uv.uv[1] - v0) > 1e-5:
                            has_real_uv = True
                            break

                if (
                    not any_mapped
                    and len(obj.data.polygons) > 0
                    and not is_proxy_or_collision_part(
                        str(obj.get("part_id") or ""),
                        str(obj.get("source_asset") or ""),
                        str(obj.get("attachment") or ""),
                        str(obj.get("part_category") or ""),
                        raw_mat_names,
                        has_real_uv=has_real_uv,
                    )
                ):
                    fb_cache: dict[int | None, str | None] = {}
                    new_slot_keys: list[str | None] = []
                    for rname in raw_names_per_slot:
                        slot_hint = extract_generic_mat_slot_index(rname)
                        if slot_hint not in fb_cache:
                            fb_cache[slot_hint] = pick_fallback_material_key(
                                mat_specs,
                                part_id=str(obj.get("part_id") or ""),
                                source_path=str(obj.get("source_asset") or ""),
                                parent_node=str(obj.get("attachment") or ""),
                                category=str(obj.get("part_category") or ""),
                                slot_index_hint=slot_hint,
                            )
                        new_slot_keys.append(fb_cache[slot_hint])
                    chosen_fbs = sorted({k for k in new_slot_keys if k})
                    if chosen_fbs:
                        slot_keys = new_slot_keys
                        if len(chosen_fbs) == 1:
                            for p in obj.data.polygons:
                                p.material_index = 0
                        warnings.append(
                            f"Material fallback for '{obj.get('part_id') or obj.name}' ({obj.get('source_asset') or ''}): "
                            f"unmapped {sorted(set(raw_mat_names)) or ['<none>']} -> {repr(chosen_fbs[0]) if len(chosen_fbs) == 1 else chosen_fbs}"
                        )

                bm = bmesh.new()
                bm.from_mesh(obj.data)
                bad_faces = []
                for f in bm.faces:
                    if f.material_index < 0 or f.material_index >= len(slot_keys) or slot_keys[f.material_index] is None:
                        bad_faces.append(f)
                if bad_faces:
                    bmesh.ops.delete(bm, geom=bad_faces, context="FACES")
                    bm.to_mesh(obj.data)
                bm.free()

                if not len(obj.data.polygons):
                    for mk, mv in list(main_nodes.items()):
                        if mv == obj:
                            del main_nodes[mk]
                    bpy.data.objects.remove(obj, do_unlink=True)
                    continue

                # Ensure every valid slot on the mesh has a uniquely named placeholder material for separation.
                for idx, mkey in enumerate(slot_keys):
                    if mkey is not None:
                        tmp_mat = bpy.data.materials.get(mkey) or bpy.data.materials.new(mkey)
                        obj.data.materials[idx] = tmp_mat

        bpy.context.view_layer.update()

        # Separate meshes by material while keeping vertex groups and source metadata.
        for obj in list(root_coll.objects):
            if obj.type != "MESH":
                continue
            used_indices = sorted({p.material_index for p in obj.data.polygons})
            if len(used_indices) > 1:
                bpy.ops.object.select_all(action="DESELECT")
                obj.select_set(True)
                bpy.context.view_layer.objects.active = obj
                bpy.ops.object.mode_set(mode="EDIT")
                bpy.ops.mesh.select_all(action="SELECT")
                bpy.ops.mesh.separate(type="MATERIAL")
                bpy.ops.object.mode_set(mode="OBJECT")

        mesh_objs: list[Any] = []
        for obj in list(root_coll.objects):
            if obj.type != "MESH" or not len(obj.data.polygons):
                continue
            used = sorted({p.material_index for p in obj.data.polygons})
            mat = obj.data.materials[used[0]]
            mkey = re.sub(r"\.\d+$", "", mat.name)
            obj.data.materials.clear()
            obj.data.materials.append(mat)
            for p in obj.data.polygons:
                p.material_index = 0
                p.use_smooth = True
            obj["material_key"] = mkey
            obj.name = f"{obj.get('source_node', 'mesh')} | {mkey}"
            mesh_objs.append(obj)

        for col in list(bpy.data.collections):
            if col.name == "glTF_not_exported" or col.name.startswith("glTF_not_exported."):
                for ob in list(col.objects):
                    if ob.users == 1:
                        bpy.data.objects.remove(ob, do_unlink=True)
                bpy.data.collections.remove(col)
            elif len(col.all_objects) == 0 and col != root_coll:
                bpy.data.collections.remove(col)

        bpy.context.view_layer.update()
        return root_coll, main_nodes, mesh_objs

    def build_unified_skeleton(
        main_nodes: dict[str, Any],
        cga_lookup: dict[str, dict[str, Any]],
        recoil_clips: list[dict[str, Any]],
        door_clips: list[dict[str, Any]],
        mat_specs: dict[str, dict[str, Any]],
    ) -> Any:
        # Collect anchor world transforms from live imported main nodes + fallback cga_lookup.
        anchors: dict[str, dict[str, Any]] = {}
        for n, obj in main_nodes.items():
            try:
                obj_name = obj.name
            except ReferenceError:
                continue
            if obj_name in bpy.data.objects:
                wm = _orthonormalize_rigid_m(obj.matrix_world)
                anchors[n] = {
                    "position": wm.translation.copy(),
                    "matrix": wm,
                    "parent": obj.parent.get("source_node") if obj.parent else None,
                }
        for n, info in cga_lookup.items():
            if n not in anchors:
                wm = _orthonormalize_rigid_m(info["world_matrix"])
                anchors[n] = {
                    "position": wm.translation.copy(),
                    "matrix": wm,
                    "parent": info.get("parent_name"),
                }

        # Altay CGA gives the two yaw sockets the same hull-space frame. The
        # actual RCWS bearing is inside g_turret, not at the turret basket.
        # Slot 8 contains the complete stand, ammo box and belt on all four
        # finishes. Leave cannonbase02 and cannon02 at their source rest poses.
        station_meshes = set()
        if vehicle_tag == "Altay_Hull01" and {"turret", "turret02", "cannonbase02"} <= anchors.keys():
            station_meshes = {
                ob for ob in bpy.data.objects if ob.type == "MESH"
                and ob.get("part_id") == "altay_turret_altay"
                and ob.get("source_node") == "g_turret"
                and str(ob.get("material_key", "")).endswith("__8__Guns")
            }
            if station_meshes:
                # Centre of the 24-sided bearing in turret-local metres.
                yaw = anchors["turret"]["matrix"] @ Matrix.Translation((-0.0540, -1.49707, 0.96631))
                anchors["turret02"] = dict(position=yaw.translation.copy(), matrix=yaw, parent="turret")

        # A second hull socket at the main bearing can carry a separate
        # elevation chain. Independent yaw there would sweep the gun through
        # the turret. Keep real offset turrets and unused sockets untouched.
        shared_yaw = (
            {"turret", "turret02", "cannonbase02"} <= anchors.keys()
            and anchors["turret"]["parent"] == anchors["turret02"]["parent"] == "hull"
            and anchors["cannonbase02"]["parent"] == "turret02"
            and (anchors["turret"]["position"] - anchors["turret02"]["position"]).length < 0.001
            and any(ob.type == "MESH" and ob.get("attachment") in {"turret02", "cannonbase02", "cannon02"}
                    for ob in bpy.data.objects)
        )
        if shared_yaw:
            anchors["turret02"]["parent"] = "turret"

        spec: dict[str, tuple[Vector, str | None, Matrix | None, float]] = {}
        aliases: dict[str, str] = {}
        rename = {
            "hull": "Hull",
            "turret": "Turret",
            "cannonbase": "Gun_Pitch",
            "cannon": "Gun_Recoil",
        }
        main_root_names = {
            str(p.get("part_id", "")).lower()
            for p in manifest.get("geometry_parts", [])
            if str(p.get("category", "")).lower() == "main"
        }

        def add_bone(name: str, pos: Vector, parent: str | None = None, mat: Matrix | None = None, length: float = 0.18) -> None:
            spec[name] = (Vector(pos), parent, mat, length)

        add_bone("Root", Vector((0.0, 0.0, 0.0)), parent=None, length=0.7)

        for n, info in anchors.items():
            if n.startswith("$") or "proxy" in n or n in main_root_names or "--" in n:
                continue
            bn = rename.get(n, f"Mount/{n}")
            aliases[n] = bn
            pn = info["parent"]
            if pn and pn not in main_root_names and "--" not in pn:
                par = rename.get(pn, f"Mount/{pn}")
            else:
                par = "Root"
            pivot_mat = info.get("matrix")
            if pivot_mat is not None and _mat3_max_diff(_rot_only_3x3(pivot_mat), Matrix.Identity(3)) <= 1e-4:
                pivot_mat = None
            add_bone(bn, info["position"], par, mat=pivot_mat)

        fallback_parent = "Hull" if "Hull" in spec else "Root"
        for n in list(spec):
            if n == "Root":
                continue
            pos, par, mat, length = spec[n]
            if par and par not in spec:
                spec[n] = (pos, fallback_parent, mat, length)

        # Wheel suspension & spin bone pairs
        wheel_entries: list[tuple[str, str, Vector]] = []
        for n, info in anchors.items():
            if not re.fullmatch(r"wheel\d+", n):
                continue
            move = f"WheelMove/{n}"
            spin = f"WheelSpin/{n}"
            add_bone(move, info["position"], fallback_parent)
            centre = info["position"].copy()
            hub = _HUB_CENTRES.get(vehicle_tag, {}).get(n)
            if (hub and manifest.get("mode") == "intact"
                    and math.hypot(centre.y - hub[0], centre.z - hub[1]) < 0.0001):
                centre.y, centre.z = hub[2:]
            add_bone(spin, centre, move)
            aliases[n] = spin
            wheel_entries.append((move, spin, info["position"].copy()))

        # Source CHR armatures -> Skin/<stem>_<idx>/<bone>
        old_rigs = [o for o in bpy.data.objects if o.type == "ARMATURE"]
        bone_maps: dict[str, dict[str, str]] = {}
        skin_by_stem: dict[str, dict[str, str]] = {}
        for idx, old in enumerate(old_rigs):
            raw_stem = Path(str(old.get("source_asset", old.name))).stem
            stem = raw_stem[:18] + f"_{idx:02d}"
            bm = {b.name: f"Skin/{stem}/{b.name}" for b in old.data.bones}
            bone_maps[old.name] = bm
            bdict = {b.name.strip().lower(): bm[b.name] for b in old.data.bones}
            skin_by_stem.setdefault(raw_stem.lower(), {}).update(bdict)
            pid = str(old.get("part_id", "")).strip().lower()
            if pid:
                skin_by_stem.setdefault(pid, {}).update(bdict)
            attach = str(old.get("attachment", "hull")).strip().lower()
            default_par = (
                "Turret"
                if "antenna" in stem and "Turret" in spec
                else ("Gun_Pitch" if "cannon" in stem and "Gun_Pitch" in spec else fallback_parent)
            )
            rootpar = aliases.get(attach, default_par)
            for b in old.data.bones:
                mat = old.matrix_world @ b.matrix_local
                par = bm[b.parent.name] if b.parent else rootpar
                wheel = re.match(r"wheel(\d+)(?:_effector\d*|_root\d*)?_bone$", b.name.lower())
                if wheel:
                    w_num = wheel[1]
                    # The ZBD-100 right suspension CHR numbers its six anchors
                    # 7..12, mirrored from left 1..6. CGA and tread use 8..13.
                    if (vehicle_tag == "ZBD-100_Hull01" and raw_stem.lower() == "suspension_right"
                            and 7 <= int(w_num) <= 12):
                        w_num = str(int(w_num) + 1)
                    w_move = f"WheelMove/wheel{w_num}"
                    w_spin = f"WheelSpin/wheel{w_num}"
                    if w_move not in spec:
                        add_bone(w_move, mat.translation, fallback_parent)
                        add_bone(w_spin, mat.translation, w_move)
                        aliases[f"wheel{w_num}"] = w_spin
                        wheel_entries.append((w_move, w_spin, mat.translation.copy()))
                    par = w_move
                if "cannonbase_cannon_skin" in b.name.lower() and "Gun_Recoil" in spec:
                    par = "Gun_Recoil"
                elif b.name.lower() == "cannonbase_bone" and "Gun_Pitch" in spec:
                    par = "Gun_Pitch"
                add_bone(bm[b.name], mat.translation, par, mat, max(b.length, 0.025))

        # Apply one bounded name map to bones, parents, weights and animation
        # lookup tables. Otherwise Blender silently truncates long CDF cloth
        # names and the later parent/vertex-group lookup uses a nonexistent key.
        name_map = {n: _safe_bone_name(n) for n in spec}
        spec = {name_map[n]: (pos, name_map.get(par, par), mat, length)
                for n, (pos, par, mat, length) in spec.items()}
        aliases = {key: name_map.get(value, value) for key, value in aliases.items()}
        for mapping in [*bone_maps.values(), *skin_by_stem.values()]:
            for key, value in mapping.items():
                mapping[key] = name_map.get(value, value)
        wheel_entries = [(name_map.get(move, move), name_map.get(spin, spin), pos)
                         for move, spin, pos in wheel_entries]

        # Bake world transforms into mesh data while preserving vertex groups
        deps = bpy.context.evaluated_depsgraph_get()
        meshes = [o for o in bpy.data.objects if o.type == "MESH"]
        prepared: list[tuple[Any, Any, list[list[tuple[str, float]]] | None, str]] = []
        for obj in meshes:
            arm_mod = next((m for m in obj.modifiers if m.type == "ARMATURE" and m.object), None)
            weights: list[list[tuple[str, float]]] | None = None
            rigid = fallback_parent
            if arm_mod and arm_mod.object.name in bone_maps:
                bm = bone_maps[arm_mod.object.name]
                groups = {g.index: bm[g.name] for g in obj.vertex_groups if g.name in bm}
                weights = [
                    [(groups[g.group], g.weight) for g in v.groups if g.group in groups]
                    for v in obj.data.vertices
                ]
            else:
                chain: list[str] = []
                p = obj
                while p:
                    chain.append(str(p.get("source_node", "")))
                    p = p.parent
                rigid = next(
                    (aliases[n] for n in chain if n in aliases),
                    aliases.get(str(obj.get("attachment", "hull")).lower(), fallback_parent),
                )
                if obj in station_meshes:
                    rigid = aliases["turret02"]
                elif (vehicle_tag == "KF51-Panther_Hull01"
                      and obj.get("part_id") == "kf51-panther_cannon02"
                      and obj.get("source_node") == "g_cannon02"
                      and anchors.get("missile01", {}).get("parent") == "cannon02"
                      and "missile01" in aliases):
                    # The four tubes already include the 25-degree elevation
                    # in CGF space. Bind the world mesh to the folding pivot
                    # without applying its rest transform a second time.
                    rigid = aliases["missile01"]
            ev = obj.evaluated_get(deps)
            me = bpy.data.meshes.new_from_object(ev, preserve_all_data_layers=True, depsgraph=deps)
            me.transform(ev.matrix_world)
            # Gepard's two disconnected bellows share one CHR recoil group.
            # Keep its blend weights and fixed base, but use the right KDA's
            # independent controller on the positive-X island.
            if (vehicle_tag == "Gepard_Hull01" and obj.get("part_id") == "cannon_skinned"
                    and weights and aliases.get("cannon03") in spec
                    and len(me.vertices) == len(weights)
                    and all(abs(v.co.x) > 0.7 for v in me.vertices)):
                for v in me.vertices:
                    if v.co.x > 0:
                        weights[v.index] = [
                            (aliases["cannon03"] if n.endswith("/cannonbase_cannon_skin_bone") else n, w)
                            for n, w in weights[v.index]
                        ]
            prepared.append((obj, me, weights, rigid))

        for obj, me, _weights, _rigid in prepared:
            obj.parent = None
            obj.matrix_parent_inverse = Matrix.Identity(4)
            obj.matrix_world = Matrix.Identity(4)
            obj.modifiers.clear()
            obj.constraints.clear()
            obj.animation_data_clear()
            obj.data = me
            obj.vertex_groups.clear()

        for obj in list(bpy.data.objects):
            if obj.type in {"ARMATURE", "EMPTY"}:
                bpy.data.objects.remove(obj, do_unlink=True)

        arm = bpy.data.armatures.new(f"{vehicle_tag} unified source skeleton")
        rig = bpy.data.objects.new(rig_name, arm)
        bpy.context.scene.collection.objects.link(rig)

        bpy.ops.object.select_all(action="DESELECT")
        rig.select_set(True)
        bpy.context.view_layer.objects.active = rig
        bpy.ops.object.mode_set(mode="EDIT")
        for n, (pos, _par, mat, length) in spec.items():
            eb = arm.edit_bones.new(n)
            eb.head = pos
            eb.tail = pos + Vector((0.0, length, 0.0))
            if mat is not None:
                eb.matrix = mat
                eb.length = length
        for n, (_pos, par, _mat, _length) in spec.items():
            if par and par in arm.edit_bones:
                arm.edit_bones[n].parent = arm.edit_bones[par]
        bpy.ops.object.mode_set(mode="OBJECT")

        for obj, me, weights, rigid in prepared:
            if weights is not None:
                vg: dict[str, Any] = {}
                for v_idx, ws in enumerate(weights):
                    for bname, w in ws:
                        if bname not in vg:
                            vg[bname] = obj.vertex_groups.new(name=bname)
                        vg[bname].add([v_idx], w, "REPLACE")
            else:
                g = obj.vertex_groups.new(name=rigid)
                if len(me.vertices):
                    g.add(list(range(len(me.vertices))), 1.0, "REPLACE")
                obj["rigid_bone"] = rigid
            mod = obj.modifiers.new("Unified source skin", "ARMATURE")
            mod.object = rig

        rig.show_in_front = True
        rig.hide_render = True
        arm.display_type = "STICK"
        if hasattr(arm, "collections"):
            for col in list(arm.collections):
                arm.collections.remove(col)
        for b in arm.bones:
            b.hide = False
            b.hide_select = False
        for pb in rig.pose.bones:
            pb.rotation_mode = "XYZ"

        has_uv_scroll = electra or vagabond or any(bool(s.get("uv_scroll")) for s in mat_specs.values())
        if has_uv_scroll:
            rig["FX_Time"] = 0.0
            try:
                rig.id_properties_ui("FX_Time").update(
                    description="Seconds used by source UV scrolling materials",
                    min=0.0,
                    max=100000.0,
                )
            except Exception:
                pass

        active_bones: set[str] = set()
        has_primary_turret_mesh = False
        for obj, me, weights, rigid in prepared:
            if not len(me.vertices):
                continue
            att_low = str(obj.get("attachment") or "").strip().lower()
            cat_low = str(obj.get("part_category") or "").strip().lower()
            pid_low = str(obj.get("part_id") or "").strip().lower()
            snode_low = str(obj.get("source_node") or "").strip().lower()
            if (
                rigid == "Turret"
                or att_low == "turret"
                or (cat_low == "turret" and "turret02" not in pid_low and "turret03" not in pid_low)
                or (snode_low == "turret" and cat_low == "main")
            ):
                has_primary_turret_mesh = True
            # A disabled CDF option or hidden LOD must not enable a synthetic
            # gun preview on an otherwise empty socket.
            if obj.hide_render:
                continue
            if weights is not None:
                for ws in weights:
                    for bname, _w in ws:
                        if _w > 0.0:
                            active_bones.add(bname)
            elif rigid:
                active_bones.add(rigid)
        for bname in list(active_bones):
            cur_b = bname
            seen_anc: set[str] = set()
            while cur_b in spec and cur_b not in seen_anc:
                seen_anc.add(cur_b)
                active_bones.add(cur_b)
                cur_b = spec[cur_b][1] or ""

        geom_parts_meta = manifest.get("geometry_parts") or []
        has_tread_part = any(
            "tread" in str(p.get("part_id") or "").lower()
            or "tread" in str(p.get("source_path") or "").lower()
            or "track" in str(p.get("category") or "").lower()
            for p in geom_parts_meta
        )
        is_wheeled = (
            str(manifest.get("movement_type") or "").strip().lower() == "wheels"
            or vehicle_tag in _WHEELED_VEHICLE_TAGS
            or (len(wheel_entries) >= 4 and not has_tread_part and vehicle_tag != "M-51_Hull01")
        )
        is_hydropneumatic = (
            str(manifest.get("active_ability") or "").strip().lower() == "suspension"
            or vehicle_tag in _HYDROPNEUMATIC_VEHICLE_TAGS
        )

        if shared_yaw:
            # Still keep the socket for skin/ANM lookup, but no duplicate
            # +/-45 preview. All its children receive the main yaw once.
            follower = aliases["turret02"]
            rig.pose.bones[follower].lock_rotation = (True, True, True)
            active_bones.discard(follower)
            has_primary_turret_mesh = True
        if add_nla:
            _attach_nla_clips(
                rig,
                recoil_clips,
                door_clips,
                skin_by_stem,
                aliases,
                has_uv_scroll,
                active_bones=active_bones,
                has_primary_turret_mesh=has_primary_turret_mesh,
                wheel_entries=wheel_entries,
                is_wheeled=is_wheeled,
                is_hydropneumatic=is_hydropneumatic,
            )

        # Embed generic Freeze_Pose.py script into the .blend file.
        freeze_code = _freeze_code(rig_name)
        txt = bpy.data.texts.get("Freeze_Pose.py") or bpy.data.texts.new("Freeze_Pose.py")
        txt.clear()
        txt.write(freeze_code)

        rig["source_notes"] = (
            "Unified CGA anchors and CHR rest bones/weights; no object parenting; "
            "hide safe, delete at rest safe; posed deletion requires Freeze_Pose.py."
        )
        return rig

    def _action_fcurves(action: Any) -> list[Any]:
        if hasattr(action, "layers"):
            out: list[Any] = []
            for layer in action.layers:
                for strip in layer.strips:
                    for bag in strip.channelbags:
                        out.extend(bag.fcurves)
            return out
        return list(getattr(action, "fcurves", []))

    _NON_RECOIL_ANM_TOKENS = (
        "_aps", "camera-rise", "camerarise", "atgm_reload", "atgm-reload", "atgm-fire", "atgm_fire",
        "reload", "turret_down", "turret_left_down", "turret_right_down", "turret_both",
        "turret_left_up", "turret_right_up", "launcher_down", "headlight", "_rcm",
    )

    def _is_non_recoil_anm(clip: dict[str, Any]) -> bool:
        if str(clip.get("clip_category") or clip.get("source_kind") or "").lower() == "special":
            return True
        src = str(clip.get("source_anm") or clip.get("source_path") or clip.get("clip_name") or "").lower()
        return any(tok in src for tok in _NON_RECOIL_ANM_TOKENS)

    def _classify_special_anm_kind(path_or_name: str) -> str:
        low = str(path_or_name or "").lower()
        if any(k in low for k in ("turret_down", "turret_left_down", "turret_right_down", "turret_both", "turret_left_up", "turret_right_up")):
            return "turret_fold"
        if "atgm_reload" in low or "atgm-reload" in low or "reload" in low:
            return "atgm_reload"
        if "atgm-fire" in low or "atgm_fire" in low:
            return "atgm_fire"
        if "launcher_down" in low:
            return "launcher_deploy"
        if "camera-rise" in low or "camerarise" in low:
            return "camera_rise"
        if "headlight" in low:
            return "headlight"
        if "_aps" in low:
            return "aps"
        if "_rcm" in low:
            return "rcm"
        return "special"

    def _parse_special_anm_file(anm_path: Path) -> dict[str, Any] | None:
        import struct
        try:
            data = anm_path.read_bytes()
        except OSError:
            return None
        if len(data) < 20 or data[:6] != b"CryTek":
            return None
        file_ver = struct.unpack_from("<I", data, 12)[0]
        table_off = struct.unpack_from("<I", data, 16)[0]
        if table_off + 4 > len(data):
            return None
        count = struct.unpack_from("<I", data, table_off)[0]
        chunks: list[tuple[int, int, int, int, int]] = []
        for i in range(count):
            off = table_off + 4 + i * 20
            if off + 20 > len(data):
                break
            chunks.append(struct.unpack_from("<IIIiI", data, off))

        def doff(coff: int) -> int:
            return coff + 16 if file_ver >= 0x745 else coff + 16

        t_chunk = next((c for c in chunks if c[0] == 0xCCCC000E), None)
        if t_chunk is None:
            return None
        t_off = doff(t_chunk[2])
        t_ver = t_chunk[1]
        if t_ver == 0x918 and t_off + 48 <= len(data):
            secs_per_tick, ticks_per_frame, _rname, start_f, end_f, _ = struct.unpack_from("<fi32siii", data, t_off)
        elif t_ver == 0x919 and t_off + 12 <= len(data):
            _, tps, _ = struct.unpack_from("<ifi", data, t_off)
            secs_per_tick = (1.0 / tps) if tps > 0 else (1.0 / 4800.0)
            ticks_per_frame, start_f, end_f = 1, 0, 0
        else:
            return None
        if secs_per_tick <= 0 or ticks_per_frame <= 0:
            return None
        fps = max(1.0, 1.0 / (secs_per_tick * ticks_per_frame))

        ctrl_by_id = {c[3]: c for c in chunks if c[0] == 0xCCCC000D}
        tracks: list[dict[str, Any]] = []
        from mathutils import Quaternion

        def read_pos_ctrl(cid: int) -> dict[float, list[float]]:
            c = ctrl_by_id.get(cid)
            if c is None:
                return {}
            _ct, cv, co, _cid, _csz = c
            out: dict[float, list[float]] = {}
            if cv == 0x826:
                cd = doff(co)
                if cd + 16 > len(data):
                    return {}
                kind, kcnt, _fl, _ = struct.unpack_from("<4I", data, cd)
                if kind in (9, 10, 11) and kcnt > 0:
                    raw: list[tuple[float, list[float]]] = []
                    for i in range(kcnt):
                        koff = cd + 16 + 36 * i
                        if koff + 36 > len(data):
                            break
                        tick, px, py, pz, *_ = struct.unpack_from("<i8f", data, koff)
                        raw.append((1.0 + (tick - start_f * ticks_per_frame) / ticks_per_frame, [px * 0.01, py * 0.01, pz * 0.01]))
                    if len(raw) > 1:
                        b0 = raw[0][1]
                        for f_val, p_m in raw:
                            out[f_val] = [round(p_m[j] - b0[j], 6) for j in range(3)]
            elif cv == 0x827 and co + 8 <= len(data):
                kcnt, _ = struct.unpack_from("<II", data, co)
                raw = []
                for i in range(kcnt):
                    koff = co + 8 + 28 * i
                    if koff + 28 > len(data):
                        break
                    tick, px, py, pz, *_ = struct.unpack_from("<i6f", data, koff)
                    raw.append((1.0 + (tick - start_f * ticks_per_frame) / ticks_per_frame, [px * 0.01, py * 0.01, pz * 0.01]))
                if len(raw) > 1:
                    b0 = raw[0][1]
                    for f_val, p_m in raw:
                        out[f_val] = [round(p_m[j] - b0[j], 6) for j in range(3)]
            return out

        def read_rot_ctrl(cid: int) -> dict[float, list[float]]:
            c = ctrl_by_id.get(cid)
            if c is None:
                return {}
            _ct, cv, co, _cid, _csz = c
            out: dict[float, list[float]] = {}
            if cv == 0x826:
                cd = doff(co)
                if cd + 16 > len(data):
                    return {}
                kind, kcnt, _fl, _ = struct.unpack_from("<4I", data, cd)
                if kind == 10 and kcnt > 0:
                    q_acc = Quaternion((1.0, 0.0, 0.0, 0.0))
                    raw_q: list[tuple[float, Quaternion]] = []
                    for i in range(kcnt):
                        koff = cd + 16 + 40 * i
                        if koff + 40 > len(data):
                            break
                        tick, ax, ay, az, ang, *_ = struct.unpack_from("<i9f", data, koff)
                        axis = Vector((ax, ay, az))
                        if axis.length > 1e-8 and abs(ang) > 1e-8:
                            q_step = Quaternion(axis.normalized(), ang)
                            q_acc = (q_acc @ q_step).normalized()
                        raw_q.append((1.0 + (tick - start_f * ticks_per_frame) / ticks_per_frame, q_acc.copy()))
                    if len(raw_q) > 1:
                        q0_inv = raw_q[0][1].inverted()
                        for f_val, q_cur in raw_q:
                            qd = (q0_inv @ q_cur).normalized()
                            out[f_val] = [round(qd.x, 6), round(qd.y, 6), round(qd.z, 6), round(qd.w, 6)]
            elif cv == 0x827 and co + 8 <= len(data):
                kcnt, _ = struct.unpack_from("<II", data, co)
                raw_q = []
                for i in range(kcnt):
                    koff = co + 8 + 28 * i
                    if koff + 28 > len(data):
                        break
                    tick, _px, _py, _pz, rx, ry, rz = struct.unpack_from("<i6f", data, koff)
                    rv = Vector((rx, ry, rz))
                    ang = rv.length
                    q_cur = Quaternion(rv.normalized(), 2.0 * ang) if ang > 1e-8 else Quaternion((1.0, 0.0, 0.0, 0.0))
                    raw_q.append((1.0 + (tick - start_f * ticks_per_frame) / ticks_per_frame, q_cur))
                if len(raw_q) > 1:
                    q0_inv = raw_q[0][1].inverted()
                    for f_val, q_cur in raw_q:
                        qd = (q0_inv @ q_cur).normalized()
                        out[f_val] = [round(qd.x, 6), round(qd.y, 6), round(qd.z, 6), round(qd.w, 6)]
            return out

        def read_scl_ctrl(cid: int) -> dict[float, list[float]]:
            c = ctrl_by_id.get(cid)
            if c is None:
                return {}
            _ct, cv, co, _cid, _csz = c
            out: dict[float, list[float]] = {}
            if cv == 0x826:
                cd = doff(co)
                if cd + 16 > len(data):
                    return {}
                kind, kcnt, _fl, _ = struct.unpack_from("<4I", data, cd)
                stride = 40 if kind == 6 else (36 if kind in (9, 10, 11) else 0)
                if stride and kcnt > 1:
                    for i in range(kcnt):
                        koff = cd + 16 + stride * i
                        if koff + stride > len(data):
                            break
                        tick, sx, sy, sz = struct.unpack_from("<i3f", data, koff)
                        out[1.0 + (tick - start_f * ticks_per_frame) / ticks_per_frame] = [round(sx, 5), round(sy, 5), round(sz, 5)]
            return out

        for ct, cv, co, _cid, _csz in chunks:
            if ct != 0xCCCC000B or cv not in (0x823, 0x824):
                continue
            nd = doff(co)
            if nd + 200 > len(data):
                continue
            name = data[nd : nd + 64].split(b"\x00")[0].decode("utf-8", errors="replace").strip()
            pos_id, rot_id, scl_id = struct.unpack_from("<3i", data, nd + 188)
            p_map = read_pos_ctrl(pos_id) if pos_id >= 0 else {}
            r_map = read_rot_ctrl(rot_id) if rot_id >= 0 else {}
            s_map = read_scl_ctrl(scl_id) if scl_id >= 0 else {}
            frames = sorted({*p_map, *r_map, *s_map})
            if len(frames) < 2:
                continue
            kfs = []
            for f_val in frames:
                kf: dict[str, Any] = {"frame": round(f_val, 3)}
                if f_val in p_map:
                    kf["location_m"] = p_map[f_val]
                if f_val in r_map:
                    kf["rotation_xyzw"] = r_map[f_val]
                if f_val in s_map:
                    kf["scale"] = s_map[f_val]
                kfs.append(kf)
            tracks.append({"bone_name": name, "keyframes": kfs})

        if not tracks:
            return None
        kind = _classify_special_anm_kind(anm_path.stem)
        max_f = max(k["frame"] for t in tracks for k in t["keyframes"])
        return {
            "clip_name": anm_path.stem,
            "source_caf": str(anm_path.name),
            "target_part_id": kind,
            "action_kind": kind,
            "source_kind": "anm",
            "fps": fps,
            "start_frame": 1,
            "end_frame": max(1, int(math.ceil(max_f))),
            "tracks": tracks,
        }

    def _attach_nla_clips(
        rig: Any,
        recoil_clips: list[dict[str, Any]],
        door_clips: list[dict[str, Any]],
        skin_by_stem: dict[str, dict[str, str]],
        aliases: dict[str, str],
        has_uv_scroll: bool,
        *,
        active_bones: set[str],
        has_primary_turret_mesh: bool,
        wheel_entries: list[tuple[str, str, Vector]],
        is_wheeled: bool,
        is_hydropneumatic: bool,
    ) -> None:
        from mathutils import Quaternion
        scene = bpy.context.scene
        scene.render.fps = 30
        scene.render.fps_base = 1.0
        scene.frame_start = 1
        ad = rig.animation_data_create()
        max_end = 61
        used_track_names: set[str] = set()

        def unique_track_name(base: str) -> str:
            if base not in used_track_names:
                used_track_names.add(base)
                return base
            i = 2
            while f"{base}_{i}" in used_track_names:
                i += 1
            out = f"{base}_{i}"
            used_track_names.add(out)
            return out

        def add_clip(
            name: str,
            bone: str | None,
            prop: str,
            axis: int,
            keys: list[tuple[float, float]],
            start_at: int,
            notes: str,
            linear: bool = False,
        ) -> None:
            nonlocal max_end
            tname = unique_track_name(name)
            action = bpy.data.actions.new(tname)
            action.use_fake_user = True
            ad.action = action
            for f, v in keys:
                if bone is not None:
                    pb = rig.pose.bones[bone]
                    getattr(pb, prop)[axis] = v
                    pb.keyframe_insert(data_path=prop, index=axis, frame=f, group=bone)
                else:
                    rig[prop] = float(v)
                    rig.keyframe_insert(data_path=f'["{prop}"]', frame=f, group="Material Animation")
            slot = getattr(ad, "action_slot", None)
            for fc in _action_fcurves(action):
                fc.extrapolation = "CONSTANT"
                for kp in fc.keyframe_points:
                    kp.interpolation = "LINEAR" if linear else "BEZIER"
                    kp.handle_left_type = "AUTO_CLAMPED"
                    kp.handle_right_type = "AUTO_CLAMPED"
            ad.action = None
            if bone is not None:
                getattr(rig.pose.bones[bone], prop)[axis] = 0.0
            else:
                rig[prop] = 0.0
            track = ad.nla_tracks.new()
            track.name = tname
            strip = track.strips.new(tname, start_at, action)
            if slot is not None and hasattr(strip, "action_slot"):
                strip.action_slot = slot
            strip.extrapolation = "NOTHING"
            strip.blend_type = "REPLACE"
            strip.use_auto_blend = False
            strip.blend_in = 0
            strip.blend_out = 0
            strip.select = False
            action["source_notes"] = notes
            max_end = max(max_end, int(math.ceil(strip.frame_end)))

        def add_multi_bone_clip(
            name: str,
            ops: list[tuple[str, str, int, list[tuple[float, float]]]],
            start_at: int,
            notes: str,
            linear: bool = False,
        ) -> None:
            nonlocal max_end
            valid_ops = [op for op in ops if op[0] in rig.pose.bones]
            if not valid_ops:
                return
            tname = unique_track_name(name)
            action = bpy.data.actions.new(tname)
            action.use_fake_user = True
            ad.action = action
            for bone, prop, axis, keys in valid_ops:
                pb = rig.pose.bones[bone]
                for f, v in keys:
                    getattr(pb, prop)[axis] = v
                    pb.keyframe_insert(data_path=prop, index=axis, frame=f, group=bone)
            slot = getattr(ad, "action_slot", None)
            for fc in _action_fcurves(action):
                fc.extrapolation = "CONSTANT"
                for kp in fc.keyframe_points:
                    kp.interpolation = "LINEAR" if linear else "BEZIER"
                    kp.handle_left_type = "AUTO_CLAMPED"
                    kp.handle_right_type = "AUTO_CLAMPED"
            ad.action = None
            for bone, prop, axis, _keys in valid_ops:
                getattr(rig.pose.bones[bone], prop)[axis] = 0.0
            track = ad.nla_tracks.new()
            track.name = tname
            strip = track.strips.new(tname, start_at, action)
            if slot is not None and hasattr(strip, "action_slot"):
                strip.action_slot = slot
            strip.extrapolation = "NOTHING"
            strip.blend_type = "REPLACE"
            strip.use_auto_blend = False
            strip.blend_in = 0
            strip.blend_out = 0
            strip.select = False
            action["source_notes"] = notes
            max_end = max(max_end, int(math.ceil(strip.frame_end)))

        if "Turret" in rig.pose.bones and has_primary_turret_mesh:
            for cname, deg, at in [("Turret_Left_45", 45.0, 1), ("Turret_Right_45", -45.0, 76)]:
                add_clip(
                    cname,
                    "Turret",
                    "rotation_euler",
                    2,
                    [(1, 0.0), (25, math.radians(deg)), (37, math.radians(deg)), (61, 0.0)],
                    at,
                    "Source CGA pivot; user-requested preview angle.",
                )

        if "Gun_Pitch" in rig.pose.bones and "Gun_Pitch" in active_bones:
            for cname, deg, at in [("Gun_Up_5", 5.0, 151), ("Gun_Down_5", -5.0, 226)]:
                add_clip(
                    cname,
                    "Gun_Pitch",
                    "rotation_euler",
                    0,
                    [(1, 0.0), (25, math.radians(deg)), (37, math.radians(deg)), (61, 0.0)],
                    at,
                    "Source CGA pivot; user-requested preview angle.",
                )

        # Secondary turrets / RCWS yaw and pitch pivots
        sec_start = 301
        for bname, label in (
            ("Mount/turret02", "Turret02"),
            ("Mount/turret03", "Turret03"),
            ("Mount/weapon_yaw", "WeaponYaw"),
            ("Mount/camera_yaw", "CameraYaw"),
        ):
            if bname in rig.pose.bones and bname in active_bones:
                for suffix, deg in (("Left_45", 45.0), ("Right_45", -45.0)):
                    add_clip(
                        f"{label}_{suffix}",
                        bname,
                        "rotation_euler",
                        2,
                        [(1, 0.0), (25, math.radians(deg)), (37, math.radians(deg)), (61, 0.0)],
                        sec_start,
                        f"Secondary turret/RCWS yaw pivot ({bname}).",
                    )
                    sec_start += 75

        for bname, label in (
            ("Mount/cannonbase02", "Gun02"),
            ("Mount/cannonbase03", "Gun03"),
            ("Mount/weapon_pitch", "WeaponPitch"),
            ("Mount/camera_pitch", "CameraPitch"),
        ):
            if bname in rig.pose.bones and bname in active_bones:
                pivot = rig.data.bones[bname]
                # A duplicate of the turret origin is a logical socket, not
                # a trunnion. Keep its source fold/reload animation intact.
                if (bname.startswith("Mount/cannonbase") and pivot.parent
                        and pivot.parent.name == "Turret"
                        and (pivot.head_local - pivot.parent.head_local).length < 0.001):
                    continue
                for suffix, deg in (("Up_5", 5.0), ("Down_5", -5.0)):
                    add_clip(
                        f"{label}_{suffix}",
                        bname,
                        "rotation_euler",
                        0,
                        [(1, 0.0), (25, math.radians(deg)), (37, math.radians(deg)), (61, 0.0)],
                        sec_start,
                        f"Secondary gun/RCWS pitch pivot ({bname}).",
                    )
                    sec_start += 75

        # Recoil animations (filter out special non-recoil ANMs; bind primary + secondary cannons)
        true_recoils: list[dict[str, Any]] = []
        extra_special_clips: list[dict[str, Any]] = []
        for clip in recoil_clips:
            if _is_non_recoil_anm(clip):
                extra_special_clips.append(clip)
            else:
                true_recoils.append(clip)

        recoil_start = 301
        selected_recoils = {}
        muzzle_tracks = {}
        for clip in true_recoils:
            raw_keys = list(clip.get("keyframes") or [])
            if not raw_keys:
                continue
            tnode = str(clip.get("target_node") or "cannon").strip().lower()
            bone_name = aliases.get(tnode)
            if bone_name is None or bone_name not in rig.pose.bones:
                m_num = re.match(r"^(?:cannon|gun)(\d+)$", tnode)
                if m_num:
                    cand = aliases.get(f"cannonbase{m_num[1]}")
                    if cand and cand in rig.pose.bones:
                        bone_name = cand
            if bone_name is None or bone_name not in rig.pose.bones:
                if "Gun_Recoil" in rig.pose.bones and tnode in ("cannon", "cannon01", "unknown", ""):
                    bone_name = "Gun_Recoil"
                else:
                    continue
            # A sibling ANM may supply an idle controller before the actual
            # recoil. Preserve source order for ties and for the preview slots.
            moving = any(abs(float((k.get("location_m") or [0, 0, 0])[1])) > 1e-6 for k in raw_keys)
            src = str(clip.get("source_anm") or "").lower()
            if tnode == "cannon02out" and src.endswith("/t-14armata--t-14armatakoschey_autocannon_recoil.anm"):
                muzzle_tracks[src] = (bone_name, raw_keys)
                continue
            rank = (moving, moving and src.endswith(f"_{tnode}_recoil.anm"))
            previous = selected_recoils.get(bone_name)
            if previous is None or rank > previous[0]:
                selected_recoils[bone_name] = (rank, tnode, raw_keys, clip.get("fps"), src)

        for bone_name, (_, tnode, raw_keys, fps, src) in selected_recoils.items():
            base_frame = float(raw_keys[0].get("frame", 0))
            frame_scale = scene.render.fps / max(1.0, float(fps or 30.0))
            rec_keys: list[tuple[float, float]] = []
            for kf in raw_keys:
                f_val = 1.0 + (float(kf.get("frame", 0)) - base_frame) * frame_scale
                loc = kf.get("location_m") or [0.0, 0.0, 0.0]
                rec_keys.append((f_val, float(loc[1])))
            rec_name = "Fire_Recoil" if bone_name == "Gun_Recoil" else f"Fire_Recoil_{tnode}"
            notes = f"Source ANM recoil keyframes ({tnode}); AUTO_CLAMPED Bezier approximates TCB."
            helper, helper_keys = muzzle_tracks.get(src, (None, None))
            if (tnode == "cannon02" and helper and helper_keys == raw_keys
                    and rig.pose.bones[helper].parent == rig.pose.bones[bone_name].parent):
                add_multi_bone_clip(rec_name, [(n, "location", 1, rec_keys) for n in (bone_name, helper)],
                                    recoil_start, notes)
            else:
                add_clip(rec_name, bone_name, "location", 1, rec_keys, recoil_start, notes)
            if src:
                ad.nla_tracks[-1].strips[0].action["source_anm"] = src
            recoil_start = max(recoil_start, max_end + 15)

        if has_uv_scroll and not vanguard:
            add_clip(
                "Material_UV_Flow",
                None,
                "FX_Time",
                0,
                [(1, 0.0), (601, 20.0)],
                1,
                "Continuous UV scroll seconds driven by FX_Time.",
                linear=True,
            )

        # Wheeled vehicle steering + spin NLA
        if is_wheeled and wheel_entries:
            spin_ops = [
                (spin_b, "rotation_euler", 0, [(1, 0.0), (61, -2.0 * math.pi)])
                for _mv, spin_b, _pos in wheel_entries
                if spin_b in rig.pose.bones
            ]
            if spin_ops:
                add_multi_bone_clip(
                    "Wheel_Drive_Spin",
                    spin_ops,
                    max(360, max_end + 15),
                    "Wheeled drive rotation along local X.",
                    linear=True,
                )
            ys = [pos.y for _mv, _sp, pos in wheel_entries]
            span_y = max(ys) - min(ys) if ys else 0.0
            if span_y > 0.2:
                front_thresh = min(ys) + 0.55 * span_y
                front_moves = [mv for mv, _sp, pos in wheel_entries if pos.y >= front_thresh and mv in rig.pose.bones]
                if front_moves:
                    for sname, deg in (("Wheel_Steer_Left_25", 25.0), ("Wheel_Steer_Right_25", -25.0)):
                        steer_ops = [
                            (mv, "rotation_euler", 2, [(1, 0.0), (25, math.radians(deg)), (37, math.radians(deg)), (61, 0.0)])
                            for mv in front_moves
                        ]
                        add_multi_bone_clip(
                            sname,
                            steer_ops,
                            max(360, max_end + 15),
                            "Front-axle wheeled steering.",
                        )

        # Hydropneumatic suspension NLA
        if is_hydropneumatic and "Hull" in rig.pose.bones:
            kneel_ops: list[tuple[str, str, int, list[tuple[float, float]]]] = [
                ("Hull", "location", 2, [(1, 0.0), (25, -0.18), (37, -0.18), (61, 0.0)]),
            ]
            for mv, _sp, _pos in wheel_entries:
                if mv in rig.pose.bones:
                    kneel_ops.append((mv, "location", 2, [(1, 0.0), (25, 0.18), (37, 0.18), (61, 0.0)]))
            add_multi_bone_clip(
                "Suspension_Kneel_Low",
                kneel_ops,
                max(360, max_end + 15),
                "Hydropneumatic suspension kneel (grounded wheels).",
            )
            for sname, deg in (("Suspension_Pitch_Forward", -4.0), ("Suspension_Pitch_Back", 4.0)):
                add_clip(
                    sname,
                    "Hull",
                    "rotation_euler",
                    0,
                    [(1, 0.0), (25, math.radians(deg)), (37, math.radians(deg)), (61, 0.0)],
                    max(360, max_end + 15),
                    "Hydropneumatic suspension hull pitch.",
                )

        # Collect all .chrparams/.caf + special .anm clips from manifest & extracted source_dir
        combined_clips: list[dict[str, Any]] = []
        seen_clip_sigs: set[tuple[str, str, str]] = set()

        def _push_clip(c: dict[str, Any]) -> None:
            sig = (
                str(c.get("source_caf") or c.get("source_anm") or c.get("source_path") or "").lower(),
                str(c.get("clip_name") or "").lower(),
                str(c.get("target_part_id") or "").lower(),
            )
            if sig not in seen_clip_sigs:
                seen_clip_sigs.add(sig)
                combined_clips.append(c)

        for c in door_clips:
            _push_clip(c)
        for c in list(manifest.get("chr_clips") or []):
            _push_clip(c)
        for c in list(manifest.get("special_clips") or []):
            _push_clip(c)
        for c in extra_special_clips:
            src_a = str(c.get("source_anm") or c.get("source_path") or "")
            p_cand = (textures_dir.parent / "source" / src_a) if src_a else None
            if p_cand and p_cand.is_file():
                parsed = _parse_special_anm_file(p_cand)
                if parsed is not None:
                    _push_clip(parsed)
                    continue
            if c.get("keyframes"):
                tnode = str(c.get("target_node") or "anim")
                kind = _classify_special_anm_kind(src_a or c.get("clip_name") or "")
                _push_clip({
                    "clip_name": Path(src_a).stem if src_a else kind,
                    "source_caf": src_a,
                    "target_part_id": kind,
                    "action_kind": kind,
                    "source_kind": "anm",
                    "fps": c.get("fps", 30.0),
                    "start_frame": c.get("start_frame", 1),
                    "end_frame": c.get("end_frame", 1),
                    "tracks": [{"bone_name": tnode, "keyframes": c["keyframes"]}],
                })

        src_root = textures_dir.parent / "source"
        if src_root.is_dir():
            allowed = {str(p).replace("\\", "/").lower() for p in manifest.get("animations", [])}
            known_anm_names = {
                Path(str(c.get("source_caf") or c.get("source_anm") or "")).name.lower()
                for c in combined_clips
                if str(c.get("source_kind") or "").lower() == "anm"
            }
            for anm_f in sorted(src_root.rglob("*.anm")):
                if "animations" in manifest and anm_f.relative_to(src_root).as_posix().lower() not in allowed:
                    continue
                nm_low = anm_f.name.lower()
                if nm_low in known_anm_names or not any(tok in nm_low for tok in _NON_RECOIL_ANM_TOKENS):
                    continue
                parsed = _parse_special_anm_file(anm_f)
                if parsed is not None:
                    _push_clip(parsed)
                    known_anm_names.add(nm_low)

        if combined_clips:
            max_end = _attach_door_nla_clips(
                rig, ad, combined_clips, skin_by_stem, aliases, max_end, unique_track_name
            )

        scene.frame_end = max(
            [scene.frame_end, max_end, *(int(math.ceil(s.frame_end)) for t in ad.nla_tracks for s in t.strips)]
        )
        # Play the independent closing action after the existing demonstration.
        # HOLD_FORWARD leaves the opening pose untouched before this strip starts.
        for track in ad.nla_tracks:
            if track.name == "Wings_Fold":
                for strip in track.strips:
                    duration = strip.frame_end - strip.frame_start
                    strip.frame_start = scene.frame_end + 1
                    strip.frame_end = strip.frame_start + duration
                    strip.extrapolation = "HOLD_FORWARD"
                    scene.frame_end = int(math.ceil(strip.frame_end))
                track.mute = False
        # Keep source-time flowing throughout the mechanical animation timeline.
        # A fixed 601-frame strip otherwise resets FX_Time to zero during wings/clock clips.
        for track in ad.nla_tracks:
            if track.name == "Clock_Tick":
                for strip in track.strips:
                    duration = max(1.0, strip.action_frame_end - strip.action_frame_start)
                    strip.repeat = max(1.0, (scene.frame_end - 1) / duration)
                    strip.frame_end = scene.frame_end
            if track.name != "Material_UV_Flow":
                continue
            for strip in track.strips:
                end = max(601, scene.frame_end)
                for fc in _action_fcurves(strip.action):
                    if fc.data_path == '["FX_Time"]' and len(fc.keyframe_points) == 2:
                        fc.keyframe_points[-1].co = (end, (end - 1) / 30.0)
                        fc.update()
                strip.action_frame_end = end
                strip.frame_end = end
        if any(t.name in ("Wings_Spread", "Nomad_Saws") for t in ad.nla_tracks):
            # Open at the unposed binding frame, preserving the default
            # remove-rig invariant. Source clips begin at frame 1 on playback.
            for pb in rig.pose.bones:
                pb.location = (0, 0, 0)
                pb.rotation_quaternion = (1, 0, 0, 0)
                pb.rotation_euler = (0, 0, 0)
                pb.scale = (1, 1, 1)
            if "FX_Time" in rig:
                rig["FX_Time"] = 0.0
            scene.frame_set(0)
        else:
            scene.frame_set(1)

    def _resolve_door_bone(
        bone_name: str,
        target_part_id: str | None,
        rig: Any,
        skin_by_stem: dict[str, dict[str, str]],
        aliases: dict[str, str],
        *,
        prefer_cga: bool = False,
    ) -> tuple[str | None, bool]:
        blow = bone_name.strip().lower()
        if not blow:
            return None, False
        if prefer_cga:
            alias = aliases.get(blow)
            if alias and alias in rig.pose.bones:
                return alias, False
            mount = f"Mount/{bone_name}"
            if mount in rig.pose.bones:
                return mount, False
        part_low = (target_part_id or "").strip().lower()
        if part_low and part_low in skin_by_stem and blow in skin_by_stem[part_low]:
            b = skin_by_stem[part_low][blow]
            if b in rig.pose.bones:
                return b, True
        # Prefer door/ramp/hatch/radar/aps skin skeletons first, then any skin skeleton
        ordered_stems = sorted(
            skin_by_stem.keys(),
            key=lambda s: (0 if any(k in s for k in ("door", "ramp", "hatch", "gate", "radar", "aps", "aim", "wings", "anped", "deathray")) else 1, s),
        )
        for st in ordered_stems:
            b = skin_by_stem[st].get(blow)
            if b and b in rig.pose.bones:
                return b, True
        alias = aliases.get(blow)
        if alias and alias in rig.pose.bones:
            return alias, False
        mount = f"Mount/{bone_name}"
        if mount in rig.pose.bones:
            return mount, False
        return None, False

    def _semantic_clip_track_name(action_kind: str, clip_name: str, part_key: str, source_caf: str) -> str:
        ak = str(action_kind or "").strip().lower()
        cn = str(clip_name or "").strip().lower()
        pk = str(part_key or "").strip().lower()
        sc = str(source_caf or "").strip().lower()
        blob = f"{ak} {cn} {pk} {sc}"
        is_spin = any(k in cn or k in sc for k in ("rotat", "spin", "accel", "tick", "slow", "fast"))
        if ak == "clock" or "clock" in blob:
            return "Clock_Tick"
        if ak in ("radar", "th4") or any(k in blob for k in ("radar", "th4")):
            return "Radar_Spin" if is_spin else "Radar_Deploy"
        if ak == "saw" or "saw_" in blob or "saw." in blob:
            return "Radar_Spin" if is_spin else "SAW_Action"
        if ak == "aps" or any(k in blob for k in ("_aps", "aps_open", "aps-out", "aps_skinned")):
            return "APS_Action"
        if ak == "aim" or "aim_" in blob:
            return "AIM_Action"
        if ak == "anped" or "anped" in blob:
            return "Anped_Deploy"
        if ak == "wings" or "wings" in blob:
            return "Wings_Deploy"
        if ak == "deathray" or "deathray" in blob:
            return "Deathray_Action"
        if ak == "smokecaps" or "smokecap" in blob:
            return "SmokeCaps_Open"
        if ak in ("cannon", "cannon_skinned") or "cannon_skinned" in blob:
            return "Cannon_Action"
        if "kraken" in blob:
            return "Kraken_Action"
        if ak == "turret_fold" or "turret_down" in blob or "turret_left" in blob or "turret_right" in blob or "turret_both" in blob:
            return "Turret_Fold"
        if ak == "atgm_reload" or "reload" in blob:
            return "ATGM_Reload"
        if ak == "atgm_fire" or "atgm-fire" in blob or "atgm_fire" in blob:
            return "ATGM_Fire"
        if ak == "launcher_deploy" or "launcher_down" in blob:
            return "Launcher_Deploy"
        if ak == "camera_rise" or "camera-rise" in blob or "camerarise" in blob:
            return "Camera_Rise"
        if ak == "headlight" or "headlight" in blob:
            return "Headlight_Activate"
        if ak == "rcm" or "_rcm" in blob:
            return "RCM_Action"
        if ak in ("door", "ramp", "gate", "hatch") or any(k in blob for k in ("door", "ramp", "gate", "hatch")):
            return "Rear_Door_Open"
        clean = re.sub(r"[^A-Za-z0-9]+", "_", clip_name or ak or pk).strip("_")
        return f"{clean}_Action" if clean else "Rear_Door_Open"

    def _attach_door_nla_clips(
        rig: Any,
        ad: Any,
        door_clips: list[dict[str, Any]],
        skin_by_stem: dict[str, dict[str, str]],
        aliases: dict[str, str],
        base_end: int,
        unique_track_name: Any = None,
    ) -> int:
        from mathutils import Quaternion

        grouped: dict[tuple[str, str], list[dict[str, Any]]] = {}
        saws: dict[str, dict[str, Any]] = {}
        rotors: dict[str, dict[str, Any]] = {}
        for c in door_clips:
            part_k = str(c.get("target_part_id") or "door")
            source = str(c.get("source_caf") or "").lower()
            if nomad and Path(source).name in ("saw_rotate.caf", "saw_rotation.caf"):
                if c.get("target_part_id"):
                    saws.setdefault(part_k, c)
                continue
            if vanguard and "_th4_rotation_" in source:
                if c.get("target_part_id"):
                    rotors.setdefault(Path(source).stem.rsplit("_", 1)[-1], c)
                continue
            ak_k = _semantic_clip_track_name(
                str(c.get("action_kind") or ""),
                str(c.get("clip_name") or ""),
                part_k,
                str(c.get("source_caf") or ""),
            )
            # Source wing clips are independent selectable actions, not one
            # synthetic open/hold/close demonstration.
            if ak_k == "Wings_Deploy":
                clip_label = str(c.get("clip_name") or "").lower()
                if "spread" in clip_label:
                    ak_k = "Wings_Spread"
                elif "fold" in clip_label:
                    ak_k = "Wings_Fold"
            grouped.setdefault((part_k, ak_k), []).append(c)

        # Retain both socket-specific bone maps even though the two saws
        # reference the same CAF. Local rotations preserve mirrored mounts.
        if saws:
            first = next(iter(saws.values()))
            tracks = [dict(tr, socket=pid) for pid, c in saws.items() for tr in c["tracks"]]
            grouped[("saws", "Nomad_Saws")] = [dict(first, tracks=tracks)]
        # Speeds are alternatives for the same bones. Only put the default
        # on the NLA stack. Object 490 supplies the same data under three
        # labels, and M48's fast/accel controllers belong to another CHR.
        accepted = []
        for speed in ("slow", "fast", "accel"):
            c = rotors.get(speed)
            if not c or not c.get("tracks"):
                continue
            pid = c["target_part_id"]
            mapping = skin_by_stem.get(pid.lower(), {})
            if any(t["bone_name"].lower() not in mapping for t in c["tracks"]):
                warnings.append(f"Skipped {c['clip_name']}: controller missing on {pid}")
                continue
            if c["tracks"] in accepted:
                continue
            name = "Vanguard_Rotation" if not accepted else "Vanguard_" + speed.capitalize()
            grouped[(pid, name)] = [c]
            accepted.append(c["tracks"])

        timeline_end = max(601, base_end, bpy.context.scene.frame_end)
        # Rotation mode is shared by all actions on a pose bone. Preserve
        # working Euler previews when an ANM also targets the same bone.
        euler_paths = {
            fc.data_path for tr in ad.nla_tracks for st in tr.strips
            for fc in _action_fcurves(st.action) if fc.data_path.endswith(".rotation_euler")
        }
        next_start = max(360, base_end + 15)
        for (part_key, sem_name), clips in grouped.items():
            if sem_name.startswith("Vanguard_"):
                # 100-frame rotor cycle and 75-frame UV cycle meet every
                # 300 frames. Include the gap after the last chassis preview.
                timeline_end = 1 + 300 * math.ceil((max(next_start, timeline_end) - 1) / 300)
            open_clip = next((c for c in clips if "open" in str(c.get("clip_name", "")).lower()), None)
            close_clip = next((c for c in clips if "close" in str(c.get("clip_name", "")).lower()), None)
            if sem_name == "Wings_Deploy":
                open_clip = next((c for c in clips if "spread" in str(c.get("clip_name", "")).lower()), open_clip)
                close_clip = next((c for c in clips if "fold" in str(c.get("clip_name", "")).lower()), close_clip)
            if open_clip is None:
                open_clip = clips[0]
            src_kind = str(open_clip.get("source_kind") or "caf").lower()
            prefer_cga = (src_kind == "anm")
            cn_low = str(open_clip.get("clip_name") or "").lower()
            is_continuous_loop = any(k in cn_low for k in ("rotat", "spin", "tick", "dance", "accel", "slow", "fast"))

            fps_o = max(1.0, float(open_clip.get("fps", 30.0)))
            scale_o = 30.0 / fps_o
            s_o = float(open_clip.get("start_frame", 1))
            e_o = float(open_clip.get("end_frame", s_o))
            open_dur = max(1.0, (e_o - s_o) * scale_o)
            hold_frames = 15.0
            t_close_start = 1.0 + open_dur + hold_frames

            # Collect per-bone CryEngine delta keyframes: bone_name -> [(frame, loc3, rot_xyzw, scale3)]
            bone_seq: dict[str, list[tuple[float, list[float] | None, list[float] | None, list[float] | None]]] = {}
            bone_is_skin: dict[str, bool] = {}

            for tr in open_clip.get("tracks") or []:
                if sem_name == "Nomad_Saws":
                    pb_name = skin_by_stem[tr["socket"].lower()][tr["bone_name"].lower()]
                    is_skin = True
                else:
                    pb_name, is_skin = _resolve_door_bone(
                        str(tr.get("bone_name", "")), part_key, rig, skin_by_stem, aliases, prefer_cga=prefer_cga
                    )
                if pb_name is None:
                    continue
                bone_is_skin[pb_name] = is_skin
                seq = bone_seq.setdefault(pb_name, [])
                for kf in tr.get("keyframes") or []:
                    f_val = 1.0 + (float(kf.get("frame", s_o)) - s_o) * scale_o
                    seq.append((f_val, kf.get("location_m"), kf.get("rotation_xyzw"), kf.get("scale")))

            if close_clip is not None:
                fps_c = max(1.0, float(close_clip.get("fps", 30.0)))
                scale_c = 30.0 / fps_c
                s_c = float(close_clip.get("start_frame", 1))
                for tr in close_clip.get("tracks") or []:
                    pb_name, is_skin = _resolve_door_bone(
                        str(tr.get("bone_name", "")), part_key, rig, skin_by_stem, aliases, prefer_cga=prefer_cga
                    )
                    if pb_name is None:
                        continue
                    bone_is_skin[pb_name] = is_skin
                    seq = bone_seq.setdefault(pb_name, [])
                    for kf in tr.get("keyframes") or []:
                        f_val = t_close_start + (float(kf.get("frame", s_c)) - s_c) * scale_c
                        seq.append((f_val, kf.get("location_m"), kf.get("rotation_xyzw"), kf.get("scale")))
            elif not is_continuous_loop and not prefer_cga and sem_name not in ("Wings_Spread", "Wings_Fold"):
                # Mirror open phase back to rest pose if no separate close.caf exists
                for pb_name, seq in list(bone_seq.items()):
                    orig = list(seq)
                    for f_val, loc, rot, scl in reversed(orig):
                        mirrored_f = t_close_start + ((1.0 + open_dur) - f_val)
                        seq.append((mirrored_f, loc, rot, scl))

            if not bone_seq:
                continue

            track_name = unique_track_name(sem_name) if unique_track_name is not None else sem_name
            action = bpy.data.actions.new(track_name)
            action.use_fake_user = True
            ad.action = action

            for pb_name, seq in bone_seq.items():
                pb = rig.pose.bones[pb_name]
                use_euler = pb.path_from_id("rotation_euler") in euler_paths
                if not use_euler:
                    pb.rotation_mode = "QUATERNION"
                is_skin = bone_is_skin.get(pb_name, True)
                seq.sort(key=lambda item: item[0])

                prev_q: Quaternion | None = None
                prev_euler = None
                for f_val, loc, rot, scl in seq:
                    if loc is not None and len(loc) == 3:
                        lx, ly, lz = float(loc[0]), float(loc[1]), float(loc[2])
                        pb.location = Vector((lx, lz, -ly)) if is_skin else Vector((lx, ly, lz))
                        pb.keyframe_insert(data_path="location", frame=f_val, group=pb_name)
                    if rot is not None and len(rot) == 4:
                        qx, qy, qz, qw = float(rot[0]), float(rot[1]), float(rot[2]), float(rot[3])
                        q = Quaternion((qw, qx, qz, -qy)) if is_skin else Quaternion((qw, qx, qy, qz))
                        q.normalize()
                        if prev_q is not None and prev_q.dot(q) < 0.0:
                            q = -q
                        prev_q = q
                        if use_euler:
                            prev_euler = q.to_euler("XYZ", prev_euler) if prev_euler is not None else q.to_euler("XYZ")
                            pb.rotation_euler = prev_euler
                            pb.keyframe_insert(data_path="rotation_euler", frame=f_val, group=pb_name)
                        else:
                            pb.rotation_quaternion = q
                            pb.keyframe_insert(data_path="rotation_quaternion", frame=f_val, group=pb_name)
                    if scl is not None and len(scl) == 3:
                        pb.scale = Vector((float(scl[0]), float(scl[1]), float(scl[2])))
                        pb.keyframe_insert(data_path="scale", frame=f_val, group=pb_name)

            skin_motion = sem_name == "Nomad_Saws" or sem_name.startswith("Vanguard_")
            if skin_motion:
                action["source_caf"] = open_clip["source_caf"]
                action["source_notes"] = "Synchronized local CAF rotation at original speed."
            if sem_name.startswith("Vanguard_") and "FX_Time" in rig:
                # Cycle only the rotor channels. Resetting the UV clock at a
                # rotor boundary would jump the light texture every 100 frames.
                for fc in _action_fcurves(action):
                    if len(fc.keyframe_points) > 1:
                        fc.modifiers.new("CYCLES")
                for f in (1, timeline_end):
                    rig["FX_Time"] = (f - 1) / 30.0
                    rig.keyframe_insert(data_path='["FX_Time"]', frame=f, group="Material Animation")
                rig["FX_Time"] = 0.0
            slot = getattr(ad, "action_slot", None)
            for fc in _action_fcurves(action):
                fc.extrapolation = "CONSTANT"
                for kp in fc.keyframe_points:
                    kp.interpolation = "LINEAR"
            ad.action = None

            for pb_name in bone_seq:
                pb = rig.pose.bones[pb_name]
                pb.location = Vector((0.0, 0.0, 0.0))
                if pb.rotation_mode == "XYZ":
                    pb.rotation_euler = (0.0, 0.0, 0.0)
                pb.rotation_quaternion = Quaternion((1.0, 0.0, 0.0, 0.0))
                pb.scale = Vector((1.0, 1.0, 1.0))

            if sem_name in ("Vanguard_Fast", "Vanguard_Accel"):
                continue
            nla_tr = ad.nla_tracks.new()
            nla_tr.name = track_name
            starts_at_one = skin_motion or sem_name in ("Wings_Spread", "Wings_Fold", "Clock_Tick")
            strip = nla_tr.strips.new(track_name, 1 if starts_at_one else next_start, action)
            if slot is not None and hasattr(strip, "action_slot"):
                strip.action_slot = slot
            strip.extrapolation = "NOTHING"
            strip.blend_type = "REPLACE"
            strip.use_auto_blend = False
            strip.blend_in = 0
            strip.blend_out = 0
            strip.select = False
            if sem_name in ("Wings_Spread", "Wings_Fold"):
                strip.extrapolation = "HOLD_FORWARD"
                nla_tr.mute = sem_name == "Wings_Fold"
            elif sem_name == "Nomad_Saws" and Path(action["source_caf"]).name == "saw_rotation.caf":
                # M1A2 ends 103 degrees from its first key. Never snap it
                # back to frame one by blindly repeating the strip.
                strip.extrapolation = "HOLD_FORWARD"
            elif sem_name == "Clock_Tick" or skin_motion:
                duration = max(1.0, strip.action_frame_end - strip.action_frame_start)
                strip.repeat = max(1.0, (timeline_end - 1) / duration)
                strip.frame_end = timeline_end
            if not skin_motion:
                action["source_notes"] = f"Source {src_kind.upper()} animation ({part_key} / {sem_name}); source speed preserved."
            if not starts_at_one:
                next_start = int(math.ceil(strip.frame_end)) + 15
        return max(next_start, timeline_end)

    def freeze_static_wreck() -> None:
        deps = bpy.context.evaluated_depsgraph_get()
        for obj in list(bpy.data.objects):
            if obj.type != "MESH":
                continue
            ev = obj.evaluated_get(deps)
            me = bpy.data.meshes.new_from_object(ev, preserve_all_data_layers=True, depsgraph=deps)
            me.transform(ev.matrix_world)
            obj.parent = None
            obj.matrix_parent_inverse = Matrix.Identity(4)
            obj.matrix_world = Matrix.Identity(4)
            obj.modifiers.clear()
            obj.constraints.clear()
            obj.animation_data_clear()
            obj.data = me
            obj.vertex_groups.clear()
        for obj in list(bpy.data.objects):
            if obj.type in {"ARMATURE", "EMPTY"}:
                bpy.data.objects.remove(obj, do_unlink=True)

    def load_image(path_str: str | None, colorspace: str) -> Any | None:
        if not path_str:
            return None
        p = Path(path_str)
        if not p.is_file():
            warnings.append(f"Texture file missing: {p}")
            return None
        img = bpy.data.images.load(str(p), check_existing=True)
        try:
            img.colorspace_settings.name = colorspace
        except Exception:
            img.colorspace_settings.name = "Non-Color"
        return img

    def setup_enforcer_bloom(nt, color, strength) -> None:
        """Isolate the moving APS light cores. The glass and studio stay out of the bloom source."""
        scene = bpy.context.scene
        layer = bpy.context.view_layer
        name = "Enforcer Beacons"
        # In Cycles a strongly tinted transparent hit can consume the first
        # data pass. Let the opaque APS core behind the cover write its AOV.
        layer.pass_alpha_threshold = 1.0
        aov = layer.aovs.add()
        aov.name = name
        aov.type = "COLOR"
        layer.update_render_passes()
        radiance = nt.nodes.new("ShaderNodeVectorMath")
        radiance.operation = "SCALE"
        radiance.label = "APS RGB × Alpha × GlowAmount"
        radiance.location = (-30, -1970)
        nt.links.new(color, radiance.inputs[0])
        nt.links.new(strength, radiance.inputs["Scale"])
        output = nt.nodes.new("ShaderNodeOutputAOV")
        output.aov_name = name
        output.location = (190, -1970)
        nt.links.new(radiance.outputs[0], output.inputs["Color"])

        tree = bpy.data.node_groups.new("Enforcer | GAR_BASE bloom", "CompositorNodeTree")
        tree.interface.new_socket(name="Image", in_out="OUTPUT", socket_type="NodeSocketColor")
        if hasattr(scene, "compositor_effects"):
            scene.compositor_effects.new(name).node_group = tree
        else:
            scene.compositing_node_group = tree
        scene.render.use_compositing = True

        def node(kind, label, x, y):
            n = tree.nodes.new(kind)
            n.name = n.label = label
            n.location = (x, y)
            n.select = False
            return n

        link = tree.links.new
        source = node("CompositorNodeRLayers", "Visible APS emission", -900, 180)
        source.layer = layer.name
        layer.update_render_passes()
        # GAR_BASE has zero threshold/transition. Approximate the lower-resolution
        # HDR buffers with Gaussian filters. HDRFlaresPS supplies the three weights.
        bands = []
        for i, (radius, weight) in enumerate(((4, 0.5), (8, 0.3), (16, 0.2))):
            y = -190 - i * 350
            blur = node("CompositorNodeBlur", f"Gaussian | {radius} px", -650, y)
            blur.inputs["Size"].default_value = (radius, radius)
            link(source.outputs[name], blur.inputs["Image"])
            scale = node("ShaderNodeVectorMath", f"HDRFlares | {weight}", -410, y)
            scale.operation = "SCALE"
            scale.inputs["Scale"].default_value = weight
            link(blur.outputs[0], scale.inputs[0])
            bands.append(scale.outputs[0])

        total = bands[0]
        for i, band in enumerate(bands[1:]):
            add = node("ShaderNodeVectorMath", f"Combine {i+2} bands", -160 + 200*i, -300 - 130*i)
            add.operation = "ADD"
            link(total, add.inputs[0])
            link(band, add.inputs[1])
            total = add.outputs[0]

        tint = node("ShaderNodeVectorMath", "GAR_BASE | Bloom Color", 250, -300)
        tint.operation = "MULTIPLY"
        tint.inputs[1].default_value = (0.90754706, 0.85125208, 0.76674414)
        link(total, tint.inputs[0])
        amount = node("ShaderNodeVectorMath", "GAR_BASE | Bloom Multiplier", 470, -300)
        amount.operation = "SCALE"
        amount.inputs["Scale"].default_value = 0.80000013
        link(tint.outputs[0], amount.inputs[0])
        # Keep the original combined image and its alpha intact outside the
        # beacons. The game blends the entire HDR scene before tonemapping.
        mix = node("ShaderNodeMix", "r_HDRBloomRatio", 700, 180)
        mix.data_type = "RGBA"
        mix.blend_type = "ADD"
        mix.clamp_result = False
        mix.inputs[0].default_value = 0.15
        link(source.outputs["Image"], mix.inputs[6])
        link(amount.outputs[0], mix.inputs[7])
        final = node("NodeGroupOutput", "Image", 930, 180)
        link(mix.outputs[2], final.inputs["Image"])

    def build_pbr_materials(mat_specs: dict[str, dict[str, Any]], rig: Any) -> dict[str, Any]:
        prefix = "Wreck" if mode == "wreck" else "PBR"
        built: dict[str, Any] = {}

        for key, spec in mat_specs.items():
            mat = bpy.data.materials.new(f"{prefix} | {key}")
            mat.use_nodes = True
            nt = mat.node_tree
            nt.nodes.clear()
            built[key] = mat

            mat["source_material"] = str(spec.get("source_mtl", ""))
            mat["source_shader"] = str(spec.get("shader", ""))
            mat["source_slot"] = int(spec.get("slot_index", 0))
            mat["base_color_ao_layout"] = "Only BaseColor texture + AO texture + Multiply -> Principled Base Color"

            out = nt.nodes.new("ShaderNodeOutputMaterial")
            out.location = (620, 1100)
            bs = nt.nodes.new("ShaderNodeBsdfPrincipled")
            bs.location = (180, 1100)
            bs.width = 280
            nt.links.new(bs.outputs["BSDF"], out.inputs["Surface"])

            tex_map = dict(spec.get("textures") or {})
            cs_map = dict(spec.get("colorspaces") or {})
            scalar = dict(spec.get("scalar_defaults") or {})
            ao_strength = float(spec.get("ao_strength", 0.0))

            def make_tex_node(slot: str, label: str, loc: tuple[float, float], default_cs: str = "Non-Color") -> Any | None:
                p = tex_map.get(slot)
                cs = cs_map.get(slot, default_cs)
                img = load_image(p, cs)
                if img is None:
                    return None
                node = nt.nodes.new("ShaderNodeTexImage")
                node.name = node.label = label
                node.location = loc
                node.width = 240
                node.image = img
                return node

            # Optional UV scroll driver (Type10-style Constant TexMod)
            uv_vec_socket = None
            uv_scroll = spec.get("uv_scroll")
            enforcer_beacon = (
                mode == "intact" and vehicle_tag == "ZUBR-PSP_Hull01"
                and skin_tag == "zubr-psp_ngor_skin_bundle"
                and key == "zubr_spaced_armor_skin_zubr-psp_ngor__4__APS"
                and bool(uv_scroll) and uv_scroll.get("u_type") == 2
            )
            if uv_scroll and rig is not None:
                uv_coord = nt.nodes.new("ShaderNodeTexCoord")
                uv_coord.location = (-1450, -1100)
                uv_add = nt.nodes.new("ShaderNodeVectorMath")
                uv_add.operation = "ADD"
                uv_add.name = uv_add.label = "Source UV Scroll"
                uv_add.location = (-1180, -1100)
                source_uv = uv_coord.outputs["UV"]
                if obsidian and "tile" in uv_scroll:
                    tile = nt.nodes.new("ShaderNodeVectorMath")
                    tile.operation = "MULTIPLY"
                    tile.name = tile.label = "Optics | Source TileU/V"
                    tile.location = (-1410, -1310)
                    tile.inputs[1].default_value = (*uv_scroll["tile"], 1.0)
                    nt.links.new(source_uv, tile.inputs[0])
                    source_uv = tile.outputs[0]
                nt.links.new(source_uv, uv_add.inputs[0])
                for axis, letter in enumerate("uv"):
                    typ = int(uv_scroll.get(f"{letter}_type", 0))
                    if typ == 2:
                        rate = float(uv_scroll.get(f"{letter}_rate", 0.0))
                        amp = float(uv_scroll.get(f"{letter}_amplitude", 1.0))
                        phase = float(uv_scroll.get(f"{letter}_phase", 0.0))
                        if scroll_world is not None:
                            attr = uv_add.inputs[1]
                            if not attr.is_linked:
                                # VIEW_LAYER also resolves World custom properties. Use
                                # one vector per independent source TexMod, including phase.
                                uniform = nt.nodes.new("ShaderNodeAttribute")
                                uniform.location = (-1450, -1580)
                                uniform.attribute_type = "VIEW_LAYER"
                                uniform.attribute_name = f"FX_UV_{len(built)}"
                                uniform.label = "Source UV offset"
                                scroll_world[uniform.attribute_name] = [0., 0., 0.]
                                nt.links.new(uniform.outputs["Vector"], attr)
                            prop = attr.links[0].from_node.attribute_name
                            fc = scroll_world.driver_add(f'["{prop}"]', axis)
                        else:
                            fc = uv_add.inputs[1].driver_add("default_value", axis)
                        drv = fc.driver
                        drv.type = "SCRIPTED"
                        var = drv.variables.new()
                        var.name = "t"
                        var.type = "SINGLE_PROP"
                        var.targets[0].id = rig
                        var.targets[0].data_path = '["FX_Time"]'
                        drv.expression = f"{phase} + t * {rate} * {amp}"
                        if enforcer_beacon or obsidian or (hellbeast and key in {
                            "leclerc_t4_ash_wraith__2__Tubes",
                            "leclerc_spaced_armor_skin_leclerc-termi_s7th__2__Cage",
                        }):
                            # FX_Time is keyed in seconds on the original 30 fps
                            # timeline. Respect fractional frame rates on playback.
                            for prop in ("fps", "fps_base"):
                                fps_var = drv.variables.new()
                                fps_var.name = prop
                                fps_var.type = "SINGLE_PROP"
                                target = fps_var.targets[0]
                                target.id_type = "SCENE"
                                target.id = bpy.context.scene
                                target.data_path = "render." + prop
                            drv.expression = f"{phase} + t * 30.0 * fps_base / fps * {rate} * {amp}"
                uv_vec_socket = uv_add.outputs[0]

            # 1. Base Color (+ AO Multiply per §3.10.1; no PaintMask/Divide/BC&AO group)
            base_node = make_tex_node("base_color", "BaseColor", (-620, 1100), "sRGB")
            ao_node = make_tex_node("ao", "AO", (-620, 620), "Non-Color")
            base_color_socket = None
            if base_node is not None and uv_vec_socket is not None:
                nt.links.new(uv_vec_socket, base_node.inputs["Vector"])

            if base_node is not None and ao_node is not None:
                mix = nt.nodes.new("ShaderNodeMixRGB")
                mix.name = mix.label = "Base Color + AO"
                mix.blend_type = "MULTIPLY"
                mix.use_clamp = False
                mix.inputs[0].default_value = ao_strength
                mix.location = (-260, 1100)
                mix.width = 220
                nt.links.new(base_node.outputs["Color"], mix.inputs[1])
                nt.links.new(ao_node.outputs["Color"], mix.inputs[2])
                nt.links.new(mix.outputs[0], bs.inputs["Base Color"])
                base_color_socket = mix.outputs[0]
            elif base_node is not None:
                nt.links.new(base_node.outputs["Color"], bs.inputs["Base Color"])
                base_color_socket = base_node.outputs["Color"]
            else:
                dif_rgb = scalar.get("diffuse_linear") or [0.5, 0.5, 0.5]
                bs.inputs["Base Color"].default_value = (float(dif_rgb[0]), float(dif_rgb[1]), float(dif_rgb[2]), 1.0)

            # 2. Metallic (top-to-bottom row 2)
            met_node = make_tex_node("metallic", "Metallic", (-260, 200), "Non-Color")
            if met_node is not None:
                nt.links.new(met_node.outputs["Color"], bs.inputs["Metallic"])

            # 3. Roughness (row 3)
            rough_node = make_tex_node("roughness", "Roughness", (-260, -270), "Non-Color")
            if rough_node is not None:
                nt.links.new(rough_node.outputs["Color"], bs.inputs["Roughness"])

            # 4. Alpha (row 4 - always retained even when all-white per §3.6)
            alpha_mode = str(spec.get("alpha_mode") or "OPAQUE")
            alpha_node = make_tex_node("alpha", "Alpha", (-260, -740), "Non-Color")
            if alpha_node is not None and uv_vec_socket is not None and spec.get("shader") in ("Illum", "GeometryBeam"):
                nt.links.new(uv_vec_socket, alpha_node.inputs["Vector"])
            if scalar.get("s7th_additive") and alpha_node is not None:
                # Illum frag_shared_output multiplies the lit surface by
                # vertex RGB. The S7TH lava subsets have R=G=B and A=255.
                # Retain the BaseColor/AO chain and apply the multiplier at
                # composition. The animation affects the mask, not vertex RGB.
                vertex = nt.nodes.new("ShaderNodeVertexColor")
                vertex.name = vertex.label = "CGF Vertex Color"
                vertex.location = (150, -540)
                weight = nt.nodes.new("ShaderNodeMath")
                weight.name = weight.label = "Lava Alpha x Vertex"
                weight.operation = "MULTIPLY"
                weight.location = (480, -400)
                nt.links.new(alpha_node.outputs["Color"], weight.inputs[0])
                nt.links.new(vertex.outputs["Color"], weight.inputs[1])
                side = nt.nodes.new("ShaderNodeNewGeometry")
                side.location = (480, -770)
                mask = nt.nodes.new("ShaderNodeMath")
                mask.name = mask.label = "Lava Front Face"
                mask.operation = "SUBTRACT"
                mask.use_clamp = True
                mask.location = (700, -400)
                nt.links.new(weight.outputs[0], mask.inputs[0])
                nt.links.new(side.outputs["Backfacing"], mask.inputs[1])
                black = nt.nodes.new("ShaderNodeEmission")
                black.inputs["Strength"].default_value = 0.0
                black.location = (700, 760)
                amount = nt.nodes.new("ShaderNodeMixShader")
                amount.name = amount.label = "Lava Contribution"
                amount.location = (920, 860)
                nt.links.new(mask.outputs[0], amount.inputs[0])
                nt.links.new(black.outputs[0], amount.inputs[1])
                nt.links.new(bs.outputs["BSDF"], amount.inputs[2])
                transparent = nt.nodes.new("ShaderNodeBsdfTransparent")
                transparent.location = (920, 1110)
                add = nt.nodes.new("ShaderNodeAddShader")
                add.name = add.label = "Illum Additive"
                add.location = (1160, 1050)
                nt.links.new(transparent.outputs[0], add.inputs[0])
                nt.links.new(amount.outputs[0], add.inputs[1])
                out.location = (1400, 1050)
                nt.links.new(add.outputs[0], out.inputs["Surface"])
                mat.use_transparent_shadow = False
            elif scalar.get("opaque_grid") or scalar.get("opaque_hull"):
                bs.inputs["Alpha"].default_value = 1.0
            elif alpha_node is not None and alpha_mode != "THIN_SHEET":
                nt.links.new(alpha_node.outputs["Color"], bs.inputs["Alpha"])

            # 5. Normal (row 5 - inside Normal | <key> group per §7.1)
            norm_img = load_image(tex_map.get("normal"), cs_map.get("normal", "Non-Color"))
            if norm_img is not None:
                ng_tree = bpy.data.node_groups.new(f"Normal | {key}", "ShaderNodeTree")
                ng_tree.interface.new_socket(name="Normal", in_out="OUTPUT", socket_type="NodeSocketVector")
                ng_out = ng_tree.nodes.new("NodeGroupOutput")
                ng_out.location = (300, 100)
                nm = ng_tree.nodes.new("ShaderNodeNormalMap")
                nm.location = (0, 100)
                if spec.get("shader") == "Glass_Transparent" and "bump_scale" in scalar:
                    nm.inputs["Strength"].default_value = float(scalar["bump_scale"])
                ntex = ng_tree.nodes.new("ShaderNodeTexImage")
                ntex.name = ntex.label = "Normal"
                ntex.location = (-300, 100)
                ntex.width = 240
                ntex.image = norm_img
                ng_tree.links.new(ntex.outputs["Color"], nm.inputs["Color"])
                ng_tree.links.new(nm.outputs["Normal"], ng_out.inputs[0])

                ng_node = nt.nodes.new("ShaderNodeGroup")
                ng_node.node_tree = ng_tree
                ng_node.name = ng_node.label = "Normal"
                ng_node.location = (-260, -1210)
                ng_node.width = 240
                nt.links.new(ng_node.outputs[0], bs.inputs["Normal"])

            # Optional Specular IOR Level
            spec_node = make_tex_node("specular_level", "SpecularLevel", (-620, -270), "Non-Color")
            if spec_node is not None and "Specular IOR Level" in bs.inputs:
                nt.links.new(spec_node.outputs["Color"], bs.inputs["Specular IOR Level"])
            elif tex_map.get("coating_specular") and not tex_map.get("source_reflection"):
                coating = make_tex_node("coating_specular", "CoatingSpecular", (-980, -270), "Non-Color")
                level = nt.nodes.new("ShaderNodeMath")
                level.name = level.label = "Coating IOR Level"
                level.location = (-620, -270)
                level.operation = "MULTIPLY"
                level.inputs[1].default_value = 0.5
                nt.links.new(coating.outputs["Color"], level.inputs[0])
                nt.links.new(level.outputs[0], bs.inputs["Specular IOR Level"])

            # Cry layered lighting keeps diffuse and normalized colored
            # reflection separate. ColoredSpec is NOT Principled metallic.
            refl_node = make_tex_node("source_reflection", "SourceReflection", (-620, -530), "Non-Color")
            if refl_node is not None:
                for link in list(bs.inputs["Metallic"].links): nt.links.remove(link)
                bs.inputs["Metallic"].default_value = 0.0
                bs.inputs["Specular IOR Level"].default_value = 0.0
                group = bpy.data.node_groups.get("Source Layered Reflection")
                if group is None:
                    group = bpy.data.node_groups.new("Source Layered Reflection", "ShaderNodeTree")
                    for name,typ in [("Albedo","NodeSocketColor"),("Parameters","NodeSocketColor"),("Normal","NodeSocketVector"),("Roughness","NodeSocketFloat")]:
                        group.interface.new_socket(name=name,in_out="INPUT",socket_type=typ)
                    group.interface.new_socket(name="Reflection",in_out="OUTPUT",socket_type="NodeSocketShader")
                    gn=group.nodes;gl=group.links;inp=gn.new("NodeGroupInput");gout=gn.new("NodeGroupOutput")
                    def math_node(label,op,a,b=None):
                        n=gn.new("ShaderNodeMath");n.label=label;n.operation=op
                        for i,v in enumerate((a,b)):
                            if v is None:continue
                            if isinstance(v,(float,int)):n.inputs[i].default_value=v
                            else:gl.new(v,n.inputs[i])
                        return n.outputs[0]
                    geom=gn.new("ShaderNodeNewGeometry")
                    dot=gn.new("ShaderNodeVectorMath");dot.operation="DOT_PRODUCT"
                    gl.new(inp.outputs["Normal"],dot.inputs[0]);gl.new(geom.outputs["Incoming"],dot.inputs[1])
                    cosine=math_node("abs N.V","ABSOLUTE",dot.outputs['Value'])
                    cosine=math_node("saturate N.V","MINIMUM",cosine,1)
                    f=math_node("1-N.V","SUBTRACT",1,cosine)
                    f=math_node("Source Fresnel power","POWER",f,5)
                    parameters = inp.outputs["Parameters"]
                    if obsidian:
                        decode = gn.new("ShaderNodeVectorMath")
                        decode.operation = "MULTIPLY"
                        decode.label = "Decode Obsidian reflection"
                        gl.new(parameters, decode.inputs[0])
                        gl.new(parameters, decode.inputs[1])
                        parameters = decode.outputs[0]
                    sep=gn.new("ShaderNodeSeparateColor");gl.new(parameters,sep.inputs[0])
                    scale=math_node("FresnelScale times Fresnel","MULTIPLY",sep.outputs['Green'],f)
                    if obsidian:
                        # ApplyAO also masks downward-facing reflections.
                        axis = gn.new("ShaderNodeSeparateXYZ")
                        gl.new(inp.outputs["Normal"], axis.inputs[0])
                        sky = math_node("Normal.z + 1", "ADD", axis.outputs["Z"], 1)
                        sky = math_node("saturate Normal.z + 1", "MINIMUM", sky, 1)
                        scale = math_node("Obsidian sky mask", "MULTIPLY", scale, sky)
                    magnitude=math_node("Source Fresnel magnitude","ADD",sep.outputs['Red'],scale)
                    whiten=math_node("Source reflection whitening","POWER",f,4)
                    tint=gn.new("ShaderNodeMixRGB");tint.blend_type='MIX';gl.new(whiten,tint.inputs[0]);gl.new(inp.outputs['Albedo'],tint.inputs[1]);tint.inputs[2].default_value=(1,1,1,1)
                    eps=gn.new("ShaderNodeVectorMath");eps.operation='ADD';gl.new(tint.outputs[0],eps.inputs[0]);eps.inputs[1].default_value=(.00005,)*3
                    norm=gn.new("ShaderNodeVectorMath");norm.operation='NORMALIZE';gl.new(eps.outputs[0],norm.inputs[0])
                    scale_vec=gn.new("ShaderNodeVectorMath");scale_vec.operation='SCALE';gl.new(norm.outputs[0],scale_vec.inputs[0]);scale_vec.inputs['Scale'].default_value=math.sqrt(3)
                    mix=gn.new("ShaderNodeMixRGB");gl.new(sep.outputs['Blue'],mix.inputs[0]);mix.inputs[1].default_value=(1,1,1,1);gl.new(scale_vec.outputs[0],mix.inputs[2])
                    energy=gn.new("ShaderNodeVectorMath");energy.operation='SCALE';gl.new(mix.outputs[0],energy.inputs[0]);gl.new(magnitude,energy.inputs['Scale'])
                    glossy=gn.new("ShaderNodeBsdfAnisotropic");gl.new(energy.outputs[0],glossy.inputs['Color']);gl.new(inp.outputs['Normal'],glossy.inputs['Normal']);gl.new(inp.outputs['Roughness'],glossy.inputs['Roughness'])
                    gl.new(glossy.outputs[0],gout.inputs[0])
                    for i,n in enumerate(gn):n.location=((i%5)*235,-(i//5)*220)
                reflection=nt.nodes.new("ShaderNodeGroup");reflection.node_tree=group;reflection.name=reflection.label="Source Reflection";reflection.location=(170,-500)
                nt.links.new(base_color_socket,reflection.inputs['Albedo']);nt.links.new(refl_node.outputs['Color'],reflection.inputs['Parameters'])
                if bs.inputs['Normal'].is_linked:nt.links.new(bs.inputs['Normal'].links[0].from_socket,reflection.inputs['Normal'])
                else:
                    geom=nt.nodes.new('ShaderNodeNewGeometry');nt.links.new(geom.outputs['Normal'],reflection.inputs['Normal'])
                if bs.inputs['Roughness'].is_linked:nt.links.new(bs.inputs['Roughness'].links[0].from_socket,reflection.inputs['Roughness'])
                else:reflection.inputs['Roughness'].default_value=bs.inputs['Roughness'].default_value
                add=nt.nodes.new('ShaderNodeAddShader');add.name='Source diffuse plus reflection';add.location=(590,260)
                nt.links.new(bs.outputs[0],add.inputs[0]);nt.links.new(reflection.outputs[0],add.inputs[1]);nt.links.new(add.outputs[0],out.inputs['Surface'])

            # Glass_Transparent thin-sheet lens composition (Leopard 1 lens method)
            if alpha_mode == "THIN_SHEET":
                bs.inputs["Metallic"].default_value = 0.0
                if "Transmission Weight" in bs.inputs:
                    bs.inputs["Transmission Weight"].default_value = 0.0
                if "ior" in scalar and "IOR" in bs.inputs:
                    bs.inputs["IOR"].default_value = float(scalar["ior"])
                tint = scalar.get("tint_color") or [0.70116949, 0.70829779, 0.62534475]
                cloudiness = float(spec.get("tint_cloudiness") or scalar.get("tint_cloudiness") or 0.05)
                beacon_lens = bool(scalar.get("enforcer_lens"))
                if beacon_lens:
                    cloudiness = float(scalar["tint_cloudiness"])

                transp = nt.nodes.new("ShaderNodeBsdfTransparent")
                transp.name = "Source background tint"
                transp.inputs[0].default_value = (float(tint[0]), float(tint[1]), float(tint[2]), 1.0)
                transp.location = (180, 350)

                mix_s = nt.nodes.new("ShaderNodeMixShader")
                mix_s.name = "Thin lens composition"
                mix_s.inputs[0].default_value = max(0.0 if beacon_lens else 0.01, min(1.0, cloudiness))
                if scalar.get("mapped_tint") and base_color_socket is not None:
                    nt.links.new(base_color_socket, transp.inputs[0])
                if "sheet_opacity" in scalar and base_color_socket is not None:
                    # A coloured sheet filters light from the separate emitter.
                    nt.links.new(base_color_socket, transp.inputs[0])
                    mix_s.inputs[0].default_value = float(scalar["sheet_opacity"])
                mix_s.location = (620, 750)
                out.location = (920, 750)
                nt.links.new(transp.outputs[0], mix_s.inputs[1])
                nt.links.new(bs.outputs[0], mix_s.inputs[2])
                nt.links.new(mix_s.outputs[0], out.inputs["Surface"])

                env_img = load_image(tex_map.get("environment"), cs_map.get("environment", "sRGB"))
                if env_img is not None:
                    coords = nt.nodes.new("ShaderNodeTexCoord")
                    coords.location = (-1250, -1740)
                    env_tex = nt.nodes.new("ShaderNodeTexEnvironment")
                    env_tex.name = "Source Environment"
                    env_tex.image = env_img
                    env_tex.location = (-920, -1740)
                    nt.links.new(coords.outputs["Reflection"], env_tex.inputs["Vector"])
                    if not beacon_lens:
                        nt.links.new(env_tex.outputs["Color"], bs.inputs["Emission Color"])

                    lw = nt.nodes.new("ShaderNodeLayerWeight")
                    lw.inputs["Blend"].default_value = 0.5
                    lw.location = (-1250, -2050)
                    if bs.inputs["Normal"].is_linked:
                        nt.links.new(bs.inputs["Normal"].links[0].from_socket, lw.inputs["Normal"])
                    pwr = nt.nodes.new("ShaderNodeMath")
                    pwr.operation = "POWER"
                    pwr.inputs[1].default_value = 5.0
                    pwr.location = (-1000, -2050)
                    nt.links.new(lw.outputs["Facing"], pwr.inputs[0])
                    ma = nt.nodes.new("ShaderNodeMath")
                    ma.operation = "MULTIPLY_ADD"
                    ma.inputs[1].default_value = float(scalar.get("fresnel_scale", 9.7))
                    ma.inputs[2].default_value = float(scalar.get("sheet_fresnel_bias", scalar.get("fresnel_bias", 0.014)))
                    ma.location = (-760, -2050)
                    nt.links.new(pwr.outputs[0], ma.inputs[0])
                    refl_gain = nt.nodes.new("ShaderNodeMath")
                    refl_gain.operation = "MULTIPLY"
                    refl_gain.inputs[1].default_value = 2.0 if beacon_lens else 1.0 / max(float(scalar.get("sheet_opacity", cloudiness)), 0.01)
                    refl_gain.location = (-500, -2050)
                    nt.links.new(ma.outputs[0], refl_gain.inputs[0])
                    if beacon_lens:
                        # GlassPS adds reflected light after transmitted tint.
                        # Restore the half-level specular texture independently
                        # of the cloudiness mix, which is zero on this cover.
                        reflection = nt.nodes.new("ShaderNodeEmission")
                        reflection.name = "Glass reflection"
                        reflection.location = (240, -1530)
                        env_color = env_tex.outputs["Color"]
                        if spec_node is not None:
                            gloss = nt.nodes.new("ShaderNodeVectorMath")
                            gloss.operation = "MULTIPLY"
                            gloss.location = (-260, -1490)
                            nt.links.new(env_color, gloss.inputs[0])
                            nt.links.new(spec_node.outputs["Color"], gloss.inputs[1])
                            env_color = gloss.outputs[0]
                        nt.links.new(env_color, reflection.inputs["Color"])
                        nt.links.new(refl_gain.outputs[0], reflection.inputs["Strength"])
                        add = nt.nodes.new("ShaderNodeAddShader")
                        add.location = (900, 630)
                        nt.links.new(mix_s.outputs[0], add.inputs[0])
                        nt.links.new(reflection.outputs[0], add.inputs[1])
                        out.location = (1150, 630)
                        nt.links.new(add.outputs[0], out.inputs["Surface"])
                    else:
                        nt.links.new(refl_gain.outputs[0], bs.inputs["Emission Strength"])

                mat.surface_render_method = "BLENDED" if beacon_lens else "DITHERED"
                if hasattr(mat, "use_transparency_overlap"):
                    mat.use_transparency_overlap = False
            else:
                mat.surface_render_method = "BLENDED" if alpha_mode == "BLEND" else "DITHERED"
            if scalar.get("s7th_additive"):
                mat.use_backface_culling = True
            elif scalar.get("enforcer_lens"):
                # Cage is the glass cover here, not a cutout armor mesh.
                mat.use_backface_culling = not spec.get("double_sided", False)
            elif any(tok in str(spec.get("material_name", "")).lower() for tok in _ALPHA_CLIP_DOUBLE_SIDED_KEYS):
                mat.use_backface_culling = False

            # Emission branches
            em_path = tex_map.get("emission")
            em_strength = float(spec.get("emission_strength", 0.0))
            if em_path:
                em_cs = cs_map.get("emission", "sRGB")
                em_node = make_tex_node("emission", "EmissionSource", (-620, -1740), em_cs)
                if em_node is not None:
                    if uv_vec_socket is not None:
                        nt.links.new(uv_vec_socket, em_node.inputs["Vector"])
                    if em_cs == "sRGB":
                        emission_mode = scalar.get("emission_mode", "alpha_glow")
                        if emission_mode in ("material_emissive", "geometry_beam", "vehicle_light"):
                            nt.links.new(em_node.outputs["Color"], bs.inputs["Emission Color"])
                            bs.inputs["Emission Strength"].default_value = em_strength
                            if emission_mode == "geometry_beam":
                                if hasattr(bpy.context.scene, 'cycles'):
                                    bpy.context.scene.cycles.transparent_max_bounces = max(
                                        bpy.context.scene.cycles.transparent_max_bounces, 64)
                                previous_nodes = set(nt.nodes)
                                # BeamPS is an unlit effect, not an opaque PBR
                                # cylinder. Reproduce the source facing/edge
                                # coverage; scene-depth soft intersection and
                                # engine 3D dust noise remain engine-specific.
                                def beam_math(name, op, a=None, b=None):
                                    node = nt.nodes.new("ShaderNodeMath")
                                    node.name = node.label = name
                                    node.operation = op
                                    for i,value in enumerate((a,b)):
                                        if value is None: continue
                                        if isinstance(value,(int,float)): node.inputs[i].default_value=value
                                        else: nt.links.new(value,node.inputs[i])
                                    return node.outputs[0]
                                coords = nt.nodes.new("ShaderNodeTexCoord")
                                sep = nt.nodes.new("ShaderNodeSeparateXYZ")
                                nt.links.new(coords.outputs['UV'],sep.inputs[0])
                                edge = beam_math('Beam UV edge','SUBTRACT',1.0,sep.outputs['X'])
                                edge = beam_math('Beam edge minimum','MAXIMUM',edge,0.0)
                                edge = beam_math('Beam edge maximum','MINIMUM',edge,1.0)
                                # Geometry dot product implements dot(cam,normal)^2.
                                geo = nt.nodes.new('ShaderNodeNewGeometry')
                                dot = nt.nodes.new('ShaderNodeVectorMath');dot.operation='DOT_PRODUCT'
                                nt.links.new(geo.outputs['Normal'],dot.inputs[0]);nt.links.new(geo.outputs['Incoming'],dot.inputs[1])
                                d = beam_math('Beam normal squared','POWER',dot.outputs['Value'],2.0)
                                d = beam_math('Beam view dependency','MULTIPLY',d,float(scalar.get('beam_view_dependency',1)))
                                d = beam_math('Beam facing saturate','MINIMUM',d,1.0)
                                fade = beam_math('Beam vertex alpha','MULTIPLY',edge,d)
                                fade = beam_math('Beam source opacity','MULTIPLY',fade,em_strength*float(scalar.get('opacity',1)))
                                fade = beam_math('Beam alpha squared','POWER',fade,2.0)
                                fade = beam_math('Beam fading exponent','MULTIPLY',fade,-float(scalar.get('beam_fading',1)))
                                fade = beam_math('Beam gaussian','POWER',2.0,fade)
                                fade = beam_math('Beam edge coverage','SUBTRACT',1.0,fade)
                                fade = beam_math('Beam atlas coverage','MULTIPLY',fade,em_node.outputs['Alpha'])
                                fade = beam_math('Beam view energy','MULTIPLY',fade,d)
                                fade = beam_math('Beam source brightness','MULTIPLY',fade,
                                    em_strength*(1.0+float(scalar.get('beam_ambient',0))))
                                noise_size = scalar.get('beam_noise_size')
                                noise_image = load_image(tex_map.get('beam_noise'), 'Non-Color')
                                if noise_image is not None and noise_size and rig is not None:
                                    nw,nh,nd = [int(v) for v in noise_size]
                                    time_node=nt.nodes.new('ShaderNodeValue');time_node.name='Source Noise Time'
                                    drv=time_node.outputs[0].driver_add('default_value').driver
                                    drv.type='SCRIPTED';var=drv.variables.new();var.name='t';var.type='SINGLE_PROP';var.targets[0].id=rig;var.targets[0].data_path='["FX_Time"]';drv.expression='t'
                                    position=nt.nodes.new('ShaderNodeSeparateXYZ');nt.links.new(geo.outputs['Position'],position.inputs[0])
                                    noise_axes=[]
                                    # BeamVS source coefficients: .05/.05/.1 and
                                    # Time*.1/.15/.05 (raw numeric token 0x216=15).
                                    for axis,spatial,speed in zip('XYZ',(.05,.05,.1),(.1,.15,.05)):
                                        v=beam_math('Noise '+axis+' space','MULTIPLY',position.outputs[axis],spatial)
                                        t=beam_math('Noise '+axis+' time','MULTIPLY',time_node.outputs[0],speed)
                                        noise_axes.append(beam_math('Noise '+axis+' coordinate','ADD',v,t))
                                    x=beam_math('Noise X wrap','FRACT',noise_axes[0]);y=beam_math('Noise Y wrap','FRACT',noise_axes[1])
                                    z=beam_math('Noise Z voxel','MULTIPLY',noise_axes[2],nd);z=beam_math('Noise Z center','SUBTRACT',z,.5)
                                    z0=beam_math('Noise Z floor','FLOOR',z);zweight=beam_math('Noise Z fraction','FRACT',z)
                                    z1=beam_math('Noise next slice','ADD',z0,1)
                                    samples=[]
                                    for index,zi in enumerate((z0,z1)):
                                        zi=beam_math('Noise slice wrap','FLOORED_MODULO',zi,nd)
                                        u=beam_math('Noise U texels','MULTIPLY',x,nw);u=beam_math('Noise U padding','ADD',u,1);u=beam_math('Noise U atlas','DIVIDE',u,nw+2)
                                        v=beam_math('Noise V texels','MULTIPLY',y,nh);v=beam_math('Noise V padding','ADD',v,1)
                                        offset=beam_math('Noise slice offset','MULTIPLY',zi,nh+2);v=beam_math('Noise V slice','ADD',v,offset);v=beam_math('Noise V atlas','DIVIDE',v,(nh+2)*nd);v=beam_math('Noise V image axis','SUBTRACT',1,v)
                                        uv=nt.nodes.new('ShaderNodeCombineXYZ');nt.links.new(u,uv.inputs['X']);nt.links.new(v,uv.inputs['Y'])
                                        tex=nt.nodes.new('ShaderNodeTexImage');tex.image=noise_image;tex.name='Source Noise3D slice '+str(index);tex.interpolation='Linear';tex.extension='EXTEND';nt.links.new(uv.outputs[0],tex.inputs['Vector']);samples.append(tex.outputs['Color'])
                                    mix=nt.nodes.new('ShaderNodeMixRGB');nt.links.new(zweight,mix.inputs[0]);nt.links.new(samples[0],mix.inputs[1]);nt.links.new(samples[1],mix.inputs[2])
                                    noise=beam_math('Source noise scale','MULTIPLY',mix.outputs[0],2)
                                    noise=beam_math('Source noise offset','SUBTRACT',noise,.25)
                                    noise=beam_math('Source noise minimum','MAXIMUM',noise,0);noise=beam_math('Source noise maximum','MINIMUM',noise,1)
                                    fade=beam_math('Beam source noise','MULTIPLY',fade,noise)
                                beam = nt.nodes.new('ShaderNodeEmission');beam.name='Source GeometryBeam'
                                nt.links.new(em_node.outputs['Color'],beam.inputs['Color']);nt.links.new(fade,beam.inputs['Strength'])
                                transparent=nt.nodes.new('ShaderNodeBsdfTransparent')
                                add=nt.nodes.new('ShaderNodeAddShader');add.name='Additive Beam'
                                nt.links.new(transparent.outputs[0],add.inputs[0]);nt.links.new(beam.outputs[0],add.inputs[1])
                                nt.links.new(add.outputs[0],out.inputs['Surface'])
                                effect_nodes=[n for n in nt.nodes if n not in previous_nodes]
                                frame=nt.nodes.new('NodeFrame');frame.name=frame.label='Source GeometryBeam'
                                frame.location=(-1450,-2300)
                                for i,n in enumerate(effect_nodes):
                                    n.parent=frame;n.location=((i%4)*260,-(i//4)*210)
                            for node in nt.nodes: node.select=False
                            continue
                        # ALPHAGLOW SourceRGBA: Color -> Emission Color, Alpha * glow -> Emission Strength
                        nt.links.new(em_node.outputs["Color"], bs.inputs["Emission Color"])
                        glow_mul = nt.nodes.new("ShaderNodeMath")
                        glow_mul.operation = "MULTIPLY"
                        glow_mul.label = "Source GlowAmount x Atlas Alpha"
                        glow_mul.inputs[1].default_value = em_strength
                        glow_mul.location = (-260, -1740)
                        nt.links.new(em_node.outputs["Alpha"], glow_mul.inputs[0])
                        nt.links.new(glow_mul.outputs[0], bs.inputs["Emission Strength"])
                        if enforcer_beacon:
                            setup_enforcer_bloom(nt, em_node.outputs["Color"], glow_mul.outputs[0])
                        if alpha_mode == "BLEND":
                            op_mul = nt.nodes.new("ShaderNodeMath")
                            op_mul.operation = "MULTIPLY"
                            op_mul.label = "Alpha x Opacity"
                            op_mul.inputs[1].default_value = float(scalar.get("opacity", 1.0))
                            op_mul.location = (-260, -1980)
                            nt.links.new(em_node.outputs["Alpha"], op_mul.inputs[0])
                            nt.links.new(op_mul.outputs[0], bs.inputs["Alpha"])
                    else:
                        # AT_LayeredPaint adds emissive after ApplyAO. The AO
                        # multiply still belongs on the BSDF's Base Color only.
                        if base_node is not None:
                            nt.links.new(base_node.outputs["Color"], bs.inputs["Emission Color"])
                        em_mul = nt.nodes.new("ShaderNodeMath")
                        em_mul.operation = "MULTIPLY"
                        log_scale = scalar.get("emission_log2_scale")
                        em_mul.inputs[1].default_value = log_scale or em_strength
                        em_mul.location = (-260, -1740)
                        nt.links.new(em_node.outputs["Color"], em_mul.inputs[0])
                        strength_socket = em_mul.outputs[0]
                        if log_scale:
                            # Recover the linear strength from the 16-bit HDR mask.
                            power = nt.nodes.new("ShaderNodeMath")
                            power.operation = "POWER"
                            power.inputs[0].default_value = 2.0
                            power.location = (-80, -1740)
                            nt.links.new(strength_socket, power.inputs[1])
                            subtract = nt.nodes.new("ShaderNodeMath")
                            subtract.operation = "SUBTRACT"
                            subtract.inputs[1].default_value = 1.0
                            subtract.location = (100, -1740)
                            nt.links.new(power.outputs[0], subtract.inputs[0])
                            strength_socket = subtract.outputs[0]
                        nt.links.new(strength_socket, bs.inputs["Emission Strength"])

            for node in nt.nodes:
                node.select = False

        wing_materials: dict[str, Any] = {}
        for obj in bpy.data.objects:
            if obj.type == "MESH" and "material_key" in obj:
                mkey = obj["material_key"]
                if mkey in built:
                    chosen = built[mkey]
                    if (mat_specs[mkey].get("scalar_defaults") or {}).get("enforcer_lens"):
                        # Avoid stochastic shadow coverage from the clear cover
                        # at playback sample counts. Keep the opaque base shadow.
                        obj.visible_shadow = False
                    # Scoped rollout: the user has accepted the body appearance.
                    source = str(obj.get("source_asset") or "").replace("\\", "/").lower()
                    if mode == "intact" and source.endswith("/wings_archangel_skinned.chr"):
                        if mkey not in wing_materials:
                            wing_materials[mkey] = _wing_source_response_material(
                                chosen, mat_specs[mkey].get("scalar_defaults") or {}
                            )
                        chosen = wing_materials[mkey]
                    obj.data.materials.clear()
                    obj.data.materials.append(chosen)

        for mat in list(bpy.data.materials):
            if mat.users == 0:
                bpy.data.materials.remove(mat)

        return built

    def build_armor_scene(armor_data: dict[str, Any]) -> None:
        root_coll = bpy.data.collections.new(f"{vehicle_name} | Armor Layout")
        bpy.context.scene.collection.children.link(root_coll)
        subcolls: dict[str, Any] = {}
        white_mats: dict[str, Any] = {}

        for mspec in armor_data.get("meshes", []):
            verts = mspec.get("vertices") or []
            faces = mspec.get("faces") or []
            if not verts or not faces:
                continue

            name = str(mspec.get("name") or "armor_mesh")
            group_name = str(mspec.get("collection_group") or "01 | Hull")
            src_asset = str(mspec.get("source_asset") or "")
            src_mat = str(mspec.get("source_material") or "Proxy Armor")
            src_surf = str(mspec.get("source_surface_type") or "")
            visible = bool(mspec.get("visible", True))

            mesh = bpy.data.meshes.new(name)
            mesh.from_pydata([tuple(float(x) for x in v) for v in verts], [], [tuple(int(i) for i in f) for f in faces])
            mesh.update()

            obj = bpy.data.objects.new(name, mesh)
            obj["source_asset"] = src_asset
            obj["physics_chunk"] = int(mspec.get("physics_chunk_id", 0))
            obj["source_material"] = src_mat
            obj["source_surface_type"] = src_surf
            obj["thickness_mm"] = str(mspec.get("thickness_mm", "UNVERIFIED"))
            obj["is_collision_proxy"] = bool(mspec.get("is_collision_proxy", False))

            mat_key = f"{Path(src_asset).stem}__{src_mat}" if src_asset else src_mat
            if mat_key not in white_mats:
                wm = bpy.data.materials.new(mat_key)
                wm.use_nodes = True
                bs = wm.node_tree.nodes.get("Principled BSDF")
                if bs is not None:
                    bs.inputs["Base Color"].default_value = (1.0, 1.0, 1.0, 1.0)
                    bs.inputs["Roughness"].default_value = 0.7
                wm.diffuse_color = (1.0, 1.0, 1.0, 1.0)
                wm["color_semantics"] = "White armor-layout display; not a thickness encoding"
                white_mats[mat_key] = wm
            mesh.materials.append(white_mats[mat_key])

            if group_name not in subcolls:
                sc = bpy.data.collections.new(group_name)
                root_coll.children.link(sc)
                subcolls[group_name] = sc
            subcolls[group_name].objects.link(obj)
            obj.hide_set(not visible)
            obj.hide_render = not visible

    def setup_studio_and_view(rig: Any) -> None:
        scene = bpy.context.scene
        trail_demo = hellbeast and rig is not None and "Hellbeast_Tracks" in rig
        visible = [o for o in bpy.data.objects if o.type == "MESH" and not o.hide_render
                   and not ((trail_demo or obsidian or electra) and o.get("source_effect"))]
        if visible:
            pts = [o.matrix_world @ Vector(v) for o in visible for v in o.bound_box]
            lo = Vector((min(p[0] for p in pts), min(p[1] for p in pts), min(p[2] for p in pts)))
            hi = Vector((max(p[0] for p in pts), max(p[1] for p in pts), max(p[2] for p in pts)))
            center = (lo + hi) * 0.5
            span = max((hi - lo).length, 4.0)
        else:
            center = Vector((0.0, 0.0, 1.2))
            span = 8.0

        studio = bpy.data.collections.new("Studio | Camera & Lights")
        scene.collection.children.link(studio)

        def aim(obj: Any, target: Vector) -> None:
            obj.rotation_euler = (target - obj.location).to_track_quat("-Z", "Y").to_euler()

        target = center.copy()
        cam_pos = center + Vector((-span * 1.1, span * 1.35, span * 0.8))
        if trail_demo:
            # Show both tracks on open. Do not derive framing from the
            # unevaluated particle data or change the studio light positions.
            target.y -= 1.1
            cam_pos = target + Vector((-span * 1.12, -span * 1.45, span * .68))
        bpy.ops.object.camera_add(location=cam_pos)
        cam = bpy.context.object
        cam.name = f"Camera | {vehicle_tag}"
        aim(cam, target)
        cam.data.type = "ORTHO"
        cam.data.ortho_scale = span * 1.35
        scene.camera = cam

        for lname, offset, energy, size in [
            ("Key", (-span * 0.5, span * 0.6, span * 1.2), 2000.0, 7.0),
            ("Fill", (span * 0.8, span * 0.3, span * 0.7), 1400.0, 6.0),
            ("Rim", (0.0, -span * 0.9, span * 1.0), 2200.0, 5.0),
        ]:
            bpy.ops.object.light_add(type="AREA", location=center + Vector(offset))
            lobj = bpy.context.object
            lobj.name = lname
            lobj.data.energy = energy
            lobj.data.shape = "DISK"
            lobj.data.size = size
            aim(lobj, center)

        for obj in list(scene.objects):
            if obj.type in {"CAMERA", "LIGHT"} and not ((obsidian or electra) and obj.get("source_effect")):
                for c in list(obj.users_collection):
                    c.objects.unlink(obj)
                studio.objects.link(obj)

        world = scroll_world if scroll_world is not None else bpy.data.worlds.new("Studio World")
        world.color = (0.18, 0.18, 0.18)
        scene.world = world

        for screen in bpy.data.screens:
            for area in screen.areas:
                if area.type == "VIEW_3D":
                    sp = area.spaces.active
                    sp.shading.type = "MATERIAL"
                    if obsidian or electra:
                        # Material preview otherwise omits the mounted lights.
                        sp.shading.use_scene_lights = True
                    sp.overlay.show_extras = False
                    sp.region_3d.view_distance = span * (1.12 if trail_demo else 1.4)
                    sp.region_3d.view_location = target
                    sp.region_3d.view_rotation = (cam_pos - target).to_track_quat("Z", "Y")

        if rig is not None:
            for o in bpy.context.selected_objects:
                o.select_set(False)
            rig.select_set(True)
            bpy.context.view_layer.objects.active = rig
            anim_ws = bpy.data.workspaces.get("Animation")
            if anim_ws and bpy.context.window:
                bpy.context.window.workspace = anim_ws
                for area in bpy.context.window.screen.areas:
                    if area.type == "DOPESHEET_EDITOR":
                        area.type = "NLA_EDITOR"
                        area.spaces.active.dopesheet.show_only_selected = True
        else:
            bpy.ops.object.select_all(action="DESELECT")

        if bpy.context.object and bpy.context.object.mode != "OBJECT":
            bpy.ops.object.mode_set(mode="OBJECT")

    def save_and_validate(rig: Any, mat_specs: dict[str, dict[str, Any]]) -> None:
        for img in list(bpy.data.images):
            if img.users == 0:
                bpy.data.images.remove(img)
            elif pack_textures and img.source == "FILE" and not img.packed_file:
                img.pack()

        if mode == "wreck":
            bpy.context.scene["variant"] = f"{vehicle_tag} damaged geometry & burned materials; static extraction"
            bpy.context.scene["effects"] = "Fire/smoke/explosion particles are not part of this mesh delivery"

        for col in list(bpy.data.collections):
            if col.name == "glTF_not_exported" or col.name.startswith("glTF_not_exported."):
                for ob in list(col.objects):
                    if ob.users == 1:
                        bpy.data.objects.remove(ob, do_unlink=True)
                bpy.data.collections.remove(col)

        bpy.context.preferences.filepaths.save_version = 0
        blend_out_path.parent.mkdir(parents=True, exist_ok=True)
        bpy.ops.wm.save_as_mainfile(filepath=str(blend_out_path))
        if not pack_textures and textures_dir.exists():
            try:
                bpy.ops.file.make_paths_relative()
                bpy.ops.wm.save_as_mainfile(filepath=str(blend_out_path))
            except Exception as exc:
                warnings.append(f"make_paths_relative warning: {exc}")

        # Reopen to verify saved scene integrity cleanly.
        bpy.ops.wm.open_mainfile(filepath=str(blend_out_path))
        mesh_objs = [o for o in bpy.data.objects if o.type == "MESH"]
        vis_meshes = [o for o in mesh_objs if not o.hide_render]
        rig_obj = bpy.data.objects.get(rig_name)
        nla_names = (
            [t.name for t in rig_obj.animation_data.nla_tracks]
            if (rig_obj and rig_obj.animation_data)
            else []
        )

        # Verify §3.10.1 compliance: zero BC&AO groups, PaintMask, or DIVIDE nodes.
        forbidden_nodes: list[str] = []
        if mode in {"intact", "wreck"}:
            for mat in bpy.data.materials:
                if not mat.users or not mat.use_nodes:
                    continue
                for n in mat.node_tree.nodes:
                    if n.type == "GROUP" and n.node_tree and n.node_tree.name.startswith("BC&AO"):
                        forbidden_nodes.append(f"{mat.name}:{n.name}")
                    if n.label in {"PaintMask", "Paint Color", "Source DiffuseMultiplier"}:
                        forbidden_nodes.append(f"{mat.name}:{n.label}")
                    if n.type == "VECT_MATH" and n.operation == "DIVIDE":
                        forbidden_nodes.append(f"{mat.name}:{n.name}")

        unexpected_lods = [
            o.name for o in bpy.data.objects
            if mode != "armor" and "$lod" in str(o.get("source_node", "")).lower()
        ]
        passed = (
            bpy.context.mode == "OBJECT"
            and len(mesh_objs) > 0
            and not unexpected_lods
            and bpy.data.collections.get("Hidden | Replaced & LOD3") is None
            and not forbidden_nodes
            and (mode != "intact" or rig_obj is not None)
        )
        report = {
            "passed": passed,
            "vehicle_tag": vehicle_tag,
            "mode": mode,
            "context_mode": bpy.context.mode,
            "mesh_count": len(mesh_objs),
            "visible_mesh_count": len(vis_meshes),
            "unexpected_lods": unexpected_lods,
            "total_faces": sum(len(o.data.polygons) for o in mesh_objs),
            "material_count": len([m for m in bpy.data.materials if m.users]),
            "rig_name": rig_obj.name if rig_obj else None,
            "bone_count": len(rig_obj.data.bones) if rig_obj else 0,
            "nla_tracks": nla_names,
            "pack_textures": pack_textures,
            "forbidden_nodes": forbidden_nodes,
            "warnings": list(dict.fromkeys(warnings)),
        }
        validation_out_path.parent.mkdir(parents=True, exist_ok=True)
        validation_out_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    # Execute pipeline for requested mode
    clear_and_init_scene()
    # Create after the factory reset and bind UV offsets to the final studio World.
    scroll_world = bpy.data.worlds.new("Studio World") if hellbeast or obsidian else None
    mat_specs = dict(manifest.get("materials") or {})
    rig_obj: Any = None

    if mode == "armor":
        armor_data = manifest.get("armor_data") or {}
        build_armor_scene(armor_data)
    else:
        cga_lookup = build_cga_lookup(list(manifest.get("cga_nodes") or []))
        parts = list(manifest.get("geometry_parts") or [])
        _coll, main_nodes, _meshes = import_geometry_parts(parts, cga_lookup, mat_specs)
        if mode == "intact":
            rig_obj = build_unified_skeleton(
                main_nodes=main_nodes,
                cga_lookup=cga_lookup,
                recoil_clips=list(manifest.get("recoil_clips") or []),
                door_clips=list(manifest.get("door_clips") or []),
                mat_specs=mat_specs,
            )
        else:
            freeze_static_wreck()
        build_pbr_materials(mat_specs, rig_obj)
        if hellbeast and rig_obj and "FX_Time" in rig_obj:
            lava = mat_specs.get("leclerc_t4_ash_wraith__2__Tubes", {})
            if lava.get("uv_scroll") and lava.get("textures", {}).get("fx_fire"):
                _skin_fx(rig_obj, lava["textures"], load_image, warnings, _action_fcurves)
        if obsidian and rig_obj:
            optic = mat_specs.get("ztz-20_skinosidianblade_hull__0__slot_0", {})
            if optic.get("uv_scroll") and "FX_Time" in rig_obj:
                _skin_fx(rig_obj, optic["textures"], load_image, warnings, _action_fcurves, obsidian=True)
            else:
                warnings.append("Obsidian particle clock or optic material unavailable")

    setup_studio_and_view(rig_obj)
    # Electra's uniform attributes are bound to the final studio World.
    if electra and rig_obj and add_nla:
        _skin_fx(rig_obj, manifest["electra"], load_image, warnings, _action_fcurves, electra=True)
    if vagabond and rig_obj and add_nla:
        _skin_fx(rig_obj, manifest["vagabond"], load_image, warnings, _action_fcurves, vagabond=True)
    # Mechanical tracks invalidate every Armature modifier on a rig, even
    # when a mesh is attached to a single stationary bone. Electra's build
    # already configures the same optimization on its own clock.
    if mode == "intact" and rig_obj and add_nla and not electra:
        prefix = "SkinFX" if hellbeast or obsidian or vagabond else "Vehicle"
        _fx_module("electra")._preview_deformation(rig_obj, prefix=prefix)
    save_and_validate(rig_obj, mat_specs)


if __name__ == "__main__":
    if "--" not in sys.argv:
        raise SystemExit("Usage: blender --background --python core/blender_builder.py -- <manifest.json>")
    arg_idx = sys.argv.index("--") + 1
    if arg_idx >= len(sys.argv):
        raise SystemExit("Missing <manifest.json> argument after '--'")
    _blender_main(Path(sys.argv[arg_idx]).resolve())
