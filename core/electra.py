"""ZTQ-15 Electra and Awakening emitters on one NLA clock."""
import json
import math
from pathlib import Path

import bpy
import numpy as np
from mathutils import Matrix


DATA = Path(__file__).resolve().parents[1] / "data"
CLOCK = dict(t="FX_Time", fps="render.fps", fps_base="render.fps_base")
SECONDS = "(floor(t*30000+0.5)*0.001*fps_base/fps)"


def _timeline(rig, curves, profile):
    scene = bpy.context.scene
    track = rig.animation_data.nla_tracks["Material_UV_Flow"]
    strip = track.strips[0]
    # Continuous counter-rotation at -110/+180 degrees/s, scroll .1/.15/.05,
    # and 15-second lifetime banks all return to phase zero after 180 s.
    period = math.lcm(profile["period"], 20, 36)
    end = scene.frame_start + period * profile["fps"]
    fc, = [f for f in curves(strip.action) if f.data_path == '["FX_Time"]']
    fc.keyframe_points[-1].co = (end, period)
    fc.update()
    strip.action_frame_end = end
    strip.frame_end = end
    scene.frame_end = end - 1
    rig["Electra_SpeedRatio"] = 0.0
    rig.id_properties_ui("Electra_SpeedRatio").update(
        min=0., max=1., description="Normalized vehicle speed. Above 0.20 only the smoke emitters stop.")
    if hasattr(scene.eevee, "use_taa_reprojection"):
        scene.eevee.use_taa_reprojection = False


def _animate(base, rig, block, path, values, *, channel=None):
    """Map local source frames to a driver's transfer curve, no actions on particles."""
    dimensions = values.ndim
    for i, v in enumerate(np.atleast_2d(values.T)):
        if np.all(v == v[0]):
            if channel is not None:
                block.path_resolve(path)[channel] = float(v[0])
            elif dimensions == 1:
                setattr(block, path, float(v[0]))
            else:
                getattr(block, path)[i] = v[0]
            continue
        fc = block.driver_add(path, channel if channel is not None else (-1 if dimensions == 1 else i))
        base._drive(fc, rig, f"fmod({SECONDS}*30,{len(v)})", CLOCK)
        for modifier in list(fc.modifiers):
            fc.modifiers.remove(modifier)
        samples = np.r_[v, v[0]]
        change = np.diff(samples) != 0
        ids = np.flatnonzero(np.r_[True, change] | np.r_[change, True])
        points = fc.keyframe_points
        points.add(len(ids)-len(points))
        points.foreach_set("co", np.column_stack((ids, samples[ids])).astype("f").ravel())
        for key in points:
            key.interpolation = "LINEAR"
        fc.update()


def _material(base, rig, row, mtl, images, profile):
    mesh = bool(mtl)
    src = mtl["textures"] if mesh else {}
    slot = src["Diffuse"]["slot"] if mesh else Path(row["texture"]).stem.lower()
    smoke = slot == "simplesmoke_02"
    mat = bpy.data.materials.new("Electra | " + (Path(row["material"]).name or slot))
    mat.use_nodes = True
    mat.surface_render_method = "BLENDED"
    mat.node_tree.nodes.clear()
    g = base._Graph(mat.node_tree)
    uv = g.node("ShaderNodeTexCoord", -1900, 420).outputs["UV"]
    if slot == "kepshreds":
        # The submitted tile is 0..3, counted from the top left. Blender V starts below.
        index = g.node("ShaderNodeAttribute", -2600, 1080, attribute_name="FX_Shape")
        split = g.node("ShaderNodeSeparateXYZ", -2380, 1080)
        g.put(split, 0, index.outputs["Vector"])
        tile = g.op("ROUND", split.outputs["Z"], 0, -2170, 1080)
        cell = g.node("ShaderNodeCombineXYZ", -1750, 1100)
        g.put(cell, "X", g.op("MODULO", tile, 2, -1960, 1230))
        y = g.op("FLOOR", g.op("MULTIPLY", tile, .5, -2130, 850), 0, -1950, 840)
        g.put(cell, "Y", g.op("SUBTRACT", 1, y, -1770, 820))
        # Limit the footprint to the selected texels at each boundary.
        px = 1 / images[slot].size[0]
        uv = g.vec("SCALE", uv, .5-2*px, -1660, 570)
        uv = g.vec("ADD", uv, (px, px, 0), -1440, 740)
        uv = g.vec("ADD", uv, g.vec("SCALE", cell.outputs[0], .5, -1500, 1070), -1210, 850)
    tex = g.node("ShaderNodeTexImage", -1550, 480, image=images[slot],
                 extension="REPEAT" if mesh else "CLIP")
    if slot == "kepshreds":
        tex.location = (-1060, 940)
    g.put(tex, "Vector", uv)
    color = tex.outputs["Color"]
    alpha = tex.outputs["Alpha"]
    if mesh:
        obj = g.node("ShaderNodeObjectInfo", -1160, 60)
        tint = tuple(a*b for a,b in zip(mtl["diffuse"], profile["meshAmbient"]))
        color = g.vec("MULTIPLY", color, tint, -1100, 530)
        color = g.vec("MULTIPLY", color, obj.outputs["Color"], -830, 490)
        alpha = g.op("MULTIPLY", alpha, mtl["opacity"], -850, 190)
        alpha = g.op("MULTIPLY", alpha, obj.outputs["Alpha"], -620, 130)
        if "%VERTCOLORS" in mtl["mask"]:
            vert = g.node("ShaderNodeVertexColor", -800, 740, layer_name="FX_Color")
            color = g.vec("MULTIPLY", color, vert.outputs["Color"], -480, 540)
        if "%GLOSS_AS_ALPHA" in mtl["mask"]:
            # IllumMeshParticle reads gloss.x. Convert V with the inverted CGF UV.
            spec = src["Specular"]
            mod = spec["mod"]
            tile = tuple(float(mod.get("Tile"+a, 1)) for a in "UV")
            # Both sampled garage matrices apply scale to the pan as well as UV.
            # Read the NLA time as an attribute, never animate a shader socket.
            rates = [0., 0., 0.]
            for index, axis in enumerate("UV"):
                p = "TexMod_"+axis+"Oscillator"
                if mod.get(p+"Type") == "2":
                    rate = float(mod[p+"Rate"]) * float(mod.get(p+"Amplitude", 1))
                    rates[index] = rate * tile[index] * (1 if index == 0 else -1)
            seconds = g.node("ShaderNodeAttribute", -2330, -450, attribute_type="VIEW_LAYER",
                             attribute_name="Electra_Time")
            # The two masks share a time origin. Reset after whole texture periods.
            t = g.op("MODULO", seconds.outputs["Fac"], 20., -2110, -400)
            shift = g.vec("SCALE", tuple(rates), t, -1900, -340)
            tiled = g.vec("MULTIPLY", uv, (*tile, 1), -1860, -110)
            mapped = g.vec("ADD", tiled, (0., 1-tile[1], 0.), -1620, -110)
            mapped = g.vec("ADD", mapped, shift, -1390, -110)
            mask = g.node("ShaderNodeTexImage", -1130, -230, image=images[spec["slot"]])
            g.put(mask, "Vector", mapped)
            value = g.node("ShaderNodeSeparateColor", -800, -170, mode="RGB")
            g.put(value, "Color", mask.outputs["Color"])
            alpha = g.op("MULTIPLY", alpha, value.outputs[0], -390, 40)
    else:
        tint = g.node("ShaderNodeAttribute", -1350, 40, attribute_name="FX_Radiance")
        color = g.vec("MULTIPLY", color, tint.outputs["Vector"], -1010, 460)
        geo = g.node("ShaderNodeNewGeometry", -1300, -290)
        w = g.vec("DOT_PRODUCT", geo.outputs["Incoming"], geo.outputs["Normal"], -1030, -70)
        weight = g.op("MULTIPLY", w, w, -830, -70)
        alpha = g.op("MULTIPLY", alpha, weight, -610, 100)
        if smoke:
            shape = g.node("ShaderNodeAttribute", -830, -350, attribute_name="FX_Shape")
            split = g.node("ShaderNodeSeparateXYZ", -600, -260)
            g.put(split, 0, shape.outputs["Vector"])
            alpha = g.op("MULTIPLY", alpha, split.outputs["Z"], -350, 140)
    additive = row["blend"] == 2
    emission = g.node("ShaderNodeEmission", 30, 500)
    g.put(emission, "Color", color)
    power = row["emissive"] * (profile["meshEmissionFactor"] if mesh else 1.)
    if additive:
        power = g.op("MULTIPLY", alpha, power, -160, 240)
    g.put(emission, "Strength", power)
    clear = g.node("ShaderNodeBsdfTransparent", 30, 750)
    mix = g.node("ShaderNodeAddShader" if additive else "ShaderNodeMixShader", 280, 500)
    if not additive:
        g.put(mix, 0, alpha)
    g.put(mix, 0 if additive else 1, clear.outputs[0])
    g.put(mix, 1 if additive else 2, emission.outputs[0])
    out = g.node("ShaderNodeOutputMaterial", 500, 500)
    g.put(out, "Surface", mix.outputs[0])
    return mat

def _source_mesh(source, row, mat):
    name = Path(row["mesh"]).stem
    geo = bpy.data.meshes.new("Electra | " + name)
    pos, uv, rgb, tri = (source[name+"_"+k] for k in ("pos", "uv", "rgb", "tri"))
    geo.from_pydata(pos.tolist(), [], tri.tolist())
    geo.materials.append(mat)
    geo.uv_layers.new().data.foreach_set("uv", uv[tri].ravel())
    if rgb.min() < 255:
        attr = geo.color_attributes.new(name="FX_Color", type="FLOAT_COLOR", domain="POINT")
        attr.data.foreach_set("color", (rgb.astype("f") / 255).ravel())
    return geo


def _railing_wave(base, rig, obj, source, row, mtl):
    """Evaluate the local-space VTM_SINWAVE before particle and bone transforms."""
    wave = mtl.get("wave")
    if not wave or obj.data.shape_keys:
        return
    name = Path(row["mesh"]).stem
    pos = source[name + "_pos"]
    axis = source[name + "_axis"]
    phase = (pos.sum(axis=1, dtype="d") / wave["divider"]) * math.pi
    # sin(spatial + time) needs just two relative keys per shared mesh.
    # Keep time on Material_UV_Flow, including when it is muted or scrubbed.
    obj.shape_key_add(name="Basis", from_mix=False)
    obj.data["Electra_Wave"] = True
    angle = f"({math.pi * wave['frequency']!r}*{SECONDS})"
    for label, weight, func in (("Wave A", np.sin(phase), "cos"),
                                ("Wave B", np.cos(phase), "sin")):
        key = obj.shape_key_add(name=label, from_mix=False)
        key.slider_min = -1.
        coords = pos + axis * (wave["amplitude"] * weight[:, None])
        key.data.foreach_set("co", coords.astype("f").ravel())
        base._drive(key.driver_add("value"), rig, f"{func}({angle})", CLOCK)
    obj.active_shape_key_index = 0


def _planes(label, frames, material):
    geo = bpy.data.meshes.new(label)
    quads = np.arange(frames.shape[1]).reshape(-1, 4)
    geo.from_pydata(frames[0].tolist(), [], quads.tolist())
    geo.materials.append(material)
    uv = np.tile(np.array([[0,0], [1,0], [1,1], [0,1]], dtype="f"), (len(quads), 1))
    geo.uv_layers.new().data.foreach_set("uv", uv.ravel())
    corner = np.zeros((len(uv), 3), dtype="f")
    corner[:, :2] = uv*2-1
    geo.attributes.new("FX_Corner", "FLOAT_VECTOR", "POINT").data.foreach_set("vector", corner.ravel())
    return geo


def _surface_lights(base, rig, lamps):
    """Deferred point-light diffuse term. Native intensity is bounded at the centre."""
    # EEVEE can reuse the compiled shaders when only uniform attributes change.
    # The clock reads scene.render.fps. Keep its outputs on World so no
    # transform or intensity driver depends on its own Scene evaluation.
    world = bpy.context.scene.world
    if world is None:
        world = bpy.context.scene.world = bpy.data.worlds.new("Electra | World")
    world["Electra_Time"] = 0.
    base._drive(world.driver_add('["Electra_Time"]'), rig, SECONDS, CLOCK)
    group = bpy.data.node_groups.new("Electra | Spark illumination", "ShaderNodeTree")
    group.interface.new_socket(name="Radiance", in_out="OUTPUT", socket_type="NodeSocketColor")
    g = base._Graph(group)
    geo = g.node("ShaderNodeNewGeometry", -1740, 200)
    rgb = tuple(v/255 for v in lamps[0][1]["color"])
    terms = []
    for i, (point, row, strength) in enumerate(lamps):
        if tuple(v/255 for v in row["color"]) != rgb:
            raise ValueError("Electra spark light colors disagree")
        y = -450*i
        key = f"Electra_Spark_{i:02d}"
        world[key] = [0., 0., 0., 0.]
        path = f'["{key}"]'
        vector = g.node("ShaderNodeAttribute", -1720, y-240, attribute_type="VIEW_LAYER", attribute_name=key)
        vector.label = point.name
        for j, axis in enumerate("XYZ"):
            drv = world.driver_add(path, j).driver
            drv.type = "AVERAGE"
            var = drv.variables.new()
            var.type = "TRANSFORMS"
            var.targets[0].id = point
            var.targets[0].transform_type = "LOC_" + axis
            var.targets[0].transform_space = "WORLD_SPACE"
        _animate(base, rig, world, path, strength, channel=3)
        delta = g.vec("SUBTRACT", vector.outputs["Vector"], geo.outputs["Position"], -1460, y)
        dist2 = g.vec("DOT_PRODUCT", delta, delta, -1230, y)
        # ShadeLib.GetAttenuation and DeferredShading.GetDeferredLightAttenuation.
        radial = g.op("MULTIPLY", dist2, 1/(row["radius"]**2), -1020, y)
        fall = g.op("SUBTRACT", 1, radial, -815, y)
        fall.node.use_clamp = True
        fall = g.op("MULTIPLY", fall, fall, -605, y)
        direction = g.node("ShaderNodeVectorMath", -1210, y-235, operation="NORMALIZE")
        g.put(direction, 0, delta)
        cosine = g.vec("DOT_PRODUCT", geo.outputs["Normal"], direction.outputs[0], -1000, y-215)
        cosine = g.op("MAXIMUM", cosine, 0, -790, y-220)
        lit = g.op("MULTIPLY", cosine, fall, -360, y)
        terms.append(g.op("MULTIPLY", lit, vector.outputs["Alpha"], -130, y))
    # Pairwise reductions keep the path length small for the material compiler.
    step, spacing = 0, 450
    while len(terms) > 1:
        terms = [g.op("ADD", terms[j], terms[j+1], 100+215*step, -spacing*(j+.5))
                 if j+1 < len(terms) else terms[j] for j in range(0, len(terms), 2)]
        step += 1
        spacing *= 2
    rig["Electra_Lights"] = True
    rig.id_properties_ui("Electra_Lights").update(description="Blue illumination cast onto the vehicle by sparks")
    gate = g.node("ShaderNodeAttribute", 1410, -380, attribute_type="VIEW_LAYER",
                  attribute_name="Electra_Lights")
    world["Electra_Lights"] = 1.
    base._drive(world.driver_add('["Electra_Lights"]'), rig, "enabled", {"enabled": "Electra_Lights"})
    total = g.op("MULTIPLY", terms[0], gate.outputs["Fac"], 1640, -200)
    color = g.vec("SCALE", rgb, total, 1840, -200)
    out = g.node("NodeGroupOutput", 2070, -200)
    g.put(out, "Radiance", color)
    for mat in list(bpy.data.materials):
        if not mat.name.startswith("PBR | ") or not mat.node_tree:
            continue
        tree = mat.node_tree
        for bs in [n for n in tree.nodes if n.type == "BSDF_PRINCIPLED"]:
            # Preserve the existing color graph, lamps, alpha and specular branches.
            if not bs.inputs["Base Color"].links or not bs.outputs[0].links:
                continue
            links = [l.to_socket for l in bs.outputs[0].links]
            sg = base._Graph(tree)
            x, y = bs.location
            node = sg.node("ShaderNodeGroup", x-255, y-720, node_tree=group)
            shaded = sg.vec("MULTIPLY", node.outputs[0], bs.inputs["Base Color"].links[0].from_socket,
                            x+280, y-480)
            em = sg.node("ShaderNodeEmission", x+505, y-430)
            sg.put(em, "Color", shaded)
            add = sg.node("ShaderNodeAddShader", x+745, y-60)
            sg.put(add, 0, bs.outputs[0])
            sg.put(add, 1, em.outputs[0])
            for to_socket in links:
                tree.links.new(add.outputs[0], to_socket)
                to_socket.node.location.x = max(x+955, to_socket.node.location.x)


def _preview_deformation(rig, *, prefix="Electra"):
    """Use rigid transforms for CGA parts. Skip skinning a CHR only at rest."""
    world = bpy.context.scene.world
    if world is None:
        return
    flags = {}

    def moved(name):
        if name in flags:
            return flags[name]
        bone = rig.data.bones[name]
        rest = rig.matrix_world @ bone.matrix_local
        pos, rot, scale = rest.decompose()
        key = f"{prefix}_Deform_{len(flags):02d}"
        world[key] = 1.
        path = f'["{key}"]'
        driver = world.driver_add(path).driver
        channels = ("LOC_X", "LOC_Y", "LOC_Z", "ROT_W", "ROT_X", "ROT_Y", "ROT_Z",
                    "SCALE_X", "SCALE_Y", "SCALE_Z")
        errors = []
        for var, channel, value in zip("abcdefghij", channels, (*pos, *rot, *scale)):
            v = driver.variables.new()
            v.name, v.type = var, 'TRANSFORMS'
            t = v.targets[0]
            t.id, t.bone_target, t.transform_space = rig, name, 'WORLD_SPACE'
            t.transform_type, t.rotation_mode = channel, 'QUATERNION'
            errors.append(f"abs({var}-({value:.9g}))")
        # Account for float noise at rest (metres and unit quaternion components).
        driver.expression = "max(" + ",".join(errors) + ")>0.0000005"
        flags[name] = path
        return path

    for obj in bpy.context.scene.objects:
        if obj.type != 'MESH':
            continue
        mod = next((m for m in obj.modifiers if m.type == 'ARMATURE' and m.object == rig), None)
        if mod is None:
            continue
        name = obj.get("rigid_bone")
        if name and len(obj.vertex_groups) == 1 and obj.vertex_groups[0].name == name:
            # The builder assigned this CGA object one unit-weight group.
            # Keep its group and bind matrix, transform the entire part once.
            target = obj.constraints.new('ARMATURE').targets.new()
            target.target, target.subtarget, target.weight = rig, name, 1.0
            obj.modifiers.remove(mod)
            continue
        groups = [g.name for g in obj.vertex_groups if g.name in rig.data.bones]
        if not groups or len(obj.data.vertices) < 1000:
            continue
        # Always use the original skin modifier in final renders. In the viewport
        # use the undeformed mesh only while every influencing bone is at rest.
        driver = mod.driver_add("show_viewport").driver
        driver.type = 'MAX'
        for bone in groups:
            v = driver.variables.new()
            v.type = 'SINGLE_PROP'
            t = v.targets[0]
            t.id_type, t.id, t.data_path = 'WORLD', world, moved(bone)


def build(base, rig, assets, load_image, warnings, action_curves):
    profile = json.loads((DATA / "electra.json").read_text(encoding="utf8"))
    skin_name = assets.get("skin_name", "Electra")
    images = {s: load_image(path, "Non-Color" if s in ("dustyclouds", "linesforglowmask") else "sRGB")
              for s, path in assets["images"].items()}
    if not all(images.values()):
        warnings.append(f"{skin_name} particle images incomplete")
        return
    _timeline(rig, action_curves, profile)
    _preview_deformation(rig)
    root = bpy.data.collections.new(skin_name + " | SkinVFX")
    bpy.context.scene.collection.children.link(root)
    groups, modifiers, materials, meshes = {}, {}, {}, {}
    lamps = []

    def mount(label, data, info):
        helper = info["helper"]
        bone = {"cannonOut": "Gun_Recoil", "weapon05Out": "Hull"}.get(helper, "Turret")
        if helper not in groups:
            groups[helper] = bpy.data.collections.new(skin_name + " | " + helper)
            root.children.link(groups[helper])
        obj = bpy.data.objects.new(label, data)
        groups[helper].objects.link(obj)
        obj["source_helper"] = helper
        obj["source_node"] = info["node"]
        obj["source_effect"] = profile["prefix"] + info["node"].split("/")[0]
        obj["source_origin"] = info["bind"]
        obj["speed_range"] = info["speed"]
        obj.parent, obj.parent_type, obj.parent_bone = rig, "BONE", bone
        rest = rig.data.bones[bone]
        obj.matrix_parent_inverse = (rig.matrix_world @ rest.matrix_local @
                                     Matrix.Translation((0, rest.length, 0))).inverted()
        obj.visible_shadow = False
        return obj

    with np.load(assets["geometry"]) as source, np.load(DATA / "electra_motion.npz") as tracks:
        for info in profile["groups"]:
            kind = info["kind"]
            if kind == "spawner":
                continue
            row = profile["nodes"][info["node"]]
            label = info["helper"] + " | " + info["node"].replace("/root/", "/")
            mtl = assets["materials"].get(row["material"].lower())
            key = row["material"] or row["texture"], row["blend"], row["emissive"]
            if key not in materials:
                materials[key] = _material(base, rig, row, mtl, images, profile)
            mat = materials[key]
            if kind == "sprite":
                samples = tracks[info["key"]]
                frames = np.ascontiguousarray(samples[:, :, :12]).reshape(len(samples), -1, 3)
                obj = mount(label, _planes(label, frames, mat), info)
                base._particle_keys(obj, rig, frames, None, ((), (), 0))
                mode = "opacity" if info["speed"][1] else "aspect"
                if Path(row["texture"]).stem.lower() == "kepshreds":
                    mode = "tile"
                if mode not in modifiers:
                    modifiers[mode] = base._billboards(True, animated_roll=True, prefix="Electra", shape_z=mode)
                tree, _, active = modifiers[mode]
                mod = obj.modifiers.new("Electra | Particle planes", "NODES")
                mod.node_group = tree
                if info["speed"][1]:
                    base._drive(base._socket_driver(mod, active), rig,
                                f"s <= {info['speed'][1]!r}", dict(s="Electra_SpeedRatio"))
                if row["intensity"]:
                    for index, values in enumerate(samples.transpose(1, 0, 2)):
                        point = mount(f"{info['helper']} | Spark light {index+1}", None, info)
                        point.empty_display_size = row["size"]
                        point["radius"] = row["radius"]
                        _animate(base, rig, point, "location", values[:, :3])
                        lamps.append((point, row, values[:, 12].copy()))
                continue
            if row["mesh"] not in meshes:
                meshes[row["mesh"]] = _source_mesh(source, row, mat)
            geo = meshes[row["mesh"]]
            if kind == "fixed":
                obj = mount(label, geo, info)
                _railing_wave(base, rig, obj, source, row, mtl)
                obj.location = info["position"]
                obj.scale = (info["scale"],) * 3
                obj.color = (*[v/255 for v in row["color"]], row["alpha"])
                if "degrees" in info:
                    obj.rotation_mode = "YXZ"
                    if info["helper"] != "cannonOut":
                        obj.rotation_euler.x = math.pi/2
                    omega = math.radians(info["degrees"])
                    base._drive(obj.driver_add("rotation_euler", 1), rig,
                                f"{info['angle']}+{omega}*{SECONDS}", CLOCK)
                continue
            for index, values in enumerate(tracks[info["key"]].transpose(1, 0, 2)):
                obj = mount(f"{label} {index+1}", geo, info)
                _railing_wave(base, rig, obj, source, row, mtl)
                obj.rotation_mode = "QUATERNION"
                _animate(base, rig, obj, "location", values[:, :3])
                _animate(base, rig, obj, "rotation_quaternion", values[:, 3:7])
                _animate(base, rig, obj, "scale", np.repeat(values[:, 7:8], 3, axis=1))
                _animate(base, rig, obj, "color", values[:, 8:12])
    _surface_lights(base, rig, lamps)
    bpy.context.scene.frame_set(bpy.context.scene.frame_start)
