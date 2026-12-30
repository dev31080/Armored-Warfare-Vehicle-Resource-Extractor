"""Vagabond exhaust arcs. All motion is local to the hull and a single NLA strip."""
from pathlib import Path
import math

import bpy
import numpy as np
from mathutils import Matrix

DATA = Path(__file__).resolve().parents[1] / "data"
PREFIX = "Vagabond | "


def _clock(rig, curves, period):
    scene = bpy.context.scene
    strip = rig.animation_data.nla_tracks["Material_UV_Flow"].strips[0]
    # Keep every existing animation playable. End on a complete discharge cycle.
    frames = 30 * period
    end = scene.frame_start + frames * max(1, math.ceil((scene.frame_end - scene.frame_start) / frames))
    key, = (fc for fc in curves(strip.action) if fc.data_path == '["FX_Time"]')
    key.keyframe_points[-1].co = (end, (end - scene.frame_start) / 30)
    key.update()
    strip.action_frame_end = strip.frame_end = end
    scene.frame_end = end - 1
    if hasattr(scene.eevee, "use_taa_reprojection"):
        scene.eevee.use_taa_reprojection = False
    rig["Vagabond_SpeedRatio"] = 0.
    rig.id_properties_ui("Vagabond_SpeedRatio").update(
        min=0., max=1., description="Normalized vehicle speed. The garage effects stop above 0.05.")


def _emitter(base, label):
    mat = bpy.data.materials.new(PREFIX + label)
    mat.use_nodes = True
    mat.surface_render_method = "BLENDED"
    mat.node_tree.nodes.clear()
    g = base._Graph(mat.node_tree)
    transparent = g.node("ShaderNodeBsdfTransparent", 540, 500)
    emission = g.node("ShaderNodeEmission", 540, 300)
    add = g.node("ShaderNodeAddShader", 790, 430)
    g.put(add, 0, transparent.outputs[0])
    g.put(add, 1, emission.outputs[0])
    out = g.node("ShaderNodeOutputMaterial", 990, 430)
    g.put(out, "Surface", add.outputs[0])
    return mat, g, emission


def _tube_material(base, assets, image):
    mat, g, emission = _emitter(base, "Exhaust")
    t = g.node("ShaderNodeAttribute", -1370, 480, attribute_type="VIEW_LAYER", attribute_name="BP6_Time")
    uv = g.node("ShaderNodeTexCoord", -1320, 150).outputs["UV"]
    shift = g.vec("SCALE", (assets["scroll"], 0, 0), t.outputs["Fac"], -1100, 420)
    tex = g.node("ShaderNodeTexImage", -640, 330, image=image)
    g.put(tex, "Vector", g.vec("ADD", uv, shift, -885, 200))
    color = g.vec("MULTIPLY", tex.outputs["Color"], tuple(assets["diffuse"]), -180, 600)
    g.put(emission, "Color", color)
    power = g.node("ShaderNodeAttribute", -370, 50, attribute_type="VIEW_LAYER", attribute_name="BP6_Tubes")
    a = g.op("MULTIPLY", tex.outputs["Alpha"], power.outputs["Fac"], -140, 140)
    g.put(emission, "Strength", g.op("MULTIPLY", a, assets["opacity"] * assets["nodes"]["3"]["emit"], 140, 120))
    return mat


def _arc_material(base, image, node, label):
    mat, g, emission = _emitter(base, label)
    # The texture is four long strips. One variation per connected beam.
    source = g.node("ShaderNodeAttribute", -1490, 720, attribute_name="BP6_Arc")
    parts = g.node("ShaderNodeSeparateXYZ", -1270, 710)
    g.put(parts, 0, source.outputs["Vector"])
    offset = g.node("ShaderNodeCombineXYZ", -1020, 800)
    g.put(offset, 0, parts.outputs[0])
    uv = g.node("ShaderNodeTexCoord", -1290, 365).outputs["UV"]
    uv = g.vec("ADD", uv, offset.outputs[0], -810, 650)
    tiled = g.vec("MULTIPLY", uv, (.25, 1., 0.), -600, 620)
    tex = g.node("ShaderNodeTexImage", -350, 670, image=image, extension="EXTEND")
    g.put(tex, "Vector", tiled)
    tint = tuple(x / 255 for x in node["color"])
    g.put(emission, "Color", g.vec("MULTIPLY", tex.outputs["Color"], tint, 90, 610))
    # Two transverse strips share energy when orbiting in a free viewport.
    geo = g.node("ShaderNodeNewGeometry", -850, 140)
    n = g.vec("DOT_PRODUCT", geo.outputs["Incoming"], geo.outputs["Normal"], -610, 165)
    facing = g.op("MULTIPLY", n, n, -360, 100)
    scale = g.op("MULTIPLY", parts.outputs[1], node["emit"], -170, 280)
    g.put(emission, "Strength", g.op("MULTIPLY", scale, facing, 110, 200))
    return mat


def _spark_material(base, image, row):
    # BP6 uses the normal alpha blend. Apply the lifetime to coverage.
    # Multiplying RGB instead would leave opaque black flecks at the end.
    mat = bpy.data.materials.new(PREFIX + "Sparks")
    mat.use_nodes = True
    mat.surface_render_method = "BLENDED"
    mat.node_tree.nodes.clear()
    g = base._Graph(mat.node_tree)
    shape = g.node("ShaderNodeAttribute", -1820, 570, attribute_name="FX_Shape")
    split = g.node("ShaderNodeSeparateXYZ", -1620, 550)
    g.put(split, 0, shape.outputs["Vector"])
    tile = g.op("ROUND", split.outputs["Z"], 0, -1420, 560)
    cell = g.node("ShaderNodeCombineXYZ", -825, 690)
    g.put(cell, "X", g.op("MODULO", tile, 2, -1190, 730))
    y = g.op("FLOOR", g.op("MULTIPLY", tile, .5, -1240, 380), 0, -1050, 330)
    g.put(cell, "Y", g.op("SUBTRACT", 1, y, -870, 320))
    px = 1 / image.size[0]
    uv = g.node("ShaderNodeTexCoord", -1530, 70).outputs["UV"]
    uv = g.vec("SCALE", uv, .5-2*px, -1270, 90)
    uv = g.vec("ADD", uv, (px, px, 0), -990, 80)
    uv = g.vec("ADD", uv, g.vec("SCALE", cell.outputs[0], .5, -625, 590), -400, 530)
    tex = g.node("ShaderNodeTexImage", -170, 630, image=image)
    g.put(tex, "Vector", uv)
    rgb = tuple(c/255 for c in row["color"])
    tint = g.vec("MULTIPLY", tex.outputs["Color"], rgb, 140, 640)
    em = g.node("ShaderNodeEmission", 405, 670)
    g.put(em, "Color", tint)
    g.put(em, "Strength", row["emit"])
    geo = g.node("ShaderNodeNewGeometry", -520, 130)
    n = g.vec("DOT_PRODUCT", geo.outputs["Normal"], geo.outputs["Incoming"], -305, 160)
    weight = g.op("MULTIPLY", n, n, -100, 95)
    radiance = g.node("ShaderNodeAttribute", -515, -210, attribute_name="FX_Radiance")
    coverage = g.node("ShaderNodeSeparateXYZ", -305, -220)
    g.put(coverage, 0, radiance.outputs["Vector"])
    alpha = g.op("MULTIPLY", tex.outputs["Alpha"], coverage.outputs["X"], 125, 285)
    mix = g.node("ShaderNodeMixShader", 815, 460)
    g.put(mix, 0, g.op("MULTIPLY", alpha, weight, 340, 205))
    g.put(mix, 1, g.node("ShaderNodeBsdfTransparent", 570, 360).outputs[0])
    g.put(mix, 2, em.outputs[0])
    g.put(g.node("ShaderNodeOutputMaterial", 1030, 445), "Surface", mix.outputs[0])
    return mat


def _ribbon_nodes(base):
    # Every group of four vertices carries centre, two transverse axes and
    # the tile/coverage record. Expand the two continuous strips in one modifier.
    tree = bpy.data.node_groups.new(PREFIX + "Arc sections", "GeometryNodeTree")
    for direction in ("INPUT", "OUTPUT"):
        tree.interface.new_socket(name="Geometry", in_out=direction, socket_type="NodeSocketGeometry")
    g = base._Graph(tree)
    src = g.node("NodeGroupInput", -1210, 690).outputs[0]
    index = g.node("GeometryNodeInputIndex", -1440, 260).outputs[0]
    pos = g.node("GeometryNodeInputPosition", -1200, 440).outputs[0]
    corner = g.op("MODULO", index, 4, -1250, 60)
    first = g.op("SUBTRACT", index, corner, -1020, 200)
    def sample(component, y):
        node = g.node("GeometryNodeSampleIndex", -500, y, data_type="FLOAT_VECTOR", domain="POINT")
        g.put(node, "Geometry", src)
        g.put(node, "Value", pos)
        g.put(node, "Index", g.op("ADD", first, component, -750, y))
        return node.outputs[0]

    center = sample(0, 680)
    second = g.op("GREATER_THAN", corner, 1, -965, -50)
    axis = sample(g.op("ADD", second, 1, -960, -235), 385)
    attr = sample(3, 90)
    store = g.node("GeometryNodeStoreNamedAttribute", 40, 630, data_type="FLOAT_VECTOR", domain="POINT")
    g.put(store, "Geometry", src)
    g.put(store, "Name", "BP6_Arc")
    g.put(store, "Value", attr)
    side = g.op("MODULO", corner, 2, -680, -220)
    sign = g.op("SUBTRACT", g.op("MULTIPLY", side, 2, -410, -230), 1, -170, -200)
    move = g.node("GeometryNodeSetPosition", 330, 630)
    g.put(move, "Geometry", store.outputs[0])
    g.put(move, "Position", center)
    g.put(move, "Offset", g.vec("SCALE", axis, sign, 25, 185))
    g.put(g.node("NodeGroupOutput", 580, 630), 0, move.outputs[0])
    return tree


def _ribbon(samples, row, material):
    def unit(x):
        return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1.e-8)

    frames, slots, count, _ = samples.shape
    xyz = samples[..., :3]
    along = unit(np.gradient(xyz, axis=2))
    # Use one horizon per beam. Endpoints can be nearly vertical on branches.
    horizontal = np.linalg.norm((xyz[:, :, -1] - xyz[:, :, 0])[..., :2], axis=-1)
    up = np.where((horizontal < .025)[..., None, None], (0,1,0), (0,0,1))
    side = unit(np.cross(up, along))
    other = unit(np.cross(along, side))
    # Submitted transverse axis scales with the 4x1 atlas cell.
    radius = samples[..., 3:4] * .25
    info = np.zeros_like(xyz)
    info[..., :2] = samples[..., 4:6]
    data = np.stack((xyz, side * radius, other * radius, info), axis=-2)
    data = np.ascontiguousarray(data.reshape(frames, -1, 3), dtype="f")
    faces = []
    for j in range(slots):
        for i in range(count - 1):
            for plane in (0, 2):
                a = (j * count + i) * 4 + plane
                faces.append((a, a+1, a+5, a+4))
    mesh = bpy.data.meshes.new(material.name)
    mesh.from_pydata(data[0].tolist(), [], faces)
    # The original coordinate reverses after four segments, including on branches.
    v = np.abs((np.arange(count) * row["frequency"] + 1.) % 2. - 1.)
    u = np.tile([0., 1., 0., 1.], slots * count)
    uv = np.column_stack((u, np.tile(np.repeat(v, 4), slots))).astype("f")
    mesh.uv_layers.new().data.foreach_set("uv", uv[np.asarray(faces)].ravel())
    mesh.materials.append(material)
    return mesh, data


def _lamp(base, util, rig, point, drive, row):
    """One bounded diffuse contribution, with no lamp sprite (source alpha is zero)."""
    world = bpy.context.scene.world
    world["BP6_Lamp"] = [0., 0., 0., 0.]
    path = '["BP6_Lamp"]'
    for i, axis in enumerate("XYZ"):
        drv = world.driver_add(path, i).driver
        drv.type = "AVERAGE"
        var = drv.variables.new()
        var.type = "TRANSFORMS"
        var.targets[0].id = point
        var.targets[0].transform_type = "LOC_" + axis
        var.targets[0].transform_space = "WORLD_SPACE"
    util._animate(base, rig, world, path, drive[:, 2], channel=3)
    world["BP6_Falloff"] = 1.
    util._animate(base, rig, world, '["BP6_Falloff"]', 1. / np.maximum(drive[:, 1], 1.)**2)
    group = bpy.data.node_groups.new(PREFIX + "Exhaust lighting", "ShaderNodeTree")
    group.interface.new_socket(name="Radiance", in_out="OUTPUT", socket_type="NodeSocketColor")
    g = base._Graph(group)
    lamp = g.node("ShaderNodeAttribute", -1550, 520, attribute_type="VIEW_LAYER", attribute_name="BP6_Lamp")
    radius = g.node("ShaderNodeAttribute", -1120, 300, attribute_type="VIEW_LAYER", attribute_name="BP6_Falloff")
    geo = g.node("ShaderNodeNewGeometry", -1550, 80)
    delta = g.vec("SUBTRACT", lamp.outputs["Vector"], geo.outputs["Position"], -1330, 340)
    dist2 = g.vec("DOT_PRODUCT", delta, delta, -1100, 540)
    w = g.op("MULTIPLY", dist2, radius.outputs["Fac"], -840, 500)
    w = g.op("SUBTRACT", 1, w, -640, 510)
    w.node.use_clamp = True
    fall = g.op("MULTIPLY", w, w, -420, 500)
    direction = g.node("ShaderNodeVectorMath", -890, 50, operation="NORMALIZE")
    g.put(direction, 0, delta)
    cosine = g.vec("DOT_PRODUCT", geo.outputs["Normal"], direction.outputs[0], -650, 50)
    lit = g.op("MULTIPLY", fall, g.op("MAXIMUM", cosine, 0, -430, 35), -200, 340)
    strength = g.op("MULTIPLY", lit, lamp.outputs["Alpha"], 0, 320)
    color = g.vec("SCALE", tuple(c / 255 for c in row["color"]), strength, 215, 270)
    g.put(g.node("NodeGroupOutput", 460, 280), "Radiance", color)
    for mat in list(bpy.data.materials):
        if not mat.name.startswith("PBR | ") or not mat.node_tree:
            continue
        tree = mat.node_tree
        for bs in [n for n in tree.nodes if n.type == "BSDF_PRINCIPLED"]:
            if not bs.inputs["Base Color"].links or not bs.outputs[0].links:
                continue
            targets = [link.to_socket for link in bs.outputs[0].links]
            sg = base._Graph(tree)
            x, y = bs.location
            node = sg.node("ShaderNodeGroup", x-255, y-720, node_tree=group)
            albedo = bs.inputs["Base Color"].links[0].from_socket
            em = sg.node("ShaderNodeEmission", x+505, y-430)
            sg.put(em, "Color", sg.vec("MULTIPLY", node.outputs[0], albedo, x+280, y-480))
            add = sg.node("ShaderNodeAddShader", x+745, y-60)
            sg.put(add, 0, bs.outputs[0])
            sg.put(add, 1, em.outputs[0])
            for target in targets:
                tree.links.new(add.outputs[0], target)
                target.node.location.x = max(x+955, target.node.location.x)


def build(base, util, rig, assets, load_image, action_curves):
    row, nodes = assets["vehicle"], assets["nodes"]
    scene = bpy.context.scene
    world = scene.world
    _clock(rig, action_curves, assets["period"])
    root = bpy.data.collections.new(PREFIX + "SkinVFX")
    scene.collection.children.link(root)
    images = {k: load_image(p, "sRGB") for k, p in assets["images"].items()}
    if not all(images.values()):
        raise ValueError("Vagabond particle image missing")

    def mount(label, source, data):
        obj = bpy.data.objects.new(PREFIX + label, data)
        root.objects.link(obj)
        obj["source_effect"] = row["effect"]
        obj["source_helper"] = row["helper"]
        obj["source_node"] = source
        obj["speed_range"] = row["speed"]
        obj.parent, obj.parent_type, obj.parent_bone = rig, "BONE", "Hull"
        rest = rig.data.bones["Hull"]
        obj.matrix_parent_inverse = (rig.matrix_world @ rest.matrix_local @
                                     Matrix.Translation((0, rest.length, 0))).inverted()
        return obj

    condition = f"speed <= {row['speed'][1]!r}"
    def gate(fc):
        var = fc.driver.variables.new()
        var.type = "SINGLE_PROP"
        var.name = "speed"
        var.targets[0].id = rig
        var.targets[0].data_path = '["Vagabond_SpeedRatio"]'
        fc.driver.expression = f"({fc.driver.expression}) if {condition} else 0"

    def animate(obj, frames):
        # Store one rest key per silent gap. Shorter absolute key ranges
        # preserve precision and avoid evaluating hundreds of duplicate poses.
        active = np.any(frames != 0., axis=(1, 2))
        ids = np.flatnonzero(active | np.r_[True, active[:-1]])
        base._particle_keys(obj, rig, frames[ids], None, ((), (), 0))
        driver, = obj.data.shape_keys.animation_data.drivers
        for key, index in zip(driver.keyframe_points, np.r_[ids, len(frames)], strict=True):
            key.co[0] = 10 * int(index)
            key.interpolation = "CONSTANT"
        driver.update()
        # Empty records are not intermediate waypoints for a new discharge.
        seconds = util.SECONDS
        driver.driver.expression = f"fmod(floor({seconds}*30+0.5),{len(frames)})*10"
        gate(driver)

    world["BP6_Time"] = 0.
    base._drive(world.driver_add('["BP6_Time"]'), rig, util.SECONDS, util.CLOCK)
    path = DATA / "vagabond_motion.npz"
    with np.load(path) as bank, np.load(assets["geometry"]) as geo:
        key = row["key"]
        drive = bank[key + "_drive"]
        world["BP6_Tubes"] = 0.
        util._animate(base, rig, world, '["BP6_Tubes"]', drive[:, 0])
        tube = _tube_material(base, assets, images["tube"])
        for prefix, slot in (("", "tubes"), ("spark_", "sparkSource")):
            if prefix and not row["sparkSurface"]:
                continue
            name = Path(row[slot]).stem
            mesh = bpy.data.meshes.new(PREFIX + name)
            pos, uv, tri = (geo[prefix + a] for a in ("pos", "uv", "tri"))
            mesh.from_pydata(pos.tolist(), [], tri.tolist())
            mesh.uv_layers.new().data.foreach_set("uv", uv[tri].ravel())
            mesh.materials.append(tube)
            mount(name, row[slot], mesh)

        tree = _ribbon_nodes(base)
        for node, name in (("6", "main"), ("8", "branch")):
            spec = nodes[node]
            mat = _arc_material(base, images["arc"], spec, name)
            mesh, frames = _ribbon(bank[key + "_" + name], spec, mat)
            obj = mount(name, nodes[str(spec["parent"])]["name"] + "/lightning", mesh)
            obj.modifiers.new(PREFIX + "Ribbons", "NODES").node_group = tree
            animate(obj, frames)

        if row["sparkSurface"]:
            sparks = bank[key + "_sparks"]
            frames = np.ascontiguousarray(sparks.reshape(len(sparks), -1, 3))
            mat = _spark_material(base, images["kepshreds"], nodes["11"])
            mesh = util._planes(PREFIX + "Sparks", frames, mat)
            obj = mount("Sparks", "blueSparks", mesh)
            animate(obj, frames)
            group, _, _ = base._billboards(True, animated_roll=True, prefix="Vagabond", shape_z="tile")
            obj.modifiers.new(PREFIX + "Spark planes", "NODES").node_group = group

        point = mount("Flash", "lamp", None)
        point.location = row["lamp"]
        point.empty_display_size = .04
        _lamp(base, util, rig, point, drive, nodes["9"])
    for fc in world.animation_data.drivers:
        if fc.data_path == '["BP6_Tubes"]' or (fc.data_path == '["BP6_Lamp"]' and fc.array_index == 3):
            gate(fc)
    scene.frame_set(scene.frame_start)
