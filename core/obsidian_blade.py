"""ZTZ-20 Obsidian Blade. Blender-side replay of local SkinVFX samples."""
from pathlib import Path
import json
import math

import bpy
import numpy as np
from mathutils import Matrix, Vector

DATA = Path(__file__).resolve().parents[1] / "data"
RATE = 30
PERIOD = 20  # 15 whole repeats of the 0.75 tile/s optic
FRAMES = PERIOD * RATE
BONES = {"hull": "Hull", "cannon": "Gun_Recoil", "turret": "Turret"}


def _ground(seeds, row, tables, rng):
    # The two independent skirt emitters are continuous after SpawnDelay.
    # Reuse measured starts and the local acceleration fitted to their paths.
    life = row["life"]
    launches = round(PERIOD * row["count"] / life)
    step = FRAMES / launches
    drag = row["drag"]
    terminal = np.array([0., 0., row["verticalAcceleration"]/drag])
    order = np.concatenate([rng.permutation(len(seeds)) for _ in range(math.ceil(launches/len(seeds)))])
    start = rng.random()
    for j in range(launches):
        birth = (j + start)*step
        frame = np.arange(math.ceil(birth), math.ceil(birth + life*RATE))
        age = (frame-birth)/RATE
        phase = age/life
        seed = seeds[order[j]]
        v = seed[5:8] - terminal
        decay = np.exp(-age*drag)[:, None]
        xyz = seed[:3] + terminal*age[:, None] + v*(1-decay)/drag
        radius = seed[3]*np.interp(phase, tables["phase"], tables["ground_size"])
        data = np.column_stack((xyz, radius, np.full(len(age), seed[4]),
                                v*decay + terminal, age, phase))
        yield frame[0], data


def _replay(bank, key):
    samples = bank[key].astype(float)
    cursor = 0
    for frame, count in bank[key+"__births"].astype(int):
        yield frame, samples[cursor:cursor+count]
        cursor += count
    if cursor != len(samples):
        raise ValueError("Obsidian Blade: inconsistent event table for " + key)


def _frames(row, bank, key, origin, seed, atlas, tables):
    rng = np.random.default_rng(seed)
    if row["delay"]:
        events = _ground(bank[key], row, tables, rng)
        opacity = tables["ground_opacity"]
    else:
        events = _replay(bank, key)
        opacity = bank[key+"__opacity"]
    # Pack non-overlapping events into the same quad. Reserve a dead sample
    # on both sides of every birth, even if the path crosses frame zero.
    slots, reserved = [], []
    for first, sample in events:
        live = (first + np.arange(len(sample))) % FRAMES
        occupied = np.r_[(first-1) % FRAMES, live, (first+len(live)) % FRAMES]
        index = next((j for j, used in enumerate(reserved) if not used[occupied].any()), len(slots))
        if index == len(slots):
            slot = np.zeros((FRAMES, 4, 3), dtype="f")
            slot[:, 0] = origin
            slots.append(slot)
            reserved.append(np.zeros(FRAMES, dtype=bool))
        reserved[index][occupied] = True
        buf = slots[index]
        age, phase = sample[:, 8], sample[:, 9]
        buf[live, 0] = origin + sample[:, :3]
        buf[live, 1] = sample[:, [4, 3, 8]]
        # Native BGRA stores the age ramp. PI_ParticleAlphaTest also
        # multiplies the smoke ramp by the individual emitter's fAlpha.
        buf[live, 2, 0] = np.interp(phase, tables["phase"], opacity)
        if row["slot"] == "smoke":
            buf[live, 2, 0] *= row["alpha"]
            tile = np.minimum(age*atlas["fps"]*atlas["advance"], atlas["frames"]-1)
            buf[live, 2, 1] = tile + rng.integers(atlas["variants"])*atlas["cols"]
            buf[live, 2, 2] = phase
        if row["slot"] == "heat":
            # Here alpha controls UV deviation, not emitted light.
            buf[live, 2, 0] *= row["alpha"]
        stretch = row["stretch"]
        if row["orientVelocity"] and row["stretchCurve"]:
            # Spark stretch uses the native outgoing tangent, zero slope at
            # the second knot, then zero. A straight ramp leaves long tails.
            u = np.minimum(1., phase*255/row["stretchCurve"][1][0])
            stretch *= (1-u)**2
        buf[live, 3] = sample[:, 5:8] * np.minimum(stretch, age)[:, None]
        for j, offset in ((live[0], -1), (live[-1], 1)):
            other = (j+offset) % FRAMES
            buf[other, 0] = buf[j, 0]
            buf[other, 2, 1:] = buf[j, 2, 1:]
    return np.stack(slots, axis=1).reshape(FRAMES, -1, 3)


def _startup(base, obj, rig, frames, row):
    # Optional preview of an actual stop. The normal parked loop is already
    # warm. The extra bank suppresses births from before the stop only once.
    keys = obj.data.shape_keys
    driver = keys.animation_data.drivers[0]
    clock = driver.driver.expression
    var = driver.driver.variables.new()
    var.name, var.type = "restart", "SINGLE_PROP"
    var.targets[0].id = rig
    var.targets[0].data_path = '["Obsidian_Start"]'
    stop = math.ceil((row["delay"]+row["life"])*RATE)
    for i in range(stop+1):
        cards = frames[i].reshape(-1, 4, 3).copy()
        inactive = cards[:, 1, 2] > i/RATE - row["delay"] + 1.e-5
        cards[inactive, 1:, :] = 0
        key = obj.shape_key_add(name="Stop " + str(i+1), from_mix=False)
        key.interpolation = "KEY_LINEAR"
        key.data.foreach_set("co", cards.ravel())
        p = driver.keyframe_points.insert((FRAMES+1+i)*10, key.frame, options={"FAST"})
        p.interpolation = "LINEAR"
    driver.update()
    driver.driver.expression = f"{clock}+({(FRAMES+1)*10} if restart and t*900*fps_base/fps<{stop} else 0)"


def _smoke_colors(g, table):
    """Use the three independent BGRA age curves measured before lighting."""
    values = g.node("GeometryNodeInputNamedAttribute", -1880, 1460, data_type="FLOAT_VECTOR")
    g.put(values, "Name", "FX_Radiance")
    phase = g.node("ShaderNodeSeparateXYZ", -1670, 1460)
    g.put(phase, 0, values.outputs[0])
    color = g.node("ShaderNodeCombineXYZ", -1040, 1460)
    for i, channel in enumerate(table.T):
        curve = g.node("ShaderNodeFloatCurve", -1420, 2120-410*i, label="Smoke age | " + "RGB"[i])
        curve.mapping.initialize()
        points = curve.mapping.curves[0].points
        points[0].location = (0., float(channel[0]))
        points[1].location = (1., float(channel[-1]))
        for step, value in enumerate(channel[1:-1], 1):
            points.new(step/(len(channel)-1), float(value))
        for point in points:
            point.handle_type = "VECTOR"
        curve.mapping.update()
        g.put(curve, "Value", phase.outputs["Z"])
        g.put(color, i, curve.outputs[0])
    return color.outputs[0]


def _smoke_lighting(g, position, rig, profile, lamps, mounted):
    """LightVolumes.cfib: project into the three interpolated lighting terms."""
    env = profile["smokeLighting"]
    root = g.node("GeometryNodeObjectInfo", -3820, 660, transform_space="RELATIVE")
    g.put(root, "Object", rig)
    inverse = g.node("FunctionNodeInvertMatrix", -3590, 660)
    g.put(inverse, "Matrix", root.outputs["Transform"])
    relative = g.node("FunctionNodeTransformPoint", -3330, 660)
    g.put(relative, "Transform", inverse.outputs["Matrix"])
    g.put(relative, "Vector", position)
    # Garage fixtures stay fixed in vehicle space while the gun moves.
    # These are not the two orange area lights used on the skirt geometry.
    ambient = np.array(env["ambient"][:3])
    diffuse = env["ambient"][3]
    sun = np.array(env["sunRGB"]) * diffuse
    # Backlighting is zero for every smoke emitter. The ambient sample
    # itself uses LightVec=(0, 0, 0.5, 0.5) in SumLight.
    rgb = tuple(sun + .5*ambient)
    direction = tuple(np.array(env["sunDirection"])*sum(sun) + (0., 0., .25*sum(ambient)))

    def accumulate(delta, radius, color, y, projector=None):
        nonlocal rgb, direction
        unit = g.vec("NORMALIZE", delta, (0,0,0), -2660, y-190)
        dist2 = g.vec("DOT_PRODUCT", delta, delta, -2660, y)
        fall = g.op("DIVIDE", dist2, (radius+1e-6)**2, -2460, y)
        fall = g.op("SUBTRACT", 1, fall, -2260, y)
        fall = g.op("MAXIMUM", 0, fall, -2060, y)
        fall = g.op("POWER", fall, 4, -1860, y)
        if projector:
            cone = g.vec("DOT_PRODUCT", unit, tuple(-v for v in projector["direction"]), -2450, y-200)
            cutoff = projector["threshold"]
            cone = g.op("SUBTRACT", cone, cutoff, -2250, y-200)
            cone = g.op("DIVIDE", cone, 1.-cutoff, -2040, y-200)
            cone.node.use_clamp = True
            fall = g.op("MULTIPLY", fall, cone, -1660, y)
        else:
            # Optional comparison with the six authoring point lights.
            fall = g.op("MULTIPLY", fall, mounted, -1660, y)
        c = tuple(v*diffuse for v in color)
        local = g.vec("SCALE", c, fall, -1460, y)
        weight = g.op("MULTIPLY", fall, sum(c), -1460, y-190)
        axis = g.vec("SCALE", unit, weight, -1240, y-190)
        rgb = g.vec("ADD", rgb, local, -1000, y)
        direction = g.vec("ADD", direction, axis, -790, y-190)

    for index, row in enumerate(env["projectors"]):
        y = -160-440*index
        delta = g.vec("SUBTRACT", tuple(row["position"]), relative.outputs[0], -2880, y)
        accumulate(delta, row["radius"], row["rgb"], y, row)
    for index, lamp in enumerate(lamps, len(env["projectors"])):
        y = -160-440*index
        row = profile["nodes"][lamp["source_node"]]
        point = g.node("GeometryNodeObjectInfo", -3330, y, transform_space="RELATIVE")
        g.put(point, "Object", lamp)
        center = g.node("FunctionNodeTransformPoint", -3090, y)
        g.put(center, "Vector", point.outputs["Location"])
        g.put(center, "Transform", inverse.outputs["Matrix"])
        delta = g.vec("SUBTRACT", center.outputs[0], relative.outputs[0], -2870, y)
        accumulate(delta, row["radius"], [v*row["intensity"]/255 for v in row["color"]], y)

    # Normalize at the original quad corners, before subdivision/interpolation.
    magnitude = g.vec("DOT_PRODUCT", direction, direction, -410, -640)
    magnitude = g.op("SQRT", g.op("ADD", magnitude, 1e-10, -210, -640), 0, 0, -640)
    total = g.vec("DOT_PRODUCT", rgb, (1,1,1), -610, -250)
    total = g.op("ADD", total, .00001, -410, -250)
    ratio = g.op("DIVIDE", magnitude, total, 210, -590)
    direct = g.vec("SCALE", rgb, ratio, 430, -590)
    residual = g.vec("SUBTRACT", rgb, direct, 640, -590)
    indirect = g.vec("ADD", tuple(.5*ambient), g.vec("SCALE", residual, .25, 850, -590), 1060, -590)
    axis = g.node("FunctionNodeRotateVector", 660, -900)
    g.put(axis, "Vector", g.vec("SCALE", direction, g.op("DIVIDE", 1., magnitude, 220, -875), 435, -875))
    g.put(axis, "Rotation", root.outputs["Rotation"])
    return indirect, direct, axis.outputs[0]


def _smoke_modifiers(base, collection, profile, rig, colors):
    """Interpolate the light volume at card corners, then sample contact depth."""
    objects = list(collection.all_objects)
    lamps = [o for o in objects if o.type == "LIGHT" and o.data.type == "POINT"]
    smoke = [o for o in objects if profile["nodes"][o["source_node"]]["slot"] == "smoke"]
    group = bpy.data.node_groups.new("Obsidian | Particle lighting and contact", "GeometryNodeTree")
    group.interface.new_socket(name="Geometry", in_out="OUTPUT", socket_type="NodeSocketGeometry")
    group.interface.new_socket(name="Geometry", in_out="INPUT", socket_type="NodeSocketGeometry")
    contact = group.interface.new_socket(name="Surface", in_out="INPUT", socket_type="NodeSocketObject")
    points = group.interface.new_socket(name="Mounted Points", in_out="INPUT", socket_type="NodeSocketFloat")
    g = base._Graph(group)
    src = g.node("NodeGroupInput", -2100, 620)
    geo = src.outputs["Geometry"]
    pos = g.node("GeometryNodeInputPosition", -2100, 230).outputs[0]

    def store(label, value, x, kind="FLOAT_VECTOR"):
        nonlocal geo
        n = g.node("GeometryNodeStoreNamedAttribute", x, 650, data_type=kind, domain="POINT")
        g.put(n, "Geometry", geo)
        g.put(n, "Name", label)
        g.put(n, "Value", value)
        geo = n.outputs[0]

    indirect, direct, direction = _smoke_lighting(g, pos, rig, profile, lamps, src.outputs[points.name])
    store("FX_SmokeColor", _smoke_colors(g, colors), -220)
    store("FX_Ambient", indirect, 0)
    store("FX_Light", direct, 220)
    store("FX_Direction", direction, 430)
    # Opposite card corners span 2*(XAxis + YAxis) including stretch.
    idx = g.node("GeometryNodeInputIndex", 100, -10).outputs[0]
    start = g.op("SUBTRACT", idx, g.op("MODULO", idx, 4, 260, -180), 470, -45)
    ends = []
    for j, step in enumerate((0,2)):
        index = g.op("ADD", start, step, 680, 230-250*j)
        sample = g.node("GeometryNodeSampleIndex", 900, 260-340*j, data_type="FLOAT_VECTOR", domain="POINT")
        g.put(sample, "Geometry", geo)
        g.put(sample, "Value", pos)
        g.put(sample, "Index", index)
        ends.append(sample.outputs["Value"])
    span = g.vec("SUBTRACT", ends[1], ends[0], 1130, 80)
    length = g.node("ShaderNodeVectorMath", 1320, 80, operation="LENGTH")
    g.put(length, 0, span)
    scale = profile["materials"]["ghosty_smoke"]["params"]["SoftParticlesScale"]
    thickness = g.op("DIVIDE", 8*scale, length.outputs["Value"], 1520, 80)
    store("FX_Thickness", thickness, 1740, "FLOAT")
    # The original uses the depth buffer. Blender materials have no such
    # input; sample the actual moving cannon or skirt at a grid of points.
    grid = g.node("GeometryNodeSubdivideMesh", 1970, 620)
    g.put(grid, "Mesh", geo)
    g.put(grid, "Level", 3)
    geo = grid.outputs[0]
    target = g.node("GeometryNodeObjectInfo", 1910, 300, transform_space="RELATIVE")
    g.put(target, "Object", src.outputs["Surface"])
    active = g.node("GeometryNodeInputActiveCamera", 1300, -530).outputs[0]
    cam = g.node("GeometryNodeObjectInfo", 1530, -385, transform_space="RELATIVE")
    g.put(cam, "Object", active)
    info = g.node("GeometryNodeCameraInfo", 1550, -775)
    g.put(info, "Camera", active)
    rotate = g.node("FunctionNodeRotateVector", 1770, -500)
    g.put(rotate, "Vector", (0,0,-1))
    g.put(rotate, "Rotation", cam.outputs["Rotation"])
    view = g.vec("SUBTRACT", pos, cam.outputs["Location"], 1780, -220)
    ray = g.node("GeometryNodeSwitch", 2010, -400, input_type="VECTOR")
    g.put(ray, "Switch", info.outputs["Is Orthographic"])
    g.put(ray, "True", rotate.outputs[0])
    g.put(ray, "False", view)
    hit = g.node("GeometryNodeRaycast", 2240, 280)
    g.put(hit, "Target Geometry", target.outputs["Geometry"])
    g.put(hit, "Source Position", pos)
    g.put(hit, "Ray Direction", ray.outputs[0])
    g.put(hit, "Ray Length", 2.0)
    a = g.node("GeometryNodeInputNamedAttribute", 2240, -240, data_type="FLOAT")
    g.put(a, "Name", "FX_Thickness")
    fade = g.op("MULTIPLY", a.outputs[0], hit.outputs["Hit Distance"], 2480, 120)
    fade = g.op("MINIMUM", fade, 1, 2670, 120)
    gap = g.node("GeometryNodeSwitch", 2870, 260, input_type="FLOAT")
    g.put(gap, "Switch", hit.outputs["Is Hit"])
    g.put(gap, "False", 1.0)
    g.put(gap, "True", fade)
    store("FX_Contact", gap.outputs[0], 3100, "FLOAT")
    out = g.node("NodeGroupOutput", 3370, 660)
    g.put(out, "Geometry", geo)
    vehicle = [o for o in bpy.context.scene.objects if o.type=="MESH" and not o.hide_render]
    for obj in smoke:
        cannon = obj["source_helper"] == "VFX_0"
        marker = "skinobsidianblade_cannon" if cannon else "g_sideskirt_hull |"
        panel = next((o for o in vehicle if marker in o.name.lower()), None)
        mod = obj.modifiers.new("Obsidian | Light volumes and soft particles", "NODES")
        mod.node_group = group
        base._drive(base._socket_driver(mod, points.identifier), rig, "p", {"p": "Obsidian_MountPointLights"})
        if panel:
            if hasattr(getattr(mod, "properties", None), "inputs"):
                getattr(mod.properties.inputs, contact.identifier).value = panel
            else:
                mod[contact.identifier] = panel


def _heat_pass(scene, collection, solids):
    """The native refractor looks up SceneTarget, never the lamps or the sky probe."""
    beauty = bpy.context.view_layer
    field = scene.view_layers.new("Obsidian | Heat vectors")
    field["Obsidian_HeatPass"] = 1.0
    black = bpy.data.worlds.new("Obsidian | Zero offset")
    black.color = (0, 0, 0)
    black.node_tree.nodes.get("Background").inputs["Strength"].default_value = 0.0
    field.world_override = black
    field.use_sky = False
    # Only the heat cards contribute to this layer. Vehicle depth occludes them.
    field.layer_collection.children[collection.name].children[solids.name].exclude = True
    for item in field.layer_collection.children:
        if item.name.endswith(" | Vehicle"):
            item.holdout = True

    tree = bpy.data.node_groups.new("Obsidian Blade | Screen distortion", "CompositorNodeTree")
    tree.interface.new_socket(name="Image", in_out="OUTPUT", socket_type="NodeSocketColor")
    scene.compositor_effects.new("Obsidian | Screen distortion").node_group = tree
    scene.render.use_compositing = True
    def node(kind, x, y):
        n = tree.nodes.new(kind)
        n.location = (x, y)
        return n

    link = tree.links.new
    main = node("CompositorNodeRLayers", -1020, 440)
    main.layer = beauty.name
    signal = node("CompositorNodeRLayers", -1020, -20)
    signal.layer = field.name
    uv = node("CompositorNodeImageCoordinates", -600, 260)
    link(main.outputs["Image"], uv.inputs[0])
    # A neutral DDN is (0.5, 0.5). Store a third channel as the neutral
    # reference so even a sum of overlapping cards decodes without bias.
    sep = node("ShaderNodeSeparateXYZ", -720, -140)
    link(signal.outputs["Image"], sep.inputs[0])
    pair = node("ShaderNodeCombineXYZ", -270, -120)
    pair.inputs["Z"].default_value = 1.0  # Map UV uses Z for coverage.
    for i, (a, b) in enumerate(((0, 2), (2, 1))):
        delta = node("ShaderNodeMath", -480, -120-220*i)
        delta.operation = "SUBTRACT"
        link(sep.outputs[a], delta.inputs[0])
        link(sep.outputs[b], delta.inputs[1])
        link(delta.outputs[0], pair.inputs[i])
    coords = node("ShaderNodeVectorMath", -20, 225)
    coords.operation = "ADD"
    link(uv.outputs["Normalized"], coords.inputs[0])
    link(pair.outputs[0], coords.inputs[1])
    warp = node("CompositorNodeMapUV", 220, 440)
    warp.label = "SceneTarget + XY × RefrBumpScale × Alpha"
    link(main.outputs["Image"], warp.inputs["Image"])
    link(coords.outputs[0], warp.inputs["UV"])
    warp.inputs["Extension X"].default_value = "Extend"
    warp.inputs["Extension Y"].default_value = "Extend"
    link(warp.outputs[0], node("NodeGroupOutput", 530, 440).inputs[0])


def _material(base, slot, row, profile, images):
    mat = bpy.data.materials.new("Obsidian Blade | " + slot)
    mat.use_nodes = True
    mat.surface_render_method = "BLENDED"
    mat.node_tree.nodes.clear()
    g = base._Graph(mat.node_tree)
    params = profile["materials"][{"smoke": "ghosty_smoke", "heat": "smoothheatdist", "ember": "ember"}[slot]]
    mat["source_material"] = params["name"]
    inputs = g.node("ShaderNodeAttribute", -1640, 0, attribute_name="FX_Radiance")
    split = g.node("ShaderNodeSeparateXYZ", -1410, 0)
    g.put(split, 0, inputs.outputs["Vector"])
    opacity, tile, _ = split.outputs
    uv = g.node("ShaderNodeTexCoord", -1400, 540).outputs["UV"]
    geo = g.node("ShaderNodeNewGeometry", -730, -410)
    cosine = g.vec("DOT_PRODUCT", geo.outputs["Incoming"], geo.outputs["Normal"], -500, -410)
    weight = g.op("MULTIPLY", cosine, cosine, -300, -410)
    alpha = g.op("MULTIPLY", weight, opacity, -30, -370)
    if slot == "smoke":
        sheet = profile["atlas"]
        cols, rows = sheet["cols"], sheet["rows"]
        idx = g.op("FLOOR", tile, 0, -1180, 200)
        x = g.op("MODULO", idx, cols, -960, 240)
        y = g.op("DIVIDE", idx, cols, -960, 40)
        y = g.op("SUBTRACT", rows-1, g.op("FLOOR", y, 0, -780, 40), -600, 20)
        cell = g.node("ShaderNodeCombineXYZ", -400, 230)
        g.put(cell, "X", x)
        g.put(cell, "Y", y)
        # Half a texel inside each edge of the original 64px cell.
        w, h = images[slot].size
        uv = g.vec("MULTIPLY", uv, (1-cols/w, 1-rows/h, 1), -950, 560)
        uv = g.vec("ADD", uv, (cols/(2*w), rows/(2*h), 0), -740, 540)
        uv = g.vec("ADD", uv, cell.outputs[0], -210, 550)
        uv = g.vec("MULTIPLY", uv, (1/cols, 1/rows, 1), 0, 560)
    tex = g.node("ShaderNodeTexImage", 230, 520, image=images[slot], extension="CLIP")
    g.put(tex, "Vector", uv)
    rgb, coverage = tex.outputs["Color"], tex.outputs["Alpha"]
    if slot == "smoke" and sheet["blend"]:
        # Do not leak into the following variant when the last frame holds.
        frac = g.op("SUBTRACT", tile, idx, -520, -160)
        dx = g.op("LESS_THAN", x, cols-1, -730, 740)
        step = g.vec("SCALE", (1/cols, 0, 0), dx, -390, 780)
        second = g.node("ShaderNodeTexImage", 240, 930, image=images[slot], extension="CLIP")
        g.put(second, "Vector", g.vec("ADD", uv, step, -5, 820))
        mix = g.node("ShaderNodeMixRGB", 570, 830, label="Smoke | Adjacent frames")
        g.put(mix, 0, frac)
        g.put(mix, 1, rgb)
        g.put(mix, 2, second.outputs["Color"])
        rgb = mix.outputs[0]
        change = g.op("SUBTRACT", second.outputs["Alpha"], coverage, 570, -610)
        coverage = g.op("ADD", coverage, g.op("MULTIPLY", change, frac, 750, -610), 940, -500)
    if slot == "heat":
        # Draw only a two-channel displacement field in its own pass. Main
        # viewports get a transparent card and cannot shade a fake lamp disk.
        bump = params["params"]["RefrBumpScale"]
        mat["RefrBumpScale"] = bump
        gate = g.node("ShaderNodeAttribute", -560, -750, attribute_type="VIEW_LAYER",
                      attribute_name="Obsidian_HeatPass")
        alpha = g.op("MULTIPLY", alpha, gate.outputs["Fac"], 260, -530)
        encoded = g.vec("MULTIPLY", rgb, (2, 2, 0), 480, 520)
        encoded = g.vec("ADD", encoded, (0, 0, 1), 720, 490)
        em = g.node("ShaderNodeEmission", 1000, 490)
        g.put(em, "Color", encoded)
        g.put(em, "Strength", g.op("MULTIPLY", alpha, bump, 760, -260))
        surface = em.outputs[0]
    else:
        alpha = g.op("MULTIPLY", alpha, coverage, 560, -180)
        const = params["constants"]
        em = g.node("ShaderNodeEmission", 1000, 340)
        surface = em.outputs[0]
        if slot == "smoke":
            # LightVolumes multiplies the SH terms by vertex color, but
            # ParticlePS adds the material glow after the diffuse pass.
            def field(name, y, output="Vector"):
                return g.node("ShaderNodeAttribute", -1500, y, attribute_name=name).outputs[output]
            normal = g.node("ShaderNodeVectorTransform", -1220, -1570, vector_type="NORMAL",
                            convert_from="WORLD", convert_to="OBJECT")
            # Blender 5.3 has a hidden LightIndex before Vector.
            g.put(normal, "Vector", geo.outputs["Normal"])
            toward = g.vec("DOT_PRODUCT", field("FX_Direction", -1370), normal.outputs[0], -970, -1320)
            toward = g.op("MAXIMUM", toward, 0, -750, -1320)
            direct = g.vec("SCALE", field("FX_Light", -1120), toward, -520, -1120)
            light = g.vec("ADD", direct, field("FX_Ambient", -890), -300, -1040)
            vertex = g.vec("MULTIPLY", field("FX_SmokeColor", -650),
                           tuple(np.asarray(row["color"])/255), -640, -740)
            diffuse = g.vec("MULTIPLY", light, vertex, -50, -1010)
            # PB_GlowParams = pow(2*GlowAmount, 2) in the sampled garage pass.
            power = (2.0*const[11]) ** profile["smokeLighting"]["glowPower"]
            glow = g.op("MULTIPLY", coverage, power, 85, -780)
            glow.node.label = "Smoke | Material glow"
            light = g.vec("ADD", diffuse, glow, 315, -970)
            color = g.vec("MULTIPLY", rgb, tuple(const[:3]), 525, 460)
            g.put(em, "Color", g.vec("MULTIPLY", color, light, 735, -1110))
            g.put(em, "Strength", 1.0)
            # ApplySoftIntersection. The virtual ground follows the rig's
            # local Z=0 so moving the export does not leave the clip behind.
            contact = field("FX_Contact", -1840, "Fac")
            thickness = field("FX_Thickness", -2090, "Fac")
            coord = g.node("ShaderNodeTexCoord", -1510, -2500, object=next(
                o for o in bpy.context.scene.objects if o.type=="ARMATURE"))
            height = g.node("ShaderNodeSeparateXYZ", -1240, -2470)
            g.put(height, 0, coord.outputs["Object"])
            view_z = g.vec("DOT_PRODUCT", geo.outputs["Incoming"], (0,0,1), -1210, -2220)
            near = g.node("ShaderNodeCameraData", -1250, -1720)
            fade = g.op("SUBTRACT", near.outputs["View Z Depth"], 0.2, -960, -1700)
            fade = g.op("MAXIMUM", fade, 0, -750, -1700)
            gap = g.op("DIVIDE", height.outputs["Z"], g.op("MAXIMUM", view_z, 1.e-5, -960, -2200), -750, -2300)
            floor = g.op("MAXIMUM", g.op("MULTIPLY", gap, thickness, -520, -2110), 0, -305, -2100)
            soft = g.op("MINIMUM", contact, fade, -470, -1740)
            alpha = g.op("MULTIPLY", alpha, g.op("MINIMUM", soft, floor, 0, -1800), 980, -420)
        else:
            # Slot 9 is bound, but no verified blend for this shader variant.
            tint = np.asarray(row["color"])/255 * np.asarray(const[:3])
            color = g.vec("MULTIPLY", rgb, tuple(tint), 550, 440)
            glow = g.op("MULTIPLY", coverage, const[11]*row["emissive"], 805, -810)
            g.put(em, "Color", color)
            g.node("ShaderNodeTexImage", 220, 940, label="Source slot 9", image=images["noise"])
            g.put(em, "Strength", g.op("MULTIPLY", alpha, glow, 770, -130))
    clear = g.node("ShaderNodeBsdfTransparent", 1230, 110)
    if slot in ("ember", "heat"):
        mix = g.node("ShaderNodeAddShader", 1480, 350)
        g.put(mix, 0, clear.outputs[0])
        g.put(mix, 1, surface)
    else:
        mix = g.node("ShaderNodeMixShader", 1480, 350)
        g.put(mix, 0, alpha)
        g.put(mix, 1, clear.outputs[0])
        g.put(mix, 2, surface)
    out = g.node("ShaderNodeOutputMaterial", 1740, 370)
    g.put(out, 0, mix.outputs[0])
    return mat

def _light(label, row, location):
    light = bpy.data.lights.new(label, "AREA" if row["area"] else "POINT")
    light.color = [v/255 for v in row["color"]]
    # A photometric proxy, not a measurement of garage exposure.
    light.energy = row["intensity"] * (math.pi if row["area"] else 4*math.pi)
    light.use_custom_distance = True
    light.cutoff_distance = row["radius"]
    light.use_shadow = False
    if row["area"]:
        light.shape = "RECTANGLE"
        light.size = row["width"]
        light.size_y = row["height"]
        light.spread = math.radians(row["fov"])
    else:
        light.shadow_soft_size = .01
    obj = bpy.data.objects.new(label, light)
    obj.location = Vector(location) + Vector(row["offset"])
    if row["area"]:
        obj.rotation_euler.z = math.pi/2
    return obj


def _cycle(scene, rig, action_curves):
    strip = rig.animation_data.nla_tracks["Material_UV_Flow"].strips[0]
    cycles = max(1, math.ceil((scene.frame_end-scene.frame_start)/FRAMES))
    end = scene.frame_start + cycles*FRAMES
    fc, = (f for f in action_curves(strip.action) if f.data_path == '["FX_Time"]')
    fc.keyframe_points[-1].co = (end, cycles*PERIOD)
    fc.update()
    strip.action_frame_end = end
    strip.frame_end = end
    scene.frame_end = end-1


def _mesh(label, frames, material):
    mesh = bpy.data.meshes.new(label)
    quads = np.arange(frames.shape[1]).reshape(-1, 4)
    mesh.from_pydata(frames[0].tolist(), [], quads.tolist())
    mesh.materials.append(material)
    uv = np.tile(np.array([[0,0], [1,0], [1,1], [0,1]], dtype="f"), (len(quads), 1))
    mesh.uv_layers.new().data.foreach_set("uv", uv.ravel())
    corner = np.zeros((len(uv), 3), dtype="f")
    corner[:, :2] = uv*2-1
    mesh.attributes.new("FX_Corner", "FLOAT_VECTOR", "POINT").data.foreach_set("vector", corner.ravel())
    obj = bpy.data.objects.new(label, mesh)
    obj.visible_shadow = False
    return obj


def build(base, rig, textures, load_image, warnings, action_curves):
    scene = bpy.context.scene
    profile = json.loads((DATA/"obsidian_blade.json").read_text(encoding="utf8"))
    images = {s: load_image(textures.get("fx_"+s), "Non-Color" if s in ("heat", "noise") else "sRGB")
              for s in profile["textures"]}
    missing = [s for s, im in images.items() if im is None]
    if missing:
        warnings.append("Obsidian particle textures missing: " + ", ".join(missing))
        return
    rig["Obsidian_SpeedRatio"] = 0.0
    # Garage light submissions put all six point centers 10 m below
    # their helpers (radii <= 1.11 m). Keep the authored attachments for
    # inspection, without spawning inverse-square lights on the armor.
    rig["Obsidian_MountPointLights"] = False
    rig.id_properties_ui("Obsidian_MountPointLights").update(
        description="默认按车库实测，仅裙板面光照到车辆。打开可对照原挂点的六盏点光源，同时影响烟雾")
    rig.id_properties_ui("Obsidian_SpeedRatio").update(
        min=0.0, max=1.0, description="速度比例。超过 0.05 关闭裙板停车层，超过 0.1 再关闭炮罩停车层")
    rig["Obsidian_Start"] = False
    rig.id_properties_ui("Obsidian_Start").update(
        description="从第 1 帧预览停车，延迟 1 秒开始持续发射贴地烟。默认已稳定停车")
    rig.update_tag()
    bpy.context.view_layer.update()
    _cycle(scene, rig, action_curves)
    if hasattr(scene.eevee, "use_taa_reprojection"):
        scene.eevee.use_taa_reprojection = False
    if hasattr(scene, "cycles"):
        scene.cycles.transparent_max_bounces = max(scene.cycles.transparent_max_bounces, 128)
    collection = bpy.data.collections.new("Obsidian Blade | SkinVFX")
    scene.collection.children.link(collection)
    visible = bpy.data.collections.new("Obsidian | Smoke & sparks")
    collection.children.link(visible)
    group, _, active = base._billboards(True, animated_roll=True, prefix="Obsidian Blade")
    materials = {}
    with np.load(DATA/"obsidian_motion.npz", allow_pickle=False) as bank:
        tables = {k: bank[k] for k in ("ground_size", "ground_opacity")}
        tables["phase"] = np.linspace(0., 1., len(tables["ground_size"]))
        color = bank["smoke_color"]
        for spec in profile["groups"]:
            effect, helper = spec["name"], spec["helper"]
            mount = profile["helpers"][helper]
            bone = BONES[mount["part"]]
            rest = rig.data.bones[bone]
            # XML coordinates are offsets from the mounted part. Replace the
            # garage's world position with the vehicle-local measured pivot.
            origin = np.array(mount["bind"])
            if helper in ("VFX_3", "VFX_4"):
                origin = np.array([float(v) for v in mount["position"].split(",")])
            for index, (path, row) in enumerate(profile["nodes"].items()):
                if path.partition("/")[0] != effect:
                    continue
                slot = row["slot"]
                label = f"{helper} | {path}"
                if slot == "light":
                    obj = _light(label, row, origin)
                    if not row["area"]:
                        power = obj.data.energy
                        obj.data.energy = 0.0
                        base._drive(obj.data.driver_add("energy"), rig, f"{power!r} * p",
                                    {"p": "Obsidian_MountPointLights"})
                else:
                    if slot not in materials:
                        materials[slot] = _material(base, slot, row, profile, images)
                    key = helper + "__" + path.replace("/", "__")
                    frames = _frames(row, bank, key, origin, 20000 + index*10 + int(helper[-1]),
                                     profile["atlas"], tables)
                    obj = _mesh(label, frames, materials[slot])
                owner = visible if slot in ("smoke", "ember") else collection
                owner.objects.link(obj)
                obj["source_helper"] = helper
                obj["source_node"] = path
                obj["source_effect"] = profile["prefix"] + effect
                obj["source_origin"] = list(origin)
                obj["speed_range"] = spec["speed"]
                obj.parent, obj.parent_type, obj.parent_bone = rig, "BONE", bone
                obj.matrix_parent_inverse = (rig.matrix_world @ rest.matrix_local @
                                             Matrix.Translation((0, rest.length, 0))).inverted()
                if slot == "light":
                    continue
                base._particle_keys(obj, rig, frames, None, ((), (None,), 0))
                if row["delay"]:
                    _startup(base, obj, rig, frames, row)
                mod = obj.modifiers.new("Obsidian Blade | Particle planes", "NODES")
                mod.node_group = group
                limit = spec["speed"][1]
                if limit:
                    # Preserve the exact float32 boundary used by RNA variables.
                    cond = f"s <= {limit!r}"
                    inputs = dict(s="Obsidian_SpeedRatio")
                    base._drive(base._socket_driver(mod, active), rig, cond, inputs)
    _smoke_modifiers(base, collection, profile, rig, color)
    _heat_pass(scene, collection, visible)
    scene.frame_set(scene.frame_current)
