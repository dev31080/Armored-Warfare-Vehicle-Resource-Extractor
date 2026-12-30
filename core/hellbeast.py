"""Leclerc T4 / S7TH. Bake the four decoded SkinVFX trees for script-free playback.

The data file contains the garage helper transforms, source environment layers,
ParticlesAdvanced settings and decoded particle parameters. The deterministic
sampler and Blender shader are approximations of the native renderer.
"""
from pathlib import Path
import json
import math
import random

import bpy
import numpy as np
from mathutils import Matrix, Vector

# Tubes and Cage both advance U by 0.2 * 0.2 tiles/second. One whole
# texture repeat is the shortest common period of the two effect layers.
PERIOD = 25.0
RATE = 30
FRAMES = int(PERIOD * RATE)
TIMES = np.arange(FRAMES, dtype=float) / RATE
DATA = Path(__file__).resolve().parents[1] / "data" / "hellbeast.json"


def _curve(keys, t, channel=0):
    # Endpoints are quantized normalized bytes. Use the actual knots with
    # linear interpolation. The trailing tangent bytes are retained in data.
    if not keys:
        return 1.0
    return np.interp(t * 255, [k[0] for k in keys], [k[channel + 1] for k in keys]) / 255


def _value(param, rng, emitter=0.0, age=0.0):
    v = param[0] * (1 - rng.random() * param[1])
    if len(param) >= 3:
        v *= _curve(param[2], emitter)
    if len(param) >= 4:
        v *= _curve(param[3], age)
    return v


def _offset(row, rng):
    r = Vector([rng.uniform(-1, 1) if d else 0 for d in row["RandomOffset"]])
    if r.length > 1 and row["OffsetRoundness"]:
        r = r.lerp(r.normalized(), row["OffsetRoundness"])
    return Vector([x + z*y for x, y, z in zip(row["PositionOffset"], row["RandomOffset"], r)])


def _births(row, parent, rng, parent_seed):
    """Spawn each child at the position and time of its own parent particle."""
    master = parent or row
    # All children of one distributor must share the same birth events.
    distributor = random.Random(parent_seed) if parent else rng
    # Continuous Count is the concurrent budget over a nominal lifetime.
    step = master["ParticleLifeTime"][0] / master["Count"][0]
    count = max(1, round(PERIOD / step))
    phase = distributor.random()
    for j in range(count):
        start = PERIOD * (j + phase) / count
        root = _offset(master, distributor)
        if parent is None:
            yield start, root, 0.0
            continue
        # Invisible distributors have independent lifetimes. Their children
        # may finish playing after emission stops (KillParticleWhenParentDies=0).
        duration = _value(parent["ParticleLifeTime"], distributor)
        limit = _value(row["EmitterLifeTime"], rng)
        if not row["Continuous"]:
            yield start, root, 0.0
            continue
        interval = row["ParticleLifeTime"][0] / row["Count"][0]
        t = 0.0
        while t < min(limit or duration, duration) - 1e-7:
            yield start + t, root + _offset(row, rng), t / (limit or duration)
            t += interval


def _focus(angle, azimuth):
    # Native focus starts on helper +Y, tilts around helper +X and then
    # spins around the original +Y. Zero azimuth therefore points toward +Z.
    return Vector((math.sin(angle)*math.sin(azimuth), math.cos(angle),
                   math.sin(angle)*math.cos(azimuth)))


def _vehicle_acceleration(row):
    """Transform S7TH world forces into the neutral vehicle's coordinate frame."""
    # All three garage emitters give R_world_from_vehicle = diag(-1,-1,1).
    # Its transpose converts the captured world acceleration into rig space.
    # Apply once, independently of turret yaw and local launch directions.
    x, y, z = row["Acceleration"]
    return np.array((-x, -y, z), dtype=float)


def _flight(initial, acceleration, resistance, elapsed):
    t = elapsed[:, None]
    if resistance:
        terminal = acceleration / resistance
        velocity = terminal + (initial - terminal) * np.exp(-resistance*t)
        delta = terminal*t + (initial - velocity) / resistance
    else:
        velocity = initial + acceleration*t
        delta = initial*t + acceleration*(t*t/2)
    return delta, velocity


def _launch(motion, birth, start, velocity, inherit):
    # Sample the emitter at birth. The derivative at the actual spawn
    # point includes angular velocity crossed with the offset from the pivot.
    f = (birth * RATE) % FRAMES
    j = int(f)
    a, b = motion[j], motion[(j+1) % FRAMES]
    transform = a + (b-a)*(f-j)
    point = np.append(start, 1.)
    return (transform @ point, transform[:, :3] @ velocity +
            inherit * RATE * ((b-a) @ point))


def _bake(row, parent, origin, rotation, size_scale, seed, motion=None):
    """For one quad, four float3 values store center, extents/time, radiance and deformation."""
    rng = random.Random(seed)
    events = list(_births(row, parent, rng, parent["node"] if parent else None))
    keys = np.zeros((FRAMES, len(events), 4, 3), dtype=np.float32)
    corners, uvs, noise, angles, detail = [], [], [], [], []
    nx, ny, first, variants = row["TextureTiling"][:4]
    grid = np.array([nx + 1, ny + 1])
    speed_axis = Vector((0, 1, 0))
    acc = _vehicle_acceleration(row)
    free = motion is not None and not row["MoveRelEmitter"]
    spark = row.get("slot") == "sparks"
    # The two invisible Turret fireBurster distributors have Facing=2 and
    # a local X tilt. Their children inherit this orientation, but the
    # distributor's own spawn position is still in the helper frame.
    launch = rotation
    if parent and parent["Facing"] == 2:
        launch = rotation @ Matrix.Rotation(math.radians(parent["InitAngles"][0]), 3, "X")
    basis = np.asarray(launch)
    for i, (birth, source, emitter) in enumerate(events):
        life = _value(row["ParticleLifeTime"], rng)
        dt = (TIMES - birth) % PERIOD
        live = dt < life
        elapsed = dt[live]
        phase = elapsed / life
        val = lambda k: _value(row[k], rng, emitter, phase)
        radius = val("Size") * size_scale
        aspect = val("Aspect")
        angle = math.radians(val("FocusAngle"))
        azimuth = math.radians(val("FocusAzimuth"))
        axis = _focus(angle, azimuth)
        # The cone samples solid angle (uniform cosine), not degrees.
        limit = row["EmitAngle"][0]
        portion = val("EmitAngle") / limit if limit else 0.0
        cone = math.acos(max(-1., min(1., 1. + (math.cos(math.radians(limit))-1.) * portion)))
        phi = rng.random() * math.tau
        ray = Vector((math.sin(cone)*math.cos(phi), math.cos(cone), math.sin(cone)*math.sin(phi)))
        initial = basis @ np.array(speed_axis.rotation_difference(axis) @ ray) * val("Speed")
        drag = val("AirResistance")
        start = np.asarray(origin + rotation @ source)
        # Hidden records must not carry an unrelated turn into the next
        # cycle when interpolating the first visible sample.
        keys[:, i, 0] = start
        if free:
            start, initial = _launch(motion, birth, start, initial, row["InheritVelocity"])
        # Gravity and Acceleration are added component-wise in the world
        # frame. Only the launch vector and spawn offset use the helper axes.
        delta, velocity = _flight(initial, acc, drag, elapsed)
        xyz = start + delta
        if free:
            # Keep bone parenting for editing. Undo its animated transform
            # for already airborne particles in this exported action.
            pose = motion[live]
            inv = pose[:, :, :3].transpose(0, 2, 1)
            xyz = np.einsum("nij,nj->ni", inv, xyz - pose[:, :, 3])
            velocity = np.einsum("nij,nj->ni", inv, velocity)
        keys[live, i, 0] = xyz
        # Keep the dead endpoint in place during subframe interpolation.
        end = (np.flatnonzero(live)[np.argmax(elapsed)] + 1) % FRAMES
        keys[end, i, 0] = xyz[np.argmax(elapsed)]
        width = radius * aspect
        if row["ScaleX"][0]:
            width *= val("ScaleX")
        stretch = val("Stretch")
        height = radius
        if spark:
            # The sparks have no shader distortion, so their fourth vector
            # stores directional stretch. Do not extend past the birth point.
            keys[live, i, 3] = np.minimum(elapsed, stretch)[:, None] * velocity
        keys[live, i, 1, 0] = width
        keys[live, i, 1, 1] = height
        keys[live, i, 1, 2] = elapsed
        keys[end, i, 1, 2] = life
        alpha = val("Alpha")
        radiance = alpha * row["EmissiveLighting"]
        if row["shader"]:
            # ParticlesAdvanced ANIM_EMIT maps channel W to the ambient
            # term only. The captured RGB scale is 50/25 or 30/15, with
            # zero diffuse lighting. Keep the random draws in source order.
            x, y, _, w = [_value(p, rng, emitter, phase) for p in row["shader"]]
            radiance = (2.0 * row["EmissiveLighting"]) * w
            keys[live, i, 3, 0] = x
            keys[live, i, 3, 1] = y
            # All six flame definitions have fAlpha=1. ParticleAlphaTest
            # varies the low cutoff from clip[2] to zero; the shader then
            # renormalizes the remaining coverage interval.
            keys[live, i, 3, 2] = alpha
        for c, base in enumerate(row["Color"][0]):
            keys[live, i, 2, c] = (base/255 * radiance * _curve(row["Color"][2], emitter, c)
                                   * _curve(row["Color"][3], phase, c))
        spin = math.radians(row["InitAngles"][1] + row["RandomAngles"][1] * rng.uniform(-1, 1))
        tile = first + rng.randint(0, variants)
        cell = np.array([tile % grid[0], grid[1] - 1 - tile // grid[0]])
        rv = row["randomVec"]
        random_uv = (rng.uniform(*rv[0:2]), rng.uniform(*rv[2:4]), 0)
        secondary = (rng.uniform(*rv[4:6]), rng.uniform(*rv[6:8]), 0)
        for x, y in ((0,0), (1,0), (1,1), (0,1)):
            uvs.append((cell + [x, y]) / grid)
            corners.append((2*x-1-row["PivotX"][0], 2*y-1-row["PivotY"][0], 0))
            angles.append(spin)
            noise.append(random_uv)
            detail.append(secondary)
    return keys.reshape(FRAMES, -1, 3), corners, uvs, angles, noise, detail


class _Graph:
    def __init__(self, tree):
        self.tree = tree

    def node(self, kind, x, y, **attrs):
        n = self.tree.nodes.new(kind)
        n.location = x, y
        for k, v in attrs.items():
            setattr(n, k, v)
        return n

    def put(self, n, key, value):
        if isinstance(value, bpy.types.NodeSocket):
            self.tree.links.new(value, n.inputs[key])
        else:
            n.inputs[key].default_value = value

    def op(self, op, a, b, x, y, vector=False):
        n = self.node("ShaderNodeVectorMath" if vector else "ShaderNodeMath", x, y, operation=op)
        self.put(n, 0, a)
        self.put(n, "Scale" if op == "SCALE" else 1, b)
        return n.outputs["Value" if op == "DOT_PRODUCT" else 0]

    def vec(self, op, a, b, x, y):
        return self.op(op, a, b, x, y, True)


def _billboards(sparks=False, *, animated_roll=False, prefix="Hellbeast", shape_z="travel"):
    """One shared modifier reads the quad records and builds camera-facing geometry.

    The two auxiliary planes keep free-orbit views visible. Squared direction
    cosines weight the three planes and sum to one. In an orthographic render
    only the active camera's XY plane contributes.
    """
    label = "Spark planes" if sparks else "Particle planes"
    group = bpy.data.node_groups.new(prefix + " | " + label, "GeometryNodeTree")
    group.interface.new_socket(name="Geometry", in_out="OUTPUT", socket_type="NodeSocketGeometry")
    group.interface.new_socket(name="Geometry", in_out="INPUT", socket_type="NodeSocketGeometry")
    speed = group.interface.new_socket(name="Travel", in_out="INPUT", socket_type="NodeSocketFloat")
    speed.default_value = 0.0
    enabled = group.interface.new_socket(name="Active", in_out="INPUT", socket_type="NodeSocketBool")
    enabled.default_value = True
    g = _Graph(group)
    src = g.node("NodeGroupInput", -1250, 550)
    output = g.node("NodeGroupOutput", 1930, 200)
    mesh = src.outputs["Geometry"]
    index = g.node("GeometryNodeInputIndex", -1550, 0).outputs[0]
    pos = g.node("GeometryNodeInputPosition", -1250, 300).outputs[0]
    first = g.op("SUBTRACT", index, g.op("MODULO", index, 4, -1350, -100), -1150, -50)

    def sample(j):
        n = g.node("GeometryNodeSampleIndex", -730, 700 - 250*j, data_type="FLOAT_VECTOR", domain="POINT")
        g.put(n, "Geometry", mesh)
        g.put(n, "Value", pos)
        g.put(n, "Index", g.op("ADD", first, j, -950, 700 - 250*j))
        return n.outputs["Value"]

    def attribute(label, y, data_type="FLOAT_VECTOR"):
        n = g.node("GeometryNodeInputNamedAttribute", -650, y, data_type=data_type)
        g.put(n, "Name", label)
        return n.outputs[0]

    def store(geo, label, value, x):
        n = g.node("GeometryNodeStoreNamedAttribute", x, 850, data_type="FLOAT_VECTOR", domain="POINT")
        g.put(n, "Geometry", geo)
        g.put(n, "Name", label)
        g.put(n, "Value", value)
        return n.outputs[0]

    center, shape, tint, deform = [sample(j) for j in range(4)]
    geo = store(mesh, "FX_Radiance", tint, -380)
    geo = store(geo, "FX_Stretch" if sparks else "FX_Deform", deform, -120)
    age = g.node("ShaderNodeSeparateXYZ", -420, 380)
    g.put(age, 0, shape)
    if shape_z == "travel":
        travel = g.op("MULTIPLY", age.outputs["Z"], src.outputs["Travel"], -160, 420)
        center = g.vec("ADD", center, g.vec("SCALE", (0,-1,0), travel, 60, 460), 280, 550)
    elif shape_z in ("opacity", "tile"):
        geo = store(geo, "FX_Shape", shape, 90)
    corner = attribute("FX_Corner", -320)
    if shape_z == "aspect":
        aspect = g.node("ShaderNodeCombineXYZ", -400, -650)
        g.put(aspect, "X", age.outputs["Z"])
        g.put(aspect, "Y", 1.0)
        corner = g.vec("MULTIPLY", corner, aspect.outputs[0], -285, -350)
    delta = corner if sparks else g.vec("MULTIPLY", corner, shape, -360, -200)
    spin = g.node("ShaderNodeVectorRotate", -100, -270, rotation_type="Z_AXIS")
    g.put(spin, "Vector", delta)
    # Velocity-aligned planes use Y for radius and leave X free for per-frame roll.
    g.put(spin, "Angle", age.outputs["X"] if sparks and animated_roll else attribute("FX_Roll", -520, "FLOAT"))
    active = g.node("GeometryNodeInputActiveCamera", -80, -650)
    cam = g.node("GeometryNodeObjectInfo", 160, -650, transform_space="RELATIVE")
    g.put(cam, "Object", active.outputs[0])
    if sparks:
        direction = g.node("ShaderNodeVectorMath", 360, 760, operation="NORMALIZE")
        g.put(direction, 0, deform)
        direction = direction.outputs[0]
    join = g.node("GeometryNodeJoinGeometry", 1510, 150)
    for j, axis in enumerate((None, "X_AXIS", "Y_AXIS")):
        offset = spin.outputs[0]
        y = 300 - j*360
        if axis:
            plane = g.node("ShaderNodeVectorRotate", 430, y, rotation_type=axis)
            g.put(plane, "Vector", offset)
            g.put(plane, "Angle", math.pi / 2)
            offset = plane.outputs[0]
        rotate = g.node("FunctionNodeRotateVector", 710, y)
        g.put(rotate, "Vector", offset)
        g.put(rotate, "Rotation", cam.outputs["Rotation"])
        offset = rotate.outputs[0]
        if sparks:
            # Both square sprite axes are projected onto the velocity.
            # The original random roll still rotates the spark texture.
            along = g.vec("DOT_PRODUCT", offset, direction, 900, y)
            elongation = g.vec("SCALE", deform, along, 1100, y)
            extent = g.vec("SCALE", offset, age.outputs["Y"], 1100, y-160)
            offset = g.vec("ADD", extent, elongation, 1280, y)
        set_pos = g.node("GeometryNodeSetPosition", 1480 if sparks else 1050, y)
        g.put(set_pos, "Geometry", geo)
        g.put(set_pos, "Position", center)
        g.put(set_pos, "Offset", offset)
        g.put(join, "Geometry", set_pos.outputs[0])
    gate = g.node("GeometryNodeSwitch", 1710, 180, input_type="GEOMETRY")
    g.put(gate, "Switch", src.outputs["Active"])
    g.put(gate, "True", join.outputs[0])
    g.put(output, "Geometry", gate.outputs[0])
    if sparks:
        for n in (join, gate, output):
            n.location.x += 380
    return group, speed.identifier, enabled.identifier


def _flame_sample(g, slot, images, material, attr, uv, grid, clip):
    """ParticlesAdvanced, mask 0x94200220. Coordinates in the source are top-down."""
    p = {k: float(v) for k, v in material["params"].items() if "," not in v}
    curve = attr("FX_Deform", -3140, 10)
    unpack = g.node("ShaderNodeSeparateXYZ", -2890, -310)
    g.put(unpack, 0, curve)
    alpha = unpack.outputs["Z"]
    origin = attr("FX_Tile", -3140, 460)
    local = g.vec("SUBTRACT", uv, origin, -2900, 480)
    local = g.vec("MULTIPLY", local, (grid[0], grid[1], 0), -2690, 480)
    center = g.vec("SUBTRACT", local, (.5, .5, 0), -2480, 480)
    # Use the original untiled coordinates for the two deformation reads.
    shift = g.vec("MULTIPLY", curve, (p["deformScrollXspeed"], p["deformScrollYspeed"], 0), -2690, 60)
    offsets = []
    for j, suffix in enumerate(("", "2")):
        y = 960 - j * 850
        scale = p["deformScale" + str(j + 1)]
        field = g.vec("MULTIPLY", center, (scale, -scale, 0), -2220, y)
        mult = p["deformSecSpeedMult"] if j else 1.0
        flow = g.vec("SCALE", shift, mult, -2220, y-230)
        field = g.vec("ADD", field, flow, -1990, y)
        random = attr("FX_Random" + suffix, -2220, y-465)
        start = (.75, 1., 0) if j else (.5, .5, 0)
        base = g.vec("ADD", random, start, -1990, y-300)
        field = g.vec("ADD", field, base, -1770, y)
        field = g.vec("MULTIPLY", field, (1, -1, 0), -1550, y)
        sampler = g.node("ShaderNodeTexImage", -1320, y, image=images["deform"], extension="REPEAT")
        g.put(sampler, "Vector", field)
        offsets.append(g.vec("SCALE", sampler.outputs["Color"], p["DeformAmount"+suffix], -1010, y))
    combined = g.vec("ADD", *offsets, -800, 680)
    # The original subtracts the common midlevel once after both samples.
    delta = g.vec("SUBTRACT", combined, (p["DeformMidlevel"],)*3, -580, 680)
    delta = g.vec("MULTIPLY", delta, (2, -2, 0), -360, 680)
    sample_uv = g.vec("ADD", uv, delta, -145, 680)
    tex = g.node("ShaderNodeTexImage", 75, 960, image=images[slot], extension="CLIP")
    g.put(tex, "Vector", sample_uv)

    # GetDiffuseMap attenuates the deformed atlas edge and the original
    # quad edge separately. An out-of-range sample has zero coverage.
    radial = g.node("ShaderNodeVectorMath", 75, 455, operation="DISTANCE")
    g.put(radial, 0, sample_uv)
    g.put(radial, 1, (.5, .5, 0))
    distance = g.op("MULTIPLY", radial.outputs["Value"], 2., 310, 420)
    fade = g.op("SUBTRACT", 1., distance, 515, 420)
    fade = g.op("MULTIPLY", fade, p["deformSafeZoneSize"], 720, 420)
    fade.node.use_clamp = True
    fade = g.op("POWER", fade, p["deformSafeZoneSoftness"], 925, 420)
    edges = g.node("ShaderNodeSeparateXYZ", -610, -240)
    g.put(edges, 0, center)
    extent = g.op("MAXIMUM", g.op("ABSOLUTE", edges.outputs[0], 0, -390, -180),
                  g.op("ABSOLUTE", edges.outputs[1], 0, -390, -375), -180, -210)
    edge = g.op("POWER", g.op("MULTIPLY", extent, 2.05, 45, -210), 3., 260, -210)
    edge = g.op("SUBTRACT", 1., edge, 475, -210)
    edge.node.use_clamp = True
    coverage = g.op("MULTIPLY", tex.outputs["Alpha"], fade, 1150, 635)
    coverage = g.op("MULTIPLY", coverage, edge, 1370, 635)
    coverage.node.label = "Fire | Atlas coverage"

    # AlphaClip.z is clamped to [0.001, 1-min] for these profiles.
    cutoff = g.op("SUBTRACT", 1., alpha, 695, -510)
    cutoff = g.op("MULTIPLY", cutoff, clip[2], 905, -510)
    width = g.op("SUBTRACT", 1., cutoff, 1120, -545)
    width = g.op("MAXIMUM", width, .001, 1330, -545)
    scale = g.op("DIVIDE", alpha, width, 1550, -590)
    visible = g.op("SUBTRACT", coverage, cutoff, 1570, -330)
    opacity = g.op("MULTIPLY", visible, scale, 1790, -330)
    opacity.node.use_clamp = True
    opacity.node.label = "Fire | Particle alpha"
    return tex.outputs["Color"], coverage, opacity


def _flame_light(g, texel, coverage, tint, geo, material):
    # LightVolumes.cfib: only SumLight((0,0,.5,.5), ambient) remains
    # when DiffuseLighting and DiffuseBacklighting are both zero.
    upward = g.vec("DOT_PRODUCT", geo.outputs["Normal"], (0, 0, 1), 975, 30)
    upward = g.op("MAXIMUM", upward, 0., 1180, 30)
    directional = g.op("MULTIPLY", upward, .25, 1390, 30)
    lighting = g.op("ADD", .5 + .25*(.5-.25), directional, 1600, 30)
    direct = g.vec("MULTIPLY", texel, tint, 1590, 1000)
    diffuse = g.vec("SCALE", direct, lighting, 1820, 1000)
    # Add the independent material term after vertex illumination. Neither
    # shader uses the lookup texture, an emission mask, or lowspec scaling.
    exponent = float(material["params"]["diffuseToGlowPow"])
    power = (2. * float(material["settings"]["GlowAmount"])) ** 2
    channels = g.node("ShaderNodeSeparateXYZ", 910, 1250)
    g.put(channels, 0, texel)
    rgb = g.node("ShaderNodeCombineXYZ", 1360, 1510)
    for j in range(3):
        g.put(rgb, j, g.op("POWER", channels.outputs[j], exponent, 1120, 1640-185*j))
    glow = g.op("MULTIPLY", coverage, power, 1590, 1280)
    glow.node.label = "Fire | Material glow"
    emission = g.vec("SCALE", rgb.outputs[0], glow, 1830, 1410)
    return g.vec("ADD", diffuse, emission, 2070, 1110)


def _sprite(slot, images, materials, row):
    mat = bpy.data.materials.new("Hellbeast | " + slot)
    mat.use_nodes = True
    mat.surface_render_method = "BLENDED"
    mat.node_tree.nodes.clear()
    g = _Graph(mat.node_tree)

    def attr(name, x, y):
        return g.node("ShaderNodeAttribute", x, y, attribute_name=name).outputs["Vector"]

    flame = slot in materials
    uv = g.node("ShaderNodeTexCoord", -3420 if flame else -50, 700).outputs["UV"]
    geo = g.node("ShaderNodeNewGeometry", 660, 10)
    tint = attr("FX_Radiance", 1350 if flame else 480, 970)
    if flame:
        grid = tuple(1+n for n in row["TextureTiling"][:2])
        texel, coverage, alpha = _flame_sample(g, slot, images, materials[slot], attr, uv, grid, row["clip"])
        color = _flame_light(g, texel, coverage, tint, geo, materials[slot])
    else:
        tex = g.node("ShaderNodeTexImage", 210, 550, image=images[slot], extension="CLIP")
        g.put(tex, "Vector", uv)
        color = g.vec("MULTIPLY", tex.outputs["Color"], tint, 785, 640)
        alpha = tex.outputs["Alpha"]
    x = 1960 if flame else 960
    weight = g.vec("DOT_PRODUCT", geo.outputs["Incoming"], geo.outputs["Normal"], x, -70)
    weight = g.op("MULTIPLY", weight, weight, x+225, -70)
    opacity = g.op("MULTIPLY", alpha, weight, x+450, -70)
    emission = g.node("ShaderNodeEmission", x+690, 485)
    g.put(emission, "Color", color)
    g.put(emission, "Strength", opacity)
    clear = g.node("ShaderNodeBsdfTransparent", x+690, 215)
    add = g.node("ShaderNodeAddShader", x+915, 410)
    g.put(add, 0, clear.outputs[0])
    g.put(add, 1, emission.outputs[0])
    out = g.node("ShaderNodeOutputMaterial", x+1130, 410)
    g.put(out, "Surface", add.outputs[0])
    return mat


def _drive(fcurve, rig, expr, variables):
    drv = fcurve.driver
    drv.type = "SCRIPTED"
    for name, prop in variables.items():
        var = drv.variables.new()
        var.name = name
        var.type = "SINGLE_PROP"
        target = var.targets[0]
        if prop.startswith("render."):
            target.id_type = "SCENE"
            target.id = bpy.context.scene
            target.data_path = prop
        else:
            target.id = rig
            target.data_path = f'["{prop}"]'
    drv.expression = expr


def _socket_driver(mod, key):
    if hasattr(getattr(mod, "properties", None), "inputs"):
        return getattr(mod.properties.inputs, key).driver_add("value")
    return mod.driver_add(f'["{key}"]')


def _placement(data, helper, rig):
    if helper in data["tracks"]:
        spec = data["tracks"][helper]
        wheel = spec["part"]["name"]
        bone = "WheelMove/" + wheel
        tgt = rig.data.bones[bone].head_local.copy()
        tread = "tread_left" if spec["part"]["component"] == "leftTread" else "tread_right"
        track = next(o for o in bpy.context.scene.objects if o.type == "MESH" and not o.hide_render
                     and o.name.partition(" | ")[0] == tread)
        # No terrain contacts in the garage. Project the named wheel onto
        # the lower run of its actual track, not the tail of the track mesh.
        tgt.z = min((track.matrix_world @ v.co).z for v in track.data.vertices)
        tgt += Vector([float(spec["wheel"]["offset_"+a]) for a in "xyz"])
        return bone, tgt, Matrix.Identity(3), float(spec["layer"]["minPowerSizeScale"])
    anchor = data["helpers"][helper]
    local = np.asarray(anchor["matrix"]).reshape(3, 4)
    basis = Matrix([*anchor["parentTM"], (0,0,0,1)]) @ Matrix([*local, (0,0,0,1)])
    return anchor["bone"], basis.translation, basis.to_3x3(), 1.0


def _loop(scene, rig, action_curves):
    # Blender includes both playback endpoints. Keep the matching endpoint
    # in the action, one frame outside the playback range, to avoid a hold.
    tracks = rig.animation_data.nla_tracks
    strip = tracks["Material_UV_Flow"].strips[0]
    cycles = max(1, math.ceil((scene.frame_end-scene.frame_start+1) / FRAMES))
    end = scene.frame_start + cycles*FRAMES
    curve, = (fc for fc in action_curves(strip.action) if fc.data_path == '["FX_Time"]')
    curve.keyframe_points[-1].co = (end, cycles*PERIOD)
    curve.update()
    strip.action_frame_end = end
    strip.frame_end = end
    scene.frame_end = end - 1


def _turn_selector(driver, rig, turns):
    """Choose the matching trajectories from the live NLA switches.

    Bit 0 disables the first yaw, bit 1 the second. A solo FX track, a
    missing strip or retimed animation must not replay the original yaw.
    """
    def read(name, path, fallback=1):
        var = driver.variables.new()
        var.name = name
        var.type = "SINGLE_PROP"
        target = var.targets[0]
        target.id = rig
        target.data_path = path
        target.use_fallback_value = True
        target.fallback_value = fallback

    ad = rig.animation_data
    flow = ad.nla_tracks["Material_UV_Flow"]
    read("on", "animation_data.use_nla", 0)
    read("solo", flow.path_from_id("is_solo"))
    read("fm", flow.path_from_id("mute"))
    read("fs", flow.strips[0].path_from_id("mute"))
    off = []
    for prefix, track in zip(("l", "r"), turns):
        strip = track.strips[0]
        read(prefix, track.path_from_id("mute"))
        read(prefix+"s", strip.path_from_id("mute"))
        read(prefix+"a", strip.path_from_id("use_animated_influence"))
        read(prefix+"b", strip.path_from_id("use_animated_time"))
        read(prefix+"i", strip.path_from_id("frame_start"), -1)
        read(prefix+"o", strip.path_from_id("frame_end"), -1)
        off.append(f"({prefix}+{prefix}s+{prefix}a+{prefix}b>0 or "
                   f"{prefix}i!={strip.frame_start:g} or {prefix}o!={strip.frame_end:g})")
    return (f"({off[0]}+2*{off[1]} if on>solo+fm+fs and fps=={RATE}*fps_base else 3)")


def _clock(keys, rig, turns=(), tail=0, frame_count=FRAMES):
    # Blender accumulates absolute-key times in float steps of 0.1.
    # Reading key.frame avoids sampling the next birth early near frame 750.
    # Round the NLA input to a thousandth of a frame before fps conversion.
    fc = keys.driver_add("eval_time")
    clock = f"fmod(floor(t*{RATE*1000}+0.5)*{RATE*0.01}*fps_base/fps,{frame_count*10})"
    _drive(fc, rig, clock,
           dict(t="FX_Time", fps="render.fps", fps_base="render.fps_base"))
    indices = list(range(frame_count+1))
    if turns:
        # Each short bank uses its own clock range. Jump back to the shared
        # timeline only after every particle born during the turn has died.
        selector = _turn_selector(fc.driver, rig, turns)
        stride = frame_count+1
        fc.driver.expression = f"{clock}+({stride*10}*{selector} if {clock}<{tail*10} else 0)"
        for mask in (1, 2, 3):
            indices.extend(range(mask*stride, mask*stride+tail+1))
    points = fc.keyframe_points
    points.add(len(keys.key_blocks) - len(points))
    times = np.array([(i*10, k.frame) for i, k in zip(indices, keys.key_blocks)], dtype="f")
    points.foreach_set("co", times.ravel())
    for point in points:
        point.interpolation = "LINEAR"
    fc.update()


def _turret_motion(scene, rig):
    # Only the two original yaw clips animate this emitter. Read the actual
    # pose including the bind rotation and pivot, then isolate each clip.
    tracks = rig.animation_data.nla_tracks
    turns = tuple(tracks.get(name) for name in ("Turret_Left_45", "Turret_Right_45"))
    if any(not t or len(t.strips) != 1 for t in turns):
        return (), (None,), 0
    still = np.tile(np.eye(4)[:3], (FRAMES, 1, 1))
    motion = still.copy()
    spans = []
    saved = scene.frame_current
    inv = rig.data.bones["Turret"].matrix_local.inverted()
    try:
        for track in turns:
            strip = track.strips[0]
            first, end = math.floor(strip.frame_start), math.ceil(strip.frame_end)+1
            spans.append(slice(first-scene.frame_start, end-scene.frame_start))
            for frame in range(first, end):
                scene.frame_set(frame)
                pose = rig.pose.bones["Turret"].matrix @ inv
                motion[frame - scene.frame_start] = np.array(pose)[:3]
    finally:
        scene.frame_set(saved)
    right, left = motion.copy(), motion.copy()
    right[spans[0]] = still[spans[0]]
    left[spans[1]] = still[spans[1]]
    return turns, (motion, right, left, None), max(s.stop for s in spans)


def _particle_keys(obj, rig, frames, bake_args, turn_data):
    turns, motions, end = turn_data
    obj.shape_key_add(name="Start").interpolation = "KEY_LINEAR"
    keys = obj.data.shape_keys
    keys.use_relative = False

    def add(label, data):
        key = obj.shape_key_add(name=label, from_mix=False)
        key.interpolation = "KEY_LINEAR"
        key.data.foreach_set("co", data.ravel())

    count = len(frames)
    for frame in range(1, count+1):
        add(str(frame), frames[frame % count])
    tail = 0
    if turns:
        # A left-turn particle can still be in flight when the right turn
        # starts. Generate both individual paths and an entirely stationary
        # path, using exactly the same birth times and random values.
        life = bake_args[0]["ParticleLifeTime"][0]
        tail = min(FRAMES-1, end + math.ceil(life * RATE) + 1)
        for label, motion in zip(("Right only", "Left only", "No yaw"), motions[1:]):
            alt = _bake(*bake_args, motion)[0]
            for i in range(tail+1):
                add(f"{label} {i+1}", alt[i])
            del alt
    _clock(keys, rig, turns, tail, count)


def build(rig, textures, load_image, warnings, action_curves):
    scene = bpy.context.scene
    # History rejection in the moving EEVEE viewport removes subpixel
    # spark details. Disable it only in this generated S7TH scene.
    if hasattr(scene.eevee, "use_taa_reprojection"):
        scene.eevee.use_taa_reprojection = False
    data = json.loads(DATA.read_text(encoding="utf8"))
    images = {s: load_image(textures.get("fx_"+s), "Non-Color" if s in {"fire", "deform"} else "sRGB")
              for s in data["textures"]}
    missing = [s for s, im in images.items() if im is None]
    if missing:
        warnings.append("S7TH particle textures missing: " + ", ".join(missing))
        return
    coll = bpy.data.collections.new("Hellbeast | SkinVFX")
    scene.collection.children.link(coll)
    if hasattr(scene, "cycles"):
        scene.cycles.transparent_max_bounces = max(scene.cycles.transparent_max_bounces, 128)
    for key, default, label in (
            ("Hellbeast_Tracks", 2.5, "履带火焰预览速度 (m/s)。0 停车关闭，2.5 演示拖焰"),
            ("Hellbeast_SpeedRatio", 0.0, "车体和炮塔附加特效速度输入。超过 0.16 时只保留独立火星")):
        rig[key] = default
        rig.id_properties_ui(key).update(min=0.0, soft_max=10.0 if key.endswith("Tracks") else 1.0,
                                         description=label)
    # Refresh the evaluated rig before dependency-graph construction so
    # both newly added properties resolve for every batch on first use.
    rig.update_tag()
    bpy.context.view_layer.update()
    _loop(scene, rig, action_curves)
    turret_motion = _turret_motion(scene, rig)
    planes = {spark: _billboards(spark) for spark in (False, True)}
    params = {n["node"]: {**data["defaults"], **n} for n in data["nodes"]}
    materials = {}
    for i, (path, row) in enumerate(params.items()):
        if "slot" not in row:
            continue
        effect = path.partition("/")[0]
        parent = params[path.rsplit("/", 1)[0]] if row["SpawnIndirection"] else None
        track = effect == "BurningTracks"
        for j, source in enumerate(data["tracks"] if track else (effect,)):
            helper = source if track else data["helpers"][effect]["helper"]
            bone, origin, rotation, scale = _placement(data, source, rig)
            slot = row["slot"]
            if slot not in materials:
                materials[slot] = _sprite(slot, images, data["materials"], row)
            group, travel, gate = planes[slot == "sparks"]
            label = f"{effect} | {helper} | {slot} {i:02}"
            turn_data = turret_motion if bone == "Turret" and not row["MoveRelEmitter"] else ((), (None,), 0)
            bake_args = (row, parent, origin, rotation, scale, 0x57_0000 + 10*i + j)
            frames, corners, uvs, angles, noise, detail = _bake(*bake_args, turn_data[1][0])
            mesh = bpy.data.meshes.new(label)
            mesh.from_pydata(frames[0].tolist(), [], np.arange(len(uvs)).reshape(-1, 4).tolist())
            mesh.materials.append(materials[slot])
            uv = mesh.uv_layers.new()
            uv.data.foreach_set("uv", np.asarray(uvs, dtype="f").ravel())
            for key, values in (("FX_Corner", corners), ("FX_Random", noise), ("FX_Random2", detail),
                                ("FX_Tile", [(u,v,0) for u,v in uvs[::4] for _ in range(4)])):
                attr = mesh.attributes.new(key, "FLOAT_VECTOR", "POINT")
                attr.data.foreach_set("vector", np.asarray(values, dtype="f").ravel())
            mesh.attributes.new("FX_Roll", "FLOAT", "POINT").data.foreach_set("value", angles)
            obj = bpy.data.objects.new(label, mesh)
            coll.objects.link(obj)
            obj["source_effect"] = data["prefix"] + effect
            obj["source_node"] = path
            obj["source_helper"] = helper
            obj["source_origin"] = list(origin)
            obj["placement"] = "wheel projected to track contact" if track else "verified helper bind transform"
            obj.visible_shadow = False
            obj.parent, obj.parent_type, obj.parent_bone = rig, "BONE", bone
            rest = rig.data.bones[bone]
            obj.matrix_parent_inverse = (rig.matrix_world @ rest.matrix_local @
                                         Matrix.Translation((0, rest.length, 0))).inverted()
            _particle_keys(obj, rig, frames, bake_args, turn_data)
            mod = obj.modifiers.new("Particle planes", "NODES")
            mod.node_group = group
            if track:
                threshold = float(data["tracks"][source]["layer"]["minSpeed"])
                _drive(_socket_driver(mod, travel), rig, "s", dict(s="Hellbeast_Tracks"))
                _drive(_socket_driver(mod, gate), rig, f"s >= {threshold}", dict(s="Hellbeast_Tracks"))
            else:
                limit = data["helpers"][effect]["speed_range"][1]
                if limit:
                    _drive(_socket_driver(mod, gate), rig, f"s <= {limit:.8g}",
                           dict(s="Hellbeast_SpeedRatio"))
    scene.frame_set(scene.frame_current)
