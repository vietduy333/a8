"""
build_roller_croc.py
======================================================================
Automated Blender Python (bpy) pipeline to generate the 3D game asset:
"Cá Sấu Xe Lu — Nằm Sát, Đơn Giản (CHR_RollerCroc)"

Blender Version Target: Blender 5.x (tested on Blender 5.3.0)
Coordinate System:
  - In Blender: Z-Up, -Y Forward (nose & roller toward -Y, tail toward +Y,
    spikes toward +Z, symmetric across X=0, +X = Left/_L, -X = Right/_R).
  - In glTF 2.0 export (export_yup=True): +Y Up, +Z Forward, 1 Unit = 1 Meter.

Outputs (saved in the directory of this script):
  1. roller_croc.blend
  2. roller_croc.glb
  3. preview_3_4.png (1280x1280)
  4. preview_turnaround.png (2400x1600, 6 views matching anh1.png)
"""

import os
import math
import json
import struct
import tempfile
import bpy
import bmesh
from mathutils import Vector, Matrix
from mathutils.bvhtree import BVHTree
import numpy as np


# ==============================================================================
# 0. CONFIGURATION & CONSTANTS
# ==============================================================================
OUTPUT_DIR = os.path.dirname(os.path.abspath(__file__))
BLEND_PATH = os.path.join(OUTPUT_DIR, "roller_croc.blend")
GLB_PATH = os.path.join(OUTPUT_DIR, "roller_croc.glb")
PREVIEW_3_4_PATH = os.path.join(OUTPUT_DIR, "preview_3_4.png")
PREVIEW_TURN_PATH = os.path.join(OUTPUT_DIR, "preview_turnaround.png")

# Key geometric anchors (Blender Z-Up, -Y Forward)
ROLLER_Y = -0.380
ROLLER_Z = 0.190
ROLLER_RADIUS = 0.190
ROLLER_HALF_W = 0.310       # Drum width = 0.620 m
AXLE_HALF_W = 0.440         # Total width across axle tips = 0.880 m
AXLE_RADIUS = 0.046
PAW_INNER_X = 0.320         # 0.010 m clearance from steel drum (0.310 m)
PAW_OUTER_X = 0.422         # After Subsurf (~0.418), axle protrudes ~0.022 m (spec: 0.015-0.025 m)
REAR_FOOT_X = 0.260         # Distance between foot centers = 0.520 m
REAR_FOOT_Y = 0.250         # glTF Z = -0.250 m

# Exact color palette (sRGB HEX, Roughness, Metallic)
COLORS = {
    "Mat_BodyBlack":   ("#1E1E22", 0.82, 0.00),
    "Mat_BellyGray":   ("#37373C", 0.85, 0.00),
    "Mat_SpikesRed":   ("#D32F2F", 0.78, 0.00),
    "Mat_AmberYellow": ("#FFC107", 0.70, 0.00),
    "Mat_PupilBlack":  ("#111114", 0.50, 0.00),
    "Mat_RollerSteel": ("#9E9FA3", 0.45, 0.55),
    "Mat_TeethWhite":  ("#F5F5F5", 0.65, 0.00),
}
BG_HEX = "#F8F4E6"


# ==============================================================================
# 1. COLOR CONVERSION (EXACT IEC 61966-2-1 sRGB HEX -> LINEAR RGB)
# ==============================================================================
def srgb_channel_to_linear(c: float) -> float:
    if c <= 0.04045:
        return c / 12.92
    return ((c + 0.055) / 1.055) ** 2.4


def hex_to_srgb_rgb(hex_str: str):
    h = hex_str.lstrip("#")
    return (
        int(h[0:2], 16) / 255.0,
        int(h[2:4], 16) / 255.0,
        int(h[4:6], 16) / 255.0,
    )


def hex_to_linear_rgba(hex_str: str):
    sr, sg, sb = hex_to_srgb_rgb(hex_str)
    return (
        srgb_channel_to_linear(sr),
        srgb_channel_to_linear(sg),
        srgb_channel_to_linear(sb),
        1.0,
    )


def create_materials():
    mats = {}
    for name, (hex_col, roughness, metallic) in COLORS.items():
        mat = bpy.data.materials.new(name=name)
        nt = getattr(mat, "node_tree", None)
        if nt is None:
            mat.use_nodes = True
            nt = mat.node_tree

        bsdf = None
        for node in nt.nodes:
            if node.type == "BSDF_PRINCIPLED":
                bsdf = node
                break
        if bsdf is None:
            nt.nodes.clear()
            bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
            out = nt.nodes.new("ShaderNodeOutputMaterial")
            nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])

        bsdf.inputs["Base Color"].default_value = hex_to_linear_rgba(hex_col)
        bsdf.inputs["Roughness"].default_value = roughness
        bsdf.inputs["Metallic"].default_value = metallic
        if "Specular IOR Level" in bsdf.inputs:
            bsdf.inputs["Specular IOR Level"].default_value = 0.22 if metallic == 0.0 else 0.50

        # Disable Double-Sided for clean glTF 2.0 export (doubleSided: false)
        mat.use_backface_culling = True
        mats[name] = mat
    return mats


# ==============================================================================
# 2. SCENE & GEOMETRY HELPERS
# ==============================================================================
def clear_scene():
    bpy.ops.wm.read_factory_settings(use_empty=True)


def get_or_create_collection(name: str, parent=None):
    if name in bpy.data.collections:
        return bpy.data.collections[name]
    col = bpy.data.collections.new(name)
    if parent is None:
        bpy.context.scene.collection.children.link(col)
    else:
        parent.children.link(col)
    return col


def link_object(obj, col):
    for c in list(obj.users_collection):
        c.objects.unlink(obj)
    col.objects.link(obj)


def set_smooth_shading(mesh):
    mesh.polygons.foreach_set("use_smooth", [True] * len(mesh.polygons))
    mesh.update()


def clean_mesh_object(obj, merge_dist=0.0001):
    """Apply all modifiers, merge by distance, delete loose geometry, recalc outside normals."""
    bpy.ops.object.select_all(action="DESELECT")
    obj.select_set(True)
    bpy.context.view_layer.objects.active = obj

    for mod in list(obj.modifiers):
        bpy.ops.object.modifier_apply(modifier=mod.name)

    bm = bmesh.new()
    bm.from_mesh(obj.data)
    bmesh.ops.remove_doubles(bm, verts=bm.verts[:], dist=merge_dist)

    loose_verts = [v for v in bm.verts if len(v.link_faces) == 0]
    if loose_verts:
        bmesh.ops.delete(bm, geom=loose_verts, context="VERTS")
    loose_edges = [e for e in bm.edges if len(e.link_faces) == 0]
    if loose_edges:
        bmesh.ops.delete(bm, geom=loose_edges, context="EDGES")

    bmesh.ops.recalc_face_normals(bm, faces=bm.faces[:])
    bm.to_mesh(obj.data)
    bm.free()

    set_smooth_shading(obj.data)


def smoothstep(edge0, edge1, x):
    if edge1 == edge0:
        return 0.0
    t = max(0.0, min(1.0, (x - edge0) / (edge1 - edge0)))
    return t * t * (3.0 - 2.0 * t)


def roller_top_z(y: float) -> float:
    dy = y - ROLLER_Y
    if abs(dy) >= ROLLER_RADIUS:
        return -1.0
    return ROLLER_Z + math.sqrt(max(0.0, ROLLER_RADIUS * ROLLER_RADIUS - dy * dy))


def enforce_roller_clearance(obj, max_embed=0.002):
    """Push any vertex of Body_Geo/Belly_Geo above/near the roller drum so embed <= max_embed."""
    bm = bmesh.new()
    bm.from_mesh(obj.data)
    min_r = ROLLER_RADIUS - max_embed
    for v in bm.verts:
        if abs(v.co.x) < ROLLER_HALF_W + 0.006:
            dy = v.co.y - ROLLER_Y
            dz = v.co.z - ROLLER_Z
            dist = math.hypot(dy, dz)
            if dist < min_r and dist > 1e-6:
                scale = min_r / dist
                v.co.y = ROLLER_Y + dy * scale
                v.co.z = ROLLER_Z + dz * scale
            rt = roller_top_z(v.co.y)
            if rt > 0.0 and v.co.z < rt - max_embed:
                v.co.z = rt - max_embed
    bm.to_mesh(obj.data)
    bm.free()
    obj.data.update()


# ==============================================================================
# 3. DETERMINISTIC ALL-QUAD BUILDERS (ZERO N-GONS, ZERO TRIANGLES, WATERTIGHT)
# ==============================================================================
def build_half_loft_mesh(bm, rings, cap_front=True, cap_back=True, front_bulge=-0.015, back_bulge=0.016):
    """Build +X half-loft with pure-quad end caps on X=0 (Mirror-ready)."""
    n_rings = len(rings)
    n_pts = len(rings[0])
    assert n_pts >= 5

    bm_rings = [[bm.verts.new(p) for p in ring] for ring in rings]

    for r in range(n_rings - 1):
        r0, r1 = bm_rings[r], bm_rings[r + 1]
        for k in range(n_pts - 1):
            bm.faces.new((r0[k], r0[k + 1], r1[k + 1], r1[k]))

    def add_quad_cap(v_ring, flip: bool, offset_y: float):
        N = len(v_ring) - 1
        M = N - 3
        top_co = v_ring[0].co
        bot_co = v_ring[N].co
        mid_verts = []
        for i in range(1, M + 1):
            t = i / (M + 1)
            co = top_co.lerp(bot_co, t)
            bulge = math.sin(math.pi * t) * offset_y
            mid_verts.append(bm.verts.new(Vector((0.0, co.y + bulge, co.z))))

        quads = [(v_ring[0], v_ring[1], v_ring[2], mid_verts[0])]
        for i in range(1, M):
            quads.append((mid_verts[i - 1], v_ring[i + 1], v_ring[i + 2], mid_verts[i]))
        quads.append((mid_verts[M - 1], v_ring[N - 2], v_ring[N - 1], v_ring[N]))

        for q in quads:
            bm.faces.new(tuple(reversed(q)) if flip else q)

    if cap_front:
        add_quad_cap(bm_rings[0], flip=True, offset_y=front_bulge)
    if cap_back:
        add_quad_cap(bm_rings[-1], flip=False, offset_y=back_bulge)


def add_even_loop_quad_cap(bm, v_ring, flip=False, mat_idx=0, dome_offset=None):
    """Deterministic 100% ALL-QUAD watertight cap for any even-length closed loop N >= 6."""
    n = len(v_ring)
    assert n >= 6 and n % 2 == 0
    h = n // 2

    def make_face(verts):
        f = bm.faces.new(tuple(reversed(verts)) if flip else verts)
        f.material_index = mat_idx
        return f

    if h == 3:
        make_face((v_ring[0], v_ring[1], v_ring[2], v_ring[3]))
        make_face((v_ring[3], v_ring[4], v_ring[5], v_ring[0]))
        return

    m = h - 3
    v0_co, vh_co = v_ring[0].co, v_ring[h].co
    p_verts = []
    for i in range(1, m + 1):
        t = i / (m + 1)
        co = v0_co.lerp(vh_co, t)
        if dome_offset is not None:
            co = co + dome_offset * math.sin(math.pi * t)
        p_verts.append(bm.verts.new(co))

    make_face((v_ring[0], v_ring[1], v_ring[2], p_verts[0]))
    for i in range(1, m):
        make_face((p_verts[i - 1], v_ring[i + 1], v_ring[i + 2], p_verts[i]))
    make_face((p_verts[m - 1], v_ring[h - 2], v_ring[h - 1], v_ring[h]))

    make_face((v_ring[0], p_verts[0], v_ring[n - 2], v_ring[n - 1]))
    for i in range(1, m):
        make_face((p_verts[i - 1], p_verts[i], v_ring[n - 2 - i], v_ring[n - 1 - i]))
    make_face((p_verts[m - 1], v_ring[h], v_ring[h + 1], v_ring[h + 2]))


def build_closed_tube_mesh(bm, rings, cap_start=True, cap_end=True, mat_idx=0, start_dome=None, end_dome=None):
    """Full 360-degree closed all-quad tube (even segment count N >= 6)."""
    n_rings = len(rings)
    n_seg = len(rings[0])
    assert n_seg % 2 == 0 and n_seg >= 6

    bm_rings = [[bm.verts.new(p) for p in ring] for ring in rings]
    for r in range(n_rings - 1):
        r0, r1 = bm_rings[r], bm_rings[r + 1]
        for k in range(n_seg):
            kn = (k + 1) % n_seg
            f = bm.faces.new((r0[k], r0[kn], r1[kn], r1[k]))
            f.material_index = mat_idx

    if cap_start:
        add_even_loop_quad_cap(bm, bm_rings[0], flip=True, mat_idx=mat_idx, dome_offset=start_dome)
    if cap_end:
        add_even_loop_quad_cap(bm, bm_rings[-1], flip=False, mat_idx=mat_idx, dome_offset=end_dome)


# ==============================================================================
# 4. BODY_GEO (HEAD, SNOUT, TORSO, TAIL + CHUNKY ARMS & SEAMLESS REAR LEGS)
# ==============================================================================
def eval_body_profile(y: float):
    """
    Returns (z_bot, z_top, half_w, power_top, power_bot) along spine Y in [-0.85, +0.945].
    Calibrated tightly against anh1.png & anh2.png:
      - Chunky rounded snout with clear upper lip overhang above gray lower jaw
      - Prominent rounded twin brow domes & angry overhanging eyelid shelf
      - Plump wide low-slung torso (~0.58 m wide) & gently upturned rounded tail tip
    """
    keys = [
        # (y,     z_bot, z_top, half_w, p_top, p_bot)
        (-0.848, 0.450, 0.515, 0.088, 2.3, 2.2),  # Plump rounded snout tip
        (-0.800, 0.436, 0.556, 0.146, 2.3, 2.2),  # Broad nostril muzzle
        (-0.725, 0.430, 0.562, 0.162, 2.2, 2.2),  # Front snout
        (-0.625, 0.428, 0.556, 0.165, 2.1, 2.2),  # Mid snout (subtle bridge dip)
        (-0.520, 0.426, 0.568, 0.184, 2.1, 2.2),  # Pre-eye snout widening
        (-0.420, 0.422, 0.606, 0.222, 2.0, 2.2),  # Front of eye socket
        (-0.345, 0.415, 0.630, 0.246, 2.0, 2.2),  # Eye / brow ridge center
        (-0.260, 0.388, 0.614, 0.252, 2.0, 2.2),  # Plump smiling cheek / rear head
        (-0.180, 0.260, 0.588, 0.250, 2.0, 2.2),  # Neck behind roller
        (-0.070, 0.145, 0.602, 0.278, 2.1, 2.4),  # Shoulders
        ( 0.080, 0.116, 0.612, 0.292, 2.1, 2.5),  # Widest chunky mid-torso (~0.584 m)
        ( 0.230, 0.116, 0.592, 0.285, 2.1, 2.5),  # Hip / lower back
        ( 0.370, 0.122, 0.528, 0.252, 2.0, 2.3),  # Rear hip taper
        ( 0.510, 0.126, 0.436, 0.194, 2.0, 2.2),  # Tail base
        ( 0.660, 0.132, 0.338, 0.134, 2.0, 2.1),  # Mid tail
        ( 0.805, 0.150, 0.268, 0.084, 2.0, 2.0),  # Upturned tail taper
        ( 0.900, 0.174, 0.238, 0.052, 2.0, 2.0),  # Plump rounded tail end
        ( 0.942, 0.188, 0.228, 0.032, 2.0, 2.0),  # Soft rounded tip (never pointy!)
    ]
    if y <= keys[0][0]:
        return keys[0][1:]
    if y >= keys[-1][0]:
        return keys[-1][1:]
    for i in range(len(keys) - 1):
        y0, y1 = keys[i][0], keys[i + 1][0]
        if y0 <= y <= y1:
            t = (y - y0) / (y1 - y0)
            ts = t * t * (3.0 - 2.0 * t)
            return tuple(keys[i][j] * (1.0 - ts) + keys[i + 1][j] * ts for j in range(1, 6))
    return keys[-1][1:]


def build_body_core_half(bm):
    """Build +X half of head, snout, torso & tail with rounded brow domes, fierce hood & nostrils."""
    # 15 well-placed Y-stations x 8 half-segs -> silky smooth body (~3,450 tris total Body_Geo)
    y_vals = [
        -0.846, -0.798, -0.742, -0.640, -0.525, -0.435,
        -0.365, -0.295, -0.215, -0.085,  0.080,  0.265,
         0.475,  0.715,  0.905,  0.942,
    ]
    n_seg = 8  # 9 verts per half-ring -> smooth round brow & nostril curvature after Subsurf 1

    rings = []
    for y in y_vals:
        z_bot, z_top, half_w, p_top, p_bot = eval_body_profile(y)
        zc = 0.5 * (z_bot + z_top)
        hz = 0.5 * (z_top - z_bot)

        ring = []
        for k in range(n_seg + 1):
            theta = math.pi * k / n_seg
            st = math.sin(theta)
            ct = math.cos(theta)

            pw = p_top if ct >= 0.0 else p_bot
            sx = (st ** (2.0 / pw)) if st > 1e-8 else 0.0
            sz = (abs(ct) ** (2.0 / pw)) * (1.0 if ct >= 0 else -1.0)

            x = sx * half_w
            z = zc + sz * hz

            # 1) Sculpted crocodile upper lip contour & scalloped smile curve
            if -0.82 < y < -0.23 and ct < 0.15 and st > 0.40:
                mouth_env = smoothstep(-0.82, -0.74, y) * (1.0 - smoothstep(-0.33, -0.23, y))
                # Gentle lip scallop wave matching anh2.png
                wave = 0.011 * math.sin((y + 0.77) * 23.0) * mouth_env
                z += wave * (1.0 - abs(ct))
                # Slight lip flair outward over lower jaw
                x += 0.008 * mouth_env * math.exp(-((theta - 1.85) / 0.45) ** 2)
                # Upturned smile cheek crease near mouth corner
                cheek = math.exp(-((y + 0.28) / 0.080) ** 2) * math.exp(-((theta - 1.75) / 0.45) ** 2)
                x += 0.022 * cheek
                z += 0.014 * cheek

            # 2) Plump twin brow domes + fierce downward-slanting angry eyelid overhang
            if -0.52 < y < -0.18:
                y_brow = math.exp(-((y + 0.352) / 0.092) ** 2)
                # Smooth round dome centered at theta ~ 0.56 (x ~ 0.115)
                brow_dome = math.exp(-((theta - 0.56) / 0.34) ** 2)
                # Fierce inward-forward furrowed slant: taller behind, pressing lower in front!
                angry_slant = 1.0 + 0.28 * math.tanh((y + 0.365) / 0.055)
                z += 0.104 * y_brow * brow_dome * angry_slant
                x += 0.020 * y_brow * brow_dome

                # Distinct rounded valley along center forehead midline
                valley = math.exp(-(theta / 0.26) ** 2)
                z -= 0.028 * y_brow * valley

                # Overhanging angry eyelid shelf right above eye (theta ~ 0.85, front-sloping)
                lid = (
                    math.exp(-((y + 0.378) / 0.055) ** 2)
                    * math.exp(-((theta - 0.84) / 0.18) ** 2)
                )
                x += 0.018 * lid
                z -= 0.010 * lid

                # Recessed eye socket cup right beneath the overhanging lid (theta ~ 1.15)
                eye_sock = (
                    math.exp(-((y + 0.368) / 0.052) ** 2)
                    * math.exp(-((theta - 1.14) / 0.22) ** 2)
                )
                x -= 0.032 * eye_sock
                z -= 0.008 * eye_sock

            # 3) Distinct twin upturned nostril mounds + crisp recessed nostril dimples!
            if -0.84 < y < -0.68:
                y_nos = math.exp(-((y + 0.778) / 0.044) ** 2)
                mound = math.exp(-((theta - 0.50) / 0.28) ** 2)
                z += 0.032 * y_nos * mound
                x += 0.010 * y_nos * mound
                # Crisp dark-catching nostril pit right on front-outer edge of each mound
                pit = (
                    math.exp(-((y + 0.795) / 0.022) ** 2)
                    * math.exp(-((theta - 0.62) / 0.14) ** 2)
                )
                z -= 0.018 * pit
                x -= 0.014 * pit

            if k == 0 or k == n_seg:
                x = 0.0

            ring.append(Vector((x, y, z)))
        rings.append(ring)

    build_half_loft_mesh(bm, rings, cap_front=True, cap_back=True, front_bulge=-0.016, back_bulge=0.018)


def build_brow_and_nostril_sculpt_left(bm):
    """
    Add two ultra-clean all-quad sculpted anatomical features on +X (mirrored onto -X inside Body_Geo):
      1) Fierce diagonal angry upper brow / eyelid ridge overhanging Eye_L for crisp squinted gaze (anh2.png).
      2) Upturned rounded nostril pod with crisp concave dimple on top-front of snout tip.
    """
    # 1) Angry overhanging brow hood sweeping from front-inner bridge back-upward over Eye_L
    brow_path = [
        (Vector((0.088, -0.448, 0.592)), 0.022, 0.018),  # Angry low inner-front pinch
        (Vector((0.128, -0.415, 0.618)), 0.036, 0.026),  # Front diagonal overhang slicing across eye
        (Vector((0.158, -0.372, 0.642)), 0.044, 0.032),  # High brow dome peak (Z ~ 0.674 m!)
        (Vector((0.155, -0.320, 0.634)), 0.040, 0.030),  # Rear brow wrap
        (Vector((0.126, -0.278, 0.606)), 0.026, 0.022),  # Blends back into skull
    ]
    n_seg = 6
    rings = []
    for i, (pt, rx, rz) in enumerate(brow_path):
        if i == 0:
            tang = (brow_path[1][0] - pt).normalized()
        elif i == len(brow_path) - 1:
            tang = (pt - brow_path[-2][0]).normalized()
        else:
            tang = (brow_path[i + 1][0] - brow_path[i - 1][0]).normalized()
        up_ref = Vector((0.0, 0.0, 1.0))
        side = tang.cross(up_ref).normalized()
        up = side.cross(tang).normalized()
        ring = []
        for k in range(n_seg):
            ang = 2.0 * math.pi * k / n_seg
            ring.append(pt + side * (math.cos(ang) * rx) + up * (math.sin(ang) * rz))
        rings.append(ring)
    build_closed_tube_mesh(bm, rings, cap_start=True, cap_end=True)

    # 2) Upturned rounded nostril pod with recessed front-facing nostril hollow
    nos_center = Vector((0.072, -0.785, 0.542))
    nos_dir = Vector((0.35, -0.88, 0.32)).normalized()
    up_ref = Vector((0.0, 0.0, 1.0))
    n_side = nos_dir.cross(up_ref).normalized()
    n_up = n_side.cross(nos_dir).normalized()
    # Profile along nos_dir: embedded rear -> plump rim -> recessed concave nostril pit!
    nos_prof = [
        (-0.024, 0.030),
        ( 0.002, 0.034),
        ( 0.018, 0.028),  # Rounded rim lip
        ( 0.012, 0.014),  # Concave shadowed nostril pit!
    ]
    n_nos = 6
    nos_rings = []
    for d_ax, rad in nos_prof:
        ring = []
        for k in range(n_nos):
            ang = 2.0 * math.pi * k / n_nos
            p = nos_center + nos_dir * d_ax + n_side * (math.cos(ang) * rad) + n_up * (math.sin(ang) * rad * 0.85)
            ring.append(p)
        nos_rings.append(ring)
    build_closed_tube_mesh(bm, nos_rings, cap_start=True, cap_end=True)


def build_front_arm_left(bm):
    """
    Build the +X (Left) thick, muscular clay-toy front arm (NO separate fingers!)
    blending smoothly from the lower shoulder into the rounded paw cuff hugging the yellow axle.
    """
    arm_path = [
        (Vector((0.185, -0.025, 0.295)), 0.092, 0.108),  # Deep wide shoulder root inside torso
        (Vector((0.268, -0.098, 0.266)), 0.096, 0.106),  # Plump muscular shoulder bulge
        (Vector((0.334, -0.195, 0.228)), 0.074, 0.090),  # Thick upper forearm
        (Vector((0.362, -0.300, 0.198)), 0.052, 0.078),  # Stout wrist approaching axle
        (Vector((0.366, -0.376, 0.190)), 0.044, 0.068),  # Blends smoothly inside paw cuff
    ]
    n_seg = 6
    rings = []
    for i, (pt, rx, rz) in enumerate(arm_path):
        if i == 0:
            tang = (arm_path[1][0] - pt).normalized()
        elif i == len(arm_path) - 1:
            tang = (pt - arm_path[-2][0]).normalized()
        else:
            tang = (arm_path[i + 1][0] - arm_path[i - 1][0]).normalized()
        up_ref = Vector((0.0, 0.0, 1.0))
        side = tang.cross(up_ref).normalized()
        if side.x < 0:
            side = -side
        up = side.cross(tang).normalized()

        ring = []
        for k in range(n_seg):
            ang = 2.0 * math.pi * k / n_seg
            v = pt + side * (math.cos(ang) * rx) + up * (math.sin(ang) * rz)
            if v.y < ROLLER_Y + ROLLER_RADIUS + 0.025 and v.z < ROLLER_Z + ROLLER_RADIUS + 0.02:
                v.x = max(v.x, PAW_INNER_X + 0.004)
                v.x = min(v.x, PAW_OUTER_X - 0.005)
            ring.append(v)
        rings.append(ring)
    build_closed_tube_mesh(bm, rings, cap_start=True, cap_end=True)

    # Chunky rounded paw / fist cuff hugging the yellow axle at X in [PAW_INNER_X, PAW_OUTER_X]
    cuff_prof = [
        (PAW_INNER_X + 0.002, 0.058),
        (PAW_INNER_X + 0.020, 0.092),
        (PAW_OUTER_X - 0.016, 0.090),
        (PAW_OUTER_X,         0.056),
    ]
    n_cuff = 8
    cuff_rings = []
    for x_p, rad in cuff_prof:
        ring = []
        for k in range(n_cuff):
            ang = 2.0 * math.pi * k / n_cuff
            vy = ROLLER_Y + math.cos(ang) * rad * 1.05
            vz = ROLLER_Z + math.sin(ang) * rad * 1.00
            ring.append(Vector((x_p, vy, vz)))
        cuff_rings.append(ring)
    build_closed_tube_mesh(bm, cuff_rings, cap_start=True, cap_end=True)


def build_rear_leg_left(bm):
    """
    Build the +X (Left) stout, low-slung rear leg + flat-bottomed forward-facing paw
    as ONE continuous seamless curved clay-toy limb (zero ankle crease!).
    Flat sole rests precisely at Z = 0.000 centered at (REAR_FOOT_X=0.26, REAR_FOOT_Y=0.25).
    """
    # Continuous horizontal slices from flat sole (Z=0.000) curving smoothly up into hip dome (Z=0.40)
    slices = [
        (0.000, REAR_FOOT_X,         REAR_FOOT_Y - 0.024, 0.074, 0.118, 0.011),  # Flat sole (longer forward stance!)
        (0.014, REAR_FOOT_X + 0.002, REAR_FOOT_Y - 0.022, 0.086, 0.128, 0.012),  # Lower paw bevel
        (0.068, REAR_FOOT_X + 0.008, REAR_FOOT_Y + 0.016, 0.078, 0.098, 0.002),  # Smooth ankle
        (0.185, REAR_FOOT_X + 0.020, REAR_FOOT_Y + 0.048, 0.092, 0.112, 0.000),  # Muscular thigh
        (0.320, REAR_FOOT_X + 0.006, REAR_FOOT_Y + 0.054, 0.094, 0.118, 0.000),  # Upper hip bulge
        (0.400, REAR_FOOT_X - 0.050, REAR_FOOT_Y + 0.042, 0.056, 0.076, 0.000),  # Embedded hip cap
    ]
    n_seg = 8
    rings = []
    for z_val, cx, cy, rx, ry, toe_amp in slices:
        ring = []
        for k in range(n_seg):
            ang = 2.0 * math.pi * k / n_seg
            ca = math.cos(ang)
            sa = math.sin(ang)
            # Slightly wider across front of paw (-Y), tucked at heel (+Y)
            front_widen = 1.0 + ((0.08 if sa < 0 else -0.08) * abs(sa) if z_val < 0.09 else 0.0)
            ripple = 0.0
            if sa < -0.20 and toe_amp > 0.0:
                d_ang = ang - 1.5 * math.pi
                env = max(0.0, math.cos(d_ang * 1.35))
                ripple = toe_amp * env * (0.5 + 0.5 * math.cos(d_ang * 6.0))
            vx = cx + ca * rx * front_widen
            vy = cy + sa * (ry + ripple)
            ring.append(Vector((vx, vy, z_val)))
        rings.append(ring)

    build_closed_tube_mesh(bm, rings, cap_start=True, cap_end=True)


def create_body_object(col, mats):
    mesh = bpy.data.meshes.new("Body_Mesh")
    obj = bpy.data.objects.new("Body_Geo", mesh)
    link_object(obj, col)

    bm = bmesh.new()
    build_body_core_half(bm)
    build_brow_and_nostril_sculpt_left(bm)
    build_front_arm_left(bm)
    build_rear_leg_left(bm)
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces[:])
    bm.to_mesh(mesh)
    bm.free()

    mir = obj.modifiers.new("Mirror", "MIRROR")
    mir.use_axis = (True, False, False)
    mir.use_clip = True
    mir.merge_threshold = 0.001

    sub = obj.modifiers.new("Subsurf", "SUBSURF")
    sub.levels = 1
    sub.render_levels = 1

    clean_mesh_object(obj)
    enforce_roller_clearance(obj, max_embed=0.001)

    # Guarantee exact flat ground contact Z = 0.000 on rear feet soles (zero negative Z!)
    bm = bmesh.new()
    bm.from_mesh(obj.data)
    min_foot_z = min(v.co.z for v in bm.verts if v.co.y > 0.05)
    for v in bm.verts:
        if v.co.y > 0.08 and v.co.z < min_foot_z + 0.006:
            v.co.z = 0.0
        elif v.co.z < 0.0:
            v.co.z = 0.0
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces[:])
    bm.to_mesh(obj.data)
    bm.free()
    obj.data.update()

    obj.data.materials.append(mats["Mat_BodyBlack"])
    return obj


# ==============================================================================
# 5. BELLY_GEO (PROMINENT LOWER JAW, SMILING CHEEK & UNDERBELLY — #37373C)
# ==============================================================================
def eval_belly_profile(y: float):
    """
    Continuous dark-gray lower jaw -> plump smiling cheek -> throat (hugging roller top)
    -> broad low-slung belly -> tail underside. Matches anh1.png & anh2.png clearly!
    """
    keys = [
        # (y,     z_bot, z_top_embed, half_w)
        (-0.828, 0.398, 0.472, 0.078),  # Chin tip clearly visible below snout tip
        (-0.740, 0.388, 0.478, 0.138),  # Front lower jaw
        (-0.610, 0.384, 0.478, 0.150),  # Mid lower jaw
        (-0.475, 0.381, 0.480, 0.176),  # Rear jaw right above roller top
        (-0.380, 0.379, 0.492, 0.214),  # Jaw over roller apex (top=0.380 -> <= 0.002 m embed)
        (-0.270, 0.356, 0.515, 0.244),  # Plump upturned gray cheek pad (iconic anh2.png smile!)
        (-0.195, 0.238, 0.390, 0.200),  # Throat curving cleanly behind roller
        (-0.105, 0.134, 0.260, 0.212),  # Lower chest behind roller
        ( 0.055, 0.100, 0.230, 0.232),  # Broad rounded belly (clearly visible in BÊN HÔNG & DƯỚI)
        ( 0.215, 0.100, 0.230, 0.222),  # Belly between rear legs
        ( 0.365, 0.110, 0.220, 0.184),  # Hip underside
        ( 0.515, 0.118, 0.205, 0.134),  # Tail base underside
        ( 0.670, 0.128, 0.195, 0.090),  # Mid tail underside
        ( 0.810, 0.148, 0.195, 0.054),  # Tail taper underside
        ( 0.910, 0.175, 0.204, 0.026),  # Rounded tail underside tip
    ]
    if y <= keys[0][0]:
        return keys[0][1:]
    if y >= keys[-1][0]:
        return keys[-1][1:]
    for i in range(len(keys) - 1):
        y0, y1 = keys[i][0], keys[i + 1][0]
        if y0 <= y <= y1:
            t = (y - y0) / (y1 - y0)
            ts = t * t * (3.0 - 2.0 * t)
            return tuple(keys[i][j] * (1.0 - ts) + keys[i + 1][j] * ts for j in range(1, 4))
    return keys[-1][1:]


def create_belly_object(col, mats):
    mesh = bpy.data.meshes.new("Belly_Mesh")
    obj = bpy.data.objects.new("Belly_Geo", mesh)
    link_object(obj, col)

    y_vals = [
        -0.826, -0.680, -0.500, -0.350, -0.220,
        -0.060,  0.160,  0.400,  0.660,  0.908,
    ]
    n_seg = 6
    rings = []
    for y in y_vals:
        z_bot, z_top, half_w = eval_belly_profile(y)
        zc = 0.5 * (z_bot + z_top)
        hz = 0.5 * (z_top - z_bot)

        ring = []
        for k in range(n_seg + 1):
            theta = math.pi * k / n_seg
            st = math.sin(theta)
            ct = math.cos(theta)
            x = st * half_w
            z = zc + ct * hz

            # Pronounced plump gray cheek curve at smile corner (visible in 3/4 & BÊN HÔNG!)
            if -0.40 < y < -0.17 and st > 0.45:
                cheek = math.exp(-((y + 0.275) / 0.075) ** 2) * math.exp(-((theta - 1.25) / 0.55) ** 2)
                x += 0.016 * cheek
                z += 0.024 * cheek

            if k == 0 or k == n_seg:
                x = 0.0
            ring.append(Vector((x, y, z)))
        rings.append(ring)

    bm = bmesh.new()
    build_half_loft_mesh(bm, rings, cap_front=True, cap_back=True, front_bulge=-0.012, back_bulge=0.014)
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces[:])
    bm.to_mesh(mesh)
    bm.free()

    mir = obj.modifiers.new("Mirror", "MIRROR")
    mir.use_axis = (True, False, False)
    mir.use_clip = True
    mir.merge_threshold = 0.001

    sub = obj.modifiers.new("Subsurf", "SUBSURF")
    sub.levels = 1
    sub.render_levels = 1

    clean_mesh_object(obj)
    enforce_roller_clearance(obj, max_embed=0.002)
    obj.data.materials.append(mats["Mat_BellyGray"])
    return obj


# ==============================================================================
# 6. SPIKES_GEO (2 SYMMETRIC ROWS OF 7 SMOOTH TEARDROP SPIKES — #D32F2F)
# ==============================================================================
def add_teardrop_spike(bm, base_pos: Vector, normal: Vector, width: float, length: float, height: float, back_tilt_rad=0.25):
    """Smooth plump rounded clay-teardrop spike (all-quad, watertight, embedded ~0.014 m)."""
    n_up = normal.normalized()
    tail_dir = Vector((0.0, 1.0, 0.0))
    axis_up = (n_up * math.cos(back_tilt_rad) + tail_dir * math.sin(back_tilt_rad)).normalized()
    axis_right = tail_dir.cross(axis_up)
    if axis_right.length < 1e-5:
        axis_right = Vector((1.0, 0.0, 0.0))
    else:
        axis_right.normalize()
    axis_back = axis_up.cross(axis_right).normalized()

    # Cosine-rounded teardrop profile (10 segs x 5 rings + domed apex cap -> silky smooth!)
    layers = [
        (-0.22, 0.78, 0.86, -0.02),
        ( 0.00, 1.00, 1.06,  0.00),
        ( 0.34, 0.92, 0.96,  0.09),
        ( 0.70, 0.62, 0.66,  0.22),
        ( 0.93, 0.24, 0.28,  0.31),
    ]
    n_seg = 8
    rings = []
    for zf, sx, sy, by in layers:
        ring = []
        for k in range(n_seg):
            ang = 2.0 * math.pi * k / n_seg
            lx = math.cos(ang) * width * sx
            ly = math.sin(ang) * length * sy + by * length
            lz = zf * height
            ring.append(base_pos + axis_right * lx + axis_back * ly + axis_up * lz)
        rings.append(ring)

    build_closed_tube_mesh(
        bm, rings, cap_start=True, cap_end=True,
        end_dome=axis_up * (height * 0.10),
    )


def create_spikes_object(col, mats, body_obj):
    mesh = bpy.data.meshes.new("Spikes_Mesh")
    obj = bpy.data.objects.new("Spikes_Geo", mesh)
    link_object(obj, col)

    bvh = BVHTree.FromObject(body_obj, bpy.context.evaluated_depsgraph_get())

    # 7 symmetric pairs (14 spikes) — largest across mid-back (reaching ~0.678 m), tapering cleanly along tail
    spike_specs = [
        (0.086, -0.150, 0.032, 0.048, 0.068),  # 1: Neck
        (0.114, -0.010, 0.042, 0.062, 0.092),  # 2: Upper back
        (0.118,  0.140, 0.046, 0.066, 0.102),  # 3: Mid-back peak (Z ~ 0.678 m!)
        (0.106,  0.295, 0.042, 0.060, 0.090),  # 4: Lower back
        (0.082,  0.450, 0.035, 0.052, 0.070),  # 5: Tail base
        (0.055,  0.605, 0.028, 0.042, 0.054),  # 6: Mid tail
        (0.032,  0.755, 0.021, 0.033, 0.040),  # 7: Tail tip
    ]

    bm = bmesh.new()
    for sx, sy, w, l, h in spike_specs:
        hit_loc, hit_norm, _, _ = bvh.ray_cast(Vector((sx, sy, 1.2)), Vector((0.0, 0.0, -1.0)))
        if hit_loc is None:
            hit_loc = Vector((sx, sy, 0.50))
            hit_norm = Vector((0.2, 0.0, 1.0)).normalized()
        n_blend = (hit_norm * 0.72 + Vector((0.0, 0.0, 1.0)) * 0.28).normalized()
        embed_pos = hit_loc - n_blend * 0.005
        add_teardrop_spike(bm, embed_pos, n_blend, w, l, h, back_tilt_rad=0.25)

    bmesh.ops.recalc_face_normals(bm, faces=bm.faces[:])
    bm.to_mesh(mesh)
    bm.free()

    mir = obj.modifiers.new("Mirror", "MIRROR")
    mir.use_axis = (True, False, False)
    mir.use_clip = False

    clean_mesh_object(obj)
    obj.data.materials.append(mats["Mat_SpikesRed"])
    return obj


# ==============================================================================
# 7. EYE_L & EYE_R (FIERCE SQUINTED AMBER EYES #FFC107 + VERTICAL SLIT #111114)
# ==============================================================================
def build_quad_ellipsoid(bm, center: Vector, radii: Vector, rot_mat: Matrix, segs=16, rings_n=7, mat_idx=0):
    """Build a 100% quad watertight smooth ellipsoid (0 triangles, 0 N-gons, 0 boundary)."""
    rings = []
    for i in range(1, rings_n):
        phi = math.pi * i / rings_n
        sp = math.sin(phi)
        cp = math.cos(phi)
        ring = []
        for k in range(segs):
            ang = 2.0 * math.pi * k / segs
            local = Vector((
                math.cos(ang) * sp * radii.x,
                math.sin(ang) * sp * radii.y,
                cp * radii.z,
            ))
            ring.append(center + rot_mat @ local)
        rings.append(ring)

    # Gentle polar dome offsets so caps stay perfectly spherical
    pole_axis = rot_mat @ Vector((0.0, 0.0, radii.z * 0.06))
    build_closed_tube_mesh(
        bm, rings, cap_start=True, cap_end=True, mat_idx=mat_idx,
        start_dome=pole_axis, end_dome=-pole_axis,
    )


def create_eye_object(name: str, side_sign: float, col, mats):
    """
    Create Eye_L (+X) or Eye_R (-X), nestled snugly under the angled overhanging brow hood
    so the top diagonal of the eyeball is fiercely squinted/hooded just like anh2.png!
    """
    mesh = bpy.data.meshes.new(f"{name}_Mesh")
    obj = bpy.data.objects.new(name, mesh)
    link_object(obj, col)

    # Tucked neatly under the angry overhanging eyelid shelf of Body_Geo
    eye_center = Vector((side_sign * 0.148, -0.378, 0.585))
    gaze_dir = Vector((side_sign * 0.68, -0.72, 0.10)).normalized()
    up_ref = Vector((0.0, 0.0, 1.0))
    right_ax = up_ref.cross(gaze_dir).normalized()
    up_ax = gaze_dir.cross(right_ax).normalized()
    rot_mat = Matrix((
        (right_ax.x, gaze_dir.x, up_ax.x),
        (right_ax.y, gaze_dir.y, up_ax.y),
        (right_ax.z, gaze_dir.z, up_ax.z),
    ))

    bm = bmesh.new()
    # 1) Smooth amber-yellow eyeball dome (material 0)
    iris_radii = Vector((0.060, 0.050, 0.048))
    build_quad_ellipsoid(bm, eye_center, iris_radii, rot_mat, segs=12, rings_n=6, mat_idx=0)

    # 2) Bold fierce vertical black slit pupil (material 1) looking forward!
    pupil_offset_local = Vector((side_sign * -0.015, 0.045, -0.002))
    pupil_center = eye_center + rot_mat @ pupil_offset_local
    pupil_gaze = Vector((side_sign * 0.50, -0.86, 0.08)).normalized()
    p_right = up_ref.cross(pupil_gaze).normalized()
    p_up = pupil_gaze.cross(p_right).normalized()
    p_rot = Matrix((
        (p_right.x, pupil_gaze.x, p_up.x),
        (p_right.y, pupil_gaze.y, p_up.y),
        (p_right.z, pupil_gaze.z, p_up.z),
    ))
    pupil_radii = Vector((0.013, 0.010, 0.029))
    build_quad_ellipsoid(bm, pupil_center, pupil_radii, p_rot, segs=8, rings_n=5, mat_idx=1)

    bmesh.ops.recalc_face_normals(bm, faces=bm.faces[:])
    bm.to_mesh(mesh)
    bm.free()

    clean_mesh_object(obj)
    obj.data.materials.append(mats["Mat_AmberYellow"])
    obj.data.materials.append(mats["Mat_PupilBlack"])
    return obj


# ==============================================================================
# 8. TEETH_GEO (3 PAIRS = 6 CHUNKY ROUNDED WHITE FANGS — #F5F5F5)
# ==============================================================================
def add_rounded_fang(bm, top_pos: Vector, radius: float, length: float, out_tilt_x: float):
    """Build one smooth plump rounded white fang (8 segs, all-quad watertight)."""
    layers = [
        ( 0.018, 0.86, -0.003),  # Base deeply embedded inside upper snout (~0.015 m)
        ( 0.000, 1.00,  0.000),  # Gumline emergence
        (-0.46 * length, 0.78, out_tilt_x * 0.004),
        (-0.88 * length, 0.30, out_tilt_x * 0.007),
    ]
    n_seg = 8
    rings = []
    for dz, sr, dx in layers:
        ring = []
        for k in range(n_seg):
            ang = 2.0 * math.pi * k / n_seg
            ring.append(Vector((
                top_pos.x + dx + math.cos(ang) * radius * sr,
                top_pos.y + math.sin(ang) * radius * sr * 1.15,
                top_pos.z + dz,
            )))
        rings.append(ring)
    build_closed_tube_mesh(
        bm, rings, cap_start=True, cap_end=True,
        end_dome=Vector((0.0, 0.0, -length * 0.14)),
    )


def create_teeth_object(col, mats, body_obj):
    mesh = bpy.data.meshes.new("Teeth_Mesh")
    obj = bpy.data.objects.new("Teeth_Geo", mesh)
    link_object(obj, col)

    bvh = BVHTree.FromObject(body_obj, bpy.context.evaluated_depsgraph_get())

    # 3 pairs = 6 clearly readable cute-fierce fangs along the upper snout margin
    tooth_specs = [
        (-0.742, 0.020, 0.036),  # Front fang pair (prominent in TRƯỚC & 3/4!)
        (-0.595, 0.019, 0.033),  # Middle fang pair
        (-0.455, 0.021, 0.038),  # Rear fang pair (prominent in 3/4 & BÊN HÔNG!)
    ]

    bm = bmesh.new()
    for ty, rad, length in tooth_specs:
        hit_loc, _, _, _ = bvh.ray_cast(Vector((0.50, ty, 0.455)), Vector((-1.0, 0.0, 0.0)))
        tx = (hit_loc.x - 0.008) if hit_loc is not None else 0.155
        hit_bot, _, _, _ = bvh.ray_cast(Vector((tx, ty, 0.25)), Vector((0.0, 0.0, 1.0)))
        tz = (hit_bot.z + 0.004) if hit_bot is not None else 0.435
        add_rounded_fang(bm, Vector((tx, ty, tz)), rad, length, out_tilt_x=1.0)

    bmesh.ops.recalc_face_normals(bm, faces=bm.faces[:])
    bm.to_mesh(mesh)
    bm.free()

    mir = obj.modifiers.new("Mirror", "MIRROR")
    mir.use_axis = (True, False, False)
    mir.use_clip = False

    clean_mesh_object(obj)
    obj.data.materials.append(mats["Mat_TeethWhite"])
    return obj


# ==============================================================================
# 9. ROLLER_GROUP (PIVOT (0, -0.38, 0.19) -> glTF [0, 0.19, +0.38])
# ==============================================================================
def build_revolved_x_mesh(name: str, profile_xr, segs: int, col, mat, parent_obj):
    mesh = bpy.data.meshes.new(f"{name}_Mesh")
    obj = bpy.data.objects.new(name, mesh)
    link_object(obj, col)
    obj.parent = parent_obj

    bm = bmesh.new()
    rings = []
    for xp, rad in profile_xr:
        ring = []
        for k in range(segs):
            ang = 2.0 * math.pi * k / segs
            ring.append(Vector((xp, math.cos(ang) * rad, math.sin(ang) * rad)))
        rings.append(ring)

    build_closed_tube_mesh(bm, rings, cap_start=True, cap_end=True)
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces[:])
    bm.to_mesh(mesh)
    bm.free()

    clean_mesh_object(obj)
    obj.data.materials.append(mat)
    return obj


def create_roller_group(col, mats, root_obj):
    roller_group = bpy.data.objects.new("Roller_Group", None)
    roller_group.empty_display_type = "ARROWS"
    roller_group.empty_display_size = 0.15
    roller_group.location = (0.0, ROLLER_Y, ROLLER_Z)
    link_object(roller_group, col)
    roller_group.parent = root_obj

    R = ROLLER_RADIUS       # 0.190 m -> world bottom Z = 0.000
    W = ROLLER_HALF_W       # 0.310 m -> drum total width = 0.620 m
    recess_r = 0.148
    recess_x = W - 0.022

    # 1) Roller_Drum_Geo: 32 segments, 2-segment smooth beveled rims + recessed end faces
    drum_profile = [
        (-recess_x,  recess_r - 0.002),
        (-W,         recess_r + 0.003),
        (-W,         R - 0.016),
        (-W + 0.005, R - 0.004),    # Bevel seg 1
        (-W + 0.016, R),            # Bevel seg 2
        ( W - 0.016, R),
        ( W - 0.005, R - 0.004),    # Bevel seg 1
        ( W,         R - 0.016),    # Bevel seg 2
        ( W,         recess_r + 0.003),
        ( recess_x,  recess_r - 0.002),
    ]
    drum_obj = build_revolved_x_mesh(
        "Roller_Drum_Geo", drum_profile, segs=32,
        col=col, mat=mats["Mat_RollerSteel"], parent_obj=roller_group,
    )

    # 2) Roller_Cap_L (+X) and Roller_Cap_R (-X): amber yellow recessed end discs (#FFC107)
    def make_cap(cap_name: str, sign: float):
        prof = [
            (sign * (recess_x - 0.006), recess_r + 0.002),
            (sign * (W - 0.010),        recess_r + 0.001),
            (sign * (W - 0.006),        AXLE_RADIUS + 0.016),
        ]
        if sign < 0:
            prof = list(reversed(prof))
        return build_revolved_x_mesh(
            cap_name, prof, segs=32,
            col=col, mat=mats["Mat_AmberYellow"], parent_obj=roller_group,
        )

    cap_l = make_cap("Roller_Cap_L", +1.0)
    cap_r = make_cap("Roller_Cap_R", -1.0)

    # 3) Roller_Axle_Geo: horizontal amber yellow axle shaft spanning X in [-0.440, +0.440]
    ar = AXLE_RADIUS
    aw = AXLE_HALF_W
    axle_profile = [
        (-aw,         ar * 0.60),
        (-aw + 0.008, ar),
        ( aw - 0.008, ar),
        ( aw,         ar * 0.60),
    ]
    axle_obj = build_revolved_x_mesh(
        "Roller_Axle_Geo", axle_profile, segs=18,
        col=col, mat=mats["Mat_AmberYellow"], parent_obj=roller_group,
    )

    return roller_group, drum_obj, cap_l, cap_r, axle_obj


# ==============================================================================
# 10. AUTOMATED QA VALIDATION SUITE
# ==============================================================================
def run_qa_checks(root_obj, mesh_objs, roller_group, drum_obj, body_obj, belly_obj, axle_obj):
    print("\n" + "=" * 72)
    print("QA VERIFICATION REPORT — CHR_RollerCroc")
    print("=" * 72)

    total_tris = 0
    total_ngons = 0
    total_non_manifold = 0
    total_boundary = 0

    g_min = Vector((1e9, 1e9, 1e9))
    g_max = Vector((-1e9, -1e9, -1e9))

    for obj in mesh_objs:
        bm = bmesh.new()
        bm.from_mesh(obj.data)
        bm.verts.ensure_lookup_table()
        bm.edges.ensure_lookup_table()
        bm.faces.ensure_lookup_table()

        ngons = sum(1 for f in bm.faces if len(f.verts) > 4)
        tris = sum(len(f.verts) - 2 for f in bm.faces)
        non_man = sum(1 for e in bm.edges if not e.is_manifold)
        bound = sum(1 for e in bm.edges if e.is_boundary)

        total_tris += tris
        total_ngons += ngons
        total_non_manifold += non_man
        total_boundary += bound

        mw = obj.matrix_world
        for v in bm.verts:
            wp = mw @ v.co
            g_min.x = min(g_min.x, wp.x)
            g_min.y = min(g_min.y, wp.y)
            g_min.z = min(g_min.z, wp.z)
            g_max.x = max(g_max.x, wp.x)
            g_max.y = max(g_max.y, wp.y)
            g_max.z = max(g_max.z, wp.z)

        bm.free()
        print(
            f"  {obj.name:18s} | Tris: {tris:5d} | N-gons: {ngons:2d} | "
            f"NonManifold: {non_man:2d} | Boundary: {bound:2d}"
        )

    dims = g_max - g_min
    print("-" * 72)
    print(f"  TOTAL TRIANGLES   : {total_tris} (Target: 4,500–8,500, Hard Max: <= 10,000)")
    print(f"  TOTAL N-GONS      : {total_ngons} (Required: 0)")
    print(f"  NON-MANIFOLD EDGES: {total_non_manifold} (Required: 0)")
    print(f"  BOUNDARY EDGES    : {total_boundary} (Required: 0)")
    print(f"  BBOX MIN (Blender): ({g_min.x:.4f}, {g_min.y:.4f}, {g_min.z:.4f})")
    print(f"  BBOX MAX (Blender): ({g_max.x:.4f}, {g_max.y:.4f}, {g_max.z:.4f})")
    print(f"  DIMENSIONS (W×L×H): {dims.x:.3f}m × {dims.y:.3f}m × {dims.z:.3f}m  (Target: ~0.88 × ~1.80 × ~0.68 m)")

    mw_drum = drum_obj.matrix_world
    drum_min_z = min((mw_drum @ v.co).z for v in drum_obj.data.vertices)
    mw_body = body_obj.matrix_world
    rear_foot_min_z = min((mw_body @ v.co).z for v in body_obj.data.vertices if (mw_body @ v.co).y > 0.05)

    max_pen = 0.0
    for obj_chk in (body_obj, belly_obj):
        mw = obj_chk.matrix_world
        for v in obj_chk.data.vertices:
            wp = mw @ v.co
            if abs(wp.x) < ROLLER_HALF_W and abs(wp.y - ROLLER_Y) < ROLLER_RADIUS:
                pen = roller_top_z(wp.y) - wp.z
                if pen > max_pen:
                    max_pen = pen

    paw_verts_x = [
        (mw_body @ v.co).x
        for v in body_obj.data.vertices
        if (mw_body @ v.co).x > 0.25 and abs((mw_body @ v.co).y - ROLLER_Y) < 0.12 and (mw_body @ v.co).z < 0.32
    ]
    paw_min_x = min(paw_verts_x) if paw_verts_x else 0.0
    paw_max_x = max(paw_verts_x) if paw_verts_x else 0.0
    mw_axle = axle_obj.matrix_world
    axle_max_x = max((mw_axle @ v.co).x for v in axle_obj.data.vertices)
    protrusion = axle_max_x - paw_max_x

    print(f"  ROLLER DRUM MIN Z : {drum_min_z:.5f} m (Required: 0.000)")
    print(f"  REAR FEET MIN Z   : {rear_foot_min_z:.5f} m (Required: 0.000)")
    print(f"  GLOBAL MIN Z      : {g_min.z:.5f} m (Required: >= 0.000)")
    print(f"  CHIN/DRUM EMBED   : {max_pen:.5f} m (Required: <= 0.005 m)")
    print(f"  PAW INNER X       : {paw_min_x:.4f} m vs Drum {ROLLER_HALF_W:.4f} m (Clearance: {paw_min_x - ROLLER_HALF_W:.4f} m)")
    print(f"  AXLE PROTRUSION   : {protrusion:.4f} m (Target: 0.015–0.025 m)")
    print(f"  ROLLER PIVOT      : ({roller_group.location.x:.3f}, {roller_group.location.y:.3f}, {roller_group.location.z:.3f})")

    double_sided_mats = [m.name for m in bpy.data.materials if not m.use_backface_culling]
    print(f"  DOUBLE-SIDED MATS : {double_sided_mats} (Required: [])")
    print("=" * 72 + "\n")

    assert total_ngons == 0, f"Found {total_ngons} N-gons!"
    assert total_non_manifold == 0, f"Found {total_non_manifold} non-manifold edges!"
    assert total_boundary == 0, f"Found {total_boundary} boundary edges!"
    assert total_tris <= 10000, f"Polycount {total_tris} exceeds hard ceiling 10,000!"
    assert abs(drum_min_z) < 0.0005, f"Roller drum min Z = {drum_min_z} != 0.000!"
    assert abs(rear_foot_min_z) < 0.0005, f"Rear feet min Z = {rear_foot_min_z} != 0.000!"
    assert g_min.z >= -0.0005, f"Model dips below Z=0.000 ({g_min.z})!"
    assert max_pen <= 0.0055, f"Chin/belly penetrates roller drum by {max_pen:.4f} m (> 0.005 m)!"
    assert paw_min_x > ROLLER_HALF_W, f"Front paw clips into steel drum ({paw_min_x:.4f} <= {ROLLER_HALF_W:.4f})!"
    assert 0.014 <= protrusion <= 0.027, f"Axle protrusion {protrusion:.4f} m outside 0.015–0.025 m!"
    assert not double_sided_mats, f"Materials have Double-Sided enabled: {double_sided_mats}"


def validate_exported_glb(glb_path: str):
    with open(glb_path, "rb") as f:
        magic, version, length = struct.unpack("<III", f.read(12))
        assert magic == 0x46546C67 and version == 2, "Invalid GLB header!"
        chunk_len, chunk_type = struct.unpack("<II", f.read(8))
        assert chunk_type == 0x4E4F534A, "First GLB chunk is not JSON!"
        gltf = json.loads(f.read(chunk_len).decode("utf-8"))

    node_names = [n.get("name") for n in gltf.get("nodes", [])]
    expected_nodes = [
        "CHR_RollerCroc_Root", "Body_Geo", "Belly_Geo", "Spikes_Geo",
        "Eye_L", "Eye_R", "Teeth_Geo", "Roller_Group",
        "Roller_Drum_Geo", "Roller_Cap_L", "Roller_Cap_R", "Roller_Axle_Geo",
    ]
    missing = [n for n in expected_nodes if n not in node_names]
    assert not missing, f"Missing nodes in GLB: {missing}"

    rg = [n for n in gltf["nodes"] if n.get("name") == "Roller_Group"][0]
    trans = rg.get("translation", [0, 0, 0])
    ds_mats = [m.get("name") for m in gltf.get("materials", []) if m.get("doubleSided", False)]

    print(f"GLB VALIDATION PASS: {os.path.basename(glb_path)} ({length / 1024:.1f} KB)")
    print(f"  Nodes ({len(node_names)}): {node_names}")
    print(f"  Roller_Group glTF translation (+Y Up, +Z Fwd): {[round(v, 4) for v in trans]}")
    print(f"  Materials with doubleSided=True: {ds_mats}")
    assert abs(trans[0]) < 1e-3 and abs(trans[1] - 0.19) < 1e-3 and abs(trans[2] - 0.38) < 1e-3
    assert not ds_mats


# ==============================================================================
# 11. STUDIO LIGHTING (COLOR-ACCURATE HEX), RENDERING & 6-VIEW TURNAROUND
# ==============================================================================
def setup_studio_render(studio_col):
    scene = bpy.context.scene
    scene.render.engine = "CYCLES"
    scene.cycles.device = "CPU"
    scene.cycles.samples = 48
    scene.cycles.use_denoising = True
    if hasattr(scene.cycles, "denoiser"):
        scene.cycles.denoiser = "OPENIMAGEDENOISE"
    scene.cycles.max_bounces = 4
    scene.cycles.diffuse_bounces = 2
    scene.cycles.glossy_bounces = 2

    # Exact sRGB color accuracy (View Transform = Standard)
    scene.view_settings.view_transform = "Standard"
    scene.view_settings.look = "None"
    scene.view_settings.exposure = 0.0
    scene.view_settings.gamma = 1.0

    scene.render.film_transparent = True
    scene.render.image_settings.file_format = "PNG"
    scene.render.image_settings.color_mode = "RGBA"

    # Calibrated studio world gradient (soft overhead light + mid-dark lower wrap so metallic steel
    # shows rich brushed-steel contrast like anh2.png without blowing out to white!)
    world = bpy.data.worlds.new("Studio_World")
    scene.world = world
    wnt = getattr(world, "node_tree", None)
    if wnt is None:
        world.use_nodes = True
        wnt = world.node_tree
    wnt.nodes.clear()
    tex_coord = wnt.nodes.new("ShaderNodeTexCoord")
    sep_xyz = wnt.nodes.new("ShaderNodeSeparateXYZ")
    map_range = wnt.nodes.new("ShaderNodeMapRange")
    map_range.inputs["From Min"].default_value = -0.5
    map_range.inputs["From Max"].default_value = 0.8
    map_range.inputs["To Min"].default_value = 0.0
    map_range.inputs["To Max"].default_value = 1.0
    ramp = wnt.nodes.new("ShaderNodeValToRGB")
    ramp.color_ramp.elements[0].position = 0.0
    ramp.color_ramp.elements[0].color = (0.14, 0.14, 0.15, 1.0)
    ramp.color_ramp.elements[1].position = 1.0
    ramp.color_ramp.elements[1].color = (0.72, 0.71, 0.70, 1.0)
    bg = wnt.nodes.new("ShaderNodeBackground")
    bg.inputs["Strength"].default_value = 0.55
    wout = wnt.nodes.new("ShaderNodeOutputWorld")
    wnt.links.new(tex_coord.outputs["Generated"], sep_xyz.inputs["Vector"])
    wnt.links.new(sep_xyz.outputs["Z"], map_range.inputs["Value"])
    wnt.links.new(map_range.outputs["Result"], ramp.inputs["Fac"])
    wnt.links.new(ramp.outputs["Color"], bg.inputs["Color"])
    wnt.links.new(bg.outputs["Background"], wout.inputs["Surface"])

    def add_area_light(name, loc, target, energy, size, color=(1.0, 1.0, 1.0)):
        ldata = bpy.data.lights.new(name=name, type="AREA")
        ldata.energy = energy
        ldata.size = size
        ldata.color = color
        if hasattr(ldata, "spread"):
            ldata.spread = math.radians(115)
        lobj = bpy.data.objects.new(name=name, object_data=ldata)
        lobj.location = loc
        direction = Vector(target) - Vector(loc)
        lobj.rotation_euler = direction.to_track_quat("-Z", "Y").to_euler()
        link_object(lobj, studio_col)
        return lobj

    # Balanced soft matte-vinyl studio lights (calibrated so HEX colors match anh2.png!)
    add_area_light("Key_FrontLeft",   ( 2.6, -2.5,  2.7), (0, 0.0, 0.34), energy=56.0, size=2.8)
    add_area_light("Fill_FrontRight", (-2.8, -2.0,  1.8), (0, 0.0, 0.34), energy=34.0, size=3.2)
    add_area_light("Rim_BackTop",     ( 0.3,  3.1,  2.4), (0, 0.0, 0.34), energy=48.0, size=2.8)
    add_area_light("Fill_Bottom",     ( 0.0, -0.4, -2.8), (0, 0.0, 0.20), energy=26.0, size=3.4)

    cam_data = bpy.data.cameras.new("Studio_Camera")
    cam_obj = bpy.data.objects.new("Studio_Camera", cam_data)
    link_object(cam_obj, studio_col)
    scene.camera = cam_obj
    return cam_obj


def point_camera(cam_obj, loc, target, up_vec=(0.0, 0.0, 1.0), ortho=False, ortho_scale=2.2, lens=54.0):
    cam_obj.location = Vector(loc)
    forward = (Vector(target) - Vector(loc)).normalized()
    up = Vector(up_vec).normalized()
    right = forward.cross(up).normalized()
    true_up = right.cross(forward).normalized()
    rot_mat = Matrix((
        (right.x, true_up.x, -forward.x, 0.0),
        (right.y, true_up.y, -forward.y, 0.0),
        (right.z, true_up.z, -forward.z, 0.0),
        (0.0,     0.0,        0.0,       1.0),
    ))
    cam_obj.matrix_world = Matrix.Translation(Vector(loc)) @ rot_mat
    if ortho:
        cam_obj.data.type = "ORTHO"
        cam_obj.data.ortho_scale = ortho_scale
    else:
        cam_obj.data.type = "PERSP"
        cam_obj.data.lens = lens


def render_view_to_numpy(cam_obj, width, height, tmp_png):
    scene = bpy.context.scene
    scene.render.resolution_x = width
    scene.render.resolution_y = height
    scene.render.resolution_percentage = 100
    scene.render.filepath = tmp_png
    bpy.ops.render.render(write_still=True)

    img = bpy.data.images.load(tmp_png, check_existing=False)
    arr = np.array(img.pixels[:], dtype=np.float32).reshape((height, width, 4))
    bpy.data.images.remove(img)
    return np.flipud(arr)


def composite_over_bg(rgba_arr, bg_hex=BG_HEX):
    bg_rgb = np.array(hex_to_srgb_rgb(bg_hex), dtype=np.float32).reshape((1, 1, 3))
    rgb = rgba_arr[:, :, :3]
    alpha = rgba_arr[:, :, 3:4]
    return np.clip(rgb * alpha + bg_rgb * (1.0 - alpha), 0.0, 1.0)


def save_rgb_numpy_png(rgb_arr, out_path):
    h, w, _ = rgb_arr.shape
    rgba = np.ones((h, w, 4), dtype=np.float32)
    rgba[:, :, :3] = rgb_arr
    rgba_bl = np.flipud(rgba)
    img = bpy.data.images.new("TempOutImg", width=w, height=h, alpha=False)
    img.pixels.foreach_set(rgba_bl.ravel())
    img.filepath_raw = out_path
    img.file_format = "PNG"
    img.save()
    bpy.data.images.remove(img)


FONT_5X7 = {
    "A": ["01110", "10001", "10001", "11111", "10001", "10001", "10001"],
    "B": ["11110", "10001", "10001", "11110", "10001", "10001", "11110"],
    "C": ["01110", "10001", "10000", "10000", "10000", "10001", "01110"],
    "D": ["11110", "10001", "10001", "10001", "10001", "10001", "11110"],
    "E": ["11111", "10000", "10000", "11110", "10000", "10000", "11111"],
    "G": ["01110", "10001", "10000", "10111", "10001", "10001", "01110"],
    "H": ["10001", "10001", "10001", "11111", "10001", "10001", "10001"],
    "I": ["01110", "00100", "00100", "00100", "00100", "00100", "01110"],
    "N": ["10001", "11001", "10101", "10011", "10001", "10001", "10001"],
    "O": ["01110", "10001", "10001", "10001", "10001", "10001", "01110"],
    "R": ["11110", "10001", "10001", "11110", "10100", "10010", "10001"],
    "S": ["01111", "10000", "10000", "01110", "00001", "00001", "11110"],
    "T": ["11111", "00100", "00100", "00100", "00100", "00100", "00100"],
    "U": ["10001", "10001", "10001", "10001", "10001", "10001", "01110"],
    "3": ["11110", "00001", "00001", "01110", "00001", "00001", "11110"],
    "4": ["00010", "00110", "01010", "10010", "11111", "00010", "00010"],
    "/": ["00001", "00010", "00010", "00100", "01000", "01000", "10000"],
    " ": ["00000", "00000", "00000", "00000", "00000", "00000", "00000"],
}


def draw_pill_label(canvas, cx: int, cy: int, text: str, scale: int = 4):
    char_w, char_h, gap = 5 * scale, 7 * scale, 2 * scale
    text_w = len(text) * char_w + max(0, len(text) - 1) * gap
    pw, ph = text_w + 68, char_h + 32
    rad = ph // 2
    x0, y0 = cx - pw // 2, cy - ph // 2
    x1, y1 = x0 + pw, y0 + ph

    yy, xx = np.mgrid[y0:y1, x0:x1]
    px = np.clip(xx, x0 + rad, x1 - rad)
    dist = np.sqrt((xx - px) ** 2 + (yy - cy) ** 2) - rad
    cov = np.clip(0.5 - dist, 0.0, 1.0)[..., None]

    pill_col = np.array([0.13, 0.13, 0.15], dtype=np.float32).reshape((1, 1, 3))
    canvas[y0:y1, x0:x1] = canvas[y0:y1, x0:x1] * (1.0 - cov) + pill_col * cov

    tx, ty = cx - text_w // 2, cy - char_h // 2
    txt_col = np.array([0.97, 0.96, 0.93], dtype=np.float32)
    for ch in text:
        glyph = FONT_5X7.get(ch, FONT_5X7[" "])
        for r_i, row in enumerate(glyph):
            for c_i, bit in enumerate(row):
                if bit == "1":
                    canvas[
                        ty + r_i * scale : ty + (r_i + 1) * scale,
                        tx + c_i * scale : tx + (c_i + 1) * scale,
                    ] = txt_col
        tx += char_w + gap


def render_previews(cam_obj):
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp_png = os.path.join(tmpdir, "tmp_view.png")

        # 1) Hero 3/4 preview (1280x1280, matching anh2.png angle — nose pointing front-left!)
        bpy.context.scene.cycles.samples = 64
        point_camera(
            cam_obj,
            loc=(1.75, -1.85, 0.86),
            target=(0.0, 0.02, 0.34),
            up_vec=(0.0, 0.0, 1.0),
            ortho=False,
            lens=54.0,
        )
        arr_34 = render_view_to_numpy(cam_obj, 1280, 1280, tmp_png)
        save_rgb_numpy_png(composite_over_bg(arr_34), PREVIEW_3_4_PATH)
        print(f"Rendered: {PREVIEW_3_4_PATH}")

        # 2) 6-view turnaround sheet (2400x1600 = 3x2 grid of 800x800 panels, matching anh1.png!)
        bpy.context.scene.cycles.samples = 48
        panel_w, panel_h = 800, 800
        views = [
            ("TRUOC",     ( 0.0, -3.2,  0.35), (0.0,  0.00, 0.35), (0.0,  0.0, 1.0), True,  1.28, 52.0),
            ("3/4 TRUOC", ( 1.85,-1.95, 0.84), (0.0,  0.03, 0.34), (0.0,  0.0, 1.0), False, 2.00, 54.0),
            ("BEN HONG",  ( 3.2,  0.05, 0.35), (0.0,  0.05, 0.35), (0.0,  0.0, 1.0), True,  2.15, 52.0),
            ("SAU",       ( 0.0,  3.2,  0.35), (0.0,  0.00, 0.35), (0.0,  0.0, 1.0), True,  1.28, 52.0),
            ("TREN",      ( 0.0,  0.05, 3.40), (0.0,  0.05, 0.30), (0.0, -1.0, 0.0), True,  2.20, 52.0),
            ("DUOI",      ( 0.0,  0.05,-3.40), (0.0,  0.05, 0.30), (0.0, -1.0, 0.0), True,  2.20, 52.0),
        ]

        canvas = np.zeros((panel_h * 2, panel_w * 3, 3), dtype=np.float32)
        bg_rgb = np.array(hex_to_srgb_rgb(BG_HEX), dtype=np.float32)
        canvas[:, :] = bg_rgb

        for idx, (label, loc, tgt, up, is_ortho, o_scale, lens) in enumerate(views):
            row = idx // 3
            col_i = idx % 3
            point_camera(cam_obj, loc, tgt, up_vec=up, ortho=is_ortho, ortho_scale=o_scale, lens=lens)
            raw = render_view_to_numpy(cam_obj, panel_w, panel_h - 90, tmp_png)
            comp = composite_over_bg(raw)
            y_off = row * panel_h + 15
            x_off = col_i * panel_w
            canvas[y_off : y_off + (panel_h - 90), x_off : x_off + panel_w] = comp
            draw_pill_label(canvas, x_off + panel_w // 2, row * panel_h + panel_h - 48, label, scale=4)

        save_rgb_numpy_png(canvas, PREVIEW_TURN_PATH)
        print(f"Rendered: {PREVIEW_TURN_PATH}")


# ==============================================================================
# 12. MAIN PIPELINE EXECUTION
# ==============================================================================
def main():
    clear_scene()
    char_col = get_or_create_collection("CHR_RollerCroc")
    studio_col = get_or_create_collection("Studio_Preview")

    mats = create_materials()

    root_obj = bpy.data.objects.new("CHR_RollerCroc_Root", None)
    root_obj.empty_display_type = "PLAIN_AXES"
    root_obj.empty_display_size = 0.25
    root_obj.location = (0.0, 0.0, 0.0)
    link_object(root_obj, char_col)

    body_obj = create_body_object(char_col, mats)
    body_obj.parent = root_obj

    belly_obj = create_belly_object(char_col, mats)
    belly_obj.parent = root_obj

    spikes_obj = create_spikes_object(char_col, mats, body_obj)
    spikes_obj.parent = root_obj

    eye_l = create_eye_object("Eye_L", +1.0, char_col, mats)
    eye_l.parent = root_obj

    eye_r = create_eye_object("Eye_R", -1.0, char_col, mats)
    eye_r.parent = root_obj

    teeth_obj = create_teeth_object(char_col, mats, body_obj)
    teeth_obj.parent = root_obj

    roller_group, drum_obj, cap_l, cap_r, axle_obj = create_roller_group(char_col, mats, root_obj)

    bpy.context.view_layer.update()

    all_meshes = [
        body_obj, belly_obj, spikes_obj, eye_l, eye_r, teeth_obj,
        drum_obj, cap_l, cap_r, axle_obj,
    ]
    all_char_objs = [root_obj, roller_group] + all_meshes

    # Run automated QA validation
    run_qa_checks(root_obj, all_meshes, roller_group, drum_obj, body_obj, belly_obj, axle_obj)

    # Setup studio lighting & cameras in separate collection
    cam_obj = setup_studio_render(studio_col)

    # Save clean .blend file
    bpy.ops.wm.save_as_mainfile(filepath=BLEND_PATH)
    print(f"Saved Blender file: {BLEND_PATH}")

    # Export clean .glb (character hierarchy ONLY, +Y Up, +Z Forward)
    bpy.ops.object.select_all(action="DESELECT")
    for obj in all_char_objs:
        obj.select_set(True)
    bpy.context.view_layer.objects.active = root_obj

    bpy.ops.export_scene.gltf(
        filepath=GLB_PATH,
        export_format="GLB",
        use_selection=True,
        export_yup=True,
        export_apply=True,
        export_materials="EXPORT",
    )
    print(f"Exported glTF 2.0: {GLB_PATH}")

    validate_exported_glb(GLB_PATH)

    # Render preview_3_4.png & preview_turnaround.png
    render_previews(cam_obj)

    print("\nALL TASKS COMPLETED SUCCESSFULLY!")


if __name__ == "__main__":
    main()
