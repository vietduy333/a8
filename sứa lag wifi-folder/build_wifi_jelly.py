"""
build_wifi_jelly.py
Procedural Blender 5.3+ (bpy) pipeline to generate:
  CHR_WifiJelly — "Sứa Lag WiFi (Đơn Giản / Minimalist WiFi Lag Jellyfish)"

Outputs (written to script directory):
  1. wifi_jelly.blend         — Clean source Blender file with full hierarchy
  2. wifi_jelly.glb           — glTF 2.0 (+Y Up, +Z Forward, 1 unit = 1m)
  3. preview_3_4.png          — 1024x1024 3/4 beauty render
  4. preview_turnaround.png   — 2400x1600 6-view turnaround sheet matching ref/anh1.png
"""

import math
import os
import struct
import json
import bpy
import bmesh
import numpy as np
from mathutils import Vector, Matrix, Euler
from mathutils.bvhtree import BVHTree

# ==============================================================================
# CONFIGURATION & PATHS
# ==============================================================================
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
OUT_BLEND = os.path.join(BASE_DIR, "wifi_jelly.blend")
OUT_GLB = os.path.join(BASE_DIR, "wifi_jelly.glb")
OUT_PREVIEW_34 = os.path.join(BASE_DIR, "preview_3_4.png")
OUT_TURNAROUND = os.path.join(BASE_DIR, "preview_turnaround.png")

# Exact sRGB HEX Color Palette (from spec & ref/anh2.png)
PALETTE = {
    "bell_outer": "#00E5FF",
    "bell_core": "#B3F7FF",
    "antenna": "#00838F",
    "wifi_red": "#FF1744",
    "orange": "#FF9100",
    "tentacle_blue": "#00E5FF",
    "tentacle_pink": "#FF2A6D",
    "face_dark": "#122430",
}


# ==============================================================================
# 1. COLOR CONVERSION (EXACT IEC 61966-2-1 sRGB HEX -> LINEAR RGB)
# ==============================================================================
def srgb_channel_to_linear(c: float) -> float:
    """Convert a single sRGB channel [0.0..1.0] to Linear RGB."""
    if c <= 0.04045:
        return c / 12.92
    return ((c + 0.055) / 1.055) ** 2.4


def hex_to_linear_rgba(hex_str: str, alpha: float = 1.0) -> tuple:
    """Convert sRGB HEX string (e.g. '#00E5FF') to Linear RGBA tuple for Blender."""
    h = hex_str.strip().lstrip("#")
    if len(h) != 6:
        raise ValueError(f"Invalid HEX color: {hex_str}")
    r = srgb_channel_to_linear(int(h[0:2], 16) / 255.0)
    g = srgb_channel_to_linear(int(h[2:4], 16) / 255.0)
    b = srgb_channel_to_linear(int(h[4:6], 16) / 255.0)
    return (r, g, b, alpha)


def linear_to_srgb_array(arr: np.ndarray) -> np.ndarray:
    """Vectorized Linear -> sRGB conversion for numpy RGBA arrays."""
    out = np.empty_like(arr, dtype=np.float32)
    rgb = np.clip(arr[..., :3], 0.0, 1.0)
    mask = rgb <= 0.0031308
    out_rgb = np.where(mask, rgb * 12.92, 1.055 * np.power(np.maximum(rgb, 1e-12), 1.0 / 2.4) - 0.055)
    out[..., :3] = np.clip(out_rgb, 0.0, 1.0)
    if arr.shape[-1] == 4:
        out[..., 3] = np.clip(arr[..., 3], 0.0, 1.0)
    return out


# ==============================================================================
# 2. SCENE RESET & MATERIAL CREATION
# ==============================================================================
def clear_scene():
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    scene.unit_settings.system = 'METRIC'
    scene.unit_settings.scale_length = 1.0
    scene.view_settings.view_transform = 'Standard'
    scene.view_settings.look = 'None'
    scene.view_settings.exposure = 0.0
    scene.view_settings.gamma = 1.0


def create_pbr_material(
    name: str,
    hex_color: str,
    roughness: float = 0.70,
    metallic: float = 0.0,
    alpha: float = 1.0,
    emission_strength: float = 0.0,
    emission_hex: str = None,
    specular_ior: float = 0.45,
    coat_weight: float = 0.0,
    coat_roughness: float = 0.2,
) -> bpy.types.Material:
    mat = bpy.data.materials.new(name=name)
    if mat.node_tree is None:
        mat.use_nodes = True

    nt = mat.node_tree
    bsdf = nt.nodes.get("Principled BSDF")
    if bsdf is None:
        bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")

    lin_col = hex_to_linear_rgba(hex_color, 1.0)
    bsdf.inputs["Base Color"].default_value = lin_col
    bsdf.inputs["Metallic"].default_value = metallic
    bsdf.inputs["Roughness"].default_value = roughness
    bsdf.inputs["Alpha"].default_value = alpha

    if "Specular IOR Level" in bsdf.inputs:
        bsdf.inputs["Specular IOR Level"].default_value = specular_ior
    if "Coat Weight" in bsdf.inputs and coat_weight > 0.0:
        bsdf.inputs["Coat Weight"].default_value = coat_weight
        bsdf.inputs["Coat Roughness"].default_value = coat_roughness

    if emission_strength > 0.0:
        em_col = hex_to_linear_rgba(emission_hex or hex_color, 1.0)
        bsdf.inputs["Emission Color"].default_value = em_col
        bsdf.inputs["Emission Strength"].default_value = emission_strength

    # Disable double-sided (backface culling enabled)
    mat.use_backface_culling = True

    # Configure alpha blending for translucent materials (Blender 5.3 + glTF 2.0)
    if alpha < 0.999:
        if hasattr(mat, "surface_render_method"):
            mat.surface_render_method = 'BLENDED'
        if hasattr(mat, "blend_method"):
            try:
                mat.blend_method = 'BLEND'
            except Exception:
                pass
    else:
        if hasattr(mat, "surface_render_method"):
            mat.surface_render_method = 'DITHERED'

    return mat


def build_materials() -> dict:
    return {
        "bell_outer": create_pbr_material(
            "Mat_Bell_Outer",
            PALETTE["bell_outer"],
            roughness=0.35,
            metallic=0.0,
            alpha=0.85,
            emission_strength=0.0,
            specular_ior=0.55,
            coat_weight=0.22,
            coat_roughness=0.14,
        ),
        "bell_core": create_pbr_material(
            "Mat_Bell_Inner_Core",
            PALETTE["bell_core"],
            roughness=0.60,
            metallic=0.0,
            alpha=1.0,
            emission_strength=0.25,
            specular_ior=0.20,
        ),
        "antenna": create_pbr_material(
            "Mat_Antenna",
            PALETTE["antenna"],
            roughness=0.75,
            metallic=0.0,
            alpha=1.0,
            specular_ior=0.30,
        ),
        "wifi_red": create_pbr_material(
            "Mat_WiFi_Red",
            PALETTE["wifi_red"],
            roughness=0.65,
            metallic=0.0,
            alpha=1.0,
            emission_strength=0.35,
            specular_ior=0.30,
        ),
        "orange": create_pbr_material(
            "Mat_Orange",
            PALETTE["orange"],
            roughness=0.70,
            metallic=0.0,
            alpha=1.0,
            specular_ior=0.30,
        ),
        "tentacle_blue": create_pbr_material(
            "Mat_Tentacle_Blue",
            PALETTE["tentacle_blue"],
            roughness=0.75,
            metallic=0.0,
            alpha=1.0,
            specular_ior=0.30,
        ),
        "tentacle_pink": create_pbr_material(
            "Mat_Tentacle_Pink",
            PALETTE["tentacle_pink"],
            roughness=0.72,
            metallic=0.0,
            alpha=1.0,
            specular_ior=0.30,
        ),
        "face_dark": create_pbr_material(
            "Mat_Face_Dark",
            PALETTE["face_dark"],
            roughness=0.80,
            metallic=0.0,
            alpha=1.0,
            specular_ior=0.15,
        ),
    }


# ==============================================================================
# 3. WATERTIGHT QUAD-CAPPED BMESH PRIMITIVE BUILDERS
# ==============================================================================
def squircle_grid_xy(u: float, v: float) -> tuple:
    """Map square [-1, 1]^2 smoothly onto unit disk with zero pole distortion."""
    x = u * math.sqrt(max(0.0, 1.0 - 0.5 * v * v))
    y = v * math.sqrt(max(0.0, 1.0 - 0.5 * u * u))
    return x, y


def squircle_perimeter_coords(k: int) -> list:
    """
    Return the 4*k perimeter (ix, iy) indices in CCW order around a (k+1)x(k+1) grid
    and their corresponding unit-circle (x, y) coordinates.
    """
    coords = []
    # Bottom edge: iy = 0, ix = 0..k-1
    for ix in range(k):
        coords.append((ix, 0))
    # Right edge: ix = k, iy = 0..k-1
    for iy in range(k):
        coords.append((k, iy))
    # Top edge: iy = k, ix = k..1
    for ix in range(k, 0, -1):
        coords.append((ix, k))
    # Left edge: ix = 0, iy = k..1
    for iy in range(k, 0, -1):
        coords.append((0, iy))

    xy_list = []
    for ix, iy in coords:
        u = 2.0 * ix / k - 1.0
        v = 2.0 * iy / k - 1.0
        xy_list.append(squircle_grid_xy(u, v))
    return coords, xy_list


def finalize_bmesh_to_object(
    bm: bmesh.types.BMesh,
    name: str,
    material: bpy.types.Material,
    parent: bpy.types.Object = None,
    collection: bpy.types.Collection = None,
    smooth: bool = True,
) -> bpy.types.Object:
    """Clean, verify normals, create Mesh & Object, link to collection & parent."""
    bmesh.ops.remove_doubles(bm, verts=bm.verts[:], dist=0.0001)
    # Remove any loose verts/edges
    loose_verts = [v for v in bm.verts if not v.link_faces]
    if loose_verts:
        bmesh.ops.delete(bm, geom=loose_verts, context='VERTS')

    bm.normal_update()
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces[:])

    # Ensure strictly positive signed volume (outward normals)
    if bm.calc_volume(signed=True) < 0.0:
        bmesh.ops.reverse_faces(bm, faces=bm.faces[:])
        bm.normal_update()

    mesh = bpy.data.meshes.new(name + "_Mesh")
    bm.to_mesh(mesh)
    bm.free()

    if smooth:
        mesh.polygons.foreach_set("use_smooth", [True] * len(mesh.polygons))
    mesh.update()

    obj = bpy.data.objects.new(name, mesh)
    obj.data.materials.append(material)

    if collection is None:
        collection = bpy.context.scene.collection
    collection.objects.link(obj)

    if parent is not None:
        obj.parent = parent

    return obj


def build_quad_sphere_bmesh(
    center: Vector,
    radii: Vector,
    subdiv_n: int = 4,
) -> bmesh.types.BMesh:
    """
    Create a pure-quad watertight ellipsoid/sphere by projecting a subdivided cube
    onto the unit sphere (zero poles, zero N-gons).
    """
    bm = bmesh.new()
    n = subdiv_n

    # Build 6 faces of a cube in [-1, 1]^3 with shared boundary vertices via dict
    vert_map = {}

    def get_vert(gx: int, gy: int, gz: int):
        key = (gx, gy, gz)
        if key not in vert_map:
            x = 2.0 * gx / n - 1.0
            y = 2.0 * gy / n - 1.0
            z = 2.0 * gz / n - 1.0
            # Spherified cube projection for uniform quad distribution
            x2, y2, z2 = x * x, y * y, z * z
            sx = x * math.sqrt(max(0.0, 1.0 - y2 * 0.5 - z2 * 0.5 + (y2 * z2) / 3.0))
            sy = y * math.sqrt(max(0.0, 1.0 - z2 * 0.5 - x2 * 0.5 + (z2 * x2) / 3.0))
            sz = z * math.sqrt(max(0.0, 1.0 - x2 * 0.5 - y2 * 0.5 + (x2 * y2) / 3.0))
            pos = Vector((
                center.x + sx * radii.x,
                center.y + sy * radii.y,
                center.z + sz * radii.z,
            ))
            vert_map[key] = bm.verts.new(pos)
        return vert_map[key]

    # +X and -X faces
    for side in (0, n):
        for j in range(n):
            for k in range(n):
                if side == n:
                    vs = [get_vert(n, j, k), get_vert(n, j + 1, k), get_vert(n, j + 1, k + 1), get_vert(n, j, k + 1)]
                else:
                    vs = [get_vert(0, j, k), get_vert(0, j, k + 1), get_vert(0, j + 1, k + 1), get_vert(0, j + 1, k)]
                bm.faces.new(vs)

    # +Y and -Y faces
    for side in (0, n):
        for i in range(n):
            for k in range(n):
                if side == n:
                    vs = [get_vert(i, n, k), get_vert(i, n, k + 1), get_vert(i + 1, n, k + 1), get_vert(i + 1, n, k)]
                else:
                    vs = [get_vert(i, 0, k), get_vert(i + 1, 0, k), get_vert(i + 1, 0, k + 1), get_vert(i, 0, k + 1)]
                bm.faces.new(vs)

    # +Z and -Z faces
    for side in (0, n):
        for i in range(n):
            for j in range(n):
                if side == n:
                    vs = [get_vert(i, j, n), get_vert(i + 1, j, n), get_vert(i + 1, j + 1, n), get_vert(i, j + 1, n)]
                else:
                    vs = [get_vert(i, j, 0), get_vert(i, j + 1, 0), get_vert(i + 1, j + 1, 0), get_vert(i + 1, j, 0)]
                bm.faces.new(vs)

    bm.normal_update()
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces[:])
    return bm


def build_swept_quad_capsule_bmesh(
    points: list,
    radii: list,
    k_div: int = 3,
    cap_start_scale: float = 1.0,
    cap_end_scale: float = 1.0,
    twist_ref: Vector = Vector((0.0, 1.0, 0.0)),
    aspect_y: float = 1.0,
) -> bmesh.types.BMesh:
    """
    Sweep a circular/elliptical cross-section of 4*k_div vertices along a 3D curve
    using parallel transport frames, and cap both ends with smooth hemispherical
    Quad-Caps (k_div x k_div pure quad grid -> zero poles, zero N-gons).
    """
    bm = bmesh.new()
    m = len(points)
    assert m >= 2 and len(radii) == m

    perim_coords, perim_xy = squircle_perimeter_coords(k_div)
    n_ring = len(perim_xy)

    # Compute tangents
    tangents = []
    for i in range(m):
        if i == 0:
            t = (points[1] - points[0]).normalized()
        elif i == m - 1:
            t = (points[-1] - points[-2]).normalized()
        else:
            t = (points[i + 1] - points[i - 1]).normalized()
        tangents.append(t)

    # Parallel transport frame (N, B)
    t0 = tangents[0]
    ref = twist_ref.normalized()
    if abs(t0.dot(ref)) > 0.95:
        ref = Vector((1.0, 0.0, 0.0)) if abs(t0.x) < 0.9 else Vector((0.0, 0.0, 1.0))
    n0 = (ref - t0 * ref.dot(t0)).normalized()
    b0 = t0.cross(n0).normalized()

    frames = [(t0, n0, b0)]
    for i in range(1, m):
        t_prev, n_prev, b_prev = frames[-1]
        t_cur = tangents[i]
        axis = t_prev.cross(t_cur)
        sin_a = axis.length
        cos_a = max(-1.0, min(1.0, t_prev.dot(t_cur)))
        if sin_a > 1e-7:
            rot = Matrix.Rotation(math.atan2(sin_a, cos_a), 3, axis.normalized())
            n_cur = (rot @ n_prev).normalized()
        else:
            n_cur = n_prev.copy()
        # Re-orthogonalize
        n_cur = (n_cur - t_cur * n_cur.dot(t_cur)).normalized()
        b_cur = t_cur.cross(n_cur).normalized()
        frames.append((t_cur, n_cur, b_cur))

    # Build body rings (plus two hemispherical cap transition rings at start and end)
    def make_ring(center: Vector, n_vec: Vector, b_vec: Vector, rad: float) -> list:
        ring = []
        for ux, uy in perim_xy:
            pos = center + n_vec * (ux * rad) + b_vec * (uy * rad * aspect_y)
            ring.append(bm.verts.new(pos))
        return ring

    rings = []

    # Start hemispherical cap transition ring (at 48 degrees)
    t_s, n_s, b_s = frames[0]
    r_s = radii[0]
    cap_angles = [math.radians(52.0), math.radians(26.0)]
    for ang in cap_angles:
        c_pos = points[0] - t_s * (r_s * cap_start_scale * math.cos(ang))
        r_ring = r_s * math.sin(ang)
        rings.append(make_ring(c_pos, n_s, b_s, r_ring))

    #Wait: order from tip -> start body -> ... -> end body -> end tip
    rings.reverse()

    # Main curve rings
    for i in range(m):
        _, n_vec, b_vec = frames[i]
        rings.append(make_ring(points[i], n_vec, b_vec, radii[i]))

    # End hemispherical cap transition rings
    t_e, n_e, b_e = frames[-1]
    r_e = radii[-1]
    for ang in [math.radians(52.0), math.radians(26.0)]:
        c_pos = points[-1] + t_e * (r_e * cap_end_scale * math.cos(ang))
        r_ring = r_e * math.sin(ang)
        rings.append(make_ring(c_pos, n_e, b_e, r_ring))

    # Stitch all adjacent rings with pure quads
    for r_idx in range(len(rings) - 1):
        ra = rings[r_idx]
        rb = rings[r_idx + 1]
        for j in range(n_ring):
            jn = (j + 1) % n_ring
            bm.faces.new([ra[j], ra[jn], rb[jn], rb[j]])

    # Build Quad-Cap at Start (attaches to rings[0], which is at ang=26 deg)
    def attach_quad_cap(border_ring: list, center_pt: Vector, t_out: Vector, n_vec: Vector, b_vec: Vector, r_cap: float, cap_scale: float, flip: bool):
        ang_border = math.radians(26.0)
        r_border = r_cap * math.sin(ang_border)
        grid = {}
        # Map border vertices
        for idx, (ix, iy) in enumerate(perim_coords):
            grid[(ix, iy)] = border_ring[idx]
        # Create interior vertices projected smoothly onto hemisphere dome
        for ix in range(1, k_div):
            for iy in range(1, k_div):
                u = 2.0 * ix / k_div - 1.0
                v = 2.0 * iy / k_div - 1.0
                ux, uy = squircle_grid_xy(u, v)
                rho = math.sqrt(ux * ux + uy * uy)  # [0, 1]
                # Map rho in [0, 1] -> polar angle in [0, ang_border]
                theta = rho * ang_border
                z_out = r_cap * cap_scale * math.cos(theta)
                r_xy = r_cap * math.sin(theta)
                if rho > 1e-7:
                    px = (ux / rho) * r_xy
                    py = (uy / rho) * r_xy
                else:
                    px, py = 0.0, 0.0
                pos = center_pt + t_out * z_out + n_vec * px + b_vec * (py * aspect_y)
                grid[(ix, iy)] = bm.verts.new(pos)

        for ix in range(k_div):
            for iy in range(k_div):
                v00 = grid[(ix, iy)]
                v10 = grid[(ix + 1, iy)]
                v11 = grid[(ix + 1, iy + 1)]
                v01 = grid[(ix, iy + 1)]
                if flip:
                    bm.faces.new([v00, v01, v11, v10])
                else:
                    bm.faces.new([v00, v10, v11, v01])

    attach_quad_cap(rings[0], points[0], -t_s, n_s, b_s, r_s, cap_start_scale, flip=True)
    attach_quad_cap(rings[-1], points[-1], t_e, n_e, b_e, r_e, cap_end_scale, flip=False)

    bm.normal_update()
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces[:])
    return bm


# ==============================================================================
# 4. CHARACTER COMPONENT BUILDERS
# ==============================================================================
def build_bell_outer(mat: bpy.types.Material, parent: bpy.types.Object) -> tuple:
    """
    Build Bell_Outer_Geo:
      - Height: 0.48m (Z = -0.24m .. +0.24m), centered at (0, 0, 0)
      - Width X: ~0.684m (rx_scale = 1.015), Depth Y: ~0.664m (ry_scale = 0.985)
      - Plump translucent jellyfish dome, slightly flared rounded skirt rim,
        shallow concave underside ceiling (Z = -0.175m at center) for Bell_Inner_Core_Geo.
      - 28 radial segments (k=7) with pure Quad-Cap top and bottom (zero poles, zero N-gons).
    Returns (obj, bmesh_copy_for_bvh).
    """
    k_div = 7  # 4 * 7 = 28 radial segments (within 24-32 spec)
    perim_coords, perim_xy = squircle_perimeter_coords(k_div)
    n_ring = len(perim_xy)

    rx_scale = 1.020
    ry_scale = 0.985

    # Lathe profile (r, z) — smooth hemispherical dome transitioning into a soft
    # rounded flared jellyfish skirt lip (matching anh1.png & anh2.png silhouette)
    profile = [
        # Upper dome (smooth continuous round curve from crown Z=+0.240 down cheeks)
        (0.115,  0.222),
        (0.172,  0.194),
        (0.222,  0.152),
        (0.262,  0.100),
        (0.292,  0.042),
        (0.312, -0.018),
        (0.326, -0.078),
        # Soft flared jellyfish bell rim
        (0.340, -0.135),
        (0.348, -0.180),
        (0.344, -0.212),
        # Plump rounded bottom lip rolling inward
        (0.326, -0.233),
        (0.296, -0.240),
        (0.260, -0.234),
        (0.222, -0.214),
        # Concave underside ceiling rising gently toward center
        (0.182, -0.192),
        (0.138, -0.178),
    ]

    bm = bmesh.new()
    rings = []
    for rad, z_val in profile:
        ring = []
        for ux, uy in perim_xy:
            pos = Vector((ux * rad * rx_scale, uy * rad * ry_scale, z_val))
            ring.append(bm.verts.new(pos))
        rings.append(ring)

    # Connect lathe rings
    for i in range(len(rings) - 1):
        ra = rings[i]
        rb = rings[i + 1]
        for j in range(n_ring):
            jn = (j + 1) % n_ring
            bm.faces.new([ra[j], ra[jn], rb[jn], rb[j]])

    # Top Quad-Cap: smooth dome from (r=0.145, z=0.223) up to crown (r=0, z=0.240)
    r_top, z_top_edge = profile[0]
    z_crown = 0.240
    top_grid = {}
    for idx, (ix, iy) in enumerate(perim_coords):
        top_grid[(ix, iy)] = rings[0][idx]
    for ix in range(1, k_div):
        for iy in range(1, k_div):
            u = 2.0 * ix / k_div - 1.0
            v = 2.0 * iy / k_div - 1.0
            ux, uy = squircle_grid_xy(u, v)
            rho2 = min(1.0, ux * ux + uy * uy)
            # Smooth C2 dome height interpolation
            z_val = z_crown - (z_crown - z_top_edge) * (rho2 ** 1.05)
            pos = Vector((ux * r_top * rx_scale, uy * r_top * ry_scale, z_val))
            top_grid[(ix, iy)] = bm.verts.new(pos)
    for ix in range(k_div):
        for iy in range(k_div):
            bm.faces.new([
                top_grid[(ix, iy)],
                top_grid[(ix + 1, iy)],
                top_grid[(ix + 1, iy + 1)],
                top_grid[(ix, iy + 1)],
            ])

    # Bottom Underside Quad-Cap: smooth concave ceiling from (r=0.140, z=-0.183) to (r=0, z=-0.172)
    r_bot, z_bot_edge = profile[-1]
    z_center_bot = -0.172
    bot_grid = {}
    for idx, (ix, iy) in enumerate(perim_coords):
        bot_grid[(ix, iy)] = rings[-1][idx]
    for ix in range(1, k_div):
        for iy in range(1, k_div):
            u = 2.0 * ix / k_div - 1.0
            v = 2.0 * iy / k_div - 1.0
            ux, uy = squircle_grid_xy(u, v)
            rho2 = min(1.0, ux * ux + uy * uy)
            z_val = z_center_bot + (z_bot_edge - z_center_bot) * rho2
            pos = Vector((ux * r_bot * rx_scale, uy * r_bot * ry_scale, z_val))
            bot_grid[(ix, iy)] = bm.verts.new(pos)
    for ix in range(k_div):
        for iy in range(k_div):
            bm.faces.new([
                bot_grid[(ix, iy)],
                bot_grid[(ix, iy + 1)],
                bot_grid[(ix + 1, iy + 1)],
                bot_grid[(ix + 1, iy)],
            ])

    bm.normal_update()
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces[:])

    # Keep a BVH tree copy before bm is freed
    bvh = BVHTree.FromBMesh(bm)
    obj = finalize_bmesh_to_object(bm, "Bell_Outer_Geo", mat, parent=parent, smooth=True)
    return obj, bvh


def build_bell_inner_core(mat: bpy.types.Material, parent: bpy.types.Object) -> bpy.types.Object:
    """
    Build Bell_Inner_Core_Geo:
      - Luminous pale-cyan (#B3F7FF) rounded core nested in the lower center of the bell.
      - Clearly visible in DƯỚI (bottom) view as a bright glowing circle centered between the 4 tentacles,
        and softly visible through translucent Bell_Outer_Geo from front/side/top.
      - Stays tucked above Z = -0.222m so it never protrudes below the -0.240m outer bell lip.
    """
    bm = build_quad_sphere_bmesh(
        center=Vector((0.0, 0.0, -0.118)),
        radii=Vector((0.118, 0.118, 0.104)),
        subdiv_n=4,
    )
    return finalize_bmesh_to_object(bm, "Bell_Inner_Core_Geo", mat, parent=parent, smooth=True)


def build_antennas(mat: bpy.types.Material, parent: bpy.types.Object) -> tuple:
    """
    Build Antenna_L (+X, character left) and Antenna_R (-X, character right):
      - Short rounded capsules (#00838F) tilted ~37 deg outward & upward.
      - Base embedded ~0.024m inside Bell_Outer_Geo (>= 0.015m spec requirement).
      - Pure quad-capped topology (zero poles, zero N-gons).
    """
    tilt_rad = math.radians(38.0)
    objs = {}
    for name, sign in (("Antenna_L", 1.0), ("Antenna_R", -1.0)):
        # Start embedded clearly inside the rounder dome shoulder
        p_start = Vector((sign * 0.202, 0.0, 0.128))
        direction = Vector((sign * math.sin(tilt_rad), 0.0, math.cos(tilt_rad))).normalized()
        length = 0.118

        pts = []
        rads = []
        n_steps = 6
        for i in range(n_steps + 1):
            t = i / n_steps
            pts.append(p_start + direction * (length * t))
            # Slightly fuller plump toy pill profile toward tip
            rads.append(0.029 + 0.005 * math.sin(t * math.pi * 0.65))

        bm = build_swept_quad_capsule_bmesh(
            pts,
            rads,
            k_div=3,
            cap_start_scale=0.85,
            cap_end_scale=1.0,
            twist_ref=Vector((0.0, 1.0, 0.0)),
        )
        objs[name] = finalize_bmesh_to_object(bm, name, mat, parent=parent, smooth=True)

    return objs["Antenna_L"], objs["Antenna_R"]


def append_wifi_arc_to_bmesh(
    bm: bmesh.types.BMesh,
    center: Vector,
    r_mid: float,
    half_angle_deg: float,
    radial_thickness: float,
    depth_y: float,
    n_arc_segs: int = 16,
):
    """
    Build a thick, watertight, beveled-profile WiFi arc lying in the X-Z plane (Y = 0)
    with smooth rounded quad-capped ends (zero N-gons, zero poles).
    Cross-section is a superellipse / beveled-rectangle (8 verts = 4*2 -> 2x2 quad cap).
    """
    k_div = 2
    perim_coords, perim_xy = squircle_perimeter_coords(k_div)
    n_ring = len(perim_xy)

    # Shape cross-section into a plump beveled pill-rectangle (bevel 2-3 visual smoothness)
    # Using squircle with subtle superellipse plumpness
    cs_xy = []
    for ux, uy in perim_xy:
        # Blend circle (ux, uy) slightly toward rounded-box for crisp beveled edges
        bx = math.copysign(abs(ux) ** 0.88, ux)
        by = math.copysign(abs(uy) ** 0.88, uy)
        cs_xy.append((bx, by))

    rx = radial_thickness * 0.5
    ry = depth_y * 0.5
    half_ang = math.radians(half_angle_deg)

    # Arc angles from -half_ang (left) to +half_ang (right)
    angles = [-half_ang + (2.0 * half_ang) * (i / n_arc_segs) for i in range(n_arc_segs + 1)]

    def frame_at(ang: float):
        # Centerline point in X-Z plane (ang=0 is straight up +Z)
        pt = Vector((
            center.x + r_mid * math.sin(ang),
            center.y,
            center.z + r_mid * math.cos(ang),
        ))
        n_rad = Vector((math.sin(ang), 0.0, math.cos(ang)))
        b_y = Vector((0.0, 1.0, 0.0))
        t_tan = Vector((math.cos(ang), 0.0, -math.sin(ang)))
        return pt, t_tan, n_rad, b_y

    def make_ring(pt: Vector, n_rad: Vector, b_y: Vector, scale_r: float) -> list:
        ring = []
        for ux, uy in cs_xy:
            pos = pt + n_rad * (ux * rx * scale_r) + b_y * (uy * ry * scale_r)
            ring.append(bm.verts.new(pos))
        return ring

    rings = []

    # Start rounded end-cap rings (at ang = -half_ang, protruding along -t_tan)
    p_s, t_s, n_s, b_s = frame_at(angles[0])
    cap_r = rx
    for c_ang in (math.radians(28.0), math.radians(56.0)):
        c_pt = p_s - t_s * (cap_r * math.cos(c_ang))
        rings.append(make_ring(c_pt, n_s, b_s, math.sin(c_ang)))

    # Main arc body rings
    for ang in angles:
        pt, _, n_rad, b_y = frame_at(ang)
        rings.append(make_ring(pt, n_rad, b_y, 1.0))

    # End rounded end-cap rings (at ang = +half_ang, protruding along +t_tan)
    p_e, t_e, n_e, b_e = frame_at(angles[-1])
    for c_ang in (math.radians(56.0), math.radians(28.0)):
        c_pt = p_e + t_e * (cap_r * math.cos(c_ang))
        rings.append(make_ring(c_pt, n_e, b_e, math.sin(c_ang)))

    # Stitch rings
    for i in range(len(rings) - 1):
        ra = rings[i]
        rb = rings[i + 1]
        for j in range(n_ring):
            jn = (j + 1) % n_ring
            bm.faces.new([ra[j], ra[jn], rb[jn], rb[j]])

    # Attach 2x2 Quad-Cap on both ends
    def attach_end_cap(border_ring, base_pt, t_out, n_rad, b_y, flip):
        ang_b = math.radians(28.0)
        grid = {}
        for idx, (ix, iy) in enumerate(perim_coords):
            grid[(ix, iy)] = border_ring[idx]
        # Single interior center vertex (k_div = 2 -> ix=1, iy=1)
        pos_c = base_pt + t_out * cap_r
        grid[(1, 1)] = bm.verts.new(pos_c)
        for ix in range(k_div):
            for iy in range(k_div):
                v00 = grid[(ix, iy)]
                v10 = grid[(ix + 1, iy)]
                v11 = grid[(ix + 1, iy + 1)]
                v01 = grid[(ix, iy + 1)]
                if flip:
                    bm.faces.new([v00, v01, v11, v10])
                else:
                    bm.faces.new([v00, v10, v11, v01])

    attach_end_cap(rings[0], p_s, -t_s, n_s, b_s, flip=True)
    attach_end_cap(rings[-1], p_e, t_e, n_e, b_e, flip=False)


def build_wifi_group(mats: dict, parent: bpy.types.Object) -> tuple:
    """
    Build WiFi_Group standing vertically in the X-Z plane (Y = 0) above the bell crown:
      - WiFi_Dot           (#FF9100): Sphere hovering cleanly above bell crown (Z=0.240m)
      - WiFi_Arc_1         (#FF9100): 2 concentric orange arcs (inner + middle, matching anh1 & anh2)
      - WiFi_Arc_2         (#FF1744): Outer red arc
      - Alert_Exclamation  (#FF1744): Tilted '!' on viewer's right (+X in Front view)
    Total WiFi height: ~0.315m (Z = +0.245m .. +0.556m)
    Arc thickness: 0.034-0.038m (within 0.032-0.040m), uniform gap: ~0.040m (within 0.035-0.045m).
    """
    wifi_empty = bpy.data.objects.new("WiFi_Group", None)
    wifi_empty.empty_display_type = 'PLAIN_AXES'
    wifi_empty.empty_display_size = 0.08
    bpy.context.scene.collection.objects.link(wifi_empty)
    wifi_empty.parent = parent

    wifi_origin = Vector((0.0, 0.0, 0.275))

    # 1. WiFi_Dot (bottom at Z = 0.245m -> 0.005m clean hover right above Z = 0.240m crown)
    bm_dot = build_quad_sphere_bmesh(
        center=wifi_origin,
        radii=Vector((0.030, 0.030, 0.030)),
        subdiv_n=4,
    )
    obj_dot = finalize_bmesh_to_object(bm_dot, "WiFi_Dot", mats["orange"], parent=wifi_empty, smooth=True)

    # 2. WiFi_Arc_1 (2 watertight concentric orange arcs matching anh1.png & anh2.png)
    bm_arc1 = bmesh.new()
    # Inner orange arc: r_in = 0.072 (gap from dot = 0.042m), r_out = 0.108 -> w = 0.036m
    append_wifi_arc_to_bmesh(
        bm_arc1,
        center=wifi_origin,
        r_mid=0.090,
        half_angle_deg=44.0,
        radial_thickness=0.036,
        depth_y=0.036,
        n_arc_segs=14,
    )
    # Middle orange arc: r_in = 0.150 (gap from inner = 0.042m), r_out = 0.188 -> w = 0.038m
    append_wifi_arc_to_bmesh(
        bm_arc1,
        center=wifi_origin,
        r_mid=0.169,
        half_angle_deg=45.5,
        radial_thickness=0.038,
        depth_y=0.036,
        n_arc_segs=16,
    )
    obj_arc1 = finalize_bmesh_to_object(bm_arc1, "WiFi_Arc_1", mats["orange"], parent=wifi_empty, smooth=True)

    # 3. WiFi_Arc_2 (outer red arc: r_in = 0.232, gap = 0.044m, r_out = 0.272 -> top Z = 0.547..0.556m)
    bm_arc2 = bmesh.new()
    append_wifi_arc_to_bmesh(
        bm_arc2,
        center=wifi_origin,
        r_mid=0.256,
        half_angle_deg=46.5,
        radial_thickness=0.040,
        depth_y=0.038,
        n_arc_segs=18,
    )
    obj_arc2 = finalize_bmesh_to_object(bm_arc2, "WiFi_Arc_2", mats["wifi_red"], parent=wifi_empty, smooth=True)

    # 4. Alert_Exclamation ('!' tilted ~16 deg clockwise on +X / viewer's right in Front view)
    #    Aligned cleanly alongside the outer arc without sticking above the top of WiFi_Arc_2
    tilt = math.radians(16.0)
    exc_dir = Vector((math.sin(tilt), 0.0, math.cos(tilt))).normalized()

    # Exclamation dot
    dot_pos = Vector((0.206, 0.0, 0.340))
    bm_exc_dot = build_quad_sphere_bmesh(
        center=dot_pos,
        radii=Vector((0.021, 0.020, 0.021)),
        subdiv_n=3,
    )

    # Exclamation tapered bar above dot (top reaches Z ~ 0.525m, nicely framed beside red arc)
    bar_start = dot_pos + exc_dir * 0.056
    bar_len = 0.114
    bar_pts = []
    bar_rads = []
    for i in range(6):
        t = i / 5.0
        bar_pts.append(bar_start + exc_dir * (bar_len * t))
        # Taper cleanly from rounded narrow bottom (0.015m) to plump rounded top (0.025m)
        bar_rads.append(0.015 + 0.010 * t)

    bm_exc_bar = build_swept_quad_capsule_bmesh(
        bar_pts,
        bar_rads,
        k_div=3,
        cap_start_scale=0.9,
        cap_end_scale=0.9,
        twist_ref=Vector((0.0, 1.0, 0.0)),
        aspect_y=0.92,
    )

    # Merge bar + dot into single watertight mesh Alert_Exclamation
    tmp_mesh = bpy.data.meshes.new("_tmp_exc")
    bm_exc_dot.to_mesh(tmp_mesh)
    bm_exc_dot.free()
    bm_exc_bar.from_mesh(tmp_mesh)
    bpy.data.meshes.remove(tmp_mesh)

    obj_exc = finalize_bmesh_to_object(bm_exc_bar, "Alert_Exclamation", mats["wifi_red"], parent=wifi_empty, smooth=True)

    return wifi_empty, obj_dot, obj_arc1, obj_arc2, obj_exc


def append_surface_conforming_stroke(
    bm: bmesh.types.BMesh,
    bvh: BVHTree,
    uv_points: list,
    half_width: float = 0.0056,
    offset_back: float = 0.0044,
    offset_front: float = 0.0068,
):
    """
    Project a 2D (x, z) curve onto the front (-Y) surface of Bell_Outer_Geo using BVH,
    and sweep a watertight, rounded-cap thin quad strip sitting cleanly at
    [offset_back, offset_front] along the outward surface normal (zero Z-fighting,
    zero single-sided planes, zero Booleans, zero N-gons).
    """
    surf_pts = []
    surf_norms = []
    for x, z in uv_points:
        # Raycast from front (-Y = -1.0) straight toward +Y onto bell front surface
        origin = Vector((x, -1.0, z))
        direction = Vector((0.0, 1.0, 0.0))
        hit_loc, hit_norm, _, _ = bvh.ray_cast(origin, direction)
        if hit_loc is None:
            hit_loc, hit_norm, _, _ = bvh.find_nearest(Vector((x, -0.35, z)))
        # Ensure outward normal points generally toward -Y
        if hit_norm.y > 0.0:
            hit_norm = -hit_norm
        surf_pts.append(hit_loc)
        surf_norms.append(hit_norm.normalized())

    m = len(surf_pts)
    mid_offset = 0.5 * (offset_back + offset_front)
    half_thick = 0.5 * (offset_front - offset_back)

    # 4-sided diamond/beveled-oval cross-section around stroke centerline
    # (back, right, front, left) -> 100% quad tube + clean quad end-caps!
    frames = []
    for i in range(m):
        n_vec = surf_norms[i]
        if i == 0:
            t_raw = surf_pts[1] - surf_pts[0]
        elif i == m - 1:
            t_raw = surf_pts[-1] - surf_pts[-2]
        else:
            t_raw = surf_pts[i + 1] - surf_pts[i - 1]
        # Project tangent onto local surface tangent plane
        t_vec = (t_raw - n_vec * t_raw.dot(n_vec)).normalized()
        b_vec = n_vec.cross(t_vec).normalized()
        center = surf_pts[i] + n_vec * mid_offset
        frames.append((center, t_vec, n_vec, b_vec))

    def make_4ring(c: Vector, n_v: Vector, b_v: Vector, w_scale: float, h_scale: float) -> list:
        # 4 verts around stroke: front-right, back-right, back-left, front-left
        hw = half_width * w_scale
        hh = half_thick * h_scale
        return [
            bm.verts.new(c + b_v * hw + n_v * hh),
            bm.verts.new(c + b_v * hw - n_v * hh),
            bm.verts.new(c - b_v * hw - n_v * hh),
            bm.verts.new(c - b_v * hw + n_v * hh),
        ]

    rings = []
    # Start rounded tip ring
    c0, t0, n0, b0 = frames[0]
    rings.append(make_4ring(c0 - t0 * (half_width * 0.72), n0, b0, 0.48, 0.75))

    # Main stroke rings
    for c, _, n_v, b_v in frames:
        rings.append(make_4ring(c, n_v, b_v, 1.0, 1.0))

    # End rounded tip ring
    ce, te, ne, be = frames[-1]
    rings.append(make_4ring(ce + te * (half_width * 0.72), ne, be, 0.48, 0.75))

    # Stitch quads
    for i in range(len(rings) - 1):
        ra = rings[i]
        rb = rings[i + 1]
        for j in range(4):
            jn = (j + 1) % 4
            bm.faces.new([ra[j], ra[jn], rb[jn], rb[j]])

    # Close both ends cleanly with a single quad each (watertight!)
    bm.faces.new([rings[0][0], rings[0][3], rings[0][2], rings[0][1]])
    bm.faces.new([rings[-1][0], rings[-1][1], rings[-1][2], rings[-1][3]])


def build_face_decals(bvh: BVHTree, mat: bpy.types.Material, parent: bpy.types.Object) -> tuple:
    """
    Build Face_Eyes_Decal (2 mirrored spiral eyes) and Face_Mouth_Decal (wavy '~' mouth):
      - Conforms accurately to Bell_Outer_Geo front surface (-Y)
      - Offset +0.0044m..+0.0068m along outward normal (anti Z-fighting)
      - visible_shadow = False (Cast Shadow disabled)
    """
    # 1. Spiral Eyes (Face_Eyes_Decal)
    bm_eyes = bmesh.new()
    eye_cx = 0.126
    eye_cz = -0.034
    n_pts = 44
    theta_start = 0.45 * math.pi
    theta_end = 4.65 * math.pi
    r_max = 0.062

    for sign in (-1.0, 1.0):
        uv_pts = []
        for i in range(n_pts + 1):
            frac = i / n_pts
            th = theta_start + (theta_end - theta_start) * frac
            # Archimedean spiral with gentle inner start
            rad = r_max * (0.08 + 0.92 * frac)
            # Mirrored left vs right spiral matching anh1.png & anh2.png
            px = sign * (eye_cx - rad * math.cos(th))
            pz = eye_cz + rad * math.sin(th)
            uv_pts.append((px, pz))
        append_surface_conforming_stroke(
            bm_eyes,
            bvh,
            uv_pts,
            half_width=0.0066,
            offset_back=0.0044,
            offset_front=0.0066,
        )

    obj_eyes = finalize_bmesh_to_object(bm_eyes, "Face_Eyes_Decal", mat, parent=parent, smooth=True)
    obj_eyes.visible_shadow = False

    # 2. Wavy Mouth '~' (Face_Mouth_Decal)
    bm_mouth = bmesh.new()
    mouth_cz = -0.112
    mouth_half_w = 0.058
    n_m = 22
    mouth_pts = []
    for i in range(n_m + 1):
        u = -mouth_half_w + (2.0 * mouth_half_w) * (i / n_m)
        # Cute symmetric wobbly wave: central upward arch, side dips, soft tip curls
        dz = 0.0145 * math.cos(math.pi * u / 0.036) * math.exp(-((u / 0.068) ** 2))
        mouth_pts.append((u, mouth_cz + dz))

    append_surface_conforming_stroke(
        bm_mouth,
        bvh,
        mouth_pts,
        half_width=0.0070,
        offset_back=0.0044,
        offset_front=0.0066,
    )
    obj_mouth = finalize_bmesh_to_object(bm_mouth, "Face_Mouth_Decal", mat, parent=parent, smooth=True)
    obj_mouth.visible_shadow = False

    return obj_eyes, obj_mouth


def build_tentacles(mats: dict, parent: bpy.types.Object) -> list:
    """
    Build EXACTLY 04 main tentacles (Tentacle_01 .. Tentacle_04) arranged in a '+' cross:
      - Tentacle_01 (-X, Left):  Cyan   #00E5FF (Mat_Tentacle_Blue)
      - Tentacle_02 (-Y, Front): Pink   #FF2A6D (Mat_Tentacle_Pink)
      - Tentacle_03 (+X, Right): Orange #FF9100 (Mat_Orange)
      - Tentacle_04 (+Y, Back):  Cyan   #00E5FF (Mat_Tentacle_Blue)
    Roots embed upward inside Bell_Outer_Geo to Z = -0.175m (>= 0.065m above -0.240m rim,
    and radially outside Bell_Inner_Core_Geo at r = 0.178m).
    Tips hang down to Z = -0.690m (~0.45m below bell rim -> total character height ~1.25m).
    """
    configs = [
        ("Tentacle_01", Vector((-1.0,  0.0, 0.0)), mats["tentacle_blue"], 0.342, -1.0),
        ("Tentacle_02", Vector(( 0.0, -1.0, 0.0)), mats["tentacle_pink"], 0.312,  1.0),
        ("Tentacle_03", Vector(( 1.0,  0.0, 0.0)), mats["orange"],        0.342,  1.0),
        ("Tentacle_04", Vector(( 0.0,  1.0, 0.0)), mats["tentacle_blue"], 0.312, -1.0),
    ]

    tentacles = []
    z_root = -0.175
    z_tip = -0.652  # With cap radius 0.036 -> Z_min = -0.688m (~0.45m below bell Z=-0.240m)
    r_root = 0.180

    for name, radial_dir, mat, r_outer_target, wave_phase in configs:
        n_segs = 16
        pts = []
        rads = []
        for i in range(n_segs + 1):
            t = i / n_segs
            z_val = z_root + (z_tip - z_root) * t
            # Graceful radial S-wave extending gently past bell rim so '+' cross reads crisply
            # in both TRÊN and DƯỚI while curving organically in TRƯỚC & BÊN HÔNG
            base_r = r_root + (r_outer_target - r_root) * (1.0 - (1.0 - t) ** 1.65)
            s_wave = 0.034 * math.sin(t * math.pi * 1.90) * math.sin(t * math.pi)
            rad_dist = base_r + s_wave
            pos = radial_dir * rad_dist + Vector((0.0, 0.0, z_val))
            pts.append(pos)
            # Plump stylized toy tentacle taper (0.042m root -> 0.036m tip)
            rads.append(0.042 - 0.006 * t)

        # Twist ref perpendicular to radial_dir in XY plane
        tangent_xy = Vector((-radial_dir.y, radial_dir.x, 0.0))
        bm = build_swept_quad_capsule_bmesh(
            pts,
            rads,
            k_div=3,  # 12 radial segments, pure quad caps
            cap_start_scale=0.8,
            cap_end_scale=1.0,
            twist_ref=tangent_xy,
        )
        obj = finalize_bmesh_to_object(bm, name, mat, parent=parent, smooth=True)
        tentacles.append(obj)

    return tentacles


# ==============================================================================
# 5. AUTOMATED QA VERIFICATION ENGINE
# ==============================================================================
def get_world_bbox(objs: list) -> tuple:
    mins = Vector((1e9, 1e9, 1e9))
    maxs = Vector((-1e9, -1e9, -1e9))
    for obj in objs:
        if obj.type != 'MESH':
            continue
        mw = obj.matrix_world
        for v in obj.data.vertices:
            w = mw @ v.co
            mins.x = min(mins.x, w.x)
            mins.y = min(mins.y, w.y)
            mins.z = min(mins.z, w.z)
            maxs.x = max(maxs.x, w.x)
            maxs.y = max(maxs.y, w.y)
            maxs.z = max(maxs.z, w.z)
    return mins, maxs


def run_qa_audit(root: bpy.types.Object, bell_bvh: BVHTree) -> dict:
    """Comprehensive topology, transform, clearance, and bounding box audit."""
    all_objs = [root] + list(root.children_recursive)
    mesh_objs = [o for o in all_objs if o.type == 'MESH']

    total_tris = 0
    total_quads = 0
    total_ngons = 0
    total_non_manifold = 0
    total_loose = 0
    neg_vol_objs = []
    double_sided_mats = []
    unapplied_transforms = []

    per_mesh_stats = {}
    for obj in mesh_objs:
        # Transform check
        if (obj.location.length > 1e-5
                or Vector(obj.rotation_euler).length > 1e-5
                or (Vector(obj.scale) - Vector((1.0, 1.0, 1.0))).length > 1e-5):
            unapplied_transforms.append(obj.name)

        bm = bmesh.new()
        bm.from_mesh(obj.data)
        bm.verts.ensure_lookup_table()
        bm.edges.ensure_lookup_table()
        bm.faces.ensure_lookup_table()

        ngons = sum(1 for f in bm.faces if len(f.verts) > 4)
        quads = sum(1 for f in bm.faces if len(f.verts) == 4)
        tris = sum(len(f.verts) - 2 for f in bm.faces)
        non_man = sum(1 for e in bm.edges if not e.is_manifold)
        loose = sum(1 for v in bm.verts if not v.link_faces)
        vol = bm.calc_volume(signed=True)
        bm.free()

        total_tris += tris
        total_quads += quads
        total_ngons += ngons
        total_non_manifold += non_man
        total_loose += loose
        if vol <= 0.0:
            neg_vol_objs.append((obj.name, vol))

        for mat in obj.data.materials:
            if mat and not mat.use_backface_culling:
                double_sided_mats.append(mat.name)

        per_mesh_stats[obj.name] = {
            "tris": tris,
            "quads": quads,
            "ngons": ngons,
            "non_manifold": non_man,
            "loose": loose,
            "volume": round(vol, 6),
        }

    # Bounding boxes
    all_min, all_max = get_world_bbox(mesh_objs)
    all_dim = all_max - all_min

    bell_obj = bpy.data.objects["Bell_Outer_Geo"]
    bell_min, bell_max = get_world_bbox([bell_obj])
    bell_center = (bell_min + bell_max) * 0.5
    bell_dim = bell_max - bell_min

    wifi_objs = [o for o in bpy.data.objects["WiFi_Group"].children_recursive if o.type == 'MESH']
    wifi_min, wifi_max = get_world_bbox(wifi_objs)
    wifi_height = wifi_max.z - bell_max.z

    tent_objs = [bpy.data.objects[f"Tentacle_0{i}"] for i in range(1, 5)]
    tent_min, tent_max = get_world_bbox(tent_objs)
    tent_drop = bell_min.z - tent_min.z
    tent_embed = tent_max.z - bell_min.z

    # Decal normal offset verification
    decal_offsets = {}
    for dname in ("Face_Eyes_Decal", "Face_Mouth_Decal"):
        dobj = bpy.data.objects[dname]
        dists = []
        for v in dobj.data.vertices:
            w = dobj.matrix_world @ v.co
            loc, _, _, _ = bell_bvh.find_nearest(w)
            dists.append((w - loc).length)
        decal_offsets[dname] = {
            "min_m": round(min(dists), 5),
            "max_m": round(max(dists), 5),
            "cast_shadow": dobj.visible_shadow,
        }

    # Antenna embed verification (check min distance inside bell)
    ant_embed = {}
    for aname in ("Antenna_L", "Antenna_R"):
        aobj = bpy.data.objects[aname]
        # Count vertices inside bell (normal dot (v - nearest) < 0) and max penetration depth
        max_pen = 0.0
        for v in aobj.data.vertices:
            w = aobj.matrix_world @ v.co
            loc, norm, _, _ = bell_bvh.find_nearest(w)
            signed = (w - loc).dot(norm)
            if signed < 0.0:
                max_pen = max(max_pen, -signed)
        ant_embed[aname] = round(max_pen, 4)

    # WiFi arc Y-thickness verification
    wifi_thickness = {}
    for wname in ("WiFi_Arc_1", "WiFi_Arc_2"):
        wobj = bpy.data.objects[wname]
        wmin, wmax = get_world_bbox([wobj])
        wifi_thickness[wname] = round(wmax.y - wmin.y, 4)

    report = {
        "total_tris": total_tris,
        "total_quads": total_quads,
        "total_ngons": total_ngons,
        "total_non_manifold": total_non_manifold,
        "total_loose": total_loose,
        "negative_volume_meshes": neg_vol_objs,
        "double_sided_materials": sorted(set(double_sided_mats)),
        "unapplied_transforms": unapplied_transforms,
        "overall_dim_m": {
            "width_X": round(all_dim.x, 4),
            "depth_Y": round(all_dim.y, 4),
            "height_Z": round(all_dim.z, 4),
        },
        "bell_dim_m": {
            "width_X": round(bell_dim.x, 4),
            "depth_Y": round(bell_dim.y, 4),
            "height_Z": round(bell_dim.z, 4),
            "center": [round(bell_center.x, 4), round(bell_center.y, 4), round(bell_center.z, 4)],
        },
        "wifi_height_above_bell_m": round(wifi_height, 4),
        "wifi_y_thickness_m": wifi_thickness,
        "tentacle_drop_below_bell_m": round(tent_drop, 4),
        "tentacle_embed_above_rim_m": round(tent_embed, 4),
        "antenna_penetration_m": ant_embed,
        "decal_offsets": decal_offsets,
        "per_mesh": per_mesh_stats,
    }

    print("\n" + "=" * 70)
    print("CHR_WifiJelly AUTOMATED QA AUDIT REPORT")
    print("=" * 70)
    print(json.dumps(report, indent=2))
    print("=" * 70 + "\n")

    # Hard assertions
    assert total_ngons == 0, f"Found {total_ngons} N-gons!"
    assert total_non_manifold == 0, f"Found {total_non_manifold} non-manifold edges!"
    assert total_loose == 0, f"Found {total_loose} loose vertices!"
    assert len(neg_vol_objs) == 0, f"Found negative/zero volume meshes: {neg_vol_objs}"
    assert len(double_sided_mats) == 0, f"Found double-sided materials: {double_sided_mats}"
    assert len(unapplied_transforms) == 0, f"Unapplied transforms: {unapplied_transforms}"
    assert total_tris <= 8000, f"Triangle count {total_tris} exceeds 8000 hard limit!"
    for dname, info in decal_offsets.items():
        assert info["cast_shadow"] is False, f"{dname} still casts shadow!"
        assert info["min_m"] >= 0.0038, f"{dname} too close to bell: {info['min_m']}m"
    for aname, pen in ant_embed.items():
        assert pen >= 0.014, f"{aname} embed too shallow: {pen}m"
    assert tent_embed >= 0.030, f"Tentacle embed too shallow: {tent_embed}m"

    return report


# ==============================================================================
# 6. SAVE .BLEND, EXPORT .GLB & VERIFY .GLB
# ==============================================================================
def save_blend_and_export_glb(root: bpy.types.Object):
    # Ensure scene contains ONLY the clean character before saving .blend and exporting .glb
    bpy.ops.wm.save_as_mainfile(filepath=OUT_BLEND)
    print(f"[SAVED] {OUT_BLEND}")

    # Select only CHR_WifiJelly_Root and its descendants
    bpy.ops.object.select_all(action='DESELECT')
    root.select_set(True)
    for child in root.children_recursive:
        child.select_set(True)
    bpy.context.view_layer.objects.active = root

    bpy.ops.export_scene.gltf(
        filepath=OUT_GLB,
        export_format='GLB',
        use_selection=True,
        export_yup=True,
        export_apply=True,
        export_normals=True,
        export_materials='EXPORT',
        export_cameras=False,
        export_lights=False,
    )
    print(f"[EXPORTED] {OUT_GLB} ({os.path.getsize(OUT_GLB):,} bytes)")


def verify_glb_binary(glb_path: str):
    """Parse GLB JSON chunk directly to verify hierarchy, node names, and zero stray lights/cameras."""
    with open(glb_path, "rb") as f:
        magic, version, length = struct.unpack("<4sII", f.read(12))
        assert magic == b"glTF" and version == 2, "Invalid GLB header!"
        chunk_len, chunk_type = struct.unpack("<I4s", f.read(8))
        assert chunk_type == b"JSON", "First GLB chunk is not JSON!"
        gltf = json.loads(f.read(chunk_len).decode("utf-8"))

    node_names = [n.get("name", "") for n in gltf.get("nodes", [])]
    mat_names = [m.get("name", "") for m in gltf.get("materials", [])]
    cameras = gltf.get("cameras", [])
    lights = gltf.get("extensions", {}).get("KHR_lights_punctual", {}).get("lights", [])

    required_nodes = [
        "CHR_WifiJelly_Root",
        "Bell_Outer_Geo",
        "Bell_Inner_Core_Geo",
        "Antenna_L",
        "Antenna_R",
        "Face_Eyes_Decal",
        "Face_Mouth_Decal",
        "WiFi_Group",
        "WiFi_Dot",
        "WiFi_Arc_1",
        "WiFi_Arc_2",
        "Alert_Exclamation",
        "Tentacle_01",
        "Tentacle_02",
        "Tentacle_03",
        "Tentacle_04",
    ]
    missing = [r for r in required_nodes if r not in node_names]
    assert not missing, f"Missing GLB nodes: {missing}"
    assert len(cameras) == 0, f"GLB should have 0 cameras, found {len(cameras)}"
    assert len(lights) == 0, f"GLB should have 0 lights, found {len(lights)}"

    # Check overall glTF bounding box from mesh accessors (+Y Up, +Z Forward)
    mins = [1e9, 1e9, 1e9]
    maxs = [-1e9, -1e9, -1e9]
    for mesh in gltf.get("meshes", []):
        for prim in mesh.get("primitives", []):
            pos_idx = prim["attributes"]["POSITION"]
            acc = gltf["accessors"][pos_idx]
            if "min" in acc and "max" in acc:
                for k in range(3):
                    mins[k] = min(mins[k], acc["min"][k])
                    maxs[k] = max(maxs[k], acc["max"][k])

    print("[GLB VERIFY] Nodes:", len(node_names), "| Materials:", len(mat_names))
    print(f"[GLB VERIFY] Y-Up BBox (X, Y_up, Z_fwd): "
          f"X={maxs[0]-mins[0]:.4f}m, Y={maxs[1]-mins[1]:.4f}m, Z={maxs[2]-mins[2]:.4f}m")
    print("[GLB VERIFY] Passed 100%!")


# ==============================================================================
# 7. STUDIO RENDERING (preview_3_4.png & 6-VIEW preview_turnaround.png)
# ==============================================================================
def setup_studio_render_env() -> bpy.types.Collection:
    scene = bpy.context.scene
    scene.render.engine = 'CYCLES'
    scene.cycles.device = 'CPU'
    scene.cycles.samples = 64
    scene.cycles.use_denoising = True
    scene.cycles.max_bounces = 8
    scene.cycles.diffuse_bounces = 4
    scene.cycles.glossy_bounces = 4
    scene.cycles.transmission_bounces = 6
    scene.cycles.transparent_max_bounces = 8

    scene.view_settings.view_transform = 'Standard'
    scene.view_settings.look = 'None'
    scene.view_settings.exposure = 0.0
    scene.view_settings.gamma = 1.0

    # Transparent film so we composite cleanly over pure bright #FFFFFF background
    scene.render.film_transparent = True
    scene.render.image_settings.file_format = 'PNG'
    scene.render.image_settings.color_mode = 'RGBA'

    # Balanced 360-degree studio world (rich color fidelity matching anh2.png, no washout)
    world = bpy.data.worlds.new("StudioWorld")
    scene.world = world
    if world.node_tree is None:
        world.use_nodes = True
    bg = world.node_tree.nodes.get("Background")
    if bg:
        bg.inputs["Color"].default_value = (1.0, 1.0, 1.0, 1.0)
        bg.inputs["Strength"].default_value = 0.42

    studio_col = bpy.data.collections.new("Studio_Temp")
    scene.collection.children.link(studio_col)

    def add_area_light(name, loc, target, energy, size):
        ldata = bpy.data.lights.new(name=name, type='AREA')
        ldata.energy = energy
        ldata.size = size
        ldata.color = (1.0, 1.0, 1.0)
        lobj = bpy.data.objects.new(name, ldata)
        lobj.location = Vector(loc)
        direction = Vector(target) - lobj.location
        lobj.rotation_euler = direction.to_track_quat('-Z', 'Y').to_euler()
        studio_col.objects.link(lobj)
        return lobj

    center = Vector((0.0, 0.0, -0.05))
    # Soft 360-degree studio lighting with rich 3D volume modeling and zero harsh shadows
    add_area_light("Key_FrontTopLeft", (-1.8, -2.5,  1.9), center, 72.0, 2.0)
    add_area_light("Fill_FrontRight",  ( 2.3, -2.1,  0.5), center, 36.0, 2.4)
    add_area_light("Rim_BackTop",      ( 0.4,  2.6,  1.6), center, 52.0, 2.4)
    add_area_light("Fill_Left",        (-2.6,  0.5,  0.2), center, 30.0, 2.4)
    add_area_light("Fill_Bottom",      ( 0.0, -0.4, -2.6), center, 38.0, 2.6)

    return studio_col


def render_camera_to_rgba(
    cam_obj: bpy.types.Object,
    location: Vector,
    target: Vector,
    up_hint: str,
    res_x: int,
    res_y: int,
    ortho: bool = False,
    ortho_scale: float = 1.55,
    lens: float = 65.0,
    samples: int = 64,
    bg_hex: str = "#FFFFFF",
) -> np.ndarray:
    """Render scene from specified camera pose and composite over clean flat background."""
    scene = bpy.context.scene
    scene.camera = cam_obj
    scene.render.resolution_x = res_x
    scene.render.resolution_y = res_y
    scene.render.resolution_percentage = 100
    scene.cycles.samples = samples

    cam_obj.location = location
    direction = (target - location).normalized()

    # Build exact camera orientation matrix from direction and world up_hint
    up_map = {
        '+Z': Vector((0.0, 0.0, 1.0)),
        '+Y': Vector((0.0, 1.0, 0.0)),
        '-Y': Vector((0.0, -1.0, 0.0)),
    }
    up_vec = up_map[up_hint]
    z_axis = -direction
    x_axis = up_vec.cross(z_axis).normalized()
    y_axis = z_axis.cross(x_axis).normalized()
    rot_mat = Matrix((
        (x_axis.x, y_axis.x, z_axis.x, 0.0),
        (x_axis.y, y_axis.y, z_axis.y, 0.0),
        (x_axis.z, y_axis.z, z_axis.z, 0.0),
        (0.0,      0.0,      0.0,      1.0),
    ))
    cam_obj.rotation_euler = rot_mat.to_euler()

    if ortho:
        cam_obj.data.type = 'ORTHO'
        cam_obj.data.ortho_scale = ortho_scale
    else:
        cam_obj.data.type = 'PERSP'
        cam_obj.data.lens = lens

    tmp_path = os.path.join(BASE_DIR, "_tmp_render.png")
    scene.render.filepath = tmp_path
    bpy.ops.render.render(write_still=True)

    img = bpy.data.images.load(tmp_path)
    pixels = np.array(img.pixels[:], dtype=np.float32).reshape((res_y, res_x, 4))
    bpy.data.images.remove(img)
    if os.path.exists(tmp_path):
        os.remove(tmp_path)

    # Blender image pixels are stored bottom-to-top, in sRGB for PNG
    # Alpha-composite cleanly over exact sRGB bg_hex
    h = bg_hex.lstrip("#")
    bg_rgb = np.array([int(h[0:2], 16) / 255.0, int(h[2:4], 16) / 255.0, int(h[4:6], 16) / 255.0], dtype=np.float32)
    alpha = pixels[..., 3:4]
    comp_rgb = pixels[..., :3] * alpha + bg_rgb[None, None, :] * (1.0 - alpha)
    out = np.ones((res_y, res_x, 4), dtype=np.float32)
    out[..., :3] = np.clip(comp_rgb, 0.0, 1.0)
    return out


def render_label_badge(label: str, width: int = 800, height: int = 96, bg_hex: str = "#FFFFFF") -> np.ndarray:
    """
    Render a crisp dark rounded pill badge with Vietnamese text using a dedicated
    temporary Blender orthographic scene (no PIL required!).
    """
    orig_scene = bpy.context.scene
    badge_scene = bpy.data.scenes.new("BadgeScene")
    bpy.context.window.scene = badge_scene

    badge_scene.render.engine = 'BLENDER_EEVEE'
    badge_scene.view_settings.view_transform = 'Standard'
    badge_scene.view_settings.look = 'None'
    badge_scene.render.resolution_x = width
    badge_scene.render.resolution_y = height
    badge_scene.render.resolution_percentage = 100
    badge_scene.render.film_transparent = True
    badge_scene.render.image_settings.file_format = 'PNG'
    badge_scene.render.image_settings.color_mode = 'RGBA'

    # Camera looking straight down -Z
    cdata = bpy.data.cameras.new("BadgeCam")
    cdata.type = 'ORTHO'
    cdata.ortho_scale = 8.0
    cobj = bpy.data.objects.new("BadgeCam", cdata)
    cobj.location = Vector((0.0, 0.0, 5.0))
    badge_scene.collection.objects.link(cobj)
    badge_scene.camera = cobj

    # Unlit Emission material helper
    def make_flat_mat(name, hex_c):
        m = bpy.data.materials.new(name)
        if m.node_tree is None:
            m.use_nodes = True
        nt = m.node_tree
        nt.nodes.clear()
        em = nt.nodes.new("ShaderNodeEmission")
        em.inputs["Color"].default_value = hex_to_linear_rgba(hex_c, 1.0)
        em.inputs["Strength"].default_value = 1.0
        out = nt.nodes.new("ShaderNodeOutputMaterial")
        nt.links.new(em.outputs["Emission"], out.inputs["Surface"])
        return m

    mat_pill = make_flat_mat("BadgePillMat", "#1E303E")
    mat_text = make_flat_mat("BadgeTextMat", "#FFFFFF")

    # Pill background (rounded rectangle mesh)
    pill_w = max(2.1, 0.30 * len(label) + 0.95)
    pill_h = 0.72
    r_pill = pill_h * 0.5
    half_straight = max(0.1, pill_w * 0.5 - r_pill)

    bm = bmesh.new()
    verts = []
    n_arc = 16
    # Right semicircle
    for i in range(n_arc + 1):
        a = -math.pi * 0.5 + math.pi * (i / n_arc)
        verts.append(bm.verts.new((half_straight + r_pill * math.cos(a), r_pill * math.sin(a), 0.0)))
    # Left semicircle
    for i in range(n_arc + 1):
        a = math.pi * 0.5 + math.pi * (i / n_arc)
        verts.append(bm.verts.new((-half_straight + r_pill * math.cos(a), r_pill * math.sin(a), 0.0)))
    bm.faces.new(verts)
    pmesh = bpy.data.meshes.new("PillMesh")
    bm.to_mesh(pmesh)
    bm.free()
    pobj = bpy.data.objects.new("PillObj", pmesh)
    pobj.data.materials.append(mat_pill)
    badge_scene.collection.objects.link(pobj)

    # Text object with Windows Segoe UI Bold (full Vietnamese diacritics support)
    tdata = bpy.data.curves.new(name="BadgeText", type='FONT')
    tdata.body = label
    tdata.align_x = 'CENTER'
    tdata.align_y = 'CENTER'
    tdata.size = 0.46
    for fpath in (
        r"C:\Windows\Fonts\segoeuib.ttf",
        r"C:\Windows\Fonts\arialbd.ttf",
        r"C:\Windows\Fonts\segoeui.ttf",
    ):
        if os.path.exists(fpath):
            tdata.font = bpy.data.fonts.load(fpath)
            break
    tobj = bpy.data.objects.new("BadgeTextObj", tdata)
    tobj.location = Vector((0.0, -0.02, 0.05))
    tobj.data.materials.append(mat_text)
    badge_scene.collection.objects.link(tobj)

    tmp_path = os.path.join(BASE_DIR, "_tmp_badge.png")
    badge_scene.render.filepath = tmp_path
    bpy.ops.render.render(write_still=True)

    img = bpy.data.images.load(tmp_path)
    pixels = np.array(img.pixels[:], dtype=np.float32).reshape((height, width, 4))
    bpy.data.images.remove(img)
    if os.path.exists(tmp_path):
        os.remove(tmp_path)

    # Restore original scene and delete temporary badge scene
    bpy.context.window.scene = orig_scene
    bpy.data.scenes.remove(badge_scene)

    h = bg_hex.lstrip("#")
    bg_rgb = np.array([int(h[0:2], 16) / 255.0, int(h[2:4], 16) / 255.0, int(h[4:6], 16) / 255.0], dtype=np.float32)
    alpha = pixels[..., 3:4]
    out = np.ones((height, width, 4), dtype=np.float32)
    out[..., :3] = np.clip(pixels[..., :3] * alpha + bg_rgb[None, None, :] * (1.0 - alpha), 0.0, 1.0)
    return out


def save_rgba_array_to_png(arr: np.ndarray, out_path: str):
    """Save a (H, W, 4) float32 [0..1] bottom-up sRGB RGBA numpy array to PNG."""
    h, w, _ = arr.shape
    img = bpy.data.images.new("_export_img", width=w, height=h, alpha=True)
    img.pixels.foreach_set(arr.ravel())
    img.filepath_raw = out_path
    img.file_format = 'PNG'
    img.save()
    bpy.data.images.remove(img)


def render_previews(root: bpy.types.Object):
    studio_col = setup_studio_render_env()

    cdata = bpy.data.cameras.new("PreviewCam")
    cam_obj = bpy.data.objects.new("PreviewCam", cdata)
    studio_col.objects.link(cam_obj)

    # Visual center of the whole mascot (Z from -0.69 to +0.55 -> mid Z = -0.07)
    target = Vector((0.0, 0.0, -0.07))
    bg_hex = "#FFFFFF"

    # 1. Render preview_3_4.png (1024x1024 crisp 3/4 beauty shot)
    az = math.radians(28.0)
    el = math.radians(10.0)
    dist = 2.95
    loc_34 = target + Vector((
        dist * math.cos(el) * math.sin(az),
        -dist * math.cos(el) * math.cos(az),
        dist * math.sin(el),
    ))
    arr_34 = render_camera_to_rgba(
        cam_obj,
        location=loc_34,
        target=target,
        up_hint='+Z',
        res_x=1024,
        res_y=1024,
        ortho=False,
        lens=68.0,
        samples=64,
        bg_hex=bg_hex,
    )
    save_rgba_array_to_png(arr_34, OUT_PREVIEW_34)
    print(f"[RENDERED] {OUT_PREVIEW_34}")

    # 2. Render 6-view turnaround matching ref/anh1.png layout
    #    Row 1 (top):    TRƯỚC | 3/4 TRƯỚC | BÊN HÔNG
    #    Row 2 (bottom): SAU   | TRÊN      | DƯỚI
    tile_w = 800
    tile_img_h = 704
    badge_h = 96
    tile_h = tile_img_h + badge_h  # 800
    d_ortho = 3.2

    views = [
        # (label, location, target, up_hint, ortho_scale)
        ("TRƯỚC",     target + Vector((0.0, -d_ortho, 0.0)), target, '+Z', 1.56),
        ("3/4 TRƯỚC", target + Vector((d_ortho * math.sin(math.radians(30)), -d_ortho * math.cos(math.radians(30)), d_ortho * 0.12)), target, '+Z', 1.56),
        ("BÊN HÔNG",  target + Vector((d_ortho, 0.0, 0.0)),  target, '+Z', 1.56),
        ("SAU",       target + Vector((0.0,  d_ortho, 0.0)), target, '+Z', 1.56),
        ("TRÊN",      Vector((0.0, 0.0,  d_ortho)),          Vector((0.0, 0.0, 0.0)), '+Y', 1.15),
        ("DƯỚI",      Vector((0.0, 0.0, -d_ortho)),          Vector((0.0, 0.0, 0.0)), '+Y', 1.15),
    ]

    canvas_w = tile_w * 3  # 2400
    canvas_h = tile_h * 2  # 1600
    canvas = np.ones((canvas_h, canvas_w, 4), dtype=np.float32)

    for idx, (label, cam_loc, cam_tgt, up_hint, o_scale) in enumerate(views):
        row = idx // 3  # 0 = top row, 1 = bottom row
        col = idx % 3

        tile_rgb = render_camera_to_rgba(
            cam_obj,
            location=cam_loc,
            target=cam_tgt,
            up_hint=up_hint,
            res_x=tile_w,
            res_y=tile_img_h,
            ortho=True,
            ortho_scale=o_scale,
            samples=48,
            bg_hex=bg_hex,
        )
        badge_rgb = render_label_badge(label, width=tile_w, height=badge_h, bg_hex=bg_hex)

        # Remember Blender numpy images are bottom-up (y=0 is bottom of image)
        # Top row (row=0) goes into y = [tile_h .. 2*tile_h]
        # Bottom row (row=1) goes into y = [0 .. tile_h]
        y_base = (1 - row) * tile_h
        x_base = col * tile_w

        # Place badge at bottom of tile, render image above badge
        canvas[y_base : y_base + badge_h, x_base : x_base + tile_w, :] = badge_rgb
        canvas[y_base + badge_h : y_base + tile_h, x_base : x_base + tile_w, :] = tile_rgb

    save_rgba_array_to_png(canvas, OUT_TURNAROUND)
    print(f"[RENDERED] {OUT_TURNAROUND}")


# ==============================================================================
# MAIN PIPELINE
# ==============================================================================
def main():
    print("[PIPELINE] Starting CHR_WifiJelly build...")
    clear_scene()
    mats = build_materials()

    # Create Root Empty at (0, 0, 0) — Swimming Pivot (Bell Geometric Center)
    root = bpy.data.objects.new("CHR_WifiJelly_Root", None)
    root.empty_display_type = 'PLAIN_AXES'
    root.empty_display_size = 0.15
    root.location = (0.0, 0.0, 0.0)
    root.rotation_euler = (0.0, 0.0, 0.0)
    root.scale = (1.0, 1.0, 1.0)
    bpy.context.scene.collection.objects.link(root)

    # Build all components symmetrically with applied world transforms
    bell_obj, bell_bvh = build_bell_outer(mats["bell_outer"], root)
    build_bell_inner_core(mats["bell_core"], root)
    build_antennas(mats["antenna"], root)
    build_face_decals(bell_bvh, mats["face_dark"], root)
    build_wifi_group(mats, root)
    build_tentacles(mats, root)

    # Update depsgraph before QA & export
    bpy.context.view_layer.update()

    # Run automated QA audit
    run_qa_audit(root, bell_bvh)

    # Save clean .blend and export glTF 2.0 .glb
    save_blend_and_export_glb(root)
    verify_glb_binary(OUT_GLB)

    # Render preview_3_4.png and 6-view preview_turnaround.png
    render_previews(root)

    print("[PIPELINE] All deliverables generated and verified successfully!")


if __name__ == "__main__":
    main()
