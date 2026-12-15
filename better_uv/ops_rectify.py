# Better UV - Blender 5.0+ Extension
# Copyright (c) 2026 Naho Studio. All rights reserved.

import math
from collections import defaultdict, deque

import bpy
import bmesh
import numpy as np
from mathutils import Vector

from . import ops_check, uv_utils


def _quad_rectangularity_score(face, uv_layer, matrix_world):
    if len(face.loops) != 4:
        return -1.0
    w_pts = [matrix_world @ lp.vert.co for lp in face.loops]
    e_lens = [(w_pts[(i + 1) % 4] - w_pts[i]).length for i in range(4)]
    if min(e_lens) < 1e-7:
        return -1.0
    ortho = 0.0
    for i in range(4):
        v1 = (w_pts[(i - 1) % 4] - w_pts[i]).normalized()
        v2 = (w_pts[(i + 1) % 4] - w_pts[i]).normalized()
        ortho += 1.0 - abs(v1.dot(v2))
    sim_a = min(e_lens[0], e_lens[2]) / max(e_lens[0], e_lens[2])
    sim_b = min(e_lens[1], e_lens[3]) / max(e_lens[1], e_lens[3])
    area = uv_utils.face_world_area(face, matrix_world)
    return (ortho * 0.25) * sim_a * sim_b * math.sqrt(max(area, 1e-10))


def _rectify_quad_island(island_faces, uv_layer, matrix_world):
    """Automatically straighten all connected quads in an island into an exact orthogonal grid."""
    quads = [f for f in island_faces if len(f.loops) == 4]
    if not quads:
        return False

    quad_set = set(quads)
    orig_center = uv_utils.island_uv_center(quads, uv_layer)
    orig_area = uv_utils.island_uv_area(quads, uv_layer)

    seed = max(quads, key=lambda f: _quad_rectangularity_score(f, uv_layer, matrix_world))
    if _quad_rectangularity_score(seed, uv_layer, matrix_world) <= 0.0:
        seed = quads[0]

    edge_to_loops = defaultdict(list)
    for f in quads:
        for lp in f.loops:
            edge_to_loops[lp.edge].append(lp)

    loop_opposite = {}
    for edge, loops in edge_to_loops.items():
        if len(loops) < 2:
            continue
        for i in range(len(loops)):
            a = loops[i]
            au0 = a[uv_layer].uv
            au1 = a.link_loop_next[uv_layer].uv
            for j in range(i + 1, len(loops)):
                b = loops[j]
                if a.face == b.face:
                    continue
                bu0 = b[uv_layer].uv
                bu1 = b.link_loop_next[uv_layer].uv
                same_dir = (
                    a.vert == b.vert
                    and (au0 - bu0).length_squared < 1e-8
                    and (au1 - bu1).length_squared < 1e-8
                )
                opp_dir = (
                    a.vert == b.link_loop_next.vert
                    and (au0 - bu1).length_squared < 1e-8
                    and (au1 - bu0).length_squared < 1e-8
                )
                if same_dir or opp_dir:
                    loop_opposite[a] = b
                    loop_opposite[b] = a

    s_loops = list(seed.loops)
    u_vec = s_loops[1][uv_layer].uv - s_loops[0][uv_layer].uv
    v_vec = s_loops[3][uv_layer].uv - s_loops[0][uv_layer].uv
    if abs(u_vec.x) >= abs(u_vec.y):
        d_u = (1, 0) if u_vec.x >= 0 else (-1, 0)
        d_v = (0, 1) if v_vec.y >= 0 else (0, -1)
    else:
        d_u = (0, 1) if u_vec.y >= 0 else (0, -1)
        d_v = (1, 0) if v_vec.x >= 0 else (-1, 0)

    loop_grid = {}
    visited_faces = {seed}

    def set_face_grid(face, l0_idx, g0, g1, g2, g3):
        lps = list(face.loops)
        coords = [g0, g1, g2, g3]
        for k in range(4):
            loop_grid[lps[(l0_idx + k) % 4]] = coords[k]

    set_face_grid(seed, 0, (0, 0), (d_u[0], d_u[1]), (d_u[0] + d_v[0], d_u[1] + d_v[1]), (d_v[0], d_v[1]))

    q = deque([seed])
    while q:
        cur = q.popleft()
        cur_loops = list(cur.loops)
        for idx in range(4):
            lp = cur_loops[idx]
            opp = loop_opposite.get(lp)
            if opp is None:
                continue
            nb = opp.face
            if nb in visited_faces or nb not in quad_set:
                continue

            ga = loop_grid[lp]
            gb = loop_grid[lp.link_loop_next]
            gp = loop_grid[lp.link_loop_prev]
            outward = (ga[0] - gp[0], ga[1] - gp[1])

            nb_loops = list(nb.loops)
            opp_idx = nb_loops.index(opp)
            if opp.vert == lp.vert:
                na, nb_g = ga, gb
            else:
                na, nb_g = gb, ga

            nc = (nb_g[0] + outward[0], nb_g[1] + outward[1])
            nd = (na[0] + outward[0], na[1] + outward[1])
            set_face_grid(nb, opp_idx, na, nb_g, nc, nd)
            visited_faces.add(nb)
            q.append(nb)

    col_lengths = defaultdict(list)
    row_lengths = defaultdict(list)
    for f in visited_faces:
        lps = list(f.loops)
        for i in range(4):
            lp0 = lps[i]
            lp1 = lps[(i + 1) % 4]
            c0 = loop_grid[lp0]
            c1 = loop_grid[lp1]
            wlen = (matrix_world @ lp1.vert.co - matrix_world @ lp0.vert.co).length
            dx = c1[0] - c0[0]
            dy = c1[1] - c0[1]
            if abs(dx) == 1 and dy == 0:
                col_lengths[min(c0[0], c1[0])].append(wlen)
            elif abs(dy) == 1 and dx == 0:
                row_lengths[min(c0[1], c1[1])].append(wlen)

    xs = sorted({g[0] for g in loop_grid.values()})
    ys = sorted({g[1] for g in loop_grid.values()})

    x_pos = {xs[0]: 0.0}
    for i in range(len(xs) - 1):
        xi, xj = xs[i], xs[i + 1]
        lens = col_lengths.get(xi)
        step = max((sum(lens) / len(lens)) if lens else 1.0, 1e-5)
        x_pos[xj] = x_pos[xi] + step * (xj - xi)

    y_pos = {ys[0]: 0.0}
    for i in range(len(ys) - 1):
        yi, yj = ys[i], ys[i + 1]
        lens = row_lengths.get(yi)
        step = max((sum(lens) / len(lens)) if lens else 1.0, 1e-5)
        y_pos[yj] = y_pos[yi] + step * (yj - yi)

    for lp, (gx, gy) in loop_grid.items():
        lp[uv_layer].uv = Vector((x_pos[gx], y_pos[gy]))

    if uv_utils.face_uv_signed_area(seed, uv_layer) < 0.0:
        for lp in loop_grid:
            lp[uv_layer].uv.x = -lp[uv_layer].uv.x

    new_area = uv_utils.island_uv_area(visited_faces, uv_layer)
    new_center = uv_utils.island_uv_center(visited_faces, uv_layer)
    scale = math.sqrt(orig_area / new_area) if (orig_area > 1e-10 and new_area > 1e-10) else 1.0
    offset = orig_center - new_center
    uv_utils.transform_island_uv(visited_faces, uv_layer, new_center, scale_x=scale, scale_y=scale, translate=(offset.x, offset.y))
    return True


class BETTERUV_OT_auto_follow_quads(bpy.types.Operator):
    """Straighten quad UV islands into an aligned grid"""
    bl_idname = "better_uv.auto_follow_quads"
    bl_label = "Auto Follow Quads"
    bl_options = {"REGISTER", "UNDO"}

    exclude_circular: bpy.props.BoolProperty(
        name="Exclude Circular UVs",
        description="Skip circular UV islands and straighten only non-circular quad islands",
        default=False,
    )

    @classmethod
    def description(cls, context, properties):
        if getattr(properties, "exclude_circular", False):
            return "Rectify non-circular quad UV islands into an aligned grid while skipping circular or ring-shaped islands."
        return "Rectify quad UV islands into an aligned rectangular grid."

    @classmethod
    def poll(cls, context):
        return context.mode == "EDIT_MESH" and not uv_utils.is_modal_busy()

    def execute(self, context):
        sync = uv_utils.is_uv_sync(context)
        objs = uv_utils.get_edit_mesh_objects(context)
        rectified_count = 0
        skipped_circular = 0
        skipped_non_quad = 0

        bm_refs, target_islands = uv_utils.collect_target_islands_multi(objs, sync, fallback_to_all=True)
        updated = set()
        for obj, uv_layer, isl in target_islands:
            if self.exclude_circular and uv_utils.is_island_circular_uv(isl, uv_layer):
                skipped_circular += 1
                continue
            if _rectify_quad_island(isl, uv_layer, obj.matrix_world):
                rectified_count += 1
                updated.add(obj)
            else:
                skipped_non_quad += 1
        for obj in updated:
            bmesh.update_edit_mesh(obj.data, loop_triangles=False, destructive=False)
        bm_refs.clear()

        if rectified_count == 0:
            if self.exclude_circular and skipped_circular > 0:
                self.report({"WARNING"}, f"No non-circular quad islands found (skipped {skipped_circular} circular).")
            else:
                self.report({"WARNING"}, "No quad islands found to straighten.")
            return {"CANCELLED"}

        msg = f"Straightened {rectified_count} quad island(s)."
        if skipped_circular:
            msg += f" Skipped {skipped_circular} circular."
        if skipped_non_quad:
            msg += f" Skipped {skipped_non_quad} non-quad."
        ops_check.refresh_active_overlays(context)
        self.report({"INFO"}, msg)
        return {"FINISHED"}


def _is_loop_selected_for_relax(lp, face, uv_layer, sync, has_face_sel=False):
    """Return True strictly if this UV loop belongs to the user's current UV selection (zero 3D seam bleed)."""
    if face.hide:
        return False
    if sync:
        if face.select:
            return True
        if has_face_sel:
            return False
        return bool(lp.vert.select or lp.edge.select or lp.link_loop_prev.edge.select)
    if not face.select:
        return False
    if uv_utils.is_loop_uv_selected(lp, uv_layer, False):
        return True
    if hasattr(face, "uv_select") and face.uv_select:
        return True
    if uv_utils.is_edge_uv_selected(lp, uv_layer, False):
        return True
    if uv_utils.is_edge_uv_selected(lp.link_loop_prev, uv_layer, False):
        return True
    return False


def _slim_optimize_island(
    island_faces,
    uv_layer,
    matrix_world,
    selected_node_keys=None,
    keep_borders=True,
    outer_iters=12,
    cg_iters=20,
    area_weight=1.0,
    preserve_area_center=False,
    extra_pinned_keys=None,
    face_scale_map=None,
):
    """
    Flip-free SLIM (Symmetric-Dirichlet) 3D-area & angle stretch optimizer in pure NumPy.
      - Equalizes compressed 3D regions (noses, nostrils, lips, ears, fingers) to match real
        3D world-space surface areas without adding seams.
      - Exact analytic flip-free line search guarantees ZERO newly inverted triangles.
      - When `keep_borders=True`: island outer borders stay 100% frozen (zero neighbor overlap).
      - When `selected_node_keys` is provided (partial selection): unselected UV nodes stay 100% frozen.
    Returns number of optimized UV vertices (0 if skipped/degenerate).
    """
    if not island_faces:
        return 0

    uv_nodes = {}
    verts_3d = []
    uvs_init = []
    node_loops = []
    node_keys = []
    tris = []
    tri_scales = []
    edge_face_count = defaultdict(int)
    boundary_vert_nodes = set()
    pinned_uv_nodes = set()

    for f in island_faces:
        lps = list(f.loops)
        m = len(lps)
        if m < 3:
            continue
        f_nodes = []
        for lp in lps:
            uv = lp[uv_layer].uv
            if not (math.isfinite(uv.x) and math.isfinite(uv.y)):
                return 0
            key = (lp.vert.index, round(uv.x / 1e-4), round(uv.y / 1e-4))
            idx = uv_nodes.get(key)
            if idx is None:
                idx = len(verts_3d)
                uv_nodes[key] = idx
                wco = matrix_world @ lp.vert.co
                verts_3d.append((wco.x, wco.y, wco.z))
                uvs_init.append((uv.x, uv.y))
                node_loops.append([lp])
                node_keys.append(key)
                if getattr(lp.vert, "is_boundary", False):
                    boundary_vert_nodes.add(idx)
            else:
                node_loops[idx].append(lp)
            if getattr(lp[uv_layer], "pin_uv", False):
                pinned_uv_nodes.add(idx)
            f_nodes.append(idx)

        for i in range(m):
            n0 = f_nodes[i]
            n1 = f_nodes[(i + 1) % m]
            if n0 != n1:
                ek = (n0, n1) if n0 < n1 else (n1, n0)
                edge_face_count[ek] += 1

        f_sc = float(face_scale_map.get(f, 1.0)) if face_scale_map is not None else 1.0
        for i in range(1, m - 1):
            a, b, c = f_nodes[0], f_nodes[i], f_nodes[i + 1]
            if a != b and b != c and c != a:
                tris.append((a, b, c))
                tri_scales.append(f_sc)

    V = len(verts_3d)
    if V < 3 or not tris:
        return 0

    # Build pinned mask
    pinned_mask = np.zeros(V, dtype=bool)
    if selected_node_keys is not None:
        for idx, k in enumerate(node_keys):
            if k not in selected_node_keys:
                pinned_mask[idx] = True

    for idx in pinned_uv_nodes:
        pinned_mask[idx] = True

    if extra_pinned_keys:
        for idx, k in enumerate(node_keys):
            if k in extra_pinned_keys:
                pinned_mask[idx] = True

    if keep_borders:
        for (n0, n1), cnt in edge_face_count.items():
            if cnt < 2:
                pinned_mask[n0] = True
                pinned_mask[n1] = True
        for idx in boundary_vert_nodes:
            pinned_mask[idx] = True

    free_mask = ~pinned_mask
    n_free = int(np.sum(free_mask))
    if n_free == 0:
        return 0

    anchor_only = not np.any(pinned_mask)
    if anchor_only:
        if V < 4:
            return 0
        free_mask = free_mask.copy()
        free_mask[0] = False

    v3 = np.asarray(verts_3d, dtype=np.float64)
    uv = np.asarray(uvs_init, dtype=np.float64)
    t_arr = np.asarray(tris, dtype=np.int32)

    i0, i1, i2 = t_arr[:, 0], t_arr[:, 1], t_arr[:, 2]
    e1 = v3[i1] - v3[i0]
    e2 = v3[i2] - v3[i0]
    l1 = np.linalg.norm(e1, axis=1)
    a3 = 0.5 * np.linalg.norm(np.cross(e1, e2), axis=1)
    valid = (l1 > 1e-10) & (a3 > 1e-10)
    if not np.any(valid):
        return 0

    t_v = t_arr[valid]
    e1 = e1[valid]
    e2 = e2[valid]
    l1 = l1[valid]
    a3 = a3[valid]
    i0, i1, i2 = t_v[:, 0], t_v[:, 1], t_v[:, 2]

    du1 = uv[i1] - uv[i0]
    du2 = uv[i2] - uv[i0]
    s_uv = 0.5 * (du1[:, 0] * du2[:, 1] - du1[:, 1] * du2[:, 0])
    tot_uv = float(np.sum(np.abs(s_uv)))
    tot_3d = float(np.sum(a3))
    if tot_uv < 1e-12 or tot_3d < 1e-12:
        return 0

    sign_flip = -1.0 if float(np.sum(s_uv)) < 0.0 else 1.0
    if face_scale_map is not None:
        ts_arr = np.clip(np.asarray(tri_scales, dtype=np.float64)[valid], 0.15, 6.0)
        eff_3d = float(np.sum(a3 * (ts_arr * ts_arr)))
        g_scale = math.sqrt(tot_uv / max(eff_3d, 1e-12))
        tri_g = g_scale * ts_arr
    else:
        g_scale = math.sqrt(tot_uv / tot_3d)
        tri_g = g_scale

    u_hat = e1 / l1[:, None]
    x2_u = np.sum(e2 * u_hat, axis=1)
    x2_v = np.sqrt(np.maximum(np.sum(e2 * e2, axis=1) - x2_u * x2_u, 1e-16)) * sign_flip
    r1x = l1 * tri_g
    r2x = x2_u * tri_g
    r2y = x2_v * tri_g
    inv_r1x = 1.0 / np.where(np.abs(r1x) > 1e-12, r1x, 1e-12)
    inv_r2y = 1.0 / np.where(np.abs(r2y) > 1e-12, r2y, 1e-12)

    d01 = np.stack([r1x, np.zeros_like(r1x)], axis=1)
    d12 = np.stack([r2x - r1x, r2y], axis=1)
    d20 = np.stack([-r2x, -r2y], axis=1)

    a2 = np.maximum(2.0 * a3 * (tri_g * tri_g), 1e-12)
    cot0_base = np.clip(np.sum(d01 * (-d20), axis=1) / a2, 0.05, 16.0)
    cot1_base = np.clip(np.sum(d12 * (-d01), axis=1) / a2, 0.05, 16.0)
    cot2_base = np.clip(np.sum(d20 * (-d12), axis=1) / a2, 0.05, 16.0)

    ea = np.concatenate([i0, i1, i2])
    eb = np.concatenate([i1, i2, i0])

    # Adaptive iteration budget so dense 20k+ face meshes stay responsive
    if len(t_v) > 25000:
        outer_iters = min(outer_iters, 5)
        cg_iters = min(cg_iters, 12)
    elif len(t_v) > 10000:
        outer_iters = min(outer_iters, 8)
        cg_iters = min(cg_iters, 16)

    orig_center = uv_utils.island_uv_center(island_faces, uv_layer) if preserve_area_center else None
    orig_area = uv_utils.island_uv_area(island_faces, uv_layer) if preserve_area_center else 0.0
    orig_mean = uv.mean(axis=0)

    orient_sign = sign_flip
    init_det = (du1[:, 0] * du2[:, 1] - du1[:, 1] * du2[:, 0]) * orient_sign
    non_flipped_init = init_det > 1e-12

    def eval_E(u_arr):
        uu1 = u_arr[i1] - u_arr[i0]
        uu2 = u_arr[i2] - u_arr[i0]
        j00 = uu1[:, 0] * inv_r1x
        j10 = uu1[:, 1] * inv_r1x
        j01 = (uu2[:, 0] - j00 * r2x) * inv_r2y
        j11 = (uu2[:, 1] - j10 * r2x) * inv_r2y
        det = j00 * j11 - j01 * j10
        frob2 = j00 * j00 + j01 * j01 + j10 * j10 + j11 * j11
        inv_f2 = frob2 / np.maximum(det * det, 1e-12)
        return float(np.sum(a3 * (frob2 + area_weight * inv_f2)) / tot_3d), det

    cur_E, _ = eval_E(uv)
    init_E = cur_E
    changed = False

    for _ in range(outer_iters):
        uu1 = uv[i1] - uv[i0]
        uu2 = uv[i2] - uv[i0]
        j00 = uu1[:, 0] * inv_r1x
        j10 = uu1[:, 1] * inv_r1x
        j01 = (uu2[:, 0] - j00 * r2x) * inv_r2y
        j11 = (uu2[:, 1] - j10 * r2x) * inv_r2y

        tr = j00 + j11
        df = j10 - j01
        rn = np.maximum(np.hypot(tr, df), 1e-12)
        ct = tr / rn
        st = df / rn

        frob2 = j00 * j00 + j01 * j01 + j10 * j10 + j11 * j11
        det = j00 * j11 - j01 * j10
        s_sum = np.sqrt(np.maximum(frob2 + 2.0 * det, 1e-12))
        s_dif = np.sqrt(np.maximum(frob2 - 2.0 * det, 0.0))
        s1 = np.maximum(0.5 * (s_sum + s_dif), 1e-3)
        s2 = np.maximum(0.5 * (s_sum - s_dif), 1e-3)
        w_tri = np.clip(
            0.5 * ((1.0 + area_weight / np.maximum(s1 ** 4, 1e-4)) + (1.0 + area_weight / np.maximum(s2 ** 4, 1e-4))),
            1.0,
            25.0,
        )

        cot0 = cot0_base * w_tri
        cot1 = cot1_base * w_tri
        cot2 = cot2_base * w_tri
        ew = np.concatenate([cot2, cot0, cot1])

        diag = np.bincount(ea, weights=ew, minlength=V) + np.bincount(eb, weights=ew, minlength=V)
        inv_diag = np.where(free_mask, 1.0 / np.maximum(diag, 1e-12), 0.0)

        r01 = np.stack([ct * d01[:, 0] - st * d01[:, 1], st * d01[:, 0] + ct * d01[:, 1]], axis=1)
        r12 = np.stack([ct * d12[:, 0] - st * d12[:, 1], st * d12[:, 0] + ct * d12[:, 1]], axis=1)
        r20 = np.stack([ct * d20[:, 0] - st * d20[:, 1], st * d20[:, 0] + ct * d20[:, 1]], axis=1)

        rhs_x = (
            np.bincount(i1, weights=cot2 * r01[:, 0], minlength=V)
            - np.bincount(i0, weights=cot2 * r01[:, 0], minlength=V)
            + np.bincount(i2, weights=cot0 * r12[:, 0], minlength=V)
            - np.bincount(i1, weights=cot0 * r12[:, 0], minlength=V)
            + np.bincount(i0, weights=cot1 * r20[:, 0], minlength=V)
            - np.bincount(i2, weights=cot1 * r20[:, 0], minlength=V)
        )
        rhs_y = (
            np.bincount(i1, weights=cot2 * r01[:, 1], minlength=V)
            - np.bincount(i0, weights=cot2 * r01[:, 1], minlength=V)
            + np.bincount(i2, weights=cot0 * r12[:, 1], minlength=V)
            - np.bincount(i1, weights=cot0 * r12[:, 1], minlength=V)
            + np.bincount(i0, weights=cot1 * r20[:, 1], minlength=V)
            - np.bincount(i2, weights=cot1 * r20[:, 1], minlength=V)
        )
        rhs = np.column_stack((rhs_x, rhs_y))

        def apply_L(x_arr):
            dx = ew * (x_arr[ea, 0] - x_arr[eb, 0])
            dy = ew * (x_arr[ea, 1] - x_arr[eb, 1])
            ox = np.bincount(ea, weights=dx, minlength=V) - np.bincount(eb, weights=dx, minlength=V)
            oy = np.bincount(ea, weights=dy, minlength=V) - np.bincount(eb, weights=dy, minlength=V)
            return np.column_stack((ox, oy))

        x = uv.copy()
        r = rhs - apply_L(x)
        r[~free_mask] = 0.0
        z = inv_diag[:, None] * r
        p = z.copy()
        rz = np.sum(r * z, axis=0)

        for _cg in range(cg_iters):
            if np.max(rz) < 1e-14:
                break
            Ap = apply_L(p)
            Ap[~free_mask] = 0.0
            alpha = rz / np.maximum(np.sum(p * Ap, axis=0), 1e-30)
            x += p * alpha[None, :]
            r -= Ap * alpha[None, :]
            z = inv_diag[:, None] * r
            rz_new = np.sum(r * z, axis=0)
            p = z + p * (rz_new / np.maximum(rz, 1e-30))[None, :]
            rz = rz_new

        d_step = x - uv
        d_step[~free_mask] = 0.0

        # Exact analytic flip-free max step size t_max on all initially non-flipped triangles
        p1 = uv[i1] - uv[i0]
        p2 = uv[i2] - uv[i0]
        q1 = d_step[i1] - d_step[i0]
        q2 = d_step[i2] - d_step[i0]
        c0 = (p1[:, 0] * p2[:, 1] - p1[:, 1] * p2[:, 0]) * orient_sign
        c1 = (p1[:, 0] * q2[:, 1] - p1[:, 1] * q2[:, 0] + q1[:, 0] * p2[:, 1] - q1[:, 1] * p2[:, 0]) * orient_sign
        c2 = (q1[:, 0] * q2[:, 1] - q1[:, 1] * q2[:, 0]) * orient_sign

        t_max = 1.0
        chk = non_flipped_init & (c0 > 1e-14)
        if np.any(chk):
            a_q = c2[chk]
            b_q = c1[chk]
            c_q = c0[chk]
            lin = np.abs(a_q) < 1e-14
            if np.any(lin):
                bl = b_q[lin]
                cl = c_q[lin]
                neg_b = bl < -1e-14
                if np.any(neg_b):
                    t_max = min(t_max, float(np.min(-cl[neg_b] / bl[neg_b])))
            quad = ~lin
            if np.any(quad):
                aq = a_q[quad]
                bq = b_q[quad]
                cq = c_q[quad]
                disc = bq * bq - 4.0 * aq * cq
                hr = disc >= 0.0
                if np.any(hr):
                    sd = np.sqrt(disc[hr])
                    aa = aq[hr]
                    bb = bq[hr]
                    for rr in ((-bb - sd) / (2.0 * aa), (-bb + sd) / (2.0 * aa)):
                        pos_r = rr[(rr > 0.0) & (rr < t_max)]
                        if pos_r.size > 0:
                            t_max = min(t_max, float(np.min(pos_r)))

        t = min(1.0, t_max * 0.85)
        accepted = False
        for _bt in range(6):
            cand = uv + t * d_step
            new_E, new_det = eval_E(cand)
            if (not np.any(non_flipped_init & (new_det <= 1e-12))) and new_E <= cur_E * 1.0001:
                uv = cand
                cur_E = new_E
                accepted = True
                changed = True
                break
            t *= 0.5
        if not accepted:
            break

    if not changed and cur_E >= init_E * 0.99999:
        return 0

    if anchor_only:
        uv += (orig_mean - uv.mean(axis=0))

    for idx, lps in enumerate(node_loops):
        nu = float(uv[idx, 0])
        nv = float(uv[idx, 1])
        for lp in lps:
            lp[uv_layer].uv.x = nu
            lp[uv_layer].uv.y = nv

    if preserve_area_center and anchor_only and orig_center is not None:
        new_area = uv_utils.island_uv_area(island_faces, uv_layer)
        new_center = uv_utils.island_uv_center(island_faces, uv_layer)
        scale = math.sqrt(orig_area / new_area) if (orig_area > 1e-10 and new_area > 1e-10) else 1.0
        offset = orig_center - new_center
        uv_utils.transform_island_uv(
            island_faces, uv_layer, new_center, scale_x=scale, scale_y=scale, translate=(offset.x, offset.y)
        )

    return n_free


def _resolve_uv_node_selection_scope(objs, sync):
    """
    Determine global selection scope for UV Relax / Minimize Stretch:
      - Nothing selected OR entire mesh selected -> `apply_all = True`.
      - Partial UV or 3D selection -> `apply_all = False` (plus `use_3d_face_sel_fallback`
        when UV Sync is OFF and only 3D faces are selected with no UV loop selection).
    Returns `(bm_refs, apply_all, use_3d_face_sel_fallback, total_vis_faces)`.
    """
    bm_refs = {}
    any_uv_loop_sel = False
    total_vis_verts = 0
    total_sel_verts = 0
    total_vis_faces = 0
    total_sel_faces = 0
    has_face_sel_by_obj = {}

    for obj in objs:
        bm = bmesh.from_edit_mesh(obj.data)
        bm_refs[obj.name] = bm
        uv_layer = bm.loops.layers.uv.active
        has_face_sel_by_obj[obj.name] = False
        if uv_layer is None:
            continue
        for v in bm.verts:
            if not v.hide:
                total_vis_verts += 1
                if v.select:
                    total_sel_verts += 1
        obj_fsel = False
        for f in bm.faces:
            if not f.hide:
                total_vis_faces += 1
                if f.select:
                    total_sel_faces += 1
                    obj_fsel = True
                if (not sync) and f.select and not any_uv_loop_sel:
                    for lp in f.loops:
                        if _is_loop_selected_for_relax(lp, f, uv_layer, False):
                            any_uv_loop_sel = True
                            break
        has_face_sel_by_obj[obj.name] = obj_fsel

    apply_all = False
    use_3d_face_sel_fallback = False
    if sync:
        if total_sel_faces > 0:
            apply_all = (total_sel_faces == total_vis_faces)
        elif total_sel_verts == 0 or total_sel_verts == total_vis_verts:
            apply_all = True
    else:
        if not any_uv_loop_sel:
            if 0 < total_sel_faces < total_vis_faces:
                use_3d_face_sel_fallback = True
            else:
                apply_all = True
    return bm_refs, apply_all, use_3d_face_sel_fallback, total_vis_faces, has_face_sel_by_obj


def _collect_selected_node_keys_in_island(isl, uv_layer, sync, use_3d_face_sel_fallback, has_face_sel=False):
    """Return `(all_keys_set, selected_keys_set)` for one UV island."""
    all_keys = set()
    sel_keys = set()
    for f in isl:
        for lp in f.loops:
            uv = lp[uv_layer].uv
            key = (lp.vert.index, round(uv.x / 1e-4), round(uv.y / 1e-4))
            all_keys.add(key)
            if use_3d_face_sel_fallback:
                if f.select:
                    sel_keys.add(key)
            elif _is_loop_selected_for_relax(lp, f, uv_layer, sync, has_face_sel=has_face_sel):
                sel_keys.add(key)
    return all_keys, sel_keys


class BETTERUV_OT_minimize_stretch(bpy.types.Operator):
    """Reduce UV area and angle distortion on selected UVs"""
    bl_idname = "better_uv.minimize_stretch"
    bl_label = "Min Stretch"
    bl_options = {"REGISTER", "UNDO"}

    @classmethod
    def poll(cls, context):
        return context.mode == "EDIT_MESH" and not uv_utils.is_modal_busy()

    def execute(self, context):
        sync = uv_utils.is_uv_sync(context)
        objs = uv_utils.get_edit_mesh_objects(context)
        if not objs:
            self.report({"WARNING"}, "No mesh in Edit Mode.")
            return {"CANCELLED"}

        bm_refs, apply_all, use_3d_fallback, total_vis_faces, has_fsel_map = _resolve_uv_node_selection_scope(objs, sync)
        show_prog = total_vis_faces > 3000
        if show_prog:
            uv_utils.PROGRESS_STATE.begin(context, "Min Stretch", "Minimizing UV stretch...", 0.05, cancellable=False)

        optimized_islands = 0
        optimized_verts = 0
        try:
            work_items = []
            for obj in objs:
                bm = bm_refs[obj.name]
                bm.verts.index_update()
                uv_layer = bm.loops.layers.uv.active
                if uv_layer is None:
                    continue
                if not apply_all:
                    if sync and not any(v.select and not v.hide for v in bm.verts):
                        continue
                    if (not sync) and not any(f.select and not f.hide for f in bm.faces):
                        continue
                islands = uv_utils.extract_uv_islands(bm, uv_layer, sync, selected_only=False, include_all_visible=True)
                for isl in islands:
                    if apply_all:
                        work_items.append((obj, uv_layer, isl, None, False))
                    else:
                        all_k, sel_k = _collect_selected_node_keys_in_island(
                            isl, uv_layer, sync, use_3d_fallback, has_face_sel=has_fsel_map.get(obj.name, False)
                        )
                        if not sel_k:
                            continue
                        whole_isl = (len(sel_k) >= len(all_k))
                        work_items.append((obj, uv_layer, isl, None if whole_isl else sel_k, not whole_isl))

            updated_objs = set()
            n_work = max(1, len(work_items))
            for idx_w, (obj, uv_layer, isl, sel_keys, keep_b) in enumerate(work_items):
                if show_prog:
                    uv_utils.PROGRESS_STATE.update(
                        context, 0.08 + 0.88 * (idx_w / n_work), f"Minimizing stretch ({idx_w + 1}/{n_work})..."
                    )
                moved = _slim_optimize_island(
                    isl,
                    uv_layer,
                    obj.matrix_world,
                    selected_node_keys=sel_keys,
                    keep_borders=keep_b,
                    outer_iters=14,
                    cg_iters=22,
                    area_weight=1.25,
                    preserve_area_center=(not keep_b),
                )
                if moved > 0:
                    optimized_islands += 1
                    optimized_verts += moved
                    updated_objs.add(obj)

            for obj in updated_objs:
                bmesh.update_edit_mesh(obj.data, loop_triangles=False, destructive=False)
        finally:
            bm_refs.clear()
            if show_prog:
                uv_utils.PROGRESS_STATE.end(context)

        wm = getattr(context, "window_manager", None)
        if wm:
            for window in wm.windows:
                for area in window.screen.areas:
                    if area.type in {"IMAGE_EDITOR", "VIEW_3D"}:
                        area.tag_redraw()

        if optimized_verts == 0:
            self.report({"INFO"}, "UVs already have minimal stretch (or no valid UV islands found).")
            return {"FINISHED"}
        ops_check.refresh_active_overlays(context)
        self.report({"INFO"}, f"Minimized stretch on {optimized_islands} island(s) ({optimized_verts} vertices).")
        return {"FINISHED"}


class BETTERUV_OT_uv_relax(bpy.types.Operator):
    """Relax interior UV vertices while keeping island borders pinned"""
    bl_idname = "better_uv.uv_relax"
    bl_label = "Relax"
    bl_options = {"REGISTER", "UNDO"}

    @classmethod
    def poll(cls, context):
        return context.mode == "EDIT_MESH" and not uv_utils.is_modal_busy()

    def execute(self, context):
        sync = uv_utils.is_uv_sync(context)
        objs = uv_utils.get_edit_mesh_objects(context)
        if not objs:
            self.report({"WARNING"}, "No mesh in Edit Mode.")
            return {"CANCELLED"}

        bm_refs, relax_all, use_3d_face_sel_fallback, total_vis_faces, has_fsel_map = _resolve_uv_node_selection_scope(objs, sync)
        show_prog = total_vis_faces > 3000
        if show_prog:
            uv_utils.PROGRESS_STATE.begin(context, "UV Relax", "Relaxing UVs...", 0.05, cancellable=False)

        relaxed_verts = 0
        try:
            work_items = []
            for obj in objs:
                bm = bm_refs[obj.name]
                bm.verts.index_update()
                uv_layer = bm.loops.layers.uv.active
                if uv_layer is None:
                    continue
                if not relax_all:
                    if sync and not any(v.select and not v.hide for v in bm.verts):
                        continue
                    if (not sync) and not any(f.select and not f.hide for f in bm.faces):
                        continue
                islands = uv_utils.extract_uv_islands(bm, uv_layer, sync, selected_only=False, include_all_visible=True)
                for isl in islands:
                    if relax_all:
                        work_items.append((obj, uv_layer, isl, None))
                    else:
                        _, sel_k = _collect_selected_node_keys_in_island(
                            isl, uv_layer, sync, use_3d_face_sel_fallback, has_face_sel=has_fsel_map.get(obj.name, False)
                        )
                        if sel_k:
                            work_items.append((obj, uv_layer, isl, sel_k))

            updated_objs = set()
            n_work = max(1, len(work_items))
            for idx_w, (obj, uv_layer, isl, sel_keys) in enumerate(work_items):
                if show_prog:
                    uv_utils.PROGRESS_STATE.update(
                        context, 0.08 + 0.88 * (idx_w / n_work), f"Relaxing island {idx_w + 1}/{n_work}..."
                    )
                moved = _slim_optimize_island(
                    isl,
                    uv_layer,
                    obj.matrix_world,
                    selected_node_keys=sel_keys,
                    keep_borders=True,
                    outer_iters=10,
                    cg_iters=18,
                    area_weight=1.0,
                    preserve_area_center=False,
                )
                if moved > 0:
                    relaxed_verts += moved
                    updated_objs.add(obj)

            for obj in updated_objs:
                bmesh.update_edit_mesh(obj.data, loop_triangles=False, destructive=False)
        finally:
            bm_refs.clear()
            if show_prog:
                uv_utils.PROGRESS_STATE.end(context)

        wm = getattr(context, "window_manager", None)
        if wm:
            for window in wm.windows:
                for area in window.screen.areas:
                    if area.type in {"IMAGE_EDITOR", "VIEW_3D"}:
                        area.tag_redraw()

        if relaxed_verts == 0:
            self.report({"WARNING"}, "No interior UV vertices found to relax.")
            return {"CANCELLED"}
        ops_check.refresh_active_overlays(context)
        self.report({"INFO"}, f"Relaxed {relaxed_verts} UV vertices.")
        return {"FINISHED"}


class BETTERUV_OT_pin_uvs(bpy.types.Operator):
    """Pin or unpin selected UV vertices"""
    bl_idname = "better_uv.pin_uvs"
    bl_label = "Pin UVs"
    bl_options = {"REGISTER", "UNDO"}

    clear: bpy.props.BoolProperty(
        name="Clear",
        description="Unpin selected UV vertices (or all pinned vertices if nothing is selected)",
        default=False,
    )

    @classmethod
    def description(cls, context, properties):
        if getattr(properties, "clear", False):
            return "Unpin selected UV vertices (or all pinned vertices if nothing is selected)."
        return "Pin selected UV vertices so Unwrap and Relax keep them locked in place."

    @classmethod
    def poll(cls, context):
        return context.mode == "EDIT_MESH" and not uv_utils.is_modal_busy()

    def execute(self, context):
        sync = uv_utils.is_uv_sync(context)
        objs = uv_utils.get_edit_mesh_objects(context)
        if not objs:
            self.report({"WARNING"}, "No mesh in Edit Mode.")
            return {"CANCELLED"}

        bm_refs, apply_all, use_3d_fallback, _, has_fsel_map = _resolve_uv_node_selection_scope(objs, sync)
        target_state = not bool(self.clear)
        changed_nodes = 0

        for obj in objs:
            bm = bm_refs[obj.name]
            bm.verts.index_update()
            uv_layer = bm.loops.layers.uv.active
            if uv_layer is None:
                continue

            uv_nodes = defaultdict(list)
            target_keys = set()

            for f in bm.faces:
                if f.hide:
                    continue
                for lp in f.loops:
                    uv = lp[uv_layer].uv
                    key = (lp.vert.index, round(uv.x / 1e-4), round(uv.y / 1e-4))
                    uv_nodes[key].append(lp)
                    if apply_all:
                        target_keys.add(key)
                    elif use_3d_fallback:
                        if f.select:
                            target_keys.add(key)
                    elif _is_loop_selected_for_relax(lp, f, uv_layer, sync, has_face_sel=has_fsel_map.get(obj.name, False)):
                        target_keys.add(key)

            obj_changed = False
            for k in target_keys:
                node_changed = False
                for lp in uv_nodes[k]:
                    luv = lp[uv_layer]
                    if hasattr(luv, "pin_uv") and bool(luv.pin_uv) != target_state:
                        luv.pin_uv = target_state
                        node_changed = True
                if node_changed:
                    changed_nodes += 1
                    obj_changed = True

            if obj_changed:
                bmesh.update_edit_mesh(obj.data, loop_triangles=False, destructive=False)

        bm_refs.clear()

        wm = getattr(context, "window_manager", None)
        if wm:
            for window in wm.windows:
                for area in window.screen.areas:
                    if area.type in {"IMAGE_EDITOR", "VIEW_3D"}:
                        area.tag_redraw()

        if self.clear:
            msg = f"Unpinned {changed_nodes} UV vertex(es)." if changed_nodes else "No pinned UV vertices to clear."
        else:
            msg = f"Pinned {changed_nodes} UV vertex(es)." if changed_nodes else "Selected UV vertices are already pinned."
        self.report({"INFO"}, msg)
        return {"FINISHED"}


class BETTERUV_OT_straighten_edges(bpy.types.Operator):
    """Straighten selected UV edge chains along horizontal or vertical axes"""
    bl_idname = "better_uv.straighten_edges"
    bl_label = "Straighten Edges"
    bl_options = {"REGISTER", "UNDO"}

    relax_neighbors: bpy.props.BoolProperty(
        name="Relax Neighbors",
        description="Pin straightened edges and relax surrounding UV vertices",
        default=False,
    )

    @classmethod
    def description(cls, context, properties):
        if getattr(properties, "relax_neighbors", False):
            return "Straighten selected UV edge chains, pin them, and relax surrounding UV vertices to reduce distortion."
        return "Straighten selected UV edge chains strictly along the horizontal or vertical axis."

    @classmethod
    def poll(cls, context):
        return context.mode == "EDIT_MESH" and not uv_utils.is_modal_busy()

    @staticmethod
    def _straighten_edges_on_bmesh(bm, uv_layer, sync):
        """
        Collect selected UV edges, split into smooth chains (breaking at sharp >45° corners
        and junctions so rectangular borders and crossing loops straighten cleanly!), detect
        each chain's natural H/V axis automatically, and align all welded UV loops at every node.
        Returns number of straightened UV edges.
        """
        bm.verts.index_update()
        uv_nodes = defaultdict(list)
        node_pos = {}
        sel_edges_uv = set()
        sel_edges_3d_fallback = set()

        for f in bm.faces:
            if f.hide:
                continue
            lps = list(f.loops)
            m = len(lps)
            if m < 2:
                continue
            f_keys = []
            for lp in lps:
                uv = lp[uv_layer].uv
                k = (lp.vert.index, round(uv.x / 1e-4), round(uv.y / 1e-4))
                uv_nodes[k].append(lp)
                if k not in node_pos:
                    node_pos[k] = Vector((uv.x, uv.y))
                f_keys.append(k)

            for i in range(m):
                lp = lps[i]
                lp_next = lp.link_loop_next
                k0 = f_keys[i]
                k1 = f_keys[(i + 1) % m]
                if k0 == k1:
                    continue
                ek = (k0, k1) if k0 < k1 else (k1, k0)

                if sync:
                    if lp.edge.select or (lp.vert.select and lp_next.vert.select):
                        sel_edges_uv.add(ek)
                else:
                    if f.select:
                        uv_e_sel = uv_utils.is_edge_uv_selected(lp, uv_layer, False) or (
                            uv_utils.is_loop_uv_selected(lp, uv_layer, False)
                            and uv_utils.is_loop_uv_selected(lp_next, uv_layer, False)
                        )
                        if uv_e_sel:
                            sel_edges_uv.add(ek)
                    if lp.edge.select:
                        sel_edges_3d_fallback.add(ek)

        total_vis_uv_edges = 0
        if (not sel_edges_uv) and sel_edges_3d_fallback:
            seen_all_e = set()
            for f in bm.faces:
                if f.hide:
                    continue
                for e in f.edges:
                    if not e.hide:
                        seen_all_e.add(e)
            total_vis_uv_edges = len(seen_all_e)
        if sel_edges_uv:
            sel_edges = sel_edges_uv
        elif sel_edges_3d_fallback and len(sel_edges_3d_fallback) < total_vis_uv_edges:
            sel_edges = sel_edges_3d_fallback
        else:
            sel_edges = set()
        if not sel_edges:
            return 0, set()

        adj = defaultdict(list)
        for ek in sel_edges:
            a, b = ek
            adj[a].append((b, ek))
            adj[b].append((a, ek))

        def _should_continue(u, v, w):
            """Continue same chain only through degree-2 vertices with smooth bend <= 45°."""
            if len(adj[v]) != 2:
                return False
            d1 = node_pos[v] - node_pos[u]
            d2 = node_pos[w] - node_pos[v]
            l1 = d1.length
            l2 = d2.length
            if l1 < 1e-8 or l2 < 1e-8:
                return True
            cos_a = max(-1.0, min(1.0, (d1.x * d2.x + d1.y * d2.y) / (l1 * l2)))
            return cos_a >= 0.7071  # <= 45 deg turn

        visited_edges = set()
        chains = []

        for start_ek in sorted(sel_edges):
            if start_ek in visited_edges:
                continue
            a, b = start_ek
            visited_edges.add(start_ek)

            back_nodes = [a]
            cur = a
            prev = b
            while True:
                nbs = [(nb, ek) for nb, ek in adj[cur] if ek not in visited_edges]
                if len(nbs) != 1:
                    break
                nb, ek = nbs[0]
                if not _should_continue(prev, cur, nb):
                    break
                visited_edges.add(ek)
                back_nodes.append(nb)
                prev, cur = cur, nb

            back_nodes.reverse()

            fwd_nodes = [b]
            cur = b
            prev = a
            while True:
                nbs = [(nb, ek) for nb, ek in adj[cur] if ek not in visited_edges]
                if len(nbs) != 1:
                    break
                nb, ek = nbs[0]
                if not _should_continue(prev, cur, nb):
                    break
                visited_edges.add(ek)
                fwd_nodes.append(nb)
                prev, cur = cur, nb

            chains.append(back_nodes + fwd_nodes)

        target_x = defaultdict(list)
        target_y = defaultdict(list)

        for chain in chains:
            if len(chain) < 2:
                continue
            p_start = node_pos[chain[0]]
            p_end = node_pos[chain[-1]]
            dx_end = abs(p_end.x - p_start.x)
            dy_end = abs(p_end.y - p_start.y)

            sum_dx = 0.0
            sum_dy = 0.0
            sum_len = 0.0
            sum_wx = 0.0
            sum_wy = 0.0

            for i in range(len(chain) - 1):
                pa = node_pos[chain[i]]
                pb = node_pos[chain[i + 1]]
                dx = abs(pb.x - pa.x)
                dy = abs(pb.y - pa.y)
                seg_l = math.hypot(dx, dy)
                w = seg_l if seg_l > 1e-8 else 1.0
                sum_dx += dx
                sum_dy += dy
                sum_len += w
                sum_wx += w * 0.5 * (pa.x + pb.x)
                sum_wy += w * 0.5 * (pa.y + pb.y)

            if sum_len <= 1e-12:
                continue

            if chain[0] != chain[-1] and (dx_end + dy_end) > 1e-6:
                is_horizontal = (dx_end >= dy_end)
            else:
                is_horizontal = (sum_dx >= sum_dy)

            unique_chain_nodes = set(chain)
            if is_horizontal:
                line_y = sum_wy / sum_len
                for nk in unique_chain_nodes:
                    target_y[nk].append(line_y)
            else:
                line_x = sum_wx / sum_len
                for nk in unique_chain_nodes:
                    target_x[nk].append(line_x)

        all_affected = set(target_x.keys()) | set(target_y.keys())
        new_pinned_keys = set()
        for nk in all_affected:
            nx = (sum(target_x[nk]) / len(target_x[nk])) if nk in target_x else None
            ny = (sum(target_y[nk]) / len(target_y[nk])) if nk in target_y else None
            for lp in uv_nodes[nk]:
                if nx is not None:
                    lp[uv_layer].uv.x = nx
                if ny is not None:
                    lp[uv_layer].uv.y = ny
                uv = lp[uv_layer].uv
                new_pinned_keys.add((lp.vert.index, round(uv.x / 1e-4), round(uv.y / 1e-4)))

        return len(sel_edges), new_pinned_keys

    def execute(self, context):
        sync = uv_utils.is_uv_sync(context)
        objs = uv_utils.get_edit_mesh_objects(context)
        if not objs:
            self.report({"WARNING"}, "No mesh in Edit Mode.")
            return {"CANCELLED"}

        total_edges = 0
        relaxed_verts = 0
        for obj in objs:
            bm = bmesh.from_edit_mesh(obj.data)
            uv_layer = bm.loops.layers.uv.active
            if uv_layer is None:
                continue
            res = self._straighten_edges_on_bmesh(bm, uv_layer, sync)
            if isinstance(res, tuple):
                cnt, pinned_keys = res
            else:
                cnt, pinned_keys = res, set()
            if cnt > 0:
                total_edges += cnt
                if self.relax_neighbors and pinned_keys:
                    islands = uv_utils.extract_uv_islands(
                        bm, uv_layer, sync, selected_only=False, include_all_visible=True
                    )
                    for isl in islands:
                        isl_keys = {
                            (lp.vert.index, round(lp[uv_layer].uv.x / 1e-4), round(lp[uv_layer].uv.y / 1e-4))
                            for f in isl for lp in f.loops
                        }
                        hit_keys = isl_keys & pinned_keys
                        if not hit_keys:
                            continue
                        moved = _slim_optimize_island(
                            isl,
                            uv_layer,
                            obj.matrix_world,
                            selected_node_keys=None,
                            keep_borders=True,
                            outer_iters=10,
                            cg_iters=18,
                            area_weight=1.0,
                            preserve_area_center=False,
                            extra_pinned_keys=hit_keys,
                        )
                        if moved == 0:
                            # E.g. 1-quad-wide strip with no interior vertices -> relax unpinned border vertices!
                            moved = _slim_optimize_island(
                                isl,
                                uv_layer,
                                obj.matrix_world,
                                selected_node_keys=None,
                                keep_borders=False,
                                outer_iters=10,
                                cg_iters=18,
                                area_weight=1.0,
                                preserve_area_center=False,
                                extra_pinned_keys=hit_keys,
                            )
                        relaxed_verts += moved
                bmesh.update_edit_mesh(obj.data, loop_triangles=False, destructive=False)

        wm = getattr(context, "window_manager", None)
        if wm:
            for window in wm.windows:
                for area in window.screen.areas:
                    if area.type in {"IMAGE_EDITOR", "VIEW_3D"}:
                        area.tag_redraw()

        if total_edges == 0:
            self.report({"WARNING"}, "Select one or more UV edges to straighten.")
            return {"CANCELLED"}
        ops_check.refresh_active_overlays(context)
        if self.relax_neighbors:
            self.report({"INFO"}, f"Straightened {total_edges} UV edge(s) and relaxed {relaxed_verts} neighbor vertex(es).")
        else:
            self.report({"INFO"}, f"Straightened {total_edges} UV edge(s) along their axis.")
        return {"FINISHED"}


def _fit_2d_similarity_transform(src_pts, dst_pts, match_scale=True):
    """
    Compute exact optimal 2D similarity transform (s, cos_t, sin_t, tx, ty) mapping
    `src_pts` onto `dst_pts` without flipping orientation:
      dst_approx = s * R(theta) * (src - c_src) + c_dst
    Handles 1-point translation cleanly as well as multi-point edge chains!
    """
    n = min(len(src_pts), len(dst_pts))
    if n == 0:
        return 1.0, 1.0, 0.0, (0.0, 0.0), (0.0, 0.0)
    cx_s = sum(p[0] for p in src_pts[:n]) / n
    cy_s = sum(p[1] for p in src_pts[:n]) / n
    cx_d = sum(p[0] for p in dst_pts[:n]) / n
    cy_d = sum(p[1] for p in dst_pts[:n]) / n
    if n == 1:
        return 1.0, 1.0, 0.0, (cx_s, cy_s), (cx_d, cy_d)

    dot_sum = 0.0
    cross_sum = 0.0
    src_norm2 = 0.0
    for i in range(n):
        sx = src_pts[i][0] - cx_s
        sy = src_pts[i][1] - cy_s
        dx = dst_pts[i][0] - cx_d
        dy = dst_pts[i][1] - cy_d
        dot_sum += sx * dx + sy * dy
        cross_sum += sx * dy - sy * dx
        src_norm2 += sx * sx + sy * sy

    h = math.hypot(dot_sum, cross_sum)
    if h < 1e-12 or src_norm2 < 1e-12:
        return 1.0, 1.0, 0.0, (cx_s, cy_s), (cx_d, cy_d)

    cos_t = dot_sum / h
    sin_t = cross_sum / h
    scale = (h / src_norm2) if match_scale else 1.0
    scale = max(0.10, min(10.0, scale))
    return scale, cos_t, sin_t, (cx_s, cy_s), (cx_d, cy_d)


def _apply_2d_similarity_to_island(island_faces, uv_layer, scale, cos_t, sin_t, c_src, c_dst):
    cx_s, cy_s = c_src
    cx_d, cy_d = c_dst
    for f in island_faces:
        for lp in f.loops:
            uv = lp[uv_layer].uv
            dx = (uv.x - cx_s) * scale
            dy = (uv.y - cy_s) * scale
            uv.x = cx_d + (dx * cos_t - dy * sin_t)
            uv.y = cy_d + (dx * sin_t + dy * cos_t)


def _collect_selected_mesh_edges_for_stitch(bm, uv_layer, sync):
    """Collect manifold visible mesh edges selected in UV Editor (or partial 3D edge selection fallback)."""
    sel_uv = set()
    sel_3d = set()
    all_manifold = set()
    for f in bm.faces:
        if f.hide:
            continue
        for lp in f.loops:
            e = lp.edge
            if e.hide or len(e.link_faces) != 2:
                continue
            if any(nf.hide for nf in e.link_faces):
                continue
            all_manifold.add(e)
            if sync:
                if e.select or (lp.vert.select and lp.link_loop_next.vert.select):
                    sel_uv.add(e)
            else:
                if f.select:
                    if uv_utils.is_edge_uv_selected(lp, uv_layer, False) or (
                        uv_utils.is_loop_uv_selected(lp, uv_layer, False)
                        and uv_utils.is_loop_uv_selected(lp.link_loop_next, uv_layer, False)
                    ):
                        sel_uv.add(e)
                if e.select:
                    sel_3d.add(e)
    if sel_uv:
        return sel_uv
    if sel_3d and len(sel_3d) < len(all_manifold):
        return sel_3d
    return set()


class BETTERUV_OT_stitch_weld(bpy.types.Operator):
    """Align and weld selected UV seam edges"""
    bl_idname = "better_uv.stitch_weld"
    bl_label = "Stitch / Weld"
    bl_options = {"REGISTER", "UNDO"}

    match_scale: bpy.props.BoolProperty(
        name="Match Scale",
        description="Automatically match the moving island's scale to the anchor island before welding",
        default=True,
    )

    @classmethod
    def poll(cls, context):
        return context.mode == "EDIT_MESH" and not uv_utils.is_modal_busy()

    @staticmethod
    def _loop_for_edge_vert(face, edge, vert):
        for lp in face.loops:
            if lp.edge == edge:
                if lp.vert == vert:
                    return lp
                if lp.link_loop_next.vert == vert:
                    return lp.link_loop_next
        return None

    def execute(self, context):
        sync = uv_utils.is_uv_sync(context)
        objs = uv_utils.get_edit_mesh_objects(context)
        if not objs:
            self.report({"WARNING"}, "No mesh in Edit Mode.")
            return {"CANCELLED"}

        stitched_islands = 0
        welded_edges = 0

        for obj in objs:
            bm = bmesh.from_edit_mesh(obj.data)
            uv_layer = bm.loops.layers.uv.active
            if uv_layer is None:
                continue
            bm.verts.index_update()
            bm.faces.index_update()

            sel_edges = _collect_selected_mesh_edges_for_stitch(bm, uv_layer, sync)
            if not sel_edges:
                continue

            islands = uv_utils.extract_uv_islands(bm, uv_layer, sync, selected_only=False, include_all_visible=True)
            if not islands:
                continue

            face_to_isl = {}
            isl_pinned = []
            isl_active = []
            active_f = getattr(bm.faces, "active", None)
            for idx_i, isl in enumerate(islands):
                has_pin = False
                has_act = False
                for f in isl:
                    face_to_isl[f] = idx_i
                    if f == active_f:
                        has_act = True
                    if not has_pin:
                        for lp in f.loops:
                            if getattr(lp[uv_layer], "pin_uv", False):
                                has_pin = True
                                break
                isl_pinned.append(has_pin)
                isl_active.append(has_act)

            # Partition selected manifold edges into cross-island seams vs same-island splits
            pair_edges = defaultdict(list)
            same_isl_edges = []
            for e in sel_edges:
                f0, f1 = e.link_faces[0], e.link_faces[1]
                i0 = face_to_isl.get(f0)
                i1 = face_to_isl.get(f1)
                if i0 is None or i1 is None:
                    continue
                if i0 == i1:
                    same_isl_edges.append((e, f0, f1, i0))
                else:
                    pk = (i0, i1) if i0 < i1 else (i1, i0)
                    pair_edges[pk].append((e, f0, f1, i0, i1))

            # Build per-island welded UV-node lookup for exact seam snapping
            isl_vert_nodes = {}

            def _get_isl_vert_loops(isl_idx, vert, ref_uv):
                """Return all loops in `islands[isl_idx]` belonging to `vert` welded at `ref_uv`."""
                eps2 = (uv_utils.UV_EPS * 4.0) ** 2
                out = []
                for f in islands[isl_idx]:
                    for lp in f.loops:
                        if lp.vert == vert and (lp[uv_layer].uv - ref_uv).length_squared <= eps2:
                            out.append(lp)
                return out

            obj_changed = False

            # 1. Cross-island stitching (BFS across connected island graph; anchor = pinned / active / largest!)
            if pair_edges:
                adj_isl = defaultdict(list)
                for (ia, ib), elist in pair_edges.items():
                    adj_isl[ia].append((ib, elist))
                    adj_isl[ib].append((ia, elist))

                visited_isl = set()
                # Order roots so pinned / active / largest island anchors each stitched cluster
                all_nodes = sorted(
                    adj_isl.keys(),
                    key=lambda i: (1 if isl_pinned[i] else 0, 1 if isl_active[i] else 0, len(islands[i])),
                    reverse=True,
                )

                for root in all_nodes:
                    if root in visited_isl:
                        continue
                    visited_isl.add(root)
                    q = deque([root])
                    while q:
                        anchor_i = q.popleft()
                        for mover_i, elist in adj_isl[anchor_i]:
                            if mover_i in visited_isl:
                                continue
                            visited_isl.add(mover_i)
                            q.append(mover_i)

                            # Gather unique shared vertex pairs (mover_uv -> anchor_uv) along seam edges
                            v_pairs = {}
                            for e, f0, f1, i0, i1 in elist:
                                f_anc = f0 if i0 == anchor_i else f1
                                f_mov = f1 if i0 == anchor_i else f0
                                for v in e.verts:
                                    if v in v_pairs:
                                        continue
                                    lp_a = self._loop_for_edge_vert(f_anc, e, v)
                                    lp_m = self._loop_for_edge_vert(f_mov, e, v)
                                    if lp_a is not None and lp_m is not None:
                                        v_pairs[v] = (lp_m[uv_layer].uv.copy(), lp_a[uv_layer].uv.copy())

                            if not v_pairs:
                                continue

                            # Capture mover loop clusters BEFORE transforming
                            mover_loop_clusters = {
                                v: _get_isl_vert_loops(mover_i, v, uv_m)
                                for v, (uv_m, _) in v_pairs.items()
                            }

                            src_pts = [(uv_m.x, uv_m.y) for uv_m, _ in v_pairs.values()]
                            dst_pts = [(uv_a.x, uv_a.y) for _, uv_a in v_pairs.values()]
                            scale, cos_t, sin_t, c_src, c_dst = _fit_2d_similarity_transform(
                                src_pts, dst_pts, match_scale=bool(self.match_scale)
                            )
                            _apply_2d_similarity_to_island(
                                islands[mover_i], uv_layer, scale, cos_t, sin_t, c_src, c_dst
                            )

                            # Exact zero-gap snap of shared seam vertices onto the anchor UV coordinates!
                            for v, (_, uv_a) in v_pairs.items():
                                for lp_m in mover_loop_clusters.get(v, ()):
                                    lp_m[uv_layer].uv.x = uv_a.x
                                    lp_m[uv_layer].uv.y = uv_a.y

                            stitched_islands += 1
                            welded_edges += len(elist)
                            obj_changed = True

            # 2. Same-island split/slit welding (e.g. closing an internal dart or split seam)
            if same_isl_edges:
                eps2 = (uv_utils.UV_EPS * 2.0) ** 2
                for e, f0, f1, isl_idx in same_isl_edges:
                    edge_welded = False
                    for v in e.verts:
                        lp0 = self._loop_for_edge_vert(f0, e, v)
                        lp1 = self._loop_for_edge_vert(f1, e, v)
                        if lp0 is None or lp1 is None:
                            continue
                        uv0 = lp0[uv_layer].uv.copy()
                        uv1 = lp1[uv_layer].uv.copy()
                        if (uv0 - uv1).length_squared <= eps2:
                            continue
                        pin0 = bool(getattr(lp0[uv_layer], "pin_uv", False))
                        pin1 = bool(getattr(lp1[uv_layer], "pin_uv", False))
                        if pin0 and not pin1:
                            target = uv0
                        elif pin1 and not pin0:
                            target = uv1
                        else:
                            target = (uv0 + uv1) * 0.5
                        c0 = _get_isl_vert_loops(isl_idx, v, uv0)
                        c1 = _get_isl_vert_loops(isl_idx, v, uv1)
                        for lp in c0:
                            lp[uv_layer].uv.x = target.x
                            lp[uv_layer].uv.y = target.y
                        for lp in c1:
                            lp[uv_layer].uv.x = target.x
                            lp[uv_layer].uv.y = target.y
                        edge_welded = True
                    if edge_welded:
                        welded_edges += 1
                        obj_changed = True

            if obj_changed:
                bmesh.update_edit_mesh(obj.data, loop_triangles=False, destructive=False)

        wm = getattr(context, "window_manager", None)
        if wm:
            for window in wm.windows:
                for area in window.screen.areas:
                    if area.type in {"IMAGE_EDITOR", "VIEW_3D"}:
                        area.tag_redraw()

        if welded_edges == 0:
            self.report({"WARNING"}, "Select one or more split UV seam edges to stitch/weld.")
            return {"CANCELLED"}
        ops_check.refresh_active_overlays(context)
        if stitched_islands > 0:
            self.report({"INFO"}, f"Stitched {stitched_islands} island(s) across {welded_edges} edge(s).")
        else:
            self.report({"INFO"}, f"Welded {welded_edges} split seam edge(s).")
        return {"FINISHED"}


class BETTERUV_OT_seams_from_islands(bpy.types.Operator):
    """Mark UV seams along island boundaries"""
    bl_idname = "better_uv.seams_from_islands"
    bl_label = "Seams from Islands"
    bl_options = {"REGISTER", "UNDO"}

    @classmethod
    def poll(cls, context):
        return context.mode == "EDIT_MESH" and not uv_utils.is_modal_busy()

    def execute(self, context):
        sync = uv_utils.is_uv_sync(context)
        objs = uv_utils.get_edit_mesh_objects(context)
        if not objs:
            self.report({"WARNING"}, "No mesh in Edit Mode.")
            return {"CANCELLED"}

        bm_refs, target_faces_by_obj, _ = uv_utils.resolve_target_faces_multi(objs, sync)
        eps2 = uv_utils.UV_EPS * uv_utils.UV_EPS
        marked_seams = 0

        for obj in objs:
            bm = bm_refs[obj.name]
            uv_layer = bm.loops.layers.uv.active
            if uv_layer is None:
                continue
            target_faces = target_faces_by_obj.get(obj.name, [])
            if not target_faces:
                continue
            tset = set(target_faces)
            seen_e = set()
            changed = False

            for f in target_faces:
                for lp in f.loops:
                    e = lp.edge
                    if e in seen_e or e.hide:
                        continue
                    seen_e.add(e)
                    lfs = [nf for nf in e.link_faces if not nf.hide]
                    if len(lfs) < 2:
                        if e.seam:
                            e.seam = False
                            changed = True
                        continue
                    f0, f1 = lfs[0], lfs[1]
                    # Only clear/mark seams touching our target faces
                    if f0 not in tset and f1 not in tset:
                        continue
                    lp0 = next((x for x in f0.loops if x.edge == e), None)
                    lp1 = next((x for x in f1.loops if x.edge == e), None)
                    if lp0 is None or lp1 is None:
                        continue
                    au0, au1 = lp0[uv_layer].uv, lp0.link_loop_next[uv_layer].uv
                    va0, va1 = lp0.vert, lp0.link_loop_next.vert
                    bu0, bu1 = lp1[uv_layer].uv, lp1.link_loop_next[uv_layer].uv
                    vb0, vb1 = lp1.vert, lp1.link_loop_next.vert
                    welded = (
                        (va0 == vb0 and va1 == vb1 and (au0 - bu0).length_squared < eps2 and (au1 - bu1).length_squared < eps2)
                        or (va0 == vb1 and va1 == vb0 and (au0 - bu1).length_squared < eps2 and (au1 - bu0).length_squared < eps2)
                    )
                    should_seam = not welded
                    if e.seam != should_seam:
                        e.seam = should_seam
                        changed = True
                    if should_seam:
                        marked_seams += 1

            if changed:
                bmesh.update_edit_mesh(obj.data, loop_triangles=False, destructive=False)

        bm_refs.clear()
        self.report({"INFO"}, f"Marked {marked_seams} Blender UV seam edge(s) from UV islands.")
        return {"FINISHED"}


class BETTERUV_OT_clear_seams(bpy.types.Operator):
    """Clear UV seams on the current selection"""
    bl_idname = "better_uv.clear_seams"
    bl_label = "Clear Seams"
    bl_options = {"REGISTER", "UNDO"}

    @classmethod
    def poll(cls, context):
        return context.mode == "EDIT_MESH" and not uv_utils.is_modal_busy()

    def execute(self, context):
        sync = uv_utils.is_uv_sync(context)
        objs = uv_utils.get_edit_mesh_objects(context)
        if not objs:
            self.report({"WARNING"}, "No mesh in Edit Mode.")
            return {"CANCELLED"}

        bm_refs, target_faces_by_obj, is_partial = uv_utils.resolve_target_faces_multi(objs, sync)
        cleared = 0

        ts = getattr(getattr(context, "scene", None), "tool_settings", None)
        sm = tuple(getattr(ts, "mesh_select_mode", (False, False, True))) if ts is not None else (False, False, True)
        for obj in objs:
            bm = bm_refs[obj.name]
            target_edges = set()
            if is_partial:
                if sync and sm[1]:
                    vis_e_cnt = sum(1 for e in bm.edges if not e.hide)
                    sel_e = [e for e in bm.edges if e.select and not e.hide]
                    if 0 < len(sel_e) < vis_e_cnt:
                        target_edges.update(sel_e)
                    else:
                        for f in target_faces_by_obj.get(obj.name, ()):
                            target_edges.update(f.edges)
                else:
                    for f in target_faces_by_obj.get(obj.name, ()):
                        target_edges.update(f.edges)
            else:
                target_edges.update(e for e in bm.edges if not e.hide)

            changed = False
            for e in target_edges:
                if e.seam:
                    e.seam = False
                    cleared += 1
                    changed = True
            if changed:
                bmesh.update_edit_mesh(obj.data, loop_triangles=False, destructive=False)

        bm_refs.clear()
        if cleared > 0:
            from . import ops_unwrap
            ops_unwrap.reset_unwrap_cycle_state()
        self.report({"INFO"}, f"Cleared {cleared} UV seam edge(s)." if cleared else "No UV seams to clear.")
        return {"FINISHED"}


def _build_feathered_face_scale_map(island_faces, selected_faces, uv_layer, matrix_world, factor=1.40, feather_rings=2):
    """
    Build a smooth per-face relative linear scale map for SLIM Local Resolution Boost/Reduce:
      - Scales selected faces' target resolution by `factor` relative to their current UV-to-3D density
        (so clicking Boost/Reduce multiple times compounds cleanly!).
      - Automatically adapts feather width (1 ring on compact islands, 2 rings on dense islands)
        so unselected surrounding faces keep crisp contrast and yield space smoothly.
    """
    if not island_faces or not selected_faces:
        return None
    fset = set(island_faces)
    sel_set = set(selected_faces) & fset
    n_unsel = len(fset) - len(sel_set)
    if not sel_set or n_unsel <= 0:
        return None

    cur_d = {}
    d_vals = []
    for f in island_faces:
        a3 = uv_utils.face_world_area(f, matrix_world)
        auv = abs(uv_utils.face_uv_signed_area(f, uv_layer))
        if a3 > 1e-10:
            d = math.sqrt(max(auv, 1e-12) / a3)
            cur_d[f] = d
            d_vals.append(d)
    if not d_vals:
        return None
    d_vals.sort()
    med_d = max(d_vals[len(d_vals) // 2], 1e-6)

    adj = defaultdict(set)
    for f in island_faces:
        for e in f.edges:
            for nb in e.link_faces:
                if nb != f and nb in fset:
                    adj[f].add(nb)

    eff_rings = 1 if n_unsel < max(24, len(sel_set) * 5) else max(1, int(feather_rings))
    ring_dist = {f: 0 for f in sel_set}
    q = deque(sel_set)
    while q:
        cur = q.popleft()
        rd = ring_dist[cur]
        if rd >= eff_rings:
            continue
        for nb in adj[cur]:
            if nb not in ring_dist:
                ring_dist[nb] = rd + 1
                q.append(nb)

    target_d = {}
    for f in island_faces:
        d0 = cur_d.get(f, med_d)
        d_clamped = max(0.25 * med_d, min(4.0 * med_d, d0))
        rd = ring_dist.get(f)
        if rd is None:
            target_d[f] = d_clamped
        elif rd == 0:
            if factor >= 1.0:
                base = max(d_clamped, med_d * 0.65)
            else:
                base = min(d_clamped, med_d * 1.50)
            target_d[f] = max(0.18 * med_d, min(5.5 * med_d, base * factor))
        else:
            w = 0.30 if eff_rings == 1 else (0.45 * (1.0 - (rd / float(eff_rings + 1))))
            eff_f = 1.0 + (factor - 1.0) * w
            target_d[f] = max(0.18 * med_d, min(5.5 * med_d, d_clamped * eff_f))

    return {f: max(0.15, min(6.0, target_d[f] / med_d)) for f in island_faces}


class BETTERUV_OT_local_res_boost(bpy.types.Operator):
    """Increase or decrease local UV resolution on selected faces within an island"""
    bl_idname = "better_uv.local_res_boost"
    bl_label = "Local Resolution Boost"
    bl_options = {"REGISTER", "UNDO"}

    factor: bpy.props.FloatProperty(
        name="Scale Factor",
        description="Relative UV resolution multiplier for selected faces",
        default=1.40,
        min=0.40,
        max=2.50,
        precision=2,
    )

    @classmethod
    def description(cls, context, properties):
        if getattr(properties, "factor", 1.40) < 1.0:
            return "Reduce local UV texel resolution on selected faces inside their island to free texture space for hero areas."
        return "Increase local UV texel resolution on selected faces inside their island without breaking seams."

    @classmethod
    def poll(cls, context):
        return context.mode == "EDIT_MESH" and not uv_utils.is_modal_busy()

    def execute(self, context):
        sync = uv_utils.is_uv_sync(context)
        objs = uv_utils.get_edit_mesh_objects(context)
        if not objs:
            self.report({"WARNING"}, "No mesh in Edit Mode.")
            return {"CANCELLED"}

        bm_refs, target_faces_by_obj, is_partial = uv_utils.resolve_target_faces_multi(objs, sync)
        if not is_partial:
            bm_refs.clear()
            self.report({"WARNING"}, "Select a partial region inside an island to adjust local resolution.")
            return {"CANCELLED"}

        boosted_islands = 0
        moved_verts = 0
        updated_objs = set()

        try:
            for obj in objs:
                sel_faces_list = target_faces_by_obj.get(obj.name, [])
                if not sel_faces_list:
                    continue
                sel_set = set(sel_faces_list)
                bm = bm_refs[obj.name]
                bm.verts.index_update()
                uv_layer = bm.loops.layers.uv.active
                if uv_layer is None:
                    continue

                islands = uv_utils.extract_uv_islands(
                    bm, uv_layer, sync, selected_only=False, include_all_visible=True
                )
                for isl in islands:
                    isl_sel = [f for f in isl if f in sel_set]
                    if not isl_sel or len(isl_sel) >= len(isl):
                        continue
                    f_scale_map = _build_feathered_face_scale_map(
                        isl, isl_sel, uv_layer, obj.matrix_world, factor=float(self.factor), feather_rings=2
                    )
                    if not f_scale_map:
                        continue
                    moved = _slim_optimize_island(
                        isl,
                        uv_layer,
                        obj.matrix_world,
                        selected_node_keys=None,
                        keep_borders=True,
                        outer_iters=18,
                        cg_iters=26,
                        area_weight=1.30,
                        preserve_area_center=False,
                        face_scale_map=f_scale_map,
                    )
                    if moved > 0:
                        boosted_islands += 1
                        moved_verts += moved
                        updated_objs.add(obj)

            for obj in updated_objs:
                bmesh.update_edit_mesh(obj.data, loop_triangles=False, destructive=False)
        finally:
            bm_refs.clear()

        wm = getattr(context, "window_manager", None)
        if wm:
            for window in wm.windows:
                for area in window.screen.areas:
                    if area.type in {"IMAGE_EDITOR", "VIEW_3D"}:
                        area.tag_redraw()

        if boosted_islands == 0:
            self.report({"WARNING"}, "Select only a sub-region inside a UV island (not the entire island).")
            return {"CANCELLED"}

        ops_check.refresh_active_overlays(context)
        verb = "Boosted" if self.factor >= 1.0 else "Reduced"
        self.report({"INFO"}, f"{verb} local UV resolution ({self.factor:.2f}x) on {boosted_islands} island(s).")
        return {"FINISHED"}


CLASSES = (
    BETTERUV_OT_auto_follow_quads,
    BETTERUV_OT_straighten_edges,
    BETTERUV_OT_stitch_weld,
    BETTERUV_OT_minimize_stretch,
    BETTERUV_OT_uv_relax,
    BETTERUV_OT_local_res_boost,
    BETTERUV_OT_pin_uvs,
    BETTERUV_OT_seams_from_islands,
    BETTERUV_OT_clear_seams,
)


def register():
    for cls in CLASSES:
        bpy.utils.register_class(cls)


def unregister():
    for cls in reversed(CLASSES):
        bpy.utils.unregister_class(cls)
