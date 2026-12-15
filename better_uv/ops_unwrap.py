# Better UV - Blender 5.0+ Add-on
# Copyright (c) 2026 Naho Studio. All rights reserved.

import heapq
import math
import random
import threading
import time
from collections import defaultdict, deque

import bpy
import bmesh
import numpy as np
from mathutils import Vector
try:
    from mathutils.bvhtree import BVHTree
    _HAS_BVH = True
except ImportError:
    _HAS_BVH = False


def _fibonacci_hemisphere_dirs(n=14):
    """Uniform unit sample directions on the +Z hemisphere (z >= 0.20 to prevent self-grazing hits)."""
    golden = math.pi * (3.0 - math.sqrt(5.0))
    dirs = []
    for i in range(n):
        z = 0.20 + 0.78 * ((i + 0.5) / float(n))
        r = math.sqrt(max(0.0, 1.0 - z * z))
        th = golden * i
        dirs.append((r * math.cos(th), r * math.sin(th), z))
    return tuple(dirs)


_HEMI_DIRS_14 = _fibonacci_hemisphere_dirs(14)
_HEMI_DIRS_8 = _fibonacci_hemisphere_dirs(8)

try:
    import gpu
    from gpu_extras.batch import batch_for_shader
    _HAS_GPU = True
except ImportError:
    _HAS_GPU = False

from . import ops_check, ops_pack, pack_native, uv_utils


SEAM_CONTROL_LAYER_NAME = "better_uv_seam_control"  # 0=Neutral, 1=Protect, 2=Attract


# Tracks repeated Smart Unwrap clicks on the same selection across 12 layout combinations
_UNWRAP_CYCLE_STATE = {
    "signature": None,
    "variant": 0,
    "active_label": "",
}


def reset_unwrap_cycle_state():
    """Reset Smart Unwrap cycling so the next click starts cleanly at 1/12 (Auto Smart)."""
    _UNWRAP_CYCLE_STATE["signature"] = None
    _UNWRAP_CYCLE_STATE["variant"] = 0
    _UNWRAP_CYCLE_STATE["active_label"] = ""


def get_unwrap_cycle_label():
    """Return active Smart Unwrap variant label (e.g. '3/12 - Angle-Based Pelt') or '' when idle."""
    return _UNWRAP_CYCLE_STATE["active_label"] if _UNWRAP_CYCLE_STATE["signature"] is not None else ""


_VARIANTS = (
    (
        "Auto Smart",
        "AUTO",
        +1.0,
        True,
        74.0,
        {"torso_mode": "FRONT_BACK", "split_distal": True, "mid_limb": False, "crown_t": False, "detach_parts": False, "sensitive_parts": False},
    ),
    (
        "Crown Relief",
        "MINIMUM_STRETCH",
        +1.0,
        False,
        0.0,
        {"torso_mode": "FRONT_BACK", "split_distal": True, "mid_limb": False, "crown_t": True, "detach_parts": False, "sensitive_parts": False},
    ),
    (
        "Angle-Based Pelt",
        "ANGLE_BASED",
        +1.0,
        True,
        62.0,
        {"torso_mode": "FRONT_BACK", "split_distal": True, "mid_limb": False, "crown_t": False, "detach_parts": False, "sensitive_parts": False},
    ),
    (
        "Single-Piece Torso",
        "MINIMUM_STRETCH",
        +1.0,
        True,
        74.0,
        {"torso_mode": "BACK_SPINE", "split_distal": True, "mid_limb": False, "crown_t": False, "detach_parts": False, "sensitive_parts": False, "hs_method": "CONFORMAL", "hs_seam_side": -1.0},
    ),
    (
        "Wrap Torso (Angle)",
        "ANGLE_BASED",
        +1.0,
        True,
        68.0,
        {"torso_mode": "BACK_SPINE", "split_distal": True, "mid_limb": False, "crown_t": False, "detach_parts": False, "sensitive_parts": False, "hs_seam_side": -1.0},
    ),
    (
        "Mid-Limb Split",
        "MINIMUM_STRETCH",
        +1.0,
        True,
        56.0,
        {"torso_mode": "FRONT_BACK", "split_distal": True, "mid_limb": True, "crown_t": False, "detach_parts": False, "sensitive_parts": False, "hs_method": "CONFORMAL"},
    ),
    (
        "Whole Limbs",
        "ANGLE_BASED",
        +1.0,
        True,
        48.0,
        {"torso_mode": "FRONT_BACK", "split_distal": False, "mid_limb": False, "crown_t": False, "detach_parts": False, "sensitive_parts": False, "hs_method": "MINIMUM_STRETCH"},
    ),
    (
        "Whole Limbs (Relief)",
        "MINIMUM_STRETCH",
        +1.0,
        True,
        84.0,
        {"torso_mode": "FRONT_BACK", "split_distal": False, "mid_limb": False, "crown_t": True, "detach_parts": False, "sensitive_parts": False, "hs_method": "ANGLE_BASED"},
    ),
    (
        "Anatomical Detail",
        "MINIMUM_STRETCH",
        +1.0,
        True,
        82.0,
        {"torso_mode": "FRONT_BACK", "split_distal": True, "mid_limb": False, "crown_t": False, "detach_parts": True, "sensitive_parts": True, "hs_method": "CONFORMAL"},
    ),
    (
        "Conformal Pelt",
        "CONFORMAL",
        +1.0,
        True,
        54.0,
        {"torso_mode": "FRONT_BACK", "split_distal": True, "mid_limb": False, "crown_t": False, "detach_parts": False, "sensitive_parts": False, "hs_method": "MINIMUM_STRETCH"},
    ),
    (
        "Compact Low-Island",
        "MINIMUM_STRETCH",
        +1.0,
        False,
        0.0,
        {"torso_mode": "BACK_SPINE", "split_distal": False, "mid_limb": False, "crown_t": False, "detach_parts": False, "sensitive_parts": False, "hs_method": "ANGLE_BASED", "hs_seam_side": -1.0},
    ),
    (
        "Split Limbs & Spine",
        "ANGLE_BASED",
        +1.0,
        True,
        42.0,
        {"torso_mode": "BACK_SPINE", "split_distal": True, "mid_limb": True, "crown_t": True, "detach_parts": False, "sensitive_parts": False, "hs_method": "CONFORMAL", "hs_seam_side": -1.0},
    ),
)


def _continuous_world_up_angle_for_island(island_faces, uv_layer, matrix_world):
    """Exact continuous angle (radians) rotating an organic UV island so 3D World +Z points straight up (+V)."""
    if not island_faces:
        return None
    norm_mat = matrix_world.inverted_safe().transposed().to_3x3()
    avg_n = Vector((0.0, 0.0, 0.0))
    for f in island_faces:
        a = uv_utils.face_world_area(f, matrix_world)
        if a > 1e-10:
            nw = norm_mat @ f.normal
            if nw.length > 1e-10:
                avg_n += nw.normalized() * a
    if avg_n.length > 1e-8:
        avg_n = avg_n.normalized()
        ref_3d = Vector((0.0, 0.0, 1.0)) if abs(avg_n.z) < 0.85 else Vector((0.0, 1.0, 0.0))
    else:
        ref_3d = Vector((0.0, 0.0, 1.0))

    up_uv = Vector((0.0, 0.0))
    for f in island_faces:
        lps = list(f.loops)
        if len(lps) < 3:
            continue
        p0 = matrix_world @ lps[0].vert.co
        uv0 = lps[0][uv_layer].uv
        for i in range(1, len(lps) - 1):
            p1 = matrix_world @ lps[i].vert.co
            p2 = matrix_world @ lps[i + 1].vert.co
            e1 = p1 - p0
            e2 = p2 - p0
            n_vec = e1.cross(e2)
            area = n_vec.length * 0.5
            if area < 1e-10:
                continue
            n_hat = n_vec.normalized()
            proj = ref_3d - n_hat * ref_3d.dot(n_hat)
            if proj.length < 1e-5:
                continue
            d11 = e1.dot(e1)
            d12 = e1.dot(e2)
            d22 = e2.dot(e2)
            denom = d11 * d22 - d12 * d12
            if abs(denom) < 1e-10:
                continue
            r1 = proj.dot(e1)
            r2 = proj.dot(e2)
            b1 = (d22 * r1 - d12 * r2) / denom
            b2 = (d11 * r2 - d12 * r1) / denom
            duv1 = lps[i][uv_layer].uv - uv0
            duv2 = lps[i + 1][uv_layer].uv - uv0
            tri_up = duv1 * b1 + duv2 * b2
            if tri_up.length > 1e-7:
                up_uv += tri_up.normalized() * area

    if up_uv.length < 1e-6:
        return None
    ang = (math.pi * 0.5) - math.atan2(up_uv.y, up_uv.x)
    while ang > math.pi:
        ang -= 2.0 * math.pi
    while ang < -math.pi:
        ang += 2.0 * math.pi
    return ang


def _split_loose_shells(target_faces):
    """Split target faces into topologically connected 3D shells."""
    target_set = set(target_faces)
    visited = set()
    shells = []
    for f in target_faces:
        if f in visited:
            continue
        comp = []
        q = deque([f])
        visited.add(f)
        while q:
            cur = q.popleft()
            comp.append(cur)
            for e in cur.edges:
                for nb in e.link_faces:
                    if nb in target_set and nb not in visited:
                        visited.add(nb)
                        q.append(nb)
        shells.append(comp)
    return shells


class _ShellContext:
    """Cached world-space geometry and topology helpers for one 3D shell."""

    def __init__(self, shell_faces, matrix_world, seam_side_sign=1.0, use_ao_seams=False, cut_internal=False, protect_faces=None, attract_faces=None):
        self.faces = sorted(shell_faces, key=lambda f: f.index)
        self.face_set = set(self.faces)
        self.seam_side_sign = seam_side_sign
        self.use_ao_seams = bool(use_ao_seams)
        self.cut_internal = bool(cut_internal)
        self.protect_faces = set(protect_faces) & self.face_set if protect_faces else set()
        self.attract_faces = set(attract_faces) & self.face_set if attract_faces else set()
        self.normal_mat = matrix_world.inverted_safe().transposed().to_3x3()

        self.vert_pos = {}
        self.face_normals = {}
        self.face_areas = {}
        self.face_centers = {}
        self.edges = set()

        for f in self.faces:
            pts = []
            for v in f.verts:
                if v not in self.vert_pos:
                    self.vert_pos[v] = matrix_world @ v.co
                pts.append(self.vert_pos[v])
            n_w = self.normal_mat @ f.normal
            self.face_normals[f] = n_w.normalized() if n_w.length > 1e-10 else Vector((0.0, 0.0, 1.0))
            self.face_areas[f] = uv_utils.face_world_area(f, matrix_world)
            c = Vector((0.0, 0.0, 0.0))
            for p in pts:
                c += p
            self.face_centers[f] = c / max(1, len(pts))
            for e in f.edges:
                self.edges.add(e)

        self.total_area = sum(self.face_areas.values())
        self.manifold = []
        self.dihedral = {}
        self.is_concave = {}

        for e in sorted(self.edges, key=lambda ed: ed.index):
            lfs = sorted((f for f in e.link_faces if f in self.face_set), key=lambda fc: fc.index)
            if len(lfs) == 2:
                f0, f1 = lfs[0], lfs[1]
                self.manifold.append((e, f0, f1))
                self.dihedral[e] = self.face_normals[f0].angle(self.face_normals[f1])
                diff = self.face_centers[f1] - self.face_centers[f0]
                self.is_concave[e] = (diff.dot(self.face_normals[f0]) > 1e-5)

        all_pts = list(self.vert_pos.values())
        xs = [p.x for p in all_pts] if all_pts else [0.0]
        ys = [p.y for p in all_pts] if all_pts else [0.0]
        zs = [p.z for p in all_pts] if all_pts else [0.0]
        self.min_x, self.max_x = min(xs), max(xs)
        self.min_y, self.max_y = min(ys), max(ys)
        self.min_z, self.max_z = min(zs), max(zs)
        self.mid_x = 0.5 * (self.min_x + self.max_x)
        self.span_x = max(self.max_x - self.min_x, 1e-4)
        self.mid_y = 0.5 * (self.min_y + self.max_y)
        self.span_y = max(self.max_y - self.min_y, 1e-4)
        self.mid_z = 0.5 * (self.min_z + self.max_z)
        self.span_z = max(self.max_z - self.min_z, 1e-4)
        self.diag = max(math.sqrt(self.span_x ** 2 + self.span_y ** 2 + self.span_z ** 2), 1e-4)

        self.is_organic = self._detect_is_organic()
        self._bvh = None
        self._bvh_built = False
        self.face_ao = {}
        self.edge_ao = {}
        if self.use_ao_seams and self.manifold:
            self._compute_geometric_ao()

    def _detect_is_organic(self):
        """
        Classify whether this 3D shell is a smooth organic surface (head, character, creature,
        sculpted anatomy) vs hard-surface (architectural panels, boxes, sharp-edged mechanical props).
        """
        if len(self.faces) < 120 or len(self.manifold) < 120:
            return False
        if self.total_area <= 1e-10:
            return False

        # Flat / single-sided panels are never 360-deg organic shells
        avg_n = Vector((0.0, 0.0, 0.0))
        for f in self.faces:
            avg_n += self.face_normals[f] * max(self.face_areas[f], 1e-10)
        if (avg_n.length / self.total_area) >= 0.72:
            return False

        hard_rad = math.radians(58.0)
        total_elen = 0.0
        hard_elen = 0.0
        sharp_flag_cnt = 0
        angs = []
        for e, _, _ in self.manifold:
            elen = (self.vert_pos[e.verts[1]] - self.vert_pos[e.verts[0]]).length
            total_elen += elen
            ang = self.dihedral.get(e, 0.0)
            angs.append(ang)
            if ang >= hard_rad:
                hard_elen += elen
            if not e.smooth:
                sharp_flag_cnt += 1

        if total_elen <= 1e-9 or not angs:
            return False
        hard_frac = hard_elen / total_elen
        # Ignore bulk flat-shaded imports where > 80% of all edges have smooth=False
        user_sharp_frac = 0.0 if sharp_flag_cnt > len(self.manifold) * 0.80 else (sharp_flag_cnt / float(len(self.manifold)))
        angs.sort()
        med_ang = angs[len(angs) // 2]
        return (hard_frac < 0.16) and (user_sharp_frac < 0.08) and (med_ang < math.radians(25.0))

    def _get_or_build_bvh(self, max_faces=60000):
        """Lazily build and cache a world-space C BVHTree for this shell."""
        if self._bvh_built:
            return self._bvh
        self._bvh_built = True
        if (not _HAS_BVH) or len(self.faces) > max_faces or (not hasattr(BVHTree, "FromPolygons")):
            return None
        try:
            v_list = list(self.vert_pos.keys())
            v_idx = {v: i for i, v in enumerate(v_list)}
            w_verts = [self.vert_pos[v] for v in v_list]
            tris = []
            for f in self.faces:
                vs = [v_idx[v] for v in f.verts if v in v_idx]
                if len(vs) >= 3:
                    v0 = vs[0]
                    for k in range(1, len(vs) - 1):
                        tris.append((v0, vs[k], vs[k + 1]))
            if tris:
                self._bvh = BVHTree.FromPolygons(w_verts, tris)
        except Exception:
            self._bvh = None
        return self._bvh

    def _quad_loop_next_edge(self, e_in, v, allow_poles=False):
        """
        Exact topological quad-loop continuation of edge `e_in` through vertex `v` inside this shell:
          - Interior manifold edge (2 shell faces f0, f1): unique shell edge at `v` sharing NEITHER f0 NOR f1
            (100% exact on every regular 4-valence quad vertex — identical to Blender Alt+Click edge loop!).
          - Boundary edge (1 shell face f0): unique other shell boundary edge at `v`.
          - When `allow_poles=True` and `v` is a 5+-valence anatomical pole (e.g. mouth corner or ear root
            junction): picks the best non-adjacent continuation edge that aligns straightest and follows
            the crease/AO ridge cleanly (never zig-zags across an adjacent quad!).
        """
        in_faces = [f for f in e_in.link_faces if f in self.face_set]
        cands = [e for e in v.link_edges if e != e_in and e in self.edges]
        if not cands:
            return None
        if len(in_faces) == 2:
            in_set = {in_faces[0], in_faces[1]}
            opp = [e for e in cands if not any(f in in_set for f in e.link_faces if f in self.face_set)]
            if len(opp) == 1:
                return opp[0]
            if allow_poles and len(opp) >= 2:
                v_prev = e_in.verts[0] if e_in.verts[1] == v else e_in.verts[1]
                pv = self.vert_pos[v]
                din = pv - self.vert_pos[v_prev]
                din_hat = din.normalized() if din.length > 1e-9 else None
                best_e = None
                best_sc = -1e18
                for ce in opp:
                    vn = ce.verts[1] if ce.verts[0] == v else ce.verts[0]
                    dout = self.vert_pos[vn] - pv
                    cos_a = din_hat.dot(dout.normalized()) if (din_hat is not None and dout.length > 1e-9) else 0.0
                    # Reject sharp backward hairpins
                    if cos_a < -0.35:
                        continue
                    sc = cos_a * 1.4 + self.edge_ao.get(ce, 0.0) * 0.9 + min(1.0, self.dihedral.get(ce, 0.0) / 0.8) * 0.7
                    if sc > best_sc:
                        best_sc = sc
                        best_e = ce
                return best_e
            return None
        if len(in_faces) == 1:
            b_cands = [e for e in cands if sum(1 for f in e.link_faces if f in self.face_set) == 1]
            return b_cands[0] if len(b_cands) == 1 else None
        return None

    def _trace_closed_quad_loop(self, start_e, max_steps=260, allow_poles=False):
        """
        Trace the topological quad edge loop containing `start_e`.
        Returns `(loop_edges_list, is_closed_simple_loop)`.
        """
        cur_e = start_e
        cur_v = start_e.verts[1]
        start_v = start_e.verts[0]
        loop = [start_e]
        seen_e = {start_e}
        seen_v = {start_v}

        for _ in range(max_steps):
            if cur_v == start_v:
                if len(loop) >= 4:
                    # Verify clean topological closure back into start_e (or simple vertex closure on pole loops)
                    if allow_poles or self._quad_loop_next_edge(cur_e, start_v, allow_poles=False) == start_e:
                        return loop, True
                return loop, False
            if cur_v in seen_v:
                return loop, False
            seen_v.add(cur_v)
            nxt = self._quad_loop_next_edge(cur_e, cur_v, allow_poles=allow_poles)
            if nxt is None or nxt in seen_e:
                return loop, False
            seen_e.add(nxt)
            loop.append(nxt)
            cur_v = nxt.verts[1] if nxt.verts[0] == cur_v else nxt.verts[0]
            cur_e = nxt
        return loop, False

    def _bounded_loop_split(self, loop_edge_set, f_adj, max_side_faces):
        """
        Fast O(k) Lockstep Dual-Side BFS across a closed edge loop `loop_edge_set`:
          - Expands both sides of the loop 1 face at a time in lockstep.
          - Returns the smaller enclosed face set immediately if it finishes within `max_side_faces`
            (never wastes time flooding the main 85%+ body of the mesh!).
          - Returns None if the loop does not separate the shell or both sides exceed `max_side_faces`.
        """
        f_a = f_b = None
        for e in loop_edge_set:
            lfs = [f for f in e.link_faces if f in self.face_set]
            if len(lfs) == 2:
                f_a, f_b = lfs[0], lfs[1]
                break
        if f_a is None or f_b is None:
            return None

        vis_a = {f_a}
        vis_b = {f_b}
        qa = deque([f_a])
        qb = deque([f_b])

        while qa or qb:
            if qa:
                if len(vis_a) > max_side_faces:
                    qa.clear()
                else:
                    cur = qa.popleft()
                    for nb, e in f_adj[cur]:
                        if e in loop_edge_set:
                            continue
                        if nb in vis_b:
                            return None
                        if nb not in vis_a:
                            vis_a.add(nb)
                            qa.append(nb)
                    if not qa and len(vis_a) <= max_side_faces:
                        return vis_a

            if qb:
                if len(vis_b) > max_side_faces:
                    qb.clear()
                else:
                    cur = qb.popleft()
                    for nb, e in f_adj[cur]:
                        if e in loop_edge_set:
                            continue
                        if nb in vis_a:
                            return None
                        if nb not in vis_b:
                            vis_b.add(nb)
                            qb.append(nb)
                    if not qb and len(vis_b) <= max_side_faces:
                        return vis_b

        return None

    def _snap_region_to_closed_quad_loop(
        self,
        rough_comp,
        f_adj,
        face_enc=None,
        mode="CAVITY",
        exclude_faces=None,
        min_area_frac=0.002,
        max_area_frac=0.30,
    ):
        """
        Stage 1 Loop Snapper: snap a rough face region `rough_comp` strictly onto a SINGLE
        clean closed topological quad edge loop (pure 4-valence first, then pole-aware).
        Returns `(snapped_face_set, exact_loop_edge_set)` or `(None, None)`.
        """
        if not rough_comp:
            return None, None
        excl = exclude_faces or set()

        band_faces = set()
        for f in rough_comp:
            for nb, _ in f_adj[f]:
                if nb not in rough_comp:
                    band_faces.add(f)
                    band_faces.add(nb)
        if not band_faces:
            return None, None
        ring2 = set(band_faces)
        for f in list(band_faces):
            for nb, _ in f_adj[f]:
                ring2.add(nb)

        seed_edges = sorted(
            {
                e for f in ring2 for e in f.edges
                if e in self.edges and len([nf for nf in e.link_faces if nf in self.face_set]) == 2
            },
            key=lambda e: e.index,
        )

        max_side_f = max(len(rough_comp) * 3, int(len(self.faces) * (max_area_frac + 0.08)))
        best_score = -1e18
        best_res = (None, None)

        cand_loops = []
        seen_loop_sigs = set()
        for allow_p in (False, True):
            traced_edges = set()
            for e0 in seed_edges:
                if e0 in traced_edges:
                    continue
                loop_list, is_closed = self._trace_closed_quad_loop(e0, max_steps=260, allow_poles=allow_p)
                if not allow_p:
                    traced_edges.update(loop_list)
                else:
                    traced_edges.add(e0)
                if not is_closed or len(loop_list) < 4:
                    continue
                sig = frozenset(loop_list)
                if sig not in seen_loop_sigs:
                    seen_loop_sigs.add(sig)
                    cand_loops.append((loop_list, allow_p))

        for loop_list, used_pole in cand_loops:
            loop_set = set(loop_list)
            if self.protect_faces and any(
                any(f in self.protect_faces for f in e.link_faces) for e in loop_set
            ):
                continue

            reg_l = self._bounded_loop_split(loop_set, f_adj, max_side_f)
            if reg_l is None or len(reg_l) < 4:
                continue
            if (reg_l & self.protect_faces) or (reg_l & excl):
                continue

            inter = len(reg_l & rough_comp)
            if inter == 0:
                continue
            union_sz = len(reg_l | rough_comp)
            iou = inter / float(max(1, union_sz))
            recall = inter / float(max(1, len(rough_comp)))
            prec = inter / float(max(1, len(reg_l)))

            if mode == "CAVITY":
                if iou < 0.28 and not (recall >= 0.72 and prec >= 0.42):
                    continue
            else:
                if iou < 0.32 and not (recall >= 0.65 and prec >= 0.30):
                    continue

            reg_a = sum(self.face_areas[f] for f in reg_l)
            area_frac = reg_a / max(self.total_area, 1e-10)
            if not (min_area_frac <= area_frac <= max_area_frac):
                continue

            perim = sum((self.vert_pos[e.verts[1]] - self.vert_pos[e.verts[0]]).length for e in loop_set)
            constriction = (4.0 * math.pi * reg_a) / max(perim * perim, 1e-10)
            mean_dih = sum(self.dihedral.get(e, 0.0) for e in loop_set) / float(len(loop_set))
            mean_ao = sum(self.edge_ao.get(e, 0.0) for e in loop_set) / float(len(loop_set))

            if mode == "CAVITY" and face_enc is not None:
                in_vals = []
                out_vals = []
                for e in loop_set:
                    for nf in e.link_faces:
                        if nf in reg_l:
                            in_vals.append(face_enc.get(nf, 0.0))
                        elif nf in self.face_set:
                            out_vals.append(face_enc.get(nf, 0.0))
                if not in_vals or not out_vals:
                    continue
                in_enc = sum(in_vals) / len(in_vals)
                out_enc = sum(out_vals) / len(out_vals)
                mean_reg_enc = sum(face_enc.get(f, 0.0) for f in reg_l) / len(reg_l)
                if mean_reg_enc < 0.36:
                    continue
                contrast = in_enc - out_enc
                score = (
                    iou * 1.40
                    + contrast * 2.40
                    + min(1.0, mean_dih / 0.65) * 0.55
                    + min(3.0, constriction) * 0.18
                )
            else:
                score = iou * 2.20 + mean_ao * 0.95 + min(3.0, constriction) * 0.25 + min(1.0, mean_dih / 0.65) * 0.35

            if not used_pole:
                score += 0.22
            if score > best_score:
                best_score = score
                best_res = (reg_l, loop_set)

        return best_res

    def _find_clean_collar_cycle(
        self,
        rough_comp,
        f_adj,
        face_enc=None,
        mode="PROTRUSION",
        exclude_faces=None,
        min_area_frac=0.002,
        max_area_frac=0.30,
    ):
        """
        Stage 2 Loop Snapper (Slit-Annulus Quad-Loop-Locked Shortest Cycle):
        When an anatomical part (e.g. a real human ear on a character head) crosses 2-6 irregular
        5-valence poles so no single greedy trace closes on itself, this finds the globally optimal,
        silky-smooth, ZERO-zig-zag closed edge loop wrapping 360° around `rough_comp`'s root collar:
          - Works strictly inside the 2-ring collar band around `rough_comp`'s rough border.
          - Locks onto `_quad_loop_next_edge` at every regular 4-valence vertex (0.28x cost discount!)
            and heavily penalizes stair-step turns (+2.6x turn penalty).
          - Uses a radial slit in the collar plane so Dijkstra MUST wrap 360° around the part!
        """
        if not rough_comp or len(rough_comp) < 4:
            return None, None
        excl = exclude_faces or set()

        rough_border = set()
        band_faces = set()
        for f in rough_comp:
            for nb, e in f_adj[f]:
                if nb not in rough_comp:
                    rough_border.add(e)
                    band_faces.add(f)
                    band_faces.add(nb)
        if len(rough_border) < 4:
            return None, None

        # Expand 2 more rings outward/inward to build a 3-ring collar annulus (catches true anatomical ear root!)
        ring_band = set(band_faces)
        frontier_b = set(band_faces)
        for _ in range(2):
            nxt_b = set()
            for f in frontier_b:
                for nb, _ in f_adj[f]:
                    if nb not in ring_band and nb not in self.protect_faces and nb not in excl:
                        ring_band.add(nb)
                        nxt_b.add(nb)
            frontier_b = nxt_b

        band_edges = sorted(
            {
                e for f in ring_band for e in f.edges
                if e in self.edges
                and len([nf for nf in e.link_faces if nf in self.face_set]) == 2
                and not any((nf in self.protect_faces or nf in excl) for nf in e.link_faces if nf in self.face_set)
            },
            key=lambda e: e.index,
        )
        if len(band_edges) < 4:
            return None, None

        # Build local 2D collar plane around rough_border centroid with normal along outward axis
        b_verts = {v for e in rough_border for v in e.verts}
        c_col = Vector((0.0, 0.0, 0.0))
        for v in b_verts:
            c_col += self.vert_pos[v]
        c_col *= (1.0 / max(1, len(b_verts)))

        reg_a_rough = sum(max(self.face_areas[f], 1e-10) for f in rough_comp)
        c_reg = Vector((0.0, 0.0, 0.0))
        for f in rough_comp:
            c_reg += self.face_centers[f] * max(self.face_areas[f], 1e-10)
        c_reg *= (1.0 / max(reg_a_rough, 1e-10))

        axis_v = c_reg - c_col
        if axis_v.length < 1e-6:
            axis_v = Vector((0.0, 0.0, 0.0))
            for f in rough_comp:
                axis_v += self.face_normals[f] * max(self.face_areas[f], 1e-10)
        if axis_v.length < 1e-6:
            return None, None
        n_ax = axis_v.normalized()
        up_ref = Vector((0.0, 0.0, 1.0)) if abs(n_ax.z) < 0.9 else Vector((0.0, 1.0, 0.0))
        u_ax = up_ref.cross(n_ax).normalized()
        v_ax = n_ax.cross(u_ax).normalized()

        vert_ang = {}
        for e in band_edges:
            for v in e.verts:
                if v not in vert_ang:
                    d = self.vert_pos[v] - c_col
                    vert_ang[v] = math.atan2(d.dot(v_ax), d.dot(u_ax))

        # Precompute per-edge base cost (favor high-AO, concave crease, enclosure contrast, and rough border proximity)
        edge_cost = {}
        edge_dir = {}
        for e in band_edges:
            p0, p1 = self.vert_pos[e.verts[0]], self.vert_pos[e.verts[1]]
            dv = p1 - p0
            elen = max(dv.length, 1e-6)
            edge_dir[e] = dv / elen
            ao = self.edge_ao.get(e, 0.0)
            dih = min(1.0, self.dihedral.get(e, 0.0) / 0.85)
            conc_b = 0.72 if self.is_concave.get(e, False) else 1.0
            border_b = 0.75 if e in rough_border else 1.15
            contrast_b = 1.0
            if mode == "CAVITY" and face_enc is not None:
                lfs = [nf for nf in e.link_faces if nf in self.face_set]
                if len(lfs) == 2:
                    contrast_b = max(0.35, 1.0 - abs(face_enc.get(lfs[0], 0.0) - face_enc.get(lfs[1], 0.0)) * 1.1)
            edge_cost[e] = max(1e-5, elen * border_b * conc_b * contrast_b * max(0.35, 1.0 - 0.50 * ao - 0.25 * dih))

        # Pick up to 6 diverse, tangential rough-border edges spread around the 360° collar (100% deterministic!)
        band_edge_set = set(band_edges)
        rb_scored = []
        for e in sorted(rough_border, key=lambda ed: ed.index):
            if e not in band_edge_set:
                continue
            a_u = vert_ang[e.verts[0]]
            a_v = vert_ang[e.verts[1]]
            da_abs = abs((a_v - a_u + math.pi) % (2.0 * math.pi) - math.pi)
            if da_abs < 0.02:
                continue
            mid_ang = math.atan2(
                math.sin(a_u) + math.sin(a_v),
                math.cos(a_u) + math.cos(a_v),
            )
            sc_s = (
                min(0.6, da_abs) * 2.5
                + self.edge_ao.get(e, 0.0) * 1.2
                + min(1.0, self.dihedral.get(e, 0.0) / 0.8) * 0.7
            )
            rb_scored.append((sc_s, -e.index, mid_ang, e))
        rb_scored.sort(reverse=True)

        seed_cands = []
        used_angs = []
        for _, _, ang_m, e in rb_scored:
            if all(abs((ang_m - ua + math.pi) % (2.0 * math.pi) - math.pi) >= 0.75 for ua in used_angs):
                seed_cands.append(e)
                used_angs.append(ang_m)
                if len(seed_cands) >= 6:
                    break
        if len(seed_cands) < 4:
            for _, _, _, e in rb_scored:
                if e not in seed_cands:
                    seed_cands.append(e)
                    if len(seed_cands) >= 4:
                        break

        max_side_f = max(len(rough_comp) * 3, int(len(self.faces) * (max_area_frac + 0.08)))
        best_res = (None, None)
        best_score = -1e18

        for e_seed in seed_cands:
            u0, v0 = e_seed.verts[0], e_seed.verts[1]
            a_u = vert_ang[u0]
            a_v = vert_ang[v0]
            da = (a_v - a_u + math.pi) % (2.0 * math.pi) - math.pi
            if da < 0.0:
                u0, v0 = v0, u0
                a_u, a_v = a_v, a_u
                da = -da
            if abs(da) < 1e-4:
                continue
            theta_slit = (a_u + 0.5 * da + math.pi) % (2.0 * math.pi) - math.pi

            # Shift all angles into [0, 2*pi) starting at theta_slit:
            # any edge whose endpoints straddle the 0 / 2*pi seam is a slit-crossing edge and blocked!
            def shifted_ang(v):
                return (vert_ang[v] - theta_slit) % (2.0 * math.pi)

            adj = defaultdict(list)
            for e in band_edges:
                if e == e_seed:
                    continue
                va, vb = e.verts[0], e.verts[1]
                sa = shifted_ang(va)
                sb = shifted_ang(vb)
                if abs(sa - sb) > math.pi:
                    # Crosses the radial slit ray -> block so path MUST go 360° around!
                    continue
                c = edge_cost[e]
                dh = edge_dir[e]
                adj[va].append((vb, e, c, dh))
                adj[vb].append((va, e, c, -dh))

            # Quad-Loop-Locked Dijkstra from v0 (just past slit) all the way around to u0 (just before slit)
            start_dir = edge_dir[e_seed] if e_seed.verts[0] == u0 else (-edge_dir[e_seed])
            dist = {(v0, e_seed): 0.0}
            prev = {}
            pq = [(0.0, 0, v0, e_seed, start_dir)]
            tie = 0
            end_st = None

            while pq:
                d, _, u, in_e, in_d = heapq.heappop(pq)
                st = (u, in_e)
                if d > dist.get(st, float("inf")):
                    continue
                if u == u0:
                    end_st = st
                    break
                loop_cont = self._quad_loop_next_edge(in_e, u, allow_poles=False)
                pole_cont = None if loop_cont is not None else self._quad_loop_next_edge(in_e, u, allow_poles=True)
                for nv, e_out, w, dh in adj.get(u, ()):
                    if e_out == in_e:
                        continue
                    cos_a = max(-1.0, min(1.0, in_d.dot(dh)))
                    if cos_a < -0.55:
                        continue
                    if e_out == loop_cont:
                        # Exact 4-valence quad loop continuation -> huge reward (ZERO zig-zag!)
                        step_c = w * 0.28
                    elif e_out == pole_cont:
                        # Clean straightest continuation through a 5-pole
                        step_c = w * 0.55
                    else:
                        # Turning off a quad loop -> strong corner penalty prevents sawtooth!
                        step_c = w * (1.25 + 2.60 * (1.0 - cos_a))
                    nd = d + step_c
                    nst = (nv, e_out)
                    if nd < dist.get(nst, float("inf")):
                        dist[nst] = nd
                        prev[nst] = (st, e_out)
                        tie += 1
                        heapq.heappush(pq, (nd, tie, nv, e_out, dh))

            if end_st is None:
                continue
            loop_edges = {e_seed}
            cur = end_st
            while cur in prev:
                p_st, e_step = prev[cur]
                loop_edges.add(e_step)
                cur = p_st
            if len(loop_edges) < 4:
                continue

            reg_l = self._bounded_loop_split(loop_edges, f_adj, max_side_f)
            if reg_l is None or len(reg_l) < 4:
                continue
            if (reg_l & self.protect_faces) or (reg_l & excl):
                continue
            # Extract exact simple boundary separating `reg_l` from the rest of the shell;
            # if 1-quad corner pinch creates a deg!=2 vertex, smooth 1-2 passes to heal it cleanly!
            exact_border = {e for f in reg_l for nb, e in f_adj[f] if nb not in reg_l}
            b_deg = defaultdict(int)
            for be in exact_border:
                b_deg[be.verts[0]] += 1
                b_deg[be.verts[1]] += 1
            if any(d != 2 for d in b_deg.values()):
                reg_clean = self._smooth_face_region_boundary(reg_l, self.face_set - excl - self.protect_faces, passes=2)
                if len(reg_clean) >= 4 and not (reg_clean & self.protect_faces) and not (reg_clean & excl):
                    reg_l = reg_clean
                    exact_border = {e for f in reg_l for nb, e in f_adj[f] if nb not in reg_l}
                    b_deg = defaultdict(int)
                    for be in exact_border:
                        b_deg[be.verts[0]] += 1
                        b_deg[be.verts[1]] += 1
            if len(exact_border) < 4 or any(d != 2 for d in b_deg.values()):
                continue
            inter = len(reg_l & rough_comp)
            iou = inter / float(max(1, len(reg_l | rough_comp)))
            recall = inter / float(max(1, len(rough_comp)))
            prec = inter / float(max(1, len(reg_l)))
            if iou < 0.30 and not (recall >= 0.65 and prec >= 0.30):
                continue
            reg_a = sum(self.face_areas[f] for f in reg_l)
            area_frac = reg_a / max(self.total_area, 1e-10)
            if not (min_area_frac <= area_frac <= max_area_frac):
                continue
            mean_ao = sum(self.edge_ao.get(e, 0.0) for e in exact_border) / float(len(exact_border))
            sc = iou * 2.0 + mean_ao * 1.0 - (len(exact_border) / float(max(1, len(rough_border)))) * 0.25
            if sc > best_score:
                best_score = sc
                best_res = (reg_l, exact_border)

        return best_res

    def _snap_region_to_clean_edge_loop(
        self,
        rough_comp,
        f_adj,
        face_enc=None,
        mode="PROTRUSION",
        exclude_faces=None,
        min_area_frac=0.002,
        max_area_frac=0.30,
    ):
        """
        Unified 2-Stage Clean Edge Loop Snapper:
          1. Exact closed topological quad loop (`allow_poles=False` -> `allow_poles=True`).
          2. Slit-annulus Quad-Loop-Locked cyclic collar loop (handles 3+ irregular poles with ZERO zig-zags!).
        """
        reg, lp = self._snap_region_to_closed_quad_loop(
            rough_comp,
            f_adj,
            face_enc=face_enc,
            mode=mode,
            exclude_faces=exclude_faces,
            min_area_frac=min_area_frac,
            max_area_frac=max_area_frac,
        )
        if reg is not None and lp is not None:
            return reg, lp
        reg, lp = self._find_clean_collar_cycle(
            rough_comp,
            f_adj,
            face_enc=face_enc,
            mode=mode,
            exclude_faces=exclude_faces,
            min_area_frac=min_area_frac,
            max_area_frac=max_area_frac,
        )
        if reg is not None and lp is not None:
            return reg, lp
        # Stage 3 fallback for sculpted / irregular-topology ears & mirrored counterparts:
        # smooth rough_comp into a single connected region with a verified simple Jordan border (`all deg == 2`).
        if mode in ("PROTRUSION", "MIRROR"):
            excl = exclude_faces or set()
            allowed = self.face_set - excl - self.protect_faces
            sm = self._smooth_face_region_boundary(rough_comp & allowed, allowed, passes=3)
            if len(sm) >= 6:
                # Keep largest connected component
                vis = set()
                best_c = set()
                for f0 in sorted(sm, key=lambda fc: fc.index):
                    if f0 in vis:
                        continue
                    c = set()
                    q = deque([f0])
                    vis.add(f0)
                    while q:
                        cur = q.popleft()
                        c.add(cur)
                        for nb, _ in f_adj[cur]:
                            if nb in sm and nb not in vis:
                                vis.add(nb)
                                q.append(nb)
                    if len(c) > len(best_c):
                        best_c = c
                if len(best_c) >= 6:
                    best_c = self._fill_region_interior_holes(best_c, f_adj, exclude_faces=excl)
                    if not (best_c & excl) and not (best_c & self.protect_faces):
                        reg_a = sum(self.face_areas[f] for f in best_c)
                        af = reg_a / max(self.total_area, 1e-10)
                        if min_area_frac <= af <= max_area_frac:
                            eb = {e for f in best_c for nb, e in f_adj[f] if nb not in best_c}
                            b_deg = defaultdict(int)
                            for be in eb:
                                b_deg[be.verts[0]] += 1
                                b_deg[be.verts[1]] += 1
                            if len(eb) >= 4 and all(d == 2 for d in b_deg.values()):
                                return best_c, eb
        return None, None

    def _compute_wide_enclosure(self, f_adj, target_faces=None):
        """
        Compute wide-range BVH hemisphere enclosure per face (`max_dist = 0.55 * diag`)
        with 1 smoothing pass so deep cavities (inner mouth bag, deep eye sockets, nostrils)
        are cleanly distinguished from exposed exterior skin.
        When `target_faces` is provided (e.g. `head_faces` on a full character), raycasts
        ONLY `target_faces` + their 1-ring boundary for a ~10x speedup!
        """
        if target_faces is not None:
            eval_set = set(target_faces)
            for f in list(eval_set):
                for nb, _ in f_adj.get(f, ()):
                    eval_set.add(nb)
            eval_faces = list(eval_set)
        else:
            eval_faces = self.faces

        raw_enc = {}
        bvh = self._get_or_build_bvh(max_faces=60000)
        if bvh is not None:
            dirs = _HEMI_DIRS_14 if len(eval_faces) <= 10000 else _HEMI_DIRS_8
            inv_n_dirs = 1.0 / float(len(dirs))
            max_dist = max(0.03, self.diag * 0.55)
            eps_off = max(1e-5, self.diag * 0.0012)
            up_z = Vector((0.0, 0.0, 1.0))
            up_y = Vector((0.0, 1.0, 0.0))
            for f in eval_faces:
                n = self.face_normals[f]
                ref = up_z if abs(n.z) < 0.9 else up_y
                t1 = ref.cross(n)
                t1 = Vector((1.0, 0.0, 0.0)) if t1.length < 1e-8 else t1.normalized()
                t2 = n.cross(t1).normalized()
                orig = self.face_centers[f] + n * eps_off
                occ_sum = 0.0
                for dx, dy, dz in dirs:
                    rdir = t1 * dx + t2 * dy + n * dz
                    hit_loc, _, _, hit_d = bvh.ray_cast(orig, rdir, max_dist)
                    if hit_loc is not None and hit_d is not None:
                        occ_sum += 1.0 - min(1.0, hit_d / max_dist) * 0.25
                raw_enc[f] = max(0.0, min(1.0, occ_sum * inv_n_dirs))
        else:
            for f in eval_faces:
                c = self.face_centers[f]
                n = self.face_normals[f]
                dx_in = min(c.x - self.min_x, self.max_x - c.x) / max(self.span_x, 1e-4)
                dy_in = min(c.y - self.min_y, self.max_y - c.y) / max(self.span_y, 1e-4)
                dz_in = min(c.z - self.min_z, self.max_z - c.z) / max(self.span_z, 1e-4)
                depth_score = min(1.0, min(dx_in, dy_in, dz_in) * 4.0)
                to_center = Vector((self.mid_x - c.x, self.mid_y - c.y, self.mid_z - c.z))
                inward = max(0.0, n.dot(to_center.normalized())) if to_center.length > 1e-7 else 0.0
                raw_enc[f] = 0.55 * depth_score + 0.45 * inward

        face_enc = {}
        for f in eval_faces:
            nbs = f_adj.get(f)
            if not nbs:
                face_enc[f] = raw_enc.get(f, 0.0)
            else:
                face_enc[f] = 0.72 * raw_enc.get(f, 0.0) + 0.28 * (
                    sum(raw_enc.get(nb, 0.0) for nb, _ in nbs) / len(nbs)
                )
        return face_enc, (bvh is not None)

    def _compute_local_thickness(self, f_adj, target_faces=None):
        """
        Shape Diameter Function (SDF) / Local Inward Thickness via cached BVHTree:
          - Shoots 5 rays inward inside a tight 20° cone around `-face_normal`.
          - On main body/skull/cheeks/neck: distance is large (`>= 0.30 * diag` or `1.0`).
          - On protruding anatomical flaps & appendages (Ears, horns, fingers, spikes, fins):
            distance is tiny (`0.015 .. 0.14 * diag`), cleanly isolating the entire part!
        """
        bvh = self._get_or_build_bvh(max_faces=60000)
        if bvh is None:
            return None
        if target_faces is not None:
            eval_set = set(target_faces)
            for f in list(eval_set):
                for nb, _ in f_adj.get(f, ()):
                    eval_set.add(nb)
            eval_faces = list(eval_set)
        else:
            eval_faces = self.faces

        cone_dirs = (
            (0.0, 0.0, 1.0),
            (0.34, 0.0, 0.94),
            (-0.34, 0.0, 0.94),
            (0.0, 0.34, 0.94),
            (0.0, -0.34, 0.94),
        )
        max_dist = max(0.02, self.diag * 0.38)
        eps_off = max(1e-5, self.diag * 0.0005)
        inv_diag = 1.0 / max(self.diag, 1e-6)
        up_z = Vector((0.0, 0.0, 1.0))
        up_y = Vector((0.0, 1.0, 0.0))

        raw_t = {}
        for f in eval_faces:
            n_in = -self.face_normals[f]
            ref = up_z if abs(n_in.z) < 0.9 else up_y
            t1 = ref.cross(n_in)
            t1 = Vector((1.0, 0.0, 0.0)) if t1.length < 1e-8 else t1.normalized()
            t2 = n_in.cross(t1).normalized()
            orig = self.face_centers[f] + n_in * eps_off
            hits = []
            for dx, dy, dz in cone_dirs:
                rdir = t1 * dx + t2 * dy + n_in * dz
                hit_loc, _, _, hit_d = bvh.ray_cast(orig, rdir, max_dist)
                if hit_loc is not None and hit_d is not None and hit_d > eps_off * 1.5:
                    hits.append(hit_d * inv_diag)
            if len(hits) >= 2:
                hits.sort()
                raw_t[f] = hits[len(hits) // 2]
            elif len(hits) == 1 and hits[0] <= 0.09:
                raw_t[f] = hits[0]
            else:
                raw_t[f] = 1.0

        # 1-ring smoothing so thin flaps (ears) form solid, hole-free regions
        face_t = {}
        for f in eval_faces:
            nbs = f_adj.get(f)
            if not nbs:
                face_t[f] = raw_t.get(f, 1.0)
            else:
                face_t[f] = 0.65 * raw_t.get(f, 1.0) + 0.35 * (
                    sum(raw_t.get(nb, 1.0) for nb, _ in nbs) / len(nbs)
                )
        return face_t

    def _fill_region_interior_holes(self, comp, f_adj, exclude_faces=None):
        """
        Absorb any small interior pockets completely surrounded by `comp` (e.g. the central
        concha bowl of a human ear whose inward normal points into the skull!).
        """
        excl = exclude_faces or set()
        reg = set(comp)
        max_hole = max(12, int(len(reg) * 1.4))
        outside_seeds = set()
        for f in reg:
            for nb, _ in f_adj[f]:
                if nb not in reg and nb not in excl and nb not in self.protect_faces:
                    outside_seeds.add(nb)

        visited_out = set()
        for s0 in outside_seeds:
            if s0 in visited_out:
                continue
            hole = set()
            q = deque([s0])
            visited_out.add(s0)
            escaped = False
            while q:
                cur = q.popleft()
                hole.add(cur)
                if len(hole) > max_hole:
                    escaped = True
                    break
                for nb, _ in f_adj[cur]:
                    if nb in reg:
                        continue
                    if nb in excl or nb in self.protect_faces:
                        escaped = True
                        break
                    if nb not in visited_out:
                        visited_out.add(nb)
                        q.append(nb)
                if escaped:
                    break
            if not escaped and hole:
                reg.update(hole)
        return reg

    def _find_internal_cavities(self, is_x_sym=False, plane_x=0.0, sensitive=False, allowed_faces=None):
        """
        Detect genuine enclosed internal cavities & recessed pockets (inner mouth bag, deep eye
        sockets, nostrils, ear canals, interior compartments) strictly along clean closed edge loops.
        Enforces true pocket constriction + high enclosure so exterior body crevices (gluteal cleft,
        crotch, inner thighs, armpits, finger/toe webbing) NEVER get carved into random tiny scraps!
        Returns `(cavity_cut_edges, claimed_faces, part_count)`.
        """
        if not self.cut_internal or len(self.faces) < 20 or not self.manifold:
            return set(), set(), 0

        f_adj = defaultdict(list)
        for e, f0, f1 in self.manifold:
            f_adj[f0].append((f1, e))
            f_adj[f1].append((f0, e))

        allowed_set = set(allowed_faces) if allowed_faces is not None else None
        face_enc, used_bvh = self._compute_wide_enclosure(f_adj, target_faces=allowed_set)
        seed_thr = (0.48 if sensitive else 0.64) if used_bvh else (0.58 if sensitive else 0.70)
        cand_faces = {
            f for f in self.faces
            if face_enc.get(f, 0.0) >= seed_thr
            and f not in self.protect_faces
            and (allowed_set is None or f in allowed_set)
        }
        if not cand_faces:
            return set(), set(), 0

        min_mean_enc = (0.54 if sensitive else 0.66) if used_bvh else (0.60 if sensitive else 0.72)
        min_constriction = 0.95 if sensitive else 1.18

        visited = set()
        cavity_regions = []
        cavity_loops = []
        claimed = set()

        for f0 in cand_faces:
            if f0 in visited:
                continue
            comp = set()
            q = deque([f0])
            visited.add(f0)
            while q:
                cur = q.popleft()
                comp.add(cur)
                for nb, _ in f_adj[cur]:
                    if nb in cand_faces and nb not in visited:
                        visited.add(nb)
                        q.append(nb)

            if len(comp) < 4:
                continue

            # Snap strictly onto a SINGLE clean closed edge loop (Stage 1 exact quad loop -> Stage 2 collar cycle!)
            snapped_reg, snapped_loop = self._snap_region_to_clean_edge_loop(
                comp, f_adj, face_enc=face_enc, mode="CAVITY", exclude_faces=claimed
            )

            if snapped_reg is not None and snapped_loop is not None:
                reg = snapped_reg
                loop_e = snapped_loop
            elif (not self.is_organic) or sensitive:
                comp_s = self._smooth_face_region_boundary(comp, self.face_set, passes=3)
                if len(comp_s) < 4 or (comp_s & self.protect_faces) or (comp_s & claimed):
                    continue
                loop_e = {e for f in comp_s for nb, e in f_adj[f] if nb not in comp_s}
                if not loop_e:
                    continue
                reg = comp_s
            else:
                # On organic characters in standard mode, NEVER carve raw jagged fallback scraps!
                continue

            if allowed_set is not None and (len(reg & allowed_set) / float(max(1, len(reg)))) < 0.75:
                continue

            reg_a = sum(self.face_areas[f] for f in reg)
            if not (0.002 <= (reg_a / max(self.total_area, 1e-10)) <= 0.25):
                continue

            # True Pocket Guard: genuine internal pockets (mouth bag, eye socket, nostril) have
            # high average enclosure AND constriction >= min_constriction (rejects flat exterior crevices!)
            mean_enc = sum(face_enc.get(f, 0.0) for f in reg) / float(len(reg))
            perim = sum((self.vert_pos[e.verts[1]] - self.vert_pos[e.verts[0]]).length for e in loop_e)
            constriction = (4.0 * math.pi * reg_a) / max(perim * perim, 1e-10)
            if mean_enc < min_mean_enc or constriction < min_constriction:
                continue

            # Nested 3D silhouette guard: measure against `allowed_set` (e.g. Head bounds, NOT outstretched arms!)
            c_pts = [self.vert_pos[v] for f in reg for v in f.verts if v in self.vert_pos]
            if not c_pts:
                continue
            if allowed_set is not None:
                a_pts = [self.vert_pos[v] for f in allowed_set for v in f.verts if v in self.vert_pos]
                r_min_x = min(p.x for p in a_pts) if a_pts else self.min_x
                r_max_x = max(p.x for p in a_pts) if a_pts else self.max_x
                r_min_z = min(p.z for p in a_pts) if a_pts else self.min_z
                r_max_z = max(p.z for p in a_pts) if a_pts else self.max_z
            else:
                r_min_x, r_max_x = self.min_x, self.max_x
                r_min_z, r_max_z = self.min_z, self.max_z
            r_span_x = max(r_max_x - r_min_x, 1e-4)
            r_span_z = max(r_max_z - r_min_z, 1e-4)
            bx0 = min(p.x for p in c_pts)
            bx1 = max(p.x for p in c_pts)
            bz0 = min(p.z for p in c_pts)
            bz1 = max(p.z for p in c_pts)
            if (
                bx0 <= r_min_x + r_span_x * 0.06
                or bx1 >= r_max_x - r_span_x * 0.06
                or bz0 <= r_min_z + r_span_z * 0.03
                or bz1 >= r_max_z - r_span_z * 0.06
            ):
                continue
            # On head-scoped cavity search, reject extreme lateral creases (behind ears): mouth/eyes/nostrils are central!
            if allowed_set is not None:
                reg_cx = sum(self.face_centers[f].x for f in reg) / float(len(reg))
                if abs(reg_cx - plane_x) > r_span_x * 0.34:
                    continue

            cavity_regions.append(reg)
            cavity_loops.append(loop_e)
            claimed.update(reg)

        # Mirror off-center symmetric cavities (e.g. Left/Right eye sockets or nostrils) & snap mirrored loop cleanly!
        if is_x_sym and cavity_regions:
            for reg in list(cavity_regions):
                cx = sum(self.face_centers[f].x for f in reg) / len(reg)
                if abs(cx - plane_x) <= self.span_x * 0.10:
                    continue
                mreg = self._mirror_face_region_x(reg, plane_x)
                if len(mreg) < max(4, int(len(reg) * 0.60)):
                    continue
                if (len(mreg & claimed) / float(max(1, len(mreg)))) >= 0.50:
                    continue
                s_reg, s_loop = self._snap_region_to_clean_edge_loop(
                    mreg, f_adj, face_enc=face_enc, mode="MIRROR", exclude_faces=claimed
                )
                if s_reg is not None and s_loop is not None:
                    cavity_regions.append(s_reg)
                    cavity_loops.append(s_loop)
                    claimed.update(s_reg)

        if not cavity_loops:
            return set(), set(), 0

        cavity_cuts = set()
        for lp in cavity_loops:
            cavity_cuts.update(lp)
        return cavity_cuts, claimed, len(cavity_regions)

    def _find_protruding_part_loops(self, is_x_sym, plane_x, back_y_sign, exclude_faces=None, sensitive=False):
        """
        Hybrid SDF-Thickness + Pole-Aware Closed Edge-Loop Part Splitter (`Split Parts`):
          1. Local Thickness (Shape Diameter Function via BVH `-normal` cone rays) isolates thin
             protruding anatomical parts (Left & Right Ears even with smooth cheek transitions and
             5-valence poles!, horns, spikes, tails, fins, appendages) and fills interior concha holes.
          2. Pole-Aware Closed Quad Loop Scanner (`allow_poles=False` & `allow_poles=True`) catches
             thicker protruding parts (chunky ears, limbs, handles) along their anatomical root collar.
          3. EVERY detected part is snapped strictly onto a SINGLE razor-clean closed edge loop
             (Stage 1 exact quad loop -> Stage 2 slit-annulus quad-loop-locked collar cycle) with
             ZERO zig-zags, mirrored symmetrically across X, while protecting the front midline nose
             and major open neck rim!
        Returns `(part_cut_edges, claimed_faces, part_count)`.
        """
        if len(self.faces) < 40 or not self.manifold:
            return set(), set(), 0

        f_adj = defaultdict(list)
        for e, f0, f1 in self.manifold:
            f_adj[f0].append((f1, e))
            f_adj[f1].append((f0, e))

        excl = set(exclude_faces) if exclude_faces else set()

        # Identify major open boundary rims (e.g. open bottom of neck) so we never cut the neck rim
        _, _, _, open_loops, _, _ = self.analyze_chart(self.faces, set())
        major_open_verts = set()
        for olp in open_loops:
            if len(olp) < 6:
                continue
            op_perim = sum(
                (self.vert_pos[olp[(k + 1) % len(olp)]] - self.vert_pos[olp[k]]).length
                for k in range(len(olp))
            )
            if op_perim >= self.diag * 0.25:
                major_open_verts.update(olp)

        candidates = []  # (score, reg_faces, loop_edge_set)

        def _validate_and_add_candidate(reg, loop_set, bonus=1.0, min_const=1.18, min_hr=0.40):
            if reg is None or loop_set is None or len(reg) < 10:
                return
            if (reg & self.protect_faces) or (reg & excl):
                return
            if major_open_verts and any(v in major_open_verts for f in reg for v in f.verts):
                return
            reg_a = sum(self.face_areas[f] for f in reg)
            area_frac = reg_a / max(self.total_area, 1e-10)
            if not (0.0012 <= area_frac <= 0.18):
                return
            perim = sum((self.vert_pos[e.verts[1]] - self.vert_pos[e.verts[0]]).length for e in loop_set)
            if perim <= 1e-6 or perim > self.diag * 1.45:
                return
            constriction = (4.0 * math.pi * reg_a) / max(perim * perim, 1e-10)
            if constriction < min_const:
                return

            loop_verts = {v for e in loop_set for v in e.verts}
            c_loop = Vector((0.0, 0.0, 0.0))
            for v in loop_verts:
                c_loop += self.vert_pos[v]
            c_loop *= (1.0 / max(1, len(loop_verts)))
            r_collar = max(perim / (2.0 * math.pi), 1e-5)

            c_reg = Vector((0.0, 0.0, 0.0))
            reg_verts = set()
            for f in reg:
                c_reg += self.face_centers[f] * max(self.face_areas[f], 1e-10)
                for v in f.verts:
                    reg_verts.add(v)
            c_reg *= (1.0 / max(reg_a, 1e-10))
            out_dir = c_reg - c_loop
            if out_dir.length < 1e-6:
                return
            if not reg_verts:
                return
            out_hat = out_dir.normalized()
            max_proj = max((self.vert_pos[v] - c_loop).dot(out_hat) for v in reg_verts)
            height_ratio = max_proj / r_collar
            if height_ratio < min_hr:
                return

            # Front-midline nose/chin guard: never amputate a normal nose or chin in Balanced mode!
            on_front = ((c_reg.y - self.mid_y) * (-back_y_sign)) > (self.span_y * 0.08)
            on_mid_x = abs(c_reg.x - plane_x) < (self.span_x * 0.16)
            if on_front and on_mid_x and (constriction < 2.40 or height_ratio < 1.35):
                return

            mean_ao = sum(self.edge_ao.get(e, 0.0) for e in loop_set) / float(len(loop_set))
            conc_frac = sum(
                1 for e in loop_set
                if self.is_concave.get(e, False) or self.dihedral.get(e, 0.0) >= math.radians(14.0)
            ) / float(len(loop_set))

            score = (
                bonus
                * min(3.5, constriction)
                * (0.65 + 1.35 * mean_ao + 0.55 * conc_frac)
                * (0.75 + 0.25 * min(1.0, area_frac / 0.020))
            )
            candidates.append((score, reg, loop_set))

        # --- SOURCE 1: BVH Shape Diameter Function (Local Thickness) — catches human ears, fins, horns! ---
        active_faces = [f for f in self.faces if f not in excl and f not in self.protect_faces] if excl else None
        face_thick = self._compute_local_thickness(f_adj, target_faces=active_faces)
        if face_thick is not None:
            thick_thr = 0.20 if sensitive else 0.16
            scan_pool = active_faces if active_faces is not None else self.faces
            thin_faces = {
                f for f in scan_pool
                if face_thick.get(f, 1.0) <= thick_thr
                and f not in self.protect_faces
                and f not in excl
            }
            vis_t = set()
            for f0 in sorted(thin_faces, key=lambda fc: fc.index):
                if f0 in vis_t:
                    continue
                comp = set()
                q = deque([f0])
                vis_t.add(f0)
                while q:
                    cur = q.popleft()
                    comp.add(cur)
                    for nb, _ in f_adj[cur]:
                        if nb in thin_faces and nb not in vis_t:
                            vis_t.add(nb)
                            q.append(nb)
                if len(comp) < 6:
                    continue
                # Fill interior concha bowl hole, then grow outward ring-by-ring from the thin ear rim
                # to find the exact anatomical root collar where (constriction * border AO/crease) PEAKS!
                comp = self._fill_region_interior_holes(comp, f_adj, exclude_faces=excl)
                if major_open_verts and any(v in major_open_verts for f in comp for v in f.verts):
                    continue

                max_grow_rings = max(5, min(16, int(math.sqrt(len(self.faces)) * 0.18)))
                cur_comp = set(comp)
                best_comp = set(comp)
                best_ring_score = -1e18
                peak_constr = 0.0
                drop_streak = 0

                for r_step in range(max_grow_rings + 1):
                    if r_step > 0:
                        ring_add = set()
                        hit_major = False
                        for f in cur_comp:
                            for nb, _ in f_adj[f]:
                                if nb not in cur_comp and nb not in excl and nb not in self.protect_faces:
                                    if major_open_verts and any(v in major_open_verts for v in nb.verts):
                                        hit_major = True
                                        continue
                                    ring_add.add(nb)
                        if not ring_add or hit_major:
                            break
                        cur_comp.update(ring_add)
                        cur_comp = self._fill_region_interior_holes(cur_comp, f_adj, exclude_faces=excl)
                        if major_open_verts and any(v in major_open_verts for f in cur_comp for v in f.verts):
                            break

                    cur_a = sum(self.face_areas[f] for f in cur_comp)
                    af_cur = cur_a / max(self.total_area, 1e-10)
                    if af_cur > 0.18:
                        break
                    b_es = {e for f in cur_comp for nb, e in f_adj[f] if nb not in cur_comp}
                    if len(b_es) < 4:
                        continue
                    b_perim = sum((self.vert_pos[e.verts[1]] - self.vert_pos[e.verts[0]]).length for e in b_es)
                    if b_perim <= 1e-6:
                        continue
                    cur_constr = (4.0 * math.pi * cur_a) / max(b_perim * b_perim, 1e-10)
                    b_ao = sum(self.edge_ao.get(e, 0.0) for e in b_es) / float(len(b_es))
                    b_conc = sum(
                        1 for e in b_es
                        if self.is_concave.get(e, False) or self.dihedral.get(e, 0.0) >= math.radians(14.0)
                    ) / float(len(b_es))
                    r_score = cur_constr * (0.65 + 1.45 * b_ao + 0.65 * b_conc)
                    if cur_constr > peak_constr:
                        peak_constr = cur_constr
                        drop_streak = 0
                    elif peak_constr >= 1.10 and cur_constr < peak_constr * 0.78:
                        drop_streak += 1
                    if r_score > best_ring_score:
                        best_ring_score = r_score
                        best_comp = set(cur_comp)
                    if drop_streak >= 2:
                        break

                comp = best_comp
                reg_a = sum(self.face_areas[f] for f in comp)
                if not (0.0010 <= (reg_a / max(self.total_area, 1e-10)) <= 0.19):
                    continue

                s_reg, s_loop = self._snap_region_to_clean_edge_loop(
                    comp, f_adj, face_enc=None, mode="PROTRUSION", exclude_faces=excl,
                    min_area_frac=0.0012, max_area_frac=0.18,
                )
                if s_reg is not None and s_loop is not None:
                    _validate_and_add_candidate(
                        s_reg, s_loop, bonus=1.35,
                        min_const=(1.02 if sensitive else 1.08),
                        min_hr=(0.25 if sensitive else 0.30),
                    )

        # --- SOURCE 2: Pole-Aware Closed Quad Loop Scanner (`allow_poles=False` AND `allow_poles=True`) ---
        active_manifold = (
            [(e, f0, f1) for e, f0, f1 in self.manifold if (f0 not in excl) or (f1 not in excl)]
            if excl else self.manifold
        )
        if len(active_manifold) <= 25000:
            seed_edges = [e for e, _, _ in active_manifold]
        else:
            seed_edges = [
                e for e, _, _ in active_manifold
                if self.edge_ao.get(e, 0.0) >= 0.18
                or (self.is_concave.get(e, False) and self.dihedral.get(e, 0.0) >= math.radians(12.0))
            ]

        max_side_f = max(24, int(len(self.faces) * 0.20))
        min_constriction = 1.22 if sensitive else 1.32
        min_height_ratio = 0.38 if sensitive else 0.44
        min_max_ao = 0.18 if sensitive else 0.24
        min_mean_ao = 0.08 if sensitive else 0.12
        min_conc_frac = 0.15 if sensitive else 0.20

        seen_loop_sigs = set()
        for allow_p in (False, True):
            traced_edges = set()
            # On pole pass, seed strictly from crevice/high-AO edges for speed and accuracy
            pass_seeds = (
                seed_edges
                if not allow_p
                else [
                    e for e in seed_edges
                    if self.edge_ao.get(e, 0.0) >= 0.22
                    or (self.is_concave.get(e, False) and self.dihedral.get(e, 0.0) >= math.radians(14.0))
                ]
            )
            for e0 in pass_seeds:
                if e0 in traced_edges:
                    continue
                loop_list, is_closed = self._trace_closed_quad_loop(e0, max_steps=220, allow_poles=allow_p)
                if not allow_p:
                    traced_edges.update(loop_list)
                else:
                    traced_edges.add(e0)
                if not is_closed or len(loop_list) < 6:
                    continue
                sig = frozenset(loop_list)
                if sig in seen_loop_sigs:
                    continue
                seen_loop_sigs.add(sig)
                loop_set = set(loop_list)

                if self.protect_faces and any(any(f in self.protect_faces for f in e.link_faces) for e in loop_set):
                    continue

                ao_vals = [self.edge_ao.get(e, 0.0) for e in loop_list]
                conc_cnt = sum(
                    1 for e in loop_list
                    if self.is_concave.get(e, False) or self.dihedral.get(e, 0.0) >= math.radians(14.0)
                )
                max_ao = max(ao_vals) if ao_vals else 0.0
                mean_ao = (sum(ao_vals) / len(ao_vals)) if ao_vals else 0.0
                conc_frac = conc_cnt / float(len(loop_list))
                if self.use_ao_seams:
                    if (max_ao < min_max_ao) and (mean_ao < min_mean_ao) and (conc_frac < min_conc_frac):
                        continue
                else:
                    if conc_frac < min_conc_frac:
                        continue

                reg = self._bounded_loop_split(loop_set, f_adj, max_side_f)
                if reg is None:
                    continue
                _validate_and_add_candidate(
                    reg, loop_set, bonus=(1.10 if not allow_p else 1.0),
                    min_const=min_constriction, min_hr=min_height_ratio,
                )

        if not candidates:
            return set(), set(), 0

        # Deterministic Non-Maximum Suppression across overlapping/concentric candidate loops
        candidates.sort(key=lambda it: (it[0], -min(f.index for f in it[1])), reverse=True)
        accepted_regs = []
        accepted_loops = []
        claimed = set(excl)

        for _, reg, loop_set in candidates:
            overlap = len(reg & claimed) / float(max(1, len(reg)))
            if overlap >= 0.20:
                continue
            accepted_regs.append(reg)
            accepted_loops.append(loop_set)
            claimed.update(reg)

        # Mirror accepted off-center parts (e.g. Left Ear -> Right Ear) strictly onto clean closed edge loops!
        if is_x_sym and accepted_regs:
            for reg in list(accepted_regs):
                cx = sum(self.face_centers[f].x for f in reg) / len(reg)
                if abs(cx - plane_x) <= self.span_x * 0.10:
                    continue
                mreg = self._mirror_face_region_x(reg, plane_x)
                if len(mreg) < max(6, int(len(reg) * 0.55)):
                    continue
                if (len(mreg & claimed) / float(max(1, len(mreg)))) >= 0.35:
                    continue
                s_reg, s_loop = self._snap_region_to_clean_edge_loop(
                    mreg, f_adj, face_enc=None, mode="MIRROR", exclude_faces=claimed,
                    min_area_frac=0.0012, max_area_frac=0.18,
                )
                if s_reg is not None and s_loop is not None:
                    accepted_regs.append(s_reg)
                    accepted_loops.append(s_loop)
                    claimed.update(s_reg)

        if not accepted_loops:
            return set(), set(), 0

        part_cuts = set()
        for lp in accepted_loops:
            part_cuts.update(lp)
        return part_cuts, (claimed - excl), len(accepted_regs)

    def _compute_geometric_ao(self):
        """
        True Multi-Scale + BVH Raytraced Ambient Occlusion per face & manifold edge in [0.0, 1.0]:
          - Casts Fibonacci hemisphere rays against a local BVHTree (when <= 25k faces) to detect
            genuinely occluded crevices & deep cavities (behind ears, under chin, inside mouth/eye bags).
          - Blends with 2-pass multi-scale Laplacian concavity & concave dihedral angle so creases
            are crisp even on ultra-dense meshes (> 25k faces) without lag.
        """
        v_nrm = defaultdict(lambda: Vector((0.0, 0.0, 0.0)))
        v_nb = defaultdict(list)
        for f in self.faces:
            fn = self.face_normals[f]
            fa = max(self.face_areas[f], 1e-10)
            for v in f.verts:
                v_nrm[v] += fn * fa
        for e in self.edges:
            u, v = e.verts[0], e.verts[1]
            v_nb[u].append(v)
            v_nb[v].append(u)

        v_occ = {}
        for v, p in self.vert_pos.items():
            n = v_nrm.get(v)
            nbs = v_nb.get(v)
            if not nbs or n is None or n.length < 1e-9:
                v_occ[v] = 0.0
                continue
            n_hat = n.normalized()
            avg_nb = Vector((0.0, 0.0, 0.0))
            avg_len = 0.0
            for nb in nbs:
                np_co = self.vert_pos[nb]
                avg_nb += np_co
                avg_len += (np_co - p).length
            inv_k = 1.0 / len(nbs)
            lap = (avg_nb * inv_k) - p
            mean_el = max(avg_len * inv_k, 1e-6)
            cavity = lap.dot(n_hat) / mean_el
            v_occ[v] = max(0.0, min(1.0, cavity * 1.55))

        # 2nd-ring smoothing pass for multi-scale crevice capture (eliminates 1-vert jitter!)
        v_occ_s = {}
        for v, val in v_occ.items():
            nbs = v_nb.get(v)
            if not nbs:
                v_occ_s[v] = val
            else:
                v_occ_s[v] = 0.55 * val + 0.45 * (sum(v_occ.get(nb, 0.0) for nb in nbs) / len(nbs))
        v_occ = v_occ_s

        # Raytraced BVH Hemisphere AO per face (shares cached BVHTree up to 60k faces)
        face_ray_ao = None
        bvh = self._get_or_build_bvh(max_faces=60000)
        if bvh is not None:
            try:
                dirs = _HEMI_DIRS_14 if len(self.faces) <= 8000 else _HEMI_DIRS_8
                inv_n_dirs = 1.0 / float(len(dirs))
                max_dist = max(0.02, self.diag * 0.22)
                eps_off = max(1e-5, self.diag * 0.0012)
                face_ray_ao = {}
                up_z = Vector((0.0, 0.0, 1.0))
                up_y = Vector((0.0, 1.0, 0.0))
                for f in self.faces:
                    n = self.face_normals[f]
                    ref = up_z if abs(n.z) < 0.9 else up_y
                    t1 = ref.cross(n)
                    t1 = Vector((1.0, 0.0, 0.0)) if t1.length < 1e-8 else t1.normalized()
                    t2 = n.cross(t1).normalized()
                    orig = self.face_centers[f] + n * eps_off
                    occ_sum = 0.0
                    for dx, dy, dz in dirs:
                        rdir = t1 * dx + t2 * dy + n * dz
                        hit_loc, _, _, hit_d = bvh.ray_cast(orig, rdir, max_dist)
                        if hit_loc is not None and hit_d is not None:
                            occ_sum += 1.0 - min(1.0, hit_d / max_dist) * 0.45
                    face_ray_ao[f] = max(0.0, min(1.0, occ_sum * inv_n_dirs))
            except Exception:
                face_ray_ao = None

        # Combine raytraced AO + multi-scale vertex concavity per face, then apply 1 smoothing pass
        raw_face_ao = {}
        for f in self.faces:
            geo_f = sum(v_occ.get(v, 0.0) for v in f.verts) / max(1, len(f.verts))
            if face_ray_ao is not None and f in face_ray_ao:
                raw_face_ao[f] = max(0.0, min(1.0, 0.72 * face_ray_ao[f] + 0.28 * geo_f))
            else:
                raw_face_ao[f] = geo_f

        f_adj = defaultdict(list)
        for e, f0, f1 in self.manifold:
            f_adj[f0].append(f1)
            f_adj[f1].append(f0)
        for f in self.faces:
            nbs = f_adj.get(f)
            if not nbs:
                self.face_ao[f] = raw_face_ao[f]
            else:
                self.face_ao[f] = 0.65 * raw_face_ao[f] + 0.35 * (sum(raw_face_ao[nb] for nb in nbs) / len(nbs))

        for e, f0, f1 in self.manifold:
            u, v = e.verts[0], e.verts[1]
            vo = 0.5 * (v_occ.get(u, 0.0) + v_occ.get(v, 0.0))
            fao = 0.5 * (self.face_ao.get(f0, 0.0) + self.face_ao.get(f1, 0.0))
            dih_occ = min(1.0, self.dihedral.get(e, 0.0) / (math.pi * 0.45)) if self.is_concave.get(e, False) else 0.0
            self.edge_ao[e] = max(0.0, min(1.0, 0.50 * fao + 0.25 * vo + 0.25 * dih_occ))

        # Keep physical [0..1] AO un-inflated so shallow facial/cleavage shadows never saturate to 1.0

    def _detect_organic_symmetry_and_back(self):
        """
        Detect whether this organic shell is X-symmetric around `plane_x` and which side of Y
        is the hidden BACK (+1.0 -> +Y Blender standard back, -1.0 -> -Y).
        Respects Protect (front/hero) and Attract (back/hidden) zones if marked by the artist!
        Returns `(is_x_sym, plane_x, back_y_sign)`.
        """
        pts = list(self.vert_pos.values())
        plane_x = 0.0 if abs(self.mid_x) <= self.diag * 0.015 else self.mid_x
        is_x_sym = False
        if len(pts) >= 24:
            step = max(1, len(pts) // 200)
            samp = pts[::step]
            tol = max(1e-4, self.diag * 0.035)
            # Spatial hash on world verts for O(1) symmetry test
            cell = max(tol, 1e-5)
            grid = defaultdict(list)
            for p in pts:
                grid[(int(math.floor(p.x / cell)), int(math.floor(p.y / cell)), int(math.floor(p.z / cell)))].append(p)
            tol2 = tol * tol
            hits = 0
            two_px = 2.0 * plane_x
            for p in samp:
                mx, my, mz = two_px - p.x, p.y, p.z
                gx = int(math.floor(mx / cell))
                gy = int(math.floor(my / cell))
                gz = int(math.floor(mz / cell))
                found = False
                for dx in (-1, 0, 1):
                    for dy in (-1, 0, 1):
                        for dz in (-1, 0, 1):
                            for q in grid.get((gx + dx, gy + dy, gz + dz), ()):
                                if (q.x - mx) ** 2 + (q.y - my) ** 2 + (q.z - mz) ** 2 <= tol2:
                                    found = True
                                    break
                            if found:
                                break
                        if found:
                            break
                    if found:
                        break
                if found:
                    hits += 1
            is_x_sym = (hits / float(len(samp))) >= 0.72

        # Detect natural hidden Back Y side (+1.0 = +Y back in Blender Front=-Y convention):
        #   - On standing full bodies: feet/toes (bottom 10% Z) ALWAYS stick out FORWARD relative to ankles (12-28% Z)!
        #     (Avoids the classic bbox mid_y bias where forward toes shift mid_y negative and fool dihedral counting!)
        #   - On standalone heads/busts: compare front vs back detail strictly around median Y on the center-X face band.
        back_y_sign = 1.0
        if self.attract_faces:
            avg_ay = sum(self.face_centers[f].y for f in self.attract_faces) / len(self.attract_faces)
            if abs(avg_ay - self.mid_y) > self.span_y * 0.08:
                back_y_sign = 1.0 if avg_ay >= self.mid_y else -1.0
        elif self.protect_faces:
            avg_py = sum(self.face_centers[f].y for f in self.protect_faces) / len(self.protect_faces)
            if abs(avg_py - self.mid_y) > self.span_y * 0.08:
                back_y_sign = -1.0 if avg_py >= self.mid_y else 1.0
        else:
            foot_ys = [p.y for p in pts if p.z <= self.min_z + self.span_z * 0.09]
            ankle_ys = [p.y for p in pts if self.min_z + self.span_z * 0.12 <= p.z <= self.min_z + self.span_z * 0.28]
            decided_by_feet = False
            if self.span_z >= self.span_y * 2.2 and len(foot_ys) >= 12 and len(ankle_ys) >= 12:
                ankle_ys.sort()
                ank_med_y = ankle_ys[len(ankle_ys) // 2]
                fwd_neg = ank_med_y - min(foot_ys)
                fwd_pos = max(foot_ys) - ank_med_y
                if max(fwd_neg, fwd_pos) >= self.span_y * 0.12 and abs(fwd_neg - fwd_pos) >= self.span_y * 0.06:
                    # Toes stick out toward -Y -> Front=-Y, Back=+Y (+1.0); toward +Y -> Back=-Y (-1.0)
                    back_y_sign = 1.0 if fwd_neg >= fwd_pos else -1.0
                    decided_by_feet = True

            if not decided_by_feet:
                # Standalone head/bust (or non-humanoid): measure center-X detail around true median Y
                all_ys = sorted(p.y for p in pts)
                med_y = all_ys[len(all_ys) // 2] if all_ys else self.mid_y
                neg_detail = 0.0
                pos_detail = 0.0
                x_band = self.span_x * 0.36
                for e, f0, f1 in self.manifold:
                    cx = 0.5 * (self.face_centers[f0].x + self.face_centers[f1].x)
                    if is_x_sym and abs(cx - plane_x) > x_band:
                        continue
                    cy = 0.5 * (self.face_centers[f0].y + self.face_centers[f1].y)
                    ang = self.dihedral.get(e, 0.0)
                    if cy < med_y - self.span_y * 0.06:
                        neg_detail += ang
                    elif cy > med_y + self.span_y * 0.06:
                        pos_detail += ang
                if pos_detail > neg_detail * 1.80 and pos_detail > 12.0:
                    back_y_sign = -1.0

            if self.seam_side_sign < 0.0:
                back_y_sign = -back_y_sign

        return is_x_sym, plane_x, back_y_sign

    def _smooth_face_region_boundary(self, region_set, allowed_set, passes=2):
        """Remove single-face sawtooth jags/spikes along the border of `region_set` for silky-smooth quad loops."""
        reg = set(region_set)
        for _ in range(passes):
            to_add = []
            to_rem = []
            border_out = set()
            for f in reg:
                nbs = []
                for e in f.edges:
                    lfs = [nf for nf in e.link_faces if nf in allowed_set]
                    if len(lfs) == 2:
                        nb = lfs[1] if lfs[0] == f else lfs[0]
                        nbs.append(nb)
                        if nb not in reg:
                            border_out.add(nb)
                if nbs:
                    in_nbs = sum(1 for nb in nbs if nb in reg)
                    if in_nbs <= 1 and len(nbs) >= 3:
                        to_rem.append(f)
            for f in border_out:
                if f in self.protect_faces:
                    continue
                nbs = []
                for e in f.edges:
                    lfs = [nf for nf in e.link_faces if nf in allowed_set]
                    if len(lfs) == 2:
                        nbs.append(lfs[1] if lfs[0] == f else lfs[0])
                if nbs:
                    in_nbs = sum(1 for nb in nbs if nb in reg)
                    if in_nbs >= len(nbs) - 1 and len(nbs) >= 3:
                        to_add.append(f)
            if not to_add and not to_rem:
                break
            for f in to_rem:
                reg.discard(f)
            for f in to_add:
                reg.add(f)
        return reg

    def _mirror_face_region_x(self, region_set, plane_x):
        """Find the X-mirrored counterpart face set inside `self.face_set` using fast spatial hashing."""
        if not region_set:
            return set()
        tol = max(1e-4, self.diag * 0.04)
        cell = max(tol, 1e-5)
        grid = defaultdict(list)
        for f in self.faces:
            c = self.face_centers[f]
            grid[(int(math.floor(c.x / cell)), int(math.floor(c.y / cell)), int(math.floor(c.z / cell)))].append(f)
        two_px = 2.0 * plane_x
        tol2 = tol * tol
        mirrored = set()
        for f in region_set:
            c = self.face_centers[f]
            mx, my, mz = two_px - c.x, c.y, c.z
            gx = int(math.floor(mx / cell))
            gy = int(math.floor(my / cell))
            gz = int(math.floor(mz / cell))
            best_f = None
            best_d2 = tol2
            for dx in (-1, 0, 1):
                for dy in (-1, 0, 1):
                    for dz in (-1, 0, 1):
                        for cand in grid.get((gx + dx, gy + dy, gz + dz), ()):
                            cc = self.face_centers[cand]
                            d2 = (cc.x - mx) ** 2 + (cc.y - my) ** 2 + (cc.z - mz) ** 2
                            if d2 < best_d2:
                                best_d2 = d2
                                best_f = cand
            if best_f is not None and best_f not in self.protect_faces:
                mirrored.add(best_f)
        return mirrored

    def _find_organic_ao_detachments(self, is_x_sym, plane_x, back_y_sign, exclude_faces=None, allowed_faces=None):
        """
        Use real BVH Raytraced AO + 3D collar-constriction geometry to cleanly detach occluded
        organic appendages & deep recessed folds (ears, horns, pockets) along snapped edge loops
        WITHOUT shattering smooth skin or cutting the nose/cheeks/forehead!
        Returns set of boundary seam edges separating the detached anatomical islands.
        """
        if not self.use_ao_seams or not self.face_ao:
            return set()

        f_adj = defaultdict(list)
        for e, f0, f1 in self.manifold:
            f_adj[f0].append((f1, e))
            f_adj[f1].append((f0, e))

        detached_regions = []
        allowed_set = (set(allowed_faces) & self.face_set) if allowed_faces is not None else self.face_set
        claimed_faces = (set(exclude_faces) if exclude_faces else set()) | (self.face_set - allowed_set)
        ref_area = sum(self.face_areas[f] for f in allowed_set) if allowed_set else self.total_area
        ref_area = max(ref_area, 1e-10)

        def _collar_metrics(reg_set):
            reg_a = sum(self.face_areas[f] for f in reg_set)
            collar_e = set()
            perim = 0.0
            for f in reg_set:
                for nb, e in f_adj[f]:
                    if nb not in reg_set and e not in collar_e:
                        collar_e.add(e)
                        perim += (self.vert_pos[e.verts[1]] - self.vert_pos[e.verts[0]]).length
            ratio = (4.0 * math.pi * reg_a) / max(perim * perim, 1e-10)
            return reg_a, perim, ratio, collar_e

        # --- Stage A: Deeply occluded internal cavities (only when `cut_internal` is enabled) ---
        deep_faces = (
            {
                f for f in self.faces
                if self.face_ao.get(f, 0.0) >= 0.70 and f not in self.protect_faces and f not in claimed_faces
            }
            if self.cut_internal
            else set()
        )
        vis_d = set()
        for f0 in deep_faces:
            if f0 in vis_d:
                continue
            comp = set()
            q = deque([f0])
            vis_d.add(f0)
            while q:
                cur = q.popleft()
                comp.add(cur)
                for nb, _ in f_adj[cur]:
                    if nb in deep_faces and nb not in vis_d:
                        vis_d.add(nb)
                        q.append(nb)
            if len(comp) < 6:
                continue
            comp = self._smooth_face_region_boundary(comp, self.face_set, passes=2)
            if not comp or (comp & self.protect_faces):
                continue
            reg_a, perim, ratio, collar_e = _collar_metrics(comp)
            area_frac = reg_a / max(self.total_area, 1e-10)
            mean_ao = sum(self.face_ao.get(f, 0.0) for f in comp) / len(comp)
            if 0.003 <= area_frac <= 0.14 and collar_e and (mean_ao >= 0.74 or ratio >= 1.35):
                detached_regions.append(comp)
                claimed_faces.update(comp)

        # --- Stage B: High-AO-collared protruding appendages (e.g. Ears, Horns, Spikes) ---
        # A protrusion sits OUTSIDE a narrow concave/high-AO root collar (constriction >= 1.35)!
        rem_faces = self.face_set - claimed_faces
        for ao_thr, dih_deg in ((0.42, 16.0), (0.34, 24.0)):
            dih_rad = math.radians(dih_deg)
            collar_barriers = {
                e for e, f0, f1 in self.manifold
                if f0 in rem_faces and f1 in rem_faces
                and (
                    (self.edge_ao.get(e, 0.0) >= ao_thr and (self.is_concave.get(e, False) or self.dihedral.get(e, 0.0) >= dih_rad))
                    or self.edge_ao.get(e, 0.0) >= ao_thr + 0.14
                )
            }
            if not collar_barriers:
                continue
            vis_p = set()
            p_comps = []
            for f0 in rem_faces:
                if f0 in vis_p:
                    continue
                comp = set()
                q = deque([f0])
                vis_p.add(f0)
                while q:
                    cur = q.popleft()
                    comp.add(cur)
                    for nb, e in f_adj[cur]:
                        if nb in rem_faces and nb not in vis_p and e not in collar_barriers:
                            vis_p.add(nb)
                            q.append(nb)
                p_comps.append(comp)
            if len(p_comps) < 2:
                continue
            # Sort smallest-first so main skull stays intact and only true protrusions detach
            p_comps.sort(key=lambda c: sum(self.face_areas[f] for f in c))
            for comp in p_comps[:-1]:
                if len(comp) < 8 or (comp & claimed_faces) or (comp & self.protect_faces):
                    continue
                comp_s = self._smooth_face_region_boundary(comp, rem_faces, passes=2)
                if len(comp_s) < 8 or (comp_s & self.protect_faces):
                    continue
                reg_a, perim, ratio, collar_e = _collar_metrics(comp_s)
                area_frac = reg_a / ref_area
                if not (0.004 <= area_frac <= 0.16) or not collar_e:
                    continue
                # Must genuinely protrude out of a narrow collar (ratio >= 1.35 excludes cheeks/chin/nose!)
                if ratio < 1.35:
                    continue
                # Extra front-midline nose guard: never detach a gentle bump on the front face midline!
                cx = sum(self.face_centers[f].x for f in comp_s) / len(comp_s)
                cy = sum(self.face_centers[f].y for f in comp_s) / len(comp_s)
                on_front = ((cy - self.mid_y) * (-back_y_sign)) > (self.span_y * 0.12)
                on_mid_x = abs(cx - plane_x) < (self.span_x * 0.18)
                if on_front and on_mid_x and ratio < 2.30:
                    continue
                snapped_r, _ = self._snap_region_to_closed_quad_loop(
                    comp_s, f_adj, face_enc=None, mode="PROTRUSION", exclude_faces=claimed_faces
                )
                final_r = snapped_r if snapped_r is not None else comp_s
                detached_regions.append(final_r)
                claimed_faces.update(final_r)
                rem_faces = self.face_set - claimed_faces

        # Mirror detached off-center appendages/cavities cleanly across X when the organic shell is X-symmetric!
        if is_x_sym and detached_regions:
            mirrored_add = []
            for reg in list(detached_regions):
                cx = sum(self.face_centers[f].x for f in reg) / len(reg)
                if abs(cx - plane_x) <= self.span_x * 0.12:
                    continue
                mreg = self._mirror_face_region_x(reg, plane_x)
                if len(mreg) >= max(6, int(len(reg) * 0.65)):
                    # Check if already detached
                    overlap = len(mreg & claimed_faces) / float(max(1, len(mreg)))
                    if overlap < 0.50:
                        mreg = self._smooth_face_region_boundary(mreg - claimed_faces, self.face_set, passes=2)
                        if len(mreg) >= 6:
                            mirrored_add.append(mreg)
                            claimed_faces.update(mreg)
            detached_regions.extend(mirrored_add)

        if not detached_regions:
            return set(), set()

        # Convert detached regions into clean boundary cut edges
        detach_cuts = set()
        detach_faces = set()
        for reg in detached_regions:
            detach_faces.update(reg)
            for f in reg:
                for nb, e in f_adj[f]:
                    if nb not in reg:
                        detach_cuts.add(e)
        return detach_cuts, detach_faces

    def _organic_midline_back_path(self, internal_edges, start_verts, target_verts, is_x_sym, plane_x, back_y_sign):
        """
        Trace a single razor-straight, symmetry-plane-aligned geodesic seam along the hidden BACK
        of an organic shell (e.g. back of neck straight up the back of the skull to the crown).
        Strictly repelled by front-facing (-back_y_sign) faces and Protect zones; attracted to
        the X symmetry midline, Attract zones, and back AO crevices.
        """
        adj = defaultdict(list)
        inv_sx = 1.0 / max(self.span_x, 1e-4)
        inv_sy = 1.0 / max(self.span_y, 1e-4)
        for e in internal_edges:
            u, v = e.verts[0], e.verts[1]
            pu, pv = self.vert_pos[u], self.vert_pos[v]
            dv = pv - pu
            elen = max(dv.length, 1e-6)
            dh = dv / elen
            mx = 0.5 * (pu.x + pv.x)
            my = 0.5 * (pu.y + pv.y)

            # 1. Strong symmetry-midline alignment lock (keeps seam dead-center on back of head/torso!)
            sym_pen = (1.0 + 18.0 * (abs(mx - plane_x) * inv_sx)) if is_x_sym else 1.0

            # 2. Strong front-face repulsion & back-side preference!
            #    back_norm > 0 on the BACK side, < 0 on the FRONT face side!
            back_norm = ((my - self.mid_y) * inv_sy) * back_y_sign
            if back_norm < -0.05:
                side_pen = 6.5 + 10.0 * abs(back_norm)
            else:
                side_pen = max(0.35, 1.0 - 0.55 * back_norm)

            # 3. Respect Protect/Attract zones + strong AO crevice pull on the back side
            zone_pen = self._edge_zone_multiplier(e)
            ao_pen = max(0.20, 1.0 - 0.80 * self.edge_ao.get(e, 0.0)) if (self.use_ao_seams and back_norm >= -0.05) else 1.0

            cost = max(1e-5, elen * sym_pen * side_pen * zone_pen * ao_pen)
            adj[u].append((v, e, cost, dh))
            adj[v].append((u, e, cost, -dh))

        dist = {}
        prev = {}
        pq = []
        tie = 0
        for sv in start_verts:
            dist[(sv, None)] = 0.0
            tie += 1
            heapq.heappush(pq, (0.0, tie, sv, None, None))

        tset = set(target_verts)
        end_st = None
        while pq:
            d, _, u, in_e, in_dir = heapq.heappop(pq)
            st = (u, in_e)
            if d > dist.get(st, float("inf")):
                continue
            if u in tset and in_e is not None:
                end_st = st
                break
            loop_cont = self._quad_loop_next_edge(in_e, u) if in_e is not None else None
            for nv, e, w, dh in adj.get(u, ()):
                if e == in_e:
                    continue
                if e == loop_cont:
                    # Exact topological quad-loop continuation: zero zig-zag!
                    nd = d + w * 0.55
                else:
                    turn_pen = 0.0
                    if in_dir is not None:
                        align = max(-1.0, min(1.0, in_dir.dot(dh)))
                        turn_pen = w * 1.65 * (1.0 - align)
                    nd = d + w + turn_pen
                nst = (nv, e)
                if nd < dist.get(nst, float("inf")):
                    dist[nst] = nd
                    prev[nst] = (st, e)
                    tie += 1
                    heapq.heappush(pq, (nd, tie, nv, e, dh))

        if end_st is None:
            return []
        path = []
        cur = end_st
        while cur in prev:
            p, e = prev[cur]
            path.append(e)
            cur = p
        return path

    def _compute_geodesic_from_verts(self, internal_edges, seed_verts):
        """Fast edge-length Dijkstra computing world-space geodesic distance from `seed_verts`."""
        adj = defaultdict(list)
        for e in internal_edges:
            u, v = e.verts[0], e.verts[1]
            el = (self.vert_pos[v] - self.vert_pos[u]).length
            adj[u].append((v, el))
            adj[v].append((u, el))
        dist = {}
        pq = []
        tie = 0
        for sv in seed_verts:
            dist[sv] = 0.0
            tie += 1
            heapq.heappush(pq, (0.0, tie, sv))
        while pq:
            d, _, u = heapq.heappop(pq)
            if d > dist.get(u, float("inf")):
                continue
            for nb, w in adj.get(u, ()):
                nd = d + w
                if nd < dist.get(nb, float("inf")):
                    dist[nb] = nd
                    tie += 1
                    heapq.heappush(pq, (nd, tie, nb))
        return dist

    def _pca_axes_of_verts(self, verts_iter):
        """Return `(center_vec, (s0, s1, s2), (e0, e1, e2))` sorted by std-dev descending."""
        pts = [self.vert_pos[v] for v in verts_iter if v in self.vert_pos]
        if len(pts) < 4:
            return Vector((0.0, 0.0, 0.0)), (1.0, 1.0, 1.0), (Vector((1, 0, 0)), Vector((0, 1, 0)), Vector((0, 0, 1)))
        arr = np.array([(p.x, p.y, p.z) for p in pts], dtype=np.float64)
        mean = arr.mean(axis=0)
        centered = arr - mean
        cov = (centered.T @ centered) / float(len(pts))
        evals, evecs = np.linalg.eigh(cov)
        order = np.argsort(evals)[::-1]
        stds = tuple(math.sqrt(max(float(evals[i]), 1e-12)) for i in order)
        axes = tuple(Vector((float(evecs[0, i]), float(evecs[1, i]), float(evecs[2, i]))).normalized() for i in order)
        return Vector((float(mean[0]), float(mean[1]), float(mean[2]))), stds, axes

    def _find_geodesic_tips(self, chart_verts, internal_edges, g_dist, min_frac=0.42, sep_dist=None, ring_rad=2):
        """
        Find distinct local geodesic maxima (e.g. 5 fingertips on a hand, or Head + 2 Hands + 2 Feet
        on a full body) with 2-ring topological dominance and Euclidean NMS separation.
        """
        if not g_dist:
            return []
        max_d = max(g_dist.values())
        if max_d <= 1e-6:
            return []
        thr = max_d * min_frac

        v_adj = defaultdict(set)
        for e in internal_edges:
            u, v = e.verts[0], e.verts[1]
            v_adj[u].add(v)
            v_adj[v].add(u)

        local_max = []
        for v in chart_verts:
            dv = g_dist.get(v, 0.0)
            if dv < thr:
                continue
            # Check strict/non-strict dominance over `ring_rad` topological rings
            nb_ring = {v}
            frontier = {v}
            is_max = True
            for _ in range(ring_rad):
                nxt = set()
                for cur in frontier:
                    for nb in v_adj.get(cur, ()):
                        if nb not in nb_ring:
                            nb_ring.add(nb)
                            nxt.add(nb)
                            if g_dist.get(nb, 0.0) > dv + 1e-6:
                                is_max = False
                                break
                    if not is_max:
                        break
                if not is_max:
                    break
                frontier = nxt
            if is_max:
                local_max.append((dv, v))

        local_max.sort(key=lambda it: it[0], reverse=True)
        if sep_dist is None:
            sep_dist = max(1e-4, max_d * 0.14)
        sep2 = sep_dist * sep_dist

        tips = []
        for dv, v in local_max:
            pv = self.vert_pos[v]
            if all((pv - self.vert_pos[tv]).length_squared >= sep2 for tv in tips):
                tips.append(v)
        return tips

    def _directed_seam_path(self, internal_edges, start_verts, target_verts, prefer_dir=None, ref_center=None, plane_x=None, is_x_sym=False, avoid_rim_verts=None):
        """
        Trace a single razor-straight, quad-loop-locked geodesic seam from `start_verts` to `target_verts`,
        strongly favoring edges aligned with `prefer_dir` (e.g. underarm, inner-thigh, lateral flank)
        and topological quad-loop continuations (ZERO zig-zags!).
        """
        adj = defaultdict(list)
        norm_span = max(self.diag * 0.25, 1e-4)
        p_hat = prefer_dir.normalized() if (prefer_dir is not None and prefer_dir.length > 1e-6) else None

        for e in internal_edges:
            u, v = e.verts[0], e.verts[1]
            pu, pv = self.vert_pos[u], self.vert_pos[v]
            dv = pv - pu
            elen = max(dv.length, 1e-6)
            dh = dv / elen
            mid = (pu + pv) * 0.5

            side_pen = 1.0
            if p_hat is not None and ref_center is not None:
                proj = (mid - ref_center).dot(p_hat) / norm_span
                if proj < 0.0:
                    side_pen = 3.5 + 5.0 * abs(proj)
                else:
                    side_pen = max(0.35, 1.0 - 0.50 * min(1.2, proj))

            sym_pen = 1.0
            if is_x_sym and plane_x is not None:
                sym_pen = 1.0 + 12.0 * (abs(mid.x - plane_x) / max(self.span_x, 1e-4))

            zone_pen = self._edge_zone_multiplier(e)
            ao_pen = max(0.70, 1.0 - 0.30 * self.edge_ao.get(e, 0.0)) if self.use_ao_seams else 1.0
            rim_pen = 1.0
            if avoid_rim_verts:
                if (u in avoid_rim_verts) or (v in avoid_rim_verts):
                    rim_pen = 24.0
                elif any(
                    any(rv in avoid_rim_verts for rv in nf.verts)
                    for nf in e.link_faces if nf in self.face_set
                ):
                    rim_pen = 8.0
            cost = max(1e-5, elen * side_pen * sym_pen * zone_pen * ao_pen * rim_pen)
            adj[u].append((v, e, cost, dh))
            adj[v].append((u, e, cost, -dh))

        dist = {}
        prev = {}
        pq = []
        tie = 0
        for sv in start_verts:
            dist[(sv, None)] = 0.0
            tie += 1
            heapq.heappush(pq, (0.0, tie, sv, None, None))

        tset = target_verts if isinstance(target_verts, set) else set(target_verts)
        end_st = None
        while pq:
            d, _, u, in_e, in_dir = heapq.heappop(pq)
            st = (u, in_e)
            if d > dist.get(st, float("inf")):
                continue
            if u in tset and in_e is not None:
                end_st = st
                break
            loop_cont = self._quad_loop_next_edge(in_e, u, allow_poles=False) if in_e is not None else None
            for nv, e, w, dh in adj.get(u, ()):
                if e == in_e:
                    continue
                if e == loop_cont:
                    nd = d + w * 0.52
                else:
                    turn_pen = 0.0
                    if in_dir is not None:
                        align = max(-1.0, min(1.0, in_dir.dot(dh)))
                        turn_pen = w * 1.45 * (1.0 - align)
                    nd = d + w + turn_pen
                nst = (nv, e)
                if nd < dist.get(nst, float("inf")):
                    dist[nst] = nd
                    prev[nst] = (st, e)
                    tie += 1
                    heapq.heappush(pq, (nd, tie, nv, e, dh))

        if end_st is None:
            return []
        path = []
        cur = end_st
        while cur in prev:
            p, e = prev[cur]
            path.append(e)
            cur = p
        return path

    def _compute_hand_palm_normal(self, comp, main_lp):
        """
        Compute the exact Dorsal <-> Palmar split normal of ANY 5-fingered Hand via
        Distance-Weighted 2D Cross-Section PCA perpendicular to the wrist -> fingers axis:
          - Major cross-section axis = Thumb <-> Pinky finger spread (wide ~9 cm).
          - Minor cross-section axis = Dorsal <-> Palmar thickness (thin ~2 cm).
          - Mathematically IMPOSSIBLE to flip 90° onto the Thumb <-> Pinky axis (unlike a
            face-normal tensor, which gets fooled by 10 cylindrical finger side-walls + thumb)!
        """
        c_wrist = Vector((0.0, 0.0, 0.0))
        for v in main_lp:
            c_wrist += self.vert_pos[v]
        c_wrist *= (1.0 / max(1, len(main_lp)))

        h_verts = list({v for f in comp for v in f.verts if v in self.vert_pos})
        if len(h_verts) < 8:
            return Vector((0.0, 0.0, 1.0))

        pts = np.array([(self.vert_pos[v].x, self.vert_pos[v].y, self.vert_pos[v].z) for v in h_verts], dtype=np.float64)
        cw = np.array([c_wrist.x, c_wrist.y, c_wrist.z], dtype=np.float64)
        rel = pts - cw
        dists = np.linalg.norm(rel, axis=1)
        max_d = float(np.max(dists)) if len(dists) else 0.0
        if max_d < 1e-6:
            return Vector((0.0, 0.0, 1.0))

        # 1. Robust length axis: wrist -> centroid of distal 35% vertices (fingers)
        far_mask = dists >= max_d * 0.65
        far_c = np.mean(rel[far_mask], axis=0) if np.any(far_mask) else rel[int(np.argmax(dists))]
        ax_len = far_c / max(float(np.linalg.norm(far_c)), 1e-9)

        # 2. Orthonormal cross-section basis (u_b, v_b) perpendicular to ax_len
        ref = np.array([0.0, 0.0, 1.0]) if abs(ax_len[2]) < 0.9 else np.array([0.0, 1.0, 0.0])
        u_b = np.cross(ref, ax_len)
        u_b /= max(float(np.linalg.norm(u_b)), 1e-9)
        v_b = np.cross(ax_len, u_b)
        v_b /= max(float(np.linalg.norm(v_b)), 1e-9)

        # 3. Distance-weighted 2D PCA in cross-section plane (excludes round wrist cuff; splayed palm+fingers dominate!)
        proj_l = rel @ ax_len
        w_mask = proj_l >= max_d * 0.18
        sub_rel = rel[w_mask] if int(np.sum(w_mask)) >= 8 else rel
        sub_w = np.maximum(proj_l[w_mask] if int(np.sum(w_mask)) >= 8 else dists, 1e-4)
        sub_w /= np.sum(sub_w)

        pu = sub_rel @ u_b
        pv = sub_rel @ v_b
        du = pu - float(np.sum(sub_w * pu))
        dv = pv - float(np.sum(sub_w * pv))
        c00 = float(np.sum(sub_w * du * du))
        c01 = float(np.sum(sub_w * du * dv))
        c11 = float(np.sum(sub_w * dv * dv))

        _, evecs = np.linalg.eigh(np.array([[c00, c01], [c01, c11]], dtype=np.float64))
        # evecs[:, 0] = SMALLEST variance direction = TRUE DORSAL <-> PALMAR NORMAL!
        n2 = evecs[:, 0]
        n_np = n2[0] * u_b + n2[1] * v_b
        n_palm = Vector((float(n_np[0]), float(n_np[1]), float(n_np[2]))).normalized()
        # Canonicalize sign so +n_palm points generally upward (+Z) when possible
        if n_palm.z < 0.0:
            n_palm = -n_palm
        return n_palm

    def _classify_hand_or_foot(self, comp, chart_verts, internal_edges, main_lp):
        """
        Classify whether an open-collar organic chart (`B == 1`) is:
          - `"HAND"` (multi-fingered appendage -> Dorsal/Palmar Normal-Tensor split!)
          - `"FOOT"` (shoe/foot appendage with clear bottom sole facing -Z)
          - `None`   (head, limb tube, finger, ear, etc.)
        Returns `(kind, split_normal_vec, tips_list)`.
        """
        if len(comp) < 36 or not main_lp:
            return None, None, []

        g_dist = self._compute_geodesic_from_verts(internal_edges, main_lp)
        if not g_dist:
            return None, None, []
        max_g = max(g_dist.values())
        if max_g <= 1e-6:
            return None, None, []

        center, (s0, s1, s2), (e0, e1, e2) = self._pca_axes_of_verts(chart_verts)
        flatness = s2 / max(s1, 1e-6)
        tips = self._find_geodesic_tips(
            chart_verts, internal_edges, g_dist, min_frac=0.28, sep_dist=max(1e-4, max_g * 0.085), ring_rad=2
        )

        # 1. Foot / Boot (compact low-Z appendage with ankle at top & flat -Z sole >= 18% of area)
        c_pts = [self.vert_pos[v] for v in chart_verts if v in self.vert_pos]
        if c_pts:
            z_min = min(p.z for p in c_pts)
            z_max = max(p.z for p in c_pts)
            z_span = max(z_max - z_min, 1e-4)
            horiz_span = max(
                max(p.x for p in c_pts) - min(p.x for p in c_pts),
                max(p.y for p in c_pts) - min(p.y for p in c_pts),
            )
            comp_a = sum(self.face_areas[f] for f in comp)
            sole_a = sum(
                self.face_areas[f] for f in comp
                if self.face_normals[f].z <= -0.45 and (self.face_centers[f].z - z_min) <= z_span * 0.34
            )
            collar_z = sum(self.vert_pos[v].z for v in main_lp) / float(len(main_lp))
            if (
                (sole_a / max(comp_a, 1e-10)) >= 0.18
                and (collar_z - z_min) >= z_span * 0.56
                and horiz_span >= z_span * 0.85
            ):
                return "FOOT", Vector((0.0, 0.0, 1.0)), tips

        # 2. Multi-fingered Hand / Paw (3+ tips; relaxed flatness <= 0.86 handles dropped thumbs & curled fingers!)
        if len(tips) >= 3 and flatness <= 0.86:
            n_palm = self._compute_hand_palm_normal(comp, main_lp)
            return "HAND", n_palm, tips

        return None, None, tips

    def _compute_clamshell_cuts(self, comp, comp_set, internal_edges, main_lp, split_normal, kind="HAND"):
        """
        Industry-standard Clamshell / Glove Silhouette Cut for Hands & Feet:
          - Splits a Hand cleanly into Dorsal (Back of Hand) and Palmar (Palm) along the
            perimeter of the fingers, webbing, thumb, and sides — ZERO crushed finger bullseyes!
          - Splits a Foot cleanly into Top Instep (with a short back-of-heel relief slit so it
            opens flat) and Bottom Sole — ZERO crushed toe bullseyes!
        Returns set of seam edges.
        """
        f_adj = defaultdict(list)
        for e in internal_edges:
            lfs = [f for f in e.link_faces if f in comp_set]
            if len(lfs) == 2:
                f_adj[lfs[0]].append((lfs[1], e))
                f_adj[lfs[1]].append((lfs[0], e))

        n_hat = split_normal.normalized()
        # Smooth scalar normal alignment (2 passes on HAND keeps finger webbing crisp; 3 on FOOT)
        sc_val = {f: self.face_normals[f].dot(n_hat) for f in comp}
        for _ in range(2 if kind == "HAND" else 3):
            nxt = {}
            for f in comp:
                nbs = f_adj.get(f)
                if not nbs:
                    nxt[f] = sc_val[f]
                else:
                    nxt[f] = 0.55 * sc_val[f] + 0.45 * (sum(sc_val[nb] for nb, _ in nbs) / len(nbs))
            sc_val = nxt

        if kind == "FOOT":
            # On the heel/arch use -0.20 (clean flat sole); across the front toe box smoothly raise
            # to -0.02 (exact toe equator!) so tightly packed toes never wrap 240° over the top and collide!
            c_ank = Vector((0.0, 0.0, 0.0))
            for v in main_lp:
                c_ank += self.vert_pos[v]
            c_ank *= (1.0 / max(1, len(main_lp)))
            # Forward toe direction = horizontal vector from ankle centroid to farthest foot face
            far_f = max(comp, key=lambda f: (self.face_centers[f].x - c_ank.x) ** 2 + (self.face_centers[f].y - c_ank.y) ** 2)
            f_dir = Vector((self.face_centers[far_f].x - c_ank.x, self.face_centers[far_f].y - c_ank.y, 0.0))
            if f_dir.length > 1e-6:
                f_hat = f_dir.normalized()
                projs = {f: (self.face_centers[f] - c_ank).dot(f_hat) for f in comp}
                p_min = min(projs.values())
                p_max = max(projs.values())
                p_span = max(p_max - p_min, 1e-4)
                side_neg = set()
                for f in comp:
                    t_fwd = (projs[f] - p_min) / p_span
                    # Smooth ramp from -0.20 (heel/midfoot) to -0.02 (toes)
                    blend = max(0.0, min(1.0, (t_fwd - 0.42) / 0.22))
                    thr = -0.20 + 0.18 * blend
                    if sc_val[f] <= thr:
                        side_neg.add(f)
            else:
                side_neg = {f for f in comp if sc_val[f] <= -0.18}
            side_pos = comp_set - side_neg
        else:
            side_pos = {f for f in comp if sc_val[f] >= 0.0}
            side_neg = comp_set - side_pos

        if not side_pos or not side_neg:
            return set()

        # Keep largest connected component of each side (absorb tiny isolated islands on knuckles/nails!)
        def _largest_comp(fset):
            vis = set()
            best = set()
            for f0 in fset:
                if f0 in vis:
                    continue
                c = set()
                q = deque([f0])
                vis.add(f0)
                while q:
                    cur = q.popleft()
                    c.add(cur)
                    for nb, _ in f_adj[cur]:
                        if nb in fset and nb not in vis:
                            vis.add(nb)
                            q.append(nb)
                if len(c) > len(best):
                    best = c
            return best

        main_pos = _largest_comp(side_pos)
        main_neg = _largest_comp(side_neg)
        side_pos = set(main_pos)
        side_neg = set(main_neg)
        # Re-assign any tiny orphaned patches to the side they border most
        orphans = comp_set - side_pos - side_neg
        if orphans:
            for _ in range(8):
                if not orphans:
                    break
                moved = []
                for f in list(orphans):
                    np_cnt = sum(1 for nb, _ in f_adj[f] if nb in side_pos)
                    nn_cnt = sum(1 for nb, _ in f_adj[f] if nb in side_neg)
                    if np_cnt > nn_cnt:
                        side_pos.add(f)
                        moved.append(f)
                    elif nn_cnt > 0:
                        side_neg.add(f)
                        moved.append(f)
                if not moved:
                    break
                for f in moved:
                    orphans.discard(f)
            side_pos.update(orphans)

        # Smooth border to remove 1-face stair-step sawtooth teeth (1 pass on HAND preserves thin finger tips!)
        side_pos = self._smooth_face_region_boundary(side_pos, comp_set, passes=(1 if kind == "HAND" else 3))
        side_neg = comp_set - side_pos

        comp_a = sum(self.face_areas[f] for f in comp)
        a_pos = sum(self.face_areas[f] for f in side_pos)
        a_neg = sum(self.face_areas[f] for f in side_neg)
        min_frac = 0.14 if kind == "FOOT" else 0.16

        # Signed-distance mid-plane fallback for HAND if extreme curl/normals skewed the normal split!
        if kind == "HAND" and ((a_pos / max(comp_a, 1e-10)) < min_frac or (a_neg / max(comp_a, 1e-10)) < min_frac):
            c_hand = Vector((0.0, 0.0, 0.0))
            for f in comp:
                c_hand += self.face_centers[f] * max(self.face_areas[f], 1e-10)
            c_hand *= (1.0 / max(comp_a, 1e-10))
            sd_vals = {f: (self.face_centers[f] - c_hand).dot(n_hat) for f in comp}
            med_sd = sorted(sd_vals.values())[len(sd_vals) // 2]
            sp_fb = _largest_comp({f for f in comp if sd_vals[f] >= med_sd})
            sn_fb = _largest_comp(comp_set - sp_fb)
            orph_fb = comp_set - sp_fb - sn_fb
            for _ in range(8):
                if not orph_fb:
                    break
                mv = []
                for f in list(orph_fb):
                    np_c = sum(1 for nb, _ in f_adj[f] if nb in sp_fb)
                    nn_c = sum(1 for nb, _ in f_adj[f] if nb in sn_fb)
                    if np_c > nn_c:
                        sp_fb.add(f); mv.append(f)
                    elif nn_c > 0:
                        sn_fb.add(f); mv.append(f)
                if not mv:
                    break
                for f in mv:
                    orph_fb.discard(f)
            sp_fb.update(orph_fb)
            side_pos = self._smooth_face_region_boundary(sp_fb, comp_set, passes=1)
            side_neg = comp_set - side_pos
            a_pos = sum(self.face_areas[f] for f in side_pos)
            a_neg = sum(self.face_areas[f] for f in side_neg)

        if (a_pos / max(comp_a, 1e-10)) < min_frac or (a_neg / max(comp_a, 1e-10)) < min_frac:
            return set()

        rough_cuts = {
            e for e in internal_edges
            for lfs in ([f for f in e.link_faces if f in comp_set],)
            if len(lfs) == 2 and ((lfs[0] in side_pos) ^ (lfs[1] in side_pos))
        }
        if not rough_cuts:
            return set()

        # Snap rough clamshell rim strictly onto a continuous topological quad edge loop (ZERO square stair-steps!)
        snapped_cuts, snapped_pos = self._snap_clamshell_rim_to_quad_loop(
            comp, comp_set, internal_edges, f_adj, main_lp, side_pos, side_neg, sc_val, rough_cuts, kind=kind
        )
        if snapped_cuts:
            clamshell_cuts = snapped_cuts
            side_pos = snapped_pos
        else:
            clamshell_cuts = rough_cuts

        # On a Foot, the upper instep wraps 360° around the ankle (`B == 2`: ankle + sole) -> add 1 0-turn straight heel slit!
        if kind == "FOOT" and clamshell_cuts:
            c_top_set, top_verts, top_int, top_loops, top_chi, top_B = self.analyze_chart(list(side_pos), clamshell_cuts)
            if top_B >= 2 and len(top_loops) >= 2:
                top_loops_sorted = sorted(top_loops, key=lambda lp: sum(self.vert_pos[v].z for v in lp) / len(lp))
                sole_rim_v = list(set(top_loops_sorted[0]))
                ankle_rim_v = list(set(top_loops_sorted[-1]))
                heel_dir = Vector((0.0, 1.0 if self.seam_side_sign >= 0.0 else -1.0, 0.0))
                if ankle_rim_v and sole_rim_v:
                    foot_cx = sum(self.vert_pos[v].x for v in ankle_rim_v) / float(len(ankle_rim_v))
                    foot_c = Vector((
                        foot_cx,
                        sum(self.vert_pos[v].y for v in ankle_rim_v) / float(len(ankle_rim_v)),
                        sum(self.vert_pos[v].z for v in ankle_rim_v) / float(len(ankle_rim_v)),
                    ))
                    ank_span_x = max(max(self.vert_pos[v].x for v in ankle_rim_v) - min(self.vert_pos[v].x for v in ankle_rim_v), 1e-4)
                    ank_span_y = max(max(self.vert_pos[v].y for v in ankle_rim_v) - min(self.vert_pos[v].y for v in ankle_rim_v), 1e-4)

                    def _heel_arc(v_list):
                        ordered = sorted(
                            v_list,
                            key=lambda v: (
                                -((self.vert_pos[v].y - foot_c.y) / ank_span_y) * heel_dir.y * 2.5
                                + (abs(self.vert_pos[v].x - foot_cx) / ank_span_x) * 1.6
                            ),
                        )
                        return ordered[:max(2, min(len(ordered), int(math.ceil(len(ordered) * 0.38))))]

                    cand_ank = _heel_arc(ankle_rim_v)
                    cand_sol = _heel_arc(sole_rim_v)
                    heel_path = self._connect_collar_loops_straight(
                        top_int,
                        cand_ank,
                        cand_sol,
                        prefer_dir=heel_dir,
                        ref_center=foot_c,
                        local_mid_y=foot_c.y,
                        align_normal=Vector((1.0, 0.0, 0.0)),
                        align_point=foot_c,
                        max_steps=48,
                    )
                else:
                    heel_path = []
                if heel_path:
                    clamshell_cuts.update(heel_path)

        return clamshell_cuts

    def _snap_clamshell_rim_to_quad_loop(
        self, comp, comp_set, internal_edges, f_adj, main_lp, side_pos, side_neg, sc_val, rough_cuts, kind="FOOT"
    ):
        """
        Snap a rough normal-threshold clamshell boundary onto a silky-smooth, ZERO-stair-step
        topological quad edge loop:
          - FOOT: finds the exact continuous closed quad edge loop running around the heel,
            both sides of the foot, and equatorially between all 5 toes (never touching the ankle!).
          - HAND: finds the exact continuous wrist-to-wrist quad edge loop (or quad-loop-locked
            silhouette path through 5-poles in finger webbing) splitting Dorsal vs Palmar cleanly!
        Returns `(snapped_cut_edges, updated_side_pos)` or `(None, None)`.
        """
        if not rough_cuts or not internal_edges:
            return None, None
        int_set = internal_edges if isinstance(internal_edges, set) else set(internal_edges)
        collar_verts = set(main_lp) if main_lp else set()
        comp_a = sum(self.face_areas[f] for f in comp)
        min_frac = 0.12 if kind == "FOOT" else 0.20

        # Build 2-ring face band around `rough_cuts` strictly inside `comp_set`
        band_faces = set()
        for e in rough_cuts:
            for nf in e.link_faces:
                if nf in comp_set:
                    band_faces.add(nf)
        ring2 = set(band_faces)
        for f in list(band_faces):
            for nb, _ in f_adj[f]:
                ring2.add(nb)
        band_edges = {e for f in ring2 for e in f.edges if e in int_set}
        if not band_edges:
            return None, None

        def _split_inside_comp(cut_edge_set):
            """Split `comp_set` across `cut_edge_set` and return list of connected face sets."""
            vis = set()
            parts = []
            for f0 in comp:
                if f0 in vis:
                    continue
                c = set()
                q = deque([f0])
                vis.add(f0)
                while q:
                    cur = q.popleft()
                    c.add(cur)
                    for nb, e in f_adj[cur]:
                        if e not in cut_edge_set and nb not in vis:
                            vis.add(nb)
                            q.append(nb)
                parts.append(c)
            return parts

        if kind == "FOOT":
            # Stage 1: Search for a SINGLE continuous closed quad loop inside `comp_set`!
            best_score = -1e18
            best_res = (None, None)
            seen_sigs = set()
            max_side_f = len(comp) - 2

            for allow_p in (False, True):
                traced = set()
                for e0 in band_edges:
                    if e0 in traced:
                        continue
                    if collar_verts and (e0.verts[0] in collar_verts or e0.verts[1] in collar_verts):
                        continue
                    loop_list, is_closed = self._trace_closed_quad_loop(e0, max_steps=600, allow_poles=allow_p)
                    if not allow_p:
                        traced.update(loop_list)
                    else:
                        traced.add(e0)
                    if not is_closed or len(loop_list) < 6:
                        continue
                    lp_set = set(loop_list)
                    if not lp_set.issubset(int_set):
                        continue
                    if collar_verts and any(v in collar_verts for e in lp_set for v in e.verts):
                        continue
                    sig = frozenset(lp_set)
                    if sig in seen_sigs:
                        continue
                    seen_sigs.add(sig)

                    parts = _split_inside_comp(lp_set)
                    if len(parts) != 2:
                        continue
                    # Identify which side touches the ankle collar (upper instep) vs sole
                    p0_ank = any(v in collar_verts for f in parts[0] for v in f.verts)
                    p1_ank = any(v in collar_verts for f in parts[1] for v in f.verts)
                    if p0_ank == p1_ank:
                        continue
                    cand_pos = parts[0] if p0_ank else parts[1]
                    cand_neg = parts[1] if p0_ank else parts[0]

                    a_pos = sum(self.face_areas[f] for f in cand_pos)
                    a_neg = sum(self.face_areas[f] for f in cand_neg)
                    if (a_pos / max(comp_a, 1e-10)) < min_frac or (a_neg / max(comp_a, 1e-10)) < min_frac:
                        continue

                    inter = len(cand_neg & side_neg)
                    iou = inter / float(max(1, len(cand_neg | side_neg)))
                    if iou < 0.42:
                        continue

                    # Clean normal contrast across the loop (upper faces point more +Z than lower faces)
                    up_vals = []
                    dn_vals = []
                    for e in lp_set:
                        lfs = [nf for nf in e.link_faces if nf in comp_set]
                        if len(lfs) == 2:
                            if lfs[0] in cand_pos:
                                up_vals.append(sc_val[lfs[0]])
                                dn_vals.append(sc_val[lfs[1]])
                            else:
                                up_vals.append(sc_val[lfs[1]])
                                dn_vals.append(sc_val[lfs[0]])
                    if not up_vals:
                        continue
                    avg_up = sum(up_vals) / len(up_vals)
                    avg_dn = sum(dn_vals) / len(dn_vals)
                    contrast = avg_up - avg_dn
                    if contrast <= 0.05:
                        continue
                    # Prefer loops sitting right near the true sole/toe equator (avg_mid near -0.08)
                    avg_mid = 0.5 * (avg_up + avg_dn)
                    eq_score = 1.0 - min(1.0, abs(avg_mid - (-0.08)) * 1.4)

                    sc = (
                        iou * 2.20
                        + contrast * 1.35
                        + eq_score * 0.85
                        + (0.90 if not allow_p else 0.0)
                    )
                    if sc > best_score:
                        best_score = sc
                        best_res = (lp_set, cand_pos)

                if best_res[0] is not None and not allow_p:
                    return best_res

            if best_res[0] is not None:
                return best_res

            # Stage 2 Fallback on Foot: Iterative 1-face stair-step / square-bump flattener inside `comp_set`
            s_pos = set(side_pos)
            for _ in range(4):
                changed = False
                for f in list(comp):
                    nbs = [nb for nb, _ in f_adj[f]]
                    if len(nbs) < 3:
                        continue
                    in_p = sum(1 for nb in nbs if nb in s_pos)
                    if (f in s_pos) and in_p <= 1:
                        s_pos.discard(f)
                        changed = True
                    elif (f not in s_pos) and in_p >= len(nbs) - 1:
                        s_pos.add(f)
                        changed = True
                if not changed:
                    break
            s_cuts = {
                e for e in int_set
                for lfs in ([nf for nf in e.link_faces if nf in comp_set],)
                if len(lfs) == 2 and ((lfs[0] in s_pos) ^ (lfs[1] in s_pos))
            }
            if s_cuts and len(_split_inside_comp(s_cuts)) == 2:
                return s_cuts, s_pos
            return None, None

        # === HAND: Snap dorsal/palmar silhouette onto continuous wrist-to-wrist quad edge loop! ===
        # Identify wrist vertices where `rough_cuts` meets the wrist collar `collar_verts`
        v_to_int_e = defaultdict(list)
        for e in int_set:
            v_to_int_e[e.verts[0]].append(e)
            v_to_int_e[e.verts[1]].append(e)

        rough_wrist_hits = [v for e in rough_cuts for v in e.verts if v in collar_verts]
        if len(rough_wrist_hits) < 2:
            return None, None

        # Cluster the two opposite wrist intersection zones (Thumb-side vs Pinky-side)
        # by finding the two farthest wrist-hit vertices!
        best_pair = (rough_wrist_hits[0], rough_wrist_hits[1])
        best_d2 = -1.0
        uniq_hits = list(set(rough_wrist_hits))
        for i in range(len(uniq_hits)):
            for j in range(i + 1, len(uniq_hits)):
                d2 = (self.vert_pos[uniq_hits[i]] - self.vert_pos[uniq_hits[j]]).length_squared
                if d2 > best_d2:
                    best_d2 = d2
                    best_pair = (uniq_hits[i], uniq_hits[j])
        w_a, w_b = best_pair
        if w_a == w_b:
            return None, None

        # Expand 2 edges along the wrist collar around `w_a` and `w_b` to build wrist start/end arcs
        lp_list = list(main_lp)
        n_lp = len(lp_list)
        lp_pos = {v: i for i, v in enumerate(lp_list)}

        def _wrist_arc(v_center, rad=2):
            idx = lp_pos.get(v_center)
            if idx is None or n_lp < 4:
                return {v_center}
            return {lp_list[(idx + k) % n_lp] for k in range(-rad, rad + 1)}

        arc_a = _wrist_arc(w_a, rad=2)
        arc_b = _wrist_arc(w_b, rad=2) - arc_a
        if not arc_a or not arc_b:
            return None, None

        # Stage 1: Exact 0-turn Wrist-to-Wrist Quad Edge Loop Trace (allow_poles=False -> True)!
        best_h_score = -1e18
        best_h_res = (None, None)
        for allow_p in (False, True):
            for va in arc_a:
                for e0 in v_to_int_e.get(va, ()):
                    if e0 not in band_edges:
                        continue
                    cur_e = e0
                    cur_v = e0.verts[1] if e0.verts[0] == va else e0.verts[0]
                    path = [e0]
                    seen_v = {va, cur_v}
                    hit = False
                    for _ in range(700):
                        if cur_v in arc_b:
                            hit = True
                            break
                        if cur_v in collar_verts:
                            break
                        nxt = self._quad_loop_next_edge(cur_e, cur_v, allow_poles=allow_p)
                        if nxt is None or nxt not in int_set:
                            break
                        nv = nxt.verts[1] if nxt.verts[0] == cur_v else nxt.verts[0]
                        if nv in seen_v:
                            break
                        seen_v.add(nv)
                        path.append(nxt)
                        cur_v = nv
                        cur_e = nxt
                    if not hit or len(path) < 6:
                        continue
                    p_set = set(path)
                    parts = _split_inside_comp(p_set)
                    if len(parts) != 2:
                        continue
                    # Match parts against rough (side_pos, side_neg)
                    iou_direct = (
                        len(parts[0] & side_pos) / float(max(1, len(parts[0] | side_pos)))
                        + len(parts[1] & side_neg) / float(max(1, len(parts[1] | side_neg)))
                    ) * 0.5
                    iou_swap = (
                        len(parts[1] & side_pos) / float(max(1, len(parts[1] | side_pos)))
                        + len(parts[0] & side_neg) / float(max(1, len(parts[0] | side_neg)))
                    ) * 0.5
                    if iou_direct >= iou_swap:
                        iou, c_pos, c_neg = iou_direct, parts[0], parts[1]
                    else:
                        iou, c_pos, c_neg = iou_swap, parts[1], parts[0]
                    if iou < 0.52:
                        continue
                    a_p = sum(self.face_areas[f] for f in c_pos)
                    a_n = sum(self.face_areas[f] for f in c_neg)
                    if (a_p / max(comp_a, 1e-10)) < min_frac or (a_n / max(comp_a, 1e-10)) < min_frac:
                        continue
                    sc = iou * 2.5 + (0.85 if not allow_p else 0.0)
                    if sc > best_h_score:
                        best_h_score = sc
                        best_h_res = (p_set, c_pos)
            if best_h_res[0] is not None and not allow_p:
                return best_h_res

        if best_h_res[0] is not None:
            return best_h_res

        # Stage 2: Monotonic Progress-Locked Equatorial Quad-Loop Dijkstra (same smooth equator logic as FOOT!)
        # Trace the ordered rough_cuts chain from w_a -> around all 5 fingers & webbing -> w_b so Dijkstra
        # can NEVER shortcut across the wrist/palm or skip between adjacent fingers!
        r_adj = defaultdict(list)
        for e in rough_cuts:
            r_adj[e.verts[0]].append((e.verts[1], e))
            r_adj[e.verts[1]].append((e.verts[0], e))

        # BFS along rough_cuts from w_a to assign topological distance along the equatorial rim
        r_dist = {w_a: 0}
        rq = deque([w_a])
        while rq:
            cur = rq.popleft()
            cd = r_dist[cur]
            for nb, _ in r_adj.get(cur, ()):
                if nb not in r_dist:
                    r_dist[nb] = cd + 1
                    rq.append(nb)

        max_rd = max(r_dist.values()) if r_dist else 0
        t_prog = {}
        if max_rd >= 4 and w_b in r_dist:
            inv_rd = 1.0 / float(max(r_dist[w_b], max_rd))
            for rv, rd in r_dist.items():
                t_prog[rv] = min(1.0, rd * inv_rd)
            # Propagate progress 2 hops outward into band_edges vertices via multi-source BFS
            b_v_adj = defaultdict(list)
            for e in band_edges:
                b_v_adj[e.verts[0]].append(e.verts[1])
                b_v_adj[e.verts[1]].append(e.verts[0])
            pq_t = deque(t_prog.keys())
            while pq_t:
                cur = pq_t.popleft()
                tc = t_prog[cur]
                for nb in b_v_adj.get(cur, ()):
                    if nb not in t_prog:
                        t_prog[nb] = tc
                        pq_t.append(nb)

        adj = defaultdict(list)
        for e in band_edges:
            u, v = e.verts[0], e.verts[1]
            # Never shortcut across intermediate collar vertices
            if (u in collar_verts and u not in arc_a and u not in arc_b) or (
                v in collar_verts and v not in arc_a and v not in arc_b
            ):
                continue
            # Monotonic equatorial progress barrier: forbids ANY shortcut across the wrist, palm, or finger gaps!
            if t_prog and (u in t_prog) and (v in t_prog):
                if abs(t_prog[u] - t_prog[v]) > 0.16:
                    continue
            pu, pv = self.vert_pos[u], self.vert_pos[v]
            dv = pv - pu
            elen = max(dv.length, 1e-6)
            dh = dv / elen
            lfs = [nf for nf in e.link_faces if nf in comp_set]
            if len(lfs) == 2:
                eq_err = abs(0.5 * (sc_val[lfs[0]] + sc_val[lfs[1]]))
            else:
                eq_err = 0.5
            r_bonus = 0.70 if e in rough_cuts else 1.18
            w = max(1e-5, elen * r_bonus * (0.58 + 1.15 * eq_err))
            adj[u].append((v, e, w, dh))
            adj[v].append((u, e, w, -dh))

        dist = {}
        prev = {}
        pq = []
        tie = 0
        for sv in arc_a:
            dist[(sv, None)] = 0.0
            tie += 1
            heapq.heappush(pq, (0.0, tie, sv, None, None))

        end_st = None
        while pq:
            d, _, u, in_e, in_d = heapq.heappop(pq)
            st = (u, in_e)
            if d > dist.get(st, float("inf")):
                continue
            if u in arc_b and in_e is not None:
                end_st = st
                break
            loop_cont = self._quad_loop_next_edge(in_e, u, allow_poles=False) if in_e is not None else None
            pole_cont = self._quad_loop_next_edge(in_e, u, allow_poles=True) if (in_e is not None and loop_cont is None) else None
            for nv, e, w, dh in adj.get(u, ()):
                if e == in_e:
                    continue
                if e == loop_cont:
                    step_c = w * 0.22
                elif e == pole_cont:
                    step_c = w * 0.52
                else:
                    cos_a = max(-1.0, min(1.0, in_d.dot(dh))) if in_d is not None else 1.0
                    step_c = w * (1.40 + 2.80 * (1.0 - cos_a))
                nd = d + step_c
                nst = (nv, e)
                if nd < dist.get(nst, float("inf")):
                    dist[nst] = nd
                    prev[nst] = (st, e)
                    tie += 1
                    heapq.heappush(pq, (nd, tie, nv, e, dh))

        if end_st is not None:
            p_edges = set()
            cur = end_st
            while cur in prev:
                p_st, e_step = prev[cur]
                p_edges.add(e_step)
                cur = p_st
            parts = _split_inside_comp(p_edges)
            if len(parts) == 2:
                a0 = sum(self.face_areas[f] for f in parts[0])
                a1 = sum(self.face_areas[f] for f in parts[1])
                iou_d = 0.5 * (
                    len(parts[0] & side_pos) / float(max(1, len(parts[0] | side_pos)))
                    + len(parts[1] & side_neg) / float(max(1, len(parts[1] | side_neg)))
                )
                iou_s = 0.5 * (
                    len(parts[1] & side_pos) / float(max(1, len(parts[1] | side_pos)))
                    + len(parts[0] & side_neg) / float(max(1, len(parts[0] | side_neg)))
                )
                if max(iou_d, iou_s) >= 0.52 and (a0 / max(comp_a, 1e-10)) >= min_frac and (a1 / max(comp_a, 1e-10)) >= min_frac:
                    return p_edges, (parts[0] if iou_d >= iou_s else parts[1])

        return None, None

    def _slit_elongated_sock_or_tube(self, comp, comp_set, chart_verts, internal_edges, loops, is_x_sym, plane_x, back_y_sign, is_ao_cap=False):
        """
        Cleanly unroll ANY tubular organic chart (Arm, Leg, Finger, Tail, Horn):
          - Open cylinder (`B >= 2`, e.g. shoulder-to-wrist Arm or hip-to-ankle Leg):
            1 razor-straight seam along the hidden underside (arms) or inner-thigh/back (legs)!
          - Deep capped sock (`B == 1`, e.g. detached Finger, Arm without wrist cut, Leg without ankle cut):
            1 razor-straight longitudinal seam from collar to tip along the hidden side —
            ELIMINATES crushed circular bullseye pancakes 100%!
        Returns set of seam edges (or empty set if chart is a shallow disk/ear that needs no slit).
        """
        if not loops or not internal_edges:
            return set()

        # Compute loop info: (perimeter, centroid, loop_verts)
        l_infos = []
        for lp in loops:
            if len(lp) < 3:
                continue
            perim = sum((self.vert_pos[lp[(k + 1) % len(lp)]] - self.vert_pos[lp[k]]).length for k in range(len(lp)))
            c = Vector((0.0, 0.0, 0.0))
            for v in lp:
                c += self.vert_pos[v]
            c *= (1.0 / len(lp))
            l_infos.append((perim, c, lp))
        if not l_infos:
            return set()
        l_infos.sort(key=lambda it: it[0], reverse=True)

        # Case A: Open-ended cylinder (B >= 2 major open rims, e.g. Arm sleeve or Leg sleeve!)
        if len(l_infos) >= 2 and l_infos[1][0] >= l_infos[0][0] * 0.22:
            # Pick the two rims furthest apart in 3D space
            best_pair = (0, 1)
            best_sep = -1.0
            for i in range(min(4, len(l_infos))):
                for j in range(i + 1, min(4, len(l_infos))):
                    d = (l_infos[i][1] - l_infos[j][1]).length
                    if d > best_sep:
                        best_sep = d
                        best_pair = (i, j)
            i0, i1 = best_pair
            c0, lp0 = l_infos[i0][1], l_infos[i0][2]
            c1, lp1 = l_infos[i1][1], l_infos[i1][2]
            ax = (c1 - c0)
            ax_hat = ax.normalized() if ax.length > 1e-6 else Vector((0.0, 0.0, 1.0))
            c_mid = (c0 + c1) * 0.5

            # Choose hidden seam direction perpendicular to tube axis!
            if abs(ax_hat.x) > abs(ax_hat.z) * 0.70:
                # Horizontal/diagonal limb (Arm): hide seam UNDERNEATH (-Z) and slightly back
                raw_hide = Vector((0.0, 0.35 * back_y_sign, -0.94))
            else:
                # Vertical limb (Leg / Torso): hide seam on INNER-MEDIAL side (toward plane_x) + back
                if abs(c_mid.x - plane_x) > self.span_x * 0.06:
                    sx = -1.0 if c_mid.x > plane_x else 1.0
                    raw_hide = Vector((sx * 0.82, back_y_sign * 0.58, 0.0))
                else:
                    raw_hide = Vector((0.0, back_y_sign, 0.0))
            hide_dir = raw_hide - ax_hat * raw_hide.dot(ax_hat)
            hide_dir = hide_dir.normalized() if hide_dir.length > 1e-6 else Vector((0.0, back_y_sign, 0.0))

            def _hidden_arc(lp_verts, lc):
                ordered = sorted(set(lp_verts), key=lambda v: (self.vert_pos[v] - lc).dot(hide_dir), reverse=True)
                return ordered[:max(2, min(len(ordered), int(math.ceil(len(ordered) * 0.36))))]

            cand_0 = _hidden_arc(lp0, c0)
            cand_1 = _hidden_arc(lp1, c1)
            side_nrm = ax_hat.cross(hide_dir)
            if side_nrm.length < 1e-6:
                side_nrm = Vector((0.0, 1.0, 0.0))
            path = self._connect_collar_loops_straight(
                internal_edges,
                cand_0,
                cand_1,
                prefer_dir=hide_dir,
                ref_center=c_mid,
                local_mid_y=c_mid.y,
                max_steps=96,
                align_normal=side_nrm,
                align_point=c_mid,
            )
            if not path:
                v0 = max(lp0, key=lambda v: (self.vert_pos[v] - c0).dot(hide_dir))
                v1 = max(lp1, key=lambda v: (self.vert_pos[v] - c1).dot(hide_dir))
                path = self._directed_seam_path(internal_edges, [v0], [v1], prefer_dir=hide_dir, ref_center=c_mid)
            return set(path)

        # Case B: Single open rim (B == 1) -> ONLY slit truly deep tubular socks (whole uncut limbs, long fingers, tails!)
        # Detached ears, nose bumps, and recessed mouth/eye pockets are shallow double-sided flaps that
        # unwrap cleanly with MINIMUM_STRETCH (SLIM) and MUST NEVER get a rim-peeling slit!
        perim, c_col, main_lp = l_infos[0]
        r_col = max(perim / (2.0 * math.pi), 1e-5)
        comp_a = sum(self.face_areas[f] for f in comp)
        constriction = (4.0 * math.pi * comp_a) / max(perim * perim, 1e-10)

        g_dist = self._compute_geodesic_from_verts(internal_edges, main_lp)
        if not g_dist:
            return set()
        v_tip = max(g_dist.keys(), key=lambda v: g_dist[v])
        depth_ratio = g_dist[v_tip] / r_col
        euc_ratio = (self.vert_pos[v_tip] - c_col).length / r_col

        min_depth = 2.80 if is_ao_cap else 2.15
        min_const = 2.80 if is_ao_cap else 2.35
        min_euc = 2.20 if is_ao_cap else 1.65
        if depth_ratio < min_depth or constriction < min_const or euc_ratio < min_euc:
            return set()

        ax = self.vert_pos[v_tip] - c_col
        ax_hat = ax.normalized() if ax.length > 1e-6 else Vector((0.0, 0.0, 1.0))
        c_mid = (c_col + self.vert_pos[v_tip]) * 0.5

        if abs(ax_hat.x) > abs(ax_hat.z) * 0.70:
            raw_hide = Vector((0.0, 0.35 * back_y_sign, -0.94))
        elif abs(c_mid.x - plane_x) > self.span_x * 0.06:
            sx = -1.0 if c_mid.x > plane_x else 1.0
            raw_hide = Vector((sx * 0.80, back_y_sign * 0.60, 0.0))
        else:
            raw_hide = Vector((0.0, back_y_sign, 0.0))
        hide_dir = raw_hide - ax_hat * raw_hide.dot(ax_hat)
        hide_dir = hide_dir.normalized() if hide_dir.length > 1e-6 else Vector((0.0, back_y_sign, 0.0))

        v_start = max(main_lp, key=lambda v: (self.vert_pos[v] - c_col).dot(hide_dir))
        if v_start == v_tip:
            return set()
        avoid_rim = set(main_lp) - {v_start}
        path = self._directed_seam_path(
            internal_edges, [v_start], [v_tip], prefer_dir=hide_dir, ref_center=c_mid, avoid_rim_verts=avoid_rim
        )
        return set(path)

    def _detect_full_body_tips(self):
        """
        Detect whether this organic shell is a branched Full Character / Creature Body
        (4-5+ major elongated extremities like Head, Left/Right Arms, Left/Right Legs)
        rather than a single head, single limb, or flat hand.
        Uses opposite-X-safe NMS so standing feet close together NEVER merge into one tip!
        Returns `(tips_list, g_core_dict)` (or `([], {})` if NOT a full body).
        """
        if len(self.faces) < 350 or not self.vert_pos:
            return [], {}
        _, (s0, s1, s2), _ = self._pca_axes_of_verts(self.vert_pos.keys())
        if (s2 / max(s1, 1e-6)) < 0.24 and (self.span_z < self.diag * 0.45):
            return [], {}

        core_pt = Vector((self.mid_x, self.mid_y, self.mid_z + self.span_z * 0.06))
        v_core = min(self.vert_pos.keys(), key=lambda v: (self.vert_pos[v] - core_pt).length_squared)
        p_core = self.vert_pos[v_core]

        all_int_edges = [e for e, _, _ in self.manifold]
        g_dist = self._compute_geodesic_from_verts(all_int_edges, [v_core])
        if not g_dist:
            return [], {}
        max_g = max(g_dist.values())
        if max_g <= 1e-6:
            return [], {}

        # Find raw local geodesic maxima with small separation so close standing feet NEVER suppress each other
        raw_tips = self._find_geodesic_tips(
            set(self.vert_pos.keys()),
            all_int_edges,
            g_dist,
            min_frac=0.40,
            sep_dist=max(1e-4, self.diag * 0.07),
            ring_rad=3,
        )

        # Keep ONLY true far-out extremities (Euclidean distance from torso core >= 0.26 * diag),
        # merging two tips on the SAME X-side within 0.16 * diag (e.g. 5 fingers on the same hand -> 1 Hand tip!)
        # while NEVER merging opposite-X tips (Left Foot vs Right Foot)!
        plane_x = 0.0 if abs(self.mid_x) <= self.diag * 0.015 else self.mid_x
        same_side_sep2 = (self.diag * 0.16) ** 2
        opp_side_sep2 = (self.diag * 0.06) ** 2
        min_core_euc = self.diag * 0.26

        tips = []
        for tv in raw_tips:
            pt = self.vert_pos[tv]
            if (pt - p_core).length < min_core_euc:
                continue
            dx_t = pt.x - plane_x
            conflict = False
            for existing in tips:
                pe = self.vert_pos[existing]
                dx_e = pe.x - plane_x
                opp_sides = (dx_t * dx_e < 0.0) and (abs(dx_t) > self.diag * 0.03) and (abs(dx_e) > self.diag * 0.03)
                d2 = (pt - pe).length_squared
                if d2 < (opp_side_sep2 if opp_sides else same_side_sep2):
                    conflict = True
                    break
            if not conflict:
                tips.append(tv)

        if len(tips) < 4:
            return [], {}

        z_vals = [self.vert_pos[v].z for v in tips]
        x_vals = [self.vert_pos[v].x for v in tips]
        if (max(z_vals) - min(z_vals)) < self.span_z * 0.55 and (max(x_vals) - min(x_vals)) < self.span_x * 0.60:
            return [], {}

        _, _, _, open_lps, _, B_all = self.analyze_chart(self.faces, set())
        if B_all == 1 and len(open_lps) == 1:
            g_open = self._compute_geodesic_from_verts(all_int_edges, open_lps[0])
            if g_open:
                max_go = max(g_open.values())
                open_tips = self._find_geodesic_tips(
                    set(self.vert_pos.keys()), all_int_edges, g_open,
                    min_frac=0.45, sep_dist=max(1e-4, max_go * 0.12), ring_rad=2,
                )
                if len(open_tips) >= 4 and (s2 / max(s1, 1e-6)) <= 0.62:
                    return [], {}

        return tips, g_dist

    def _connect_collar_loops_straight(
        self,
        internal_edges,
        cand_a,
        cand_b,
        prefer_dir,
        ref_center,
        local_mid_y,
        max_steps=56,
        align_normal=None,
        align_point=None,
    ):
        """
        Connect two torso collar loops (`cand_a` -> `cand_b`, e.g. Armhole Top -> Neck Side,
        Armpit -> Outer Hip, or Left Hip -> Right Hip) along the STRAIGHTEST anatomical crease:
          1. Pass 1: Exact 0-turn topological quad edge loop (`allow_poles=False`, then `allow_poles=True`).
             Scores all direct straight quad loops by alignment with `prefer_dir`, proximity to
             `local_mid_y` (NOT global whole-body `self.mid_y`!), and short clean length!
          2. Pass 2: Multi-source -> multi-target quad-loop-locked Dijkstra across the entire
             eligible arcs `cand_a` -> `cand_b` (strongly prefers straight quad loops over jogs).
        """
        if not internal_edges or not cand_a or not cand_b:
            return []
        int_set = internal_edges if isinstance(internal_edges, set) else set(internal_edges)
        set_a = set(cand_a)
        set_b = set(cand_b)
        if set_a & set_b:
            return []

        v_edges = defaultdict(list)
        for e in int_set:
            v_edges[e.verts[0]].append(e)
            v_edges[e.verts[1]].append(e)

        p_hat = prefer_dir.normalized() if (prefer_dir is not None and prefer_dir.length > 1e-6) else Vector((0.0, 0.0, 1.0))
        a_nrm = align_normal.normalized() if (align_normal is not None and align_normal.length > 1e-6) else Vector((0.0, 1.0, 0.0))
        a_pt = align_point if align_point is not None else Vector((ref_center.x, local_mid_y, ref_center.z))
        norm_y = max(self.span_y * 0.35, 1e-4)
        norm_d = max(self.diag * 0.25, 1e-4)

        def _plane_dev(pt):
            return abs((pt - a_pt).dot(a_nrm))

        best_path = None
        best_score = float("inf")

        for allow_p in (False, True):
            for va in cand_a:
                for e0 in v_edges.get(va, ()):
                    cur_e = e0
                    cur_v = e0.verts[1] if e0.verts[0] == va else e0.verts[0]
                    path = [e0]
                    path_verts = [va, cur_v]
                    seen_v = {va, cur_v}
                    hit = False
                    for _ in range(max_steps):
                        if cur_v in set_b:
                            hit = True
                            break
                        if cur_v in set_a:
                            break
                        nxt = self._quad_loop_next_edge(cur_e, cur_v, allow_poles=allow_p)
                        if nxt is None or nxt not in int_set:
                            break
                        nv = nxt.verts[1] if nxt.verts[0] == cur_v else nxt.verts[0]
                        if nv in seen_v:
                            break
                        seen_v.add(nv)
                        path.append(nxt)
                        path_verts.append(nv)
                        cur_v = nv
                        cur_e = nxt
                    if hit and path:
                        # Score: lower is better (centered on local_mid_y + high alignment with prefer_dir + short!)
                        tot_len = sum((self.vert_pos[e.verts[1]] - self.vert_pos[e.verts[0]]).length for e in path)
                        avg_y_dev = sum(_plane_dev(self.vert_pos[v]) for v in path_verts) / float(len(path_verts))
                        avg_proj = sum((self.vert_pos[v] - ref_center).dot(p_hat) for v in path_verts) / float(len(path_verts))
                        avg_ao = (sum(self.edge_ao.get(e, 0.0) for e in path) / float(len(path))) if self.use_ao_seams else 0.0
                        sc = (
                            (avg_y_dev / norm_y) * 2.8
                            - (avg_proj / norm_d) * 1.6
                            - avg_ao * 0.45
                            + (tot_len / norm_d) * 0.75
                            + (0.35 if allow_p else 0.0)
                        )
                        if sc < best_score:
                            best_score = sc
                            best_path = path
            if best_path is not None and not allow_p:
                return best_path

        if best_path is not None:
            return best_path

        # Pass 2: Multi-source -> multi-target Dijkstra with local_mid_y & strong quad-loop lock!
        adj = defaultdict(list)
        for e in int_set:
            u, v = e.verts[0], e.verts[1]
            pu, pv = self.vert_pos[u], self.vert_pos[v]
            dv = pv - pu
            elen = max(dv.length, 1e-6)
            dh = dv / elen
            mid = (pu + pv) * 0.5
            y_pen = 1.0 + 3.2 * (_plane_dev(mid) / norm_y)
            proj = (mid - ref_center).dot(p_hat) / norm_d
            dir_pen = (2.5 + 3.0 * abs(proj)) if proj < 0.0 else max(0.40, 1.0 - 0.45 * min(1.2, proj))
            ao_pen = max(0.20, 1.0 - 0.80 * self.edge_ao.get(e, 0.0)) if self.use_ao_seams else 1.0
            cost = max(1e-5, elen * y_pen * dir_pen * ao_pen * self._edge_zone_multiplier(e))
            adj[u].append((v, e, cost, dh))
            adj[v].append((u, e, cost, -dh))

        dist = {}
        prev = {}
        pq = []
        tie = 0
        for sv in cand_a:
            p = self.vert_pos[sv]
            init_c = (_plane_dev(p) / norm_y) * 0.15 * norm_d
            dist[(sv, None)] = init_c
            tie += 1
            heapq.heappush(pq, (init_c, tie, sv, None, None))

        end_st = None
        while pq:
            d, _, u, in_e, in_dir = heapq.heappop(pq)
            st = (u, in_e)
            if d > dist.get(st, float("inf")):
                continue
            if u in set_b and in_e is not None:
                end_st = st
                break
            loop_cont = self._quad_loop_next_edge(in_e, u, allow_poles=False) if in_e is not None else None
            for nv, e, w, dh in adj.get(u, ()):
                if e == in_e:
                    continue
                if e == loop_cont:
                    nd = d + w * 0.36
                else:
                    turn_pen = w * 2.1 * (1.0 - max(-1.0, min(1.0, in_dir.dot(dh)))) if in_dir is not None else 0.0
                    nd = d + w + turn_pen
                nst = (nv, e)
                if nd < dist.get(nst, float("inf")):
                    dist[nst] = nd
                    prev[nst] = (st, e)
                    tie += 1
                    heapq.heappush(pq, (nd, tie, nv, e, dh))

        if end_st is None:
            return []
        out = []
        cur = end_st
        while cur in prev:
            p_st, e_step = prev[cur]
            out.append(e_step)
            cur = p_st
        return out

    def _decompose_full_body_cuts(
        self,
        is_x_sym,
        plane_x,
        back_y_sign,
        tips,
        g_core,
        torso_mode="FRONT_BACK",
        split_distal=True,
        mid_limb=False,
    ):
        """
        Studio-grade Full-Body Anatomical Decomposition strictly along Compact Cross-Sectional
        Closed Quad Edge Loops:
          1. Separates Head at Neck, Arms at Shoulders + true perpendicular Wrists,
             Legs at Hips + true HORIZONTAL Ankles (NEVER cutting across the middle of the foot!).
          2. Enforces Left/Right X-symmetry so arms, hands, legs, and feet match cleanly!
          3. Splits the remaining Torso cleanly into upright Front Torso & Back Torso via
             0-turn straight quad-loop Shoulder creases, Side-Flank seams, and a single clean Crotch seam!
          4. Explicitly tags `known_hands`, `known_feet`, and `head_faces` so hands ALWAYS get
             clean Dorsal/Palmar clamshell cuts between all fingers, feet get Top/Sole cuts from
             the ankle down, and internal cavity detection stays cleanly inside the head!
        Returns `(body_cuts_set, detached_count, known_hands_list, known_feet_list, head_faces_set, neck_faces_set)`.
        """
        f_adj = defaultdict(list)
        for e, f0, f1 in self.manifold:
            f_adj[f0].append((f1, e))
            f_adj[f1].append((f0, e))

        tip_faces = []
        for tv in tips:
            tf = next((f for f in tv.link_faces if f in self.face_set), None)
            if tf is not None:
                tip_faces.append((tv, tf))
        if len(tip_faces) < 3:
            return set(), 0, [], [], set(), set()

        max_g_core = max(g_core.values()) if g_core else max(self.diag, 1e-4)
        max_side_f = max(32, int(len(self.faces) * 0.36))
        if len(self.faces) <= 30000:
            seed_edges = [e for e, _, _ in self.manifold]
        else:
            seed_edges = [
                e for e, _, _ in self.manifold
                if self.edge_ao.get(e, 0.0) >= 0.12 or self.dihedral.get(e, 0.0) >= math.radians(8.0)
            ]

        tip_loops = defaultdict(list)  # tip_idx -> list of (area_frac, perim, mean_ao, used_pole, reg, loop_set)
        seen_sigs = set()

        for allow_p in (False, True):
            if allow_p and all(len(tip_loops[ti]) >= 3 for ti in range(len(tip_faces))):
                break
            traced = set()
            p_seeds = (
                seed_edges
                if not allow_p
                else [
                    e for e in seed_edges
                    if self.edge_ao.get(e, 0.0) >= 0.16
                    or (self.is_concave.get(e, False) and self.dihedral.get(e, 0.0) >= math.radians(10.0))
                ]
            )
            for e0 in p_seeds:
                if e0 in traced:
                    continue
                loop_list, is_closed = self._trace_closed_quad_loop(e0, max_steps=260, allow_poles=allow_p)
                if (not allow_p) or is_closed:
                    traced.update(loop_list)
                else:
                    traced.add(e0)
                if not is_closed or len(loop_list) < 6:
                    continue
                sig = frozenset(loop_list)
                if sig in seen_sigs:
                    continue
                seen_sigs.add(sig)
                loop_set = set(loop_list)
                if self.protect_faces and any(any(f in self.protect_faces for f in e.link_faces) for e in loop_set):
                    continue

                perim = sum((self.vert_pos[e.verts[1]] - self.vert_pos[e.verts[0]]).length for e in loop_set)
                if perim <= 1e-6 or perim > self.diag * 0.44:
                    continue
                if g_core:
                    l_gvals = [g_core.get(v, 0.0) for e in loop_set for v in e.verts]
                    if l_gvals and (max(l_gvals) - min(l_gvals)) > max_g_core * 0.22:
                        continue

                reg = self._bounded_loop_split(loop_set, f_adj, max_side_f)
                if reg is None or len(reg) < 8:
                    continue
                if reg & self.protect_faces:
                    continue

                hit_tips = [ti for ti, (_, tf) in enumerate(tip_faces) if tf in reg]
                if len(hit_tips) != 1:
                    continue

                reg_a = sum(self.face_areas[f] for f in reg)
                area_frac = reg_a / max(self.total_area, 1e-10)
                if not (0.008 <= area_frac <= 0.30):
                    continue
                constriction = (4.0 * math.pi * reg_a) / max(perim * perim, 1e-10)
                if constriction < 1.25:
                    continue

                mean_ao = sum(self.edge_ao.get(e, 0.0) for e in loop_set) / float(len(loop_set))
                tip_loops[hit_tips[0]].append((area_frac, perim, mean_ao, allow_p, reg, loop_set))

        if not tip_loops:
            return set(), 0, [], [], set(), set()

        def _loop_plane_stats(loop_set):
            lvs = list({v for e in loop_set for v in e.verts})
            c, _, (_, _, n_lp) = self._pca_axes_of_verts(lvs)
            zs = [self.vert_pos[v].z for v in lvs]
            return c, n_lp, min(zs), max(zs)

        body_cuts = set()
        root_regs = {}    # tip_idx -> (kind, reg_faces, loop_set)
        distal_regs = {}  # tip_idx -> (kind, reg_faces, loop_set)
        head_only_regs = {}  # tip_idx -> upper head faces strictly above under-chin cut
        neck_faces = set()
        detached_cnt = 0

        for ti, cand_list in tip_loops.items():
            tv = tip_faces[ti][0]
            tp = self.vert_pos[tv]
            z_norm = (tp.z - self.min_z) / max(self.span_z, 1e-4)
            x_off = abs(tp.x - plane_x) / max(self.span_x, 1e-4)

            if z_norm >= 0.78 and x_off <= 0.18:
                kind = "HEAD"
            elif z_norm <= 0.25:
                kind = "LEG"
            else:
                kind = "ARM"

            pure_list = [it for it in cand_list if not it[3]]
            pool = pure_list if pure_list else cand_list
            if not pool:
                continue
            pool.sort(key=lambda it: it[0], reverse=True)

            if kind == "HEAD":
                # Gather ONLY genuinely flat, horizontal neck rings (rejects any loop dipping down the sternum/cleavage!)
                def _gather_head_rings(src_list, max_z_dip_ratio=0.22):
                    rings = []
                    for it in src_list:
                        lc, lp_n, lz0, lz1 = _loop_plane_stats(it[5])
                        if abs(lp_n.z) >= 0.72 and (lz1 - lz0) <= it[1] * max_z_dip_ratio:
                            rings.append((lc.z, it, lc, lz0, lz1))
                    rings.sort(key=lambda r: r[0])  # lowest Z -> highest Z
                    return rings

                h_rings = _gather_head_rings(pool, max_z_dip_ratio=0.22)
                if len(h_rings) < 2 and len(cand_list) > len(pool):
                    h_rings = _gather_head_rings(cand_list, max_z_dip_ratio=0.22)
                if not h_rings:
                    h_rings = _gather_head_rings(pool, max_z_dip_ratio=0.32)

                # Locate narrowest neck waist strictly below the cranium/crown (pure geometric min perimeter!)
                neck_band = [
                    r for r in h_rings
                    if (0.04 <= r[1][0] <= 0.24) and (r[0] < tp.z - self.span_z * 0.06)
                ]
                if not neck_band:
                    neck_band = [r for r in h_rings if 0.04 <= r[1][0] <= 0.24]

                if neck_band:
                    waist_r = min(neck_band, key=lambda r: r[1][1])
                    w_idx = h_rings.index(waist_r)
                    p_min = waist_r[1][1]
                    w_af = waist_r[1][0]
                    w_z = waist_r[0]
                    r_neck = max(p_min / (2.0 * math.pi), 1e-5)

                    # Walk strictly DOWNWARD from waist -> Base of Neck / Clavicle ring (never dips onto sternum!)
                    base_r = waist_r
                    for j in range(w_idx - 1, -1, -1):
                        cand_r = h_rings[j]
                        c_af, c_perim = cand_r[1][0], cand_r[1][1]
                        c_lz0 = cand_r[3]
                        if c_perim > p_min * 1.30 or c_af > w_af + 0.04 or c_lz0 < w_z - r_neck * 2.2:
                            break
                        if base_r[1][4].issubset(cand_r[1][4]):
                            base_r = cand_r

                    # Single clean cut strictly at the clavicle / base of neck (zero upper neck seam!)
                    root_regs[ti] = ("HEAD", base_r[1][4], base_r[1][5])
                    head_only_regs[ti] = base_r[1][4]
                    body_cuts.update(base_r[1][5])
                    detached_cnt += 1
                else:
                    neck_cands = [it for it in pool if 0.04 <= it[0] <= 0.26] or pool[:3]
                    best_root = min(neck_cands, key=lambda it: it[1] * (1.0 - 0.25 * it[2]))
                    root_regs[ti] = ("HEAD", best_root[4], best_root[5])
                    head_only_regs[ti] = best_root[4]
                    body_cuts.update(best_root[5])
                    detached_cnt += 1
            elif kind == "ARM":
                arm_cands = [it for it in pool if 0.04 <= it[0] <= 0.20]
                if not arm_cands:
                    arm_cands = pool[:3]
                max_af = arm_cands[0][0]
                top_band = [it for it in arm_cands if it[0] >= max_af * 0.76]
                ao_w_a = 0.90 if self.use_ao_seams else 0.0
                best_root = max(top_band, key=lambda it: (it[0] / max(max_af, 1e-6)) * 0.65 + it[2] * ao_w_a - (it[1] / self.diag) * 0.5)
                root_regs[ti] = ("ARM", best_root[4], best_root[5])
                body_cuts.update(best_root[5])
                detached_cnt += 1

                c_sh, _, _, _ = _loop_plane_stats(best_root[5])
                arm_vec = tp - c_sh
                arm_len = max(arm_vec.length, 1e-4)
                arm_hat = arm_vec / arm_len
                arm_af = best_root[0]

                if split_distal:
                    def _find_wrist_in(src_pool):
                        cands = []
                        for it in src_pool:
                            if not ((0.04 * arm_af) <= it[0] <= (0.55 * arm_af) and it[4].issubset(best_root[4])):
                                continue
                            lc, lp_n, _, _ = _loop_plane_stats(it[5])
                            t_along = (lc - c_sh).dot(arm_hat) / arm_len
                            if abs(lp_n.dot(arm_hat)) >= 0.45 and (0.45 <= t_along <= 0.92):
                                cands.append((it, t_along))
                        return cands

                    w_cands = _find_wrist_in(pool)
                    if not w_cands and len(cand_list) > len(pool):
                        w_cands = _find_wrist_in(cand_list)
                    if w_cands:
                        best_w = min(w_cands, key=lambda pair: pair[0][1])[0]
                        distal_regs[ti] = ("HAND", best_w[4], best_w[5])
                        body_cuts.update(best_w[5])
                        detached_cnt += 1

                if mid_limb:
                    # Clean perpendicular ELBOW ring halfway down the arm
                    hand_reg = distal_regs[ti][1] if ti in distal_regs else set()
                    elb_cands = []
                    for it in pool:
                        if not (it[4].issubset(best_root[4]) and (not hand_reg or hand_reg.issubset(it[4]))):
                            continue
                        lc, lp_n, _, _ = _loop_plane_stats(it[5])
                        t_along = (lc - c_sh).dot(arm_hat) / arm_len
                        if abs(lp_n.dot(arm_hat)) >= 0.55 and (0.32 <= t_along <= 0.56):
                            elb_cands.append((abs(t_along - 0.44), it))
                    if elb_cands:
                        best_elb = min(elb_cands, key=lambda pair: pair[0])[1]
                        body_cuts.update(best_elb[5])
                        detached_cnt += 1
            else:  # LEG
                leg_cands = [it for it in pool if 0.08 <= it[0] <= 0.29]
                if not leg_cands:
                    leg_cands = pool[:3]
                max_af = leg_cands[0][0]
                top_band = [it for it in leg_cands if it[0] >= max_af * 0.80]
                ao_w_l = 0.55 if self.use_ao_seams else 0.0
                best_root = max(top_band, key=lambda it: (it[0] / max(max_af, 1e-6)) * 0.85 + it[2] * ao_w_l)
                root_regs[ti] = ("LEG", best_root[4], best_root[5])
                body_cuts.update(best_root[5])
                detached_cnt += 1

                leg_zs = [self.vert_pos[v].z for f in best_root[4] for v in f.verts if v in self.vert_pos]
                leg_z0 = min(leg_zs) if leg_zs else self.min_z
                leg_z1 = max(leg_zs) if leg_zs else self.max_z
                leg_z_span = max(leg_z1 - leg_z0, 1e-4)
                leg_af = best_root[0]

                if split_distal:
                    def _find_ankle_in(src_pool):
                        cands = []
                        for it in src_pool:
                            if not ((0.04 * leg_af) <= it[0] <= (0.36 * leg_af) and it[4].issubset(best_root[4])):
                                continue
                            lc, lp_n, lz_min, lz_max = _loop_plane_stats(it[5])
                            z_rel = (lc.z - leg_z0) / leg_z_span
                            if (
                                abs(lp_n.z) >= 0.62
                                and (lz_max - lz_min) <= it[1] * 0.30
                                and lz_min >= leg_z0 + leg_z_span * 0.032
                                and (0.055 <= z_rel <= 0.28)
                            ):
                                cands.append((it, z_rel))
                        return cands

                    a_cands = _find_ankle_in(pool)
                    if not a_cands and len(cand_list) > len(pool):
                        a_cands = _find_ankle_in(cand_list)
                    if a_cands:
                        best_a = min(a_cands, key=lambda pair: pair[0][1] * (1.0 + 0.35 * pair[1]))[0]
                        distal_regs[ti] = ("FOOT", best_a[4], best_a[5])
                        body_cuts.update(best_a[5])
                        detached_cnt += 1

                if mid_limb:
                    # Clean horizontal KNEE ring separating Thigh and Calf
                    foot_reg = distal_regs[ti][1] if ti in distal_regs else set()
                    knee_cands = []
                    for it in pool:
                        if not (it[4].issubset(best_root[4]) and (not foot_reg or foot_reg.issubset(it[4]))):
                            continue
                        lc, lp_n, lz_min, lz_max = _loop_plane_stats(it[5])
                        z_rel = (lc.z - leg_z0) / leg_z_span
                        if abs(lp_n.z) >= 0.65 and (lz_max - lz_min) <= it[1] * 0.28 and (0.40 <= z_rel <= 0.62):
                            knee_cands.append((abs(z_rel - 0.51), it))
                    if knee_cands:
                        best_k = min(knee_cands, key=lambda pair: pair[0])[1]
                        body_cuts.update(best_k[5])
                        detached_cnt += 1

        # Mirror any missing Left/Right limb root or distal loop across X for 100% anatomical symmetry!
        if is_x_sym and root_regs:
            claimed_roots = set()
            for _, reg, _ in root_regs.values():
                claimed_roots.update(reg)
            for ti, (kind, reg, lp) in list(root_regs.items()):
                if kind == "HEAD":
                    continue
                mreg = self._mirror_face_region_x(reg, plane_x)
                if len(mreg) < max(8, int(len(reg) * 0.60)):
                    continue
                if (len(mreg & claimed_roots) / float(max(1, len(mreg)))) < 0.45:
                    s_reg, s_lp = self._snap_region_to_clean_edge_loop(
                        mreg, f_adj, mode="MIRROR", exclude_faces=claimed_roots,
                        min_area_frac=0.02, max_area_frac=0.30,
                    )
                    if s_reg is not None and s_lp is not None:
                        root_regs[-(ti + 1)] = (kind, s_reg, s_lp)
                        body_cuts.update(s_lp)
                        claimed_roots.update(s_reg)
                        detached_cnt += 1
                        if ti in distal_regs:
                            dkind, dreg, _ = distal_regs[ti]
                            mdreg = self._mirror_face_region_x(dreg, plane_x)
                            sd_reg, sd_lp = self._snap_region_to_clean_edge_loop(
                                mdreg, f_adj, mode="MIRROR", min_area_frac=0.004, max_area_frac=0.14,
                            )
                            if sd_reg is not None and sd_lp is not None:
                                distal_regs[-(ti + 1)] = (dkind, sd_reg, sd_lp)
                                body_cuts.update(sd_lp)
                                detached_cnt += 1

        # Also mirror any distal wrist/ankle cut that was found on only one side even if both arms/legs were in root_regs!
        if is_x_sym and distal_regs:
            claimed_distal = set()
            for _, dreg, _ in distal_regs.values():
                claimed_distal.update(dreg)
            for ti, (dkind, dreg, _) in list(distal_regs.items()):
                mdreg = self._mirror_face_region_x(dreg, plane_x)
                if len(mdreg) < max(8, int(len(dreg) * 0.55)):
                    continue
                if (len(mdreg & claimed_distal) / float(max(1, len(mdreg)))) < 0.45:
                    sd_reg, sd_lp = self._snap_region_to_clean_edge_loop(
                        mdreg, f_adj, mode="MIRROR", exclude_faces=claimed_distal,
                        min_area_frac=0.004, max_area_frac=0.14,
                    )
                    if sd_reg is not None and sd_lp is not None:
                        distal_regs[-(abs(ti) + 101)] = (dkind, sd_reg, sd_lp)
                        body_cuts.update(sd_lp)
                        claimed_distal.update(sd_reg)
                        detached_cnt += 1

        known_hands = [reg for dkind, reg, _ in distal_regs.values() if dkind == "HAND"]
        known_feet = [reg for dkind, reg, _ in distal_regs.values() if dkind == "FOOT"]
        head_faces = set()
        for ti, (kind, reg, _) in root_regs.items():
            if kind == "HEAD":
                head_faces.update(head_only_regs.get(ti, reg))

        # Split remaining central Torso cleanly into Front Torso & Back Torso via straight 0-turn garment seams!
        claimed_limbs = set()
        for _, reg, _ in root_regs.values():
            claimed_limbs.update(reg)
        torso_faces = [f for f in self.faces if f not in claimed_limbs]
        if len(torso_faces) >= 40 and len(root_regs) >= 3:
            t_charts = self.charts_from_cuts(body_cuts)
            torso_cand = [c for c in t_charts if not (set(c) & claimed_limbs)]
            if torso_cand:
                torso_comp = max(torso_cand, key=len)
                t_set, t_verts, t_int, t_loops, _, t_B = self.analyze_chart(torso_comp, body_cuts)
                if t_B >= 3 and t_int:
                    t_pts = [self.vert_pos[v] for v in t_verts if v in self.vert_pos]
                    if not t_pts:
                        return body_cuts, detached_cnt, known_hands, known_feet, head_faces, neck_faces
                    tz0 = min(p.z for p in t_pts)
                    tz1 = max(p.z for p in t_pts)
                    tz_mid = 0.5 * (tz0 + tz1)
                    tx_span = max(max(p.x for p in t_pts) - min(p.x for p in t_pts), 1e-4)

                    neck_lp = None
                    arm_l = arm_r = None
                    hip_l = hip_r = None
                    for lp in t_loops:
                        if len(lp) < 4:
                            continue
                        lc = Vector((0.0, 0.0, 0.0))
                        for v in lp:
                            lc += self.vert_pos[v]
                        lc *= (1.0 / len(lp))
                        if lc.z >= tz_mid:
                            if abs(lc.x - plane_x) <= tx_span * 0.22:
                                if neck_lp is None or lc.z > neck_lp[0].z:
                                    neck_lp = (lc, lp)
                            elif lc.x > plane_x:
                                if arm_l is None or len(lp) > len(arm_l[1]):
                                    arm_l = (lc, lp)
                            else:
                                if arm_r is None or len(lp) > len(arm_r[1]):
                                    arm_r = (lc, lp)
                        else:
                            if lc.x >= plane_x:
                                if hip_l is None or len(lp) > len(hip_l[1]):
                                    hip_l = (lc, lp)
                            else:
                                if hip_r is None or len(lp) > len(hip_r[1]):
                                    hip_r = (lc, lp)

                    def _arc_candidates(lp_verts, lc, side_x_sign, mode_arc):
                        """Select top 40% candidate vertices along the requested ridge/side arc using loop's OWN Y center!"""
                        if not lp_verts:
                            return []
                        l_ys = [self.vert_pos[v].y for v in lp_verts]
                        l_yspan = max(max(l_ys) - min(l_ys), 1e-4)
                        l_zs = [self.vert_pos[v].z for v in lp_verts]
                        l_zspan = max(max(l_zs) - min(l_zs), 1e-4)

                        def _sc(v):
                            p = self.vert_pos[v]
                            y_dev = abs(p.y - lc.y) / l_yspan
                            x_out = ((p.x - plane_x) * side_x_sign) / max(tx_span, 1e-4)
                            z_n = (p.z - min(l_zs)) / l_zspan
                            if mode_arc == "TOP":
                                return -z_n * 2.4 + y_dev * 1.4
                            if mode_arc == "BOT":
                                return z_n * 2.4 + y_dev * 1.4
                            if mode_arc == "OUTER":
                                return -x_out * 2.8 + y_dev * 1.6
                            # INNER_BOT (crotch)
                            return abs(p.x - plane_x) / max(tx_span, 1e-4) * 2.6 + z_n * 1.8 + y_dev * 1.2

                        ordered = sorted(set(lp_verts), key=_sc)
                        k = max(2, min(len(ordered), int(math.ceil(len(ordered) * 0.40))))
                        return ordered[:k]

                    # 1. Left & Right Top-Shoulder seams (Top of Armhole -> Side of Neck, 0-turn straight crease!)
                    if neck_lp is not None:
                        for arm_it, sx in ((arm_l, +1.0), (arm_r, -1.0)):
                            if arm_it is not None:
                                cand_a = _arc_candidates(arm_it[1], arm_it[0], sx, "TOP")
                                cand_b = _arc_candidates(neck_lp[1], neck_lp[0], sx, "OUTER")
                                sh_y = 0.5 * (arm_it[0].y + neck_lp[0].y)
                                p_sh = self._connect_collar_loops_straight(
                                    t_int, cand_a, cand_b,
                                    prefer_dir=Vector((0.0, 0.0, 1.0)),
                                    ref_center=Vector((plane_x, sh_y, tz_mid)),
                                    local_mid_y=sh_y,
                                )
                                body_cuts.update(p_sh)

                    # 2. Single clean Crotch seam (Inner-bottom of Left Hip -> Inner-bottom of Right Hip)
                    crotch_verts = set()
                    if hip_l is not None and hip_r is not None and hip_l[1] and hip_r[1]:
                        if not (set(hip_l[1]) & set(hip_r[1])):
                            cand_cl = _arc_candidates(hip_l[1], hip_l[0], +1.0, "INNER_BOT")
                            cand_cr = _arc_candidates(hip_r[1], hip_r[0], -1.0, "INNER_BOT")
                            cr_y = 0.5 * (hip_l[0].y + hip_r[0].y)
                            p_cr = self._connect_collar_loops_straight(
                                t_int, cand_cl, cand_cr,
                                prefer_dir=Vector((0.0, 0.0, -1.0)),
                                ref_center=Vector((plane_x, cr_y, tz0)),
                                local_mid_y=cr_y,
                            )
                            body_cuts.update(p_cr)
                            for pe in p_cr:
                                crotch_verts.add(pe.verts[0])
                                crotch_verts.add(pe.verts[1])
                        else:
                            crotch_verts.update(set(hip_l[1]) & set(hip_r[1]))

                    if torso_mode == "BACK_SPINE" and neck_lp is not None and (crotch_verts or hip_l is not None or hip_r is not None):
                        # Single-Piece Wrap-Around Torso: 1 straight vertical seam down the Back Spine (ZERO side seams!)
                        neck_back = sorted(
                            set(neck_lp[1]),
                            key=lambda v: (
                                abs(self.vert_pos[v].x - plane_x) / max(tx_span, 1e-4) * 3.0
                                - ((self.vert_pos[v].y - neck_lp[0].y) / max(self.span_y, 1e-4)) * back_y_sign * 4.0
                            ),
                        )[:max(2, len(neck_lp[1]) // 4)]
                        low_pool = set(crotch_verts)
                        if hip_l is not None:
                            low_pool.update(hip_l[1])
                        if hip_r is not None:
                            low_pool.update(hip_r[1])
                        low_back = sorted(
                            low_pool,
                            key=lambda v: (
                                abs(self.vert_pos[v].x - plane_x) / max(tx_span, 1e-4) * 3.5
                                - ((self.vert_pos[v].y - self.mid_y) / max(self.span_y, 1e-4)) * back_y_sign * 3.5
                            ),
                        )[:max(2, min(10, len(low_pool) // 4 + 1))]
                        p_spine = self._connect_collar_loops_straight(
                            t_int,
                            neck_back,
                            low_back,
                            prefer_dir=Vector((0.0, back_y_sign, 0.0)),
                            ref_center=Vector((plane_x, self.mid_y, tz_mid)),
                            local_mid_y=self.mid_y,
                            max_steps=96,
                            align_normal=Vector((1.0, 0.0, 0.0)),
                            align_point=Vector((plane_x, self.mid_y, tz_mid)),
                        )
                        if not p_spine and neck_back and low_back:
                            p_spine = self._organic_midline_back_path(
                                t_int, neck_back[:1], low_back[:1], is_x_sym, plane_x, back_y_sign
                            )
                        body_cuts.update(p_spine)
                    else:
                        # Front & Back Torso: Left & Right Side-Flank seams (Armpit -> Outer Hip, 0-turn straight quad loop!)
                        for arm_it, hip_it, sx in ((arm_l, hip_l, +1.0), (arm_r, hip_r, -1.0)):
                            if arm_it is not None and hip_it is not None:
                                cand_a = _arc_candidates(arm_it[1], arm_it[0], sx, "BOT")
                                cand_b = _arc_candidates(hip_it[1], hip_it[0], sx, "OUTER")
                                flank_y = 0.5 * (arm_it[0].y + hip_it[0].y)
                                p_flank = self._connect_collar_loops_straight(
                                    t_int, cand_a, cand_b,
                                    prefer_dir=Vector((sx, 0.0, 0.0)),
                                    ref_center=Vector((plane_x, flank_y, tz_mid)),
                                    local_mid_y=flank_y,
                                )
                                body_cuts.update(p_flank)

        # Micro-scrap absorber: never leave accidental tiny pinched scraps (< 0.4% area, < 20 faces) on body/crotch!
        for _ in range(4):
            charts_now = self.charts_from_cuts(body_cuts)
            if len(charts_now) <= 2:
                break
            fc_map = {f: ci for ci, ch in enumerate(charts_now) for f in ch}
            healed = False
            for ci, ch in enumerate(charts_now):
                if neck_faces and (set(ch) & neck_faces):
                    continue
                ch_a = sum(self.face_areas[f] for f in ch)
                if len(ch) < 20 and ch_a < self.total_area * 0.004:
                    nb_edges = defaultdict(list)
                    for f in ch:
                        for nb, e in f_adj[f]:
                            nc = fc_map[nb]
                            if nc != ci and e in body_cuts:
                                nb_edges[nc].append(e)
                    if nb_edges:
                        best_nc = max(nb_edges.keys(), key=lambda nc: len(nb_edges[nc]))
                        body_cuts.difference_update(nb_edges[best_nc])
                        healed = True
            if not healed:
                break

        return body_cuts, detached_cnt, known_hands, known_feet, head_faces, neck_faces

    def _compute_organic_cuts(
        self,
        crown_t_relief=False,
        split_parts=False,
        sensitive_parts=False,
        torso_mode="FRONT_BACK",
        split_distal=True,
        mid_limb=False,
    ):
        """
        Studio-grade Organic Character, Limb, Hand & Head Cut Planner:
          1. Standalone Hand / Foot -> Clamshell Silhouette Split (Dorsal + Palmar / Top + Sole,
             ZERO crushed finger/toe bullseyes!).
          2. Full Branched Character Body -> Automatic Closed-Loop Anatomical Decomposition
             (Head at Neck, Front & Back Torso via side-flank/shoulder/crotch seams,
             Arms at Shoulder + Wrist, Hands Clamshell, Legs at Hip + Ankle, Feet Top + Sole!).
          3. Standalone Head / Bust -> Clean Back-Midline Pelt seam (+ internal mouth & ears in Split Parts).
          4. ANY detached or standalone elongated tube / arm / leg / finger (`B == 1` deep sock or `B == 2` sleeve) ->
             1 hidden underside/inner-thigh longitudinal seam — NEVER squashes into a circular bullseye!
        """
        is_x_sym, plane_x, back_y_sign = self._detect_organic_symmetry_and_back()
        cuts = set()
        claimed_all = set()
        self.detached_parts_count = 0

        # 0. Check if whole shell is a Standalone Hand/Foot OR a Full Branched Character Body!
        _, _, whole_int, whole_loops, whole_chi, whole_B = self.analyze_chart(self.faces, set())
        is_standalone_hand_or_foot = False
        if whole_B == 1 and whole_chi == 1 and whole_loops:
            hf_kind, hf_norm, _ = self._classify_hand_or_foot(
                self.faces, set(self.vert_pos.keys()), whole_int, whole_loops[0]
            )
            if hf_kind in ("HAND", "FOOT"):
                is_standalone_hand_or_foot = True
                # In Split Parts Detailed (2nd click) on a hand, allow splitting individual fingers (each slit lengthwise!);
                # in Smart Unwrap AND Split Parts Balanced (1st click), do the clean studio Clamshell Back+Palm split!
                if not (split_parts and sensitive_parts and hf_kind == "HAND"):
                    cs_cuts = self._compute_clamshell_cuts(
                        self.faces, self.face_set, whole_int, whole_loops[0], hf_norm, kind=hf_kind
                    )
                    if cs_cuts:
                        self.detached_parts_count = 2
                        return cs_cuts

        if is_standalone_hand_or_foot:
            full_body_tips, g_core = [], {}
        else:
            full_body_tips, g_core = self._detect_full_body_tips()
        is_full_body = bool(full_body_tips)

        known_hands = []
        known_feet = []
        head_faces = set()
        neck_faces = set()
        if is_full_body:
            fb_cuts, fb_cnt, known_hands, known_feet, head_faces, neck_faces = self._decompose_full_body_cuts(
                is_x_sym,
                plane_x,
                back_y_sign,
                full_body_tips,
                g_core,
                torso_mode=torso_mode,
                split_distal=split_distal,
                mid_limb=mid_limb,
            )
            cuts.update(fb_cuts)
            self.detached_parts_count += fb_cnt

        # 1. Detach genuine internal cavities (inner mouth bag, deep eye sockets, nostrils).
        #    On a Full Body, scope standard cavity detection strictly inside the Head so crotch,
        #    buttock cleft, inner thighs, and armpits NEVER get carved into random tiny scraps!
        if (self.cut_internal or split_parts) and not is_standalone_hand_or_foot:
            prev_ci = self.cut_internal
            self.cut_internal = True
            cav_allowed = head_faces if (is_full_body and head_faces and not sensitive_parts) else None
            cav_cuts, cav_claimed, cav_cnt = self._find_internal_cavities(
                is_x_sym=is_x_sym, plane_x=plane_x, sensitive=sensitive_parts, allowed_faces=cav_allowed
            )
            self.cut_internal = prev_ci
            cuts.update(cav_cuts)
            claimed_all.update(cav_claimed)
            self.detached_parts_count += cav_cnt

        # 2. Dedicated Split Parts mode: detach protruding anatomical parts (ears, horns, fingers in Detailed mode)
        #    On a Full Body, limb roots/wrists/ankles are ALREADY cleanly cut above — skip redundant coarse limb splits
        #    so knees/mid-arms never get double-cut; only detach small appendages (< 8% area, e.g. ears/horns)!
        if split_parts and (not is_full_body):
            part_cuts, part_claimed, p_cnt = self._find_protruding_part_loops(
                is_x_sym=is_x_sym,
                plane_x=plane_x,
                back_y_sign=back_y_sign,
                exclude_faces=claimed_all,
                sensitive=sensitive_parts,
            )
            cuts.update(part_cuts)
            claimed_all.update(part_claimed)
            self.detached_parts_count += p_cnt
        elif (split_parts or self.use_ao_seams) and is_full_body and head_faces:
            # Detach ONLY true lateral head appendages (ears/horns) strictly outside the front face!
            # Protects the entire front face (eyes, nose, cheeks, mouth) so it is NEVER cut into scraps!
            h_pts = [self.vert_pos[v] for f in head_faces for v in f.verts if v in self.vert_pos]
            front_face_shield = set()
            if h_pts:
                hx_span = max(max(p.x for p in h_pts) - min(p.x for p in h_pts), 1e-4)
                hy_vals = sorted(p.y for p in h_pts)
                hy_med = hy_vals[len(hy_vals) // 2]
                for f in head_faces:
                    fc = self.face_centers[f]
                    in_front_half = ((fc.y - hy_med) * (-back_y_sign)) > -hx_span * 0.02
                    in_center_face = abs(fc.x - plane_x) < hx_span * 0.29
                    if in_front_half and in_center_face:
                        front_face_shield.add(f)
            part_cuts, part_claimed, p_cnt = self._find_protruding_part_loops(
                is_x_sym=is_x_sym,
                plane_x=plane_x,
                back_y_sign=back_y_sign,
                exclude_faces=claimed_all | (self.face_set - head_faces) | front_face_shield,
                sensitive=(sensitive_parts if split_parts else False),
            )
            cuts.update(part_cuts)
            claimed_all.update(part_claimed)
            self.detached_parts_count += p_cnt
        elif self.use_ao_seams and (not is_full_body) and (not is_standalone_hand_or_foot):
            # Standalone Head / Bust / Organic Shell with AO=ON:
            # Use the full Hybrid SDF Local Thickness + Pole-Aware Loop Scanner (NOT just raw AO rings!),
            # because realistic human ears blend smoothly into the front cheek with low front AO!
            front_face_shield = set()
            if is_x_sym and self.vert_pos:
                # Per-Z-slice horizontal width so busts with shoulders still use the head's own width!
                n_bins = 6
                bin_xs = [[] for _ in range(n_bins)]
                bin_ys = [[] for _ in range(n_bins)]
                for p in self.vert_pos.values():
                    bi = min(n_bins - 1, max(0, int(((p.z - self.min_z) / max(self.span_z, 1e-4)) * n_bins)))
                    bin_xs[bi].append(p.x)
                    bin_ys[bi].append(p.y)
                bin_w = [
                    max(max(xs) - min(xs), 1e-4) if xs else self.span_x
                    for xs in bin_xs
                ]
                bin_ymed = [
                    sorted(ys)[len(ys) // 2] if ys else self.mid_y
                    for ys in bin_ys
                ]
                for f in self.faces:
                    fc = self.face_centers[f]
                    bi = min(n_bins - 1, max(0, int(((fc.z - self.min_z) / max(self.span_z, 1e-4)) * n_bins)))
                    loc_w = bin_w[bi]
                    loc_ym = bin_ymed[bi]
                    in_front_half = ((fc.y - loc_ym) * (-back_y_sign)) > -loc_w * 0.02
                    in_center_face = abs(fc.x - plane_x) < loc_w * 0.29
                    if in_front_half and in_center_face:
                        front_face_shield.add(f)

            part_cuts, part_claimed, p_cnt = self._find_protruding_part_loops(
                is_x_sym=is_x_sym,
                plane_x=plane_x,
                back_y_sign=back_y_sign,
                exclude_faces=claimed_all | front_face_shield,
                sensitive=False,
            )
            if part_cuts:
                cuts.update(part_cuts)
                claimed_all.update(part_claimed)
                self.detached_parts_count += p_cnt
            else:
                ao_cuts, ao_claimed = self._find_organic_ao_detachments(
                    is_x_sym, plane_x, back_y_sign, exclude_faces=claimed_all | front_face_shield
                )
                cuts.update(ao_cuts)
                claimed_all.update(ao_claimed)

        # 3. Open EVERY resulting chart cleanly according to its TRUE 3D anatomical shape!
        for comp in self.charts_from_cuts(cuts):
            if len(comp) <= 2:
                continue
            comp_area = sum(self.face_areas[f] for f in comp)
            is_flat, _ = self.should_planar_project_chart(comp, cuts)
            if is_flat:
                continue

            comp_set, chart_verts, internal_edges, loops, chi, B = self.analyze_chart(comp, cuts)
            if not internal_edges:
                continue

            # Pre-check whether this chart is a tagged Full-Body Hand or Foot (immune to `chi` quirks!)
            is_known_hand = any(
                (len(comp_set & hreg) / float(max(1, len(comp_set)))) >= 0.55 for hreg in known_hands
            )
            is_known_foot = any(
                (len(comp_set & freg) / float(max(1, len(comp_set)))) >= 0.55 for freg in known_feet
            )

            # Single-sided open masks (e.g. Front Torso, Back Torso, Face mask, Dorsal/Palmar hand half) -> 0 extra cuts!
            avg_n = Vector((0.0, 0.0, 0.0))
            for f in comp:
                avg_n += self.face_normals[f] * max(self.face_areas[f], 1e-10)
            avg_cos = avg_n.length / max(comp_area, 1e-10)
            if (not is_known_hand) and (not is_known_foot) and B >= 1 and avg_cos >= 0.45 and chi >= (2 - B):
                continue

            # Compute per-loop 3D perimeter & center BEFORE genus check so known hands/feet always see their wrist/ankle loop!
            loop_infos = []
            for lp in loops:
                if len(lp) < 3:
                    continue
                perim = sum((self.vert_pos[lp[(k + 1) % len(lp)]] - self.vert_pos[lp[k]]).length for k in range(len(lp)))
                cz = sum(self.vert_pos[v].z for v in lp) / len(lp)
                cy = sum(self.vert_pos[v].y for v in lp) / len(lp)
                loop_infos.append((perim, cz, cy, lp))
            loop_infos.sort(key=lambda it: it[0], reverse=True)

            # A. Detached or standalone Hand / Foot -> Clamshell Dorsal+Palmar / Top+Sole equatorial split!
            #    Does NOT require strict `chi == 1` on known hands/feet so minor mesh/nail topology quirks
            #    NEVER send a hand into the cylindrical sock-slit fallback!
            if loop_infos and len(comp) >= 24 and (is_known_hand or is_known_foot or B == 1):
                hf_kind = None
                hf_norm = None
                if is_known_hand:
                    hf_kind = "HAND"
                    hf_norm = self._compute_hand_palm_normal(comp, loop_infos[0][3])
                elif is_known_foot:
                    hf_kind = "FOOT"
                    hf_norm = Vector((0.0, 0.0, 1.0))
                elif B == 1:
                    hf_kind, hf_norm, _ = self._classify_hand_or_foot(comp, chart_verts, internal_edges, loop_infos[0][3])
                    # Extra Full-Body Arm-End Hand Guard: a B==1 distal chart hanging off an arm away from center & floor IS a Hand!
                    if hf_kind is None and is_full_body and chart_verts:
                        c_pts_h = [self.vert_pos[v] for v in chart_verts]
                        hx = sum(p.x for p in c_pts_h) / len(c_pts_h)
                        hz_min = min(p.z for p in c_pts_h)
                        hz_max = max(p.z for p in c_pts_h)
                        if (
                            abs(hx - plane_x) > self.span_x * 0.22
                            and hz_min > self.min_z + self.span_z * 0.14
                            and hz_max < self.min_z + self.span_z * 0.82
                            and comp_area < self.total_area * 0.08
                        ):
                            hf_kind = "HAND"
                            hf_norm = self._compute_hand_palm_normal(comp, loop_infos[0][3])
                if hf_kind in ("HAND", "FOOT"):
                    cs_cuts = self._compute_clamshell_cuts(comp, comp_set, internal_edges, loop_infos[0][3], hf_norm, kind=hf_kind)
                    if cs_cuts:
                        cuts.update(cs_cuts)
                        continue

            # Higher-genus handles (`chi < 2 - B`): open handles via tree-cotree
            if chi < (2 - B):
                b_verts_all = {v for lp in loops for v in lp}
                cuts.update(self.open_genus_tree_cotree(comp, comp_set, internal_edges, b_verts_all))
                comp_set, chart_verts, internal_edges, loops, chi, B = self.analyze_chart(comp, cuts)
                loop_infos = []
                for lp in loops:
                    if len(lp) < 3:
                        continue
                    perim = sum((self.vert_pos[lp[(k + 1) % len(lp)]] - self.vert_pos[lp[k]]).length for k in range(len(lp)))
                    cz = sum(self.vert_pos[v].z for v in lp) / len(lp)
                    cy = sum(self.vert_pos[v].y for v in lp) / len(lp)
                    loop_infos.append((perim, cz, cy, lp))
                loop_infos.sort(key=lambda it: it[0], reverse=True)

            # B. Detached / smaller charts (Arms, Legs, Fingers, Detached Head, Ears, Mouth):
            #    - If open cylinder (Arm/Leg sleeve, B >= 2) OR elongated sock (Finger/Arm/Leg, B == 1) ->
            #      slit cleanly along hidden underside/inner-thigh (ZERO circular bullseye pancakes!)
            #    - If Detached Head (round, top of full body, near plane_x) -> clean back-midline seam!
            #    - If shallow cap / ear / mouth bag -> keep uncut!
            if is_full_body or comp_area < self.total_area * 0.40:
                is_known_neck = bool(neck_faces) and (
                    (len(comp_set & neck_faces) / float(max(1, len(comp_set)))) >= 0.55
                )
                # Check if this chart is the detached Head on a Full Body (never confuse with Neck Cylinder!)
                c_pts = [self.vert_pos[v] for v in chart_verts]
                c_x = sum(p.x for p in c_pts) / len(c_pts)
                c_z = sum(p.z for p in c_pts) / len(c_pts)
                is_known_head = bool(head_faces) and (
                    (len(comp_set & head_faces) / float(max(1, len(comp_set)))) >= 0.55
                )
                is_detached_head = (
                    (not is_known_neck)
                    and is_full_body
                    and bool(loop_infos)
                    and (
                        is_known_head
                        or (
                            B == 1
                            and abs(c_x - plane_x) <= self.span_x * 0.16
                            and c_z >= self.min_z + self.span_z * 0.72
                        )
                    )
                )
                if not is_detached_head:
                    if B >= 2:
                        tube_cuts = self._slit_elongated_sock_or_tube(
                            comp, comp_set, chart_verts, internal_edges, loops, is_x_sym, plane_x, back_y_sign
                        )
                        if tube_cuts:
                            cuts.update(tube_cuts)
                            continue
                    elif B == 1:
                        is_ao_cap = bool(claimed_all) and (
                            (len(comp_set & claimed_all) / float(max(1, len(comp_set)))) >= 0.60
                        )
                        sock_cuts = self._slit_elongated_sock_or_tube(
                            comp, comp_set, chart_verts, internal_edges, loops, is_x_sym, plane_x, back_y_sign,
                            is_ao_cap=is_ao_cap,
                        )
                        if sock_cuts:
                            cuts.update(sock_cuts)
                        # Shallow cap (ear/mouth) naturally returns empty sock_cuts and stays cleanly uncut!
                        continue

            # C. Head / Bust / Main Body Pelt Cut (Symmetry-locked Back-Midline Seam!)
            if not chart_verts:
                continue

            def _pick_back_mid_vert(v_pool):
                if not v_pool:
                    return None
                def _score(v):
                    p = self.vert_pos[v]
                    sx = abs(p.x - plane_x) / max(self.span_x, 1e-4)
                    by = ((p.y - self.mid_y) / max(self.span_y, 1e-4)) * back_y_sign
                    return (sx * 4.0 if is_x_sym else 0.0) - by * 2.5
                return min(v_pool, key=_score)

            c_z_min = min(self.vert_pos[v].z for v in chart_verts)
            c_z_max = max(self.vert_pos[v].z for v in chart_verts)
            c_z_span = max(c_z_max - c_z_min, 1e-4)

            def _pick_crown_vert(v_pool):
                if not v_pool:
                    return None
                non_prot = [v for v in v_pool if not any(f in self.protect_faces for f in v.link_faces)]
                pool = non_prot if non_prot else list(v_pool)
                if not pool:
                    return None
                def _score(v):
                    p = self.vert_pos[v]
                    sx = abs(p.x - plane_x) / max(self.span_x, 1e-4)
                    z_norm = (p.z - c_z_min) / c_z_span
                    y_norm = ((p.y - self.mid_y) / max(self.span_y, 1e-4)) * back_y_sign
                    return (sx * 4.5 if is_x_sym else 0.0) + (1.0 - z_norm) * 3.2 + abs(y_norm - 0.05) * 0.45
                return min(pool, key=_score)

            major_loops = [it for it in loop_infos if loop_infos and it[0] >= loop_infos[0][0] * 0.45]
            major_loops.sort(key=lambda it: it[1])
            if len(major_loops) >= 2 and (major_loops[-1][1] - major_loops[0][1]) >= (c_z_span * 0.55):
                v_bot = _pick_back_mid_vert(major_loops[0][3])
                v_top = _pick_back_mid_vert(major_loops[-1][3])
                if v_bot is not None and v_top is not None and v_bot != v_top:
                    path = self._organic_midline_back_path(
                        internal_edges, [v_bot], [v_top], is_x_sym, plane_x, back_y_sign
                    )
                    cuts.update(path)
                continue

            if loop_infos:
                main_lp = loop_infos[0][3]
                v_start = _pick_back_mid_vert(main_lp)
                inner_verts = chart_verts - set(main_lp)
                v_crown = _pick_crown_vert(inner_verts)
                if v_start is not None and v_crown is not None and v_start != v_crown:
                    path = self._organic_midline_back_path(
                        internal_edges, [v_start], [v_crown], is_x_sym, plane_x, back_y_sign
                    )
                    cuts.update(path)
                    if crown_t_relief and is_x_sym and path and len(chart_verts) > 4:
                        crown_p = self.vert_pos[v_crown]
                        c_xs = [self.vert_pos[v].x for v in chart_verts]
                        c_ys = [self.vert_pos[v].y for v in chart_verts]
                        c_x_span = max(max(c_xs) - min(c_xs), 1e-4)
                        c_y_span = max(max(c_ys) - min(c_ys), 1e-4)
                        t_pool = [v for v in chart_verts if v != v_crown and v not in main_lp]
                        for side in (-1.0, 1.0):
                            side_pool = [v for v in t_pool if (self.vert_pos[v].x - crown_p.x) * side > c_x_span * 0.10]
                            use_pool = side_pool if side_pool else t_pool
                            if not use_pool:
                                continue
                            target_x = crown_p.x + side * c_x_span * 0.34
                            target_z = crown_p.z - c_z_span * 0.14
                            cand_t = min(
                                use_pool,
                                key=lambda v: (
                                    abs(self.vert_pos[v].x - target_x) / c_x_span * 3.2
                                    + abs(self.vert_pos[v].z - target_z) / c_z_span * 2.2
                                    + abs(self.vert_pos[v].y - crown_p.y) / c_y_span * 2.0
                                ),
                            )
                            if cand_t != v_crown:
                                t_path = self.straight_path(internal_edges, [v_crown], [cand_t])
                                if t_path and len(t_path) <= 40:
                                    cuts.update(t_path)
                continue

            # Closed organic volume (`B == 0`)
            non_prot = [v for v in chart_verts if not any(f in self.protect_faces for f in v.link_faces)]
            pool = non_prot if len(non_prot) >= 2 else list(chart_verts)
            if len(pool) < 2:
                continue
            v_bot = min(
                pool,
                key=lambda v: (
                    (abs(self.vert_pos[v].x - plane_x) / max(self.span_x, 1e-4) * 4.0 if is_x_sym else 0.0)
                    + ((self.vert_pos[v].z - c_z_min) / c_z_span) * 3.0
                    - (((self.vert_pos[v].y - self.mid_y) / max(self.span_y, 1e-4)) * back_y_sign) * 1.8
                ),
            )
            v_top = _pick_crown_vert(pool)
            if v_top is not None and v_bot != v_top:
                path = self._organic_midline_back_path(
                    internal_edges, [v_bot], [v_top], is_x_sym, plane_x, back_y_sign
                )
                cuts.update(path)

        self._heal_organic_micro_slivers(cuts)
        return cuts

    def _heal_organic_micro_slivers(self, cuts):
        """
        Absorb any accidental tiny detached organic scraps (< 18 faces & < 0.5% area) or
        thin 1-quad-wide parallel slivers (<= 24 faces where every face borders cut edges)
        back into their dominant neighbor chart — eliminates double-seam ear/crease slivers!
        """
        if not cuts:
            return False
        f_adj = defaultdict(list)
        for e, f0, f1 in self.manifold:
            f_adj[f0].append((f1, e))
            f_adj[f1].append((f0, e))

        any_healed = False
        for _ in range(5):
            charts_now = self.charts_from_cuts(cuts)
            if len(charts_now) <= 2:
                break
            fc_map = {f: ci for ci, ch in enumerate(charts_now) for f in ch}
            healed = False
            for ci, ch in enumerate(charts_now):
                ch_len = len(ch)
                ch_a = sum(self.face_areas[f] for f in ch)
                is_micro = (ch_len < 18 and ch_a < self.total_area * 0.008)
                is_thin_ribbon = False
                if (not is_micro) and ch_len <= 36 and ch_a < self.total_area * 0.035:
                    ch_set = set(ch)
                    # A 1-quad-wide detached strip has ZERO strictly interior faces (every face touches the cut!)
                    if all(any((nb not in ch_set) for nb, _ in f_adj[f]) for f in ch):
                        is_thin_ribbon = True
                if not (is_micro or is_thin_ribbon):
                    continue
                nb_edges = defaultdict(list)
                for f in ch:
                    for nb, e in f_adj[f]:
                        nc = fc_map[nb]
                        if nc != ci and e in cuts:
                            nb_edges[nc].append(e)
                if nb_edges:
                    best_nc = max(nb_edges.keys(), key=lambda nc: len(nb_edges[nc]))
                    cuts.difference_update(nb_edges[best_nc])
                    healed = True
                    any_healed = True
            if not healed:
                break

        # Pass 2: Heal 1-quad-wide parallel open slits / banana-peel spurs hugging a chart's outer seam!
        # Legitimate open seams (back-of-head pelt seam, limb/finger seam) climb straight away from the
        # outer rim, so almost none of their non-anchor edges border faces touching the outer boundary.
        for ch in self.charts_from_cuts(cuts):
            if len(ch) < 6:
                continue
            ch_set = set(ch)
            outer_b_edges = set()
            int_slits = set()
            seen_e = set()
            for f in ch:
                for e in f.edges:
                    if e in seen_e:
                        continue
                    seen_e.add(e)
                    in_fs = [nf for nf in e.link_faces if nf in ch_set]
                    if len(in_fs) == 1:
                        outer_b_edges.add(e)
                    elif len(in_fs) == 2 and e in cuts:
                        int_slits.add(e)
            if not int_slits or not outer_b_edges:
                continue

            outer_b_verts = {v for e in outer_b_edges for v in e.verts}
            rim_faces = {f for f in ch if any(e in outer_b_edges for e in f.edges)}

            v_to_slit = defaultdict(list)
            for se in int_slits:
                v_to_slit[se.verts[0]].append(se)
                v_to_slit[se.verts[1]].append(se)

            vis_s = set()
            for s0 in list(int_slits):
                if s0 in vis_s:
                    continue
                comp_s = set()
                q = deque([s0])
                vis_s.add(s0)
                while q:
                    ce = q.popleft()
                    comp_s.add(ce)
                    for v in ce.verts:
                        for ne in v_to_slit[v]:
                            if ne not in vis_s:
                                vis_s.add(ne)
                                q.append(ne)
                if len(comp_s) > 24:
                    continue
                # Count how many vertices of `comp_s` touch `outer_b_verts` (a bridge connects >= 2 distinct rims)
                anchor_vs = {v for se in comp_s for v in se.verts if v in outer_b_verts}
                non_anchor_edges = [
                    se for se in comp_s
                    if (se.verts[0] not in outer_b_verts) and (se.verts[1] not in outer_b_verts)
                ]
                if not non_anchor_edges:
                    # 1-2 edge dead-end stub touching outer rim -> strip unless it connects 2 separate loops
                    if len(anchor_vs) <= 1:
                        cuts.difference_update(comp_s)
                        any_healed = True
                    continue
                parallel_cnt = sum(
                    1 for se in non_anchor_edges
                    if any(nf in rim_faces for nf in se.link_faces if nf in ch_set)
                )
                if (parallel_cnt / float(len(non_anchor_edges))) >= 0.55:
                    cuts.difference_update(comp_s)
                    any_healed = True

        return any_healed

    def is_chart_flat_projectable(self, comp, cuts=None, max_face_deg=28.0, min_avg_cos=0.92):
        """
        Return (True, avg_normal) if chart `comp` (whether a whole open shell OR a chart
        split off a closed 3D mesh, WITH ANY NUMBER OF HOLES B >= 1) is flat or gently dished
        and projects cleanly onto its world-space tangent plane with ZERO radial cuts,
        ZERO folds, and ZERO overlaps!
        """
        if not comp:
            return False, None
        comp_set = set(comp)
        cuts = cuts or set()

        # Must have at least one open/seam boundary (not a closed 3D solid volume)
        has_boundary = False
        for f in comp:
            for e in f.edges:
                if e in cuts or len([nf for nf in e.link_faces if nf in comp_set]) == 1:
                    has_boundary = True
                    break
            if has_boundary:
                break
        if not has_boundary:
            return False, None

        total_a = 0.0
        avg_n = Vector((0.0, 0.0, 0.0))
        for f in comp:
            a = max(self.face_areas.get(f, 0.0), 1e-10)
            avg_n += self.face_normals[f] * a
            total_a += a
        if total_a <= 1e-10 or avg_n.length < 1e-8:
            return False, None

        # Area-weighted average cos(tilt) >= min_avg_cos (rules out cylinders, spheres, steep cones!)
        avg_cos = avg_n.length / total_a
        if avg_cos < min_avg_cos:
            return False, None

        avg_n = avg_n.normalized()
        min_dot = math.cos(math.radians(max_face_deg))
        for f in comp:
            if self.face_normals[f].dot(avg_n) < min_dot:
                return False, None

        # Verify zero folds in orthographic projection (100% consistent winding!)
        up_ref = Vector((0.0, 0.0, 1.0)) if abs(avg_n.z) < 0.9 else Vector((0.0, 1.0, 0.0))
        tan_u = up_ref.cross(avg_n)
        tan_u = Vector((1.0, 0.0, 0.0)) if tan_u.length < 1e-8 else tan_u.normalized()
        tan_v = avg_n.cross(tan_u).normalized()

        pos = 0
        neg = 0
        proj_tris = []
        min_u = float("inf")
        min_v = float("inf")
        max_u = float("-inf")
        max_v = float("-inf")

        for f in comp:
            pts = []
            for lp in f.loops:
                p = self.vert_pos[lp.vert]
                u = p.dot(tan_u)
                v = p.dot(tan_v)
                pts.append((u, v))
                if u < min_u:
                    min_u = u
                if u > max_u:
                    max_u = u
                if v < min_v:
                    min_v = v
                if v > max_v:
                    max_v = v
            n_pts = len(pts)
            a2 = 0.0
            for i in range(n_pts):
                p0 = pts[i]
                p1 = pts[(i + 1) % n_pts]
                a2 += p0[0] * p1[1] - p1[0] * p0[1]
            if a2 > 1e-10:
                pos += 1
            elif a2 < -1e-10:
                neg += 1
            if n_pts <= 4:
                f_verts = set(f.verts)
                for i in range(1, n_pts - 1):
                    tri = (pts[0], pts[i], pts[i + 1])
                    xs = (tri[0][0], tri[1][0], tri[2][0])
                    ys = (tri[0][1], tri[1][1], tri[2][1])
                    proj_tris.append((f, f_verts, tri, (min(xs), min(ys), max(xs), max(ys))))

        if pos > 0 and neg > 0:
            return False, None

        # Verify zero non-adjacent self-overlaps in 2D projection (guards against helical/overhanging folds!)
        if 2 <= len(proj_tris) <= 6000 and avg_cos < 0.9995:
            span = max(max_u - min_u, max_v - min_v, 1e-6)
            cell = span / 16.0
            sgrid = defaultdict(list)
            for ti, (_, _, _, bb) in enumerate(proj_tris):
                gx0 = int(math.floor((bb[0] - min_u) / cell))
                gy0 = int(math.floor((bb[1] - min_v) / cell))
                gx1 = int(math.floor((bb[2] - min_u) / cell))
                gy1 = int(math.floor((bb[3] - min_v) / cell))
                if (gx1 - gx0 + 1) * (gy1 - gy0 + 1) <= 64:
                    for gx in range(gx0, gx1 + 1):
                        for gy in range(gy0, gy1 + 1):
                            sgrid[(gx, gy)].append(ti)
            tested = set()
            for idxs in sgrid.values():
                if len(idxs) < 2:
                    continue
                for i in range(len(idxs)):
                    ia = idxs[i]
                    fa, va, ta, ba = proj_tris[ia]
                    for j in range(i + 1, len(idxs)):
                        ib = idxs[j]
                        fb, vb, tb, bb = proj_tris[ib]
                        if fa == fb or (va & vb):
                            continue
                        pk = (ia, ib) if ia < ib else (ib, ia)
                        if pk in tested:
                            continue
                        tested.add(pk)
                        if ba[2] <= bb[0] or bb[2] <= ba[0] or ba[3] <= bb[1] or bb[3] <= ba[1]:
                            continue
                        if ops_check._triangles_overlap_strict(ta, tb):
                            return False, None

        return True, avg_n

    @staticmethod
    def project_faces_planar_uv(faces, uv_layer, avg_normal, matrix_world, offset_u=0.0):
        """
        Direct orthographic projection of a flat/molded chart onto its world-space tangent plane —
        0 radial cuts, exact 1:1 world scale, works with ANY number of holes!
        Applies `offset_u` so separate coplanar charts NEVER accidentally weld together before packing!
        """
        up_ref = Vector((0.0, 0.0, 1.0)) if abs(avg_normal.z) < 0.9 else Vector((0.0, 1.0, 0.0))
        tan_u = up_ref.cross(avg_normal)
        if tan_u.length < 1e-8:
            tan_u = Vector((1.0, 0.0, 0.0))
        else:
            tan_u = tan_u.normalized()
        tan_v = avg_normal.cross(tan_u).normalized()

        for f in faces:
            for lp in f.loops:
                p = matrix_world @ lp.vert.co
                lp[uv_layer].uv = Vector((p.dot(tan_u), p.dot(tan_v)))

        signed_total = sum(uv_utils.face_uv_signed_area(f, uv_layer) for f in faces)
        if signed_total < 0.0:
            for f in faces:
                for lp in f.loops:
                    lp[uv_layer].uv.x = -lp[uv_layer].uv.x

        if abs(offset_u) > 1e-6:
            min_u, min_v, _, _ = uv_utils.island_uv_bounds(faces, uv_layer)
            for f in faces:
                for lp in f.loops:
                    lp[uv_layer].uv.x = (lp[uv_layer].uv.x - min_u) + offset_u
                    lp[uv_layer].uv.y = lp[uv_layer].uv.y - min_v

    def is_open_topological_disk(self):
        """
        Return True if the uncut shell ALREADY has a single open boundary, chi == 1,
        AND is a single-sided / hemispherical surface (NOT a 3D closed volume with one hole
        like a wheel with an axle hole or a cup with opposing front/back faces!).
        """
        _, _, _, _, chi, B = self.analyze_chart(self.faces, set())
        if not (B == 1 and chi == 1):
            return False
        if self.total_area <= 1e-10:
            return True
        avg_n = Vector((0.0, 0.0, 0.0))
        for f in self.faces:
            avg_n += self.face_normals[f] * max(self.face_areas[f], 1e-10)
        if avg_n.length < self.total_area * 0.45:
            return False
        avg_n = avg_n.normalized()
        if any(self.face_normals[f].dot(avg_n) < -0.15 for f in self.faces):
            return False
        return True

    def _edge_zone_multiplier(self, e):
        """Return seam-cost multiplier from Protect / Attract control zones (Protect repels, Attract pulls!)."""
        if not self.protect_faces and not self.attract_faces:
            return 1.0
        lfs = [f for f in e.link_faces if f in self.face_set]
        if not lfs:
            return 1.0
        p_cnt = sum(1 for f in lfs if f in self.protect_faces)
        a_cnt = sum(1 for f in lfs if f in self.attract_faces)
        if p_cnt >= 2:
            return 35.0
        if p_cnt == 1 and a_cnt == 0:
            return 14.0
        if a_cnt >= 2:
            return 0.04
        if a_cnt == 1 and p_cnt == 0:
            return 0.08
        # Boundary directly between Protect and Attract: mildly neutral so seam can hug the border cleanly
        return 0.75

    def edge_cut_cost(self, e):
        p0 = self.vert_pos[e.verts[0]]
        p1 = self.vert_pos[e.verts[1]]
        length = (p1 - p0).length
        ang = self.dihedral.get(e, 0.0)
        user_sharp_bonus = 0.12 if (not e.smooth) else 1.0
        sharp_bonus = 1.0 - min(ang / math.pi, 0.90)
        concave_bonus = 0.35 if self.is_concave.get(e, False) else 1.0
        ao_factor = max(0.15, 1.0 - 0.85 * self.edge_ao.get(e, 0.0)) if self.use_ao_seams else 1.0
        zone_factor = self._edge_zone_multiplier(e)
        ey = 0.5 * (p0.y + p1.y)
        ez = 0.5 * (p0.z + p1.z)
        side_factor = 1.0 - 0.25 * self.seam_side_sign * ((ey - self.mid_y) / self.span_y)
        bot_factor = 1.0 + 0.12 * self.seam_side_sign * ((ez - self.mid_z) / self.span_z)
        return max(1e-5, length * user_sharp_bonus * sharp_bonus * concave_bonus * ao_factor * zone_factor * side_factor * bot_factor)

    def charts_from_cuts(self, cuts):
        visited = set()
        out = []
        for f in self.faces:
            if f in visited:
                continue
            comp = []
            q = deque([f])
            visited.add(f)
            while q:
                cur = q.popleft()
                comp.append(cur)
                for e in cur.edges:
                    if e in cuts:
                        continue
                    lfs = [nf for nf in e.link_faces if nf in self.face_set]
                    if len(lfs) == 2:
                        nb = lfs[1] if lfs[0] == cur else lfs[0]
                        if nb not in visited:
                            visited.add(nb)
                            q.append(nb)
            out.append(comp)
        return out

    def analyze_chart(self, comp, cuts):
        comp_set = set(comp)
        internal_edges = set()
        boundary_directed = []
        chart_verts = set()
        vert_face_adj = defaultdict(lambda: defaultdict(list))

        for f in comp:
            for lp in f.loops:
                v0 = lp.vert
                v1 = lp.link_loop_next.vert
                e = lp.edge
                chart_verts.add(v0)
                lfs = [nf for nf in e.link_faces if nf in comp_set]
                if len(lfs) == 2 and e not in cuts:
                    internal_edges.add(e)
                    other = lfs[1] if lfs[0] == f else lfs[0]
                    vert_face_adj[v0][f].append(other)
                    vert_face_adj[v1][f].append(other)
                else:
                    boundary_directed.append((v0, v1, e))

        topo_v = 0
        vf = defaultdict(list)
        for f in comp:
            for v in f.verts:
                vf[v].append(f)
        for v, flist in vf.items():
            seen = set()
            fa = vert_face_adj[v]
            for f0 in flist:
                if f0 in seen:
                    continue
                topo_v += 1
                q = deque([f0])
                seen.add(f0)
                while q:
                    cf = q.popleft()
                    for nf in fa.get(cf, ()):
                        if nf not in seen:
                            seen.add(nf)
                            q.append(nf)

        out_map = defaultdict(list)
        for u, v, e in boundary_directed:
            out_map[u].append((v, e))
        used_be = set()
        loops = []
        for u0, v0, e0 in boundary_directed:
            key0 = (u0, v0, e0)
            if key0 in used_be:
                continue
            loop_verts = [u0]
            used_be.add(key0)
            cur = v0
            guard = 0
            limit = len(boundary_directed) + 2
            while cur != u0 and guard < limit:
                loop_verts.append(cur)
                nxts = [it for it in out_map[cur] if (cur, it[0], it[1]) not in used_be]
                if not nxts:
                    break
                nv, ne = nxts[0]
                used_be.add((cur, nv, ne))
                cur = nv
                guard += 1
            loops.append(loop_verts)

        chi = topo_v - (len(internal_edges) + len(boundary_directed)) + len(comp)
        return comp_set, chart_verts, internal_edges, loops, chi, len(loops)

    def _build_edge_adj(self, internal_edges):
        adj = defaultdict(list)
        for e in internal_edges:
            u, v = e.verts[0], e.verts[1]
            c = self.edge_cut_cost(e)
            dv = self.vert_pos[v] - self.vert_pos[u]
            dh = dv.normalized() if dv.length > 1e-9 else Vector((1.0, 0.0, 0.0))
            adj[u].append((v, e, c, dh))
            adj[v].append((u, e, c, -dh))
        return adj

    def straight_path(self, internal_edges, start_verts, target_verts, adj=None, blocked=None, return_end_vert=False):
        if adj is None:
            adj = self._build_edge_adj(internal_edges)

        dist = {}
        prev = {}
        pq = []
        tie = 0
        for sv in start_verts:
            dist[(sv, None)] = 0.0
            tie += 1
            heapq.heappush(pq, (0.0, tie, sv, None, None))

        tset = target_verts if isinstance(target_verts, set) else set(target_verts)
        end_st = None
        while pq:
            d, _, u, in_e, in_dir = heapq.heappop(pq)
            st = (u, in_e)
            if d > dist.get(st, float("inf")):
                continue
            if u in tset and in_e is not None:
                end_st = st
                break
            for nv, e, w, dh in adj.get(u, ()):
                if e == in_e or (blocked is not None and e in blocked):
                    continue
                turn_pen = 0.0
                if in_dir is not None:
                    align = max(-1.0, min(1.0, in_dir.dot(dh)))
                    turn_pen = w * 0.85 * (1.0 - align)
                nd = d + w + turn_pen
                nst = (nv, e)
                if nd < dist.get(nst, float("inf")):
                    dist[nst] = nd
                    prev[nst] = (st, e)
                    tie += 1
                    heapq.heappush(pq, (nd, tie, nv, e, dh))

        if end_st is None:
            return ([], None) if return_end_vert else []
        path = []
        cur = end_st
        while cur in prev:
            p, e = prev[cur]
            path.append(e)
            cur = p
        return (path, end_st[0]) if return_end_vert else path

    def open_polyhedral_box_net(self, comp, comp_set, internal_edges):
        root = max(comp, key=lambda f: self.face_areas[f])
        in_tree = {root}
        hinges = set()
        pq = []
        tie = 0

        def hinge_priority(e):
            ang = self.dihedral.get(e, 0.0)
            elen = (self.vert_pos[e.verts[1]] - self.vert_pos[e.verts[0]]).length
            return (0 if ang < math.radians(15.0) else 1, -elen, ang)

        for e in root.edges:
            if e in internal_edges:
                lfs = [nf for nf in e.link_faces if nf in comp_set]
                if len(lfs) == 2:
                    nb = lfs[1] if lfs[0] == root else lfs[0]
                    tie += 1
                    heapq.heappush(pq, (hinge_priority(e), tie, e, nb))

        while pq and len(in_tree) < len(comp):
            _, _, e, nb = heapq.heappop(pq)
            if nb in in_tree:
                continue
            in_tree.add(nb)
            hinges.add(e)
            for ne in nb.edges:
                if ne in internal_edges and ne not in hinges:
                    lfs = [nf for nf in ne.link_faces if nf in comp_set]
                    if len(lfs) == 2:
                        nb2 = lfs[1] if lfs[0] == nb else lfs[0]
                        if nb2 not in in_tree:
                            tie += 1
                            heapq.heappush(pq, (hinge_priority(ne), tie, ne, nb2))

        return {e for e in (internal_edges - hinges) if self.dihedral.get(e, 0.0) >= math.radians(20.0)}

    def open_genus_tree_cotree(self, comp, comp_set, internal_edges, boundary_verts):
        seed_f = min(comp, key=lambda f: self.seam_side_sign * self.face_centers[f].y)
        in_tree = {seed_f}
        dual = set()
        pq = []
        tie = 0
        for e in seed_f.edges:
            if e in internal_edges:
                lfs = [nf for nf in e.link_faces if nf in comp_set]
                if len(lfs) == 2:
                    nb = lfs[1] if lfs[0] == seed_f else lfs[0]
                    tie += 1
                    heapq.heappush(pq, (-self.edge_cut_cost(e), tie, e, nb))
        while pq and len(in_tree) < len(comp):
            _, _, e, nb = heapq.heappop(pq)
            if nb in in_tree:
                continue
            in_tree.add(nb)
            dual.add(e)
            for ne in nb.edges:
                if ne in internal_edges and ne not in dual:
                    lfs = [nf for nf in ne.link_faces if nf in comp_set]
                    if len(lfs) == 2:
                        nb2 = lfs[1] if lfs[0] == nb else lfs[0]
                        if nb2 not in in_tree:
                            tie += 1
                            heapq.heappush(pq, (-self.edge_cut_cost(ne), tie, ne, nb2))

        cut_edges = set(internal_edges - dual)
        vd = defaultdict(set)
        for e in cut_edges:
            vd[e.verts[0]].add(e)
            vd[e.verts[1]].add(e)
        tq = deque([v for v, es in vd.items() if len(es) == 1 and v not in boundary_verts])
        while tq:
            v = tq.popleft()
            if len(vd[v]) != 1:
                continue
            e = next(iter(vd[v]))
            cut_edges.discard(e)
            o = e.verts[1] if e.verts[0] == v else e.verts[0]
            vd[v].discard(e)
            vd[o].discard(e)
            if len(vd[o]) == 1 and o not in boundary_verts:
                tq.append(o)
        return cut_edges

    def should_planar_project_chart(self, comp, cuts=None):
        """
        Decide whether chart `comp` should be projected directly onto its tangent plane
        with ZERO radial cuts and ZERO LSCM distortion:
          1. Strictly flat charts (<= 6 deg tilt: flat plates, flat caps, flat panels) -> YES
          2. Charts WITH HOLES (B >= 2):
             - Path A: Gently-dished rings/hubs (<= 26 deg tilt, avg_cos >= 0.92) -> YES
             - Path B: Flat frames/doors/plates with beveled/molded cutouts (>= 48% of 3D area
               coplanar within 12 deg of dominant plane, every face forward <= 62 deg, 0 folds,
               0 2D overlaps) -> YES! Keeps 2-panel doors & frames razor-straight with 0 warping!
          3. Curved single-boundary shells (B == 1) -> NO (let ANGLE_BASED unwrap cleanly).
        """
        is_strict_flat, avg_n = self.is_chart_flat_projectable(
            comp, cuts, max_face_deg=6.0, min_avg_cos=0.996
        )
        if is_strict_flat:
            return True, avg_n

        _, _, _, _, _, B = self.analyze_chart(comp, cuts or set())
        if B >= 2:
            # Path A: Flat or beveled/molded rings & surrounds (up to 52 deg tilt, 0 folds, 0 overlaps)
            ok_dish, dish_n = self.is_chart_flat_projectable(
                comp, cuts, max_face_deg=52.0, min_avg_cos=0.62
            )
            if ok_dish:
                return True, dish_n

            # Path B: Flat architectural frame/door/panel with beveled/molded holes (up to 68 deg)!
            comp_total_a = sum(max(self.face_areas.get(f, 0.0), 1e-10) for f in comp)
            if comp_total_a > 1e-10:
                seed_f = max(comp, key=lambda f: self.face_areas.get(f, 0.0))
                seed_n = self.face_normals[seed_f]
                cos12 = math.cos(math.radians(12.0))
                coplanar_a = 0.0
                dom_n = Vector((0.0, 0.0, 0.0))
                for f in comp:
                    if self.face_normals[f].dot(seed_n) >= cos12:
                        a = max(self.face_areas.get(f, 0.0), 1e-10)
                        coplanar_a += a
                        dom_n += self.face_normals[f] * a
                if coplanar_a >= comp_total_a * 0.45 and dom_n.length > 1e-8:
                    ok_molded, m_n = self.is_chart_flat_projectable(
                        comp, cuts, max_face_deg=68.0, min_avg_cos=0.70
                    )
                    if ok_molded:
                        return True, dom_n.normalized()
        return False, None

    def open_all_charts_to_disks(self, cuts):
        for comp in self.charts_from_cuts(cuts):
            if len(comp) <= 1:
                continue
            # Flat charts & gently-dished rings WITH HOLES (B >= 2) project cleanly
            # onto their tangent plane — NEVER cut a radial Pac-Man seam into them!
            is_flat, _ = self.should_planar_project_chart(comp, cuts)
            if is_flat:
                continue
            comp_set, chart_verts, internal_edges, loops, chi, B = self.analyze_chart(comp, cuts)

            if B >= 2:
                # Build adjacency ONCE and run single multi-source Dijkstra stopping at the nearest hole!
                adj = self._build_edge_adj(internal_edges)
                blocked = set()
                conn = set(loops[0])
                rem = [set(l) for l in loops[1:]]
                while rem:
                    all_targets = set()
                    for rv in rem:
                        all_targets.update(rv)
                    bp, hit_v = self.straight_path(
                        internal_edges, conn, all_targets, adj=adj, blocked=blocked, return_end_vert=True
                    )
                    if bp and hit_v is not None:
                        for e in bp:
                            cuts.add(e)
                            internal_edges.discard(e)
                            blocked.add(e)
                        hit_idx = next((idx_r for idx_r, rv in enumerate(rem) if hit_v in rv), None)
                        if hit_idx is None:
                            break
                        conn.update(rem[hit_idx])
                        rem.pop(hit_idx)
                    else:
                        break
                comp_set, chart_verts, internal_edges, loops, chi, B = self.analyze_chart(comp, cuts)

            if B == 0:
                if chi <= 0:
                    cuts.update(self.open_genus_tree_cotree(comp, comp_set, internal_edges, set()))
                else:
                    sharp_int = [e for e in internal_edges if self.dihedral.get(e, 0.0) >= math.radians(65.0)]
                    if len(sharp_int) >= 4 and len(comp) <= 200:
                        cuts.update(self.open_polyhedral_box_net(comp, comp_set, internal_edges))
                    else:
                        pts = [(v, self.vert_pos[v]) for v in chart_verts if v in self.vert_pos]
                        if len(pts) < 2:
                            continue
                        spans = [
                            (max(p.x for _, p in pts) - min(p.x for _, p in pts), 0),
                            (max(p.y for _, p in pts) - min(p.y for _, p in pts), 1),
                            (max(p.z for _, p in pts) - min(p.z for _, p in pts), 2),
                        ]
                        spans.sort(reverse=True)
                        ax = spans[0][1]
                        if ax == 0:
                            kf = lambda it: (it[1].x, it[1].y, it[1].z)
                        elif ax == 1:
                            kf = lambda it: (it[1].y, it[1].z, it[1].x)
                        else:
                            kf = lambda it: (it[1].z, it[1].y, it[1].x)
                        attr_pts = [(v, p) for v, p in pts if any(f in self.attract_faces for f in v.link_faces)]
                        if len(attr_pts) >= 2:
                            v_min = min(attr_pts, key=kf)[0]
                            v_max = max(attr_pts, key=kf)[0]
                        else:
                            non_prot = [(v, p) for v, p in pts if not any(f in self.protect_faces for f in v.link_faces)]
                            pick_pts = non_prot if len(non_prot) >= 2 else pts
                            v_min = min(pick_pts, key=kf)[0]
                            v_max = max(pick_pts, key=kf)[0]
                        cuts.update(self.straight_path(internal_edges, [v_min], [v_max]))
            elif B == 1 and chi < 1:
                cuts.update(self.open_genus_tree_cotree(comp, comp_set, internal_edges, set(loops[0])))

    def _weld_parallel_tube_ribbons(self, barriers, hard_deg=72.0):
        """
        Protect polygonal tubes (6-sided, 8-sided, 12-sided bent pipes/frames!) from ever
        being shredded longitudinally into thin curved spaghetti strips (e.g. if an imported
        mesh has `not e.smooth` / auto-sharp set on all cylinder facets!).
        If >= 3 single-face-wide ribbon charts sit side-by-side sharing edges < hard_deg,
        re-weld them back into ONE intact cylindrical sleeve (which then opens cleanly along
        a single hidden back seam into a straight rectangle!).
        """
        charts = self.charts_from_cuts(barriers)
        if len(charts) < 3:
            return set(barriers), charts

        fc = {}
        is_ribbon = {}
        for cid, comp in enumerate(charts):
            cset = set(comp)
            for f in comp:
                fc[f] = cid
            # A 1-face-wide longitudinal ribbon has >= 3 faces and every face has <= 2 internal neighbors
            if len(comp) >= 3:
                max_deg = 0
                for f in comp:
                    deg = 0
                    for e in f.edges:
                        if e not in barriers:
                            lfs = [nf for nf in e.link_faces if nf in cset]
                            if len(lfs) == 2:
                                deg += 1
                    if deg > max_deg:
                        max_deg = deg
                is_ribbon[cid] = (max_deg <= 2)
            else:
                is_ribbon[cid] = False

        hard_rad = math.radians(hard_deg)
        ribbon_adj = defaultdict(set)
        soft_between = defaultdict(list)
        for e, f0, f1 in self.manifold:
            c0, c1 = fc[f0], fc[f1]
            if c0 != c1 and is_ribbon[c0] and is_ribbon[c1] and self.dihedral[e] < hard_rad:
                ribbon_adj[c0].add(c1)
                ribbon_adj[c1].add(c0)
                k = (c0, c1) if c0 < c1 else (c1, c0)
                soft_between[k].append(e)

        new_barriers = set(barriers)
        vis = set()
        for cid in list(ribbon_adj.keys()):
            if cid in vis:
                continue
            grp = []
            q = deque([cid])
            vis.add(cid)
            while q:
                cur = q.popleft()
                grp.append(cur)
                for nb in ribbon_adj[cur]:
                    if nb not in vis:
                        vis.add(nb)
                        q.append(nb)
            if len(grp) >= 3:
                gset = set(grp)
                for (a, b), es in soft_between.items():
                    if a in gset and b in gset:
                        new_barriers.difference_update(es)

        return new_barriers, self.charts_from_cuts(new_barriers)

    def _merge_small_scraps(self, barriers, min_area_frac=0.04):
        """
        Anti-confetti absorber: merges tiny bevel strips & micro-slivers cleanly into their
        best adjacent major chart WITHOUT EVER gluing >= 72° sharp end-caps back onto walls!
        """
        raw_charts = self.charts_from_cuts(barriers)
        if len(raw_charts) <= 1:
            return set(barriers), raw_charts

        fc = {}
        cf = {}
        ca = {}
        cn = {}
        cn_sum = {}
        for cid, comp in enumerate(raw_charts):
            cf[cid] = list(comp)
            ca[cid] = sum(self.face_areas[x] for x in comp)
            nav = Vector((0.0, 0.0, 0.0))
            for x in comp:
                nav += self.face_normals[x] * max(self.face_areas[x], 1e-8)
            cn_sum[cid] = nav
            cn[cid] = nav.normalized() if nav.length > 1e-10 else self.face_normals[comp[0]]
            for x in comp:
                fc[x] = cid

        changed = True
        passes_guard = 0
        while changed and passes_guard < 32:
            passes_guard += 1
            changed = False
            active_cids = [cid for cid, comp in cf.items() if comp]
            if len(active_cids) <= 1:
                break
            active_cids.sort(key=lambda c: ca[c])

            for cid in active_cids:
                comp = cf[cid]
                if not comp:
                    continue
                area_frac = ca[cid] / max(self.total_area, 1e-10)
                is_tiny = (area_frac < min_area_frac and len(comp) <= 4) or (area_frac < 0.012)
                if not is_tiny:
                    continue

                nb_info = defaultdict(lambda: [0.0, 0.0, False])
                for f in comp:
                    for e in f.edges:
                        lfs = [nf for nf in e.link_faces if nf in self.face_set]
                        if len(lfs) == 2:
                            nb_f = lfs[1] if lfs[0] == f else lfs[0]
                            nc = fc[nb_f]
                            if nc != cid:
                                elen = (self.vert_pos[e.verts[1]] - self.vert_pos[e.verts[0]]).length
                                nb_info[nc][0] += elen
                                nb_info[nc][1] += elen * self.dihedral.get(e, 0.0)
                                if not e.smooth:
                                    nb_info[nc][2] = True
                if not nb_info:
                    continue

                best_nb = None
                best_score = float("inf")
                for nc, (slen, wang, has_sharp) in nb_info.items():
                    avg_e_ang = wang / max(slen, 1e-9)
                    # NEVER merge across a genuine >= 72° sharp edge (keeps caps & 90° walls clean!)
                    if avg_e_ang >= math.radians(72.0):
                        continue
                    if has_sharp and area_frac >= 0.004:
                        continue
                    chart_ang = cn[cid].angle(cn[nc])
                    if chart_ang > math.radians(70.0):
                        continue
                    if any(self.face_normals[f].dot(cn[nc]) < -0.15 for f in comp):
                        continue
                    nb_is_major = (ca[nc] / max(self.total_area, 1e-10)) >= min_area_frac
                    major_bonus = -0.40 if nb_is_major else 0.0
                    score = avg_e_ang + major_bonus - 0.15 * min(1.0, slen)
                    if score < best_score:
                        best_score = score
                        best_nb = nc

                if best_nb is not None:
                    for f in comp:
                        fc[f] = best_nb
                    cf[best_nb].extend(comp)
                    ca[best_nb] += ca[cid]
                    cn_sum[best_nb] += cn_sum[cid]
                    nav = cn_sum[best_nb]
                    cn[best_nb] = nav.normalized() if nav.length > 1e-10 else cn[best_nb]
                    cf[cid] = []
                    changed = True

        final_cuts = {e for e, f0, f1 in self.manifold if fc[f0] != fc[f1]}
        return final_cuts, self.charts_from_cuts(final_cuts)

    def compute_initial_cuts(
        self,
        split_creases=True,
        crease_deg=74.0,
        organic_t_relief=False,
        split_parts=False,
        sensitive_parts=False,
        torso_mode="FRONT_BACK",
        split_distal=True,
        mid_limb=False,
    ):
        """
        Compute professional structural cuts automatically adapted to geometry type:
          - Organic smooth shells (heads, characters, creatures): clean quad-loop cavity & part
            detachment + symmetry-aligned back-midline pelt cut (ZERO cuts across the front face!).
          - Hard-surface meshes: sharp-edge-first cuts without fragmenting tubes or flat rings.
        """
        self.detached_parts_count = 0
        if self.is_organic:
            return self._compute_organic_cuts(
                crown_t_relief=organic_t_relief,
                split_parts=split_parts,
                sensitive_parts=sensitive_parts,
                torso_mode=torso_mode,
                split_distal=split_distal,
                mid_limb=mid_limb,
            )

        internal_cuts = set()
        claimed_hs = set()
        if self.cut_internal or split_parts:
            prev_ci = self.cut_internal
            self.cut_internal = True
            cav_c, cav_cl, cav_n = self._find_internal_cavities(
                is_x_sym=False, plane_x=0.0, sensitive=sensitive_parts
            )
            self.cut_internal = prev_ci
            internal_cuts.update(cav_c)
            claimed_hs.update(cav_cl)
            self.detached_parts_count += cav_n
        if split_parts:
            is_x_sym, plane_x, back_y_sign = self._detect_organic_symmetry_and_back()
            p_c, _, p_n = self._find_protruding_part_loops(
                is_x_sym=is_x_sym,
                plane_x=plane_x,
                back_y_sign=back_y_sign,
                exclude_faces=claimed_hs,
                sensitive=sensitive_parts,
            )
            internal_cuts.update(p_c)
            self.detached_parts_count += p_n
        cuts = set()
        if len(self.faces) <= 1:
            return cuts

        raw_user_sharps = {e for e, f0, f1 in self.manifold if not e.smooth}
        # Ignore bulk flat-shaded/FBX-imported sharp flags (> 80% of all manifold edges marked sharp)
        # and ignore coplanar (< 8 deg) sharp edges that would split flat faces for no reason!
        if len(raw_user_sharps) > len(self.manifold) * 0.80:
            user_sharps = set()
        else:
            user_sharps = {e for e in raw_user_sharps if self.dihedral.get(e, 0.0) >= math.radians(8.0)}

        # Open single-sided topological disk with NO user sharp edges & NO hard 74° corner
        if self.is_open_topological_disk() and not user_sharps:
            has_hard_fold = any(
                self.dihedral[e] >= math.radians(max(70.0, crease_deg)) for e, _, _ in self.manifold
            )
            if not (split_creases and has_hard_fold):
                return cuts | internal_cuts

        if split_creases and crease_deg > 0.0:
            sharp_rad = math.radians(crease_deg)
            concave_rad = math.radians(max(55.0, crease_deg - 12.0))
            ao_conc_rad = math.radians(22.0)
            ao_deep_rad = math.radians(15.0)
            barriers = {
                e for e, f0, f1 in self.manifold
                if (e in user_sharps)
                or (
                    (not (f0 in self.protect_faces and f1 in self.protect_faces))
                    and (
                        self.dihedral[e] >= sharp_rad
                        or (self.is_concave[e] and self.dihedral[e] >= concave_rad)
                        or (
                            self.use_ao_seams
                            and (
                                (self.edge_ao.get(e, 0.0) >= 0.34 and self.is_concave[e] and self.dihedral[e] >= ao_conc_rad)
                                or (self.edge_ao.get(e, 0.0) >= 0.62 and self.dihedral[e] >= ao_deep_rad)
                            )
                        )
                    )
                )
            }

            if barriers:
                # First re-weld any polygonal tube shredded by auto-sharp edges, then absorb tiny scraps
                barriers, _ = self._weld_parallel_tube_ribbons(barriers, hard_deg=max(72.0, crease_deg - 2.0))
                cuts, _ = self._merge_small_scraps(barriers, min_area_frac=0.04)

            cuts.update(internal_cuts)
            self.open_all_charts_to_disks(cuts)
            return cuts

        # Minimal Seams variant: honor user-marked sharp edges + cylindrical end-caps + deep concave loops
        if user_sharps:
            cuts, _ = self._merge_small_scraps(user_sharps, min_area_frac=0.02)

        flat_vis = set()
        flat_tol = math.radians(18.0)
        for f in self.faces:
            if f in flat_vis:
                continue
            if len(f.verts) >= 5:
                cap_e = [e for e in f.edges if len([nf for nf in e.link_faces if nf in self.face_set]) == 2]
                if len(cap_e) >= 5 and all(self.dihedral.get(e, 0.0) >= math.radians(65.0) for e in cap_e):
                    cuts.update(cap_e)
                    flat_vis.add(f)
                    continue
            fcomp = []
            q = deque([f])
            flat_vis.add(f)
            while q:
                cur = q.popleft()
                fcomp.append(cur)
                for e in cur.edges:
                    if self.dihedral.get(e, math.pi) < flat_tol:
                        lfs = [nf for nf in e.link_faces if nf in self.face_set]
                        if len(lfs) == 2:
                            nb = lfs[1] if lfs[0] == cur else lfs[0]
                            if nb not in flat_vis:
                                flat_vis.add(nb)
                                q.append(nb)
            if len(fcomp) >= 3:
                fset = set(fcomp)
                ring_edges = []
                for cf in fcomp:
                    for e in cf.edges:
                        lfs = [nf for nf in e.link_faces if nf in self.face_set]
                        if len(lfs) == 2 and ((lfs[0] in fset) ^ (lfs[1] in fset)):
                            ring_edges.append(e)
                if len(ring_edges) >= 7:
                    sharp_cnt = sum(1 for e in ring_edges if self.dihedral.get(e, 0.0) >= math.radians(55.0))
                    if sharp_cnt >= len(ring_edges) * 0.85:
                        ok_flat, _ = self.is_chart_flat_projectable(fcomp, set(ring_edges))
                        if ok_flat:
                            cuts.update(ring_edges)

        concave_barriers = {
            e for e, f0, f1 in self.manifold
            if self.is_concave[e] and self.dihedral[e] >= math.radians(70.0)
        }
        if concave_barriers:
            test_charts = self.charts_from_cuts(cuts | concave_barriers)
            if len(test_charts) >= 2:
                fc = {}
                ca = {}
                for cid, comp in enumerate(test_charts):
                    ca[cid] = sum(self.face_areas[x] for x in comp)
                    for x in comp:
                        fc[x] = cid
                for e in concave_barriers:
                    lfs = [nf for nf in e.link_faces if nf in self.face_set]
                    if len(lfs) == 2:
                        c0, c1 = fc[lfs[0]], fc[lfs[1]]
                        if c0 != c1 and ca[c0] >= self.total_area * 0.06 and ca[c1] >= self.total_area * 0.06:
                            cuts.add(e)

        cuts.update(internal_cuts)
        self.open_all_charts_to_disks(cuts)
        return cuts

    def refine_distorted_island(self, island_faces, uv_layer, cuts):
        """
        Phase 2: Measure REAL resulting UV distortion & flips on an island.
        Clean islands stay 100% uncut/whole; ONLY folded or severely stretched (> 3.4x)
        islands receive a single targeted relief cut.
        """
        if len(island_faces) < 2:
            return False

        pos_area = 0.0
        neg_area = 0.0
        face_ratios = []
        shear_bad_area = 0.0
        worst_shear_face = None
        worst_shear = 1.0

        for f in island_faces:
            sa = uv_utils.face_uv_signed_area(f, uv_layer)
            if sa > 1e-10:
                pos_area += sa
            elif sa < -1e-10:
                neg_area += -sa
            a3 = self.face_areas.get(f, 0.0)
            if a3 > 1e-10:
                face_ratios.append((f, math.sqrt(abs(sa) / a3), a3))

            # Exact world-space 2D Jacobian singular-value stretch (sigma_max / sigma_min)
            lps = list(f.loops)
            if len(lps) >= 3:
                p0 = self.vert_pos[lps[0].vert]
                uv0 = lps[0][uv_layer].uv
                f_max_asp = 1.0
                for i in range(1, len(lps) - 1):
                    p1 = self.vert_pos[lps[i].vert]
                    p2 = self.vert_pos[lps[i + 1].vert]
                    e1 = p1 - p0
                    e2 = p2 - p0
                    ta3 = 0.5 * e1.cross(e2).length
                    if ta3 < 1e-10:
                        continue
                    uv1 = lps[i][uv_layer].uv
                    uv2 = lps[i + 1][uv_layer].uv
                    du1 = uv1.x - uv0.x
                    dv1 = uv1.y - uv0.y
                    du2 = uv2.x - uv0.x
                    dv2 = uv2.y - uv0.y
                    det = du1 * dv2 - du2 * dv1
                    if abs(det) < 1e-10:
                        asp = 10.0
                    else:
                        inv_d = 1.0 / det
                        dp_du = (e1 * dv2 - e2 * dv1) * inv_d
                        dp_dv = (e2 * du1 - e1 * du2) * inv_d
                        e_dot = dp_du.dot(dp_du)
                        f_dot = dp_du.dot(dp_dv)
                        g_dot = dp_dv.dot(dp_dv)
                        tr = e_dot + g_dot
                        disc = math.sqrt(max(0.0, (e_dot - g_dot) * (e_dot - g_dot) + 4.0 * f_dot * f_dot))
                        lmax = max(0.5 * (tr + disc), 1e-12)
                        lmin = max(0.5 * (tr - disc), 1e-12)
                        asp = math.sqrt(lmax / lmin)
                    if asp > f_max_asp:
                        f_max_asp = asp
                    if asp > 2.85:
                        shear_bad_area += ta3
                if f_max_asp > worst_shear:
                    worst_shear = f_max_asp
                    worst_shear_face = f

        total_uv = pos_area + neg_area
        if total_uv <= 1e-10 or not face_ratios:
            return False

        is_folded = (min(pos_area, neg_area) / total_uv) > 0.02

        ratios_only = sorted(r for _, r, _ in face_ratios)
        med = ratios_only[len(ratios_only) // 2]
        bad_area = 0.0
        isl_3d = sum(a3 for _, _, a3 in face_ratios)
        worst_face = None
        worst_dev = 1.0

        if med > 1e-8 and isl_3d > 1e-10:
            for f, r, a3 in face_ratios:
                dev = max(r / med, med / max(r, 1e-9))
                if dev > 2.80:
                    bad_area += a3
                if dev > worst_dev:
                    worst_dev = dev
                    worst_face = f

        is_area_stretched = (bad_area / max(isl_3d, 1e-10)) > 0.11
        is_shear_stretched = (shear_bad_area / max(isl_3d, 1e-10)) > 0.13
        is_stretched = is_area_stretched or is_shear_stretched
        if is_shear_stretched and not is_area_stretched and worst_shear_face is not None:
            worst_face = worst_shear_face

        # Check 3: Intra-island self-overlap & local folds (exact parity with Select Overlaps!)
        # First attempt flip-free 2D anti-overlap lobe separation (resolves closely spaced toes/fingers
        # cleanly in-place with ZERO extra seams!). Only if overlaps STILL remain do we add a relief cut!
        has_self_overlap = False
        overlap_pair = None
        if 2 <= len(island_faces) <= 8000:
            ov_mod, rem_ov, rem_fl, ov_fpair = _resolve_island_uv_overlaps(island_faces, uv_layer, max_iters=36)
            if ov_mod:
                self.uv_fixed_in_place = True
                # Re-evaluate folded area after in-place untangle
                if is_folded and rem_fl == 0:
                    is_folded = False
            if rem_ov > 0:
                has_self_overlap = True
                overlap_pair = ov_fpair
                if ov_fpair is not None:
                    worst_face = ov_fpair[0]

        if not is_folded and not is_stretched and not has_self_overlap:
            return False

        # Organic guard: NEVER slash random diagonal cuts or 1-quad AO slivers on smooth skin!
        # `_resolve_island_uv_overlaps` already resolves interior folds (e.g. attached ears, eyelids)
        # via Tutte Harmonic + SLIM untangling with ZERO extra seams. Only add a surgical slit if
        # a persistent overlap remains AND the shortest pure-Euclidean slit does NOT pinch a sliver!
        if self.is_organic:
            if has_self_overlap and overlap_pair is not None:
                comp_set, chart_verts, internal_edges, loops, chi, B = self.analyze_chart(island_faces, cuts)
                if internal_edges:
                    b_verts = {v for lp in loops for v in lp}
                    fa, fb = overlap_pair
                    src_v = [v for v in fa.verts if v not in b_verts and not any(f in self.protect_faces for f in v.link_faces)]
                    if not src_v:
                        src_v = [v for v in fb.verts if v not in b_verts and not any(f in self.protect_faces for f in v.link_faces)]
                    if src_v and b_verts:
                        # Pure Euclidean adjacency with rim-peel repulsion (NEVER trace 1-quad parallel to outer border!)
                        rim_faces_org = {
                            f for f in island_faces
                            if any(
                                (e in cuts) or len([nf for nf in e.link_faces if nf in comp_set]) == 1
                                for e in f.edges
                            )
                        }
                        euc_adj = defaultdict(list)
                        for e in internal_edges:
                            u, v = e.verts[0], e.verts[1]
                            dv = self.vert_pos[v] - self.vert_pos[u]
                            elen = max(dv.length, 1e-6)
                            dh = dv / elen
                            par_pen = 1.0
                            if (u not in b_verts) and (v not in b_verts):
                                if any(nf in rim_faces_org for nf in e.link_faces if nf in comp_set):
                                    par_pen = 16.0
                            c = elen * self._edge_zone_multiplier(e) * par_pen
                            euc_adj[u].append((v, e, c, dh))
                            euc_adj[v].append((u, e, c, -dh))
                        path = self.straight_path(internal_edges, src_v, b_verts, adj=euc_adj)
                        if path and len(path) <= 14:
                            # Reject 1-quad parallel rim-peel slits!
                            non_anc = [pe for pe in path if (pe.verts[0] not in b_verts) and (pe.verts[1] not in b_verts)]
                            is_rim_peel = bool(non_anc) and (
                                sum(1 for pe in non_anc if any(nf in rim_faces_org for nf in pe.link_faces if nf in comp_set))
                                / float(len(non_anc))
                                >= 0.55
                            )
                            if not is_rim_peel:
                                # Reject any cut that pinches off a tiny sliver (< 18 faces) inside this island!
                                test_cuts = cuts | set(path)
                                sub_vis = set()
                                min_sub = len(island_faces)
                                n_sub = 0
                                for f0 in island_faces:
                                    if f0 in sub_vis:
                                        continue
                                    n_sub += 1
                                    sc_cnt = 0
                                    q = deque([f0])
                                    sub_vis.add(f0)
                                    while q:
                                        cur = q.popleft()
                                        sc_cnt += 1
                                        for e in cur.edges:
                                            if e in test_cuts:
                                                continue
                                            for nf in e.link_faces:
                                                if nf in comp_set and nf not in sub_vis:
                                                    sub_vis.add(nf)
                                                    q.append(nf)
                                    if sc_cnt < min_sub:
                                        min_sub = sc_cnt
                                if n_sub == 1 or min_sub >= 18:
                                    cuts.update(path)
                                    return True
                return False

            if (not is_folded) or ((min(pos_area, neg_area) / max(total_uv, 1e-10)) <= 0.06):
                return False
            comp_set, chart_verts, internal_edges, loops, chi, B = self.analyze_chart(island_faces, cuts)
            if not internal_edges:
                return False
            # Never run midline-to-plane_x back cuts on small detached lateral appendages (ears/cavities)!
            isl_area_org = sum(self.face_areas.get(f, 0.0) for f in island_faces)
            if B == 1 and isl_area_org < self.total_area * 0.12:
                return False
            is_x_sym, plane_x, back_y_sign = self._detect_organic_symmetry_and_back()
            b_verts = {v for lp in loops for v in lp}
            back_interior = [
                v for v in chart_verts
                if v not in b_verts
                and not any(f in self.protect_faces for f in v.link_faces)
                and ((self.vert_pos[v].y - self.mid_y) * back_y_sign) >= -self.span_y * 0.05
            ]
            if back_interior and b_verts:
                v_seed = max(back_interior, key=lambda v: self.vert_pos[v].z)
                path = self._organic_midline_back_path(internal_edges, [v_seed], b_verts, is_x_sym, plane_x, back_y_sign)
                if path:
                    cuts.update(path)
                    return True
            return False

        comp_set, chart_verts, internal_edges, loops, chi, B = self.analyze_chart(island_faces, cuts)
        if not internal_edges:
            return False

        isl_total_a = sum(self.face_areas[f] for f in island_faces)
        # Try explicit user sharp edges first, then cleanest structural sharp creases (60° -> 44° -> 30°)
        barrier_candidates = [
            {e for e in internal_edges if not e.smooth},
            {e for e in internal_edges if self.dihedral.get(e, 0.0) >= math.radians(68.0)},
            {e for e in internal_edges if self.dihedral.get(e, 0.0) >= math.radians(52.0)},
        ]
        for barriers in barrier_candidates:
            if not barriers:
                continue
            sub_vis = set()
            sub_charts = []
            for f in island_faces:
                if f in sub_vis:
                    continue
                sc = []
                q = deque([f])
                sub_vis.add(f)
                while q:
                    cur = q.popleft()
                    sc.append(cur)
                    for e in cur.edges:
                        if e in cuts or e in barriers:
                            continue
                        lfs = [nf for nf in e.link_faces if nf in comp_set]
                        if len(lfs) == 2:
                            nb = lfs[1] if lfs[0] == cur else lfs[0]
                            if nb not in sub_vis:
                                sub_vis.add(nb)
                                q.append(nb)
                sub_charts.append(sc)

            if len(sub_charts) >= 2:
                largest = set(max(sub_charts, key=lambda sc: sum(self.face_areas[x] for x in sc)))
                la = sum(self.face_areas[x] for x in largest)
                if 0.12 * isl_total_a <= la <= 0.88 * isl_total_a:
                    new_cuts = set()
                    for e in barriers:
                        lfs = [nf for nf in e.link_faces if nf in comp_set]
                        if len(lfs) == 2 and ((lfs[0] in largest) ^ (lfs[1] in largest)):
                            new_cuts.add(e)
                    if new_cuts:
                        cuts.update(new_cuts)
                        self.open_all_charts_to_disks(cuts)
                        return True

        # If two faces collided in 2D self-overlap, split cleanly across the midpoint between them!
        if overlap_pair is not None:
            fa, fb = overlap_pair
            da = {fa: 0}
            qa = deque([fa])
            while qa:
                cur = qa.popleft()
                for e in cur.edges:
                    if e in cuts:
                        continue
                    lfs = [nf for nf in e.link_faces if nf in comp_set]
                    if len(lfs) == 2:
                        nb = lfs[1] if lfs[0] == cur else lfs[0]
                        if nb not in da:
                            da[nb] = da[cur] + 1
                            qa.append(nb)
            db = {fb: 0}
            qb = deque([fb])
            while qb:
                cur = qb.popleft()
                for e in cur.edges:
                    if e in cuts:
                        continue
                    lfs = [nf for nf in e.link_faces if nf in comp_set]
                    if len(lfs) == 2:
                        nb = lfs[1] if lfs[0] == cur else lfs[0]
                        if nb not in db:
                            db[nb] = db[cur] + 1
                            qb.append(nb)
            side_a = {f for f in island_faces if da.get(f, 999999) <= db.get(f, 999999)}
            if 0 < len(side_a) < len(island_faces):
                sep_cuts = {
                    e for e in internal_edges
                    for lfs in ([nf for nf in e.link_faces if nf in comp_set],)
                    if len(lfs) == 2 and ((lfs[0] in side_a) ^ (lfs[1] in side_a))
                }
                if sep_cuts:
                    cuts.update(sep_cuts)
                    self.open_all_charts_to_disks(cuts)
                    return True

        b_verts = {v for lp in loops for v in lp}
        if worst_face is not None and b_verts:
            src_verts = [v for v in worst_face.verts if v not in b_verts]
            if src_verts:
                path = self.straight_path(internal_edges, src_verts, b_verts)
                if path:
                    cuts.update(path)
                    return True

        return False

    def split_ultra_long_strip(self, island_faces, uv_layer, cuts, total_scene_3d_area):
        """
        If an unwrapped tubular strip is extremely long and narrow in TRUE 3D WORLD SPACE
        (aspect >= 6.5:1 and real 3D length > 0.92 * sqrt(total_scene_3d_area)), bisect it
        cleanly across its middle cross-section edge ring so it never bottlenecks packing!
        """
        if len(island_faces) < 8 or total_scene_3d_area <= 1e-10:
            return False
        min_u, min_v, max_u, max_v = uv_utils.island_uv_bounds(island_faces, uv_layer)
        w = max_u - min_u
        h = max_v - min_v
        long_side = max(w, h)
        short_side = max(min(w, h), 1e-7)
        if (long_side / short_side) < 8.0:
            return False

        a_uv = uv_utils.island_uv_area(island_faces, uv_layer)
        a_3d = sum(self.face_areas.get(f, 0.0) for f in island_faces)
        if a_uv <= 1e-10 or a_3d <= 1e-10:
            return False
        world_long = long_side * math.sqrt(a_3d / a_uv)
        if world_long < math.sqrt(total_scene_3d_area) * 1.15:
            return False

        # Bisect cleanly along the longest UV axis at the midpoint!
        use_u = (w >= h)
        mid = 0.5 * (min_u + max_u) if use_u else 0.5 * (min_v + max_v)
        comp_set = set(island_faces)
        side_a = set()
        for f in island_faces:
            vals = [lp[uv_layer].uv.x if use_u else lp[uv_layer].uv.y for lp in f.loops]
            if (sum(vals) / len(vals)) < mid:
                side_a.add(f)

        if not side_a or len(side_a) == len(island_faces):
            return False

        ring_cuts = set()
        for f in side_a:
            for e in f.edges:
                if e in cuts:
                    continue
                lfs = [nf for nf in e.link_faces if nf in comp_set]
                if len(lfs) == 2 and ((lfs[0] in side_a) ^ (lfs[1] in side_a)):
                    ring_cuts.add(e)
        if ring_cuts:
            cuts.update(ring_cuts)
            return True
        return False


def _find_island_uv_overlaps_np(uv, tris, face_ids, shrink_s=0.996, skip_shared_verts=False):
    """NumPy-vectorized intra-island overlap detector with 100% parity to ops_check.BETTERUV_OT_select_overlaps."""
    n_t = len(tris)
    if n_t < 2:
        return []
    t_arr = np.asarray(tris, dtype=np.int32)
    pts = uv[t_arr]  # (N, 3, 2)
    fids_arr = np.asarray(face_ids, dtype=np.int32)
    return ops_check.find_overlapping_tri_pairs_np(
        pts,
        fids_arr,
        shrink_s=shrink_s,
        vert_tri_ids=(t_arr if skip_shared_verts else None),
    )


def _per_tri_flip_free_t(uv, step_vec, i0, i1, i2, valid_now, orient_sign):
    """Exact analytic per-triangle flip-free max step t in (0, 1] for all valid triangles."""
    p1 = uv[i1] - uv[i0]
    p2 = uv[i2] - uv[i0]
    q1 = step_vec[i1] - step_vec[i0]
    q2 = step_vec[i2] - step_vec[i0]
    c0 = (p1[:, 0] * p2[:, 1] - p1[:, 1] * p2[:, 0]) * orient_sign
    c1 = (p1[:, 0] * q2[:, 1] - p1[:, 1] * q2[:, 0] + q1[:, 0] * p2[:, 1] - q1[:, 1] * p2[:, 0]) * orient_sign
    c2 = (q1[:, 0] * q2[:, 1] - q1[:, 1] * q2[:, 0]) * orient_sign
    t_tri = np.ones(len(i0), dtype=np.float64)
    idx_chk = np.flatnonzero(valid_now & (c0 > 1e-14))
    if idx_chk.size == 0:
        return t_tri
    a_q = c2[idx_chk]
    b_q = c1[idx_chk]
    c_q = c0[idx_chk]
    lin = np.abs(a_q) < 1e-14
    if np.any(lin):
        li = idx_chk[lin]
        bl = b_q[lin]
        cl = c_q[lin]
        neg_b = bl < -1e-14
        if np.any(neg_b):
            r = -cl[neg_b] / bl[neg_b]
            pos = (r > 0.0) & (r < 1.0)
            if np.any(pos):
                t_tri[li[neg_b][pos]] = np.minimum(t_tri[li[neg_b][pos]], r[pos])
    quad = ~lin
    if np.any(quad):
        qi = idx_chk[quad]
        aq = a_q[quad]
        bq = b_q[quad]
        cq = c_q[quad]
        disc = bq * bq - 4.0 * aq * cq
        hr = disc >= 0.0
        if np.any(hr):
            hi = qi[hr]
            sd = np.sqrt(disc[hr])
            aa = aq[hr]
            bb = bq[hr]
            for rr in ((-bb - sd) / (2.0 * aa), (-bb + sd) / (2.0 * aa)):
                pos = (rr > 0.0) & (rr < 1.0)
                if np.any(pos):
                    t_tri[hi[pos]] = np.minimum(t_tri[hi[pos]], rr[pos])
    return t_tri


def _tutte_untangle_local_interior_folds(uv, tris, face_ids, i0, i1, i2, v_adj, b_verts, orient_sign):
    """
    Exact Local Tutte Harmonic Embedding Untangler:
      - Isolates any cluster of inverted (`det <= 0`) or overlapping interior triangles
        (e.g. an attached protruding ear folded onto the skull when AO=OFF, or pinched eyelids).
      - Expands a local 3..7 ring collar strictly inside the island and solves the exact
        convex-combination harmonic system (`uv[v] = mean(uv[nb])`) on interior patch vertices.
      - By Tutte's Spring Embedding Theorem, unfolds deeply folded interior pockets to
        0 flips & 0 overlaps in 2D WITHOUT adding a single extra UV seam!
    Returns `(uv_new, did_improve, untangled_verts_set)`.
    """
    du1 = uv[i1] - uv[i0]
    du2 = uv[i2] - uv[i0]
    cur_det = (du1[:, 0] * du2[:, 1] - du1[:, 1] * du2[:, 0]) * orient_sign
    init_flips = np.flatnonzero(cur_det <= 1e-12)
    init_pairs = _find_island_uv_overlaps_np(uv, tris, face_ids, shrink_s=0.996, skip_shared_verts=False)
    if init_flips.size == 0 and not init_pairs:
        return uv, False, set()

    # Collect interior seed vertices involved in flips or overlaps
    seed_verts = set()
    for ti in init_flips:
        for v in tris[ti]:
            if v not in b_verts:
                seed_verts.add(v)
    for ia, ib in init_pairs:
        for ti in (ia, ib):
            for v in tris[ti]:
                if v not in b_verts:
                    seed_verts.add(v)
    if not seed_verts:
        return uv, False, set()

    best_uv = uv.copy()
    best_flips = int(init_flips.size)
    best_ovs = len(init_pairs)
    best_untangled = set()

    # Try progressively wider harmonic collars (2 -> 4 -> 6 rings) until flips & overlaps vanish!
    for ring_expand in (2, 4, 6):
        patch_verts = set(seed_verts)
        frontier = set(seed_verts)
        for _ in range(ring_expand):
            nxt = set()
            for v in frontier:
                for nb in v_adj[v]:
                    if nb not in patch_verts and nb not in b_verts:
                        patch_verts.add(nb)
                        nxt.add(nb)
            if not nxt:
                break
            frontier = nxt
        if not patch_verts:
            continue

        cand = best_uv.copy()
        p_list = sorted(patch_verts)
        nb_lists = [list(v_adj[v]) for v in p_list]

        # Gauss-Seidel SOR (omega=1.40) converges to exact Tutte harmonic equilibrium in ~70 sweeps!
        omega = 1.40
        for _ in range(72):
            max_d2 = 0.0
            for v, nbs in zip(p_list, nb_lists):
                if not nbs:
                    continue
                avg = np.mean(cand[nbs], axis=0)
                dx = (avg[0] - cand[v, 0]) * omega
                dy = (avg[1] - cand[v, 1]) * omega
                cand[v, 0] += dx
                cand[v, 1] += dy
                d2 = dx * dx + dy * dy
                if d2 > max_d2:
                    max_d2 = d2
            if max_d2 < 1e-12:
                break

        c_du1 = cand[i1] - cand[i0]
        c_du2 = cand[i2] - cand[i0]
        c_flips = int(np.sum(((c_du1[:, 0] * c_du2[:, 1] - c_du1[:, 1] * c_du2[:, 0]) * orient_sign) <= 1e-12))
        c_pairs = _find_island_uv_overlaps_np(cand, tris, face_ids, shrink_s=0.996, skip_shared_verts=False)
        c_ovs = len(c_pairs)

        # Accept if strictly fewer (overlaps + flips) and never increases flips!
        if (c_ovs + c_flips) < (best_ovs + best_flips) and c_flips <= best_flips:
            best_uv = cand
            best_flips = c_flips
            best_ovs = c_ovs
            best_untangled = set(patch_verts)
            if best_flips == 0 and best_ovs == 0:
                break

    improved = (best_ovs < len(init_pairs)) or (best_flips < int(init_flips.size))
    return best_uv, improved, best_untangled


def _resolve_island_uv_overlaps(island_faces, uv_layer, max_iters=36):
    """
    Two-Stage Flip-Free 2D Anti-Overlap Solver:
      - Stage 0 (Local Tutte Harmonic Untangler): unfolds deeply folded interior pockets
        (e.g. attached protruding ears when AO=OFF, eyelids, creases) cleanly with ZERO seams!
      - Stage 1 (Boundary Lobe Repulsion): fans colliding boundary lobes (toes/fingers/cut lips)
        apart with true per-vertex analytic flip-free damping (never globally frozen by 1 tight tri!).
    Returns `(modified, rem_overlaps, rem_flips, first_overlap_face_pair)`.
    """
    if len(island_faces) < 2 or len(island_faces) > 8000:
        return False, 0, 0, None

    node_map = {}
    uvs_list = []
    node_loops = []
    tris = []
    face_ids = []
    face_refs = []

    for fi, f in enumerate(island_faces):
        lps = list(f.loops)
        m = len(lps)
        if m < 3 or m > 4:
            continue
        f_nodes = []
        for lp in lps:
            uv = lp[uv_layer].uv
            if not (math.isfinite(uv.x) and math.isfinite(uv.y)):
                return False, 0, 0, None
            key = (lp.vert.index, round(uv.x / 1e-4), round(uv.y / 1e-4))
            idx = node_map.get(key)
            if idx is None:
                idx = len(uvs_list)
                node_map[key] = idx
                uvs_list.append((uv.x, uv.y))
                node_loops.append([lp])
            else:
                node_loops[idx].append(lp)
            f_nodes.append(idx)
        for k in range(1, m - 1):
            a, b, c = f_nodes[0], f_nodes[k], f_nodes[k + 1]
            if a != b and b != c and c != a:
                tris.append((a, b, c))
                face_ids.append(fi)
                face_refs.append(f)

    V = len(uvs_list)
    if V < 4 or len(tris) < 2:
        return False, 0, 0, None

    uv = np.asarray(uvs_list, dtype=np.float64)
    t_arr = np.asarray(tris, dtype=np.int32)
    i0, i1, i2 = t_arr[:, 0], t_arr[:, 1], t_arr[:, 2]

    du1 = uv[i1] - uv[i0]
    du2 = uv[i2] - uv[i0]
    s_area = 0.5 * (du1[:, 0] * du2[:, 1] - du1[:, 1] * du2[:, 0])
    orient_sign = -1.0 if float(np.sum(s_area)) < 0.0 else 1.0

    # Fast initial check: 0 ms extra work on already-clean islands!
    init_pairs = _find_island_uv_overlaps_np(uv, tris, face_ids, shrink_s=0.996, skip_shared_verts=False)
    cur_det = (du1[:, 0] * du2[:, 1] - du1[:, 1] * du2[:, 0]) * orient_sign
    init_flips = np.flatnonzero(cur_det <= 1e-12)
    if not init_pairs and init_flips.size == 0:
        return False, 0, 0, None

    v_adj = defaultdict(set)
    e_cnt = defaultdict(int)
    for a, b, c in tris:
        for u, v in ((a, b), (b, c), (c, a)):
            v_adj[u].add(v)
            v_adj[v].add(u)
            ek = (u, v) if u < v else (v, u)
            e_cnt[ek] += 1
    b_verts = {v for (u, w), cnt in e_cnt.items() if cnt == 1 for v in (u, w)}

    modified = False
    # Stage 0: Unfold any interior folded/overlapping pockets via Local Tutte Harmonic Embedding!
    uv_tutte, tutte_ok, _ = _tutte_untangle_local_interior_folds(
        uv, tris, face_ids, i0, i1, i2, v_adj, b_verts, orient_sign
    )
    if tutte_ok:
        uv = uv_tutte
        modified = True

    margin_pass_done = False

    for _ in range(max_iters):
        if margin_pass_done:
            pairs = _find_island_uv_overlaps_np(uv, tris, face_ids, shrink_s=1.008, skip_shared_verts=True)
        else:
            pairs = _find_island_uv_overlaps_np(uv, tris, face_ids, shrink_s=0.996, skip_shared_verts=False)
        du1 = uv[i1] - uv[i0]
        du2 = uv[i2] - uv[i0]
        cur_det = (du1[:, 0] * du2[:, 1] - du1[:, 1] * du2[:, 0]) * orient_sign
        flipped = np.flatnonzero(cur_det <= 1e-12)

        if not pairs and flipped.size == 0:
            if not margin_pass_done:
                margin_pass_done = True
                pairs = _find_island_uv_overlaps_np(uv, tris, face_ids, shrink_s=1.008, skip_shared_verts=True)
                if not pairs:
                    break
            else:
                break

        disp = np.zeros_like(uv)
        w_cnt = np.zeros(V, dtype=np.float64)
        active_verts = set()
        step_scale = 0.14 if margin_pass_done else 0.30

        for ia, ib in pairs:
            ta = tris[ia]
            tb = tris[ib]
            sa = set(ta)
            sb = set(tb)
            ca = (uv[ta[0]] + uv[ta[1]] + uv[ta[2]]) / 3.0
            cb = (uv[tb[0]] + uv[tb[1]] + uv[tb[2]]) / 3.0
            d = cb - ca
            dl = float(np.hypot(d[0], d[1]))
            la = max(float(np.linalg.norm(uv[ta[1]] - uv[ta[0]])), float(np.linalg.norm(uv[ta[2]] - uv[ta[0]])), 1e-5)
            lb = max(float(np.linalg.norm(uv[tb[1]] - uv[tb[0]])), float(np.linalg.norm(uv[tb[2]] - uv[tb[0]])), 1e-5)
            step = step_scale * min(la, lb)
            dir_v = (d / dl) if dl > 1e-9 else np.array([1.0, 0.0], dtype=np.float64)

            only_a = sa - sb
            only_b = sb - sa
            for side_verts, sign, opp_verts in ((only_a, -1.0, sb), (only_b, 1.0, sa)):
                if not side_verts:
                    continue
                ring = set(side_verts)
                seen_s = set(side_verts) | set(opp_verts)
                for r_idx, decay in enumerate((1.0, 0.55, 0.25)):
                    for v in ring:
                        disp[v] += dir_v * (sign * step * decay)
                        w_cnt[v] += decay
                        active_verts.add(v)
                    if r_idx < 2:
                        nxt = set()
                        for v in ring:
                            for nb in v_adj[v]:
                                if nb not in seen_s:
                                    seen_s.add(nb)
                                    nxt.add(nb)
                        ring = nxt

        for fi_t in flipped:
            for v in tris[fi_t]:
                nbs = v_adj[v]
                if nbs:
                    avg_nb = np.mean(uv[list(nbs)], axis=0)
                    disp[v] += (avg_nb - uv[v]) * 0.70
                    w_cnt[v] += 1.0
                    active_verts.add(v)

        mask = w_cnt > 1e-9
        if not np.any(mask):
            break
        step_vec = np.zeros_like(uv)
        step_vec[mask] = disp[mask] / w_cnt[mask, None]

        # Local harmonic smoothing on nearby interior vertices so quads stay smooth and untangled
        nb_zone = set(active_verts)
        for _ in range(2):
            for v in list(nb_zone):
                nb_zone.update(v_adj[v])
        for v in nb_zone:
            if v not in b_verts and v not in active_verts:
                nbs = list(v_adj[v])
                if nbs:
                    avg_nb = np.mean(uv[nbs] + step_vec[nbs], axis=0)
                    step_vec[v] = (avg_nb - uv[v]) * 0.45

        # True per-vertex analytic flip-free damping: freeze ONLY vertices of stubbornly tight
        # triangles instead of letting 1 tight triangle freeze `t_glob` for the entire island!
        valid_now = cur_det > 1e-12
        for _ in range(4):
            t_tri = _per_tri_flip_free_t(uv, step_vec, i0, i1, i2, valid_now, orient_sign)
            bad = np.flatnonzero(t_tri < 0.999)
            if bad.size == 0:
                break
            v_scale = np.ones(V, dtype=np.float64)
            for ti in bad:
                ts = float(t_tri[ti]) * 0.72
                if ts < 0.02:
                    ts = 0.0
                for v in tris[ti]:
                    if ts < v_scale[v]:
                        v_scale[v] = ts
            step_vec *= v_scale[:, None]

        t_tri_fin = _per_tri_flip_free_t(uv, step_vec, i0, i1, i2, valid_now, orient_sign)
        still_bad = np.flatnonzero(t_tri_fin < 0.999)
        if still_bad.size > 0:
            for ti in still_bad:
                for v in tris[ti]:
                    step_vec[v] = 0.0
            t_tri_fin = _per_tri_flip_free_t(uv, step_vec, i0, i1, i2, valid_now, orient_sign)

        if float(np.max(np.abs(step_vec))) < 1e-9:
            break
        t_glob = min(1.0, float(np.min(t_tri_fin)) * 0.88)
        if t_glob < 1e-5:
            break
        uv = uv + t_glob * step_vec
        modified = True
        if margin_pass_done:
            break

    rem_pairs = _find_island_uv_overlaps_np(uv, tris, face_ids, shrink_s=0.996, skip_shared_verts=False)
    du1 = uv[i1] - uv[i0]
    du2 = uv[i2] - uv[i0]
    rem_flips = int(np.sum(((du1[:, 0] * du2[:, 1] - du1[:, 1] * du2[:, 0]) * orient_sign) <= 1e-12))

    # Write back only if we genuinely reduced overlaps/flips (or ran clean breathing-gap separation)
    if modified and (len(rem_pairs) <= len(init_pairs) and rem_flips <= init_flips.size):
        for idx, lps in enumerate(node_loops):
            nu = float(uv[idx, 0])
            nv = float(uv[idx, 1])
            for lp in lps:
                lp[uv_layer].uv.x = nu
                lp[uv_layer].uv.y = nv
    else:
        modified = False

    first_pair = (face_refs[rem_pairs[0][0]], face_refs[rem_pairs[0][1]]) if rem_pairs else None
    return modified, len(rem_pairs), rem_flips, first_pair


def _arap_reduce_island_stretch(island_faces, uv_layer, matrix_world, iterations=18):
    """
    Fast pure-NumPy Local-Global ARAP (As-Rigid-As-Possible) UV stretch optimizer.
    Minimizes BOTH area distortion AND angle/shear stretch on an unwrapped island
    directly against true 3D world-space triangle shapes — adding ZERO extra seams
    and preserving straight hard-surface edges!
    Strict flip-guard & energy-guard ensure it NEVER flips faces or worsens stretch.
    """
    if len(island_faces) < 2 or len(island_faces) > 2500:
        return False
    # Skip islands with concave ngons (>4 verts) where fan triangulation could cross outside
    if any(len(f.loops) > 4 or len(f.loops) < 3 for f in island_faces):
        return False

    node_map = {}
    verts_3d = []
    uvs_init = []
    node_loops = []
    tris = []

    for f in island_faces:
        lps = list(f.loops)
        f_nodes = []
        for lp in lps:
            uv = lp[uv_layer].uv
            if not (math.isfinite(uv.x) and math.isfinite(uv.y)):
                return False
            key = (lp.vert.index, round(uv.x / 1e-4), round(uv.y / 1e-4))
            idx = node_map.get(key)
            if idx is None:
                idx = len(verts_3d)
                node_map[key] = idx
                wco = matrix_world @ lp.vert.co
                verts_3d.append((wco.x, wco.y, wco.z))
                uvs_init.append((uv.x, uv.y))
                node_loops.append([lp])
            else:
                node_loops[idx].append(lp)
            f_nodes.append(idx)
        for i in range(1, len(f_nodes) - 1):
            a, b, c = f_nodes[0], f_nodes[i], f_nodes[i + 1]
            if a != b and b != c and c != a:
                tris.append((a, b, c))

    V = len(verts_3d)
    if V < 3 or not tris:
        return False

    v3 = np.asarray(verts_3d, dtype=np.float64)
    t_arr = np.asarray(tris, dtype=np.int32)
    uv = np.asarray(uvs_init, dtype=np.float64)

    p0 = v3[t_arr[:, 0]]
    p1 = v3[t_arr[:, 1]]
    p2 = v3[t_arr[:, 2]]
    e1 = p1 - p0
    e2 = p2 - p0
    l1 = np.linalg.norm(e1, axis=1)
    n_vec = np.cross(e1, e2)
    area_3d = 0.5 * np.linalg.norm(n_vec, axis=1)
    valid = (l1 > 1e-10) & (area_3d > 1e-10)
    if not np.any(valid):
        return False

    t_arr = t_arr[valid]
    e1 = e1[valid]
    e2 = e2[valid]
    l1 = l1[valid]
    area_3d = area_3d[valid]

    i0, i1, i2 = t_arr[:, 0], t_arr[:, 1], t_arr[:, 2]
    du1 = uv[i1] - uv[i0]
    du2 = uv[i2] - uv[i0]
    signed_uv_a = 0.5 * (du1[:, 0] * du2[:, 1] - du1[:, 1] * du2[:, 0])
    total_uv_a = float(np.sum(np.abs(signed_uv_a)))
    total_3d_a = float(np.sum(area_3d))
    if total_uv_a < 1e-12 or total_3d_a < 1e-12:
        return False

    # Ensure reference triangles match the island's dominant UV winding
    sign_flip = -1.0 if float(np.sum(signed_uv_a)) < 0.0 else 1.0
    g_scale = math.sqrt(total_uv_a / total_3d_a)

    u_hat = e1 / l1[:, None]
    x2_u = np.sum(e2 * u_hat, axis=1)
    x2_v = np.sqrt(np.maximum(np.sum(e2 * e2, axis=1) - x2_u * x2_u, 1e-16)) * sign_flip

    ref = np.zeros((len(t_arr), 3, 2), dtype=np.float64)
    ref[:, 1, 0] = l1 * g_scale
    ref[:, 2, 0] = x2_u * g_scale
    ref[:, 2, 1] = x2_v * g_scale

    d01 = ref[:, 1] - ref[:, 0]
    d12 = ref[:, 2] - ref[:, 1]
    d20 = ref[:, 0] - ref[:, 2]

    # Measure area-weighted isometric stretch energy
    def _eval_energy(u_arr):
        uu1 = u_arr[i1] - u_arr[i0]
        uu2 = u_arr[i2] - u_arr[i0]
        r1x = np.where(np.abs(ref[:, 1, 0]) > 1e-12, ref[:, 1, 0], 1e-12)
        r2y = np.where(np.abs(ref[:, 2, 1]) > 1e-12, ref[:, 2, 1], 1e-12)
        j00 = uu1[:, 0] / r1x
        j10 = uu1[:, 1] / r1x
        j01 = (uu2[:, 0] - j00 * ref[:, 2, 0]) / r2y
        j11 = (uu2[:, 1] - j10 * ref[:, 2, 0]) / r2y
        frob2 = j00 * j00 + j01 * j01 + j10 * j10 + j11 * j11
        det_j = j00 * j11 - j01 * j10
        s_sum = np.sqrt(np.maximum(frob2 + 2.0 * det_j, 0.0))
        energy = float(np.sum(area_3d * np.maximum(0.0, frob2 - 2.0 * s_sum + 2.0)) / total_3d_a)
        flips = int(np.sum(det_j < -1e-8))
        return energy, flips

    e_init, flips_init = _eval_energy(uv)
    # Already ultra-low stretch (e.g. flat plate / straight strip) -> leave completely untouched!
    if e_init < 0.025:
        return False

    a2 = np.maximum(2.0 * area_3d * g_scale * g_scale, 1e-12)
    cot0 = np.clip(np.sum(d01 * (-d20), axis=1) / a2, 0.05, 20.0)
    cot1 = np.clip(np.sum(d12 * (-d01), axis=1) / a2, 0.05, 20.0)
    cot2 = np.clip(np.sum(d20 * (-d12), axis=1) / a2, 0.05, 20.0)

    w_sum = np.zeros(V, dtype=np.float64)
    np.add.at(w_sum, i0, cot1 + cot2)
    np.add.at(w_sum, i1, cot0 + cot2)
    np.add.at(w_sum, i2, cot0 + cot1)
    w_sum = np.maximum(w_sum, 1e-12)

    orig_center = uv.mean(axis=0)
    best_uv = uv.copy()
    best_e = e_init
    omega = 1.2

    for _ in range(iterations):
        u01 = uv[i1] - uv[i0]
        u12 = uv[i2] - uv[i1]
        u20 = uv[i0] - uv[i2]

        a = (
            cot2 * (d01[:, 0] * u01[:, 0] + d01[:, 1] * u01[:, 1])
            + cot0 * (d12[:, 0] * u12[:, 0] + d12[:, 1] * u12[:, 1])
            + cot1 * (d20[:, 0] * u20[:, 0] + d20[:, 1] * u20[:, 1])
        )
        b = (
            cot2 * (d01[:, 0] * u01[:, 1] - d01[:, 1] * u01[:, 0])
            + cot0 * (d12[:, 0] * u12[:, 1] - d12[:, 1] * u12[:, 0])
            + cot1 * (d20[:, 0] * u20[:, 1] - d20[:, 1] * u20[:, 0])
        )
        norm = np.maximum(np.hypot(a, b), 1e-12)
        ct = a / norm
        st = b / norm

        r01 = np.stack([ct * d01[:, 0] - st * d01[:, 1], st * d01[:, 0] + ct * d01[:, 1]], axis=1)
        r12 = np.stack([ct * d12[:, 0] - st * d12[:, 1], st * d12[:, 0] + ct * d12[:, 1]], axis=1)
        r20 = np.stack([ct * d20[:, 0] - st * d20[:, 1], st * d20[:, 0] + ct * d20[:, 1]], axis=1)

        rhs = np.zeros((V, 2), dtype=np.float64)
        np.add.at(rhs, i0, cot2[:, None] * (uv[i1] - r01))
        np.add.at(rhs, i1, cot2[:, None] * (uv[i0] + r01))
        np.add.at(rhs, i1, cot0[:, None] * (uv[i2] - r12))
        np.add.at(rhs, i2, cot0[:, None] * (uv[i1] + r12))
        np.add.at(rhs, i2, cot1[:, None] * (uv[i0] - r20))
        np.add.at(rhs, i0, cot1[:, None] * (uv[i2] + r20))

        target = rhs / w_sum[:, None]
        uv = uv + omega * (target - uv)
        uv += (orig_center - uv.mean(axis=0))

        e_cur, fl_cur = _eval_energy(uv)
        if fl_cur <= flips_init and e_cur < best_e:
            best_e = e_cur
            best_uv = uv.copy()

    if best_e >= e_init * 0.90:
        return False

    for idx, lps in enumerate(node_loops):
        nu = float(best_uv[idx, 0])
        nv = float(best_uv[idx, 1])
        for lp in lps:
            lp[uv_layer].uv.x = nu
            lp[uv_layer].uv.y = nv
    return True


def _should_use_native_unwrap(context):
    """Return True when the C++17 Multi-Thread Universal Unwrap engine is loaded and enabled."""
    if not pack_native.has_native_unwrap():
        return False
    try:
        from . import properties
        prefs = properties.get_addon_prefs(context)
        if prefs is not None and getattr(prefs, "pack_engine", "AUTO") == "PYTHON":
            return False
    except Exception:
        pass
    return True


def _extract_shell_native_arrays(shell_faces, matrix_world, protect_faces, attract_faces):
    """
    Pack a connected BMesh shell into flat zero-copy NumPy arrays for `buv_unwrap_compute_seams`.
    Returns `(v_xyz, fo, fi, ev, es, fz, bm_edge_indices, bm_face_indices)`.
    """
    v_to_local = {}
    v_coords = []
    e_to_local = {}
    e_verts = []
    e_sharp = []
    bm_edge_indices = []
    bm_face_indices = []
    fo = [0]
    fi = []
    fz = []

    p_set = protect_faces or set()
    a_set = attract_faces or set()

    for f in shell_faces:
        bm_face_indices.append(f.index)
        if f in p_set:
            fz.append(1)
        elif f in a_set:
            fz.append(2)
        else:
            fz.append(0)
        for v in f.verts:
            lv = v_to_local.get(v)
            if lv is None:
                lv = len(v_coords) // 3
                v_to_local[v] = lv
                wco = matrix_world @ v.co
                v_coords.append(wco.x)
                v_coords.append(wco.y)
                v_coords.append(wco.z)
            fi.append(lv)
        fo.append(len(fi))
        for e in f.edges:
            if e not in e_to_local:
                e_to_local[e] = len(bm_edge_indices)
                bm_edge_indices.append(e.index)
                e_verts.append(v_to_local[e.verts[0]])
                e_verts.append(v_to_local[e.verts[1]])
                e_sharp.append(0 if e.smooth else 1)

    return (
        np.asarray(v_coords, dtype=np.float64),
        np.asarray(fo, dtype=np.int32),
        np.asarray(fi, dtype=np.int32),
        np.asarray(e_verts, dtype=np.int32),
        np.asarray(e_sharp, dtype=np.uint8),
        np.asarray(fz, dtype=np.uint8),
        bm_edge_indices,
        bm_face_indices,
    )


def _reproject_spike_island_box(isl, uv_layer, matrix_world, target_ratio, slot_offset_u=200.0):
    """
    Clean tri-planar / box-projection repair for an exploded or degenerate UV island
    (fixes NaN/Inf vertices or 20x-stretched UV needles caused by non-manifold pinches).
    Groups faces by dominant world normal axis (±X, ±Y, ±Z) so each sub-patch is 100% spike-free!
    """
    norm_mat = matrix_world.inverted_safe().transposed().to_3x3()
    buckets = defaultdict(list)
    for f in isl:
        nw = norm_mat @ f.normal
        nw = nw.normalized() if nw.length > 1e-10 else Vector((0.0, 0.0, 1.0))
        ax, ay, az = abs(nw.x), abs(nw.y), abs(nw.z)
        if az >= ax and az >= ay:
            key = (2, 1 if nw.z >= 0.0 else -1)
        elif ay >= ax:
            key = (1, 1 if nw.y >= 0.0 else -1)
        else:
            key = (0, 1 if nw.x >= 0.0 else -1)
        buckets[key].append(f)

    sub_slot = 0
    for (axis, sgn), faces in buckets.items():
        if not faces:
            continue
        off_u = slot_offset_u + sub_slot * 12.0
        sub_slot += 1
        for f in faces:
            for lp in f.loops:
                p = matrix_world @ lp.vert.co
                if axis == 2:
                    u, v = (p.x if sgn > 0 else -p.x), p.y
                elif axis == 1:
                    u, v = (-p.x if sgn > 0 else p.x), p.z
                else:
                    u, v = (p.y if sgn > 0 else -p.y), p.z
                lp[uv_layer].uv.x = u * target_ratio + off_u
                lp[uv_layer].uv.y = v * target_ratio


def _island_world_bbox_diag(isl, matrix_world):
    """Return true 3D world-space bounding-box diagonal of `isl`."""
    x0 = y0 = z0 = float("inf")
    x1 = y1 = z1 = float("-inf")
    seen = set()
    for f in isl:
        for v in f.verts:
            if v in seen:
                continue
            seen.add(v)
            p = matrix_world @ v.co
            if p.x < x0: x0 = p.x
            if p.x > x1: x1 = p.x
            if p.y < y0: y0 = p.y
            if p.y > y1: y1 = p.y
            if p.z < z0: z0 = p.z
            if p.z > z1: z1 = p.z
    if not seen:
        return 0.0
    return math.sqrt((x1 - x0) ** 2 + (y1 - y0) ** 2 + (z1 - z0) ** 2)


def _is_whisker_or_micro_hair_shell(shell, matrix_world, total_scene_3d_area):
    """
    Detect tiny slender whisker / eyelash / hair-card loose shells (zero-seam planar projection!).
    Returns `(True, best_plane_normal)` or `(False, None)`.
    Never matches spherical eyeballs (which have low 3D aspect ratio and larger area).
    """
    n_f = len(shell)
    if n_f == 0 or n_f > 48:
        return False, None
    s_area = sum(uv_utils.face_world_area(f, matrix_world) for f in shell)
    if total_scene_3d_area > 1e-9 and s_area > total_scene_3d_area * 0.0018:
        return False, None

    pts = []
    seen = set()
    for f in shell:
        for v in f.verts:
            if v not in seen:
                seen.add(v)
                p = matrix_world @ v.co
                pts.append((p.x, p.y, p.z))
    if len(pts) < 3:
        return True, Vector((0.0, 0.0, 1.0))

    arr = np.asarray(pts, dtype=np.float64)
    centered = arr - arr.mean(axis=0)
    cov = (centered.T @ centered) / float(len(pts))
    evals, evecs = np.linalg.eigh(cov)
    s0 = math.sqrt(max(float(evals[2]), 1e-14))
    s1 = math.sqrt(max(float(evals[1]), 1e-14))
    # Whiskers / hair cards are elongated needles (s0 / s1 >= 2.8) OR tiny <= 16-face cards!
    if n_f <= 16 or (s0 / s1) >= 2.8:
        n_vec = Vector((float(evecs[0, 0]), float(evecs[1, 0]), float(evecs[2, 0])))
        n_hat = n_vec.normalized() if n_vec.length > 1e-9 else Vector((0.0, 0.0, 1.0))
        return True, n_hat
    return False, None


def _repair_spike_and_long_islands(obj_map, st, target_ratio):
    """
    Bulletproof Anti-Spike & Anti-Needle Protection right before packing (kills the 6% coverage collapse!):
      1. Compares EVERY island's UV span against its true 3D physical bounding diameter (`d3d * target_ratio`):
         catches exploded 1-face/multi-face needles, collapsed whiskers, NaN/Inf coords, and severe
         pinch spikes regardless of orientation or polygon count -> reprojects cleanly at 1:1 world scale!
      2. Bisects legitimately ultra-long thin strips cleanly along their long UV axis.
    """
    total_3d = max(st.get("total_scene_3d_area", 0.0), 1e-10)
    scene_side = math.sqrt(total_3d)
    repaired_cnt = 0
    split_cnt = 0
    slot_cursor = 500.0

    for obj_name, obj in obj_map.items():
        bm = bmesh.from_edit_mesh(obj.data)
        bm.faces.ensure_lookup_table()
        uv_layer = bm.loops.layers.uv.verify()
        t_idxs = st["target_fidxs_by_obj"].get(obj_name, set()) if st["any_face_selected"] else None

        islands = uv_utils.extract_uv_islands(bm, uv_layer, True, selected_only=False, include_all_visible=True)
        dirty = False

        for isl in islands:
            if t_idxs is not None:
                isl = [f for f in isl if f.index in t_idxs]
            if not isl:
                continue

            has_bad_float = False
            u0 = float("inf"); v0 = float("inf"); u1 = float("-inf"); v1 = float("-inf")
            edge_ratios = []
            edge_sample_step = max(1, len(isl) // 400)
            for fi_i, f in enumerate(isl):
                lps = f.loops
                m = len(lps)
                do_edge = (fi_i % edge_sample_step == 0)
                for k in range(m):
                    uv = lps[k][uv_layer].uv
                    if not (math.isfinite(uv.x) and math.isfinite(uv.y)):
                        has_bad_float = True
                        break
                    if uv.x < u0: u0 = uv.x
                    if uv.x > u1: u1 = uv.x
                    if uv.y < v0: v0 = uv.y
                    if uv.y > v1: v1 = uv.y
                    if do_edge:
                        lp_n = lps[(k + 1) % m]
                        uv_n = lp_n[uv_layer].uv
                        duv = math.hypot(uv_n.x - uv.x, uv_n.y - uv.y)
                        d3d_e = ((obj.matrix_world @ lp_n.vert.co) - (obj.matrix_world @ lps[k].vert.co)).length
                        if d3d_e > 1e-7 and duv > 1e-9:
                            edge_ratios.append(duv / d3d_e)
                if has_bad_float:
                    break

            w = max(u1 - u0, 1e-9) if not has_bad_float else 0.0
            h = max(v1 - v0, 1e-9) if not has_bad_float else 0.0
            long_s = max(w, h)
            short_s = max(min(w, h), 1e-9)
            aspect = long_s / short_s

            a_uv = 0.0 if has_bad_float else uv_utils.island_uv_area(isl, uv_layer)
            a_3d = uv_utils.island_world_area(isl, obj.matrix_world)
            d_3d = _island_world_bbox_diag(isl, obj.matrix_world)
            bbox_ratio = (w * h) / max(a_uv, 1e-12) if not has_bad_float else 1e9

            is_spike = has_bad_float or (a_uv <= 1e-10 and a_3d > 1e-8)
            # Linear 3D-vs-UV guard: NO healthy island can stretch > 3.2x beyond its true 3D physical diameter!
            if (not is_spike) and d_3d > 1e-7 and target_ratio > 1e-9:
                if long_s > max(3.2 * d_3d * target_ratio, 0.015 * scene_side * target_ratio):
                    is_spike = True
            # Global dominance guard: a tiny-area island (< 3% of mesh area) can NEVER span > 65% of the whole tile!
            if (not is_spike) and a_3d < total_3d * 0.03 and long_s > scene_side * target_ratio * 0.65:
                is_spike = True
            if (not is_spike) and bbox_ratio > 20.0 and aspect > 4.5:
                is_spike = True
            if (not is_spike) and len(edge_ratios) >= 8:
                edge_ratios.sort()
                med_r = edge_ratios[len(edge_ratios) // 2]
                max_r = edge_ratios[-1]
                if med_r > 1e-8 and max_r > med_r * 12.0 and long_s > scene_side * target_ratio * 0.45:
                    is_spike = True

            if is_spike:
                _reproject_spike_island_box(isl, uv_layer, obj.matrix_world, target_ratio, slot_offset_u=slot_cursor)
                slot_cursor += 90.0
                repaired_cnt += 1
                dirty = True
                continue

            # 2. Ultra-Long Strip Bisector (prevents a single thin tail/strip from shrinking the whole tile!)
            if aspect >= 5.2 and len(isl) >= 6 and a_uv > 1e-10 and a_3d > 1e-10:
                world_long = long_s * math.sqrt(a_3d / a_uv)
                if world_long > scene_side * 0.78:
                    n_segs = max(2, min(4, int(math.ceil(world_long / (scene_side * 0.62)))))
                    use_u = (w >= h)
                    lo_ax = u0 if use_u else v0
                    span_ax = max(long_s, 1e-7)
                    step_ax = span_ax / float(n_segs)
                    sep = max(short_s * 1.5, 0.05)
                    for f in isl:
                        vals = [lp[uv_layer].uv.x if use_u else lp[uv_layer].uv.y for lp in f.loops]
                        c_ax = sum(vals) / float(len(vals))
                        seg_i = max(0, min(n_segs - 1, int((c_ax - lo_ax) / step_ax)))
                        if seg_i > 0:
                            shift = seg_i * sep
                            for lp in f.loops:
                                if use_u:
                                    lp[uv_layer].uv.y += shift
                                else:
                                    lp[uv_layer].uv.x += shift
                    split_cnt += 1
                    dirty = True

        if dirty:
            bmesh.update_edit_mesh(obj.data, loop_triangles=False, destructive=False)
    return repaired_cnt, split_cnt


class _SmartUnwrapBase:
    """Shared plain-Python pipeline for Smart Unwrap."""
    _timer = None
    _state = None

    @classmethod
    def poll(cls, context):
        return context.mode == "EDIT_MESH" and not uv_utils.is_modal_busy()

    @staticmethod
    def _find_view3d_override(context):
        wm = getattr(context, "window_manager", None)
        if not wm:
            return None
        win = getattr(context, "window", None)
        windows = [win] if win else list(wm.windows)
        for w in windows:
            for area in w.screen.areas:
                if area.type == "VIEW_3D":
                    for region in area.regions:
                        if region.type == "WINDOW":
                            return {"window": w, "area": area, "region": region}
        return None

    @classmethod
    def _run_blender_unwrap(cls, context, method, margin_uv):
        """
        Blender 5.0+ RNA-aware wrapper for `bpy.ops.uv.unwrap`:
          - Dynamically inspects `bpy.ops.uv.unwrap.get_rna_type().properties` so removed/renamed
            kwargs NEVER cause a silent TypeError fallback from `MINIMUM_STRETCH` to `ANGLE_BASED`!
          - Returns `(ok, err_msg, actual_method_used)`.
        """
        def _call():
            valid_props = None
            valid_methods = None
            try:
                rna = bpy.ops.uv.unwrap.get_rna_type()
                valid_props = set(rna.properties.keys())
                m_prop = rna.properties.get("method")
                if m_prop is not None and hasattr(m_prop, "enum_items"):
                    valid_methods = {it.identifier for it in m_prop.enum_items}
            except Exception:
                valid_props = None
                valid_methods = None

            target_m = method
            if valid_methods is not None and target_m not in valid_methods:
                target_m = "ANGLE_BASED" if "ANGLE_BASED" in valid_methods else next(iter(valid_methods), "ANGLE_BASED")

            # Build strictly valid kwargs for the active Blender version!
            if valid_props is not None:
                kw = {}
                if "method" in valid_props:
                    kw["method"] = target_m
                if "fill_holes" in valid_props:
                    kw["fill_holes"] = True
                if "correct_aspect" in valid_props:
                    kw["correct_aspect"] = True
                if "use_subsurf_data" in valid_props:
                    kw["use_subsurf_data"] = False
                if "margin" in valid_props:
                    kw["margin"] = margin_uv
                if "use_original_bounds" in valid_props:
                    kw["use_original_bounds"] = False
                if target_m == "MINIMUM_STRETCH":
                    if "iterations" in valid_props:
                        kw["iterations"] = 40
                    if "no_flip" in valid_props:
                        kw["no_flip"] = True
                try:
                    bpy.ops.uv.unwrap(**kw)
                    return True, "", target_m
                except (TypeError, RuntimeError):
                    pass

            # Progressive fallback KEEPING `method=target_m` first (never prematurely dropping to ANGLE_BASED!)
            cand_kws = []
            if target_m == "MINIMUM_STRETCH":
                cand_kws.extend([
                    {"method": "MINIMUM_STRETCH", "fill_holes": True, "margin": margin_uv, "iterations": 40, "no_flip": True},
                    {"method": "MINIMUM_STRETCH", "fill_holes": True, "margin": margin_uv, "iterations": 40},
                    {"method": "MINIMUM_STRETCH", "margin": margin_uv},
                    {"method": "MINIMUM_STRETCH"},
                ])
            cand_kws.extend([
                {"method": target_m, "fill_holes": True, "margin": margin_uv},
                {"method": target_m, "margin": margin_uv},
                {"method": target_m},
            ])
            for kw in cand_kws:
                try:
                    bpy.ops.uv.unwrap(**kw)
                    return True, "", kw.get("method", target_m)
                except (TypeError, RuntimeError):
                    continue

            try:
                bpy.ops.uv.unwrap(method="ANGLE_BASED", margin=margin_uv)
                return True, "", "ANGLE_BASED"
            except (TypeError, RuntimeError) as exc:
                try:
                    bpy.ops.uv.unwrap(method="ANGLE_BASED")
                    return True, "", "ANGLE_BASED"
                except RuntimeError as exc2:
                    return False, str(exc2), "ANGLE_BASED"

        ov = cls._find_view3d_override(context)
        if ov is not None and hasattr(context, "temp_override"):
            with context.temp_override(**ov):
                return _call()
        return _call()

    @staticmethod
    def _get_live_objs_from_names(obj_names):
        out = []
        for name in obj_names:
            obj = bpy.data.objects.get(name)
            if obj is not None and obj.type == "MESH" and obj.mode == "EDIT":
                out.append(obj)
        return out

    @staticmethod
    def _sync_bm_uv_selection(bm, select_faces_set, reset_uvs=False, clear_pins=False):
        """
        Synchronize BOTH 3D selection AND Blender 5.x UV selection flags (`uv_select`,
        `uv_select_vert`, `uv_select_edge`) strictly onto `select_faces_set`.
        When `reset_uvs=True`, zeroes UV coordinates on `select_faces_set` to `(0.0, 0.0)`
        so Blender's `MINIMUM_STRETCH` (SLIM) ALWAYS initializes cleanly from scratch
        (identical to starting from a reset UV!).
        """
        uv_layer = bm.loops.layers.uv.verify() if (reset_uvs or clear_pins) else bm.loops.layers.uv.active
        for v in bm.verts:
            v.select = False
        for e in bm.edges:
            e.select = False
        for f in bm.faces:
            is_on = f in select_faces_set
            f.select = is_on
            if hasattr(f, "uv_select"):
                f.uv_select = is_on
            for lp in f.loops:
                if is_on:
                    lp.vert.select = True
                    lp.edge.select = True
                if hasattr(lp, "uv_select_vert"):
                    lp.uv_select_vert = is_on
                if hasattr(lp, "uv_select_edge"):
                    lp.uv_select_edge = is_on
                elif uv_layer is not None and hasattr(lp[uv_layer], "select"):
                    lp[uv_layer].select = is_on
                if is_on and uv_layer is not None:
                    if reset_uvs:
                        lp[uv_layer].uv.x = 0.0
                        lp[uv_layer].uv.y = 0.0
                    if clear_pins and hasattr(lp[uv_layer], "pin_uv"):
                        lp[uv_layer].pin_uv = False
        bm.select_flush(True)
        if hasattr(bm, "uv_select_flush_mode"):
            try:
                bm.uv_select_flush_mode()
            except Exception:
                pass

    @staticmethod
    def _restore_mesh_state(objs, saved_seams, saved_sel, saved_vert_cos, saved_uvs=None, saved_pins=None, saved_uv_sel=None):
        for obj in objs:
            bm = bmesh.from_edit_mesh(obj.data)
            if saved_vert_cos and obj.name in saved_vert_cos and len(bm.verts) == len(saved_vert_cos[obj.name]):
                for v, orig_co in zip(bm.verts, saved_vert_cos[obj.name]):
                    v.co = orig_co
                bm.normal_update()
            if saved_seams and obj.name in saved_seams and len(bm.edges) == len(saved_seams[obj.name]):
                for e, s_flag in zip(bm.edges, saved_seams[obj.name]):
                    e.seam = s_flag
            if saved_uvs and obj.name in saved_uvs:
                uv_layer = bm.loops.layers.uv.verify()
                bm.faces.ensure_lookup_table()
                n_f = len(bm.faces)
                for fi, uvs in saved_uvs[obj.name].items():
                    if 0 <= fi < n_f and len(bm.faces[fi].loops) == len(uvs):
                        for lp, ouv in zip(bm.faces[fi].loops, uvs):
                            lp[uv_layer].uv = ouv.copy()
            if saved_pins and obj.name in saved_pins:
                uv_layer = bm.loops.layers.uv.active
                if uv_layer is not None:
                    bm.faces.ensure_lookup_table()
                    n_f = len(bm.faces)
                    for fi, pflags in saved_pins[obj.name].items():
                        if 0 <= fi < n_f and len(bm.faces[fi].loops) == len(pflags):
                            for lp, pf in zip(bm.faces[fi].loops, pflags):
                                if hasattr(lp[uv_layer], "pin_uv"):
                                    lp[uv_layer].pin_uv = pf
            if saved_sel and obj.name in saved_sel:
                v_sel, e_sel, f_sel = saved_sel[obj.name]
                for v, s in zip(bm.verts, v_sel):
                    v.select = s
                for e, s in zip(bm.edges, e_sel):
                    e.select = s
                for f, s in zip(bm.faces, f_sel):
                    f.select = s
                bm.select_flush_mode()
            if saved_uv_sel and obj.name in saved_uv_sel:
                f_uvs, lp_uvs = saved_uv_sel[obj.name]
                if len(bm.faces) == len(f_uvs):
                    for f, fs in zip(bm.faces, f_uvs):
                        if hasattr(f, "uv_select"):
                            f.uv_select = fs
                    li = 0
                    n_lp = len(lp_uvs)
                    for f in bm.faces:
                        for lp in f.loops:
                            if li < n_lp:
                                sv, se = lp_uvs[li]
                                if hasattr(lp, "uv_select_vert"):
                                    lp.uv_select_vert = sv
                                if hasattr(lp, "uv_select_edge"):
                                    lp.uv_select_edge = se
                                li += 1
                    if hasattr(bm, "uv_select_flush_mode"):
                        try:
                            bm.uv_select_flush_mode()
                        except Exception:
                            pass
            bmesh.update_edit_mesh(obj.data, loop_triangles=False, destructive=False)

    def _init_pipeline(self, context, save_uv_backup=False):
        objs = uv_utils.get_edit_mesh_objects(context)
        if not objs:
            return None, "No mesh in Edit Mode."

        sync = uv_utils.is_uv_sync(context)
        bm_scope_refs, target_faces_by_obj, any_face_selected = uv_utils.resolve_target_faces_multi(objs, sync)
        target_fidxs_by_obj = {}
        sig_parts = []
        total_target_faces = 0
        for obj in objs:
            bm = bm_scope_refs[obj.name]
            bm.faces.index_update()
            tfs = target_faces_by_obj.get(obj.name, [])
            target_fidxs_by_obj[obj.name] = {f.index for f in tfs}
            sig_parts.append((obj.name, len(bm.faces), len(tfs) if any_face_selected else 0))
        bm_scope_refs.clear()
        ao_flag = bool(getattr(context.scene.better_uv, "unwrap_ao_seams", True))
        int_flag = bool(getattr(context.scene.better_uv, "unwrap_cut_internal", True))
        sig = (tuple(sig_parts), ao_flag, int_flag)

        if _UNWRAP_CYCLE_STATE["signature"] == sig:
            v_idx = (_UNWRAP_CYCLE_STATE["variant"] + 1) % len(_VARIANTS)
        else:
            v_idx = 0
        var_name, unwrap_method, seam_side, split_creases, crease_deg, var_opts = _VARIANTS[v_idx]
        _UNWRAP_CYCLE_STATE["signature"] = sig
        _UNWRAP_CYCLE_STATE["variant"] = v_idx
        _UNWRAP_CYCLE_STATE["active_label"] = f"{v_idx + 1}/{len(_VARIANTS)} - {var_name}"

        saved_seams = {}
        saved_sel = {}
        saved_uv_sel = {}
        saved_pins = {}
        saved_uvs = {} if save_uv_backup else None
        shell_queue = []  # list of (obj_name, face_indices_list)
        total_scene_3d_area = 0.0

        for obj in objs:
            bm = bmesh.from_edit_mesh(obj.data)
            bm.normal_update()
            bm.edges.index_update()
            bm.edges.ensure_lookup_table()
            bm.faces.index_update()
            bm.faces.ensure_lookup_table()
            saved_seams[obj.name] = [e.seam for e in bm.edges]
            saved_sel[obj.name] = (
                [v.select for v in bm.verts],
                [e.select for e in bm.edges],
                [f.select for f in bm.faces],
            )
            saved_uv_sel[obj.name] = (
                [bool(getattr(f, "uv_select", False)) for f in bm.faces],
                [
                    (bool(getattr(lp, "uv_select_vert", False)), bool(getattr(lp, "uv_select_edge", False)))
                    for f in bm.faces for lp in f.loops
                ],
            )
            t_idxs = target_fidxs_by_obj.get(obj.name, set())
            target_faces = (
                [bm.faces[i] for i in sorted(t_idxs) if 0 <= i < len(bm.faces) and not bm.faces[i].hide]
                if any_face_selected
                else [f for f in bm.faces if not f.hide]
            )
            total_target_faces += len(target_faces)
            if target_faces:
                uv_layer = bm.loops.layers.uv.verify()
                if save_uv_backup:
                    saved_uvs[obj.name] = {
                        f.index: tuple(lp[uv_layer].uv.copy() for lp in f.loops) for f in target_faces
                    }
                pin_map = {}
                for f in target_faces:
                    pf = tuple(bool(getattr(lp[uv_layer], "pin_uv", False)) for lp in f.loops)
                    if any(pf):
                        pin_map[f.index] = pf
                if pin_map:
                    saved_pins[obj.name] = pin_map

            for v in bm.verts:
                v.select = False
            for e in bm.edges:
                e.select = False
            for f in bm.faces:
                f.select = False

            if target_faces:
                bm.loops.layers.uv.verify()
                target_edges = {e for f in target_faces for e in f.edges}
                for e in target_edges:
                    e.seam = False
                if not any_face_selected:
                    for e in bm.edges:
                        if not e.link_faces and e.seam:
                            e.seam = False
                for shell in _split_loose_shells(target_faces):
                    shell_queue.append((obj.name, [f.index for f in shell]))
                total_scene_3d_area += sum(uv_utils.face_world_area(f, obj.matrix_world) for f in target_faces)

            bmesh.update_edit_mesh(obj.data, loop_triangles=False, destructive=False)

        max_refine = 5 if total_target_faces <= 15000 else (3 if total_target_faces <= 45000 else 2)
        pack_passes = 10 if total_target_faces <= 25000 else 6

        st = {
            "stage": "CUTS",
            "obj_names": [o.name for o in objs],
            "any_face_selected": any_face_selected,
            "target_fidxs_by_obj": target_fidxs_by_obj,
            "total_target_faces": total_target_faces,
            "v_idx": v_idx,
            "var_name": var_name,
            "var_opts": dict(var_opts),
            "unwrap_method": unwrap_method,
            "seam_side": seam_side,
            "split_creases": split_creases,
            "crease_deg": crease_deg,
            "margin_uv": uv_utils.get_effective_pack_margin(context.scene.better_uv),
            "use_ao_seams": ao_flag,
            "cut_internal": int_flag,
            "split_parts": bool(var_opts.get("detach_parts", False)),
            "sensitive_parts": bool(var_opts.get("sensitive_parts", False)),
            "detached_parts_total": 0,
            "saved_seams": saved_seams,
            "saved_sel": saved_sel,
            "saved_uv_sel": saved_uv_sel,
            "saved_pins": saved_pins,
            "saved_vert_cos": {},
            "saved_uvs": saved_uvs,
            "mesh_restored": False,
            "use_native_unwrap": _should_use_native_unwrap(context),
            "native_thread": None,
            "native_cancel": None,
            "native_done": False,
            "native_results": None,
            "native_error": "",
            "shell_queue": shell_queue,
            "shell_idx": 0,
            "obj_shell_cuts": {o.name: set() for o in objs},
            "planar_shells_info": {o.name: [] for o in objs},
            "non_planar_faces": {o.name: set() for o in objs},
            "organic_faces": {o.name: set() for o in objs},
            "has_non_planar": False,
            "has_organic": False,
            "total_scene_3d_area": total_scene_3d_area,
            "refine_pass": 0,
            "max_refine": max_refine,
            "dirty_refine_objs": None,
            "planar_face_lookup": {},
            "polish_items": [],
            "polish_idx": 0,
            "polish_entries": [],
            "polish_total_uv": 0.0,
            "polish_total_3d": 0.0,
            "pack_job": None,
            "pack_rng": None,
            "pack_passes": pack_passes,
            "pack_idx": 0,
            "pack_best_cov": 0.0,
            "pack_best_pl": None,
            "pack_best_order": None,
            "error": "",
        }
        return st, ""

    def _apply_native_cut_results(self, st, obj_map):
        """Apply seams & planar chart flags returned by the C++17 multi-thread unwrap worker."""
        results = st.get("native_results") or []
        bm_cache = {}
        for item in results:
            obj_name = item["obj_name"]
            obj = obj_map.get(obj_name)
            if obj is None:
                continue
            bm = bm_cache.get(obj_name)
            if bm is None:
                bm = bmesh.from_edit_mesh(obj.data)
                bm.faces.ensure_lookup_table()
                bm.edges.ensure_lookup_table()
                bm_cache[obj_name] = bm

            seam_u8 = item["seam"]
            planar_u8 = item["planar"]
            pnorm_f64 = item["pnorm"]
            bm_eidxs = item["bm_eidxs"]
            bm_fidxs = item["bm_fidxs"]
            is_org = bool(item["stats"]["is_organic"])
            st["detached_parts_total"] += int(item["stats"].get("num_appendages", 0))

            n_e = len(bm.edges)
            n_f = len(bm.faces)
            cut_idxs = st["obj_shell_cuts"][obj_name]
            for li, ei in enumerate(bm_eidxs):
                if seam_u8[li] and 0 <= ei < n_e:
                    bm.edges[ei].seam = True
                    cut_idxs.add(ei)

            np_set = st["non_planar_faces"][obj_name]
            org_set = st["organic_faces"][obj_name]
            if is_org:
                st["has_organic"] = True

            # Group planar faces by chart (connected via uncut edges) for direct orthographic projection
            planar_local = [li for li in range(len(bm_fidxs)) if planar_u8[li]] if not is_org else []
            planar_fset = {bm_fidxs[li] for li in planar_local}
            if planar_local:
                p_norm_by_fi = {
                    bm_fidxs[li]: Vector((float(pnorm_f64[li, 0]), float(pnorm_f64[li, 1]), float(pnorm_f64[li, 2])))
                    for li in planar_local
                }
                visited_p = set()
                for fi0 in planar_fset:
                    if fi0 in visited_p or not (0 <= fi0 < n_f):
                        continue
                    comp_fi = []
                    q = deque([bm.faces[fi0]])
                    visited_p.add(fi0)
                    while q:
                        cur = q.popleft()
                        comp_fi.append(cur.index)
                        for e in cur.edges:
                            if e.seam:
                                continue
                            for nb in e.link_faces:
                                if nb.index in planar_fset and nb.index not in visited_p:
                                    visited_p.add(nb.index)
                                    q.append(nb)
                    st["planar_shells_info"][obj_name].append((comp_fi, p_norm_by_fi[fi0].copy()))

            for fi in bm_fidxs:
                if fi in planar_fset or not (0 <= fi < n_f):
                    continue
                f = bm.faces[fi]
                st["has_non_planar"] = True
                np_set.add(fi)
                if is_org:
                    org_set.add(fi)
                f.select = True
                for lp in f.loops:
                    lp.vert.select = True
                    lp.edge.select = True

        for obj_name, bm in bm_cache.items():
            bm.select_flush(True)
            bmesh.update_edit_mesh(obj_map[obj_name].data, loop_triangles=False, destructive=False)

    def _step_cuts(self, context, st, time_budget=None):
        """Process loose shells to compute optimal structural cuts (C++17 multi-thread background worker with Python fallback)."""
        t0 = time.monotonic()
        queue = st["shell_queue"]
        total = max(1, len(queue))
        obj_map = {o.name: o for o in self._get_live_objs_from_names(st["obj_names"])}

        # --- FAST NATIVE C++17 MULTI-THREAD PATH (ZERO FREEZE ON HEAVY MESHES!) ---
        if st.get("use_native_unwrap"):
            if st["native_thread"] is None and not st["native_done"]:
                # Extract flat NumPy geometry snapshots on the main thread (takes ~5-15 ms)
                vopts = st.get("var_opts") or {}
                org_t = bool(vopts.get("crown_t", False))
                eff_split_parts = bool(st.get("split_parts", False)) or bool(vopts.get("detach_parts", False))
                eff_sensitive = bool(st.get("sensitive_parts", False)) or bool(vopts.get("sensitive_parts", False))
                back_spine = (vopts.get("torso_mode", "FRONT_BACK") == "BACK_SPINE")
                split_distal = bool(vopts.get("split_distal", True))
                mid_limb = bool(vopts.get("mid_limb", False))

                bm_ext = {}
                payloads = []
                for obj_name, fidxs in queue:
                    obj = obj_map.get(obj_name)
                    if obj is None or not fidxs:
                        continue
                    bm = bm_ext.get(obj_name)
                    if bm is None:
                        bm = bmesh.from_edit_mesh(obj.data)
                        bm.faces.ensure_lookup_table()
                        bm.edges.ensure_lookup_table()
                        bm_ext[obj_name] = bm
                    n_f = len(bm.faces)
                    shell = [bm.faces[i] for i in fidxs if 0 <= i < n_f and not bm.faces[i].hide]
                    if not shell:
                        continue
                    is_whisk, w_norm = _is_whisker_or_micro_hair_shell(
                        shell, obj.matrix_world, st["total_scene_3d_area"]
                    )
                    if is_whisk:
                        st["planar_shells_info"][obj_name].append(([f.index for f in shell], w_norm.copy()))
                        continue
                    p_faces, a_faces = _read_control_zone_faces(bm, shell)
                    arrs = _extract_shell_native_arrays(shell, obj.matrix_world, p_faces, a_faces)
                    payloads.append((obj_name, arrs))

                def _run_native_batch(cancel_tok):
                    out_list = []
                    for obj_name, (v_xyz, fo, fi, ev, es, fz, bm_eidxs, bm_fidxs) in payloads:
                        ok_n, seam, planar, pnorm, nst = pack_native.unwrap_compute_seams_native(
                            v_xyz, fo, fi, ev,
                            edge_sharp=es,
                            face_zone=fz,
                            variant_id=st["v_idx"],
                            use_ao=st.get("use_ao_seams", True),
                            cut_internal=st.get("cut_internal", True),
                            split_creases=st["split_creases"],
                            crease_deg=st["crease_deg"],
                            seam_side_sign=st["seam_side"],
                            crown_t=org_t,
                            detach_parts=eff_split_parts,
                            sensitive_parts=eff_sensitive,
                            back_spine=back_spine,
                            split_distal=split_distal,
                            mid_limb=mid_limb,
                            cancel_token=cancel_tok,
                        )
                        if not ok_n:
                            if nst and nst.get("cancelled"):
                                return False, out_list
                            return False, []
                        out_list.append({
                            "obj_name": obj_name,
                            "seam": seam,
                            "planar": planar,
                            "pnorm": pnorm,
                            "bm_eidxs": bm_eidxs,
                            "bm_fidxs": bm_fidxs,
                            "stats": nst,
                        })
                    return True, out_list

                if time_budget is None:
                    # Synchronous execution (small mesh or execute())
                    tok = pack_native.create_cancel_token()
                    try:
                        ok_b, out_l = _run_native_batch(tok)
                    finally:
                        pack_native.destroy_cancel_token(tok)
                    if ok_b:
                        st["native_results"] = out_l
                        st["native_done"] = True
                        self._apply_native_cut_results(st, obj_map)
                        st["shell_idx"] = len(queue)
                    else:
                        st["use_native_unwrap"] = False
                else:
                    # Background thread (releases GIL so Blender UI stays 100% responsive!)
                    tok = pack_native.create_cancel_token()
                    st["native_cancel"] = tok

                    def _bg_unwrap():
                        try:
                            ok_b, out_l = _run_native_batch(tok)
                            if ok_b:
                                st["native_results"] = out_l
                            else:
                                st["native_error"] = "fallback"
                        except Exception as exc:
                            st["native_error"] = str(exc)
                        finally:
                            st["native_done"] = True

                    th = threading.Thread(target=_bg_unwrap, daemon=True)
                    st["native_thread"] = th
                    th.start()
                    uv_utils.PROGRESS_STATE.update(context, 0.18, f"Analyzing cuts ({st['total_target_faces']:,} faces)...")
                    return False

            if st.get("use_native_unwrap"):
                if not st["native_done"]:
                    return False
                if st["native_thread"] is not None:
                    st["native_thread"].join(timeout=1.0)
                    st["native_thread"] = None
                if st["native_cancel"] is not None:
                    pack_native.destroy_cancel_token(st["native_cancel"])
                    st["native_cancel"] = None
                if st["native_results"] is not None and not st["native_error"]:
                    if st["shell_idx"] < len(queue):
                        self._apply_native_cut_results(st, obj_map)
                        st["shell_idx"] = len(queue)
                else:
                    # Seamless fallback to Python engine if native worker failed
                    st["use_native_unwrap"] = False

        bm_cache = {}
        while st["shell_idx"] < len(queue):
            obj_name, fidxs = queue[st["shell_idx"]]
            st["shell_idx"] += 1
            obj = obj_map.get(obj_name)
            if obj is None or not fidxs:
                continue
            bm = bm_cache.get(obj_name)
            if bm is None:
                bm = bmesh.from_edit_mesh(obj.data)
                bm.faces.ensure_lookup_table()
                bm.edges.ensure_lookup_table()
                bm_cache[obj_name] = bm

            n_f = len(bm.faces)
            shell = [bm.faces[i] for i in fidxs if 0 <= i < n_f and not bm.faces[i].hide]
            if not shell:
                continue

            p_faces, a_faces = _read_control_zone_faces(bm, shell)
            sc = _ShellContext(
                shell, obj.matrix_world, seam_side_sign=st["seam_side"],
                use_ao_seams=st.get("use_ao_seams", True),
                cut_internal=st.get("cut_internal", True),
                protect_faces=p_faces, attract_faces=a_faces,
            )
            raw_us = [e for e, _, _ in sc.manifold if not e.smooth]
            if len(raw_us) > len(sc.manifold) * 0.80:
                has_user_sharp = False
            else:
                has_user_sharp = any(sc.dihedral.get(e, 0.0) >= math.radians(8.0) for e in raw_us)
            is_planar, avg_n = sc.should_planar_project_chart(shell)
            if is_planar and not has_user_sharp:
                st["planar_shells_info"][obj_name].append(([f.index for f in shell], avg_n.copy()))
            else:
                vopts = st.get("var_opts") or {}
                org_t = bool(vopts.get("crown_t", False))
                eff_split_parts = bool(st.get("split_parts", False)) or bool(vopts.get("detach_parts", False))
                eff_sensitive = bool(st.get("sensitive_parts", False)) or bool(vopts.get("sensitive_parts", False))
                if (not sc.is_organic) and ("hs_seam_side" in vopts):
                    sc.seam_side_sign = float(vopts["hs_seam_side"])
                cuts = sc.compute_initial_cuts(
                    split_creases=st["split_creases"],
                    crease_deg=st["crease_deg"],
                    organic_t_relief=org_t,
                    split_parts=eff_split_parts,
                    sensitive_parts=eff_sensitive,
                    torso_mode=vopts.get("torso_mode", "FRONT_BACK"),
                    split_distal=bool(vopts.get("split_distal", True)),
                    mid_limb=bool(vopts.get("mid_limb", False)),
                )
                st["detached_parts_total"] += int(getattr(sc, "detached_parts_count", 0))
                cut_idxs = st["obj_shell_cuts"][obj_name]
                for e in cuts:
                    e.seam = True
                    cut_idxs.add(e.index)

                np_set = st["non_planar_faces"][obj_name]
                org_set = st["organic_faces"][obj_name]
                if sc.is_organic:
                    st["has_organic"] = True
                for chart in sc.charts_from_cuts(cuts):
                    is_flat_c, c_avg_n = sc.should_planar_project_chart(chart, cuts)
                    if is_flat_c and not sc.is_organic:
                        st["planar_shells_info"][obj_name].append(([f.index for f in chart], c_avg_n.copy()))
                    else:
                        st["has_non_planar"] = True
                        for f in chart:
                            np_set.add(f.index)
                            if sc.is_organic:
                                org_set.add(f.index)
                            f.select = True
                            for lp in f.loops:
                                lp.vert.select = True
                                lp.edge.select = True

            if time_budget is not None and (time.monotonic() - t0) >= time_budget:
                break

        for obj_name, bm in bm_cache.items():
            bm.select_flush(True)
            bmesh.update_edit_mesh(obj_map[obj_name].data, loop_triangles=False, destructive=False)

        if st["shell_idx"] < len(queue):
            frac = 0.08 + 0.30 * (st["shell_idx"] / total)
            uv_utils.PROGRESS_STATE.update(context, frac, f"Analyzing cuts ({st['shell_idx']}/{total})...")
            return False

        # Bake exact normalized world-space 3D proportions for objects with unapplied non-uniform scale
        for obj_name, obj in obj_map.items():
            if not st["non_planar_faces"].get(obj_name):
                continue
            m3 = obj.matrix_world.to_3x3()
            det3 = m3.determinant()
            if abs(det3) > 1e-12:
                norm_f = abs(det3) ** (1.0 / 3.0)
                m_bake = m3 * (1.0 / norm_f)
                if det3 < 0.0:
                    m_bake[0][0] = -m_bake[0][0]
                    m_bake[0][1] = -m_bake[0][1]
                    m_bake[0][2] = -m_bake[0][2]
                c0 = Vector((m_bake[0][0], m_bake[1][0], m_bake[2][0]))
                c1 = Vector((m_bake[0][1], m_bake[1][1], m_bake[2][1]))
                c2 = Vector((m_bake[0][2], m_bake[1][2], m_bake[2][2]))
                is_aniso = (
                    abs(c0.length - 1.0) > 1e-3
                    or abs(c1.length - 1.0) > 1e-3
                    or abs(c2.length - 1.0) > 1e-3
                    or abs(c0.dot(c1)) > 1e-3
                    or abs(c1.dot(c2)) > 1e-3
                    or abs(c0.dot(c2)) > 1e-3
                )
                if is_aniso:
                    bm = bmesh.from_edit_mesh(obj.data)
                    st["saved_vert_cos"][obj.name] = [v.co.copy() for v in bm.verts]
                    for v in bm.verts:
                        v.co = m_bake @ v.co
                    bm.normal_update()
                    bmesh.update_edit_mesh(obj.data, loop_triangles=False, destructive=False)

        # Prepare target non-planar faces with fresh zeroed UVs, cleared temporary pins, and
        # synced 3D + Blender 5.x UV selection so MINIMUM_STRETCH (SLIM) ALWAYS initializes cleanly
        # even when an existing UV map is already present!
        if st["has_non_planar"]:
            for obj_name, obj in obj_map.items():
                bm = bmesh.from_edit_mesh(obj.data)
                bm.faces.ensure_lookup_table()
                np_idxs = st["non_planar_faces"].get(obj_name) or set()
                n_f = len(bm.faces)
                np_fset = {bm.faces[fi] for fi in np_idxs if 0 <= fi < n_f and not bm.faces[fi].hide}
                self._sync_bm_uv_selection(bm, np_fset, reset_uvs=True, clear_pins=True)
                bmesh.update_edit_mesh(obj.data, loop_triangles=False, destructive=False)

        st["stage"] = "UNWRAP" if st["has_non_planar"] else "RESTORE_AND_PROJECT"
        uv_utils.PROGRESS_STATE.update(context, 0.40, "Unwrapping UV islands...")
        return True

    def _step_unwrap(self, context, st):
        vopts = st.get("var_opts") or {}
        if st.get("has_organic"):
            if st["unwrap_method"] == "AUTO" or st.get("split_parts"):
                eff_method = "MINIMUM_STRETCH"
            else:
                eff_method = st["unwrap_method"]
        else:
            hs_m = vopts.get("hs_method")
            if hs_m:
                eff_method = hs_m
            elif st["unwrap_method"] == "AUTO":
                eff_method = "ANGLE_BASED"
            else:
                eff_method = st["unwrap_method"]
        st["eff_unwrap_method"] = eff_method
        ok, err, used_m = self._run_blender_unwrap(context, eff_method, st["margin_uv"])
        if not ok:
            st["error"] = f"Smart Unwrap failed: {err}"
            st["stage"] = "ERROR"
            return
        st["actual_unwrap_method"] = used_m
        st["stage"] = "REFINE"
        uv_utils.PROGRESS_STATE.update(context, 0.56, f"Checking distortion (1/{st['max_refine']})...")

    def _step_refine_one_pass(self, context, st):
        # Skip heavy Python per-face Jacobian/overlap refinement on high-poly meshes (> 12k faces)
        # where the C++17 engine already produced clean disk cuts (prevents Blender UI freeze!).
        if st["refine_pass"] >= st["max_refine"] or st.get("total_target_faces", 0) > 12000:
            st["stage"] = "RESTORE_AND_PROJECT"
            return

        objs = self._get_live_objs_from_names(st["obj_names"])
        any_refined = False
        refined_faces_by_obj = {}

        for obj in objs:
            np_fidxs = st["non_planar_faces"].get(obj.name)
            if not np_fidxs:
                continue
            if st["dirty_refine_objs"] is not None and obj.name not in st["dirty_refine_objs"]:
                continue

            bm = bmesh.from_edit_mesh(obj.data)
            bm.normal_update()
            bm.edges.index_update()
            bm.edges.ensure_lookup_table()
            bm.faces.ensure_lookup_table()
            uv_layer = bm.loops.layers.uv.verify()

            n_f = len(bm.faces)
            sel_faces = [bm.faces[i] for i in np_fidxs if 0 <= i < n_f and not bm.faces[i].hide]
            if not sel_faces:
                continue

            cut_idxs = st["obj_shell_cuts"][obj.name]
            cuts_set = {bm.edges[i] for i in cut_idxs if 0 <= i < len(bm.edges)}

            if obj.name in st["saved_vert_cos"]:
                det3 = obj.matrix_world.to_3x3().determinant()
                nf = abs(det3) ** (1.0 / 3.0) if abs(det3) > 1e-12 else 1.0
                from mathutils import Matrix
                eff_mw = Matrix.Diagonal((nf, nf, nf, 1.0))
            else:
                eff_mw = obj.matrix_world

            obj_refined_faces = set()
            obj_uv_dirty = False
            for shell in _split_loose_shells(sel_faces):
                p_faces, a_faces = _read_control_zone_faces(bm, shell)
                sc = _ShellContext(
                    shell, eff_mw, seam_side_sign=st["seam_side"],
                    use_ao_seams=False,
                    cut_internal=False,
                    protect_faces=p_faces, attract_faces=a_faces,
                )
                sc.uv_fixed_in_place = False
                shell_cuts = cuts_set & sc.edges
                shell_changed = False
                for chart in sc.charts_from_cuts(shell_cuts):
                    if sc.refine_distorted_island(chart, uv_layer, shell_cuts):
                        shell_changed = True
                        obj_refined_faces.update(f.index for f in chart)
                    elif sc.split_ultra_long_strip(chart, uv_layer, shell_cuts, st["total_scene_3d_area"]):
                        shell_changed = True
                        obj_refined_faces.update(f.index for f in chart)
                if sc.uv_fixed_in_place:
                    obj_uv_dirty = True
                if shell_changed:
                    if sc.is_organic:
                        sc._heal_organic_micro_slivers(shell_cuts)
                    any_refined = True
                    for e in sc.edges:
                        in_c = (e in shell_cuts)
                        e.seam = in_c
                        if in_c:
                            cut_idxs.add(e.index)
                        else:
                            cut_idxs.discard(e.index)

            if obj_uv_dirty and not obj_refined_faces:
                bmesh.update_edit_mesh(obj.data, loop_triangles=False, destructive=False)
            if obj_refined_faces:
                refined_faces_by_obj[obj.name] = obj_refined_faces

        if not any_refined:
            st["stage"] = "RESTORE_AND_PROJECT"
            return

        # Re-select ONLY the specific charts that actually got new relief cuts (with fresh zeroed UVs & Blender 5.x UV sel!)
        for obj in objs:
            bm = bmesh.from_edit_mesh(obj.data)
            bm.faces.ensure_lookup_table()
            ref_set = refined_faces_by_obj.get(obj.name) or set()
            n_f = len(bm.faces)
            ref_fset = {bm.faces[fi] for fi in ref_set if 0 <= fi < n_f and not bm.faces[fi].hide}
            self._sync_bm_uv_selection(bm, ref_fset, reset_uvs=True, clear_pins=True)
            bmesh.update_edit_mesh(obj.data, loop_triangles=False, destructive=False)

        ok, err, used_m = self._run_blender_unwrap(context, st.get("eff_unwrap_method", st["unwrap_method"]), st["margin_uv"])
        if not ok:
            st["error"] = f"Smart Unwrap failed: {err}"
            st["stage"] = "ERROR"
            return
        st["actual_unwrap_method"] = used_m

        st["dirty_refine_objs"] = set(refined_faces_by_obj.keys())
        st["refine_pass"] += 1
        frac = 0.56 + 0.16 * (st["refine_pass"] / max(1, st["max_refine"]))
        uv_utils.PROGRESS_STATE.update(context, frac, f"Reducing distortion ({st['refine_pass']}/{st['max_refine']})...")
        if st["refine_pass"] >= st["max_refine"]:
            st["stage"] = "RESTORE_AND_PROJECT"

    def _step_restore_and_project(self, context, st):
        objs = self._get_live_objs_from_names(st["obj_names"])
        if not st["mesh_restored"]:
            self._restore_mesh_state(objs, st["saved_seams"], st["saved_sel"], st["saved_vert_cos"], saved_uvs=None, saved_pins=st.get("saved_pins"), saved_uv_sel=st.get("saved_uv_sel"))
            st["mesh_restored"] = True

        # Apply exact zero-seam orthographic projection to all flat/molded charts
        planar_face_lookup = {}
        proj_slot = 1
        for obj in objs:
            plist = st["planar_shells_info"].get(obj.name)
            if not plist:
                continue
            bm = bmesh.from_edit_mesh(obj.data)
            bm.faces.ensure_lookup_table()
            uv_layer = bm.loops.layers.uv.verify()
            n_faces = len(bm.faces)
            pf_set = set()
            for fidxs, avg_n in plist:
                c_faces = [bm.faces[i] for i in fidxs if 0 <= i < n_faces]
                if c_faces:
                    _ShellContext.project_faces_planar_uv(
                        c_faces, uv_layer, avg_n, obj.matrix_world, offset_u=proj_slot * 100.0
                    )
                    proj_slot += 1
                    pf_set.update(fidxs)
            planar_face_lookup[obj.name] = pf_set
            bmesh.update_edit_mesh(obj.data, loop_triangles=False, destructive=False)
        st["planar_face_lookup"] = planar_face_lookup

        # Collect ONLY target unwrapped islands for chunked ARAP + orientation + scaling
        # (never modifies unselected islands when Smart Unwrap runs on a partial mesh selection!)
        sync = uv_utils.is_uv_sync(context)
        polish_items = []
        for obj in objs:
            bm = bmesh.from_edit_mesh(obj.data)
            bm.faces.index_update()
            uv_layer = bm.loops.layers.uv.verify()
            t_idxs = st["target_fidxs_by_obj"].get(obj.name, set()) if st["any_face_selected"] else None
            if st["any_face_selected"] and not t_idxs:
                continue
            islands = uv_utils.extract_uv_islands(
                bm, uv_layer, sync, selected_only=False, include_all_visible=True
            )
            for isl in islands:
                if t_idxs is not None:
                    sub = [f.index for f in isl if f.index in t_idxs]
                    if sub:
                        polish_items.append((obj.name, sub))
                else:
                    polish_items.append((obj.name, [f.index for f in isl]))

        st["polish_items"] = polish_items
        st["polish_idx"] = 0
        st["stage"] = "POLISH"
        uv_utils.PROGRESS_STATE.update(context, 0.74, f"Aligning & scaling (0/{len(polish_items)})...")

    def _step_polish(self, context, st, time_budget=None):
        from . import ops_scale_orient, ops_brush_unwrap
        t0 = time.monotonic()
        items = st["polish_items"]
        total = max(1, len(items))
        obj_map = {o.name: o for o in self._get_live_objs_from_names(st["obj_names"])}
        bm_cache = {}

        while st["polish_idx"] < len(items):
            obj_name, fidxs = items[st["polish_idx"]]
            st["polish_idx"] += 1
            obj = obj_map.get(obj_name)
            if obj is None or not fidxs:
                continue
            bm_entry = bm_cache.get(obj_name)
            if bm_entry is None:
                bm = bmesh.from_edit_mesh(obj.data)
                bm.faces.ensure_lookup_table()
                uv_layer = bm.loops.layers.uv.verify()
                bm_entry = (bm, uv_layer)
                bm_cache[obj_name] = bm_entry
            bm, uv_layer = bm_entry
            n_f = len(bm.faces)
            isl = [bm.faces[i] for i in fidxs if 0 <= i < n_f and not bm.faces[i].hide]
            if not isl:
                continue

            pf_set = st["planar_face_lookup"].get(obj_name, set())
            org_set = st["organic_faces"].get(obj_name, set())
            is_planar_isl = bool(pf_set) and all(f.index in pf_set for f in isl)
            is_organic_isl = bool(org_set) and any(f.index in org_set for f in isl)

            n_isl_f = len(isl)
            heavy_isl = (n_isl_f > 3500)
            if is_organic_isl:
                if not heavy_isl:
                    if st.get("eff_unwrap_method") == "MINIMUM_STRETCH" and st.get("actual_unwrap_method") != "MINIMUM_STRETCH":
                        from . import ops_rectify
                        if n_isl_f >= 4:
                            ops_rectify._slim_optimize_island(
                                isl, uv_layer, obj.matrix_world,
                                selected_node_keys=None, keep_borders=False,
                                outer_iters=14, cg_iters=22, area_weight=1.25, preserve_area_center=True,
                            )
                    elif n_isl_f >= 4:
                        if any(abs(uv_utils.face_uv_signed_area(f, uv_layer)) < 1e-8 for f in isl):
                            from . import ops_rectify
                            ops_rectify._slim_optimize_island(
                                isl, uv_layer, obj.matrix_world,
                                selected_node_keys=None, keep_borders=True,
                                outer_iters=8, cg_iters=16, area_weight=1.35, preserve_area_center=False,
                            )
                            if any(abs(uv_utils.face_uv_signed_area(f, uv_layer)) < 1e-8 for f in isl):
                                ops_rectify._slim_optimize_island(
                                    isl, uv_layer, obj.matrix_world,
                                    selected_node_keys=None, keep_borders=False,
                                    outer_iters=6, cg_iters=14, area_weight=1.30, preserve_area_center=True,
                                )
                    ov_mod_p, rem_ov_p, rem_fl_p, _ = _resolve_island_uv_overlaps(isl, uv_layer, max_iters=28)
                    if ov_mod_p and rem_ov_p == 0 and rem_fl_p == 0 and n_isl_f >= 4:
                        from . import ops_rectify
                        ops_rectify._slim_optimize_island(
                            isl, uv_layer, obj.matrix_world,
                            selected_node_keys=None, keep_borders=True,
                            outer_iters=6, cg_iters=14, area_weight=1.10, preserve_area_center=False,
                        )
                        _resolve_island_uv_overlaps(isl, uv_layer, max_iters=12)
                w_ang = _continuous_world_up_angle_for_island(isl, uv_layer, obj.matrix_world)
                if w_ang is not None and abs(w_ang) > 1e-4:
                    c = uv_utils.island_uv_center(isl, uv_layer)
                    uv_utils.transform_island_uv(isl, uv_layer, c, angle=w_ang)
            else:
                if (not heavy_isl) and (not is_planar_isl) and st.get("eff_unwrap_method") != "MINIMUM_STRETCH":
                    _arap_reduce_island_stretch(isl, uv_layer, obj.matrix_world, iterations=12)
                ang = uv_utils.dominant_hv_angle_for_island(isl, uv_layer)
                if abs(ang) > 1e-4:
                    c = uv_utils.island_uv_center(isl, uv_layer)
                    uv_utils.transform_island_uv(isl, uv_layer, c, angle=ang)
                snap90 = uv_utils.world_up_snap_angle_for_island(isl, uv_layer, obj.matrix_world)
                if abs(snap90) > 1e-4:
                    c = uv_utils.island_uv_center(isl, uv_layer)
                    uv_utils.transform_island_uv(isl, uv_layer, c, angle=snap90)
                if (not heavy_isl) and (not is_planar_isl) and st.get("eff_unwrap_method") != "MINIMUM_STRETCH":
                    ops_scale_orient._fix_island_xy_stretch(isl, uv_layer, obj.matrix_world)
                if (not heavy_isl) and (not is_planar_isl):
                    _resolve_island_uv_overlaps(isl, uv_layer, max_iters=16)
            a_uv = uv_utils.island_uv_area(isl, uv_layer)
            a_3d = uv_utils.island_world_area(isl, obj.matrix_world)
            if a_uv > 1e-10 and a_3d > 1e-10:
                st["polish_entries"].append((obj_name, fidxs, a_uv, a_3d))
                st["polish_total_uv"] += a_uv
                st["polish_total_3d"] += a_3d

            if time_budget is not None and (time.monotonic() - t0) >= time_budget:
                break

        for obj_name in bm_cache:
            bmesh.update_edit_mesh(obj_map[obj_name].data, loop_triangles=False, destructive=False)

        if st["polish_idx"] < len(items):
            frac = 0.74 + 0.13 * (st["polish_idx"] / total)
            uv_utils.PROGRESS_STATE.update(context, frac, f"Aligning & scaling ({st['polish_idx']}/{total})...")
            return False

        # Match existing unselected islands' texel density on partial unwrap so scale stays consistent!
        unselected_ratio = None
        if st["any_face_selected"]:
            unsel_uv = 0.0
            unsel_3d = 0.0
            for obj_name, obj in obj_map.items():
                bm_u = bmesh.from_edit_mesh(obj.data)
                bm_u.faces.index_update()
                uv_u = bm_u.loops.layers.uv.active
                if uv_u is None:
                    continue
                t_set = st["target_fidxs_by_obj"].get(obj_name, set())
                for f in bm_u.faces:
                    if f.hide or f.index in t_set:
                        continue
                    a3 = uv_utils.face_world_area(f, obj.matrix_world)
                    au = abs(uv_utils.face_uv_signed_area(f, uv_u))
                    if a3 > 1e-10 and au > 1e-10:
                        unsel_uv += au
                        unsel_3d += a3
            if unsel_uv > 1e-8 and unsel_3d > 1e-8:
                unselected_ratio = math.sqrt(unsel_uv / unsel_3d)

        # Apply equalized world-space scale across polished islands
        entries = st["polish_entries"]
        if entries and st["polish_total_3d"] > 1e-10:
            target_ratio = (
                unselected_ratio
                if unselected_ratio is not None
                else math.sqrt(st["polish_total_uv"] / st["polish_total_3d"])
            )
            bm_scale = {}
            for obj_name, fidxs, a_uv, a_3d in entries:
                obj = obj_map.get(obj_name)
                if obj is None:
                    continue
                if obj_name not in bm_scale:
                    bm = bmesh.from_edit_mesh(obj.data)
                    bm.faces.ensure_lookup_table()
                    bm_scale[obj_name] = (bm, bm.loops.layers.uv.verify())
                bm, uv_layer = bm_scale[obj_name]
                n_f = len(bm.faces)
                isl = [bm.faces[i] for i in fidxs if 0 <= i < n_f]
                if not isl:
                    continue
                factor = target_ratio / math.sqrt(a_uv / a_3d)
                u0_s, v0_s, u1_s, v1_s = uv_utils.island_uv_bounds(isl, uv_layer)
                duv_s = math.hypot(u1_s - u0_s, v1_s - v0_s)
                d3d_s = _island_world_bbox_diag(isl, obj.matrix_world)
                if (not math.isfinite(factor)) or (d3d_s > 1e-7 and duv_s * factor > max(d3d_s * target_ratio * 3.0, 1e-4)):
                    _reproject_spike_island_box(isl, uv_layer, obj.matrix_world, target_ratio, slot_offset_u=800.0)
                else:
                    center = uv_utils.island_uv_center(isl, uv_layer)
                    uv_utils.transform_island_uv(isl, uv_layer, center, scale_x=factor, scale_y=factor)
            for obj_name in bm_scale:
                bmesh.update_edit_mesh(obj_map[obj_name].data, loop_triangles=False, destructive=False)

            # Anti-Spike & Ultra-Long Strip Protection: repair exploded needles & bisect bottleneck strips!
            _repair_spike_and_long_islands(obj_map, st, target_ratio)

        # Clear stale custom-island borders on unwrapped faces
        for obj_name, obj in obj_map.items():
            obm = bmesh.from_edit_mesh(obj.data)
            if not st["any_face_selected"]:
                ops_brush_unwrap.clear_persisted_islands_on_faces(obj, obm, face_indices=None)
            else:
                sel_fi = st["target_fidxs_by_obj"].get(obj_name)
                if sel_fi:
                    ops_brush_unwrap.clear_persisted_islands_on_faces(obj, obm, face_indices=sel_fi)
            bmesh.update_edit_mesh(obj.data, loop_triangles=False, destructive=False)

        # Pack ONLY the unwrapped islands:
        #   - Partial selection -> freeze ALL unselected islands untouched and pack selected into free space!
        #   - Full mesh -> pack all islands across the tile cleanly!
        props = context.scene.better_uv
        if st["any_face_selected"]:
            ok, _, job = ops_pack._prepare_pack_job(
                context,
                big_priority_override=False,
                keep_stacked_override=False,
                rotate_override=bool(getattr(props, "pack_rotate", False)),
                keep_scale_override=(unselected_ratio is not None),
                pack_mode_override="TO_FREE",
                target_fidxs_override=st["target_fidxs_by_obj"],
            )
            if not ok:
                self._place_partial_islands_beside_occupied(context, st, obj_map)
                st["stage"] = "DONE"
                return True
        else:
            ok, _, job = ops_pack._prepare_pack_job(
                context,
                big_priority_override=False,
                keep_stacked_override=False,
                rotate_override=bool(getattr(props, "pack_rotate", False)),
                keep_scale_override=False,
                pack_mode_override="ALL",
            )
            if not ok:
                st["stage"] = "DONE"
                return True

        st["pack_job"] = job
        st["pack_rng"] = random.Random(101)
        st["pack_idx"] = 0
        st["pack_best_cov"] = 0.0
        st["pack_best_pl"] = None
        st["pack_best_order"] = list(range(len(job["items"])))
        st["stage"] = "PACK"
        uv_utils.PROGRESS_STATE.update(context, 0.89, f"Packing UV layout (0/{st['pack_passes']})...")
        return True

    def _place_partial_islands_beside_occupied(self, context, st, obj_map=None):
        """Place newly unwrapped partial-selection islands cleanly beside occupied bounds without touching unselected islands."""
        from . import ops_brush_unwrap
        props = context.scene.better_uv
        if obj_map is None:
            obj_map = {o.name: o for o in self._get_live_objs_from_names(st["obj_names"])}
        occupied = []
        for obj_name, obj in obj_map.items():
            bm_o = bmesh.from_edit_mesh(obj.data)
            bm_o.faces.index_update()
            uv_o = bm_o.loops.layers.uv.active
            if uv_o is None:
                continue
            t_set = st["target_fidxs_by_obj"].get(obj_name, set())
            for isl_o in uv_utils.extract_uv_islands(bm_o, uv_o, True, selected_only=False, include_all_visible=True):
                if any(f.index not in t_set for f in isl_o):
                    occupied.append(uv_utils.island_uv_bounds(isl_o, uv_o))
        margin_pl = max(uv_utils.get_effective_pack_margin(props), 0.008)
        for obj_name, fidxs, _, _ in st["polish_entries"]:
            obj = obj_map.get(obj_name)
            if obj is None:
                continue
            bm_p = bmesh.from_edit_mesh(obj.data)
            bm_p.faces.ensure_lookup_table()
            uv_p = bm_p.loops.layers.uv.verify()
            isl = [bm_p.faces[i] for i in fidxs if 0 <= i < len(bm_p.faces)]
            if not isl:
                continue
            u0, v0, u1, v1 = uv_utils.island_uv_bounds(isl, uv_p)
            iw, ih = max(u1 - u0, 1e-5), max(v1 - v0, 1e-5)
            nu, nv = ops_brush_unwrap._find_non_overlapping_uv_spot(iw, ih, occupied, margin=margin_pl)
            du, dv = nu - u0, nv - v0
            for f in isl:
                for lp in f.loops:
                    lp[uv_p].uv.x += du
                    lp[uv_p].uv.y += dv
            occupied.append((nu, nv, nu + iw, nv + ih))
            bmesh.update_edit_mesh(obj.data, loop_triangles=False, destructive=False)
        cov = uv_utils.compute_selection_uv_coverage(context, selected_only=False)
        st["final_cov"] = cov
        ops_pack._redraw_all(context)
        return cov

    def _step_pack(self, context, st, batch_size=2):
        job = st["pack_job"]
        if job is None:
            st["stage"] = "DONE"
            return True

        sub = job["sub_jobs"][0]
        items = sub["items"]
        lock_rot = job["coherent_rot"]

        # Fast path: use Native C++17 / GPU engine in 1 burst when installed!
        if job.get("use_native") and st["pack_idx"] == 0:
            sc_n, pl_n, _ = ops_pack._run_native_pack_subjob(
                job, sub, max_iterations=16, max_time_ms=1400, seed=101
            )
            if pl_n is not None:
                st["pack_best_cov"] = sc_n
                st["pack_best_pl"] = pl_n
                st["pack_idx"] = st["pack_passes"]

        for _ in range(batch_size):
            if st["pack_idx"] >= st["pack_passes"]:
                break
            it = st["pack_idx"]
            cand, h_id, ob, ov, alpha = ops_pack._next_candidate_config(
                items, it, st["pack_best_order"], st["pack_rng"], lock_rotation=lock_rot
            )
            cov, pl = ops_pack._find_pack_for_subjob(
                job, sub, cand, h_id, ob, ov, alpha, st["pack_best_cov"], it=it
            )
            if pl is not None and cov > st["pack_best_cov"]:
                st["pack_best_cov"] = cov
                st["pack_best_pl"] = pl
                st["pack_best_order"] = cand
            st["pack_idx"] += 1

        if st["pack_idx"] < st["pack_passes"]:
            frac = 0.89 + 0.09 * (st["pack_idx"] / max(1, st["pack_passes"]))
            uv_utils.PROGRESS_STATE.update(context, frac, f"Packing UV layout ({st['pack_idx']}/{st['pack_passes']})...")
            return False

        cov_final = 0.0
        if st["pack_best_pl"] is not None:
            best_pl = ops_pack._finalize_sub_placements(job, job["sub_jobs"][0], st["pack_best_pl"])
            cov_final = ops_pack._write_pack_placements(context, job, [best_pl])
            ops_pack._redraw_all(context)
        elif st.get("any_face_selected"):
            cov_final = self._place_partial_islands_beside_occupied(context, st)

        st["final_cov"] = cov_final
        st["stage"] = "DONE"
        return True

    def _cleanup_modal(self, context, cancelled=False):
        if self._timer is not None:
            try:
                context.window_manager.event_timer_remove(self._timer)
            except Exception:
                pass
            self._timer = None
        st = self._state
        if st is not None:
            if st.get("native_cancel") is not None:
                pack_native.request_cancel(st["native_cancel"])
            th_n = st.get("native_thread")
            if th_n is not None and th_n.is_alive():
                th_n.join(timeout=1.5)
            st["native_thread"] = None
            if st.get("native_cancel") is not None:
                pack_native.destroy_cancel_token(st["native_cancel"])
                st["native_cancel"] = None
            objs = self._get_live_objs_from_names(st["obj_names"])
            if cancelled:
                self._restore_mesh_state(
                    objs, st["saved_seams"], st["saved_sel"], st["saved_vert_cos"], saved_uvs=st.get("saved_uvs"), saved_pins=st.get("saved_pins"), saved_uv_sel=st.get("saved_uv_sel")
                )
            elif not st["mesh_restored"]:
                self._restore_mesh_state(objs, st["saved_seams"], st["saved_sel"], st["saved_vert_cos"], saved_uvs=None, saved_pins=st.get("saved_pins"), saved_uv_sel=st.get("saved_uv_sel"))
        uv_utils.PROGRESS_STATE.end(context)
        ops_pack._redraw_all(context)
        self._state = None

    def invoke(self, context, event):
        uv_utils.PROGRESS_STATE.begin(context, "Smart Unwrap", "Preparing mesh...", 0.03, cancellable=True)
        st, err = self._init_pipeline(context, save_uv_backup=True)
        if st is None:
            uv_utils.PROGRESS_STATE.end(context)
            self.report({"WARNING"}, err)
            return {"CANCELLED"}

        self._state = st

        # Instant synchronous path for small meshes (<= 800 faces)
        if st["total_target_faces"] <= 800:
            try:
                self._run_all_sync(context, st)
                if st["stage"] == "ERROR":
                    self.report({"ERROR"}, st["error"])
                    return {"CANCELLED"}
                cov = st.get("final_cov", 0.0)
                context.scene.better_uv.uv_coverage = cov
                ops_check.refresh_active_overlays(context)
                self.report({"INFO"}, self._format_done_msg(st, cov, len(st["polish_entries"])))
                return {"FINISHED"}
            finally:
                if not st["mesh_restored"]:
                    objs = self._get_live_objs_from_names(st["obj_names"])
                    self._restore_mesh_state(objs, st["saved_seams"], st["saved_sel"], st["saved_vert_cos"], saved_uvs=None, saved_pins=st.get("saved_pins"), saved_uv_sel=st.get("saved_uv_sel"))
                uv_utils.PROGRESS_STATE.end(context)
                self._state = None

        # Stepped modal path with live animated progress bar & Esc cancel for complex meshes!
        uv_utils.PROGRESS_STATE.update(context, 0.08, f"Analyzing cuts (0/{len(st['shell_queue'])})...")
        self._timer = context.window_manager.event_timer_add(0.01, window=context.window)
        context.window_manager.modal_handler_add(self)
        return {"RUNNING_MODAL"}

    def modal(self, context, event):
        st = self._state
        if context.mode != "EDIT_MESH" or st is None:
            self._cleanup_modal(context, cancelled=True)
            return {"CANCELLED"}

        if (event.type == "ESC" and event.value == "PRESS") or uv_utils.PROGRESS_STATE.cancel_requested:
            self._cleanup_modal(context, cancelled=True)
            self.report({"INFO"}, "Smart Unwrap cancelled. Original UVs restored.")
            return {"CANCELLED"}

        if event.type != "TIMER":
            return {"PASS_THROUGH"}

        try:
            stage = st["stage"]
            if stage == "CUTS":
                self._step_cuts(context, st, time_budget=0.055)
            elif stage == "UNWRAP":
                self._step_unwrap(context, st)
            elif stage == "REFINE":
                self._step_refine_one_pass(context, st)
            elif stage == "RESTORE_AND_PROJECT":
                self._step_restore_and_project(context, st)
            elif stage == "POLISH":
                self._step_polish(context, st, time_budget=0.055)
            elif stage == "PACK":
                self._step_pack(context, st, batch_size=2)

            if st["stage"] == "ERROR":
                err_msg = st["error"]
                self._cleanup_modal(context, cancelled=True)
                self.report({"ERROR"}, err_msg)
                return {"CANCELLED"}

            if st["stage"] == "DONE":
                cov = st.get("final_cov", 0.0)
                v_idx = st["v_idx"]
                var_name = st["var_name"]
                n_isl = len(st["polish_entries"])
                context.scene.better_uv.uv_coverage = cov
                done_msg = self._format_done_msg(st, cov, n_isl)
                self._cleanup_modal(context, cancelled=False)
                ops_check.refresh_active_overlays(context)
                self.report({"INFO"}, done_msg)
                return {"FINISHED"}
        except Exception as exc:
            self._cleanup_modal(context, cancelled=True)
            self.report({"ERROR"}, f"Smart Unwrap error: {exc}")
            return {"CANCELLED"}

        return {"RUNNING_MODAL"}

    def _run_all_sync(self, context, st):
        while st["stage"] not in {"DONE", "ERROR"}:
            stage = st["stage"]
            if stage == "CUTS":
                self._step_cuts(context, st, time_budget=None)
            elif stage == "UNWRAP":
                self._step_unwrap(context, st)
            elif stage == "REFINE":
                self._step_refine_one_pass(context, st)
            elif stage == "RESTORE_AND_PROJECT":
                self._step_restore_and_project(context, st)
            elif stage == "POLISH":
                self._step_polish(context, st, time_budget=None)
            elif stage == "PACK":
                self._step_pack(context, st, batch_size=st["pack_passes"])

    def _format_done_msg(self, st, cov, n_isl):
        v_tag = f"{st['v_idx'] + 1}/{len(_VARIANTS)} - {st['var_name']}"
        if st.get("any_face_selected"):
            return f"Smart Unwrap ({v_tag}): {n_isl} selected island(s)."
        return f"Smart Unwrap ({v_tag}): {n_isl} island(s), {cov:.1f}% coverage."

    def execute(self, context):
        uv_utils.PROGRESS_STATE.begin(context, "Smart Unwrap", "Preparing mesh...", 0.03, cancellable=False)
        st, err = self._init_pipeline(context, save_uv_backup=False)
        if st is None:
            uv_utils.PROGRESS_STATE.end(context)
            self.report({"WARNING"}, err)
            return {"CANCELLED"}
        try:
            self._run_all_sync(context, st)
            if st["stage"] == "ERROR":
                self.report({"ERROR"}, st["error"])
                return {"CANCELLED"}
            cov = st.get("final_cov", 0.0)
            context.scene.better_uv.uv_coverage = cov
            ops_check.refresh_active_overlays(context)
            self.report({"INFO"}, self._format_done_msg(st, cov, len(st["polish_entries"])))
            return {"FINISHED"}
        finally:
            if not st["mesh_restored"]:
                objs = self._get_live_objs_from_names(st["obj_names"])
                self._restore_mesh_state(objs, st["saved_seams"], st["saved_sel"], st["saved_vert_cos"], saved_uvs=None, saved_pins=st.get("saved_pins"), saved_uv_sel=st.get("saved_uv_sel"))
            uv_utils.PROGRESS_STATE.end(context)


def _read_control_zone_faces(bm, candidate_faces=None):
    """Read persisted `(protect_set, attract_set)` BMFace sets from `SEAM_CONTROL_LAYER_NAME`."""
    faces_layers = getattr(getattr(bm, "faces", None), "layers", None)
    int_layers = getattr(faces_layers, "int", None)
    layer = int_layers.get(SEAM_CONTROL_LAYER_NAME) if int_layers is not None else None
    if layer is None:
        return set(), set()
    pool = candidate_faces if candidate_faces is not None else bm.faces
    prot = set()
    attr = set()
    for f in pool:
        val = int(f[layer])
        if val == 1:
            prot.add(f)
        elif val == 2:
            attr.add(f)
    return prot, attr


class _ControlOverlayState:
    def __init__(self):
        self.reset()

    def reset(self):
        self.active = False
        self.handle_3d = None
        self.prot_tris = []
        self.attr_tris = []
        self.prot_count = 0
        self.attr_count = 0


CONTROL_OVERLAY_STATE = _ControlOverlayState()


def is_control_overlay_active():
    return bool(CONTROL_OVERLAY_STATE.active)


def refresh_control_overlay_data(context):
    """Build translucent 3D triangle batches for Protect (Blue) and Attract (Orange) control zones."""
    objs = uv_utils.get_edit_mesh_objects(context) if getattr(context, "mode", None) == "EDIT_MESH" else []
    prot_tris = []
    attr_tris = []
    p_cnt = 0
    a_cnt = 0

    for obj in objs:
        bm = bmesh.from_edit_mesh(obj.data)
        prot_f, attr_f = _read_control_zone_faces(bm)
        mw = obj.matrix_world
        for f in prot_f:
            if f.hide or len(f.verts) < 3:
                continue
            p_cnt += 1
            pts = [mw @ v.co for v in f.verts]
            p0 = (pts[0].x, pts[0].y, pts[0].z)
            for i in range(1, len(pts) - 1):
                prot_tris.extend((p0, (pts[i].x, pts[i].y, pts[i].z), (pts[i + 1].x, pts[i + 1].y, pts[i + 1].z)))
        for f in attr_f:
            if f.hide or len(f.verts) < 3:
                continue
            a_cnt += 1
            pts = [mw @ v.co for v in f.verts]
            p0 = (pts[0].x, pts[0].y, pts[0].z)
            for i in range(1, len(pts) - 1):
                attr_tris.extend((p0, (pts[i].x, pts[i].y, pts[i].z), (pts[i + 1].x, pts[i + 1].y, pts[i + 1].z)))

    CONTROL_OVERLAY_STATE.prot_tris = prot_tris
    CONTROL_OVERLAY_STATE.attr_tris = attr_tris
    CONTROL_OVERLAY_STATE.prot_count = p_cnt
    CONTROL_OVERLAY_STATE.attr_count = a_cnt
    ops_pack._redraw_all(context)
    return (p_cnt + a_cnt) > 0


def _draw_control_zones_3d():
    if not _HAS_GPU or not CONTROL_OVERLAY_STATE.active:
        return
    if not CONTROL_OVERLAY_STATE.prot_tris and not CONTROL_OVERLAY_STATE.attr_tris:
        return
    pushed = False
    try:
        shader = gpu.shader.from_builtin("UNIFORM_COLOR")
        mv = gpu.matrix.get_model_view_matrix()
        proj = gpu.matrix.get_projection_matrix()
        gpu.matrix.push()
        pushed = True
        gpu.state.blend_set("ALPHA")
        gpu.state.depth_test_set("LESS_EQUAL")
        gpu.matrix.load_matrix(uv_utils.make_view_depth_bias_matrix(proj, 0.0006, 5e-6) @ mv)
        if CONTROL_OVERLAY_STATE.prot_tris:
            b_p = batch_for_shader(shader, "TRIS", {"pos": CONTROL_OVERLAY_STATE.prot_tris})
            shader.bind()
            shader.uniform_float("color", (0.12, 0.55, 1.0, 0.42))
            b_p.draw(shader)
        if CONTROL_OVERLAY_STATE.attr_tris:
            b_a = batch_for_shader(shader, "TRIS", {"pos": CONTROL_OVERLAY_STATE.attr_tris})
            shader.bind()
            shader.uniform_float("color", (1.0, 0.42, 0.08, 0.48))
            b_a.draw(shader)
    except Exception:
        pass
    finally:
        if pushed:
            try:
                gpu.matrix.pop()
            except Exception:
                pass
        gpu.state.depth_test_set("NONE")
        gpu.state.blend_set("NONE")


def enable_control_overlay(context):
    refresh_control_overlay_data(context)
    if not CONTROL_OVERLAY_STATE.active:
        CONTROL_OVERLAY_STATE.active = True
        if _HAS_GPU and hasattr(bpy.types, "SpaceView3D"):
            CONTROL_OVERLAY_STATE.handle_3d = bpy.types.SpaceView3D.draw_handler_add(
                _draw_control_zones_3d, (), "WINDOW", "POST_VIEW"
            )
    ops_pack._redraw_all(context)


def disable_control_overlay(context=None):
    if CONTROL_OVERLAY_STATE.handle_3d is not None:
        try:
            bpy.types.SpaceView3D.draw_handler_remove(CONTROL_OVERLAY_STATE.handle_3d, "WINDOW")
        except Exception:
            pass
    CONTROL_OVERLAY_STATE.reset()
    if context is not None:
        ops_pack._redraw_all(context)


class BETTERUV_OT_mark_seam_zone(bpy.types.Operator):
    """Mark selected faces to protect from or attract automatic UV cuts"""
    bl_idname = "better_uv.mark_seam_zone"
    bl_label = "Mark Seam Zone"
    bl_options = {"REGISTER", "UNDO"}

    zone: bpy.props.EnumProperty(
        name="Zone",
        items=[
            ("PROTECT", "Protect", "Keep automatic cuts away from selected faces"),
            ("ATTRACT", "Attract", "Guide automatic cuts into selected faces"),
            ("CLEAR", "Clear", "Clear seam control zones on selected faces"),
        ],
        default="PROTECT",
    )

    @classmethod
    def description(cls, context, properties):
        zone = getattr(properties, "zone", "PROTECT")
        if zone == "PROTECT":
            return "Protect selected faces (Blue) from automatic UV cuts. Smart Unwrap avoids placing seams across protected areas like faces or hero surfaces."
        if zone == "ATTRACT":
            return "Attract automatic UV cuts into selected faces (Orange). Smart Unwrap prefers placing seams inside these areas, such as hidden backs or creases."
        return "Clear Protect and Attract seam zones from selected faces (or the whole mesh if nothing is selected)."

    @classmethod
    def poll(cls, context):
        return context.mode == "EDIT_MESH" and not uv_utils.is_modal_busy()

    def execute(self, context):
        sync = uv_utils.is_uv_sync(context)
        objs = uv_utils.get_edit_mesh_objects(context)
        if not objs:
            self.report({"WARNING"}, "No mesh in Edit Mode.")
            return {"CANCELLED"}

        bm_refs, target_by_obj, is_partial = uv_utils.resolve_target_faces_multi(objs, sync)
        if self.zone != "CLEAR" and not is_partial:
            bm_refs.clear()
            self.report({"WARNING"}, "Select faces first to assign a seam control zone.")
            return {"CANCELLED"}

        # Extract integer face indices BEFORE creating any BMesh face custom-data layer:
        # in Blender 5.x, bm.faces.layers.int.new(...) can reallocate face storage and
        # invalidate previously held BMFace references!
        target_fidxs_by_obj = {}
        for obj in objs:
            bm = bm_refs[obj.name]
            tfaces = target_by_obj.get(obj.name, [])
            if not tfaces:
                continue
            bm.faces.index_update()
            fidxs = [f.index for f in tfaces if getattr(f, "is_valid", True)]
            if fidxs:
                target_fidxs_by_obj[obj.name] = fidxs
        bm_refs.clear()

        val = 1 if self.zone == "PROTECT" else (2 if self.zone == "ATTRACT" else 0)
        marked = 0
        for obj in objs:
            fidxs = target_fidxs_by_obj.get(obj.name)
            if not fidxs:
                continue
            bm = bmesh.from_edit_mesh(obj.data)
            int_layers = getattr(getattr(bm.faces, "layers", None), "int", None)
            if int_layers is None:
                continue
            layer = int_layers.get(SEAM_CONTROL_LAYER_NAME)
            created = False
            if layer is None:
                if val == 0:
                    continue
                layer = int_layers.new(SEAM_CONTROL_LAYER_NAME)
                created = True
            bm.faces.ensure_lookup_table()
            layer = bm.faces.layers.int.get(SEAM_CONTROL_LAYER_NAME)
            if layer is None:
                continue
            n_f = len(bm.faces)
            for fi in fidxs:
                if 0 <= fi < n_f:
                    f = bm.faces[fi]
                    if int(f[layer]) != val:
                        f[layer] = val
                        marked += 1
            bmesh.update_edit_mesh(obj.data, loop_triangles=False, destructive=created)

        if marked > 0:
            reset_unwrap_cycle_state()
        if val in (1, 2):
            enable_control_overlay(context)
            lbl = "Protect (Blue)" if val == 1 else "Attract (Orange)"
            self.report({"INFO"}, f"Marked {marked} face(s) as {lbl} for Smart Unwrap.")
        else:
            has_any = refresh_control_overlay_data(context)
            if not has_any and CONTROL_OVERLAY_STATE.active:
                disable_control_overlay(context)
            self.report({"INFO"}, f"Cleared seam control zones on {marked} face(s)." if marked else "No seam control zones to clear.")
        return {"FINISHED"}


class BETTERUV_OT_toggle_control_overlay(bpy.types.Operator):
    """Show or hide the 3D overlay for Protect (Blue) and Attract (Orange) seam zones"""
    bl_idname = "better_uv.toggle_control_overlay"
    bl_label = "Show Zones"
    bl_options = {"REGISTER"}

    @classmethod
    def poll(cls, context):
        return context.mode == "EDIT_MESH" or CONTROL_OVERLAY_STATE.active

    def execute(self, context):
        if CONTROL_OVERLAY_STATE.active:
            disable_control_overlay(context)
            self.report({"INFO"}, "Seam Control Zone overlay OFF.")
            return {"FINISHED"}
        has_any = refresh_control_overlay_data(context)
        if not has_any:
            self.report({"WARNING"}, "No Protect or Attract zones marked yet.")
            return {"CANCELLED"}
        enable_control_overlay(context)
        self.report(
            {"INFO"},
            f"Zones ON: {CONTROL_OVERLAY_STATE.prot_count} Protect (Blue) | {CONTROL_OVERLAY_STATE.attr_count} Attract (Orange).",
        )
        return {"FINISHED"}


class BETTERUV_OT_smart_unwrap(_SmartUnwrapBase, bpy.types.Operator):
    """Unwrap the mesh automatically with minimal distortion and clean island layout (click repeatedly to cycle 12 layouts)"""
    bl_idname = "better_uv.smart_unwrap"
    bl_label = "Smart Unwrap"
    bl_options = {"REGISTER", "UNDO"}


class BETTERUV_OT_reset_unwrap_cycle(bpy.types.Operator):
    """Reset the Smart Unwrap variant cycle back to 1/12 (Auto Smart)"""
    bl_idname = "better_uv.reset_unwrap_cycle"
    bl_label = "Reset Unwrap Cycle"
    bl_options = {"INTERNAL"}

    @classmethod
    def poll(cls, context):
        return bool(get_unwrap_cycle_label()) and not uv_utils.is_modal_busy()

    def execute(self, context):
        reset_unwrap_cycle_state()
        ops_pack._redraw_all(context)
        self.report({"INFO"}, "Smart Unwrap cycle reset to 1/12 (Auto Smart).")
        return {"FINISHED"}


CLASSES = (
    BETTERUV_OT_smart_unwrap,
    BETTERUV_OT_reset_unwrap_cycle,
    BETTERUV_OT_mark_seam_zone,
    BETTERUV_OT_toggle_control_overlay,
)


def register():
    for cls in CLASSES:
        bpy.utils.register_class(cls)


def unregister():
    disable_control_overlay(None)
    reset_unwrap_cycle_state()
    for cls in reversed(CLASSES):
        bpy.utils.unregister_class(cls)
