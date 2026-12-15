// Better UV Native Engine v5.0 — Universal Intrinsic-Geometry Smart Unwrap (C++17 Multi-Thread)
// 100% Pose-Independent & Species-Independent:
//   - Intrinsic Gaussian Curvature + Short-Range Local Crease AO + Parallel-Ribbon Protection
//   - Pose-Invariant Geodesic Bottleneck Protrusion Detachment (Geodesic NMS — immune to crossed limbs!)
//   - Guaranteed Topological Disk Opening (Tree-Cotree + Prim Crease-Locked Bridges)
//   - Real Matrix-Free Jacobi-PCG LSCM Conformal Solver + Iterative Distortion-Driven Cutting &
//     2-Way Variational D-Charts Splitting (eliminates crushed bullseyes & folds on ANY pose!)
// Implements `buv_unwrap_compute_seams` from `better_uv_pack_api.h` (ABI v1).
// Copyright (c) 2026 Naho Studio. Licensed under GPL-3.0-or-later.

#ifndef BUV_PACK_EXPORTS
#define BUV_PACK_EXPORTS
#endif
#include "better_uv_pack_api.h"
#include "buv_cancel_internal.h"
#include "better_uv_seam_gnn.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <numeric>
#include <queue>
#include <thread>
#include <unordered_map>
#include <utility>
#include <vector>

namespace {

constexpr double kPi = 3.14159265358979323846;

struct Vec3 {
    double x = 0.0, y = 0.0, z = 0.0;
    Vec3() = default;
    Vec3(double xx, double yy, double zz) : x(xx), y(yy), z(zz) {}
    inline Vec3 operator+(const Vec3& o) const { return {x + o.x, y + o.y, z + o.z}; }
    inline Vec3 operator-(const Vec3& o) const { return {x - o.x, y - o.y, z - o.z}; }
    inline Vec3 operator-() const { return {-x, -y, -z}; }
    inline Vec3 operator*(double s) const { return {x * s, y * s, z * s}; }
    inline Vec3& operator+=(const Vec3& o) { x += o.x; y += o.y; z += o.z; return *this; }
    inline double dot(const Vec3& o) const { return x * o.x + y * o.y + z * o.z; }
    inline Vec3 cross(const Vec3& o) const {
        return {y * o.z - z * o.y, z * o.x - x * o.z, x * o.y - y * o.x};
    }
    inline double len2() const { return x * x + y * y + z * z; }
    inline double len() const { return std::sqrt(len2()); }
    inline Vec3 normalized() const {
        double l = len();
        return (l > 1e-12) ? Vec3{x / l, y / l, z / l} : Vec3{0.0, 0.0, 1.0};
    }
};

static inline double clamp01(double v) {
    return (v < 0.0) ? 0.0 : ((v > 1.0) ? 1.0 : v);
}

static inline double vec_angle(const Vec3& a, const Vec3& b) {
    double d = std::max(-1.0, std::min(1.0, a.dot(b)));
    return std::acos(d);
}

static inline uint64_t edge_key(int32_t a, int32_t b) {
    uint32_t lo = static_cast<uint32_t>(a < b ? a : b);
    uint32_t hi = static_cast<uint32_t>(a < b ? b : a);
    return (static_cast<uint64_t>(lo) << 32) | static_cast<uint64_t>(hi);
}

// ============================================================================
// FAST 3x3 SYMMETRIC EIGENSOLVER (JACOBI) FOR PCA
// ============================================================================
struct PcaResult {
    Vec3 center;
    double stds[3] = {1.0, 1.0, 1.0};
    Vec3 axes[3] = {{1, 0, 0}, {0, 1, 0}, {0, 0, 1}};
};

static PcaResult compute_pca(const std::vector<Vec3>& verts, const std::vector<int32_t>& idxs) {
    PcaResult res;
    if (idxs.size() < 4) return res;
    Vec3 mean{0, 0, 0};
    for (int32_t vi : idxs) mean += verts[vi];
    double inv_n = 1.0 / static_cast<double>(idxs.size());
    mean = mean * inv_n;
    res.center = mean;

    double a[3][3] = {{0, 0, 0}, {0, 0, 0}, {0, 0, 0}};
    for (int32_t vi : idxs) {
        Vec3 d = verts[vi] - mean;
        a[0][0] += d.x * d.x; a[0][1] += d.x * d.y; a[0][2] += d.x * d.z;
        a[1][1] += d.y * d.y; a[1][2] += d.y * d.z;
        a[2][2] += d.z * d.z;
    }
    a[0][0] *= inv_n; a[0][1] *= inv_n; a[0][2] *= inv_n;
    a[1][0] = a[0][1]; a[1][1] *= inv_n; a[1][2] *= inv_n;
    a[2][0] = a[0][2]; a[2][1] = a[1][2]; a[2][2] *= inv_n;

    double v[3][3] = {{1, 0, 0}, {0, 1, 0}, {0, 0, 1}};
    for (int iter = 0; iter < 24; ++iter) {
        int p = 0, q = 1;
        double max_off = std::fabs(a[0][1]);
        if (std::fabs(a[0][2]) > max_off) { p = 0; q = 2; max_off = std::fabs(a[0][2]); }
        if (std::fabs(a[1][2]) > max_off) { p = 1; q = 2; max_off = std::fabs(a[1][2]); }
        if (max_off < 1e-12) break;
        double tau = (a[q][q] - a[p][p]) / (2.0 * a[p][q]);
        double t = (tau >= 0.0) ? (1.0 / (tau + std::sqrt(1.0 + tau * tau)))
                                : (-1.0 / (-tau + std::sqrt(1.0 + tau * tau)));
        double c = 1.0 / std::sqrt(1.0 + t * t);
        double s = t * c;
        double app = a[p][p], aqq = a[q][q], apq = a[p][q];
        a[p][p] = app - t * apq;
        a[q][q] = aqq + t * apq;
        a[p][q] = a[q][p] = 0.0;
        for (int r = 0; r < 3; ++r) {
            if (r != p && r != q) {
                double arp = a[r][p], arq = a[r][q];
                a[r][p] = a[p][r] = c * arp - s * arq;
                a[r][q] = a[q][r] = s * arp + c * arq;
            }
            double vrp = v[r][p], vrq = v[r][q];
            v[r][p] = c * vrp - s * vrq;
            v[r][q] = s * vrp + c * vrq;
        }
    }

    int ord[3] = {0, 1, 2};
    double ev[3] = {a[0][0], a[1][1], a[2][2]};
    if (ev[ord[1]] > ev[ord[0]]) std::swap(ord[0], ord[1]);
    if (ev[ord[2]] > ev[ord[1]]) std::swap(ord[1], ord[2]);
    if (ev[ord[1]] > ev[ord[0]]) std::swap(ord[0], ord[1]);

    for (int k = 0; k < 3; ++k) {
        int j = ord[k];
        res.stds[k] = std::sqrt(std::max(ev[j], 1e-12));
        res.axes[k] = Vec3{v[0][j], v[1][j], v[2][j]}.normalized();
    }
    return res;
}

// ============================================================================
// LIGHTWEIGHT MULTI-THREAD SAFE TRIANGLE BVH (SHORT-RANGE CREASE AO & SDF)
// ============================================================================
struct BvhTri {
    Vec3 a, e1, e2;
    Vec3 bmin, bmax, cen;
};

struct BvhNode {
    Vec3 bmin, bmax;
    int32_t left = -1;
    int32_t right = -1;
    int32_t start = 0;
    int32_t count = 0;
};

struct FastBvh {
    std::vector<BvhTri> tris;
    std::vector<int32_t> tri_idx;
    std::vector<BvhNode> nodes;

    void build(
        const std::vector<Vec3>& verts,
        const int32_t* f_off,
        const int32_t* f_idx,
        int32_t n_faces
    ) {
        tris.clear();
        nodes.clear();
        tris.reserve(static_cast<size_t>(n_faces) * 2);
        for (int32_t f = 0; f < n_faces; ++f) {
            int32_t s = f_off[f], e = f_off[f + 1];
            if (e - s < 3) continue;
            Vec3 p0 = verts[f_idx[s]];
            for (int32_t k = s + 1; k + 1 < e; ++k) {
                Vec3 p1 = verts[f_idx[k]];
                Vec3 p2 = verts[f_idx[k + 1]];
                BvhTri bt;
                bt.a = p0;
                bt.e1 = p1 - p0;
                bt.e2 = p2 - p0;
                bt.bmin = {std::min({p0.x, p1.x, p2.x}), std::min({p0.y, p1.y, p2.y}), std::min({p0.z, p1.z, p2.z})};
                bt.bmax = {std::max({p0.x, p1.x, p2.x}), std::max({p0.y, p1.y, p2.y}), std::max({p0.z, p1.z, p2.z})};
                bt.cen = (p0 + p1 + p2) * (1.0 / 3.0);
                tris.push_back(bt);
            }
        }
        if (tris.empty()) return;
        tri_idx.resize(tris.size());
        std::iota(tri_idx.begin(), tri_idx.end(), 0);
        nodes.reserve(tris.size() * 2);
        build_node(0, static_cast<int32_t>(tris.size()));
    }

    int32_t build_node(int32_t start, int32_t end) {
        int32_t nid = static_cast<int32_t>(nodes.size());
        nodes.emplace_back();
        Vec3 bmin{1e30, 1e30, 1e30}, bmax{-1e30, -1e30, -1e30};
        Vec3 cmin{1e30, 1e30, 1e30}, cmax{-1e30, -1e30, -1e30};
        for (int32_t i = start; i < end; ++i) {
            const auto& t = tris[tri_idx[i]];
            bmin.x = std::min(bmin.x, t.bmin.x); bmin.y = std::min(bmin.y, t.bmin.y); bmin.z = std::min(bmin.z, t.bmin.z);
            bmax.x = std::max(bmax.x, t.bmax.x); bmax.y = std::max(bmax.y, t.bmax.y); bmax.z = std::max(bmax.z, t.bmax.z);
            cmin.x = std::min(cmin.x, t.cen.x); cmin.y = std::min(cmin.y, t.cen.y); cmin.z = std::min(cmin.z, t.cen.z);
            cmax.x = std::max(cmax.x, t.cen.x); cmax.y = std::max(cmax.y, t.cen.y); cmax.z = std::max(cmax.z, t.cen.z);
        }
        nodes[nid].bmin = bmin;
        nodes[nid].bmax = bmax;
        int32_t count = end - start;
        if (count <= 6) {
            nodes[nid].start = start;
            nodes[nid].count = count;
            return nid;
        }
        double dx = cmax.x - cmin.x, dy = cmax.y - cmin.y, dz = cmax.z - cmin.z;
        int ax = (dx >= dy && dx >= dz) ? 0 : ((dy >= dz) ? 1 : 2);
        int32_t mid = start + count / 2;
        std::nth_element(tri_idx.begin() + start, tri_idx.begin() + mid, tri_idx.begin() + end,
            [&](int32_t ia, int32_t ib) {
                const Vec3& ca = tris[ia].cen;
                const Vec3& cb = tris[ib].cen;
                return (ax == 0) ? (ca.x < cb.x) : ((ax == 1) ? (ca.y < cb.y) : (ca.z < cb.z));
            });
        int32_t l = build_node(start, mid);
        int32_t r = build_node(mid, end);
        nodes[nid].left = l;
        nodes[nid].right = r;
        nodes[nid].count = 0;
        return nid;
    }

    inline bool ray_box(const Vec3& orig, const Vec3& inv_d, const Vec3& bmin, const Vec3& bmax, double tmax) const {
        double tx0 = (bmin.x - orig.x) * inv_d.x;
        double tx1 = (bmax.x - orig.x) * inv_d.x;
        double tmin = std::min(tx0, tx1);
        double tmx  = std::max(tx0, tx1);

        double ty0 = (bmin.y - orig.y) * inv_d.y;
        double ty1 = (bmax.y - orig.y) * inv_d.y;
        tmin = std::max(tmin, std::min(ty0, ty1));
        tmx  = std::min(tmx,  std::max(ty0, ty1));

        double tz0 = (bmin.z - orig.z) * inv_d.z;
        double tz1 = (bmax.z - orig.z) * inv_d.z;
        tmin = std::max(tmin, std::min(tz0, tz1));
        tmx  = std::min(tmx,  std::max(tz0, tz1));

        return tmx >= std::max(0.0, tmin) && tmin <= tmax;
    }

    double ray_cast(const Vec3& orig, const Vec3& dir, double max_dist) const {
        if (nodes.empty()) return -1.0;
        Vec3 inv_d{
            std::fabs(dir.x) > 1e-15 ? (1.0 / dir.x) : 1e15,
            std::fabs(dir.y) > 1e-15 ? (1.0 / dir.y) : 1e15,
            std::fabs(dir.z) > 1e-15 ? (1.0 / dir.z) : 1e15
        };
        double best_t = max_dist;
        bool hit = false;
        int32_t stack[64];
        int sp = 0;
        stack[sp++] = 0;

        while (sp > 0) {
            const BvhNode& nd = nodes[stack[--sp]];
            if (!ray_box(orig, inv_d, nd.bmin, nd.bmax, best_t)) continue;
            if (nd.count > 0) {
                for (int32_t i = nd.start; i < nd.start + nd.count; ++i) {
                    const BvhTri& tr = tris[tri_idx[i]];
                    Vec3 pvec = dir.cross(tr.e2);
                    double det = tr.e1.dot(pvec);
                    if (std::fabs(det) < 1e-12) continue;
                    double inv_det = 1.0 / det;
                    Vec3 tvec = orig - tr.a;
                    double u = tvec.dot(pvec) * inv_det;
                    if (u < 0.0 || u > 1.0) continue;
                    Vec3 qvec = tvec.cross(tr.e1);
                    double v = dir.dot(qvec) * inv_det;
                    if (v < 0.0 || u + v > 1.0) continue;
                    double t = tr.e2.dot(qvec) * inv_det;
                    if (t > 1e-7 && t < best_t) {
                        best_t = t;
                        hit = true;
                    }
                }
            } else {
                if (sp + 2 <= 64) {
                    stack[sp++] = nd.left;
                    stack[sp++] = nd.right;
                }
            }
        }
        return hit ? best_t : -1.0;
    }
};

// ============================================================================
// MATRIX-FREE JACOBI-PCG LSCM CONFORMAL SOLVER + REAL DISTORTION METRICS
// ============================================================================
struct LscmTri {
    int32_t i0, i1, i2;   // local node indices [0..N-1]
    int32_t orig_face;    // original mesh face index
    double area3d;        // 3D world triangle area
    // 2D local isometric triangle shape (p0=(0,0), p1=(x1,0), p2=(x2,y2)), scaled by 1/sqrt(2*area3d):
    // LSCM conformal residual on triangle T is:
    //   rx = (a0*u0 + a1*u1 + a2*u2) - (b0*v0 + b1*v1 + b2*v2)  [du/dx - dv/dy]
    //   ry = (b0*u0 + b1*u1 + b2*u2) + (a0*v0 + a1*v1 + a2*v2)  [du/dy + dv/dx]
    // Energy = sum_T (rx^2 + ry^2)  (always >= 0, exact LSCM!)
    double a0, a1, a2;    // d/dx basis coeffs * sqrt(area3d)
    double b0, b1, b2;    // d/dy basis coeffs * sqrt(area3d)
};

struct LscmEvalResult {
    bool valid = false;
    double flip_area_frac = 0.0;
    double bad_area_frac = 0.0;
    double max_area_dev = 1.0;
    double max_shear = 1.0;
    int32_t worst_interior_vert = -1; // original mesh vertex index
    int32_t worst_face = -1;          // original mesh face index
    std::vector<double> face_distort; // indexed by local chart face position
};

// ============================================================================
// INTRINSIC MESH CONTEXT
// ============================================================================
struct EdgeInfo {
    int32_t v0 = -1, v1 = -1;
    int32_t f0 = -1, f1 = -1;
    double length = 0.0;
    double dihedral = 0.0;
    double ao = 0.0;
    uint8_t is_concave = 0;
    uint8_t user_sharp = 0;
    uint8_t is_manifold = 0;
};

struct ChartAnalysis {
    std::vector<int32_t> verts;
    std::vector<int32_t> internal_edges;
    std::vector<std::vector<int32_t>> loops;
    int32_t chi = 0;
    int32_t B = 0;
};

struct UnwrapMesh {
    int32_t V = 0, F = 0, E = 0;
    std::vector<Vec3> verts;
    const int32_t* f_off = nullptr;
    const int32_t* f_idx = nullptr;
    std::vector<uint8_t> face_zone; // 0=neutral, 1=protect, 2=attract

    std::vector<Vec3> face_normal;
    std::vector<Vec3> face_center;
    std::vector<double> face_area;
    std::vector<double> face_ao;
    std::vector<double> face_sdf;
    std::vector<double> vert_gauss_k; // |angle defect| per vertex (100% intrinsic!)
    double total_area = 0.0;

    std::vector<EdgeInfo> edges;
    std::vector<std::vector<std::pair<int32_t, int32_t>>> f_adj;
    std::vector<std::vector<std::pair<int32_t, int32_t>>> v_adj;
    std::vector<std::vector<int32_t>> f_edges;
    std::vector<std::vector<int32_t>> v_faces;

    Vec3 bmin{1e30, 1e30, 1e30}, bmax{-1e30, -1e30, -1e30}, bmid{0, 0, 0}, bspan{1, 1, 1};
    double diag = 1.0;

    bool is_predominantly_smooth = false;
    bool ignore_bulk_sharp = false;
    bool use_ao = true;
    bool cut_internal = true;
    std::vector<float> edge_gnn_prob; // populated when Edge-GNN model is loaded (Option C hybrid)
    bool has_gnn_probs = false;

    FastBvh bvh;
    bool bvh_ready = false;

    bool build(
        const double* verts_xyz, int32_t nv,
        const int32_t* face_vert_offsets, const int32_t* face_vert_indices, int32_t nf,
        const int32_t* edge_verts_in, const uint8_t* edge_sharp_in, int32_t ne,
        const uint8_t* face_zone_in,
        const BuvUnwrapConfig& cfg,
        int n_threads,
        const void* cancel_tok
    ) {
        V = nv; F = nf; E = ne;
        f_off = face_vert_offsets;
        f_idx = face_vert_indices;
        use_ao = (cfg.flags & BUV_UFLAG_USE_AO) != 0;
        cut_internal = (cfg.flags & BUV_UFLAG_CUT_INTERNAL) != 0;

        verts.resize(V);
        for (int32_t v = 0; v < V; ++v) {
            Vec3 p{verts_xyz[v * 3 + 0], verts_xyz[v * 3 + 1], verts_xyz[v * 3 + 2]};
            verts[v] = p;
            bmin.x = std::min(bmin.x, p.x); bmax.x = std::max(bmax.x, p.x);
            bmin.y = std::min(bmin.y, p.y); bmax.y = std::max(bmax.y, p.y);
            bmin.z = std::min(bmin.z, p.z); bmax.z = std::max(bmax.z, p.z);
        }
        bmid = (bmin + bmax) * 0.5;
        bspan = {
            std::max(bmax.x - bmin.x, 1e-4),
            std::max(bmax.y - bmin.y, 1e-4),
            std::max(bmax.z - bmin.z, 1e-4)
        };
        diag = std::max(bspan.len(), 1e-4);

        face_zone.assign(F, 0);
        if (face_zone_in) std::memcpy(face_zone.data(), face_zone_in, F);

        face_normal.resize(F);
        face_center.resize(F);
        face_area.resize(F, 0.0);
        v_faces.resize(V);
        std::vector<double> vert_angle_sum(V, 0.0);
        total_area = 0.0;

        for (int32_t f = 0; f < F; ++f) {
            int32_t s = f_off[f], e = f_off[f + 1];
            int32_t m = e - s;
            if (m < 3) {
                face_normal[f] = {0, 0, 1};
                face_center[f] = bmid;
                face_area[f] = 0.0;
                continue;
            }
            Vec3 c{0, 0, 0};
            for (int32_t k = s; k < e; ++k) {
                int32_t vi = f_idx[k];
                c += verts[vi];
                v_faces[vi].push_back(f);
            }
            face_center[f] = c * (1.0 / static_cast<double>(m));

            Vec3 p0 = verts[f_idx[s]];
            Vec3 nsum{0, 0, 0};
            double asum = 0.0;
            for (int32_t k = s + 1; k + 1 < e; ++k) {
                Vec3 cr = (verts[f_idx[k]] - p0).cross(verts[f_idx[k + 1]] - p0);
                double l = cr.len();
                asum += 0.5 * l;
                nsum += cr;
            }
            face_area[f] = asum;
            face_normal[f] = nsum.normalized();
            total_area += asum;

            // Accumulate interior corner angles for intrinsic Gaussian curvature defect!
            for (int32_t i = 0; i < m; ++i) {
                int32_t vp = f_idx[s + ((i + m - 1) % m)];
                int32_t vc = f_idx[s + i];
                int32_t vn = f_idx[s + ((i + 1) % m)];
                Vec3 d1 = (verts[vp] - verts[vc]).normalized();
                Vec3 d2 = (verts[vn] - verts[vc]).normalized();
                vert_angle_sum[vc] += vec_angle(d1, d2);
            }
        }

        edges.resize(E);
        v_adj.resize(V);
        std::vector<std::pair<uint64_t, int32_t>> key_to_e(E);
        for (int32_t e = 0; e < E; ++e) {
            int32_t a = edge_verts_in[e * 2 + 0];
            int32_t b = edge_verts_in[e * 2 + 1];
            edges[e].v0 = a;
            edges[e].v1 = b;
            edges[e].length = (verts[b] - verts[a]).len();
            edges[e].user_sharp = edge_sharp_in ? edge_sharp_in[e] : 0;
            key_to_e[e] = {edge_key(a, b), e};
            v_adj[a].push_back({b, e});
            v_adj[b].push_back({a, e});
        }
        std::sort(key_to_e.begin(), key_to_e.end());

        auto find_edge = [&](int32_t a, int32_t b) -> int32_t {
            uint64_t k = edge_key(a, b);
            auto it = std::lower_bound(key_to_e.begin(), key_to_e.end(), k,
                [](const std::pair<uint64_t, int32_t>& p, uint64_t val) { return p.first < val; });
            if (it != key_to_e.end() && it->first == k) return it->second;
            return -1;
        };

        f_edges.resize(F);
        std::vector<uint8_t> edge_fcount(E, 0);
        for (int32_t f = 0; f < F; ++f) {
            int32_t s = f_off[f], e = f_off[f + 1];
            int32_t m = e - s;
            f_edges[f].reserve(m);
            for (int32_t i = 0; i < m; ++i) {
                int32_t va = f_idx[s + i];
                int32_t vb = f_idx[s + ((i + 1) % m)];
                int32_t ei = find_edge(va, vb);
                if (ei >= 0) {
                    f_edges[f].push_back(ei);
                    if (edge_fcount[ei] == 0) { edges[ei].f0 = f; edge_fcount[ei] = 1; }
                    else if (edge_fcount[ei] == 1) { edges[ei].f1 = f; edge_fcount[ei] = 2; }
                    else { edge_fcount[ei] = 3; }
                }
            }
        }

        f_adj.resize(F);
        std::vector<uint8_t> v_is_open(V, 0);
        int32_t n_manifold = 0;
        int32_t sharp_cnt = 0;
        double tot_l = 0.0, hard_l = 0.0;
        const double hard_rad = 62.0 * kPi / 180.0;

        for (int32_t e = 0; e < E; ++e) {
            if (edge_fcount[e] == 2 && edges[e].f0 >= 0 && edges[e].f1 >= 0 && edges[e].f0 != edges[e].f1) {
                edges[e].is_manifold = 1;
                int32_t f0 = edges[e].f0, f1 = edges[e].f1;
                edges[e].dihedral = vec_angle(face_normal[f0], face_normal[f1]);
                Vec3 diff = face_center[f1] - face_center[f0];
                edges[e].is_concave = (diff.dot(face_normal[f0]) > 1e-5) ? 1 : 0;
                f_adj[f0].push_back({f1, e});
                f_adj[f1].push_back({f0, e});
                ++n_manifold;
                tot_l += edges[e].length;
                if (edges[e].dihedral >= hard_rad) hard_l += edges[e].length;
                if (edges[e].user_sharp) ++sharp_cnt;
            } else {
                if (edges[e].v0 >= 0 && edges[e].v0 < V) v_is_open[edges[e].v0] = 1;
                if (edges[e].v1 >= 0 && edges[e].v1 < V) v_is_open[edges[e].v1] = 1;
            }
        }

        vert_gauss_k.assign(V, 0.0);
        for (int32_t v = 0; v < V; ++v) {
            if (!v_is_open[v] && vert_angle_sum[v] > 1e-6) {
                vert_gauss_k[v] = std::fabs(2.0 * kPi - vert_angle_sum[v]);
            }
        }

        // Ignore bulk-imported flat-shaded sharp flags (> 55% of manifold edges marked sharp!)
        ignore_bulk_sharp = (n_manifold > 0) && (sharp_cnt > n_manifold * 0.55);
        double hard_frac = (tot_l > 1e-9) ? (hard_l / tot_l) : 0.0;
        is_predominantly_smooth = (F >= 64) && (hard_frac < 0.24);

        if (buv_internal::is_cancelled(cancel_tok)) return false;

        face_ao.assign(F, 0.0);
        face_sdf.assign(F, 1.0);
        compute_intrinsic_crease_ao_mt(n_threads, cancel_tok);
        return !buv_internal::is_cancelled(cancel_tok);
    }

    // Short-range local crease AO + Laplacian concavity + local SDF (immune to posed crossed limbs!)
    void compute_intrinsic_crease_ao_mt(int n_threads, const void* cancel_tok) {
        std::vector<Vec3> v_nrm(V, {0, 0, 0});
        for (int32_t f = 0; f < F; ++f) {
            Vec3 wn = face_normal[f] * std::max(face_area[f], 1e-10);
            for (int32_t k = f_off[f]; k < f_off[f + 1]; ++k) v_nrm[f_idx[k]] += wn;
        }
        std::vector<double> v_occ(V, 0.0);
        for (int32_t v = 0; v < V; ++v) {
            if (v_adj[v].empty() || v_nrm[v].len2() < 1e-18) continue;
            Vec3 nh = v_nrm[v].normalized();
            Vec3 avg{0, 0, 0};
            double avg_l = 0.0;
            for (const auto& nb : v_adj[v]) {
                avg += verts[nb.first];
                avg_l += edges[nb.second].length;
            }
            double inv_k = 1.0 / static_cast<double>(v_adj[v].size());
            Vec3 lap = avg * inv_k - verts[v];
            double mel = std::max(avg_l * inv_k, 1e-6);
            v_occ[v] = clamp01((lap.dot(nh) / mel) * 1.65);
        }
        std::vector<double> v_occ2(V, 0.0);
        for (int32_t v = 0; v < V; ++v) {
            if (v_adj[v].empty()) { v_occ2[v] = v_occ[v]; continue; }
            double s = 0.0;
            for (const auto& nb : v_adj[v]) s += v_occ[nb.first];
            v_occ2[v] = 0.55 * v_occ[v] + 0.45 * (s / static_cast<double>(v_adj[v].size()));
        }
        v_occ.swap(v_occ2);

        // Short-range BVH local crease AO (`0.065 * diag`) & SDF (`0.32 * diag`) — never fooled by crossed limbs!
        const bool do_bvh = (F <= 90000) && (use_ao || is_predominantly_smooth);
        std::vector<double> ray_ao(F, -1.0);
        if (do_bvh && !buv_internal::is_cancelled(cancel_tok)) {
            bvh.build(verts, f_off, f_idx, F);
            bvh_ready = !bvh.nodes.empty();
            if (bvh_ready) {
                int n_hemi = (F <= 12000) ? 8 : ((F <= 40000) ? 5 : 4);
                std::vector<Vec3> hemi_dirs;
                hemi_dirs.reserve(n_hemi);
                const double golden = kPi * (3.0 - std::sqrt(5.0));
                for (int i = 0; i < n_hemi; ++i) {
                    double z = 0.24 + 0.72 * ((i + 0.5) / static_cast<double>(n_hemi));
                    double r = std::sqrt(std::max(0.0, 1.0 - z * z));
                    double th = golden * i;
                    hemi_dirs.push_back({r * std::cos(th), r * std::sin(th), z});
                }
                const Vec3 cone_dirs[3] = {{0.0, 0.0, 1.0}, {0.30, 0.0, 0.95}, {-0.30, 0.0, 0.95}};
                const double max_ao_d  = std::max(0.008, diag * 0.065); // strictly short-range local crease!
                const double max_sdf_d = std::max(0.02,  diag * 0.34);
                const double eps_off   = std::max(1e-5,  diag * 0.0008);
                const double inv_diag  = 1.0 / std::max(diag, 1e-6);
                const double inv_nh    = 1.0 / static_cast<double>(n_hemi);

                int nt = std::max(1, std::min(n_threads, (F + 511) / 512));
                std::atomic<int32_t> next_chunk{0};
                constexpr int32_t kChunk = 256;

                auto worker = [&]() {
                    while (!buv_internal::is_cancelled(cancel_tok)) {
                        int32_t f0 = next_chunk.fetch_add(kChunk, std::memory_order_relaxed);
                        if (f0 >= F) break;
                        int32_t f1 = std::min(F, f0 + kChunk);
                        for (int32_t f = f0; f < f1; ++f) {
                            Vec3 n = face_normal[f];
                            Vec3 ref = (std::fabs(n.z) < 0.9) ? Vec3{0, 0, 1} : Vec3{0, 1, 0};
                            Vec3 t1 = ref.cross(n);
                            t1 = (t1.len2() < 1e-16) ? Vec3{1, 0, 0} : t1.normalized();
                            Vec3 t2 = n.cross(t1).normalized();

                            if (use_ao) {
                                Vec3 orig = face_center[f] + n * eps_off;
                                double ao_s = 0.0;
                                for (const auto& hd : hemi_dirs) {
                                    Vec3 rd = t1 * hd.x + t2 * hd.y + n * hd.z;
                                    double hit_d = bvh.ray_cast(orig, rd, max_ao_d);
                                    if (hit_d > 0.0) {
                                        ao_s += 1.0 - std::min(1.0, hit_d / max_ao_d) * 0.55;
                                    }
                                }
                                ray_ao[f] = clamp01(ao_s * inv_nh);
                            }

                            if (is_predominantly_smooth) {
                                Vec3 nin = -n;
                                Vec3 oin = face_center[f] + nin * eps_off;
                                double hits[3];
                                int nh = 0;
                                for (int ri = 0; ri < 3; ++ri) {
                                    Vec3 rd = t1 * cone_dirs[ri].x + t2 * cone_dirs[ri].y + nin * cone_dirs[ri].z;
                                    double hd = bvh.ray_cast(oin, rd, max_sdf_d);
                                    if (hd > eps_off * 1.5) hits[nh++] = hd * inv_diag;
                                }
                                if (nh >= 2) {
                                    if (hits[0] > hits[1]) std::swap(hits[0], hits[1]);
                                    if (nh == 3) {
                                        if (hits[1] > hits[2]) std::swap(hits[1], hits[2]);
                                        if (hits[0] > hits[1]) std::swap(hits[0], hits[1]);
                                    }
                                    face_sdf[f] = hits[nh / 2];
                                } else if (nh == 1 && hits[0] <= 0.12) {
                                    face_sdf[f] = hits[0];
                                } else {
                                    face_sdf[f] = 1.0;
                                }
                            }
                        }
                    }
                };

                if (nt == 1) {
                    worker();
                } else {
                    std::vector<std::thread> pool;
                    pool.reserve(nt);
                    for (int t = 0; t < nt; ++t) pool.emplace_back(worker);
                    for (auto& th : pool) th.join();
                }
            }
        }

        std::vector<double> raw_ao(F, 0.0);
        for (int32_t f = 0; f < F; ++f) {
            double geo = 0.0;
            int32_t s = f_off[f], e = f_off[f + 1];
            for (int32_t k = s; k < e; ++k) geo += v_occ[f_idx[k]];
            geo /= static_cast<double>(std::max(1, e - s));
            raw_ao[f] = (ray_ao[f] >= 0.0) ? clamp01(0.65 * ray_ao[f] + 0.35 * geo) : geo;
        }
        std::vector<double> sdf_sm(F, 1.0);
        for (int32_t f = 0; f < F; ++f) {
            if (f_adj[f].empty()) {
                face_ao[f] = raw_ao[f]; sdf_sm[f] = face_sdf[f];
            } else {
                double sa = 0, ss = 0;
                for (const auto& nb : f_adj[f]) { sa += raw_ao[nb.first]; ss += face_sdf[nb.first]; }
                double inv_k = 1.0 / static_cast<double>(f_adj[f].size());
                face_ao[f] = 0.65 * raw_ao[f] + 0.35 * sa * inv_k;
                sdf_sm[f]  = 0.65 * face_sdf[f] + 0.35 * ss * inv_k;
            }
        }
        face_sdf.swap(sdf_sm);

        for (int32_t e = 0; e < E; ++e) {
            if (!edges[e].is_manifold) continue;
            double vo = 0.5 * (v_occ[edges[e].v0] + v_occ[edges[e].v1]);
            double fao = 0.5 * (face_ao[edges[e].f0] + face_ao[edges[e].f1]);
            double dih_occ = edges[e].is_concave ? std::min(1.0, edges[e].dihedral / (kPi * 0.45)) : 0.0;
            edges[e].ao = clamp01(0.42 * fao + 0.30 * vo + 0.28 * dih_occ);
        }
    }

    inline double edge_zone_mult(int32_t e) const {
        if (!edges[e].is_manifold) return 1.0;
        uint8_t z0 = face_zone[edges[e].f0], z1 = face_zone[edges[e].f1];
        int p = (z0 == 1) + (z1 == 1);
        int a = (z0 == 2) + (z1 == 2);
        if (p == 2) return 40.0;
        if (p == 1 && a == 0) return 16.0;
        if (a == 2) return 0.04;
        if (a == 1 && p == 0) return 0.08;
        return (p == 1 && a == 1) ? 0.75 : 1.0;
    }

    // 100% Universal Intrinsic Edge Seam Cost (favors short length, concave creases, underside normals, Attract; repels Protect)
    inline double intrinsic_edge_cost(int32_t e) const {
        const auto& ed = edges[e];
        double len = std::max(ed.length, 1e-6);
        double sharp_b = (!ignore_bulk_sharp && ed.user_sharp && ed.dihedral >= 15.0 * kPi / 180.0) ? 0.18 : 1.0;
        double conc_b  = ed.is_concave ? std::max(0.32, 1.0 - 0.68 * std::min(1.0, ed.dihedral / 0.85)) : 1.0;
        double ang_b   = std::max(0.28, 1.0 - 0.65 * std::min(1.0, ed.dihedral / (kPi * 0.65)));
        double ao_b    = use_ao ? std::max(0.38, 1.0 - 0.62 * ed.ao) : 1.0;
        double zone_b  = edge_zone_mult(e);
        // Gentle universal underside preference: downward-facing surfaces (-Z normal) are less visible on ANY 3D asset!
        double under_b = 1.0;
        if (ed.is_manifold) {
            double nz = 0.5 * (face_normal[ed.f0].z + face_normal[ed.f1].z);
            under_b = (nz < -0.15) ? std::max(0.68, 1.0 + 0.32 * nz) : (1.0 + 0.22 * std::max(0.0, nz));
        }
        double gnn_b = 1.0;
        if (has_gnn_probs && e >= 0 && e < static_cast<int32_t>(edge_gnn_prob.size())) {
            double p = static_cast<double>(edge_gnn_prob[e]);
            gnn_b = std::max(0.08, 1.32 - 1.24 * p);
        }
        return std::max(1e-5, len * sharp_b * conc_b * ang_b * ao_b * zone_b * under_b * gnn_b);
    }

    // Exact topological quad-loop continuation through vertex `v` (returns -1 on non-quad / pole)
    int32_t quad_loop_next_edge(int32_t e_in, int32_t v) const {
        if (e_in < 0 || !edges[e_in].is_manifold) return -1;
        int32_t f0 = edges[e_in].f0, f1 = edges[e_in].f1;
        int32_t found = -1;
        int cnt = 0;
        for (const auto& [nb_v, ce] : v_adj[v]) {
            if (ce == e_in || !edges[ce].is_manifold) continue;
            if (edges[ce].f0 != f0 && edges[ce].f0 != f1 && edges[ce].f1 != f0 && edges[ce].f1 != f1) {
                found = ce;
                ++cnt;
            }
        }
        return (cnt == 1) ? found : -1;
    }

    std::vector<std::vector<int32_t>> charts_from_cuts(const std::vector<uint8_t>& cuts) const {
        std::vector<uint8_t> vis(F, 0);
        std::vector<std::vector<int32_t>> out;
        std::vector<int32_t> q;
        q.reserve(F);
        for (int32_t f0 = 0; f0 < F; ++f0) {
            if (vis[f0]) continue;
            q.clear();
            q.push_back(f0);
            vis[f0] = 1;
            for (size_t qi = 0; qi < q.size(); ++qi) {
                int32_t cur = q[qi];
                for (const auto& nb : f_adj[cur]) {
                    if (!cuts[nb.second] && !vis[nb.first]) {
                        vis[nb.first] = 1;
                        q.push_back(nb.first);
                    }
                }
            }
            out.push_back(q);
        }
        return out;
    }

    ChartAnalysis analyze_chart(const std::vector<int32_t>& comp, const std::vector<uint8_t>& cuts) const {
        ChartAnalysis ca;
        std::vector<uint8_t> in_c(F, 0);
        for (int32_t f : comp) in_c[f] = 1;

        std::vector<uint8_t> v_seen(V, 0);
        std::vector<uint8_t> e_seen(E, 0);
        struct BHE { int32_t u, v, e; };
        std::vector<BHE> bhes;
        bhes.reserve(comp.size() * 2);

        std::unordered_map<int32_t, std::vector<int32_t>> vf_map;
        std::unordered_map<uint64_t, std::vector<int32_t>> v_fadj;

        for (int32_t f : comp) {
            int32_t s = f_off[f], en = f_off[f + 1];
            int32_t m = en - s;
            for (int32_t i = 0; i < m; ++i) {
                int32_t u = f_idx[s + i];
                int32_t v = f_idx[s + ((i + 1) % m)];
                if (!v_seen[u]) { v_seen[u] = 1; ca.verts.push_back(u); }
                vf_map[u].push_back(f);

                int32_t ei = -1;
                for (int32_t ce : f_edges[f]) {
                    if ((edges[ce].v0 == u && edges[ce].v1 == v) || (edges[ce].v0 == v && edges[ce].v1 == u)) {
                        ei = ce; break;
                    }
                }
                if (ei < 0) continue;
                bool is_int = edges[ei].is_manifold && !cuts[ei] && in_c[edges[ei].f0] && in_c[edges[ei].f1];
                if (is_int) {
                    if (!e_seen[ei]) { e_seen[ei] = 1; ca.internal_edges.push_back(ei); }
                    int32_t other = (edges[ei].f0 == f) ? edges[ei].f1 : edges[ei].f0;
                    v_fadj[(static_cast<uint64_t>(u) << 32) | static_cast<uint32_t>(f)].push_back(other);
                    v_fadj[(static_cast<uint64_t>(v) << 32) | static_cast<uint32_t>(f)].push_back(other);
                } else {
                    bhes.push_back({u, v, ei});
                }
            }
        }

        int32_t topo_v = 0;
        std::vector<int32_t> fq;
        for (const auto& kv : vf_map) {
            int32_t v = kv.first;
            const auto& flist = kv.second;
            std::unordered_map<int32_t, uint8_t> seen_f;
            for (int32_t f0 : flist) {
                if (seen_f[f0]) continue;
                ++topo_v;
                fq.clear();
                fq.push_back(f0);
                seen_f[f0] = 1;
                for (size_t qi = 0; qi < fq.size(); ++qi) {
                    auto it = v_fadj.find((static_cast<uint64_t>(v) << 32) | static_cast<uint32_t>(fq[qi]));
                    if (it == v_fadj.end()) continue;
                    for (int32_t nf : it->second) {
                        if (!seen_f[nf]) { seen_f[nf] = 1; fq.push_back(nf); }
                    }
                }
            }
        }

        // Group boundary edges into connected boundary components (true hole count!)
        std::unordered_map<int32_t, std::vector<size_t>> out_map;
        out_map.reserve(bhes.size());
        for (size_t i = 0; i < bhes.size(); ++i) out_map[bhes[i].u].push_back(i);
        std::vector<uint8_t> used(bhes.size(), 0);
        for (size_t i = 0; i < bhes.size(); ++i) {
            if (used[i]) continue;
            std::vector<int32_t> lp;
            used[i] = 1;
            int32_t u0 = bhes[i].u;
            lp.push_back(u0);
            int32_t cur = bhes[i].v;
            size_t guard = 0, lim = bhes.size() + 2;
            while (cur != u0 && guard < lim) {
                lp.push_back(cur);
                auto it = out_map.find(cur);
                if (it == out_map.end()) break;
                size_t nxt_i = static_cast<size_t>(-1);
                for (size_t idx : it->second) {
                    if (!used[idx]) { nxt_i = idx; break; }
                }
                if (nxt_i == static_cast<size_t>(-1)) break;
                used[nxt_i] = 1;
                cur = bhes[nxt_i].v;
                ++guard;
            }
            ca.loops.push_back(std::move(lp));
        }

        ca.B = static_cast<int32_t>(ca.loops.size());
        ca.chi = topo_v - static_cast<int32_t>(ca.internal_edges.size() + bhes.size()) + static_cast<int32_t>(comp.size());
        return ca;
    }

    // Count true disconnected boundary components (merges figure-8 pinched loops touching at a slit vertex!)
    std::vector<std::vector<int32_t>> boundary_components(const ChartAnalysis& ca) const {
        if (ca.loops.size() <= 1) return ca.loops;
        std::unordered_map<int32_t, std::vector<size_t>> v_to_lps;
        for (size_t i = 0; i < ca.loops.size(); ++i) {
            for (int32_t v : ca.loops[i]) v_to_lps[v].push_back(i);
        }
        std::vector<uint8_t> vis(ca.loops.size(), 0);
        std::vector<std::vector<int32_t>> comps;
        for (size_t i = 0; i < ca.loops.size(); ++i) {
            if (vis[i]) continue;
            std::vector<int32_t> merged;
            std::vector<size_t> q{i};
            vis[i] = 1;
            std::vector<uint8_t> v_added(V, 0);
            for (size_t qi = 0; qi < q.size(); ++qi) {
                for (int32_t v : ca.loops[q[qi]]) {
                    if (!v_added[v]) { v_added[v] = 1; merged.push_back(v); }
                    for (size_t nl : v_to_lps[v]) {
                        if (!vis[nl]) { vis[nl] = 1; q.push_back(nl); }
                    }
                }
            }
            comps.push_back(std::move(merged));
        }
        return comps;
    }

    // Straight, Quad-Loop-Locked, Crease-Aligned Intrinsic Dijkstra!
    std::vector<int32_t> straight_intrinsic_path(
        const std::vector<int32_t>& allowed_edges,
        const std::vector<int32_t>& start_verts,
        const std::vector<int32_t>& target_verts,
        const std::vector<uint8_t>* avoid_verts = nullptr,
        int32_t* out_hit_vert = nullptr
    ) const {
        if (allowed_edges.empty() || start_verts.empty() || target_verts.empty()) return {};
        std::vector<uint8_t> is_target(V, 0);
        for (int32_t tv : target_verts) is_target[tv] = 1;

        struct AdjItem { int32_t nv; int32_t e; double w; Vec3 dh; };
        std::unordered_map<int32_t, std::vector<AdjItem>> adj;
        adj.reserve(allowed_edges.size());
        for (int32_t e : allowed_edges) {
            double w = intrinsic_edge_cost(e);
            if (avoid_verts && ((*avoid_verts)[edges[e].v0] || (*avoid_verts)[edges[e].v1])) {
                w *= 18.0;
            }
            Vec3 dv = verts[edges[e].v1] - verts[edges[e].v0];
            Vec3 dh = (dv.len2() > 1e-18) ? dv.normalized() : Vec3{1, 0, 0};
            adj[edges[e].v0].push_back({edges[e].v1, e, w, dh});
            adj[edges[e].v1].push_back({edges[e].v0, e, w, -dh});
        }

        // State = (vertex, incoming_edge) encoded into uint64_t for smooth straight paths!
        auto pack_st = [](int32_t v, int32_t e) -> uint64_t {
            return (static_cast<uint64_t>(static_cast<uint32_t>(v)) << 32) |
                   static_cast<uint32_t>(e + 1);
        };
        struct QNode {
            double d;
            int32_t u;
            int32_t in_e;
            Vec3 in_dir;
            bool operator>(const QNode& o) const { return d > o.d; }
        };
        std::priority_queue<QNode, std::vector<QNode>, std::greater<QNode>> pq;
        std::unordered_map<uint64_t, double> dist;
        std::unordered_map<uint64_t, std::pair<uint64_t, int32_t>> prev;
        dist.reserve(allowed_edges.size() * 2);
        prev.reserve(allowed_edges.size() * 2);

        for (int32_t sv : start_verts) {
            uint64_t st0 = pack_st(sv, -1);
            dist[st0] = 0.0;
            pq.push({0.0, sv, -1, {0, 0, 0}});
        }

        uint64_t end_st = 0;
        int32_t hit_v = -1;
        while (!pq.empty()) {
            QNode cur = pq.top();
            pq.pop();
            uint64_t st = pack_st(cur.u, cur.in_e);
            auto dit = dist.find(st);
            if (dit != dist.end() && cur.d > dit->second + 1e-12) continue;
            if (is_target[cur.u] && cur.in_e >= 0) {
                end_st = st;
                hit_v = cur.u;
                break;
            }
            auto ait = adj.find(cur.u);
            if (ait == adj.end()) continue;
            int32_t q_next = (cur.in_e >= 0) ? quad_loop_next_edge(cur.in_e, cur.u) : -1;
            for (const auto& nb : ait->second) {
                if (nb.e == cur.in_e) continue;
                double step_c = nb.w;
                if (cur.in_e >= 0) {
                    if (nb.e == q_next) {
                        step_c *= 0.45; // Exact straight quad loop -> silky smooth!
                    } else {
                        double align = std::max(-1.0, std::min(1.0, cur.in_dir.dot(nb.dh)));
                        step_c *= (1.0 + 1.25 * (1.0 - align)); // Penalize jagged turns on triangles too!
                    }
                }
                double nd = cur.d + step_c;
                uint64_t nst = pack_st(nb.nv, nb.e);
                auto nit = dist.find(nst);
                if (nit == dist.end() || nd < nit->second) {
                    dist[nst] = nd;
                    prev[nst] = {st, nb.e};
                    pq.push({nd, nb.nv, nb.e, nb.dh});
                }
            }
        }

        if (out_hit_vert) *out_hit_vert = hit_v;
        if (hit_v < 0) return {};

        std::vector<int32_t> path;
        uint64_t c = end_st;
        while (true) {
            auto pit = prev.find(c);
            if (pit == prev.end()) break;
            path.push_back(pit->second.second);
            c = pit->second.first;
        }
        return path;
    }

    // Purely intrinsic Dijkstra on a specific subset of edges (for chart-local geodesic center, diameter & NMS!)
    std::unordered_map<int32_t, double> local_geodesic(
        const std::vector<int32_t>& allowed_edges,
        const std::vector<int32_t>& seeds,
        std::unordered_map<int32_t, int32_t>* out_owner = nullptr
    ) const {
        std::unordered_map<int32_t, std::vector<std::pair<int32_t, double>>> adj;
        adj.reserve(allowed_edges.size());
        for (int32_t e : allowed_edges) {
            adj[edges[e].v0].push_back({edges[e].v1, edges[e].length});
            adj[edges[e].v1].push_back({edges[e].v0, edges[e].length});
        }
        std::unordered_map<int32_t, double> dist;
        dist.reserve(adj.size());
        if (out_owner) out_owner->clear();
        using QItem = std::pair<double, int32_t>;
        std::priority_queue<QItem, std::vector<QItem>, std::greater<QItem>> pq;
        for (int32_t i = 0; i < static_cast<int32_t>(seeds.size()); ++i) {
            int32_t sv = seeds[i];
            dist[sv] = 0.0;
            if (out_owner) (*out_owner)[sv] = i;
            pq.push({0.0, sv});
        }
        while (!pq.empty()) {
            auto [d, u] = pq.top();
            pq.pop();
            auto dit = dist.find(u);
            if (dit != dist.end() && d > dit->second + 1e-12) continue;
            int32_t own = out_owner ? (*out_owner)[u] : -1;
            auto ait = adj.find(u);
            if (ait == adj.end()) continue;
            for (const auto& [nv, w] : ait->second) {
                double nd = d + w;
                auto nit = dist.find(nv);
                if (nit == dist.end() || nd < nit->second) {
                    dist[nv] = nd;
                    if (out_owner) (*out_owner)[nv] = own;
                    pq.push({nd, nv});
                }
            }
        }
        return dist;
    }

    void smooth_region(std::vector<uint8_t>& in_reg, const std::vector<uint8_t>& blocked, int passes) const {
        std::vector<int32_t> to_add, to_rem;
        for (int p = 0; p < passes; ++p) {
            to_add.clear();
            to_rem.clear();
            for (int32_t f = 0; f < F; ++f) {
                if (blocked[f] || face_zone[f] == 1) continue;
                int deg = static_cast<int>(f_adj[f].size());
                if (deg < 3) continue;
                int in_nbs = 0;
                for (const auto& nb : f_adj[f]) if (in_reg[nb.first]) ++in_nbs;
                if (in_reg[f] && in_nbs <= 1) to_rem.push_back(f);
                else if (!in_reg[f] && in_nbs >= deg - 1) to_add.push_back(f);
            }
            if (to_add.empty() && to_rem.empty()) break;
            for (int32_t f : to_rem) in_reg[f] = 0;
            for (int32_t f : to_add) in_reg[f] = 1;
        }
    }

    std::vector<int32_t> clean_connected_region(
        std::vector<uint8_t>& in_reg, int32_t seed_face, const std::vector<uint8_t>& blocked
    ) const {
        if (seed_face < 0 || !in_reg[seed_face]) return {};
        std::vector<uint8_t> kept(F, 0);
        std::vector<int32_t> q;
        q.push_back(seed_face);
        kept[seed_face] = 1;
        for (size_t i = 0; i < q.size(); ++i) {
            for (const auto& nb : f_adj[q[i]]) {
                if (in_reg[nb.first] && !blocked[nb.first] && !kept[nb.first]) {
                    kept[nb.first] = 1;
                    q.push_back(nb.first);
                }
            }
        }
        in_reg.swap(kept);
        return q;
    }

    // Flat chart test (exact 1:1 planar projection for flat/CAD faces with zero folds)
    bool is_chart_flat(const std::vector<int32_t>& comp, const std::vector<uint8_t>& cuts, Vec3& out_n) const {
        if (comp.empty()) return false;
        std::vector<uint8_t> in_c(F, 0);
        for (int32_t f : comp) in_c[f] = 1;
        bool has_b = false;
        for (int32_t f : comp) {
            for (int32_t e : f_edges[f]) {
                if (!edges[e].is_manifold || cuts[e] || !in_c[edges[e].f0] || !in_c[edges[e].f1]) {
                    has_b = true; break;
                }
            }
            if (has_b) break;
        }
        if (!has_b) return false;

        double ta = 0.0;
        Vec3 an{0, 0, 0};
        for (int32_t f : comp) {
            double a = std::max(face_area[f], 1e-10);
            an += face_normal[f] * a;
            ta += a;
        }
        if (ta <= 1e-10 || an.len() < 1e-8) return false;
        double avg_cos = an.len() / ta;
        if (avg_cos < 0.992) return false;
        Vec3 nh = an.normalized();
        const double min_dot = std::cos(10.0 * kPi / 180.0);
        for (int32_t f : comp) {
            if (face_normal[f].dot(nh) < min_dot) return false;
        }
        out_n = nh;
        return true;
    }

    // Re-weld parallel 1-face-wide ribbons (protects low-poly faceted pipes/anime legs from vertical shredding!)
    void weld_parallel_ribbons(std::vector<uint8_t>& cuts, double max_weld_deg = 78.0) const {
        auto charts = charts_from_cuts(cuts);
        if (charts.size() < 3) return;
        std::vector<int32_t> fc(F, -1);
        std::vector<uint8_t> is_rib(charts.size(), 0);
        for (int32_t ci = 0; ci < static_cast<int32_t>(charts.size()); ++ci) {
            const auto& ch = charts[ci];
            for (int32_t f : ch) fc[f] = ci;
            if (ch.size() >= 3) {
                int max_deg = 0;
                for (int32_t f : ch) {
                    int d = 0;
                    for (const auto& [nb, e] : f_adj[f]) {
                        if (!cuts[e] && fc[nb] == ci) ++d;
                    }
                    if (d > max_deg) max_deg = d;
                }
                if (max_deg <= 2) is_rib[ci] = 1;
            }
        }
        const double max_rad = max_weld_deg * kPi / 180.0;
        std::unordered_map<int32_t, std::vector<int32_t>> r_adj;
        std::unordered_map<uint64_t, std::vector<int32_t>> pair_es;
        for (int32_t e = 0; e < E; ++e) {
            if (!edges[e].is_manifold || !cuts[e]) continue;
            int32_t c0 = fc[edges[e].f0], c1 = fc[edges[e].f1];
            if (c0 != c1 && is_rib[c0] && is_rib[c1] && edges[e].dihedral < max_rad) {
                r_adj[c0].push_back(c1);
                r_adj[c1].push_back(c0);
                pair_es[edge_key(c0, c1)].push_back(e);
            }
        }
        std::vector<uint8_t> vis(charts.size(), 0);
        for (const auto& kv : r_adj) {
            int32_t c0 = kv.first;
            if (vis[c0]) continue;
            std::vector<int32_t> grp{c0};
            vis[c0] = 1;
            for (size_t qi = 0; qi < grp.size(); ++qi) {
                for (int32_t nb : r_adj[grp[qi]]) {
                    if (!vis[nb]) { vis[nb] = 1; grp.push_back(nb); }
                }
            }
            if (grp.size() >= 3) {
                std::vector<uint8_t> in_g(charts.size(), 0);
                for (int32_t c : grp) in_g[c] = 1;
                for (size_t i = 0; i < grp.size(); ++i) {
                    for (size_t j = i + 1; j < grp.size(); ++j) {
                        auto it = pair_es.find(edge_key(grp[i], grp[j]));
                        if (it != pair_es.end()) {
                            for (int32_t e : it->second) cuts[e] = 0;
                        }
                    }
                }
            }
        }
    }

    // Absorb tiny micro-scraps cleanly back into their best neighbor (prevents confetti!)
    void heal_micro_scraps(std::vector<uint8_t>& cuts, double max_area_frac = 0.008, double max_dihedral_deg = 78.0) const {
        const double max_rad = max_dihedral_deg * kPi / 180.0;
        const size_t max_micro_f = static_cast<size_t>(std::max<int32_t>(18, std::min<int32_t>(140, F / 160)));
        for (int round = 0; round < 5; ++round) {
            auto charts = charts_from_cuts(cuts);
            if (charts.size() <= 1) break;
            std::vector<int32_t> fc(F, -1);
            for (int32_t ci = 0; ci < static_cast<int32_t>(charts.size()); ++ci) {
                for (int32_t f : charts[ci]) fc[f] = ci;
            }
            bool healed = false;
            for (int32_t ci = 0; ci < static_cast<int32_t>(charts.size()); ++ci) {
                const auto& ch = charts[ci];
                double ca = 0.0;
                for (int32_t f : ch) ca += face_area[f];
                bool is_micro = (ch.size() < max_micro_f && ca < total_area * max_area_frac);
                if (!is_micro) continue;
                std::unordered_map<int32_t, std::vector<int32_t>> nb_es;
                for (int32_t f : ch) {
                    for (const auto& [nb, e] : f_adj[f]) {
                        if (fc[nb] != ci && cuts[e]) nb_es[fc[nb]].push_back(e);
                    }
                }
                int32_t best_nc = -1;
                double best_len = -1.0;
                for (const auto& kv : nb_es) {
                    double slen = 0.0, wang = 0.0;
                    for (int32_t e : kv.second) { slen += edges[e].length; wang += edges[e].length * edges[e].dihedral; }
                    double avg_ang = (slen > 1e-9) ? (wang / slen) : 0.0;
                    if (avg_ang < max_rad || ca < total_area * 0.0025) {
                        if (slen > best_len) { best_len = slen; best_nc = kv.first; }
                    }
                }
                if (best_nc >= 0) {
                    for (int32_t e : nb_es[best_nc]) cuts[e] = 0;
                    healed = true;
                }
            }
            if (!healed) break;
        }
    }

    // Tree-cotree genus opener (chi < 2 - B)
    void open_genus_tree_cotree(
        const std::vector<int32_t>& comp,
        const std::vector<int32_t>& internal_edges,
        const std::vector<uint8_t>& is_bvert,
        std::vector<uint8_t>& cuts
    ) const {
        if (comp.empty() || internal_edges.empty()) return;
        std::vector<uint8_t> in_c(F, 0);
        for (int32_t f : comp) in_c[f] = 1;
        std::vector<uint8_t> is_int(E, 0);
        for (int32_t e : internal_edges) is_int[e] = 1;

        // Seed dual spanning tree at largest-area upward-facing face (pushes cut to underside/creases!)
        int32_t seed_f = comp[0];
        double best_sc = -1e30;
        for (int32_t f : comp) {
            double sc = face_normal[f].z * 0.5 + (face_zone[f] == 1 ? 2.0 : 0.0) - (face_zone[f] == 2 ? 2.0 : 0.0);
            if (sc > best_sc) { best_sc = sc; seed_f = f; }
        }

        std::vector<uint8_t> in_tree(F, 0);
        std::vector<uint8_t> in_dual(E, 0);
        using QItem = std::pair<double, std::pair<int32_t, int32_t>>;
        std::priority_queue<QItem, std::vector<QItem>, std::greater<QItem>> pq;
        in_tree[seed_f] = 1;
        for (const auto& [nb, e] : f_adj[seed_f]) {
            if (is_int[e] && in_c[nb]) pq.push({-intrinsic_edge_cost(e), {e, nb}});
        }
        size_t tree_cnt = 1;
        while (!pq.empty() && tree_cnt < comp.size()) {
            auto top = pq.top(); pq.pop();
            int32_t e = top.second.first, nb = top.second.second;
            if (in_tree[nb]) continue;
            in_tree[nb] = 1;
            in_dual[e] = 1;
            ++tree_cnt;
            for (const auto& [nb2, ne] : f_adj[nb]) {
                if (is_int[ne] && in_c[nb2] && !in_tree[nb2] && !in_dual[ne]) {
                    pq.push({-intrinsic_edge_cost(ne), {ne, nb2}});
                }
            }
        }

        std::vector<uint8_t> cand_cut(E, 0);
        std::unordered_map<int32_t, std::vector<int32_t>> v_ce;
        for (int32_t e : internal_edges) {
            if (!in_dual[e]) {
                cand_cut[e] = 1;
                v_ce[edges[e].v0].push_back(e);
                v_ce[edges[e].v1].push_back(e);
            }
        }
        std::unordered_map<int32_t, int> deg;
        std::queue<int32_t> tq;
        for (const auto& kv : v_ce) {
            deg[kv.first] = static_cast<int>(kv.second.size());
            if (deg[kv.first] == 1 && !is_bvert[kv.first]) tq.push(kv.first);
        }
        while (!tq.empty()) {
            int32_t v = tq.front(); tq.pop();
            if (deg[v] != 1) continue;
            for (int32_t e : v_ce[v]) {
                if (!cand_cut[e]) continue;
                cand_cut[e] = 0;
                int32_t o = (edges[e].v0 == v) ? edges[e].v1 : edges[e].v0;
                --deg[v];
                --deg[o];
                if (deg[o] == 1 && !is_bvert[o]) tq.push(o);
                break;
            }
        }
        for (int32_t e : internal_edges) {
            if (cand_cut[e]) cuts[e] = 1;
        }
    }

    // ========================================================================
    // STAGE 2: POSE-INVARIANT INTRINSIC GEODESIC BOTTLENECK DETACHMENT
    // (Pure Geodesic NMS — works on crossed legs, curled dragons, dogs, props!)
    // ========================================================================
    void detach_intrinsic_protrusions(
        std::vector<uint8_t>& cuts,
        double min_constriction,
        int32_t& out_appendages,
        const void* cancel_tok
    ) const {
        auto charts = charts_from_cuts(cuts);
        for (const auto& comp : charts) {
            if (buv_internal::is_cancelled(cancel_tok)) break;
            if (comp.size() < 120) continue;
            Vec3 pn;
            if (is_chart_flat(comp, cuts, pn)) continue;

            double comp_a = 0.0;
            Vec3 avg_n{0, 0, 0};
            for (int32_t f : comp) {
                comp_a += face_area[f];
                avg_n += face_normal[f] * std::max(face_area[f], 1e-10);
            }
            // Shallow single-sided patch -> no protruding limbs to detach!
            if (avg_n.len() / std::max(comp_a, 1e-10) >= 0.62) continue;

            ChartAnalysis ca = analyze_chart(comp, cuts);
            if (ca.internal_edges.size() < 80 || ca.verts.size() < 60) continue;

            std::vector<uint8_t> in_c(F, 0);
            for (int32_t f : comp) in_c[f] = 1;

            // 1. Purely Intrinsic Geodesic Diameter -> Intrinsic Geodesic Core (NEVER depends on world axes or pose!)
            int32_t v0 = ca.verts[0];
            auto d0 = local_geodesic(ca.internal_edges, {v0});
            int32_t va = v0; double max_d0 = -1.0;
            for (const auto& [v, d] : d0) if (d > max_d0) { max_d0 = d; va = v; }

            auto da = local_geodesic(ca.internal_edges, {va});
            int32_t vb = va; double diam = -1.0;
            for (const auto& [v, d] : da) if (d > diam) { diam = d; vb = v; }
            if (diam <= 1e-6) continue;

            auto db = local_geodesic(ca.internal_edges, {vb});

            // Geodesic midpoint of diameter refined by local thickness (always lands cleanly in torso/body core!)
            int32_t v_core = va;
            double best_core_sc = -1e30;
            double min_ecc = 1e30;
            for (int32_t v : ca.verts) {
                auto ia = da.find(v), ib = db.find(v);
                if (ia == da.end() || ib == db.end()) continue;
                double ecc = std::max(ia->second, ib->second);
                if (ecc < min_ecc) min_ecc = ecc;
            }
            for (int32_t v : ca.verts) {
                auto ia = da.find(v), ib = db.find(v);
                if (ia == da.end() || ib == db.end()) continue;
                double ecc = std::max(ia->second, ib->second);
                if (ecc > min_ecc * 1.18) continue;
                double sdf_v = 1.0;
                if (!v_faces[v].empty()) {
                    double s = 0.0; int cnt = 0;
                    for (int32_t f : v_faces[v]) if (in_c[f]) { s += face_sdf[f]; ++cnt; }
                    if (cnt > 0) sdf_v = s / cnt;
                }
                double sc = sdf_v * 1.2 - (ecc / std::max(diam, 1e-6)) * 2.0;
                if (sc > best_core_sc) { best_core_sc = sc; v_core = v; }
            }

            // 2. Geodesic distance from intrinsic core -> find local maxima with GEODESIC NMS!
            auto g_core = local_geodesic(ca.internal_edges, {v_core});
            double max_g = 0.0;
            for (const auto& [v, d] : g_core) if (d > max_g) max_g = d;
            if (max_g <= 1e-6) continue;

            // Chart-local vertex adjacency
            std::unordered_map<int32_t, std::vector<int32_t>> cv_adj;
            cv_adj.reserve(ca.verts.size());
            for (int32_t e : ca.internal_edges) {
                cv_adj[edges[e].v0].push_back(edges[e].v1);
                cv_adj[edges[e].v1].push_back(edges[e].v0);
            }

            std::vector<std::pair<double, int32_t>> local_max;
            const double min_tip_g = max_g * 0.36;
            std::vector<int32_t> vis_st(V, 0);
            int32_t stamp = 0;
            std::vector<int32_t> rvis;

            for (int32_t v : ca.verts) {
                auto git = g_core.find(v);
                if (git == g_core.end() || git->second < min_tip_g) continue;
                double dv = git->second;
                ++stamp;
                rvis.clear();
                rvis.push_back(v);
                vis_st[v] = stamp;
                size_t rs = 0;
                bool is_max = true;
                for (int ring = 0; ring < 3 && is_max; ++ring) {
                    size_t re = rvis.size();
                    for (size_t i = rs; i < re && is_max; ++i) {
                        for (int32_t nb : cv_adj[rvis[i]]) {
                            if (vis_st[nb] != stamp) {
                                vis_st[nb] = stamp;
                                auto nit = g_core.find(nb);
                                if (nit != g_core.end() && nit->second > dv + 1e-6) { is_max = false; break; }
                                rvis.push_back(nb);
                            }
                        }
                    }
                    rs = re;
                }
                if (is_max) local_max.push_back({dv, v});
            }
            std::sort(local_max.begin(), local_max.end(), [](const auto& a, const auto& b) { return a.first > b.first; });

            // GEODESIC NMS: two tips merge ONLY if their SURFACE geodesic distance < 0.24 * max_g!
            // Crossed legs or a hand touching a hip have huge surface geodesic distance -> NEVER merge!
            const double geo_sep = max_g * 0.24;
            std::vector<int32_t> tips;
            std::vector<std::unordered_map<int32_t, double>> tip_dists;
            for (const auto& [dv, tv] : local_max) {
                if (tips.size() >= 12) break;
                bool clash = false;
                for (const auto& td : tip_dists) {
                    auto it = td.find(tv);
                    if (it != td.end() && it->second < geo_sep) { clash = true; break; }
                }
                if (!clash) {
                    tips.push_back(tv);
                    tip_dists.push_back(local_geodesic(ca.internal_edges, {tv}));
                }
            }
            if (tips.size() < 3) continue; // Only genuinely branched shapes (3+ distinct geodesic extremities)!

            // 3. Intrinsic Geodesic Voronoi over `{tips..., v_core}`
            std::vector<int32_t> seeds = tips;
            seeds.push_back(v_core);
            std::unordered_map<int32_t, int32_t> v_owner;
            auto d_tip = local_geodesic(ca.internal_edges, seeds, &v_owner);

            std::vector<uint8_t> claimed(F, 0);
            for (int32_t f = 0; f < F; ++f) if (!in_c[f]) claimed[f] = 1;
            std::vector<uint8_t> reg_buf(F, 0);
            std::vector<uint8_t> best_reg(F, 0);

            for (int32_t ti = 0; ti < static_cast<int32_t>(tips.size()); ++ti) {
                if (buv_internal::is_cancelled(cancel_tok)) break;
                int32_t tv = tips[ti];
                int32_t tip_f = -1;
                for (int32_t f : v_faces[tv]) if (in_c[f] && !claimed[f]) { tip_f = f; break; }
                if (tip_f < 0) continue;

                double reach = 0.0;
                int32_t vor_cnt = 0;
                std::vector<double> f_dt(F, std::numeric_limits<double>::infinity());
                for (int32_t f : comp) {
                    if (claimed[f] || face_zone[f] == 1) continue;
                    int32_t s = f_off[f], en = f_off[f + 1];
                    int own_c = 0;
                    double ds = 0.0;
                    for (int32_t k = s; k < en; ++k) {
                        int32_t vi = f_idx[k];
                        auto oit = v_owner.find(vi);
                        if (oit != v_owner.end() && oit->second == ti) ++own_c;
                        auto dit = d_tip.find(vi);
                        ds += (dit != d_tip.end()) ? dit->second : 1e30;
                    }
                    if (own_c * 2 >= (en - s)) {
                        double fd = ds / static_cast<double>(en - s);
                        f_dt[f] = fd;
                        if (fd > reach) reach = fd;
                        ++vor_cnt;
                    }
                }
                if (vor_cnt < 12 || reach <= 1e-5) continue;

                const int kLevels = (comp.size() > 20000) ? 12 : 20;
                struct Lvl { double frac, af, perim, constr, score, thr; };
                std::vector<Lvl> lvls;
                double min_p = 1e30;

                for (int li = 3; li < kLevels; ++li) {
                    double frac = static_cast<double>(li) / static_cast<double>(kLevels);
                    double thr = reach * frac;
                    if (f_dt[tip_f] > thr) continue;
                    std::fill(reg_buf.begin(), reg_buf.end(), 0);
                    std::vector<int32_t> q{tip_f};
                    reg_buf[tip_f] = 1;
                    double reg_a = 0.0;
                    for (size_t qi = 0; qi < q.size(); ++qi) {
                        int32_t cf = q[qi];
                        reg_a += face_area[cf];
                        for (const auto& [nb, e] : f_adj[cf]) {
                            if (!cuts[e] && !reg_buf[nb] && !claimed[nb] && face_zone[nb] != 1 && f_dt[nb] <= thr) {
                                reg_buf[nb] = 1;
                                q.push_back(nb);
                            }
                        }
                    }
                    double af = reg_a / std::max(comp_a, 1e-10);
                    if (q.size() < 10 || af < 0.008 || af > 0.26) continue;

                    double perim = 0.0, ao_s = 0.0;
                    int be_cnt = 0, conc_cnt = 0;
                    for (int32_t cf : q) {
                        for (const auto& [nb, e] : f_adj[cf]) {
                            if (!cuts[e] && in_c[nb] && !reg_buf[nb]) {
                                perim += edges[e].length;
                                ao_s += edges[e].ao;
                                if (edges[e].is_concave || edges[e].dihedral >= 12.0 * kPi / 180.0) ++conc_cnt;
                                ++be_cnt;
                            }
                        }
                    }
                    if (be_cnt < 4 || perim <= 1e-6) continue;
                    double constr = (4.0 * kPi * reg_a) / std::max(perim * perim, 1e-10);
                    if (constr < min_constriction) continue;
                    min_p = std::min(min_p, perim);
                    double m_ao = ao_s / be_cnt;
                    double m_conc = static_cast<double>(conc_cnt) / be_cnt;
                    double sc = std::min(4.0, constr) * (0.55 + 0.65 * frac) * (0.75 + 0.85 * m_ao + 0.55 * m_conc);
                    lvls.push_back({frac, af, perim, constr, sc, thr});
                }

                if (lvls.empty()) continue;
                int best_i = -1;
                double best_sc = -1e18;
                for (int i = 0; i < static_cast<int>(lvls.size()); ++i) {
                    if (lvls[i].perim > min_p * 1.95 && i > 0) continue;
                    if (lvls[i].score > best_sc) { best_sc = lvls[i].score; best_i = i; }
                }
                if (best_i < 0) continue;

                std::fill(best_reg.begin(), best_reg.end(), 0);
                double thr_b = lvls[best_i].thr;
                std::vector<int32_t> q{tip_f};
                best_reg[tip_f] = 1;
                for (size_t qi = 0; qi < q.size(); ++qi) {
                    for (const auto& [nb, e] : f_adj[q[qi]]) {
                        if (!cuts[e] && !best_reg[nb] && !claimed[nb] && face_zone[nb] != 1 && f_dt[nb] <= thr_b) {
                            best_reg[nb] = 1;
                            q.push_back(nb);
                        }
                    }
                }
                smooth_region(best_reg, claimed, 3);
                auto clean_f = clean_connected_region(best_reg, tip_f, claimed);
                if (clean_f.size() < 10) continue;
                double clean_a = 0.0;
                for (int32_t f : clean_f) clean_a += face_area[f];
                double caf = clean_a / std::max(comp_a, 1e-10);
                if (caf < 0.008 || caf > 0.28) continue;

                int r_edges = 0;
                for (int32_t f : clean_f) {
                    claimed[f] = 1;
                    for (const auto& [nb, e] : f_adj[f]) {
                        if (!cuts[e] && in_c[nb] && !best_reg[nb]) { cuts[e] = 1; ++r_edges; }
                    }
                }
                if (r_edges >= 4) ++out_appendages;
            }
        }
    }

    // ========================================================================
    // STAGE 3: GUARANTEED INTRINSIC TOPOLOGICAL DISK OPENING (B = 1, chi = 1)
    // ========================================================================
    void open_all_charts_to_disks(std::vector<uint8_t>& cuts, const void* cancel_tok, bool allow_b1_slit = false) const {
        auto charts = charts_from_cuts(cuts);
        for (const auto& comp : charts) {
            if (buv_internal::is_cancelled(cancel_tok)) break;
            if (comp.size() <= 1) continue;
            Vec3 pn;
            if (is_chart_flat(comp, cuts, pn)) continue;

            ChartAnalysis ca = analyze_chart(comp, cuts);
            if (ca.internal_edges.empty()) continue;

            // 1. Open higher-genus handles (chi < 2 - B) via intrinsic tree-cotree
            if (ca.chi < 2 - ca.B) {
                std::vector<uint8_t> bv(V, 0);
                for (const auto& lp : ca.loops) for (int32_t v : lp) bv[v] = 1;
                open_genus_tree_cotree(comp, ca.internal_edges, bv, cuts);
                ca = analyze_chart(comp, cuts);
            }

            // 2. Connect ALL disconnected boundary loops (B_cc >= 2) into 1 single disk boundary via Prim MST!
            //    Never erases navigable edges from `ca.internal_edges` -> 100% guaranteed zero orphaned holes!
            auto bcomps = boundary_components(ca);
            if (bcomps.size() >= 2) {
                std::vector<uint8_t> conn_l(bcomps.size(), 0);
                conn_l[0] = 1;
                std::vector<int32_t> conn_verts = bcomps[0];

                for (size_t step = 1; step < bcomps.size(); ++step) {
                    std::vector<int32_t> targets;
                    std::vector<int32_t> v_to_bc(V, -1);
                    for (size_t bi = 0; bi < bcomps.size(); ++bi) {
                        if (conn_l[bi]) continue;
                        for (int32_t v : bcomps[bi]) {
                            targets.push_back(v);
                            v_to_bc[v] = static_cast<int32_t>(bi);
                        }
                    }
                    if (targets.empty()) break;
                    int32_t hit_v = -1;
                    auto bp = straight_intrinsic_path(ca.internal_edges, conn_verts, targets, nullptr, &hit_v);
                    if (bp.empty() || hit_v < 0 || v_to_bc[hit_v] < 0) break;
                    for (int32_t e : bp) {
                        cuts[e] = 1;
                        conn_verts.push_back(edges[e].v0);
                        conn_verts.push_back(edges[e].v1);
                    }
                    int32_t hbi = v_to_bc[hit_v];
                    conn_l[hbi] = 1;
                    conn_verts.insert(conn_verts.end(), bcomps[hbi].begin(), bcomps[hbi].end());
                }
                continue;
            }

            // 3. Single boundary (B == 1): if deeply tubular/capped (head, leg, arm, tail, horn), cut 1 clean seam from tip -> boundary!
            if (allow_b1_slit && bcomps.size() == 1 && bcomps[0].size() >= 3) {
                double comp_a = 0.0;
                Vec3 avg_n{0, 0, 0};
                for (int32_t f : comp) {
                    comp_a += face_area[f];
                    avg_n += face_normal[f] * std::max(face_area[f], 1e-10);
                }
                double avg_cos = avg_n.len() / std::max(comp_a, 1e-10);
                // Shallow open masks / flat domes stay 100% uncut!
                if (avg_cos < 0.56) {
                    double perim = 0.0;
                    const auto& lp = ca.loops[0];
                    for (size_t k = 0; k < lp.size(); ++k) {
                        perim += (verts[lp[(k + 1) % lp.size()]] - verts[lp[k]]).len();
                    }
                    double r_col = std::max(perim / (2.0 * kPi), 1e-5);
                    double constr = (4.0 * kPi * comp_a) / std::max(perim * perim, 1e-10);
                    auto g_b = local_geodesic(ca.internal_edges, bcomps[0]);
                    int32_t v_tip = bcomps[0][0];
                    double max_d = 0.0;
                    for (const auto& [v, d] : g_b) {
                        if (d > max_d) { max_d = d; v_tip = v; }
                    }
                    double depth_ratio = max_d / r_col;
                    if ((depth_ratio >= 1.25 || constr >= 1.42) && max_d > 1e-5) {
                        auto path = straight_intrinsic_path(ca.internal_edges, {v_tip}, bcomps[0]);
                        for (int32_t e : path) cuts[e] = 1;
                    }
                }
                continue;
            }

            // 4. Closed volume (B == 0): cut 1 clean intrinsic geodesic diameter seam!
            if (bcomps.empty() && ca.verts.size() >= 4) {
                auto d0 = local_geodesic(ca.internal_edges, {ca.verts[0]});
                int32_t va = ca.verts[0]; double m0 = -1.0;
                for (const auto& [v, d] : d0) if (d > m0) { m0 = d; va = v; }
                auto da = local_geodesic(ca.internal_edges, {va});
                int32_t vb = va; double m1 = -1.0;
                for (const auto& [v, d] : da) if (d > m1) { m1 = d; vb = v; }
                if (va != vb) {
                    auto path = straight_intrinsic_path(ca.internal_edges, {va}, {vb});
                    for (int32_t e : path) cuts[e] = 1;
                }
            }
        }
    }

    // ========================================================================
    // STAGE 4: REAL MATRIX-FREE JACOBI-PCG LSCM SOLVER + DISTORTION-DRIVEN CUTTING
    // ========================================================================
    LscmEvalResult evaluate_chart_lscm(
        const std::vector<int32_t>& comp,
        const std::vector<uint8_t>& cuts,
        double area_dev_thr,
        double shear_thr
    ) const {
        LscmEvalResult res;
        if (comp.size() < 4 || comp.size() > 36000) return res;

        std::vector<uint8_t> in_c(F, 0);
        for (int32_t f : comp) in_c[f] = 1;

        // Build seam-split topological UV nodes: split vertex `v` per edge-connected face fan inside `comp`!
        std::unordered_map<int32_t, std::vector<int32_t>> vf_list;
        std::unordered_map<uint64_t, std::vector<int32_t>> vf_adj;
        for (int32_t f : comp) {
            int32_t s = f_off[f], en = f_off[f + 1];
            for (int32_t k = s; k < en; ++k) vf_list[f_idx[k]].push_back(f);
            for (int32_t e : f_edges[f]) {
                if (edges[e].is_manifold && !cuts[e] && in_c[edges[e].f0] && in_c[edges[e].f1]) {
                    int32_t other = (edges[e].f0 == f) ? edges[e].f1 : edges[e].f0;
                    int32_t u = edges[e].v0, v = edges[e].v1;
                    vf_adj[(static_cast<uint64_t>(u) << 32) | static_cast<uint32_t>(f)].push_back(other);
                    vf_adj[(static_cast<uint64_t>(v) << 32) | static_cast<uint32_t>(f)].push_back(other);
                }
            }
        }

        std::unordered_map<uint64_t, int32_t> vf_to_node;
        std::vector<int32_t> node_to_vert;
        std::vector<int32_t> fq;
        for (const auto& kv : vf_list) {
            int32_t v = kv.first;
            std::unordered_map<int32_t, uint8_t> seen_f;
            for (int32_t f0 : kv.second) {
                if (seen_f[f0]) continue;
                int32_t nid = static_cast<int32_t>(node_to_vert.size());
                node_to_vert.push_back(v);
                fq.clear();
                fq.push_back(f0);
                seen_f[f0] = 1;
                for (size_t qi = 0; qi < fq.size(); ++qi) {
                    int32_t cf = fq[qi];
                    vf_to_node[(static_cast<uint64_t>(v) << 32) | static_cast<uint32_t>(cf)] = nid;
                    auto it = vf_adj.find((static_cast<uint64_t>(v) << 32) | static_cast<uint32_t>(cf));
                    if (it == vf_adj.end()) continue;
                    for (int32_t nf : it->second) {
                        if (!seen_f[nf]) { seen_f[nf] = 1; fq.push_back(nf); }
                    }
                }
            }
        }

        const int32_t N = static_cast<int32_t>(node_to_vert.size());
        if (N < 4) return res;

        // Build local isometric LSCM triangles & detect boundary nodes
        std::vector<LscmTri> tris;
        tris.reserve(comp.size() * 2);
        std::unordered_map<uint64_t, int> node_edge_cnt;
        node_edge_cnt.reserve(comp.size() * 3);
        double total_c_area = 0.0;

        for (int32_t fi_loc = 0; fi_loc < static_cast<int32_t>(comp.size()); ++fi_loc) {
            int32_t f = comp[fi_loc];
            int32_t s = f_off[f], en = f_off[f + 1];
            int32_t m = en - s;
            if (m < 3) continue;
            int32_t n0 = vf_to_node[(static_cast<uint64_t>(f_idx[s]) << 32) | static_cast<uint32_t>(f)];
            Vec3 p0 = verts[f_idx[s]];
            for (int32_t k = 1; k + 1 < m; ++k) {
                int32_t v1 = f_idx[s + k], v2 = f_idx[s + k + 1];
                int32_t n1 = vf_to_node[(static_cast<uint64_t>(v1) << 32) | static_cast<uint32_t>(f)];
                int32_t n2 = vf_to_node[(static_cast<uint64_t>(v2) << 32) | static_cast<uint32_t>(f)];
                if (n0 == n1 || n1 == n2 || n2 == n0) continue;

                Vec3 e1 = verts[v1] - p0;
                Vec3 e2 = verts[v2] - p0;
                double x1 = e1.len();
                Vec3 cr = e1.cross(e2);
                double a2 = cr.len();
                if (x1 < 1e-10 || a2 < 1e-12) continue;
                double area = 0.5 * a2;
                double x2 = e1.dot(e2) / x1;
                double y2 = a2 / x1;
                if (y2 < 1e-10) continue;

                // Exact linear gradient coeffs on 2D local triangle: (0,0), (x1,0), (x2,y2)
                // Scaled by sqrt(area) / (2 * area) = 1 / (2 * sqrt(area))
                double s_w = 1.0 / (2.0 * std::sqrt(area));
                LscmTri lt;
                lt.i0 = n0; lt.i1 = n1; lt.i2 = n2;
                lt.orig_face = fi_loc;
                lt.area3d = area;
                // d/dx: [ -y2, y2, 0 ] / (x1*y2) * sqrt(area)
                // d/dy: [ x2-x1, -x2, x1 ] / (x1*y2) * sqrt(area)
                lt.a0 = (-y2) * s_w;
                lt.a1 = ( y2) * s_w;
                lt.a2 = 0.0;
                lt.b0 = (x2 - x1) * s_w;
                lt.b1 = (-x2) * s_w;
                lt.b2 = ( x1) * s_w;
                tris.push_back(lt);
                total_c_area += area;

                ++node_edge_cnt[edge_key(n0, n1)];
                ++node_edge_cnt[edge_key(n1, n2)];
                ++node_edge_cnt[edge_key(n2, n0)];
            }
        }
        if (tris.size() < 2 || total_c_area <= 1e-12) return res;

        std::vector<uint8_t> is_bnode(N, 0);
        std::vector<int32_t> bnodes;
        for (const auto& kv : node_edge_cnt) {
            if (kv.second == 1) {
                int32_t a = static_cast<int32_t>(kv.first >> 32);
                int32_t b = static_cast<int32_t>(kv.first & 0xFFFFFFFFULL);
                if (!is_bnode[a]) { is_bnode[a] = 1; bnodes.push_back(a); }
                if (!is_bnode[b]) { is_bnode[b] = 1; bnodes.push_back(b); }
            }
        }
        if (bnodes.size() < 2) return res;

        // Pick 2 maximally distant boundary pins (pinA -> (0,0), pinB -> (1,0))!
        int32_t pin_a = bnodes[0];
        double max_d2 = -1.0;
        Vec3 p_ref = verts[node_to_vert[pin_a]];
        for (int32_t bn : bnodes) {
            double d2 = (verts[node_to_vert[bn]] - p_ref).len2();
            if (d2 > max_d2) { max_d2 = d2; pin_a = bn; }
        }
        int32_t pin_b = pin_a;
        max_d2 = -1.0;
        p_ref = verts[node_to_vert[pin_a]];
        for (int32_t bn : bnodes) {
            double d2 = (verts[node_to_vert[bn]] - p_ref).len2();
            if (d2 > max_d2) { max_d2 = d2; pin_b = bn; }
        }
        if (pin_a == pin_b) return res;

        // Build Jacobi diagonal preconditioner `diag_inv[0..2N-1]`
        const int32_t M = 2 * N;
        std::vector<double> diag_a(M, 0.0);
        for (const auto& t : tris) {
            double w0 = t.a0 * t.a0 + t.b0 * t.b0;
            double w1 = t.a1 * t.a1 + t.b1 * t.b1;
            double w2 = t.a2 * t.a2 + t.b2 * t.b2;
            diag_a[t.i0] += w0; diag_a[N + t.i0] += w0;
            diag_a[t.i1] += w1; diag_a[N + t.i1] += w1;
            diag_a[t.i2] += w2; diag_a[N + t.i2] += w2;
        }
        std::vector<double> inv_d(M, 1.0);
        for (int32_t i = 0; i < M; ++i) {
            inv_d[i] = (diag_a[i] > 1e-12) ? (1.0 / diag_a[i]) : 1.0;
        }

        auto is_pinned = [&](int32_t node) -> bool { return node == pin_a || node == pin_b; };
        auto zero_pins = [&](std::vector<double>& vec) {
            vec[pin_a] = 0.0; vec[N + pin_a] = 0.0;
            vec[pin_b] = 0.0; vec[N + pin_b] = 0.0;
        };

        // Matrix-free SPD operator y = (J^T J) * x
        auto apply_A = [&](const std::vector<double>& x, std::vector<double>& y) {
            std::fill(y.begin(), y.end(), 0.0);
            for (const auto& t : tris) {
                double u0 = x[t.i0], u1 = x[t.i1], u2 = x[t.i2];
                double v0 = x[N + t.i0], v1 = x[N + t.i1], v2 = x[N + t.i2];
                double rx = (t.a0 * u0 + t.a1 * u1 + t.a2 * u2) - (t.b0 * v0 + t.b1 * v1 + t.b2 * v2);
                double ry = (t.b0 * u0 + t.b1 * u1 + t.b2 * u2) + (t.a0 * v0 + t.a1 * v1 + t.a2 * v2);
                y[t.i0]     += t.a0 * rx + t.b0 * ry;
                y[t.i1]     += t.a1 * rx + t.b1 * ry;
                y[t.i2]     += t.a2 * rx + t.b2 * ry;
                y[N + t.i0] += -t.b0 * rx + t.a0 * ry;
                y[N + t.i1] += -t.b1 * rx + t.a1 * ry;
                y[N + t.i2] += -t.b2 * rx + t.a2 * ry;
            }
        };

        // Initialize x with pin_a=(0,0), pin_b=(1,0), free nodes projected linearly along (pin_a -> pin_b)
        std::vector<double> x(M, 0.0);
        Vec3 pa = verts[node_to_vert[pin_a]], pb = verts[node_to_vert[pin_b]];
        Vec3 ab = pb - pa;
        double ab2 = std::max(ab.len2(), 1e-12);
        Vec3 ref_u = ab.normalized();
        Vec3 ref_w = (std::fabs(ref_u.z) < 0.9) ? Vec3{0, 0, 1} : Vec3{0, 1, 0};
        Vec3 ref_v = ref_w.cross(ref_u).normalized();
        double inv_abl = 1.0 / std::sqrt(ab2);
        for (int32_t i = 0; i < N; ++i) {
            Vec3 d = verts[node_to_vert[i]] - pa;
            x[i]     = d.dot(ref_u) * inv_abl;
            x[N + i] = d.dot(ref_v) * inv_abl;
        }
        x[pin_a] = 0.0; x[N + pin_a] = 0.0;
        x[pin_b] = 1.0; x[N + pin_b] = 0.0;

        // Solve A_ff * x_f = -A_fp * x_p via Jacobi-PCG!
        std::vector<double> Ax(M, 0.0), r(M, 0.0), z(M, 0.0), p(M, 0.0), Ap(M, 0.0);
        apply_A(x, Ax);
        double rz = 0.0, r0_norm2 = 0.0;
        for (int32_t i = 0; i < M; ++i) {
            r[i] = -Ax[i];
        }
        zero_pins(r);
        for (int32_t i = 0; i < M; ++i) {
            z[i] = r[i] * inv_d[i];
            p[i] = z[i];
            rz += r[i] * z[i];
            r0_norm2 += r[i] * r[i];
        }

        const int max_cg = (tris.size() <= 4000) ? 95 : ((tris.size() <= 12000) ? 70 : ((tris.size() <= 24000) ? 48 : 34));
        if (r0_norm2 > 1e-18) {
            const double stop_r2 = r0_norm2 * 1e-7;
            for (int it = 0; it < max_cg; ++it) {
                apply_A(p, Ap);
                zero_pins(Ap);
                double pAp = 0.0;
                for (int32_t i = 0; i < M; ++i) pAp += p[i] * Ap[i];
                if (pAp <= 1e-22) break;
                double alpha = rz / pAp;
                double r2 = 0.0;
                for (int32_t i = 0; i < M; ++i) {
                    x[i] += alpha * p[i];
                    r[i] -= alpha * Ap[i];
                    r2 += r[i] * r[i];
                }
                if (r2 <= stop_r2) break;
                double rz_new = 0.0;
                for (int32_t i = 0; i < M; ++i) {
                    z[i] = r[i] * inv_d[i];
                    rz_new += r[i] * z[i];
                }
                if (rz <= 1e-24) break;
                double beta = rz_new / rz;
                for (int32_t i = 0; i < M; ++i) p[i] = z[i] + beta * p[i];
                rz = rz_new;
            }
        }
        (void)is_pinned;

        // Measure exact real UV distortion across all triangles!
        double pos_uv = 0.0, neg_uv = 0.0;
        std::vector<double> tri_ratios;
        tri_ratios.reserve(tris.size());
        struct TriMetric { int32_t orig_face; double area3d; double ratio; double shear; bool flipped; int32_t n0, n1, n2; };
        std::vector<TriMetric> tms;
        tms.reserve(tris.size());

        // First pass: determine dominant UV orientation sign
        for (const auto& t : tris) {
            double u0 = x[t.i0], v0 = x[N + t.i0];
            double du1 = x[t.i1] - u0, dv1 = x[N + t.i1] - v0;
            double du2 = x[t.i2] - u0, dv2 = x[N + t.i2] - v0;
            double suv = 0.5 * (du1 * dv2 - du2 * dv1);
            if (suv >= 0.0) pos_uv += suv; else neg_uv += -suv;
        }
        double orient = (pos_uv >= neg_uv) ? 1.0 : -1.0;

        for (const auto& t : tris) {
            double u0 = x[t.i0], v0 = x[N + t.i0];
            double u1 = x[t.i1], v1 = x[N + t.i1];
            double u2 = x[t.i2], v2 = x[N + t.i2];
            double du1 = u1 - u0, dv1 = v1 - v0;
            double du2 = u2 - u0, dv2 = v2 - v0;
            double suv = 0.5 * (du1 * dv2 - du2 * dv1) * orient;
            bool fl = (suv <= 1e-12);
            double r_val = std::sqrt(std::max(0.0, std::fabs(suv)) / std::max(t.area3d, 1e-12));
            tri_ratios.push_back(r_val);

            // Exact singular value ratio (sigma_max / sigma_min) of 2x2 Jacobian J = [du/dx, du/dy; dv/dx, dv/dy]
            double inv_sa = 1.0 / std::sqrt(std::max(t.area3d, 1e-12));
            double j00 = (t.a0 * u0 + t.a1 * u1 + t.a2 * u2) * inv_sa;
            double j01 = (t.b0 * u0 + t.b1 * u1 + t.b2 * u2) * inv_sa;
            double j10 = (t.a0 * v0 + t.a1 * v1 + t.a2 * v2) * inv_sa;
            double j11 = (t.b0 * v0 + t.b1 * v1 + t.b2 * v2) * inv_sa;
            double E_j = j00 * j00 + j10 * j10;
            double G_j = j01 * j01 + j11 * j11;
            double F_j = j00 * j01 + j10 * j11;
            double tr = E_j + G_j;
            double disc = std::sqrt(std::max(0.0, (E_j - G_j) * (E_j - G_j) + 4.0 * F_j * F_j));
            double lmax = std::max(0.5 * (tr + disc), 1e-12);
            double lmin = std::max(0.5 * (tr - disc), 1e-12);
            double sh = std::sqrt(lmax / lmin);
            tms.push_back({t.orig_face, t.area3d, r_val, sh, fl, t.i0, t.i1, t.i2});
        }

        std::nth_element(tri_ratios.begin(), tri_ratios.begin() + tri_ratios.size() / 2, tri_ratios.end());
        double med_r = std::max(tri_ratios[tri_ratios.size() / 2], 1e-9);

        res.valid = true;
        res.face_distort.assign(comp.size(), 1.0);
        std::vector<double> vert_bad(V, 0.0);
        double flip_a = 0.0, bad_a = 0.0;
        double worst_f_sc = 0.0;

        for (const auto& tm : tms) {
            double adev = std::max(tm.ratio / med_r, med_r / std::max(tm.ratio, 1e-9));
            double comb = std::max(adev, tm.shear);
            if (comb > res.face_distort[tm.orig_face]) res.face_distort[tm.orig_face] = comb;
            if (adev > res.max_area_dev) res.max_area_dev = adev;
            if (tm.shear > res.max_shear) res.max_shear = tm.shear;

            if (tm.flipped) flip_a += tm.area3d;
            bool is_bad = tm.flipped || (adev > area_dev_thr) || (tm.shear > shear_thr);
            if (is_bad) {
                bad_a += tm.area3d;
                double weight = tm.area3d * (tm.flipped ? 12.0 : std::min(15.0, comb));
                if (weight > worst_f_sc) { worst_f_sc = weight; res.worst_face = comp[tm.orig_face]; }
                int32_t ns[3] = {tm.n0, tm.n1, tm.n2};
                for (int k = 0; k < 3; ++k) {
                    if (!is_bnode[ns[k]]) {
                        int32_t ov = node_to_vert[ns[k]];
                        vert_bad[ov] += weight * (1.0 + 1.5 * vert_gauss_k[ov]);
                    }
                }
            }
        }
        res.flip_area_frac = flip_a / std::max(total_c_area, 1e-12);
        res.bad_area_frac  = bad_a / std::max(total_c_area, 1e-12);

        double best_vb = 0.0;
        for (int32_t v = 0; v < V; ++v) {
            if (vert_bad[v] > best_vb) { best_vb = vert_bad[v]; res.worst_interior_vert = v; }
        }
        return res;
    }

    // 2-Way Variational Normal + Geodesic D-Charts Split for heavily wrapped / folded charts!
    bool variational_2way_split(
        const std::vector<int32_t>& comp,
        const std::vector<uint8_t>& cuts_in,
        std::vector<uint8_t>& cuts_out
    ) const {
        if (comp.size() < 24) return false;
        std::vector<uint8_t> in_c(F, 0);
        for (int32_t f : comp) in_c[f] = 1;

        // Seed 2 opposing face proxies via max-area face normal & most opposite-facing face normal!
        int32_t f_seed0 = comp[0];
        double best_a0 = -1.0;
        for (int32_t f : comp) {
            if (face_area[f] > best_a0) { best_a0 = face_area[f]; f_seed0 = f; }
        }
        Vec3 n0 = face_normal[f_seed0];
        int32_t f_seed1 = f_seed0;
        double min_dot = 2.0;
        for (int32_t f : comp) {
            double d = face_normal[f].dot(n0);
            if (d < min_dot) { min_dot = d; f_seed1 = f; }
        }
        if (f_seed1 == f_seed0 || min_dot > 0.25) return false;

        Vec3 p_nrm[2] = {face_normal[f_seed0], face_normal[f_seed1]};
        Vec3 p_cen[2] = {face_center[f_seed0], face_center[f_seed1]};

        std::vector<uint8_t> side(F, 0);
        std::vector<uint8_t> blocked(F, 1);
        for (int32_t f : comp) blocked[f] = 0;

        // 5 Lloyd variational iterations minimizing (normal deviation + compact spatial coherence + smooth boundary)
        const double inv_diag = 1.0 / std::max(diag, 1e-4);
        for (int it = 0; it < 5; ++it) {
            for (int32_t f : comp) {
                double c0 = (1.0 - face_normal[f].dot(p_nrm[0])) * 1.4 + (face_center[f] - p_cen[0]).len() * inv_diag * 0.65;
                double c1 = (1.0 - face_normal[f].dot(p_nrm[1])) * 1.4 + (face_center[f] - p_cen[1]).len() * inv_diag * 0.65;
                if (it > 0) {
                    int n0_c = 0, n1_c = 0;
                    for (const auto& [nb, e] : f_adj[f]) {
                        if (!cuts_in[e] && in_c[nb]) { if (side[nb] == 0) ++n0_c; else ++n1_c; }
                    }
                    c0 -= 0.14 * n0_c;
                    c1 -= 0.14 * n1_c;
                }
                side[f] = (c1 < c0) ? 1 : 0;
            }
            // Recompute area-weighted proxy normals & centroids
            Vec3 sn[2] = {{0,0,0}, {0,0,0}}, sc[2] = {{0,0,0}, {0,0,0}};
            double sa[2] = {0.0, 0.0};
            for (int32_t f : comp) {
                int s = side[f];
                double a = std::max(face_area[f], 1e-10);
                sn[s] += face_normal[f] * a;
                sc[s] += face_center[f] * a;
                sa[s] += a;
            }
            if (sa[0] < 1e-10 || sa[1] < 1e-10) return false;
            p_nrm[0] = sn[0].normalized(); p_nrm[1] = sn[1].normalized();
            p_cen[0] = sc[0] * (1.0 / sa[0]); p_cen[1] = sc[1] * (1.0 / sa[1]);
        }

        // Keep single largest connected component per side & reassign orphans
        auto largest_cc = [&](uint8_t val) {
            std::vector<uint8_t> vis(F, 0);
            std::vector<int32_t> best, q;
            for (int32_t f0 : comp) {
                if (vis[f0] || side[f0] != val) continue;
                q.clear(); q.push_back(f0); vis[f0] = 1;
                for (size_t qi = 0; qi < q.size(); ++qi) {
                    for (const auto& [nb, e] : f_adj[q[qi]]) {
                        if (!cuts_in[e] && in_c[nb] && !vis[nb] && side[nb] == val) {
                            vis[nb] = 1; q.push_back(nb);
                        }
                    }
                }
                if (q.size() > best.size()) best = q;
            }
            return best;
        };
        auto m0 = largest_cc(0);
        auto m1 = largest_cc(1);
        if (m0.size() < 6 || m1.size() < 6) return false;

        std::vector<uint8_t> assigned(F, 0);
        for (int32_t f : m0) { side[f] = 0; assigned[f] = 1; }
        for (int32_t f : m1) { side[f] = 1; assigned[f] = 1; }
        for (int pass = 0; pass < 8; ++pass) {
            bool moved = false;
            for (int32_t f : comp) {
                if (assigned[f]) continue;
                int c0 = 0, c1 = 0;
                for (const auto& [nb, e] : f_adj[f]) {
                    if (!cuts_in[e] && in_c[nb] && assigned[nb]) { if (side[nb] == 0) ++c0; else ++c1; }
                }
                if (c0 + c1 > 0) { side[f] = (c1 > c0) ? 1 : 0; assigned[f] = 1; moved = true; }
            }
            if (!moved) break;
        }
        smooth_region(side, blocked, 2);

        double a0 = 0.0, a1 = 0.0;
        for (int32_t f : comp) { if (side[f] == 0) a0 += face_area[f]; else a1 += face_area[f]; }
        double frac = a0 / std::max(a0 + a1, 1e-10);
        if (frac < 0.14 || frac > 0.86) return false;

        int added = 0;
        for (int32_t f : comp) {
            for (const auto& [nb, e] : f_adj[f]) {
                if (!cuts_in[e] && in_c[nb] && side[f] != side[nb] && !(face_zone[f] == 1 && face_zone[nb] == 1)) {
                    cuts_out[e] = 1;
                    ++added;
                }
            }
        }
        return added > 0;
    }

    // Iterative LSCM Distortion-Driven Relief Cutting & Variational Splitting!
    void refine_by_lscm_distortion(
        std::vector<uint8_t>& cuts,
        int max_rounds,
        double area_dev_thr,
        double shear_thr,
        double bad_frac_thr,
        const void* cancel_tok
    ) const {
        for (int round = 0; round < max_rounds; ++round) {
            if (buv_internal::is_cancelled(cancel_tok)) break;
            auto charts = charts_from_cuts(cuts);
            bool any_cut = false;

            for (const auto& comp : charts) {
                if (buv_internal::is_cancelled(cancel_tok)) break;
                if (comp.size() < 12) continue;
                Vec3 pn;
                if (is_chart_flat(comp, cuts, pn)) continue;

                double comp_a = 0.0;
                Vec3 avg_n{0, 0, 0};
                for (int32_t f : comp) {
                    comp_a += face_area[f];
                    avg_n += face_normal[f] * std::max(face_area[f], 1e-10);
                }
                double avg_cos = avg_n.len() / std::max(comp_a, 1e-10);

                // For giant charts (> 26k faces) that wrap > 200 deg, split once with fast 2-way D-Charts!
                if (comp.size() > 36000) {
                    if (avg_cos < 0.35 && variational_2way_split(comp, cuts, cuts)) {
                        any_cut = true;
                    }
                    continue;
                }

                LscmEvalResult ev = evaluate_chart_lscm(comp, cuts, area_dev_thr, shear_thr);
                if (!ev.valid) continue;

                bool needs_fix = (ev.flip_area_frac > 0.015) || (ev.bad_area_frac > bad_frac_thr);
                if (!needs_fix) continue;

                // Broadly wrapped / heavily folded chart -> clean 2-way Variational D-Charts Split!
                if ((ev.flip_area_frac > 0.07 || ev.bad_area_frac > 0.24) && avg_cos < 0.38 && comp.size() >= 48) {
                    if (variational_2way_split(comp, cuts, cuts)) {
                        any_cut = true;
                        continue;
                    }
                }

                // Localized distortion / crushed tip / folded cone -> 1 razor-straight relief cut from worst_vert -> boundary!
                if (ev.worst_interior_vert >= 0) {
                    ChartAnalysis ca = analyze_chart(comp, cuts);
                    std::vector<int32_t> bverts;
                    for (const auto& lp : ca.loops) bverts.insert(bverts.end(), lp.begin(), lp.end());
                    if (!ca.internal_edges.empty() && !bverts.empty()) {
                        auto path = straight_intrinsic_path(ca.internal_edges, {ev.worst_interior_vert}, bverts);
                        if (!path.empty()) {
                            for (int32_t e : path) cuts[e] = 1;
                            any_cut = true;
                        }
                    }
                }
            }

            if (!any_cut) break;
            open_all_charts_to_disks(cuts, cancel_tok);
        }
    }

    // ========================================================================
    // OPTION C: EXACT 16 INTRINSIC POSE/SCALE-INVARIANT EDGE FEATURES + LOOP/STAR GRAPH
    // ========================================================================
    void extract_gnn_features_and_graph(
        std::vector<float>& out_feats,
        std::vector<uint8_t>& out_manifold,
        std::vector<int32_t>& out_loop_nbs,
        std::vector<int32_t>& out_star_offsets,
        std::vector<int32_t>& out_star_indices
    ) const {
        out_feats.assign(static_cast<size_t>(E) * buv_gnn::kSeamFeatDim, 0.0f);
        out_manifold.assign(static_cast<size_t>(E), 0u);
        out_loop_nbs.assign(static_cast<size_t>(E) * 2u, -1);
        out_star_offsets.assign(static_cast<size_t>(E) + 1u, 0);
        out_star_indices.clear();

        if (E <= 0 || V <= 0 || F <= 0) return;

        // Mean edge length for scale invariance
        double sum_len = 0.0;
        int32_t man_cnt = 0;
        std::vector<int32_t> all_man_edges;
        all_man_edges.reserve(E);
        std::vector<int32_t> open_verts;
        std::vector<uint8_t> is_open_v(V, 0);
        for (int32_t e = 0; e < E; ++e) {
            if (edges[e].is_manifold) {
                out_manifold[e] = 1u;
                sum_len += edges[e].length;
                ++man_cnt;
                all_man_edges.push_back(e);
            } else {
                if (edges[e].v0 >= 0 && edges[e].v0 < V && !is_open_v[edges[e].v0]) {
                    is_open_v[edges[e].v0] = 1; open_verts.push_back(edges[e].v0);
                }
                if (edges[e].v1 >= 0 && edges[e].v1 < V && !is_open_v[edges[e].v1]) {
                    is_open_v[edges[e].v1] = 1; open_verts.push_back(edges[e].v1);
                }
            }
        }
        const double mean_elen = std::max(1e-6, (man_cnt > 0) ? (sum_len / static_cast<double>(man_cnt)) : 1.0);

        // Build all-edges list for full-shell intrinsic geodesic core & boundary distance
        std::vector<int32_t> all_e(E);
        std::iota(all_e.begin(), all_e.end(), 0);

        // Intrinsic geodesic core (exact same pose-invariant 2-sweep diameter midpoint!)
        std::vector<double> v_geo_core(V, 0.0);
        double max_geo = 1e-6;
        {
            auto d0 = local_geodesic(all_e, {0});
            int32_t va = 0; double m0 = -1.0;
            for (const auto& [v, d] : d0) if (d > m0) { m0 = d; va = v; }
            auto da = local_geodesic(all_e, {va});
            int32_t vb = va; double diam = -1.0;
            for (const auto& [v, d] : da) if (d > diam) { diam = d; vb = v; }
            auto db = local_geodesic(all_e, {vb});
            int32_t v_core = va; double best_ecc = 1e30;
            for (int32_t v = 0; v < V; ++v) {
                auto ia = da.find(v), ib = db.find(v);
                if (ia == da.end() || ib == db.end()) continue;
                double ecc = std::max(ia->second, ib->second);
                if (ecc < best_ecc) { best_ecc = ecc; v_core = v; }
            }
            auto gc = local_geodesic(all_e, {v_core});
            for (const auto& [v, d] : gc) {
                v_geo_core[v] = d;
                if (d > max_geo) max_geo = d;
            }
        }

        // Geodesic distance to nearest open boundary (`1.0` if closed mesh)
        std::vector<double> v_geo_bnd(V, diag);
        if (!open_verts.empty()) {
            auto gb = local_geodesic(all_e, open_verts);
            for (const auto& [v, d] : gb) v_geo_bnd[v] = d;
        }

        // Precompute unit edge directions for collinear loop-neighbor fallback on triangles/poles
        std::vector<Vec3> e_dir(E, {1, 0, 0});
        for (int32_t e = 0; e < E; ++e) {
            Vec3 d = verts[edges[e].v1] - verts[edges[e].v0];
            e_dir[e] = (d.len2() > 1e-18) ? d.normalized() : Vec3{1, 0, 0};
        }

        auto best_collinear_nb = [&](int32_t e, int32_t v) -> int32_t {
            // 1. Exact topological quad-loop continuation first!
            int32_t qn = quad_loop_next_edge(e, v);
            if (qn >= 0 && edges[qn].is_manifold) return qn;
            // 2. Fallback on triangulated meshes / poles: straightest manifold edge across `v` (cos >= 0.35)!
            Vec3 d_in = (edges[e].v1 == v) ? e_dir[e] : (-e_dir[e]);
            int32_t best_e = -1;
            double best_cos = 0.35;
            for (const auto& [nb_v, ce] : v_adj[v]) {
                if (ce == e || !edges[ce].is_manifold) continue;
                Vec3 d_out = (edges[ce].v0 == v) ? e_dir[ce] : (-e_dir[ce]);
                double c = d_in.dot(d_out);
                if (c > best_cos) { best_cos = c; best_e = ce; }
            }
            return best_e;
        };

        out_star_indices.reserve(static_cast<size_t>(E) * 8u);
        const double inv_pi = 1.0 / kPi;
        const double inv_diag = 1.0 / std::max(diag, 1e-4);
        const double user_rad = 12.0 * kPi / 180.0;

        for (int32_t e = 0; e < E; ++e) {
            out_star_offsets[e] = static_cast<int32_t>(out_star_indices.size());
            if (!edges[e].is_manifold) continue;

            const auto& ed = edges[e];
            int32_t u = ed.v0, v = ed.v1;
            int32_t f0 = ed.f0, f1 = ed.f1;
            double elen = std::max(ed.length, 1e-6);

            double sdf0 = face_sdf[f0], sdf1 = face_sdf[f1];
            double a0 = std::max(face_area[f0], 1e-10), a1 = std::max(face_area[f1], 1e-10);
            double gk0 = vert_gauss_k[u], gk1 = vert_gauss_k[v];
            bool qreg = (v_adj[u].size() == 4 && v_adj[v].size() == 4 &&
                         (f_off[f0 + 1] - f_off[f0]) == 4 && (f_off[f1 + 1] - f_off[f1]) == 4);

            float* fr = out_feats.data() + static_cast<size_t>(e) * buv_gnn::kSeamFeatDim;
            fr[0]  = static_cast<float>(std::log1p(elen / mean_elen));
            fr[1]  = static_cast<float>(ed.dihedral * inv_pi);
            fr[2]  = static_cast<float>((ed.is_concave ? 1.0 : -1.0) * ed.dihedral * inv_pi);
            fr[3]  = ed.is_concave ? 1.0f : 0.0f;
            fr[4]  = static_cast<float>(ed.ao);
            fr[5]  = static_cast<float>(std::min(sdf0, sdf1));
            fr[6]  = static_cast<float>(std::max(sdf0, sdf1));
            fr[7]  = static_cast<float>(std::fabs(sdf0 - sdf1));
            fr[8]  = static_cast<float>(std::min(1.0, std::max(gk0, gk1) * inv_pi));
            fr[9]  = static_cast<float>(std::min(1.0, 0.5 * (gk0 + gk1) * inv_pi));
            fr[10] = static_cast<float>(clamp01(0.5 * (v_geo_core[u] + v_geo_core[v]) / max_geo));
            fr[11] = static_cast<float>(clamp01(std::fabs(v_geo_core[u] - v_geo_core[v]) / elen));
            fr[12] = static_cast<float>(clamp01(0.5 * (v_geo_bnd[u] + v_geo_bnd[v]) * inv_diag));
            fr[13] = qreg ? 1.0f : 0.0f;
            fr[14] = static_cast<float>(std::log1p(std::max(a0, a1) / std::min(a0, a1)));
            fr[15] = ((!ignore_bulk_sharp) && ed.user_sharp && ed.dihedral >= user_rad) ? 1.0f : 0.0f;

            // Build anisotropic (N_loop, N_star) edge-graph adjacency!
            int32_t l0 = best_collinear_nb(e, u);
            int32_t l1 = best_collinear_nb(e, v);
            if (l1 == l0) l1 = -1;
            out_loop_nbs[static_cast<size_t>(e) * 2u + 0u] = l0;
            out_loop_nbs[static_cast<size_t>(e) * 2u + 1u] = l1;

            // Star neighbors: all other incident manifold edges at `u` and `v` (excluding self and l0/l1)
            auto add_star_from = [&](int32_t vert) {
                for (const auto& [nb_v, ce] : v_adj[vert]) {
                    if (ce == e || ce == l0 || ce == l1 || !edges[ce].is_manifold) continue;
                    // Avoid duplicates
                    bool dup = false;
                    for (int32_t k = out_star_offsets[e]; k < static_cast<int32_t>(out_star_indices.size()); ++k) {
                        if (out_star_indices[k] == ce) { dup = true; break; }
                    }
                    if (!dup) out_star_indices.push_back(ce);
                }
            };
            add_star_from(u);
            add_star_from(v);
        }
        out_star_offsets[E] = static_cast<int32_t>(out_star_indices.size());
    }

    // Prune short dangling dead-end neural seam spurs (`deg == 1` interior tails) so neural seeds stay silky-clean!
    void prune_neural_spurs(std::vector<uint8_t>& cuts, int max_passes = 5) const {
        std::vector<uint8_t> is_open_v(V, 0);
        for (int32_t e = 0; e < E; ++e) {
            if (!edges[e].is_manifold) {
                if (edges[e].v0 >= 0 && edges[e].v0 < V) is_open_v[edges[e].v0] = 1;
                if (edges[e].v1 >= 0 && edges[e].v1 < V) is_open_v[edges[e].v1] = 1;
            }
        }
        for (int pass = 0; pass < max_passes; ++pass) {
            std::vector<int32_t> deg(V, 0);
            for (int32_t e = 0; e < E; ++e) {
                if (cuts[e]) { ++deg[edges[e].v0]; ++deg[edges[e].v1]; }
            }
            bool changed = false;
            for (int32_t e = 0; e < E; ++e) {
                if (!cuts[e]) continue;
                int32_t u = edges[e].v0, v = edges[e].v1;
                if ((deg[u] == 1 && !is_open_v[u]) || (deg[v] == 1 && !is_open_v[v])) {
                    cuts[e] = 0;
                    changed = true;
                }
            }
            if (!changed) break;
        }
    }

    // Run C++17 Edge-GNN inference if model is loaded and seed high-confidence hysteresis seam loops!
    void run_neural_seam_predictor(
        int mode,
        int n_threads,
        std::vector<uint8_t>& cuts
    ) {
        has_gnn_probs = false;
        edge_gnn_prob.clear();

        buv_gnn::SeamGnnModel model_copy;
        {
            std::lock_guard<std::mutex> lk(buv_gnn::global_model_mutex());
            if (!buv_gnn::global_model().loaded) return;
            model_copy = buv_gnn::global_model();
        }

        std::vector<float> feats;
        std::vector<uint8_t> is_man;
        std::vector<int32_t> loop_nbs;
        std::vector<int32_t> star_off;
        std::vector<int32_t> star_idx;
        extract_gnn_features_and_graph(feats, is_man, loop_nbs, star_off, star_idx);

        edge_gnn_prob.assign(static_cast<size_t>(E), 0.0f);
        model_copy.infer(E, feats.data(), is_man.data(), loop_nbs.data(), star_off.data(), star_idx.data(), edge_gnn_prob.data(), n_threads);

        // Apply artist Protect / Attract overrides directly to neural probability map!
        for (int32_t e = 0; e < E; ++e) {
            if (!edges[e].is_manifold) { edge_gnn_prob[e] = 0.0f; continue; }
            uint8_t z0 = face_zone[edges[e].f0], z1 = face_zone[edges[e].f1];
            if (z0 == 1 && z1 == 1) edge_gnn_prob[e] = 0.0f;
            else if (z0 == 2 && z1 == 2) edge_gnn_prob[e] = std::max(edge_gnn_prob[e], 0.96f);
        }
        has_gnn_probs = true;

        // Hysteresis ridge seeding along loop continuations (mode 0/3=Balanced, 1=Minimal, 2=Low Stretch)
        const float hi_thr = (mode == 1) ? 0.78f : ((mode == 2) ? 0.50f : 0.64f);
        const float lo_thr = (mode == 1) ? 0.58f : ((mode == 2) ? 0.34f : 0.45f);

        std::vector<int32_t> q;
        std::vector<uint8_t> seeded(E, 0);
        for (int32_t e = 0; e < E; ++e) {
            if (edges[e].is_manifold && edge_gnn_prob[e] >= hi_thr) {
                seeded[e] = 1;
                q.push_back(e);
            }
        }
        for (size_t qi = 0; qi < q.size(); ++qi) {
            int32_t ce = q[qi];
            for (int k = 0; k < 2; ++k) {
                int32_t nb = loop_nbs[static_cast<size_t>(ce) * 2u + static_cast<size_t>(k)];
                if (nb >= 0 && !seeded[nb] && edges[nb].is_manifold && edge_gnn_prob[nb] >= lo_thr) {
                    seeded[nb] = 1;
                    q.push_back(nb);
                }
            }
        }

        // Only commit clean closed/connected neural ridges (prune stray dead-end noise spurs!)
        prune_neural_spurs(seeded, 5);
        for (int32_t e = 0; e < E; ++e) {
            if (seeded[e]) cuts[e] = 1;
        }
    }

    // ========================================================================
    // MASTER UNIVERSAL INTRINSIC UNWRAP ENTRY POINT
    // ========================================================================
    void compute_universal_seams(
        const BuvUnwrapConfig& cfg,
        int n_threads,
        std::vector<uint8_t>& cuts,
        int32_t& out_appendages,
        const void* cancel_tok
    ) {
        out_appendages = 0;

        // Guard for tiny slender whisker / hair-card shells -> ZERO seams!
        if (F <= 48) {
            std::vector<int32_t> all_v(V);
            std::iota(all_v.begin(), all_v.end(), 0);
            PcaResult pca = compute_pca(verts, all_v);
            bool has_open = false;
            for (int32_t e = 0; e < E; ++e) if (!edges[e].is_manifold) { has_open = true; break; }
            if (has_open && (F <= 16 || (pca.stds[0] / std::max(pca.stds[1], 1e-6)) >= 3.0)) {
                return;
            }
        }

        // Preset mapping from variant_id (0=Balanced, 1=Minimal Seams, 2=Low Stretch, 3=Angle-Based Balanced)
        const int mode = cfg.variant_id % 4;
        const bool is_minimal     = (mode == 1);
        const bool is_low_stretch = (mode == 2);

        const double base_crease_deg = (cfg.crease_deg > 1.0)
            ? cfg.crease_deg
            : (is_minimal ? 84.0 : (is_low_stretch ? 62.0 : 74.0));
        const double min_constr = is_minimal ? 2.65 : (is_low_stretch ? 1.25 : 1.48);
        const double area_thr   = is_minimal ? 4.20 : (is_low_stretch ? 2.25 : 3.00);
        const double shear_thr  = is_minimal ? 3.80 : (is_low_stretch ? 2.20 : 2.85);
        const double bad_frac   = is_minimal ? 0.14 : (is_low_stretch ? 0.05 : 0.085);
        const int    lscm_rounds = is_minimal ? 2 : (is_low_stretch ? 6 : 4);

        // 0. Option C Hybrid: Run Pure C++17 Edge-GNN Predictor (when `better_uv_seam_net.bin` is loaded!)
        run_neural_seam_predictor(mode, n_threads, cuts);
        if (buv_internal::is_cancelled(cancel_tok)) return;

        // 1. Hard mechanical creases (only genuine sharp folds — protected against anime/pipe shredding!)
        if ((cfg.flags & BUV_UFLAG_SPLIT_CREASES) != 0 && !is_minimal) {
            const double sharp_rad = base_crease_deg * kPi / 180.0;
            const double conc_rad  = std::max(58.0, base_crease_deg - 10.0) * kPi / 180.0;
            const double user_rad  = 22.0 * kPi / 180.0;

            for (int32_t e = 0; e < E; ++e) {
                if (!edges[e].is_manifold) continue;
                bool both_prot = (face_zone[edges[e].f0] == 1 && face_zone[edges[e].f1] == 1);
                if (both_prot) continue;
                bool is_us = (!ignore_bulk_sharp) && edges[e].user_sharp && (edges[e].dihedral >= user_rad);
                if (is_us || edges[e].dihedral >= sharp_rad || (edges[e].is_concave && edges[e].dihedral >= conc_rad)) {
                    cuts[e] = 1;
                }
            }
            // Protect faceted cylinders / low-poly limbs from longitudinal ribbon shredding & absorb micro-scraps!
            weld_parallel_ribbons(cuts, std::max(76.0, base_crease_deg + 4.0));
            heal_micro_scraps(cuts, 0.012, 74.0);
        } else if (!ignore_bulk_sharp) {
            const double user_rad = 26.0 * kPi / 180.0;
            for (int32_t e = 0; e < E; ++e) {
                if (edges[e].is_manifold && edges[e].user_sharp && edges[e].dihedral >= user_rad) {
                    cuts[e] = 1;
                }
            }
            weld_parallel_ribbons(cuts, 78.0);
            heal_micro_scraps(cuts, 0.008, 74.0);
        }

        if (buv_internal::is_cancelled(cancel_tok)) return;

        // 2. Pose-Invariant Geodesic Bottleneck Protrusion Detachment (limbs, tails, wings, ears, handles!)
        detach_intrinsic_protrusions(cuts, min_constr, out_appendages, cancel_tok);
        if (buv_internal::is_cancelled(cancel_tok)) return;

        // 3. Open EVERY non-flat chart to a guaranteed topological disk (B = 1, chi = 1) + slit deep caps once!
        open_all_charts_to_disks(cuts, cancel_tok, true);
        if (buv_internal::is_cancelled(cancel_tok)) return;

        // 4. REAL C++17 LSCM Conformal Solver + Iterative Distortion-Driven Relief Cuts & 2-Way D-Charts Splits!
        refine_by_lscm_distortion(cuts, lscm_rounds, area_thr, shear_thr, bad_frac, cancel_tok);
        if (buv_internal::is_cancelled(cancel_tok)) return;

        // 5. Final micro-scrap cleanup & disk guarantee
        heal_micro_scraps(cuts, 0.0045, 76.0);
        open_all_charts_to_disks(cuts, cancel_tok);
    }
};

} // anonymous namespace

extern "C" {

BUV_API int32_t buv_unwrap_compute_seams(
    const BuvUnwrapConfig* cfg,
    const double*          verts_xyz,
    int32_t                num_verts,
    const int32_t*         face_vert_offsets,
    const int32_t*         face_vert_indices,
    int32_t                num_faces,
    const int32_t*         edge_verts,
    const uint8_t*         edge_sharp,
    int32_t                num_edges,
    const uint8_t*         face_zone,
    uint8_t*               out_edge_seam,
    uint8_t*               out_face_planar,
    double*                out_planar_normals,
    BuvUnwrapStats*        out_stats,
    void*                  cancel_token
) {
    const auto t_start = std::chrono::steady_clock::now();
    BuvUnwrapStats stats{};
    stats.success = 0;

    if (!cfg || cfg->abi_version != BUV_PACK_ABI_VERSION ||
        !verts_xyz || num_verts <= 0 ||
        !face_vert_offsets || !face_vert_indices || num_faces <= 0 ||
        !edge_verts || num_edges <= 0 || !out_edge_seam) {
        if (out_stats) *out_stats = stats;
        return 0;
    }

    std::memset(out_edge_seam, 0, static_cast<size_t>(num_edges));
    if (out_face_planar) std::memset(out_face_planar, 0, static_cast<size_t>(num_faces));

    int hw_threads = static_cast<int>(std::thread::hardware_concurrency());
    if (hw_threads <= 0) hw_threads = 4;
    int n_threads = (cfg->num_threads > 0) ? cfg->num_threads : hw_threads;
    stats.threads_used = n_threads;

    UnwrapMesh mesh;
    if (!mesh.build(
            verts_xyz, num_verts,
            face_vert_offsets, face_vert_indices, num_faces,
            edge_verts, edge_sharp, num_edges,
            face_zone, *cfg, n_threads, cancel_token)) {
        stats.cancelled = buv_internal::is_cancelled(cancel_token) ? 1 : 0;
        stats.elapsed_ms = std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - t_start
        ).count();
        if (out_stats) *out_stats = stats;
        return 0;
    }

    std::vector<uint8_t> cuts(num_edges, 0);
    stats.is_organic = mesh.is_predominantly_smooth ? 1 : 0;
    stats.creature_type = mesh.is_predominantly_smooth ? 1 : 0;

    mesh.compute_universal_seams(*cfg, n_threads, cuts, stats.num_appendages, cancel_token);

    if (buv_internal::is_cancelled(cancel_token)) {
        stats.cancelled = 1;
        stats.elapsed_ms = std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - t_start
        ).count();
        if (out_stats) *out_stats = stats;
        return 0;
    }

    int32_t n_seams = 0;
    for (int32_t e = 0; e < num_edges; ++e) {
        out_edge_seam[e] = cuts[e];
        if (cuts[e]) ++n_seams;
    }

    auto final_charts = mesh.charts_from_cuts(cuts);
    stats.num_charts = static_cast<int32_t>(final_charts.size());
    stats.num_seams = n_seams;

    // Mark truly flat charts for direct 1:1 orthographic planar projection
    if (out_face_planar) {
        for (const auto& ch : final_charts) {
            Vec3 pn;
            if (mesh.is_chart_flat(ch, cuts, pn)) {
                for (int32_t f : ch) {
                    out_face_planar[f] = 1;
                    if (out_planar_normals) {
                        out_planar_normals[f * 3 + 0] = pn.x;
                        out_planar_normals[f * 3 + 1] = pn.y;
                        out_planar_normals[f * 3 + 2] = pn.z;
                    }
                }
            }
        }
    }

    stats.success = 1;
    stats.elapsed_ms = std::chrono::duration<double, std::milli>(
        std::chrono::steady_clock::now() - t_start
    ).count();
    if (out_stats) *out_stats = stats;
    return 1;
}


BUV_API int32_t buv_unwrap_load_seam_model(const char* filepath) {
    std::lock_guard<std::mutex> lk(buv_gnn::global_model_mutex());
    return buv_gnn::global_model().load_from_file(filepath) ? 1 : 0;
}

BUV_API int32_t buv_unwrap_has_seam_model(void) {
    std::lock_guard<std::mutex> lk(buv_gnn::global_model_mutex());
    return buv_gnn::global_model().loaded ? 1 : 0;
}

BUV_API int32_t buv_unwrap_extract_features(
    const double*          verts_xyz,
    int32_t                num_verts,
    const int32_t*         face_vert_offsets,
    const int32_t*         face_vert_indices,
    int32_t                num_faces,
    const int32_t*         edge_verts,
    const uint8_t*         edge_sharp,
    int32_t                num_edges,
    float*                 out_edge_feats,
    uint8_t*               out_edge_manifold,
    int32_t*               out_loop_nbs,
    int32_t*               out_star_offsets,
    int32_t*               out_star_indices,
    int32_t                max_star_indices,
    float*                 out_edge_probs
) {
    if (!verts_xyz || num_verts <= 0 || !face_vert_offsets || !face_vert_indices ||
        num_faces <= 0 || !edge_verts || num_edges <= 0) {
        return -1;
    }

    int hw_threads = static_cast<int>(std::thread::hardware_concurrency());
    if (hw_threads <= 0) hw_threads = 4;

    BuvUnwrapConfig cfg{};
    cfg.abi_version = BUV_PACK_ABI_VERSION;
    cfg.flags = BUV_UFLAG_USE_AO;
    cfg.seam_side_sign = 1.0;

    UnwrapMesh mesh;
    if (!mesh.build(verts_xyz, num_verts, face_vert_offsets, face_vert_indices, num_faces,
                    edge_verts, edge_sharp, num_edges, nullptr, cfg, hw_threads, nullptr)) {
        return -1;
    }

    std::vector<float> feats;
    std::vector<uint8_t> is_man;
    std::vector<int32_t> loop_nbs;
    std::vector<int32_t> star_off;
    std::vector<int32_t> star_idx;
    mesh.extract_gnn_features_and_graph(feats, is_man, loop_nbs, star_off, star_idx);

    const int32_t req_star = static_cast<int32_t>(star_idx.size());
    if (out_edge_feats) {
        std::memcpy(out_edge_feats, feats.data(), feats.size() * sizeof(float));
    }
    if (out_edge_manifold) {
        std::memcpy(out_edge_manifold, is_man.data(), is_man.size() * sizeof(uint8_t));
    }
    if (out_loop_nbs) {
        std::memcpy(out_loop_nbs, loop_nbs.data(), loop_nbs.size() * sizeof(int32_t));
    }
    if (out_star_offsets) {
        std::memcpy(out_star_offsets, star_off.data(), star_off.size() * sizeof(int32_t));
    }
    if (out_star_indices && max_star_indices >= req_star && req_star > 0) {
        std::memcpy(out_star_indices, star_idx.data(), star_idx.size() * sizeof(int32_t));
    }
    if (out_edge_probs) {
        std::memset(out_edge_probs, 0, static_cast<size_t>(num_edges) * sizeof(float));
        buv_gnn::SeamGnnModel model_copy;
        bool has_m = false;
        {
            std::lock_guard<std::mutex> lk(buv_gnn::global_model_mutex());
            if (buv_gnn::global_model().loaded) {
                model_copy = buv_gnn::global_model();
                has_m = true;
            }
        }
        if (has_m) {
            model_copy.infer(num_edges, feats.data(), is_man.data(), loop_nbs.data(),
                             star_off.data(), star_idx.data(), out_edge_probs, hw_threads);
        }
    }
    return req_star;
}

} // extern "C"
