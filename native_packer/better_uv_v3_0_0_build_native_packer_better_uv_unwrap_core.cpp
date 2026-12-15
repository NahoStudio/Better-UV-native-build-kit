// Better UV Native Engine — C++17 Multi-Thread Universal Smart Unwrap Seam Planner
// Supports Bipeds, Quadrupeds (Dogs, Cats, Horses), Winged Dragons, Triangulated Sculpts, and Hard-Surface.
// Implements `buv_unwrap_compute_seams` from `better_uv_pack_api.h` (ABI v1).
// Copyright (c) 2026 Naho Studio. Licensed under GPL-3.0-or-later.

#ifndef BUV_PACK_EXPORTS
#define BUV_PACK_EXPORTS
#endif
#include "better_uv_pack_api.h"
#include "buv_cancel_internal.h"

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

static inline uint64_t pack_grid_cell(int gx, int gy, int gz) {
    uint64_t x = static_cast<uint64_t>(gx + 524288) & 0xFFFFFULL;
    uint64_t y = static_cast<uint64_t>(gy + 524288) & 0xFFFFFULL;
    uint64_t z = static_cast<uint64_t>(gz + 524288) & 0xFFFFFULL;
    return (x << 40) | (y << 20) | z;
}

// ============================================================================
// FAST 3x3 SYMMETRIC EIGENSOLVER (JACOBI) FOR PCA AXES
// ============================================================================
struct PcaResult {
    Vec3 center;
    double stds[3] = {1.0, 1.0, 1.0}; // descending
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
// LIGHTWEIGHT MULTI-THREAD SAFE TRIANGLE BVH FOR FAST AO / ENCLOSURE / SDF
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
// MESH CONTEXT FOR ONE CONNECTED SHELL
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
    std::vector<double> face_enc;
    std::vector<double> face_sdf;
    double total_area = 0.0;

    std::vector<EdgeInfo> edges;
    std::vector<std::vector<std::pair<int32_t, int32_t>>> f_adj;
    std::vector<std::vector<std::pair<int32_t, int32_t>>> v_adj;
    std::vector<std::vector<int32_t>> f_edges;
    std::vector<std::vector<int32_t>> v_faces;

    Vec3 bmin{1e30, 1e30, 1e30}, bmax{-1e30, -1e30, -1e30}, bmid{0, 0, 0}, bspan{1, 1, 1};
    double diag = 1.0;

    bool is_organic = false;
    bool is_sym = false;
    int sym_axis = 0;      // 0 = X-symmetric (left-right along X, nose-tail along Y), 1 = Y-symmetric (left-right along Y, nose-tail along X)
    double sym_plane = 0.0;
    double back_long_sign = 1.0; // +1 or -1 along the longitudinal axis (1 - sym_axis)
    double seam_side_sign = 1.0;
    bool use_ao = true;
    bool cut_internal = true;

    FastBvh bvh;
    bool bvh_ready = false;

    inline double sym_coord(const Vec3& p) const { return (sym_axis == 0) ? p.x : p.y; }
    inline double long_coord(const Vec3& p) const { return (sym_axis == 0) ? p.y : p.x; }
    inline double sym_span() const { return (sym_axis == 0) ? bspan.x : bspan.y; }
    inline double long_span() const { return (sym_axis == 0) ? bspan.y : bspan.x; }
    inline double long_mid() const { return (sym_axis == 0) ? bmid.y : bmid.x; }
    inline Vec3 make_dir_sym_long_z(double s_c, double l_c, double z_c) const {
        return (sym_axis == 0) ? Vec3{s_c, l_c, z_c} : Vec3{l_c, s_c, z_c};
    }
    inline Vec3 mirror_pt(const Vec3& p) const {
        return (sym_axis == 0)
            ? Vec3{2.0 * sym_plane - p.x, p.y, p.z}
            : Vec3{p.x, 2.0 * sym_plane - p.y, p.z};
    }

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
        seam_side_sign = (cfg.seam_side_sign < 0.0) ? -1.0 : 1.0;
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
        int32_t n_manifold = 0;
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
            }
        }

        if (buv_internal::is_cancelled(cancel_tok)) return false;

        detect_organic(n_manifold);
        detect_symmetry_and_back();

        face_ao.assign(F, 0.0);
        face_enc.assign(F, 0.0);
        face_sdf.assign(F, 1.0);
        if (use_ao || cut_internal || is_organic) {
            compute_ao_enc_sdf_mt(n_threads, cancel_tok);
        }
        return !buv_internal::is_cancelled(cancel_tok);
    }

    void detect_organic(int32_t n_manifold) {
        is_organic = false;
        if (F < 80 || n_manifold < 80 || total_area <= 1e-10) return;
        Vec3 avg_n{0, 0, 0};
        for (int32_t f = 0; f < F; ++f) avg_n += face_normal[f] * std::max(face_area[f], 1e-10);
        if (avg_n.len() / total_area >= 0.72) return;

        const double hard_rad = 58.0 * kPi / 180.0;
        double tot_l = 0.0, hard_l = 0.0;
        int32_t sharp_cnt = 0;
        std::vector<double> angs;
        angs.reserve(n_manifold);
        for (int32_t e = 0; e < E; ++e) {
            if (!edges[e].is_manifold) continue;
            tot_l += edges[e].length;
            angs.push_back(edges[e].dihedral);
            if (edges[e].dihedral >= hard_rad) hard_l += edges[e].length;
            if (edges[e].user_sharp) ++sharp_cnt;
        }
        if (tot_l <= 1e-9 || angs.empty()) return;
        double hard_frac = hard_l / tot_l;
        double user_sharp_frac = (sharp_cnt > n_manifold * 0.80) ? 0.0 : (static_cast<double>(sharp_cnt) / n_manifold);
        std::nth_element(angs.begin(), angs.begin() + angs.size() / 2, angs.end());
        double med_ang = angs[angs.size() / 2];
        is_organic = (hard_frac < 0.16) && (user_sharp_frac < 0.08) && (med_ang < 25.0 * kPi / 180.0);
    }

    void detect_symmetry_and_back() {
        sym_axis = 0;
        sym_plane = (std::fabs(bmid.x) <= diag * 0.015) ? 0.0 : bmid.x;
        is_sym = false;

        if (V >= 24) {
            // Compute robust median X/Y (immune to bent tail pulling bbox mid off-center!)
            std::vector<double> xs(V), ys(V);
            for (int32_t v = 0; v < V; ++v) { xs[v] = verts[v].x; ys[v] = verts[v].y; }
            std::nth_element(xs.begin(), xs.begin() + V / 2, xs.end());
            std::nth_element(ys.begin(), ys.begin() + V / 2, ys.end());
            double med_x = xs[V / 2];
            double med_y = ys[V / 2];

            // Pose-tolerant tolerance (6% of diag) catches bilateral dogs/cats/dragons even with bent tail & staggered paws!
            double tol = std::max(1e-4, diag * 0.060);
            double inv_c = 1.0 / tol;
            std::unordered_map<uint64_t, std::vector<int32_t>> grid;
            grid.reserve(V);
            for (int32_t v = 0; v < V; ++v) {
                const Vec3& p = verts[v];
                int gx = static_cast<int>(std::floor(p.x * inv_c));
                int gy = static_cast<int>(std::floor(p.y * inv_c));
                int gz = static_cast<int>(std::floor(p.z * inv_c));
                grid[pack_grid_cell(gx, gy, gz)].push_back(v);
            }
            int step = std::max(1, V / 320);
            double tol2 = tol * tol;

            auto test_axis = [&](int ax, double plane_val) -> double {
                int tested = 0, hits = 0;
                double two_p = 2.0 * plane_val;
                for (int32_t v = 0; v < V; v += step) {
                    ++tested;
                    Vec3 m = (ax == 0)
                        ? Vec3{two_p - verts[v].x, verts[v].y, verts[v].z}
                        : Vec3{verts[v].x, two_p - verts[v].y, verts[v].z};
                    int gx = static_cast<int>(std::floor(m.x * inv_c));
                    int gy = static_cast<int>(std::floor(m.y * inv_c));
                    int gz = static_cast<int>(std::floor(m.z * inv_c));
                    bool ok = false;
                    for (int dx = -1; dx <= 1 && !ok; ++dx)
                        for (int dy = -1; dy <= 1 && !ok; ++dy)
                            for (int dz = -1; dz <= 1 && !ok; ++dz) {
                                auto it = grid.find(pack_grid_cell(gx + dx, gy + dy, gz + dz));
                                if (it == grid.end()) continue;
                                for (int32_t q : it->second) {
                                    if ((verts[q] - m).len2() <= tol2) { ok = true; break; }
                                }
                            }
                    if (ok) ++hits;
                }
                return tested > 0 ? (static_cast<double>(hits) / tested) : 0.0;
            };

            double px0 = (std::fabs(med_x) <= diag * 0.025) ? 0.0 : med_x;
            double py0 = (std::fabs(med_y) <= diag * 0.025) ? 0.0 : med_y;
            double sx = std::max(test_axis(0, px0), test_axis(0, bmid.x));
            double px = (test_axis(0, px0) >= test_axis(0, bmid.x)) ? px0 : bmid.x;
            double sy = std::max(test_axis(1, py0), test_axis(1, bmid.y));
            double py = (test_axis(1, py0) >= test_axis(1, bmid.y)) ? py0 : bmid.y;

            if (sx >= 0.48 || sy >= 0.48) {
                is_sym = true;
                if (sy > sx + 0.06) {
                    sym_axis = 1;
                    sym_plane = py;
                } else {
                    sym_axis = 0;
                    sym_plane = px;
                }
            } else {
                // Fallback for strongly coiled creatures: narrower horizontal axis = left-right symmetry axis!
                sym_axis = (bspan.x <= bspan.y) ? 0 : 1;
                sym_plane = (sym_axis == 0) ? px0 : py0;
            }
        }

        back_long_sign = (seam_side_sign < 0.0) ? -1.0 : 1.0;
        double sum_a = 0.0; int cnt_a = 0;
        double sum_p = 0.0; int cnt_p = 0;
        for (int32_t f = 0; f < F; ++f) {
            if (face_zone[f] == 2) { sum_a += long_coord(face_center[f]); ++cnt_a; }
            else if (face_zone[f] == 1) { sum_p += long_coord(face_center[f]); ++cnt_p; }
        }
        if (cnt_a > 0 && std::fabs(sum_a / cnt_a - long_mid()) > long_span() * 0.08) {
            back_long_sign = (sum_a / cnt_a >= long_mid()) ? 1.0 : -1.0;
        } else if (cnt_p > 0 && std::fabs(sum_p / cnt_p - long_mid()) > long_span() * 0.08) {
            back_long_sign = (sum_p / cnt_p >= long_mid()) ? -1.0 : 1.0;
        }
    }

    void compute_ao_enc_sdf_mt(int n_threads, const void* cancel_tok) {
        // 1. Fast O(V + F) Laplacian vertex concavity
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
            v_occ[v] = clamp01((lap.dot(nh) / mel) * 1.55);
        }
        std::vector<double> v_occ2(V, 0.0);
        for (int32_t v = 0; v < V; ++v) {
            if (v_adj[v].empty()) { v_occ2[v] = v_occ[v]; continue; }
            double s = 0.0;
            for (const auto& nb : v_adj[v]) s += v_occ[nb.first];
            v_occ2[v] = 0.55 * v_occ[v] + 0.45 * (s / static_cast<double>(v_adj[v].size()));
        }
        v_occ.swap(v_occ2);

        // 2. Multi-threaded BVH raytraced AO + Enclosure + SDF (up to 120k faces)
        const bool do_bvh = (F <= 120000) && (use_ao || cut_internal || is_organic);
        std::vector<double> ray_ao(F, -1.0);
        if (do_bvh && !buv_internal::is_cancelled(cancel_tok)) {
            bvh.build(verts, f_off, f_idx, F);
            bvh_ready = !bvh.nodes.empty();
            if (bvh_ready) {
                int n_hemi = (F <= 12000) ? 10 : ((F <= 45000) ? 6 : 4);
                std::vector<Vec3> hemi_dirs;
                hemi_dirs.reserve(n_hemi);
                const double golden = kPi * (3.0 - std::sqrt(5.0));
                for (int i = 0; i < n_hemi; ++i) {
                    double z = 0.22 + 0.76 * ((i + 0.5) / static_cast<double>(n_hemi));
                    double r = std::sqrt(std::max(0.0, 1.0 - z * z));
                    double th = golden * i;
                    hemi_dirs.push_back({r * std::cos(th), r * std::sin(th), z});
                }
                const Vec3 cone_dirs[5] = {
                    {0.0, 0.0, 1.0}, {0.34, 0.0, 0.94}, {-0.34, 0.0, 0.94}, {0.0, 0.34, 0.94}, {0.0, -0.34, 0.94}
                };
                const double max_ao_d  = std::max(0.02, diag * 0.22);
                const double max_enc_d = std::max(0.03, diag * 0.50);
                const double max_sdf_d = std::max(0.02, diag * 0.38);
                const double eps_off   = std::max(1e-5, diag * 0.0008);
                const double inv_diag  = 1.0 / std::max(diag, 1e-6);
                const double inv_nh    = 1.0 / static_cast<double>(n_hemi);
                const bool need_sdf    = is_organic;
                const bool need_enc    = cut_internal && (F <= 80000);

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
                            Vec3 orig = face_center[f] + n * eps_off;

                            if (use_ao || need_enc) {
                                double ao_s = 0.0, enc_s = 0.0;
                                double rmax = need_enc ? max_enc_d : max_ao_d;
                                for (const auto& hd : hemi_dirs) {
                                    Vec3 rd = t1 * hd.x + t2 * hd.y + n * hd.z;
                                    double hit_d = bvh.ray_cast(orig, rd, rmax);
                                    if (hit_d > 0.0) {
                                        if (need_enc) enc_s += 1.0 - std::min(1.0, hit_d / max_enc_d) * 0.25;
                                        if (hit_d <= max_ao_d) ao_s += 1.0 - std::min(1.0, hit_d / max_ao_d) * 0.45;
                                    }
                                }
                                ray_ao[f] = clamp01(ao_s * inv_nh);
                                if (need_enc) face_enc[f] = clamp01(enc_s * inv_nh);
                            }

                            if (need_sdf) {
                                Vec3 nin = -n;
                                Vec3 oin = face_center[f] + nin * eps_off;
                                double hits[5];
                                int nh = 0;
                                int n_rays = (F <= 40000) ? 5 : 3;
                                for (int ri = 0; ri < n_rays; ++ri) {
                                    Vec3 rd = t1 * cone_dirs[ri].x + t2 * cone_dirs[ri].y + nin * cone_dirs[ri].z;
                                    double hd = bvh.ray_cast(oin, rd, max_sdf_d);
                                    if (hd > eps_off * 1.5) hits[nh++] = hd * inv_diag;
                                }
                                if (nh >= 2) {
                                    for (int a = 1; a < nh; ++a) {
                                        double kv = hits[a];
                                        int b = a - 1;
                                        while (b >= 0 && hits[b] > kv) { hits[b + 1] = hits[b]; --b; }
                                        hits[b + 1] = kv;
                                    }
                                    face_sdf[f] = hits[nh / 2];
                                } else if (nh == 1 && hits[0] <= 0.10) {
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
            raw_ao[f] = (ray_ao[f] >= 0.0) ? clamp01(0.72 * ray_ao[f] + 0.28 * geo) : geo;
        }
        std::vector<double> enc_sm(F, 0.0), sdf_sm(F, 1.0);
        for (int32_t f = 0; f < F; ++f) {
            if (f_adj[f].empty()) {
                face_ao[f] = raw_ao[f]; enc_sm[f] = face_enc[f]; sdf_sm[f] = face_sdf[f];
            } else {
                double sa = 0, se = 0, ss = 0;
                for (const auto& nb : f_adj[f]) {
                    sa += raw_ao[nb.first]; se += face_enc[nb.first]; ss += face_sdf[nb.first];
                }
                double inv_k = 1.0 / static_cast<double>(f_adj[f].size());
                face_ao[f] = 0.65 * raw_ao[f] + 0.35 * sa * inv_k;
                enc_sm[f]  = 0.72 * face_enc[f] + 0.28 * se * inv_k;
                sdf_sm[f]  = 0.65 * face_sdf[f] + 0.35 * ss * inv_k;
            }
        }
        face_enc.swap(enc_sm);
        face_sdf.swap(sdf_sm);

        for (int32_t e = 0; e < E; ++e) {
            if (!edges[e].is_manifold) continue;
            double vo = 0.5 * (v_occ[edges[e].v0] + v_occ[edges[e].v1]);
            double fao = 0.5 * (face_ao[edges[e].f0] + face_ao[edges[e].f1]);
            double dih_occ = edges[e].is_concave ? std::min(1.0, edges[e].dihedral / (kPi * 0.45)) : 0.0;
            edges[e].ao = clamp01(0.50 * fao + 0.25 * vo + 0.25 * dih_occ);
        }
    }

    inline double edge_zone_mult(int32_t e) const {
        if (!edges[e].is_manifold) return 1.0;
        uint8_t z0 = face_zone[edges[e].f0], z1 = face_zone[edges[e].f1];
        int p = (z0 == 1) + (z1 == 1);
        int a = (z0 == 2) + (z1 == 2);
        if (p == 2) return 35.0;
        if (p == 1 && a == 0) return 14.0;
        if (a == 2) return 0.04;
        if (a == 1 && p == 0) return 0.08;
        return (p == 1 && a == 1) ? 0.75 : 1.0;
    }

    inline double edge_cut_cost(int32_t e) const {
        const auto& ed = edges[e];
        double len = std::max(ed.length, 1e-6);
        double sharp_b = ed.user_sharp ? 0.14 : 1.0;
        double ang_b = 1.0 - std::min(ed.dihedral / kPi, 0.90);
        double conc_b = ed.is_concave ? 0.38 : 1.0;
        double ao_b = use_ao ? std::max(0.18, 1.0 - 0.82 * ed.ao) : 1.0;
        double zone_b = edge_zone_mult(e);
        Vec3 mid = (verts[ed.v0] + verts[ed.v1]) * 0.5;
        double side_b = 1.0 - 0.25 * back_long_sign * ((long_coord(mid) - long_mid()) / long_span());
        double bot_b = 1.0 + 0.12 * ((mid.z - bmid.z) / bspan.z);
        return std::max(1e-5, len * sharp_b * ang_b * conc_b * ao_b * zone_b * side_b * bot_b);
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

    // Fast Dijkstra shortest path on allowed internal edges with directional & symmetry-midline locking!
    std::vector<int32_t> directed_path(
        const std::vector<int32_t>& allowed_edges,
        const std::vector<int32_t>& start_verts,
        const std::vector<int32_t>& target_verts,
        bool use_pref_dir = false,
        Vec3 pref_dir = {0, 0, -1},
        Vec3 ref_center = {0, 0, 0},
        bool lock_sym = false,
        const std::vector<uint8_t>* avoid_verts = nullptr,
        int32_t* out_hit_vert = nullptr,
        double sym_strength = 22.0
    ) const {
        if (allowed_edges.empty() || start_verts.empty() || target_verts.empty()) return {};
        std::vector<uint8_t> is_target(V, 0);
        for (int32_t tv : target_verts) is_target[tv] = 1;

        std::unordered_map<int32_t, std::vector<std::pair<int32_t, int32_t>>> adj;
        adj.reserve(allowed_edges.size());
        for (int32_t e : allowed_edges) {
            adj[edges[e].v0].push_back({edges[e].v1, e});
            adj[edges[e].v1].push_back({edges[e].v0, e});
        }

        Vec3 phat = use_pref_dir ? pref_dir.normalized() : Vec3{0, 0, 0};
        double norm_d = std::max(diag * 0.25, 1e-4);
        double inv_ss = 1.0 / std::max(sym_span(), 1e-4);

        auto edge_w = [&](int32_t e) -> double {
            const auto& ed = edges[e];
            double w = std::max(ed.length, 1e-6) * edge_zone_mult(e);
            Vec3 mid = (verts[ed.v0] + verts[ed.v1]) * 0.5;
            if (use_pref_dir) {
                double pr = (mid - ref_center).dot(phat) / norm_d;
                w *= (pr < 0.0) ? (4.5 + 8.0 * std::fabs(pr)) : std::max(0.28, 1.0 - 0.56 * std::min(1.2, pr));
            }
            if (lock_sym) {
                double sdev = std::fabs(sym_coord(mid) - sym_plane) * inv_ss;
                w *= 1.0 + sym_strength * sdev;
            }
            if (use_ao) {
                w *= std::max(0.45, 1.0 - 0.55 * ed.ao);
            }
            if (avoid_verts && ((*avoid_verts)[ed.v0] || (*avoid_verts)[ed.v1])) {
                w *= 18.0;
            }
            return std::max(1e-5, w);
        };

        using QItem = std::pair<double, int32_t>;
        std::priority_queue<QItem, std::vector<QItem>, std::greater<QItem>> pq;
        std::unordered_map<int32_t, double> dist;
        std::unordered_map<int32_t, std::pair<int32_t, int32_t>> prev;
        dist.reserve(allowed_edges.size());
        prev.reserve(allowed_edges.size());

        for (int32_t sv : start_verts) {
            dist[sv] = 0.0;
            pq.push({0.0, sv});
        }

        int32_t hit_v = -1;
        while (!pq.empty()) {
            auto [d, u] = pq.top();
            pq.pop();
            auto dit = dist.find(u);
            if (dit != dist.end() && d > dit->second + 1e-12) continue;
            if (is_target[u] && prev.find(u) != prev.end()) {
                hit_v = u;
                break;
            }
            auto ait = adj.find(u);
            if (ait == adj.end()) continue;
            for (const auto& [nv, e] : ait->second) {
                double nd = d + edge_w(e);
                auto nit = dist.find(nv);
                if (nit == dist.end() || nd < nit->second) {
                    dist[nv] = nd;
                    prev[nv] = {u, e};
                    pq.push({nd, nv});
                }
            }
        }
        if (out_hit_vert) *out_hit_vert = hit_v;
        if (hit_v < 0) return {};

        std::vector<int32_t> path;
        int32_t cur = hit_v;
        while (true) {
            auto pit = prev.find(cur);
            if (pit == prev.end()) break;
            path.push_back(pit->second.second);
            cur = pit->second.first;
        }
        return path;
    }

    std::vector<double> geodesic_from_verts(const std::vector<int32_t>& seeds, std::vector<int32_t>* out_owner = nullptr) const {
        std::vector<double> dist(V, std::numeric_limits<double>::infinity());
        if (out_owner) out_owner->assign(V, -1);
        using QItem = std::pair<double, int32_t>;
        std::priority_queue<QItem, std::vector<QItem>, std::greater<QItem>> pq;
        for (int32_t i = 0; i < static_cast<int32_t>(seeds.size()); ++i) {
            int32_t sv = seeds[i];
            if (sv >= 0 && sv < V) {
                dist[sv] = 0.0;
                if (out_owner) (*out_owner)[sv] = i;
                pq.push({0.0, sv});
            }
        }
        while (!pq.empty()) {
            auto [d, u] = pq.top();
            pq.pop();
            if (d > dist[u] + 1e-12) continue;
            int32_t own = out_owner ? (*out_owner)[u] : -1;
            for (const auto& [nv, e] : v_adj[u]) {
                double nd = d + edges[e].length;
                if (nd < dist[nv]) {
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

    // Fast spatial-hash mirror lookup for symmetric Left/Right appendages & eyes!
    std::vector<int32_t> mirror_faces_across_sym(
        const std::vector<int32_t>& src_faces,
        const std::unordered_map<uint64_t, std::vector<int32_t>>& fgrid,
        double inv_cell,
        double tol2
    ) const {
        std::vector<uint8_t> seen(F, 0);
        std::vector<int32_t> out;
        out.reserve(src_faces.size());
        for (int32_t f : src_faces) {
            Vec3 m = mirror_pt(face_center[f]);
            int gx = static_cast<int>(std::floor(m.x * inv_cell));
            int gy = static_cast<int>(std::floor(m.y * inv_cell));
            int gz = static_cast<int>(std::floor(m.z * inv_cell));
            int32_t best_f = -1;
            double best_d2 = tol2;
            for (int dx = -1; dx <= 1; ++dx)
                for (int dy = -1; dy <= 1; ++dy)
                    for (int dz = -1; dz <= 1; ++dz) {
                        auto it = fgrid.find(pack_grid_cell(gx + dx, gy + dy, gz + dz));
                        if (it == fgrid.end()) continue;
                        for (int32_t cand : it->second) {
                            double d2 = (face_center[cand] - m).len2();
                            if (d2 < best_d2) { best_d2 = d2; best_f = cand; }
                        }
                    }
            if (best_f >= 0 && !seen[best_f] && face_zone[best_f] != 1) {
                seen[best_f] = 1;
                out.push_back(best_f);
            }
        }
        return out;
    }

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

        int32_t seed_f = comp[0];
        double best_l = 1e30;
        for (int32_t f : comp) {
            double lv = back_long_sign * long_coord(face_center[f]);
            if (lv < best_l) { best_l = lv; seed_f = f; }
        }

        std::vector<uint8_t> in_tree(F, 0);
        std::vector<uint8_t> in_dual(E, 0);
        using QItem = std::pair<double, std::pair<int32_t, int32_t>>;
        std::priority_queue<QItem, std::vector<QItem>, std::greater<QItem>> pq;
        in_tree[seed_f] = 1;
        for (const auto& [nb, e] : f_adj[seed_f]) {
            if (is_int[e] && in_c[nb]) pq.push({-edge_cut_cost(e), {e, nb}});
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
                    pq.push({-edge_cut_cost(ne), {ne, nb2}});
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

    bool apply_clamshell_split(
        const std::vector<int32_t>& comp,
        const std::vector<int32_t>& internal_edges,
        const Vec3& split_n,
        std::vector<uint8_t>& cuts
    ) const {
        if (comp.size() < 24 || internal_edges.empty()) return false;
        std::vector<uint8_t> in_c(F, 0);
        for (int32_t f : comp) in_c[f] = 1;

        Vec3 nh = split_n.normalized();
        std::vector<double> sc(F, 0.0);
        for (int32_t f : comp) sc[f] = face_normal[f].dot(nh);
        for (int p = 0; p < 2; ++p) {
            std::vector<double> nxt = sc;
            for (int32_t f : comp) {
                double s = 0.0; int cnt = 0;
                for (const auto& [nb, e] : f_adj[f]) {
                    if (in_c[nb] && !cuts[e]) { s += sc[nb]; ++cnt; }
                }
                if (cnt > 0) nxt[f] = 0.55 * sc[f] + 0.45 * (s / cnt);
            }
            sc.swap(nxt);
        }

        std::vector<uint8_t> side_pos(F, 0);
        for (int32_t f : comp) side_pos[f] = (sc[f] >= 0.0) ? 1 : 0;

        auto largest_cc = [&](uint8_t target_val) {
            std::vector<uint8_t> vis(F, 0);
            std::vector<int32_t> best;
            std::vector<int32_t> q;
            for (int32_t f0 : comp) {
                if (vis[f0] || side_pos[f0] != target_val) continue;
                q.clear(); q.push_back(f0); vis[f0] = 1;
                for (size_t i = 0; i < q.size(); ++i) {
                    for (const auto& [nb, e] : f_adj[q[i]]) {
                        if (in_c[nb] && !cuts[e] && !vis[nb] && side_pos[nb] == target_val) {
                            vis[nb] = 1; q.push_back(nb);
                        }
                    }
                }
                if (q.size() > best.size()) best = q;
            }
            return best;
        };

        auto mp = largest_cc(1);
        auto mn = largest_cc(0);
        if (mp.empty() || mn.empty()) return false;

        std::vector<uint8_t> assigned(F, 0);
        for (int32_t f : mp) { side_pos[f] = 1; assigned[f] = 1; }
        for (int32_t f : mn) { side_pos[f] = 0; assigned[f] = 1; }
        for (int pass = 0; pass < 6; ++pass) {
            bool moved = false;
            for (int32_t f : comp) {
                if (assigned[f]) continue;
                int np = 0, nn = 0;
                for (const auto& [nb, e] : f_adj[f]) {
                    if (in_c[nb] && !cuts[e] && assigned[nb]) {
                        if (side_pos[nb]) ++np; else ++nn;
                    }
                }
                if (np + nn > 0) {
                    side_pos[f] = (np >= nn) ? 1 : 0;
                    assigned[f] = 1;
                    moved = true;
                }
            }
            if (!moved) break;
        }
        std::vector<uint8_t> blocked(F, 1);
        for (int32_t f : comp) blocked[f] = 0;
        smooth_region(side_pos, blocked, 1);

        double comp_a = 0.0, pos_a = 0.0;
        for (int32_t f : comp) {
            comp_a += face_area[f];
            if (side_pos[f]) pos_a += face_area[f];
        }
        double frac = pos_a / std::max(comp_a, 1e-10);
        if (frac < 0.16 || frac > 0.84) return false;

        int added = 0;
        for (int32_t e : internal_edges) {
            int32_t f0 = edges[e].f0, f1 = edges[e].f1;
            if (in_c[f0] && in_c[f1] && side_pos[f0] != side_pos[f1]) {
                cuts[e] = 1;
                ++added;
            }
        }
        return added > 0;
    }

    void heal_micro_scraps(std::vector<uint8_t>& cuts, const std::vector<uint8_t>& protected_charts) const {
        for (int round = 0; round < 4; ++round) {
            auto charts = charts_from_cuts(cuts);
            if (charts.size() <= 2) break;
            std::vector<int32_t> fc(F, -1);
            for (int32_t ci = 0; ci < static_cast<int32_t>(charts.size()); ++ci) {
                for (int32_t f : charts[ci]) fc[f] = ci;
            }
            bool healed = false;
            for (int32_t ci = 0; ci < static_cast<int32_t>(charts.size()); ++ci) {
                const auto& ch = charts[ci];
                bool is_prot = false;
                for (int32_t f : ch) if (protected_charts[f]) { is_prot = true; break; }
                if (is_prot) continue;
                double ca = 0.0;
                for (int32_t f : ch) ca += face_area[f];
                const size_t max_micro_f = static_cast<size_t>(std::max<int32_t>(36, std::min<int32_t>(160, F / 140)));
                bool is_micro = (ch.size() < max_micro_f && ca < total_area * 0.0045);
                if (!is_micro) continue;
                std::unordered_map<int32_t, std::vector<int32_t>> nb_es;
                for (int32_t f : ch) {
                    for (const auto& [nb, e] : f_adj[f]) {
                        if (fc[nb] != ci && cuts[e]) nb_es[fc[nb]].push_back(e);
                    }
                }
                if (nb_es.empty()) continue;
                int32_t best_nc = -1; size_t best_cnt = 0;
                for (const auto& kv : nb_es) {
                    if (kv.second.size() > best_cnt) { best_cnt = kv.second.size(); best_nc = kv.first; }
                }
                if (best_nc >= 0) {
                    for (int32_t e : nb_es[best_nc]) cuts[e] = 0;
                    healed = true;
                }
            }
            if (!healed) break;
        }
    }

    // ========================================================================
    // SYMMETRIC EYEBALL / EYE-SOCKET DETACHMENT (Dogs, Cats, Humans, Dragons)
    // ========================================================================
    void detach_symmetric_eyes(
        std::vector<uint8_t>& cuts,
        std::vector<uint8_t>& protected_eyes,
        const std::vector<uint8_t>& claimed_faces,
        const std::unordered_map<uint64_t, std::vector<int32_t>>& fgrid,
        double inv_cell,
        double tol2,
        int32_t& out_appendages
    ) const {
        if (!is_sym || F < 400) return;

        // Build eyelid-crease barrier mask: concave eyelid rim around spherical cornea
        const double dih_strong = 17.0 * kPi / 180.0;
        const double dih_med    = 9.0 * kPi / 180.0;
        std::vector<uint8_t> barrier(E, 0);
        for (int32_t e = 0; e < E; ++e) {
            if (!edges[e].is_manifold) continue;
            if (cuts[e]) { barrier[e] = 1; continue; }
            if ((edges[e].is_concave && (edges[e].dihedral >= dih_strong || edges[e].ao >= 0.26)) ||
                (edges[e].ao >= 0.36 && edges[e].dihedral >= dih_med) ||
                edges[e].ao >= 0.50) {
                barrier[e] = 1;
            }
        }

        // Find compact, convex, upper-head components enclosed by eyelid crease barriers
        struct EyeCand {
            std::vector<int32_t> faces;
            Vec3 cen;
            double area = 0.0;
            double area_frac = 0.0;
            double score = 0.0;
        };
        std::vector<EyeCand> cands;
        std::vector<uint8_t> vis(F, 0);
        std::vector<int32_t> q;

        for (int32_t f0 = 0; f0 < F; ++f0) {
            if (vis[f0] || claimed_faces[f0] || face_zone[f0] == 1) continue;
            // Eyes live in the upper 60% of the creature!
            if (face_center[f0].z < bmin.z + bspan.z * 0.40) continue;
            q.clear();
            q.push_back(f0);
            vis[f0] = 1;
            bool aborted = false;
            int32_t max_eye_f = std::max(40, std::min(1800, F / 16));
            for (size_t qi = 0; qi < q.size(); ++qi) {
                int32_t cf = q[qi];
                for (const auto& [nb, e] : f_adj[cf]) {
                    if (barrier[e] || vis[nb]) continue;
                    if (claimed_faces[nb] || face_zone[nb] == 1) { aborted = true; break; }
                    vis[nb] = 1;
                    q.push_back(nb);
                    if (static_cast<int32_t>(q.size()) > max_eye_f) { aborted = true; break; }
                }
                if (aborted) break;
            }
            if (aborted || q.size() < 6) continue;

            double ca = 0.0;
            Vec3 cen{0, 0, 0}, an{0, 0, 0};
            for (int32_t f : q) {
                double fa = std::max(face_area[f], 1e-10);
                ca += fa;
                cen += face_center[f] * fa;
                an += face_normal[f] * fa;
            }
            double af = ca / std::max(total_area, 1e-10);
            if (af < 0.00025 || af > 0.018) continue;
            cen = cen * (1.0 / std::max(ca, 1e-10));

            // Must be strictly off the symmetry midline (Left or Right eye!)
            double sym_off = std::fabs(sym_coord(cen) - sym_plane);
            if (sym_off < sym_span() * 0.030) continue;

            // Outward convex dome (cornea), NOT an inward dark hole
            double avg_cos = an.len() / std::max(ca, 1e-10);
            if (avg_cos < 0.42) continue;

            // Border perimeter, circularity, and crease AO check
            std::vector<uint8_t> in_q(F, 0);
            for (int32_t f : q) in_q[f] = 1;
            double perim = 0.0, b_ao = 0.0, b_dih = 0.0;
            int b_cnt = 0;
            for (int32_t f : q) {
                for (const auto& [nb, e] : f_adj[f]) {
                    if (!in_q[nb]) {
                        perim += edges[e].length;
                        b_ao += edges[e].ao;
                        b_dih += edges[e].dihedral;
                        ++b_cnt;
                    }
                }
            }
            if (b_cnt < 5 || perim <= 1e-6) continue;
            double circ = (4.0 * kPi * ca) / std::max(perim * perim, 1e-10);
            if (circ < 0.35) continue; // rejects long thin wrinkles!
            double mean_bao = b_ao / b_cnt;
            double mean_bdih = b_dih / b_cnt;
            if (mean_bao < 0.22 && mean_bdih < 14.0 * kPi / 180.0) continue;

            EyeCand ec;
            ec.faces = q;
            ec.cen = cen;
            ec.area = ca;
            ec.area_frac = af;
            ec.score = std::min(1.5, circ) * (0.6 + mean_bao * 1.4 + std::min(1.0, mean_bdih / 0.7) * 0.7) * avg_cos;
            cands.push_back(std::move(ec));
        }

        if (cands.size() < 2) return;

        // Match ONLY true symmetric Left/Right pairs (highest-scoring pair = the 2 eyes!)
        int best_i = -1, best_j = -1;
        double best_pair_sc = -1e18;
        for (size_t i = 0; i < cands.size(); ++i) {
            double si = sym_coord(cands[i].cen) - sym_plane;
            Vec3 mi = mirror_pt(cands[i].cen);
            for (size_t j = i + 1; j < cands.size(); ++j) {
                double sj = sym_coord(cands[j].cen) - sym_plane;
                if (si * sj >= 0.0) continue; // must be opposite sides of symmetry plane!
                double md = (cands[j].cen - mi).len();
                if (md > diag * 0.085) continue;
                double ar = std::max(cands[i].area, cands[j].area) / std::max(std::min(cands[i].area, cands[j].area), 1e-10);
                if (ar > 2.4) continue;
                double psc = (cands[i].score + cands[j].score) * (1.0 - 0.5 * (md / (diag * 0.085)));
                if (psc > best_pair_sc) {
                    best_pair_sc = psc;
                    best_i = static_cast<int>(i);
                    best_j = static_cast<int>(j);
                }
            }
        }

        auto apply_eye_cut = [&](const std::vector<int32_t>& efaces) {
            std::vector<uint8_t> reg(F, 0);
            for (int32_t f : efaces) reg[f] = 1;
            std::vector<uint8_t> no_b(F, 0);
            smooth_region(reg, no_b, 1);
            auto clean = clean_connected_region(reg, efaces[0], no_b);
            if (clean.size() < 6) return;
            for (int32_t f : clean) {
                protected_eyes[f] = 1;
                for (const auto& [nb, e] : f_adj[f]) {
                    if (!reg[nb]) cuts[e] = 1;
                }
            }
            ++out_appendages;
        };

        if (best_i >= 0 && best_j >= 0) {
            apply_eye_cut(cands[best_i].faces);
            apply_eye_cut(cands[best_j].faces);
        } else {
            // Fallback: if only 1 eye passed barrier cleanly (e.g. slight asymmetry), mirror it!
            std::sort(cands.begin(), cands.end(), [](const EyeCand& a, const EyeCand& b) { return a.score > b.score; });
            if (!cands.empty() && cands[0].score >= 0.85) {
                auto mf = mirror_faces_across_sym(cands[0].faces, fgrid, inv_cell, tol2);
                if (mf.size() >= cands[0].faces.size() / 2) {
                    apply_eye_cut(cands[0].faces);
                    apply_eye_cut(mf);
                }
            }
        }
    }

    // ========================================================================
    // UNIVERSAL ORGANIC CREATURE & APPENDAGE DECOMPOSITION (BIPED / QUADRUPED / DRAGON)
    // ========================================================================
    void compute_organic_seams(
        const BuvUnwrapConfig& cfg,
        std::vector<uint8_t>& cuts,
        int32_t& out_creature_type,
        int32_t& out_appendages,
        const void* cancel_tok
    ) const {
        out_creature_type = 1; // organic simple
        out_appendages = 0;

        const bool split_distal = (cfg.flags & BUV_UFLAG_SPLIT_DISTAL) != 0;
        const bool mid_limb     = (cfg.flags & BUV_UFLAG_MID_LIMB) != 0;
        const bool back_spine   = (cfg.flags & BUV_UFLAG_BACK_SPINE) != 0;
        const bool crown_t      = (cfg.flags & BUV_UFLAG_CROWN_T) != 0;
        const bool detach_parts = (cfg.flags & BUV_UFLAG_DETACH_PARTS) != 0;

        // Build face spatial hash once for fast exact Left/Right symmetry mirroring!
        double m_tol = std::max(1e-4, diag * 0.038);
        double inv_cell = 1.0 / m_tol;
        double tol2 = m_tol * m_tol;
        std::unordered_map<uint64_t, std::vector<int32_t>> fgrid;
        if (is_sym) {
            fgrid.reserve(F);
            for (int32_t f = 0; f < F; ++f) {
                const Vec3& c = face_center[f];
                fgrid[pack_grid_cell(
                    static_cast<int>(std::floor(c.x * inv_cell)),
                    static_cast<int>(std::floor(c.y * inv_cell)),
                    static_cast<int>(std::floor(c.z * inv_cell))
                )].push_back(f);
            }
        }

        // 1. Find Core Torso Vertex (thickest SDF region closest to mesh centroid)
        std::vector<double> v_sdf(V, 1.0);
        for (int32_t v = 0; v < V; ++v) {
            if (v_faces[v].empty()) continue;
            double s = 0.0;
            for (int32_t f : v_faces[v]) s += face_sdf[f];
            v_sdf[v] = s / static_cast<double>(v_faces[v].size());
        }
        Vec3 area_cen{0, 0, 0};
        for (int32_t f = 0; f < F; ++f) area_cen += face_center[f] * face_area[f];
        if (total_area > 1e-10) area_cen = area_cen * (1.0 / total_area);
        else area_cen = bmid;

        int32_t v_core = 0;
        double best_core_sc = -1e30;
        for (int32_t v = 0; v < V; ++v) {
            double d_norm = (verts[v] - area_cen).len() / diag;
            double sc = v_sdf[v] * 1.15 - d_norm * 1.45;
            if (sc > best_core_sc) { best_core_sc = sc; v_core = v; }
        }

        // 2. Geodesic distance from torso core -> Discover ALL Extremities (Head, Legs, Arms, Tail, Wings, Ears!)
        auto g_core = geodesic_from_verts({v_core});
        double max_g = 0.0;
        for (double d : g_core) if (std::isfinite(d) && d > max_g) max_g = d;
        if (max_g <= 1e-6) return;

        std::vector<std::pair<double, int32_t>> local_max;
        const double min_tip_g = max_g * 0.34;
        std::vector<int32_t> ring_vis;
        std::vector<int32_t> vis_stamp(V, 0);
        int32_t cur_stamp = 0;

        for (int32_t v = 0; v < V; ++v) {
            double dv = g_core[v];
            if (!std::isfinite(dv) || dv < min_tip_g) continue;
            ++cur_stamp;
            ring_vis.clear();
            ring_vis.push_back(v);
            vis_stamp[v] = cur_stamp;
            size_t r_start = 0;
            bool is_max = true;
            for (int ring = 0; ring < 3 && is_max; ++ring) {
                size_t r_end = ring_vis.size();
                for (size_t i = r_start; i < r_end && is_max; ++i) {
                    for (const auto& [nb, e] : v_adj[ring_vis[i]]) {
                        if (vis_stamp[nb] != cur_stamp) {
                            vis_stamp[nb] = cur_stamp;
                            if (g_core[nb] > dv + 1e-6) { is_max = false; break; }
                            ring_vis.push_back(nb);
                        }
                    }
                }
                r_start = r_end;
            }
            if (is_max) local_max.push_back({dv, v});
        }
        std::sort(local_max.begin(), local_max.end(), [](const auto& a, const auto& b) { return a.first > b.first; });

        const double min_core_euc = diag * 0.22;
        const double same_sep2 = (diag * 0.14) * (diag * 0.14);
        const double opp_sep2  = (diag * 0.05) * (diag * 0.05);
        std::vector<int32_t> tips;
        for (const auto& [dv, tv] : local_max) {
            if (tips.size() >= 14) break;
            if ((verts[tv] - verts[v_core]).len() < min_core_euc) continue;
            double dxt = sym_coord(verts[tv]) - sym_plane;
            bool clash = false;
            for (int32_t ex : tips) {
                double dxe = sym_coord(verts[ex]) - sym_plane;
                bool opp = is_sym && (dxt * dxe < 0.0) && (std::fabs(dxt) > diag * 0.025) && (std::fabs(dxe) > diag * 0.025);
                if ((verts[tv] - verts[ex]).len2() < (opp ? opp_sep2 : same_sep2)) { clash = true; break; }
            }
            if (!clash) tips.push_back(tv);
        }

        // Classify Body Plan: Biped (2) vs Quadruped/Dragon (3) vs Simple Organic (1)
        const bool is_branched = (tips.size() >= 4 && F >= 200);
        if (is_branched) {
            int low_tips = 0, high_mid_tips = 0;
            for (int32_t tv : tips) {
                double zn = (verts[tv].z - bmin.z) / bspan.z;
                double sn = std::fabs(sym_coord(verts[tv]) - sym_plane) / sym_span();
                if (zn <= 0.24) ++low_tips;
                if (zn >= 0.80 && sn <= 0.20) ++high_mid_tips;
            }
            double min_horiz = std::min(bspan.x, bspan.y);
            double max_horiz = std::max(bspan.x, bspan.y);
            if (low_tips <= 2 && high_mid_tips >= 1 && tips.size() <= 6 &&
                bspan.z >= min_horiz * 1.60 && bspan.z >= max_horiz * 0.85) {
                out_creature_type = 2;
            } else {
                out_creature_type = 3;
            }
        }

        // 3. Universal Topology-Agnostic Iso-Geodesic Appendage Collar Decomposition (with exact X-Symmetry Mirroring!)
        std::vector<uint8_t> claimed_faces(F, 0);
        std::vector<uint8_t> protected_small(F, 0);

        if (is_branched && !buv_internal::is_cancelled(cancel_tok)) {
            std::vector<int32_t> vor_seeds = tips;
            vor_seeds.push_back(v_core);
            std::vector<int32_t> v_owner;
            auto d_tip = geodesic_from_verts(vor_seeds, &v_owner);

            std::vector<uint8_t> reg_buf(F, 0);
            std::vector<uint8_t> best_reg(F, 0);
            std::vector<uint8_t> best_distal(F, 0);

            for (int32_t ti = 0; ti < static_cast<int32_t>(tips.size()); ++ti) {
                if (buv_internal::is_cancelled(cancel_tok)) break;
                int32_t tv = tips[ti];
                if (v_faces[tv].empty()) continue;
                int32_t tip_f = v_faces[tv][0];
                if (claimed_faces[tip_f]) continue;

                double reach = 0.0;
                int32_t vor_faces = 0;
                std::vector<double> f_dt(F, std::numeric_limits<double>::infinity());
                for (int32_t f = 0; f < F; ++f) {
                    if (claimed_faces[f] || face_zone[f] == 1) continue;
                    int32_t s = f_off[f], en = f_off[f + 1];
                    int own_cnt = 0;
                    double dsum = 0.0;
                    for (int32_t k = s; k < en; ++k) {
                        int32_t vi = f_idx[k];
                        if (v_owner[vi] == ti) ++own_cnt;
                        dsum += d_tip[vi];
                    }
                    if (own_cnt * 2 >= (en - s)) {
                        double fd = dsum / static_cast<double>(en - s);
                        f_dt[f] = fd;
                        if (fd > reach) reach = fd;
                        ++vor_faces;
                    }
                }
                if (vor_faces < 10 || reach <= 1e-5) continue;

                const int kLevels = (F > 30000) ? 14 : 24;
                struct LevelMetric {
                    double frac = 0.0, area = 0.0, area_frac = 0.0, perim = 0.0;
                    double constr = 0.0, mean_ao = 0.0, conc_frac = 0.0, score = -1e18, lvl_d = 0.0;
                    int32_t fcnt = 0;
                };
                std::vector<LevelMetric> lms;
                lms.reserve(kLevels);

                double min_perim_seen = 1e30;
                double max_af = (out_creature_type == 3) ? 0.24 : 0.28;

                for (int li = 3; li < kLevels; ++li) {
                    double frac = static_cast<double>(li) / static_cast<double>(kLevels);
                    double thr = reach * frac;
                    std::fill(reg_buf.begin(), reg_buf.end(), 0);
                    std::vector<int32_t> q;
                    if (f_dt[tip_f] > thr) continue;
                    q.push_back(tip_f);
                    reg_buf[tip_f] = 1;
                    double reg_a = 0.0;
                    for (size_t qi = 0; qi < q.size(); ++qi) {
                        int32_t cf = q[qi];
                        reg_a += face_area[cf];
                        for (const auto& [nb, e] : f_adj[cf]) {
                            if (!reg_buf[nb] && !claimed_faces[nb] && face_zone[nb] != 1 && f_dt[nb] <= thr) {
                                reg_buf[nb] = 1;
                                q.push_back(nb);
                            }
                        }
                    }
                    double af = reg_a / std::max(total_area, 1e-10);
                    if (q.size() < 8 || af < 0.004 || af > max_af) continue;

                    double perim = 0.0, ao_s = 0.0;
                    int be_cnt = 0, conc_cnt = 0;
                    for (int32_t cf : q) {
                        for (const auto& [nb, e] : f_adj[cf]) {
                            if (!reg_buf[nb]) {
                                perim += edges[e].length;
                                ao_s += edges[e].ao;
                                if (edges[e].is_concave || edges[e].dihedral >= 12.0 * kPi / 180.0) ++conc_cnt;
                                ++be_cnt;
                            }
                        }
                    }
                    if (be_cnt < 4 || perim <= 1e-6 || perim > diag * 0.65) continue;
                    double constr = (4.0 * kPi * reg_a) / std::max(perim * perim, 1e-10);
                    if (constr < 1.15) continue;

                    min_perim_seen = std::min(min_perim_seen, perim);
                    LevelMetric lm;
                    lm.frac = frac; lm.area = reg_a; lm.area_frac = af; lm.perim = perim;
                    lm.constr = constr;
                    lm.mean_ao = ao_s / static_cast<double>(be_cnt);
                    lm.conc_frac = static_cast<double>(conc_cnt) / static_cast<double>(be_cnt);
                    lm.fcnt = static_cast<int32_t>(q.size());
                    lm.lvl_d = thr;
                    lm.score = std::min(4.0, constr)
                             * (0.55 + 0.70 * frac)
                             * (0.75 + 0.85 * lm.mean_ao + 0.45 * lm.conc_frac);
                    lms.push_back(lm);
                }

                if (lms.empty()) continue;

                int best_li = -1;
                double best_sc = -1e18;
                for (int i = 0; i < static_cast<int>(lms.size()); ++i) {
                    if (lms[i].perim > min_perim_seen * 2.15 && i > 0) continue;
                    if (lms[i].score > best_sc) { best_sc = lms[i].score; best_li = i; }
                }
                if (best_li < 0) best_li = static_cast<int>(lms.size()) - 1;

                std::fill(best_reg.begin(), best_reg.end(), 0);
                double thr_best = lms[best_li].lvl_d;
                std::vector<int32_t> q;
                q.push_back(tip_f);
                best_reg[tip_f] = 1;
                for (size_t qi = 0; qi < q.size(); ++qi) {
                    for (const auto& [nb, e] : f_adj[q[qi]]) {
                        if (!best_reg[nb] && !claimed_faces[nb] && face_zone[nb] != 1 && f_dt[nb] <= thr_best) {
                            best_reg[nb] = 1;
                            q.push_back(nb);
                        }
                    }
                }
                smooth_region(best_reg, claimed_faces, 3);
                auto clean_faces = clean_connected_region(best_reg, tip_f, claimed_faces);
                if (clean_faces.size() < 8) continue;

                double clean_a = 0.0;
                Vec3 clean_cen{0, 0, 0};
                for (int32_t f : clean_faces) {
                    clean_a += face_area[f];
                    clean_cen += face_center[f] * face_area[f];
                }
                if (clean_a > 1e-10) clean_cen = clean_cen * (1.0 / clean_a);
                double clean_af = clean_a / std::max(total_area, 1e-10);
                if (clean_af < 0.004 || clean_af > max_af + 0.03) continue;

                int root_edges = 0;
                for (int32_t f : clean_faces) {
                    claimed_faces[f] = 1;
                    for (const auto& [nb, e] : f_adj[f]) {
                        if (!best_reg[nb]) { cuts[e] = 1; ++root_edges; }
                    }
                }
                if (root_edges < 4) continue;
                ++out_appendages;

                // Mirror off-center appendage immediately across symmetry plane so Left & Right legs/ears/wings match 100%!
                if (is_sym && std::fabs(sym_coord(clean_cen) - sym_plane) > sym_span() * 0.08) {
                    auto m_raw = mirror_faces_across_sym(clean_faces, fgrid, inv_cell, tol2);
                    int32_t overlap_c = 0;
                    for (int32_t f : m_raw) if (claimed_faces[f]) ++overlap_c;
                    if (m_raw.size() >= clean_faces.size() * 55 / 100 && overlap_c < static_cast<int32_t>(m_raw.size()) / 3) {
                        std::vector<uint8_t> m_reg(F, 0);
                        int32_t m_seed = -1;
                        for (int32_t f : m_raw) {
                            if (!claimed_faces[f]) { m_reg[f] = 1; if (m_seed < 0) m_seed = f; }
                        }
                        if (m_seed >= 0) {
                            smooth_region(m_reg, claimed_faces, 3);
                            auto m_clean = clean_connected_region(m_reg, m_seed, claimed_faces);
                            if (m_clean.size() >= 8) {
                                for (int32_t f : m_clean) {
                                    claimed_faces[f] = 1;
                                    for (const auto& [nb, e] : f_adj[f]) {
                                        if (!m_reg[nb]) cuts[e] = 1;
                                    }
                                }
                                ++out_appendages;
                            }
                        }
                    }
                }

                // Distal wrist/ankle cuts ONLY on Bipeds (out_creature_type == 2)!
                // On Quadrupeds/Dragons (out_creature_type == 3), skipping distal cuts eliminates extra
                // mid-tail rings and extra jagged hind-leg/paw seams!
                const bool do_sub_distal = split_distal && (out_creature_type == 2);
                const bool do_sub_mid    = mid_limb && (out_creature_type == 2);
                if ((do_sub_distal || do_sub_mid) && lms[best_li].constr >= 2.2 && clean_af >= 0.025) {
                    auto add_sub_cut = [&](double sub_lo, double sub_hi) {
                        int sub_li = -1;
                        double min_p = 1e30;
                        for (int i = 0; i < best_li; ++i) {
                            double rel_f = lms[i].frac / std::max(lms[best_li].frac, 1e-4);
                            if (rel_f >= sub_lo && rel_f <= sub_hi && lms[i].area_frac >= 0.004) {
                                if (lms[i].perim < min_p) { min_p = lms[i].perim; sub_li = i; }
                            }
                        }
                        if (sub_li < 0) return;
                        std::fill(best_distal.begin(), best_distal.end(), 0);
                        std::vector<uint8_t> outside_root(F, 1);
                        for (int32_t f : clean_faces) outside_root[f] = 0;
                        double thr_s = lms[sub_li].lvl_d;
                        std::vector<int32_t> sq;
                        sq.push_back(tip_f);
                        best_distal[tip_f] = 1;
                        for (size_t qi = 0; qi < sq.size(); ++qi) {
                            for (const auto& [nb, e] : f_adj[sq[qi]]) {
                                if (!best_distal[nb] && !outside_root[nb] && f_dt[nb] <= thr_s) {
                                    best_distal[nb] = 1;
                                    sq.push_back(nb);
                                }
                            }
                        }
                        smooth_region(best_distal, outside_root, 2);
                        auto sub_faces = clean_connected_region(best_distal, tip_f, outside_root);
                        if (sub_faces.size() >= 6 && sub_faces.size() + 6 < clean_faces.size()) {
                            for (int32_t f : sub_faces) {
                                for (const auto& [nb, e] : f_adj[f]) {
                                    if (!outside_root[nb] && !best_distal[nb]) cuts[e] = 1;
                                }
                            }
                            ++out_appendages;
                        }
                    };
                    if (do_sub_distal) add_sub_cut(0.18, 0.36);
                    if (do_sub_mid)    add_sub_cut(0.45, 0.62);
                }
            }
        }

        // 4. Internal Cavities (Mouth Bag / Deep Recessed Pockets) when CUT_INTERNAL is ON & BVH ran
        if (cut_internal && bvh_ready && !buv_internal::is_cancelled(cancel_tok)) {
            const double enc_thr = 0.66;
            std::vector<uint8_t> cand_f(F, 0);
            for (int32_t f = 0; f < F; ++f) {
                if (face_enc[f] >= enc_thr && face_zone[f] != 1) cand_f[f] = 1;
            }
            std::vector<uint8_t> vis_c(F, 0);
            std::vector<uint8_t> no_block(F, 0);
            for (int32_t f0 = 0; f0 < F; ++f0) {
                if (!cand_f[f0] || vis_c[f0]) continue;
                std::vector<int32_t> q;
                q.push_back(f0); vis_c[f0] = 1;
                for (size_t i = 0; i < q.size(); ++i) {
                    for (const auto& [nb, e] : f_adj[q[i]]) {
                        if (cand_f[nb] && !vis_c[nb]) { vis_c[nb] = 1; q.push_back(nb); }
                    }
                }
                if (q.size() < 6) continue;
                std::vector<uint8_t> creg(F, 0);
                for (int32_t f : q) creg[f] = 1;
                smooth_region(creg, no_block, 2);
                auto cf = clean_connected_region(creg, f0, no_block);
                double ca = 0.0, enc_s = 0.0, perim = 0.0;
                for (int32_t f : cf) {
                    ca += face_area[f]; enc_s += face_enc[f];
                    for (const auto& [nb, e] : f_adj[f]) if (!creg[nb]) perim += edges[e].length;
                }
                double af = ca / std::max(total_area, 1e-10);
                double constr = (4.0 * kPi * ca) / std::max(perim * perim, 1e-10);
                if (af >= 0.002 && af <= 0.16 && (enc_s / cf.size()) >= 0.68 && constr >= 1.25) {
                    for (int32_t f : cf) {
                        claimed_faces[f] = 1;
                        for (const auto& [nb, e] : f_adj[f]) if (!creg[nb]) cuts[e] = 1;
                    }
                }
            }
        }

        // 4b. Symmetric Eye Detachment (separate eyeballs cleanly along eyelid crease!)
        if ((use_ao || cut_internal) && !buv_internal::is_cancelled(cancel_tok)) {
            detach_symmetric_eyes(cuts, protected_small, claimed_faces, fgrid, inv_cell, tol2, out_appendages);
        }

        heal_micro_scraps(cuts, protected_small);

        // 5. Open EVERY resulting chart cleanly (Center Belly Midline on Torso, 1 hidden seam per Limb/Tail!)
        auto charts = charts_from_cuts(cuts);
        for (const auto& comp : charts) {
            if (buv_internal::is_cancelled(cancel_tok)) break;
            if (comp.size() <= 2) continue;
            Vec3 dummy_n;
            if (is_chart_flat(comp, cuts, dummy_n)) continue;

            ChartAnalysis ca = analyze_chart(comp, cuts);
            if (ca.internal_edges.empty()) continue;

            if (ca.chi < 2 - ca.B) {
                std::vector<uint8_t> bv(V, 0);
                for (const auto& lp : ca.loops) for (int32_t v : lp) bv[v] = 1;
                open_genus_tree_cotree(comp, ca.internal_edges, bv, cuts);
                ca = analyze_chart(comp, cuts);
            }

            double comp_a = 0.0;
            Vec3 avg_n{0, 0, 0};
            for (int32_t f : comp) {
                comp_a += face_area[f];
                avg_n += face_normal[f] * std::max(face_area[f], 1e-10);
            }
            double avg_cos = avg_n.len() / std::max(comp_a, 1e-10);
            // Clean single-sided domes (detached eyes, ears, cheek masks) stay 100% uncut!
            if (ca.B == 1 && ca.chi >= 1 && avg_cos >= 0.45) continue;

            struct LoopInfo { double perim; Vec3 cen; std::vector<int32_t> verts; };
            std::vector<LoopInfo> linfos;
            for (const auto& lp : ca.loops) {
                if (lp.size() < 3) continue;
                double p = 0.0; Vec3 c{0, 0, 0};
                for (size_t k = 0; k < lp.size(); ++k) {
                    p += (verts[lp[(k + 1) % lp.size()]] - verts[lp[k]]).len();
                    c += verts[lp[k]];
                }
                c = c * (1.0 / static_cast<double>(lp.size()));
                linfos.push_back({p, c, lp});
            }
            std::sort(linfos.begin(), linfos.end(), [](const auto& a, const auto& b) { return a.perim > b.perim; });

            // CASE A: Multi-holed chart (B >= 2)
            if (linfos.size() >= 2) {
                if (linfos.size() == 2) {
                    Vec3 c0 = linfos[0].cen, c1 = linfos[1].cen;
                    Vec3 ax = (c1 - c0).normalized();
                    Vec3 cmid = (c0 + c1) * 0.5;
                    Vec3 raw_hide;
                    if (std::fabs(ax.z) < 0.60) {
                        raw_hide = make_dir_sym_long_z(0.0, 0.25 * back_long_sign, -0.96);
                    } else if (std::fabs(sym_coord(cmid) - sym_plane) > sym_span() * 0.06) {
                        double sx = (sym_coord(cmid) > sym_plane) ? -1.0 : 1.0;
                        raw_hide = make_dir_sym_long_z(sx * 0.82, back_long_sign * 0.57, 0.0);
                    } else {
                        raw_hide = make_dir_sym_long_z(0.0, back_long_sign, 0.0);
                    }
                    Vec3 hide_dir = raw_hide - ax * raw_hide.dot(ax);
                    hide_dir = (hide_dir.len2() > 1e-8) ? hide_dir.normalized() : make_dir_sym_long_z(0.0, back_long_sign, 0.0);

                    int32_t v0 = linfos[0].verts[0], v1 = linfos[1].verts[0];
                    double b0 = -1e30, b1 = -1e30;
                    for (int32_t v : linfos[0].verts) {
                        double s = (verts[v] - c0).dot(hide_dir);
                        if (s > b0) { b0 = s; v0 = v; }
                    }
                    for (int32_t v : linfos[1].verts) {
                        double s = (verts[v] - c1).dot(hide_dir);
                        if (s > b1) { b1 = s; v1 = v; }
                    }
                    auto path = directed_path(ca.internal_edges, {v0}, {v1}, true, hide_dir, cmid, false);
                    for (int32_t e : path) cuts[e] = 1;
                } else if (out_creature_type == 3) {
                    // ================================================================
                    // QUADRUPED / DRAGON TORSO: STRICT VENTRAL BELLY MIDLINE (EVEN IF POSED!)
                    //   1. Single razor-straight seam strictly UNDERNEATH along throat -> chest -> belly -> groin -> tail
                    //      (least visible region on any quadruped/dragon — ZERO side-flank ribcage seams!)
                    //   2. Short hidden inner-medial connectors from EVERY remaining collar straight into the belly seam
                    //      (keeps full `ca.internal_edges` navigable so ZERO holes are ever left orphaned!).
                    // ================================================================
                    const std::vector<int32_t>& cur_int = ca.internal_edges;
                    auto remove_used_edges = [&](const std::vector<int32_t>& used_e) {
                        for (int32_t e : used_e) cuts[e] = 1;
                    };

                    // Pick anterior-most & posterior-most ventral center vertices on the torso!
                    // Prefer central boundary loops (mouth/throat/neck at front, tail at rear) when present.
                    std::vector<uint8_t> v_on_any_loop(V, 0);
                    for (const auto& li : linfos) for (int32_t v : li.verts) v_on_any_loop[v] = 1;

                    int32_t front_loop_i = -1, rear_loop_i = -1;
                    double min_l_c = 1e30, max_l_c = -1e30;
                    for (size_t li = 0; li < linfos.size(); ++li) {
                        if (std::fabs(sym_coord(linfos[li].cen) - sym_plane) <= sym_span() * 0.22) {
                            double lc = long_coord(linfos[li].cen);
                            if (lc < min_l_c) { min_l_c = lc; front_loop_i = static_cast<int32_t>(li); }
                            if (lc > max_l_c) { max_l_c = lc; rear_loop_i = static_cast<int32_t>(li); }
                        }
                    }

                    auto pick_ventral_center_v = [&](const std::vector<int32_t>& pool, double target_long_sign) -> int32_t {
                        int32_t best_v = pool[0];
                        double best_sc = 1e30;
                        double inv_ss = 1.0 / std::max(sym_span(), 1e-4);
                        double inv_zs = 1.0 / std::max(bspan.z, 1e-4);
                        double inv_ls = 1.0 / std::max(long_span(), 1e-4);
                        for (int32_t v : pool) {
                            const Vec3& p = verts[v];
                            double sc = std::fabs(sym_coord(p) - sym_plane) * inv_ss * 6.0
                                      + ((p.z - bmin.z) * inv_zs) * 2.5
                                      - (target_long_sign * (long_coord(p) - long_mid()) * inv_ls) * 2.2;
                            if (sc < best_sc) { best_sc = sc; best_v = v; }
                        }
                        return best_v;
                    };

                    int32_t v_front = (front_loop_i >= 0)
                        ? pick_ventral_center_v(linfos[front_loop_i].verts, -1.0)
                        : pick_ventral_center_v(ca.verts, -1.0);
                    int32_t v_rear = (rear_loop_i >= 0 && rear_loop_i != front_loop_i)
                        ? pick_ventral_center_v(linfos[rear_loop_i].verts, +1.0)
                        : pick_ventral_center_v(ca.verts, +1.0);

                    std::vector<uint8_t> connected(linfos.size(), 0);
                    std::vector<int32_t> spine_verts;

                    if (v_front != v_rear) {
                        // Reference point shifted upward so EVERY dorsal/side edge gets heavy penalty and belly (-Z) gets strong discount!
                        Vec3 belly_ref{area_cen.x, area_cen.y, bmin.z + bspan.z * 0.46};
                        auto belly_path = directed_path(
                            cur_int, {v_front}, {v_rear},
                            true, Vec3{0.0, 0.0, -1.0}, belly_ref,
                            true, nullptr, nullptr, 36.0
                        );
                        remove_used_edges(belly_path);
                        for (int32_t e : belly_path) {
                            spine_verts.push_back(edges[e].v0);
                            spine_verts.push_back(edges[e].v1);
                        }
                        // Optional full center split (ventral + dorsal midline) when BACK_SPINE variant is selected!
                        if (back_spine && front_loop_i >= 0 && rear_loop_i >= 0 && front_loop_i != rear_loop_i) {
                            auto pick_dorsal_v = [&](const std::vector<int32_t>& pool) -> int32_t {
                                int32_t bv = pool[0]; double bs = 1e30;
                                for (int32_t v : pool) {
                                    double sc = std::fabs(sym_coord(verts[v]) - sym_plane) / sym_span() * 6.0
                                              - ((verts[v].z - bmin.z) / bspan.z) * 3.0;
                                    if (sc < bs) { bs = sc; bv = v; }
                                }
                                return bv;
                            };
                            int32_t df = pick_dorsal_v(linfos[front_loop_i].verts);
                            int32_t dr = pick_dorsal_v(linfos[rear_loop_i].verts);
                            if (df != dr) {
                                auto dorsal_path = directed_path(
                                    cur_int, {df}, {dr},
                                    true, Vec3{0.0, 0.0, 1.0}, area_cen,
                                    true, nullptr, nullptr, 30.0
                                );
                                remove_used_edges(dorsal_path);
                                for (int32_t e : dorsal_path) {
                                    spine_verts.push_back(edges[e].v0);
                                    spine_verts.push_back(edges[e].v1);
                                }
                            }
                        }
                    }

                    // Mark any loop already touched by the ventral center seam as connected
                    std::vector<uint8_t> in_spine(V, 0);
                    for (int32_t v : spine_verts) in_spine[v] = 1;
                    for (size_t li = 0; li < linfos.size(); ++li) {
                        for (int32_t v : linfos[li].verts) {
                            if (in_spine[v]) { connected[li] = 1; break; }
                        }
                    }
                    if (spine_verts.empty()) {
                        connected[0] = 1;
                        spine_verts = linfos[0].verts;
                    }

                    // Connect each remaining leg / wing / ear / eye loop via its INNER-MEDIAL hidden arc straight to the center line!
                    for (size_t li = 0; li < linfos.size(); ++li) {
                        if (connected[li]) continue;
                        const auto& lverts = linfos[li].verts;
                        const Vec3& lc = linfos[li].cen;
                        // Check if loop sits HIGH (ears / eyes / wings) or LOW (legs):
                        bool is_low_leg = (lc.z <= area_cen.z + bspan.z * 0.05);
                        // Pick inner-medial 30% arc of this collar (closest to symmetry plane, plus lowest Z for legs!)
                        std::vector<int32_t> sorted_lv = lverts;
                        std::sort(sorted_lv.begin(), sorted_lv.end(), [&](int32_t a, int32_t b) {
                            double sa = std::fabs(sym_coord(verts[a]) - sym_plane) / sym_span() * 3.5
                                      + (is_low_leg ? ((verts[a].z - bmin.z) / bspan.z) * 1.5 : 0.0);
                            double sb = std::fabs(sym_coord(verts[b]) - sym_plane) / sym_span() * 3.5
                                      + (is_low_leg ? ((verts[b].z - bmin.z) / bspan.z) * 1.5 : 0.0);
                            return sa < sb;
                        });
                        size_t k_arc = std::max<size_t>(2, std::min<size_t>(sorted_lv.size(), (sorted_lv.size() * 3 + 9) / 10));
                        sorted_lv.resize(k_arc);

                        // Prefer connecting low legs underneath (-Z), and high ears/eyes directly to the back/underneath!
                        Vec3 bridge_dir = is_low_leg
                            ? Vec3{0.0, 0.0, -1.0}
                            : make_dir_sym_long_z(0.0, back_long_sign * 0.5, -0.86);
                        auto bp = directed_path(cur_int, sorted_lv, spine_verts, true, bridge_dir, lc, false);
                        if (bp.empty()) {
                            bp = directed_path(cur_int, lverts, spine_verts, true, bridge_dir, lc, false);
                        }
                        if (!bp.empty()) {
                            remove_used_edges(bp);
                            connected[li] = 1;
                            for (int32_t e : bp) {
                                spine_verts.push_back(edges[e].v0);
                                spine_verts.push_back(edges[e].v1);
                            }
                        }
                    }
                } else {
                    // Biped / Asymmetric Multi-Holed Torso: hidden Prim bridge tree uniting all loops
                    Vec3 pref_side = back_spine
                        ? make_dir_sym_long_z(0.0, back_long_sign, 0.0)
                        : make_dir_sym_long_z(0.0, 0.15 * back_long_sign, -0.35);
                    std::vector<uint8_t> connected(linfos.size(), 0);
                    connected[0] = 1;
                    std::vector<int32_t> conn_verts = linfos[0].verts;
                    std::vector<int32_t> cur_int = ca.internal_edges;

                    for (size_t step = 1; step < linfos.size(); ++step) {
                        std::vector<int32_t> targets;
                        std::vector<int32_t> v_to_loop(V, -1);
                        for (size_t li = 0; li < linfos.size(); ++li) {
                            if (connected[li]) continue;
                            for (int32_t v : linfos[li].verts) {
                                targets.push_back(v);
                                v_to_loop[v] = static_cast<int32_t>(li);
                            }
                        }
                        if (targets.empty()) break;
                        int32_t hit_v = -1;
                        auto bp = directed_path(cur_int, conn_verts, targets, true, pref_side, area_cen, false, nullptr, &hit_v);
                        if (bp.empty() || hit_v < 0 || v_to_loop[hit_v] < 0) break;
                        for (int32_t e : bp) cuts[e] = 1;
                        int32_t hli = v_to_loop[hit_v];
                        connected[hli] = 1;
                        conn_verts.insert(conn_verts.end(), linfos[hli].verts.begin(), linfos[hli].verts.end());
                    }
                }
                continue;
            }

            // CASE B: Single open collar (B == 1) — Capped Leg, Tail, Wing, Ear, Horn, Hand, Head
            if (linfos.size() == 1) {
                const auto& main_lp = linfos[0];
                double r_col = std::max(main_lp.perim / (2.0 * kPi), 1e-5);
                double constr = (4.0 * kPi * comp_a) / std::max(main_lp.perim * main_lp.perim, 1e-10);

                std::unordered_map<int32_t, std::vector<std::pair<int32_t, double>>> ladj;
                for (int32_t e : ca.internal_edges) {
                    ladj[edges[e].v0].push_back({edges[e].v1, edges[e].length});
                    ladj[edges[e].v1].push_back({edges[e].v0, edges[e].length});
                }
                std::unordered_map<int32_t, double> g_loc;
                using QItem = std::pair<double, int32_t>;
                std::priority_queue<QItem, std::vector<QItem>, std::greater<QItem>> pq;
                for (int32_t v : main_lp.verts) { g_loc[v] = 0.0; pq.push({0.0, v}); }
                int32_t v_tip = main_lp.verts[0];
                double max_d = 0.0;
                while (!pq.empty()) {
                    auto [d, u] = pq.top(); pq.pop();
                    if (d > g_loc[u] + 1e-12) continue;
                    if (d > max_d) { max_d = d; v_tip = u; }
                    auto it = ladj.find(u);
                    if (it == ladj.end()) continue;
                    for (const auto& [nv, w] : it->second) {
                        double nd = d + w;
                        auto git = g_loc.find(nv);
                        if (git == g_loc.end() || nd < git->second) {
                            g_loc[nv] = nd; pq.push({nd, nv});
                        }
                    }
                }
                double depth_ratio = max_d / r_col;

                // Clamshell Dorsal/Ventral split ONLY for genuinely flat wide appendages:
                //   - On Dragon/Quadruped: flat wide Dragon Wings (flatness <= 0.30, area >= 2.5%), NEVER chunky dog paws!
                //   - On Bipeds: splayed Hands & Feet (flatness <= 0.44, area >= 0.8%).
                PcaResult pca = compute_pca(verts, ca.verts);
                double flatness = pca.stds[2] / std::max(pca.stds[1], 1e-6);
                double max_flat = (out_creature_type == 3) ? 0.30 : 0.44;
                double min_cs_af = (out_creature_type == 3) ? 0.025 : 0.008;
                if (comp.size() >= 24 && flatness <= max_flat && depth_ratio >= 1.15 && comp_a >= total_area * min_cs_af) {
                    if (apply_clamshell_split(comp, ca.internal_edges, pca.axes[2], cuts)) {
                        continue;
                    }
                }

                // Single clean hidden seam from collar to tip (1 seam per leg, 1 seam per tail, 1 seam on head!)
                // Skip slitting ONLY tiny shallow domes (detached eyes / flat ears where protected_small or depth_ratio < 0.92).
                bool is_prot_eye = false;
                for (int32_t f : comp) if (protected_small[f]) { is_prot_eye = true; break; }
                if (!is_prot_eye && (depth_ratio >= 0.92 || constr >= 1.18 || comp_a >= total_area * 0.25)) {
                    Vec3 ax = (verts[v_tip] - main_lp.cen);
                    Vec3 ax_hat = (ax.len2() > 1e-8) ? ax.normalized() : Vec3{0, 0, 1};
                    Vec3 cmid = (main_lp.cen + verts[v_tip]) * 0.5;
                    bool is_head_like = (is_sym && std::fabs(sym_coord(cmid) - sym_plane) <= sym_span() * 0.14 &&
                                         (comp_a >= total_area * 0.25 || (out_creature_type == 2 && cmid.z >= bmin.z + bspan.z * 0.65)));

                    Vec3 hide_dir;
                    if (is_head_like) {
                        hide_dir = make_dir_sym_long_z(0.0, back_long_sign, 0.25);
                    } else if (std::fabs(ax_hat.z) < 0.60) {
                        // Tail / Horizontal limb / Wing root: strictly UNDERNEATH (-Z)!
                        Vec3 raw = make_dir_sym_long_z(0.0, 0.20 * back_long_sign, -0.98);
                        hide_dir = raw - ax_hat * raw.dot(ax_hat);
                    } else if (std::fabs(sym_coord(cmid) - sym_plane) > sym_span() * 0.05) {
                        // Vertical leg: strictly INNER-MEDIAL side (facing the centerline between the legs — least visible!)
                        double sx = (sym_coord(cmid) > sym_plane) ? -1.0 : 1.0;
                        Vec3 raw = make_dir_sym_long_z(sx * 0.96, back_long_sign * 0.28, 0.0);
                        hide_dir = raw - ax_hat * raw.dot(ax_hat);
                    } else {
                        hide_dir = make_dir_sym_long_z(0.0, back_long_sign, 0.0);
                    }
                    hide_dir = (hide_dir.len2() > 1e-8) ? hide_dir.normalized() : make_dir_sym_long_z(0.0, back_long_sign, 0.0);

                    int32_t v_start = main_lp.verts[0];
                    double best_s = -1e30;
                    for (int32_t v : main_lp.verts) {
                        double sc = (verts[v] - main_lp.cen).dot(hide_dir);
                        if (is_head_like && is_sym) sc -= std::fabs(sym_coord(verts[v]) - sym_plane) * 3.0;
                        if (sc > best_s) { best_s = sc; v_start = v; }
                    }
                    std::vector<uint8_t> avoid_rim(V, 0);
                    for (int32_t v : main_lp.verts) if (v != v_start) avoid_rim[v] = 1;

                    auto path = directed_path(
                        ca.internal_edges, {v_start}, {v_tip}, true, hide_dir, cmid, is_head_like, &avoid_rim
                    );
                    for (int32_t e : path) cuts[e] = 1;

                    if (crown_t && is_head_like && is_sym && !path.empty()) {
                        Vec3 cp = verts[v_tip];
                        const double sgns[2] = {-1.0, 1.0};
                        for (int si = 0; si < 2; ++si) {
                            double sgn = sgns[si];
                            int32_t best_tv = -1;
                            double best_d = 1e30;
                            Vec3 offset = make_dir_sym_long_z(sgn * sym_span() * 0.30, 0.0, -bspan.z * 0.14);
                            Vec3 tgt = cp + offset;
                            for (int32_t v : ca.verts) {
                                if (v == v_tip || avoid_rim[v]) continue;
                                double d2 = (verts[v] - tgt).len2();
                                if (d2 < best_d) { best_d = d2; best_tv = v; }
                            }
                            if (best_tv >= 0) {
                                auto tp = directed_path(ca.internal_edges, {v_tip}, {best_tv}, false);
                                if (tp.size() <= 40) for (int32_t e : tp) cuts[e] = 1;
                            }
                        }
                    }
                }
                continue;
            }

            // CASE C: Closed organic volume (B == 0) — connect opposite poles along hidden back/ventral midline!
            if (ca.B == 0 && ca.verts.size() >= 4) {
                PcaResult pca = compute_pca(verts, ca.verts);
                int32_t v_min = ca.verts[0], v_max = ca.verts[0];
                double pmin = 1e30, pmax = -1e30;
                for (int32_t v : ca.verts) {
                    double pr = (verts[v] - pca.center).dot(pca.axes[0]);
                    if (pr < pmin) { pmin = pr; v_min = v; }
                    if (pr > pmax) { pmax = pr; v_max = v; }
                }
                Vec3 hide_d = (std::fabs(pca.axes[0].z) < 0.55)
                    ? Vec3{0, 0, -1}
                    : make_dir_sym_long_z(0.0, back_long_sign, 0.0);
                auto path = directed_path(ca.internal_edges, {v_min}, {v_max}, true, hide_d, pca.center, is_sym);
                for (int32_t e : path) cuts[e] = 1;
            }
        }

        (void)detach_parts;
        heal_micro_scraps(cuts, protected_small);
    }

    // ========================================================================
    // HARD-SURFACE FAST C++17 SEAM PLANNER
    // ========================================================================
    void compute_hardsurface_seams(
        const BuvUnwrapConfig& cfg,
        std::vector<uint8_t>& cuts,
        const void* cancel_tok
    ) const {
        // Guard for tiny slender whisker / eyelash / hair-card shells: ZERO seams!
        if (F <= 48) {
            std::vector<int32_t> all_v(V);
            std::iota(all_v.begin(), all_v.end(), 0);
            PcaResult pca = compute_pca(verts, all_v);
            bool has_open_edge = false;
            for (int32_t e = 0; e < E; ++e) {
                if (!edges[e].is_manifold) { has_open_edge = true; break; }
            }
            if (has_open_edge && (F <= 16 || (pca.stds[0] / std::max(pca.stds[1], 1e-6)) >= 3.2)) {
                return;
            }
        }

        const bool split_creases = (cfg.flags & BUV_UFLAG_SPLIT_CREASES) != 0;
        const double crease_deg = (cfg.crease_deg > 1.0) ? cfg.crease_deg : 74.0;

        int32_t n_man = 0, raw_sharp_cnt = 0;
        for (int32_t e = 0; e < E; ++e) {
            if (!edges[e].is_manifold) continue;
            ++n_man;
            if (edges[e].user_sharp) ++raw_sharp_cnt;
        }
        const bool ignore_bulk_sharp = (raw_sharp_cnt > n_man * 0.80);
        const double min_sharp_rad = 8.0 * kPi / 180.0;

        if (split_creases) {
            const double sharp_rad = crease_deg * kPi / 180.0;
            const double conc_rad  = std::max(55.0, crease_deg - 12.0) * kPi / 180.0;
            const double ao_c_rad  = 22.0 * kPi / 180.0;
            const double ao_d_rad  = 15.0 * kPi / 180.0;

            for (int32_t e = 0; e < E; ++e) {
                if (!edges[e].is_manifold) continue;
                bool is_us = (!ignore_bulk_sharp) && edges[e].user_sharp && (edges[e].dihedral >= min_sharp_rad);
                bool both_prot = (face_zone[edges[e].f0] == 1 && face_zone[edges[e].f1] == 1);
                if (is_us) {
                    cuts[e] = 1;
                } else if (!both_prot) {
                    if (edges[e].dihedral >= sharp_rad ||
                        (edges[e].is_concave && edges[e].dihedral >= conc_rad) ||
                        (use_ao && ((edges[e].ao >= 0.34 && edges[e].is_concave && edges[e].dihedral >= ao_c_rad) ||
                                    (edges[e].ao >= 0.62 && edges[e].dihedral >= ao_d_rad)))) {
                        cuts[e] = 1;
                    }
                }
            }
        } else {
            for (int32_t e = 0; e < E; ++e) {
                if (edges[e].is_manifold && !ignore_bulk_sharp && edges[e].user_sharp && edges[e].dihedral >= min_sharp_rad) {
                    cuts[e] = 1;
                }
            }
        }

        auto charts = charts_from_cuts(cuts);
        for (const auto& comp : charts) {
            if (buv_internal::is_cancelled(cancel_tok)) break;
            if (comp.size() <= 1) continue;
            Vec3 flat_n;
            if (is_chart_flat(comp, cuts, flat_n)) continue;

            ChartAnalysis ca = analyze_chart(comp, cuts);
            if (ca.internal_edges.empty()) continue;

            if (ca.B >= 2) {
                std::vector<int32_t> conn = ca.loops[0];
                std::vector<uint8_t> used_lp(ca.loops.size(), 0);
                used_lp[0] = 1;
                std::vector<int32_t> cur_int = ca.internal_edges;
                for (size_t s = 1; s < ca.loops.size(); ++s) {
                    std::vector<int32_t> targets;
                    std::vector<int32_t> v_lp(V, -1);
                    for (size_t li = 0; li < ca.loops.size(); ++li) {
                        if (used_lp[li]) continue;
                        for (int32_t v : ca.loops[li]) { targets.push_back(v); v_lp[v] = static_cast<int32_t>(li); }
                    }
                    int32_t hit_v = -1;
                    auto bp = directed_path(cur_int, conn, targets, false, {0, 0, 0}, bmid, false, nullptr, &hit_v);
                    if (bp.empty() || hit_v < 0 || v_lp[hit_v] < 0) break;
                    std::vector<uint8_t> re(E, 0);
                    for (int32_t e : bp) { cuts[e] = 1; re[e] = 1; }
                    cur_int.erase(std::remove_if(cur_int.begin(), cur_int.end(),
                        [&](int32_t e) { return re[e] != 0; }), cur_int.end());
                    int32_t hli = v_lp[hit_v];
                    used_lp[hli] = 1;
                    conn.insert(conn.end(), ca.loops[hli].begin(), ca.loops[hli].end());
                }
                ca = analyze_chart(comp, cuts);
            }

            if (ca.B == 0) {
                if (ca.chi <= 0) {
                    std::vector<uint8_t> no_bv(V, 0);
                    open_genus_tree_cotree(comp, ca.internal_edges, no_bv, cuts);
                } else {
                    PcaResult pca = compute_pca(verts, ca.verts);
                    int32_t vmin = ca.verts[0], vmax = ca.verts[0];
                    double pmin = 1e30, pmax = -1e30;
                    for (int32_t v : ca.verts) {
                        double p = (verts[v] - pca.center).dot(pca.axes[0]);
                        if (p < pmin) { pmin = p; vmin = v; }
                        if (p > pmax) { pmax = p; vmax = v; }
                    }
                    auto path = directed_path(ca.internal_edges, {vmin}, {vmax}, true, make_dir_sym_long_z(0.0, back_long_sign, 0.0), pca.center);
                    for (int32_t e : path) cuts[e] = 1;
                }
            } else if (ca.chi < 2 - ca.B) {
                std::vector<uint8_t> bv(V, 0);
                for (const auto& lp : ca.loops) for (int32_t v : lp) bv[v] = 1;
                open_genus_tree_cotree(comp, ca.internal_edges, bv, cuts);
            }
        }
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
    stats.is_organic = mesh.is_organic ? 1 : 0;

    if (mesh.is_organic) {
        mesh.compute_organic_seams(*cfg, cuts, stats.creature_type, stats.num_appendages, cancel_token);
    } else {
        stats.creature_type = 0;
        mesh.compute_hardsurface_seams(*cfg, cuts, cancel_token);
    }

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

    if (!mesh.is_organic && out_face_planar) {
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

} // extern "C"
