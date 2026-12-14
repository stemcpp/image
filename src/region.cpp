#include "stem/image.h"

#include "image_kernels.h"
#include "keel/algo.h"
#include "keel/arena.h"
#include "keel/math.h"
#include "keel/memory.h"

using namespace keel;

namespace stem::image {

namespace {

// Tomas-Holst 2x2 corner pattern perimeter weights.
constexpr f64 kPerimWeights[16] = {
    0.0,      // 0000
    1.207107, // 0001
    1.207107, // 0010
    1.0,      // 0011
    1.207107, // 0100
    1.0,      // 0101
    2.414214, // 0110
    1.207107, // 0111
    1.207107, // 1000
    2.414214, // 1001
    1.0,      // 1010
    1.207107, // 1011
    1.0,      // 1100
    1.207107, // 1101
    1.207107, // 1110
    0.0       // 1111
};

void dt_1d_parabolic(ArrayRef<f64> f, MutArrayRef<f64> d, MutArrayRef<i64> v,
                     MutArrayRef<f64> z) noexcept {
    const usize n = f.size();
    if (n == 0) {
        return;
    }
    const f64 inf = Limits<f64>::infinity();
    usize first = 0;
    while (first < n && is_inf(f[first])) {
        ++first;
    }
    if (first == n) {
        for (usize q = 0; q < n; ++q) {
            d[q] = inf;
        }
        return;
    }
    i64 k = 0;
    v[0] = as<i64>(first);
    z[0] = -inf;
    z[1] = inf;
    for (i64 q = as<i64>(first) + 1; q < as<i64>(n); ++q) {
        const f64 fq = f[as<usize>(q)];
        if (is_inf(fq)) {
            continue;
        }
        const f64 dq = as<f64>(q);
        f64 s = 0.0;
        for (;;) {
            const i64 vk = v[as<usize>(k)];
            const f64 fv = f[as<usize>(vk)];
            const f64 dv = as<f64>(vk);
            s = ((fq + dq * dq) - (fv + dv * dv)) / (2.0 * (dq - dv));
            if (s <= z[as<usize>(k)]) {
                --k;
                if (k < 0) {
                    break;
                }
            } else {
                break;
            }
        }
        ++k;
        v[as<usize>(k)] = q;
        z[as<usize>(k)] = s;
        z[as<usize>(k) + 1] = inf;
    }
    i64 kk = 0;
    for (i64 q = 0; q < as<i64>(n); ++q) {
        while (z[as<usize>(kk) + 1] < as<f64>(q)) {
            ++kk;
        }
        const f64 dx = as<f64>(q - v[as<usize>(kk)]);
        d[as<usize>(q)] = dx * dx + f[as<usize>(v[as<usize>(kk)])];
    }
}

void dt_1d_parabolic_idx(ArrayRef<f64> f, ArrayRef<u32> in_idx, MutArrayRef<f64> d,
                         MutArrayRef<u32> out_idx, MutArrayRef<i64> v,
                         MutArrayRef<f64> z) noexcept {
    const usize n = f.size();
    if (n == 0) {
        return;
    }
    const f64 inf = Limits<f64>::infinity();
    usize first = 0;
    while (first < n && is_inf(f[first])) {
        ++first;
    }
    if (first == n) {
        for (usize q = 0; q < n; ++q) {
            d[q] = inf;
            out_idx[q] = u32{0};
        }
        return;
    }
    i64 k = 0;
    v[0] = as<i64>(first);
    z[0] = -inf;
    z[1] = inf;
    for (i64 q = as<i64>(first) + 1; q < as<i64>(n); ++q) {
        const f64 fq = f[as<usize>(q)];
        if (is_inf(fq)) {
            continue;
        }
        const f64 dq = as<f64>(q);
        f64 s = 0.0;
        for (;;) {
            const i64 vk = v[as<usize>(k)];
            const f64 fv = f[as<usize>(vk)];
            const f64 dv = as<f64>(vk);
            s = ((fq + dq * dq) - (fv + dv * dv)) / (2.0 * (dq - dv));
            if (s <= z[as<usize>(k)] && k > 0) {
                --k;
            } else {
                if (s <= z[as<usize>(k)]) {
                    --k;
                    break;
                }
                break;
            }
        }
        ++k;
        v[as<usize>(k)] = q;
        z[as<usize>(k)] = s;
        z[as<usize>(k) + 1] = inf;
    }
    i64 kk = 0;
    for (i64 q = 0; q < as<i64>(n); ++q) {
        while (kk < k && z[as<usize>(kk) + 1] < as<f64>(q) + 1e-9) {
            const f64 dc = as<f64>(q - v[as<usize>(kk)]);
            const f64 dn = as<f64>(q - v[as<usize>(kk) + 1]);
            const f64 val_c = dc * dc + f[as<usize>(v[as<usize>(kk)])];
            const f64 val_n = dn * dn + f[as<usize>(v[as<usize>(kk) + 1])];
            if (val_n < val_c) {
                ++kk;
            } else if (z[as<usize>(kk) + 1] <= as<f64>(q) - 1e-9) {
                ++kk;
            } else {
                break;
            }
        }
        const i64 best_v = v[as<usize>(kk)];
        const f64 dx = as<f64>(q - best_v);
        d[as<usize>(q)] = dx * dx + f[as<usize>(best_v)];
        out_idx[as<usize>(q)] = in_idx[as<usize>(best_v)];
    }
}

using BwRun = BwColumnRun;
using ColumnRuns = BwColumnRunsResult;

ColumnRuns extract_column_runs(MatRef<u8> bw, i32 conn, Allocator* scratch_alloc,
                               Allocator* out_alloc = nullptr) {
    ColumnRuns res(out_alloc ? out_alloc : scratch_alloc);
    Allocator* a = scratch_alloc;
    const usize height = bw.rows();
    const usize width = bw.cols();
    if (height == 0 || width == 0) {
        return res;
    }
    if (conn != 4 && conn != 8) {
        conn = 8;
    }
    const i32 diag = (conn == 8) ? 1 : 0;
    const u8* bw_col_major = bw.data();

    res.runs.reserve(width * 4 + 16);
    Array<usize> col_run_offset(a);
    col_run_offset.resize(width + usize{1});
    col_run_offset[0] = 0;

    Array<i32> parent(a);
    parent.reserve(128);
    parent.push_back(0);

    auto find = [&](i32 x) noexcept -> i32 {
        while (parent[as<usize>(x)] != x) {
            parent[as<usize>(x)] = parent[as<usize>(parent[as<usize>(x)])];
            x = parent[as<usize>(x)];
        }
        return x;
    };
    auto unite = [&](i32 x, i32 y) noexcept {
        x = find(x);
        y = find(y);
        if (x != y) {
            if (x < y) {
                parent[as<usize>(y)] = x;
            } else {
                parent[as<usize>(x)] = y;
            }
        }
    };

    i32 next_label = 1;
    for (usize c = 0; c < width; ++c) {
        const u8* col = bw_col_major + c * height;
        const usize pr_beg = (c > 0) ? col_run_offset[c - 1] : usize{0};
        const usize pr_end = col_run_offset[c];
        usize p_cur = pr_beg;

        usize r = 0;
        while (r < height) {
            while (r + usize{8} <= height) {
                u64 chunk = 0;
                mem_copy(&chunk, col + r, sizeof(u64));
                if (chunk != u64{0}) {
                    break;
                }
                r += usize{8};
            }
            while (r < height && col[r] == u8{0}) {
                ++r;
            }
            if (r >= height) {
                break;
            }
            const i32 r0 = as<i32>(r);
            while (r < height && col[r] != u8{0}) {
                ++r;
            }
            const i32 r1 = as<i32>(r - usize{1});

            i32 lbl = 0;
            if (pr_beg < pr_end) {
                while (p_cur < pr_end && res.runs[p_cur].r1 < r0 - diag) {
                    ++p_cur;
                }
                usize p = p_cur;
                while (p < pr_end && res.runs[p].r0 <= r1 + diag) {
                    const i32 plbl = res.runs[p].label;
                    if (lbl == 0) {
                        lbl = plbl;
                    } else {
                        unite(lbl, plbl);
                    }
                    ++p;
                }
                if (p > p_cur) {
                    p_cur = p - usize{1};
                }
            }
            if (lbl == 0) {
                parent.push_back(next_label);
                lbl = next_label++;
            }
            res.runs.push_back(BwRun{as<i32>(c), r0, r1, lbl});
        }
        col_run_offset[c + usize{1}] = res.runs.size();
    }

    if (res.runs.empty()) {
        return res;
    }

    Array<i32> remap(a);
    remap.assign(parent.size(), i32{0});
    i32 num_k = 0;
    for (BwRun& run : res.runs) {
        const i32 root = find(run.label);
        if (remap[as<usize>(root)] == 0) {
            remap[as<usize>(root)] = ++num_k;
        }
        run.label = remap[as<usize>(root)];
    }
    res.num_labels = num_k;
    return res;
}

f64 sum_sq_0_to(i32 m) noexcept {
    if (m <= 0) {
        return 0.0;
    }
    if (m <= 1000000) {
        const i64 mi = as<i64>(m);
        return as<f64>(mi * (mi + i64{1}) * (i64{2} * mi + i64{1}) / i64{6});
    }
    const f64 mf = as<f64>(m);
    return mf * (mf + 1.0) * (2.0 * mf + 1.0) / 6.0;
}

void finalize_region_props_row(RegionProps2D& p, f64 sum_x, f64 sum_y,
                             bool need_moments, f64 sxx, f64 syy, f64 sxy) noexcept {
    const f64 n = as<f64>(p.area);
    if (n <= 0.0) {
        return;
    }
    p.centroid_x = sum_x / n;
    p.centroid_y = sum_y / n;
    p.equiv_diameter = keel::sqrt(4.0 * n / kPi);
    const f64 bw_box = as<f64>(p.max_col - p.min_col + 1);
    const f64 bh_box = as<f64>(p.max_row - p.min_row + 1);
    const f64 bba = bw_box * bh_box;
    p.extent = (bba > 0.0) ? (n / bba) : 0.0;
    if (!need_moments) {
        return;
    }
    const f64 xbar = p.centroid_x;
    const f64 ybar = p.centroid_y;
    const f64 uxx = sxx / n - xbar * xbar + 1.0 / 12.0;
    const f64 uyy = syy / n - ybar * ybar + 1.0 / 12.0;
    const f64 uxy = sxy / n - xbar * ybar;
    const f64 common = keel::sqrt((uxx - uyy) * (uxx - uyy) + 4.0 * uxy * uxy);
    p.major_axis_length = 2.0 * keel::sqrt(2.0) * keel::sqrt(uxx + uyy + common);
    const f64 minor_arg = max(0.0, uxx + uyy - common);
    p.minor_axis_length = 2.0 * keel::sqrt(2.0) * keel::sqrt(minor_arg);
    if (p.major_axis_length > 0.0) {
        const f64 aa = p.major_axis_length / 2.0;
        const f64 bb = p.minor_axis_length / 2.0;
        const f64 d = aa * aa - bb * bb;
        p.eccentricity = 2.0 * keel::sqrt(d > 0.0 ? d : 0.0) / p.major_axis_length;
    }
    if (uxy == 0.0) {
        p.orientation_deg = (uyy > uxx) ? 90.0 : 0.0;
    } else {
        const f64 uxy_m = -uxy;
        f64 num = 0.0;
        f64 den = 0.0;
        if (uyy > uxx) {
            num = uyy - uxx + keel::sqrt((uyy - uxx) * (uyy - uxx) + 4.0 * uxy_m * uxy_m);
            den = 2.0 * uxy_m;
        } else {
            num = 2.0 * uxy_m;
            den = uxx - uyy + keel::sqrt((uxx - uyy) * (uxx - uyy) + 4.0 * uxy_m * uxy_m);
        }
        p.orientation_deg = (180.0 / kPi) * keel::atan(num / den);
    }
}

struct Point2D {
    f64 x = 0.0;
    f64 y = 0.0;
};

f64 cross_2d(const Point2D& o, const Point2D& a, const Point2D& b) noexcept {
    return (a.x - o.x) * (b.y - o.y) - (a.y - o.y) * (b.x - o.x);
}

f64 convex_hull_area(Array<Point2D>& pts, Allocator* a) {
    const usize n = pts.size();
    if (n < 3) {
        return 0.0;
    }
    sort(pts.begin(), pts.end(), [](const Point2D& p, const Point2D& q) noexcept {
        if (p.x != q.x) {
            return p.x < q.x;
        }
        return p.y < q.y;
    });
    Array<Point2D> hull(a);
    hull.reserve(2 * n);
    for (usize i = 0; i < n; ++i) {
        const Point2D& p = pts[i];
        while (hull.size() >= 2 && cross_2d(hull[hull.size() - 2], hull.back(), p) <= 0.0) {
            hull.pop_back();
        }
        hull.push_back(p);
    }
    const usize lower = hull.size() + 1;
    for (usize i = n; i-- > 0;) {
        const Point2D& p = pts[i];
        while (hull.size() >= lower && cross_2d(hull[hull.size() - 2], hull.back(), p) <= 0.0) {
            hull.pop_back();
        }
        hull.push_back(p);
    }
    hull.pop_back();
    const usize m = hull.size();
    if (m < 3) {
        return 0.0;
    }
    f64 s = 0.0;
    for (usize i = 0; i < m; ++i) {
        const Point2D& p = hull[i];
        const Point2D& q = hull[(i + 1) % m];
        s += p.x * q.y - q.x * p.y;
    }
    return 0.5 * keel::abs(s);
}

struct CompAxis {
    f64 major = 0.0;
    f64 minor = 0.0;
    f64 eccentricity = 0.0;
    f64 orientation_deg = 0.0;
};

CompAxis compute_comp_axis(ArrayRef<i32> rs, ArrayRef<i32> cs) noexcept {
    const usize n = rs.size();
    CompAxis out{};
    if (n == 0) {
        return out;
    }
    f64 sr = 0.0;
    f64 sc = 0.0;
    for (usize i = 0; i < n; ++i) {
        sr += as<f64>(rs[i]);
        sc += as<f64>(cs[i]);
    }
    const f64 mr = sr / as<f64>(n);
    const f64 mc = sc / as<f64>(n);
    f64 m20 = 0.0;
    f64 m02 = 0.0;
    f64 m11 = 0.0;
    for (usize i = 0; i < n; ++i) {
        const f64 dc = as<f64>(cs[i]) - mc;
        const f64 dr = as<f64>(rs[i]) - mr;
        m20 += dc * dc;
        m02 += dr * dr;
        m11 += dc * dr;
    }
    const f64 a = m20 / as<f64>(n) + 1.0 / 12.0;
    const f64 b = m02 / as<f64>(n) + 1.0 / 12.0;
    const f64 cc = m11 / as<f64>(n);
    const f64 diff_sq = (a - b) * (a - b);
    const f64 sqrt_d = keel::sqrt(diff_sq + 4.0 * cc * cc);
    const f64 lam1 = 0.5 * (a + b + sqrt_d);
    f64 lam2 = 0.5 * (a + b - sqrt_d);
    if (lam2 < 0.0) {
        lam2 = 0.0;
    }
    out.major = 4.0 * keel::sqrt(lam1);
    out.minor = 4.0 * keel::sqrt(lam2);
    out.eccentricity = (lam1 == 0.0) ? 0.0 : keel::sqrt(1.0 - lam2 / lam1);
    f64 orient_rad = 0.0;
    if (cc == 0.0 && a == b) {
        orient_rad = 0.0;
    } else if (cc == 0.0) {
        orient_rad = (a < b) ? (kPi / 2.0) : 0.0;
    } else {
        orient_rad = -0.5 * keel::atan2(2.0 * cc, a - b);
    }
    while (orient_rad > kPi / 2.0) {
        orient_rad -= kPi;
    }
    while (orient_rad <= -kPi / 2.0) {
        orient_rad += kPi;
    }
    out.orientation_deg = orient_rad * 180.0 / kPi;
    return out;
}

f64 comp_perimeter_th(ArrayRef<i32> rs, ArrayRef<i32> cs, i32 rmin, i32 rmax, i32 cmin, i32 cmax,
                      Allocator* a) {
    const i32 h = rmax - rmin + 1;
    const i32 w = cmax - cmin + 1;
    if (h <= 0 || w <= 0) {
        return 0.0;
    }
    const i32 hp = h + 2;
    const i32 wp = w + 2;
    Array<u8> mask(a);
    mask.assign(as<usize>(hp) * as<usize>(wp), u8{0});
    for (usize i = 0; i < rs.size(); ++i) {
        const i32 r = rs[i] - rmin + 1;
        const i32 c = cs[i] - cmin + 1;
        mask[as<usize>(r * wp + c)] = 1;
    }
    f64 sum = 0.0;
    for (i32 r = 0; r < hp - 1; ++r) {
        for (i32 c = 0; c < wp - 1; ++c) {
            const i32 p = (mask[as<usize>(r * wp + c)] ? 8 : 0) |
                          (mask[as<usize>(r * wp + c + 1)] ? 4 : 0) |
                          (mask[as<usize>((r + 1) * wp + c)] ? 2 : 0) |
                          (mask[as<usize>((r + 1) * wp + c + 1)] ? 1 : 0);
            sum += kPerimWeights[p];
        }
    }
    return sum;
}

f64 comp_perimeter_old(ArrayRef<i32> rs, ArrayRef<i32> cs, i32 rmin, i32 rmax, i32 cmin, i32 cmax,
                       Allocator* a) {
    const i32 h = rmax - rmin + 1;
    const i32 w = cmax - cmin + 1;
    if (h <= 0 || w <= 0) {
        return 0.0;
    }
    const i32 hp = h + 2;
    const i32 wp = w + 2;
    Array<u8> mask(a);
    mask.assign(as<usize>(hp) * as<usize>(wp), u8{0});
    for (usize i = 0; i < rs.size(); ++i) {
        const i32 r = rs[i] - rmin + 1;
        const i32 c = cs[i] - cmin + 1;
        mask[as<usize>(r * wp + c)] = 1;
    }
    i32 per = 0;
    for (i32 r = 1; r < hp - 1; ++r) {
        for (i32 c = 1; c < wp - 1; ++c) {
            if (!mask[as<usize>(r * wp + c)]) {
                continue;
            }
            if (!mask[as<usize>(r * wp + c - 1)]) {
                ++per;
            }
            if (!mask[as<usize>(r * wp + c + 1)]) {
                ++per;
            }
            if (!mask[as<usize>((r - 1) * wp + c)]) {
                ++per;
            }
            if (!mask[as<usize>((r + 1) * wp + c)]) {
                ++per;
            }
        }
    }
    return as<f64>(per);
}

f64 comp_euler(ArrayRef<i32> rs, ArrayRef<i32> cs, i32 rmin, i32 rmax, i32 cmin, i32 cmax, i32 conn,
               Allocator* a) {
    const i32 h = rmax - rmin + 1;
    const i32 w = cmax - cmin + 1;
    if (h <= 0 || w <= 0) {
        return 0.0;
    }
    const i32 hp = h + 2;
    const i32 wp = w + 2;
    Array<u8> mask(a);
    mask.assign(as<usize>(hp) * as<usize>(wp), u8{0});
    for (usize i = 0; i < rs.size(); ++i) {
        mask[as<usize>((rs[i] - rmin + 1) * wp + (cs[i] - cmin + 1))] = 1;
    }
    i32 n_q1 = 0;
    i32 n_q3 = 0;
    i32 n_qd = 0;
    for (i32 r = 0; r < hp - 1; ++r) {
        for (i32 c = 0; c < wp - 1; ++c) {
            const i32 p = (mask[as<usize>(r * wp + c)] ? 8 : 0) |
                          (mask[as<usize>(r * wp + c + 1)] ? 4 : 0) |
                          (mask[as<usize>((r + 1) * wp + c)] ? 2 : 0) |
                          (mask[as<usize>((r + 1) * wp + c + 1)] ? 1 : 0);
            const i32 pc = ((p >> 3) & 1) + ((p >> 2) & 1) + ((p >> 1) & 1) + (p & 1);
            if (pc == 1) {
                ++n_q1;
            } else if (pc == 3) {
                ++n_q3;
            } else if (p == 9 || p == 6) {
                ++n_qd;
            }
        }
    }
    if (conn == 4) {
        return as<f64>(n_q1 - n_q3 + 2 * n_qd) / 4.0;
    }
    return as<f64>(n_q1 - n_q3 - 2 * n_qd) / 4.0;
}

f64 comp_filled_area(ArrayRef<i32> rs, ArrayRef<i32> cs, i32 rmin, i32 rmax, i32 cmin, i32 cmax,
                     Allocator* a) {
    const i32 h = rmax - rmin + 1;
    const i32 w = cmax - cmin + 1;
    if (h <= 0 || w <= 0) {
        return 0.0;
    }
    const i32 hp = h + 2;
    const i32 wp = w + 2;
    const usize total = as<usize>(hp) * as<usize>(wp);
    Array<u8> mask(a);
    mask.assign(total, u8{0});
    for (usize i = 0; i < rs.size(); ++i) {
        mask[as<usize>((rs[i] - rmin + 1) * wp + (cs[i] - cmin + 1))] = 1;
    }
    Array<u8> visited(a);
    visited.assign(total, u8{0});
    Array<i32> queue(a);
    queue.reserve(total);
    auto push_if = [&](i32 r, i32 c) {
        if (r < 0 || c < 0 || r >= hp || c >= wp) {
            return;
        }
        const usize idx = as<usize>(r * wp + c);
        if (mask[idx] || visited[idx]) {
            return;
        }
        visited[idx] = 1;
        queue.push_back(as<i32>(idx));
    };
    for (i32 r = 0; r < hp; ++r) {
        push_if(r, 0);
        push_if(r, wp - 1);
    }
    for (i32 c = 0; c < wp; ++c) {
        push_if(0, c);
        push_if(hp - 1, c);
    }
    usize head = 0;
    while (head < queue.size()) {
        const i32 idx = queue[head++];
        const i32 r = idx / wp;
        const i32 c = idx - r * wp;
        push_if(r - 1, c);
        push_if(r + 1, c);
        push_if(r, c - 1);
        push_if(r, c + 1);
    }
    usize filled = 0;
    for (usize i = 0; i < total; ++i) {
        if (mask[i] || !visited[i]) {
            ++filled;
        }
    }
    return as<f64>(filled) - as<f64>(hp * wp - h * w);
}

f64 comp_convex_area(ArrayRef<i32> rs, ArrayRef<i32> cs, Allocator* a) {
    const usize n = rs.size();
    if (n == 0) {
        return 0.0;
    }
    Array<Point2D> pts(a);
    pts.reserve(4 * n);
    for (usize i = 0; i < n; ++i) {
        const f64 r = as<f64>(rs[i]);
        const f64 c = as<f64>(cs[i]);
        pts.push_back(Point2D{c - 0.5, r - 0.5});
        pts.push_back(Point2D{c + 0.5, r - 0.5});
        pts.push_back(Point2D{c - 0.5, r + 0.5});
        pts.push_back(Point2D{c + 0.5, r + 0.5});
    }
    return convex_hull_area(pts, a);
}

} // namespace

Result<i32> bwlabel_2d(MatRef<u8> bw, i32 conn, MutMatRef<i32> out_labels, Allocator* alloc) {
    const usize height = bw.rows();
    const usize width = bw.cols();
    const usize total = height * width;
    if (bw.empty() || out_labels.rows() != height || out_labels.cols() != width) {
        return ErrorCode::InvalidArgument;
    }
    i32* labels_col_major = out_labels.data();
    fill(labels_col_major, labels_col_major + total, i32{0});

    ArenaTemp scratch = keel::get_scratch(alloc);
    Allocator* a = scratch.allocator();
    const ColumnRuns cr = extract_column_runs(bw, conn, a);
    for (const BwRun& run : cr.runs) {
        i32* col_ptr = labels_col_major + as<usize>(run.c) * height;
        fill(col_ptr + run.r0, col_ptr + run.r1 + 1, run.label);
    }
    return cr.num_labels;
}

Result<BwColumnRunsResult> bw_column_runs_2d(MatRef<u8> bw, i32 conn, Allocator* alloc) {
    if (bw.empty()) {
        return ErrorCode::InvalidArgument;
    }
    if (conn != 4 && conn != 8) {
        conn = 8;
    }
    Allocator* out_alloc = alloc ? alloc : default_allocator();
    ArenaTemp scratch = keel::get_scratch(alloc);
    return extract_column_runs(bw, conn, scratch.allocator(), out_alloc);
}

Result<i32> bwlabel_3d(VolRef<u8> vol, i32 conn, MutVolRef<i32> out_labels, Allocator* alloc) {
    const usize height = vol.extent(0);
    const usize width = vol.extent(1);
    const usize depth = vol.extent(2);
    const usize total = height * width * depth;
    if (vol.empty() || out_labels.extent(0) != height || out_labels.extent(1) != width ||
        out_labels.extent(2) != depth) {
        return ErrorCode::InvalidArgument;
    }
    const u8* vol_col_major = vol.data();
    i32* labels_col_major = out_labels.data();
    fill(labels_col_major, labels_col_major + total, i32{0});
    if (conn == 0) {
        conn = (depth > 1) ? 26 : 8;
    }
    const i32 max_dist =
        (depth > 1) ? ((conn == 6) ? 1 : (conn == 18 ? 2 : 3)) : ((conn == 4) ? 1 : 2);

    ArenaTemp scratch = keel::get_scratch(alloc);
    Allocator* a = scratch.allocator();
    Array<i32> parent(a);
    parent.push_back(0);
    Array<i32> sz(a);
    sz.push_back(0);

    auto find = [&](i32 x) noexcept -> i32 {
        while (parent[as<usize>(x)] != x) {
            parent[as<usize>(x)] = parent[as<usize>(parent[as<usize>(x)])];
            x = parent[as<usize>(x)];
        }
        return x;
    };

    const i32 h = as<i32>(height);
    const i32 w = as<i32>(width);
    const i32 d_max = as<i32>(depth);
    i32 next_label = 1;
    for (i32 d = 0; d < d_max; ++d) {
        for (i32 c = 0; c < w; ++c) {
            for (i32 r = 0; r < h; ++r) {
                const usize idx = (as<usize>(d) * width + as<usize>(c)) * height + as<usize>(r);
                if (!vol_col_major[idx]) {
                    continue;
                }
                const i32 node = next_label++;
                parent.push_back(node);
                sz.push_back(1);
                labels_col_major[idx] = node;
                for (i32 dd = -1; dd <= 0; ++dd) {
                    if (d + dd < 0) {
                        continue;
                    }
                    for (i32 dc = -1; dc <= (dd == 0 ? 0 : 1); ++dc) {
                        if (c + dc < 0 || c + dc >= w) {
                            continue;
                        }
                        for (i32 dr = -1; dr <= ((dd == 0 && dc == 0) ? -1 : 1); ++dr) {
                            if (r + dr < 0 || r + dr >= h) {
                                continue;
                            }
                            if (abs(dr) + abs(dc) + abs(dd) > max_dist) {
                                continue;
                            }
                            const usize nidx =
                                (as<usize>(d + dd) * width + as<usize>(c + dc)) * height +
                                as<usize>(r + dr);
                            const i32 nl = labels_col_major[nidx];
                            if (nl) {
                                const i32 x = find(node);
                                const i32 y = find(nl);
                                if (x != y) {
                                    if (sz[as<usize>(x)] > sz[as<usize>(y)]) {
                                        parent[as<usize>(y)] = x;
                                        sz[as<usize>(x)] += sz[as<usize>(y)];
                                    } else {
                                        parent[as<usize>(x)] = y;
                                        sz[as<usize>(y)] += sz[as<usize>(x)];
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    Array<i32> remap(a);
    remap.assign(parent.size(), i32{0});
    i32 num_k = 0;
    for (usize k = 1; k < parent.size(); ++k) {
        if (parent[k] == as<i32>(k)) {
            remap[k] = ++num_k;
        }
    }
    for (usize i = 0; i < total; ++i) {
        if (labels_col_major[i] == 0) {
            continue;
        }
        labels_col_major[i] = remap[as<usize>(find(labels_col_major[i]))];
    }
    return num_k;
}

Error bwperim_2d(MatRef<u8> bw, i32 conn, MutMatRef<u8> out) noexcept {
    const usize height = bw.rows();
    const usize width = bw.cols();
    if (bw.empty() || out.rows() != height || out.cols() != width) {
        return Error{ErrorCode::InvalidArgument, 0};
    }
    if (conn != 4) {
        conn = 8;
    }
    const u8* bw_col_major = bw.data();
    u8* out_col_major = out.data();
    const i32 h = as<i32>(height);
    const i32 w = as<i32>(width);

    auto eval_pix = [&](i32 c, i32 r) noexcept {
        const usize idx = as<usize>(c) * height + as<usize>(r);
        if (!bw_col_major[idx]) {
            out_col_major[idx] = u8{0};
            return;
        }
        bool boundary = false;
        for (i32 dr = -1; dr <= 1 && !boundary; ++dr) {
            for (i32 dc = -1; dc <= 1 && !boundary; ++dc) {
                if (dr == 0 && dc == 0) {
                    continue;
                }
                if (conn == 4 && abs(dr) + abs(dc) > 1) {
                    continue;
                }
                const i32 rr = r + dr;
                const i32 cc = c + dc;
                if (rr < 0 || rr >= h || cc < 0 || cc >= w) {
                    boundary = true;
                    break;
                }
                if (!bw_col_major[as<usize>(cc) * height + as<usize>(rr)]) {
                    boundary = true;
                }
            }
        }
        out_col_major[idx] = boundary ? u8{1} : u8{0};
    };

    if (height >= usize{3} && width >= usize{3} && bw_col_major != out_col_major) {
        detail::bwperim_interior(bw_col_major, out_col_major, height, width, conn);
        for (i32 r = 0; r < h; ++r) {
            eval_pix(0, r);
            eval_pix(w - 1, r);
        }
        for (i32 c = 1; c + 1 < w; ++c) {
            eval_pix(c, 0);
            eval_pix(c, h - 1);
        }
        return Error::ok();
    }

    for (i32 c = 0; c < w; ++c) {
        for (i32 r = 0; r < h; ++r) {
            eval_pix(c, r);
        }
    }
    return Error::ok();
}

Error bwareaopen_2d(MatRef<u8> bw, i32 min_area, i32 conn, MutMatRef<u8> out, Allocator* alloc) {
    const usize height = bw.rows();
    const usize width = bw.cols();
    const usize total = height * width;
    if (bw.empty() || out.rows() != height || out.cols() != width) {
        return Error{ErrorCode::InvalidArgument, 0};
    }
    if (min_area < 1) {
        min_area = 1;
    }
    ArenaTemp scratch = keel::get_scratch(alloc);
    Allocator* a = scratch.allocator();
    const ColumnRuns cr = extract_column_runs(bw, conn, a);
    u8* out_col_major = out.data();
    fill(out_col_major, out_col_major + total, u8{0});
    if (cr.num_labels == 0) {
        return Error::ok();
    }
    Array<i32> count(a);
    count.assign(as<usize>(cr.num_labels) + usize{1}, i32{0});
    for (const BwRun& run : cr.runs) {
        count[as<usize>(run.label)] += (run.r1 - run.r0 + 1);
    }
    for (const BwRun& run : cr.runs) {
        if (count[as<usize>(run.label)] >= min_area) {
            u8* col_ptr = out_col_major + as<usize>(run.c) * height;
            fill(col_ptr + run.r0, col_ptr + run.r1 + 1, u8{1});
        }
    }
    return Error::ok();
}

Error bwareafilt_2d(MatRef<u8> bw, f64 lo, f64 hi, usize n_keep, bool keep_largest, i32 conn,
                    MutMatRef<u8> out, Allocator* alloc) {
    const usize height = bw.rows();
    const usize width = bw.cols();
    const usize total = height * width;
    if (bw.empty() || out.rows() != height || out.cols() != width) {
        return Error{ErrorCode::InvalidArgument, 0};
    }
    u8* out_col_major = out.data();
    fill(out_col_major, out_col_major + total, u8{0});
    ArenaTemp scratch = keel::get_scratch(alloc);
    Allocator* a = scratch.allocator();
    Array<i32> labels(a);
    labels.resize(total);
    KEEL_TRY_ASSIGN(const i32 num_k,
                    bwlabel_2d(bw, conn, MutMatRef<i32>(labels.as_mut_ref(), height, width), a));
    if (num_k == 0) {
        return Error::ok();
    }

    Array<usize> area(a);
    area.assign(as<usize>(num_k) + 1, usize{0});
    for (usize i = 0; i < total; ++i) {
        if (labels[i] > 0) {
            ++area[as<usize>(labels[i])];
        }
    }

    Array<u8> keep(a);
    keep.assign(as<usize>(num_k) + 1, u8{0});
    if (n_keep > 0) {
        Array<i32> idx(a);
        idx.reserve(as<usize>(num_k));
        for (i32 k = 1; k <= num_k; ++k) {
            idx.push_back(k);
        }
        if (keep_largest) {
            sort(idx.begin(), idx.end(), [&](i32 x, i32 y) noexcept {
                if (area[as<usize>(x)] != area[as<usize>(y)]) {
                    return area[as<usize>(x)] > area[as<usize>(y)];
                }
                return x < y;
            });
        } else {
            sort(idx.begin(), idx.end(), [&](i32 x, i32 y) noexcept {
                if (area[as<usize>(x)] != area[as<usize>(y)]) {
                    return area[as<usize>(x)] < area[as<usize>(y)];
                }
                return x < y;
            });
        }
        const usize take = min(n_keep, idx.size());
        for (usize i = 0; i < take; ++i) {
            keep[as<usize>(idx[i])] = 1;
        }
    } else {
        for (i32 k = 1; k <= num_k; ++k) {
            const f64 ar = as<f64>(area[as<usize>(k)]);
            keep[as<usize>(k)] = (ar >= lo && ar <= hi) ? u8{1} : u8{0};
        }
    }

    for (usize i = 0; i < total; ++i) {
        const i32 k = labels[i];
        out_col_major[i] = (k > 0 && keep[as<usize>(k)]) ? u8{1} : u8{0};
    }
    return Error::ok();
}

Error bwselect_2d(MatRef<u8> bw, ArrayRef<i32> seed_rows, ArrayRef<i32> seed_cols, i32 conn,
                  MutMatRef<u8> out, Allocator* alloc) {
    const usize height = bw.rows();
    const usize width = bw.cols();
    const usize total = height * width;
    if (bw.empty() || out.rows() != height || out.cols() != width ||
        seed_rows.size() != seed_cols.size()) {
        return Error{ErrorCode::InvalidArgument, 0};
    }
    u8* out_col_major = out.data();
    fill(out_col_major, out_col_major + total, u8{0});
    ArenaTemp scratch = keel::get_scratch(alloc);
    Allocator* a = scratch.allocator();
    Array<i32> labels(a);
    labels.resize(total);
    KEEL_TRY_ASSIGN(const i32 num_k,
                    bwlabel_2d(bw, conn, MutMatRef<i32>(labels.as_mut_ref(), height, width), a));
    if (num_k == 0) {
        return Error::ok();
    }

    const i32 h = as<i32>(height);
    const i32 w = as<i32>(width);
    const usize n_seed = seed_rows.size();
    Array<u8> keep(a);
    keep.assign(as<usize>(num_k) + 1, u8{0});
    for (usize s = 0; s < n_seed; ++s) {
        const i32 r = seed_rows[s];
        const i32 c = seed_cols[s];
        if (r < 0 || r >= h || c < 0 || c >= w) {
            continue;
        }
        const i32 k = labels[as<usize>(c) * height + as<usize>(r)];
        if (k > 0) {
            keep[as<usize>(k)] = 1;
        }
    }
    for (usize i = 0; i < total; ++i) {
        const i32 k = labels[i];
        out_col_major[i] = (k > 0 && keep[as<usize>(k)]) ? u8{1} : u8{0};
    }
    return Error::ok();
}

Result<f64> bweuler_2d(MatRef<u8> bw, i32 conn) noexcept {
    if (bw.empty() || (conn != 4 && conn != 8)) {
        return ErrorCode::InvalidArgument;
    }
    const usize height = bw.rows();
    const usize width = bw.cols();
    const u8* bw_col_major = bw.data();
    static constexpr i32 kLut8[16] = {0, 1, 1, 0, 1, 0, -2, -1, 1, -2, 0, -1, 0, -1, -1, 0};
    static constexpr i32 kLut4[16] = {0, 1, 1, 0, 1, 0, 2, -1, 1, 2, 0, -1, 0, -1, -1, 0};
    const i32* lut = (conn == 4) ? kLut4 : kLut8;
    const i32 m = as<i32>(height);
    const i32 n = as<i32>(width);
    auto get = [&](i32 r, i32 c) noexcept -> i32 {
        if (r < 0 || c < 0 || r >= m || c >= n) {
            return 0;
        }
        return bw_col_major[as<usize>(c) * height + as<usize>(r)] ? 1 : 0;
    };
    i32 sum = 0;
    for (i32 r = 0; r <= m; ++r) {
        for (i32 c = 0; c <= n; ++c) {
            const i32 idx =
                get(r - 1, c - 1) + 2 * get(r, c - 1) + 4 * get(r - 1, c) + 8 * get(r, c);
            sum += lut[idx];
        }
    }
    return as<f64>(sum) / 4.0;
}

Error bwdist_euclidean_2d(MatRef<u8> bw, MutMatRef<f64> out_dist, Allocator* alloc) {
    const usize height = bw.rows();
    const usize width = bw.cols();
    const usize total = height * width;
    if (bw.empty() || out_dist.rows() != height || out_dist.cols() != width) {
        return Error{ErrorCode::InvalidArgument, 0};
    }
    const u8* bw_col_major = bw.data();
    f64* out_dist_col_major = out_dist.data();
    ArenaTemp scratch = keel::get_scratch(alloc);
    Allocator* a = scratch.allocator();
    const f64 inf = Limits<f64>::infinity();
    const usize max_dim = max(height, width);
    constexpr usize kTile = 32;

    Array<f64> g_rm(a);
    g_rm.resize(total);
    Array<f64> slab_in(a);
    slab_in.resize(kTile * max_dim);

    // Pass 1: exact vertical 1D squared distance per contiguous column, then tile-transpose to row-major.
    const i64 inf_steps = as<i64>(height + width + usize{1});
    for (usize c0 = 0; c0 < width; c0 += kTile) {
        const usize cw = min(kTile, width - c0);
        for (usize j = 0; j < cw; ++j) {
            const u8* col = bw_col_major + (c0 + j) * height;
            f64* cbuf = slab_in.data() + j * height;
            i64 d = inf_steps;
            for (usize r = 0; r < height; ++r) {
                d = (col[r] != u8{0}) ? i64{0} : (d + i64{1});
                cbuf[r] = (d >= inf_steps) ? inf : as<f64>(d);
            }
            d = inf_steps;
            for (usize r = height; r-- > 0;) {
                d = (col[r] != u8{0}) ? i64{0} : (d + i64{1});
                const f64 bd = as<f64>(d);
                if (d < inf_steps && bd < cbuf[r]) {
                    cbuf[r] = bd;
                }
                const f64 best = cbuf[r];
                cbuf[r] = is_inf(best) ? inf : (best * best);
            }
        }
        for (usize r0 = 0; r0 < height; r0 += kTile) {
            const usize rh = min(kTile, height - r0);
            f64 tile[kTile][kTile + 1];
            for (usize j = 0; j < cw; ++j) {
                const f64* src = slab_in.data() + j * height + r0;
                for (usize i = 0; i < rh; ++i) {
                    tile[i][j] = src[i];
                }
            }
            for (usize i = 0; i < rh; ++i) {
                f64* dst = g_rm.data() + (r0 + i) * width + c0;
                for (usize j = 0; j < cw; ++j) {
                    dst[j] = tile[i][j];
                }
            }
        }
    }

    // Pass 2: horizontal 1D parabolic DT along contiguous rows, then sqrt + tile-transpose to col-major.
    Array<i64> vbuf(a);
    vbuf.resize(width);
    Array<f64> zbuf(a);
    zbuf.resize(width + usize{1});
    Array<f64> slab_out(a);
    slab_out.resize(kTile * width);

    for (usize r0 = 0; r0 < height; r0 += kTile) {
        const usize rh = min(kTile, height - r0);
        for (usize i = 0; i < rh; ++i) {
            const f64* row_in = g_rm.data() + (r0 + i) * width;
            f64* row_out = slab_out.data() + i * width;
            dt_1d_parabolic(ArrayRef<f64>(row_in, width),
                            MutArrayRef<f64>(row_out, width),
                            MutArrayRef<i64>(vbuf.data(), width),
                            MutArrayRef<f64>(zbuf.data(), width + usize{1}));
            for (usize c = 0; c < width; ++c) {
                const f64 sq = row_out[c];
                row_out[c] = is_inf(sq) ? inf : keel::sqrt(sq);
            }
        }
        for (usize c0 = 0; c0 < width; c0 += kTile) {
            const usize cw = min(kTile, width - c0);
            f64 tile[kTile][kTile + 1];
            for (usize i = 0; i < rh; ++i) {
                const f64* src = slab_out.data() + i * width + c0;
                for (usize j = 0; j < cw; ++j) {
                    tile[j][i] = src[j];
                }
            }
            for (usize j = 0; j < cw; ++j) {
                f64* dst = out_dist_col_major + (c0 + j) * height + r0;
                for (usize i = 0; i < rh; ++i) {
                    dst[i] = tile[j][i];
                }
            }
        }
    }
    return Error::ok();
}

Result<f64> bwarea_2d(MatRef<u8> bw) noexcept {
    if (bw.empty()) {
        return ErrorCode::InvalidArgument;
    }
    const usize height = bw.rows();
    const usize width = bw.cols();
    const u8* bp = bw.data();
    static constexpr i32 kPrattLut[16] = {0, 2, 2, 4, 2, 4, 6, 7, 2, 6, 4, 7, 4, 7, 7, 8};
    const i32 m = as<i32>(height);
    const i32 n = as<i32>(width);
    auto get = [&](i32 r, i32 c) noexcept -> i32 {
        if (r < 0 || c < 0 || r >= m || c >= n) return 0;
        return bp[as<usize>(c) * height + as<usize>(r)] ? 1 : 0;
    };
    i64 sum = 0;
    for (i32 r = 0; r <= m; ++r) {
        for (i32 c = 0; c <= n; ++c) {
            const i32 idx = get(r - 1, c - 1) + 2 * get(r, c - 1) + 4 * get(r - 1, c) + 8 * get(r, c);
            sum += kPrattLut[idx];
        }
    }
    return as<f64>(sum) / 8.0;
}

Error bwperim_3d(VolRef<u8> bw, i32 conn, MutVolRef<u8> out) noexcept {
    const usize H = bw.extent(0), W = bw.extent(1), D = bw.extent(2);
    if (bw.empty() || out.extent(0) != H || out.extent(1) != W || out.extent(2) != D) {
        return Error{ErrorCode::InvalidArgument, 0};
    }
    if (conn != 6 && conn != 18) conn = 26;
    const i32 max_dist = (conn == 6) ? 1 : ((conn == 18) ? 2 : 3);
    const u8* bp = bw.data();
    u8* op = out.data();
    const i32 hi = as<i32>(H), wi = as<i32>(W), di = as<i32>(D);
    const usize hw = H * W;

    for (i32 p = 0; p < di; ++p) {
        for (i32 c = 0; c < wi; ++c) {
            for (i32 r = 0; r < hi; ++r) {
                const usize idx = as<usize>(p) * hw + as<usize>(c) * H + as<usize>(r);
                if (!bp[idx]) {
                    op[idx] = u8{0};
                    continue;
                }
                bool boundary = false;
                for (i32 dp = -1; dp <= 1 && !boundary; ++dp) {
                    for (i32 dc = -1; dc <= 1 && !boundary; ++dc) {
                        for (i32 dr = -1; dr <= 1 && !boundary; ++dr) {
                            if (dr == 0 && dc == 0 && dp == 0) continue;
                            if (abs(dr) + abs(dc) + abs(dp) > max_dist) continue;
                            const i32 rr = r + dr, cc = c + dc, pp = p + dp;
                            if (rr < 0 || rr >= hi || cc < 0 || cc >= wi || pp < 0 || pp >= di ||
                                !bp[as<usize>(pp) * hw + as<usize>(cc) * H + as<usize>(rr)]) {
                                boundary = true;
                            }
                        }
                    }
                }
                op[idx] = boundary ? u8{1} : u8{0};
            }
        }
    }
    return Error::ok();
}

Error bwareaopen_3d(VolRef<u8> bw, i32 min_area, i32 conn, MutVolRef<u8> out, Allocator* alloc) {
    const usize H = bw.extent(0), W = bw.extent(1), D = bw.extent(2);
    const usize total = H * W * D;
    if (bw.empty() || out.extent(0) != H || out.extent(1) != W || out.extent(2) != D) {
        return Error{ErrorCode::InvalidArgument, 0};
    }
    if (conn != 6 && conn != 18) conn = 26;
    if (min_area < 1) {
        const u8* bp = bw.data();
        u8* op = out.data();
        for (usize i = 0; i < total; ++i) op[i] = bp[i] ? u8{1} : u8{0};
        return Error::ok();
    }
    ArenaTemp scratch = get_scratch(alloc);
    Allocator* a = scratch.allocator();
    Array<i32> labels(total, 0, a);
    KEEL_TRY_ASSIGN(const i32 kmax,
                    bwlabel_3d(bw, conn, MutVolRef<i32>(labels.as_mut_ref(), H, W, D), a));
    u8* op = out.data();
    fill(op, op + total, u8{0});
    if (kmax == 0) return Error::ok();
    Array<i32> counts(as<usize>(kmax) + 1, 0, a);
    for (usize i = 0; i < total; ++i) {
        if (labels[i] > 0) counts[as<usize>(labels[i])] += 1;
    }
    for (usize i = 0; i < total; ++i) {
        const i32 lbl = labels[i];
        if (lbl > 0 && counts[as<usize>(lbl)] >= min_area) op[i] = u8{1};
    }
    return Error::ok();
}

Error bwdist_euclidean_3d(VolRef<u8> bw, MutVolRef<f64> out_dist, Allocator* alloc) {
    const usize H = bw.extent(0), W = bw.extent(1), D = bw.extent(2);
    const usize total = H * W * D;
    if (bw.empty() || out_dist.extent(0) != H || out_dist.extent(1) != W ||
        out_dist.extent(2) != D) {
        return Error{ErrorCode::InvalidArgument, 0};
    }
    ArenaTemp scratch = get_scratch(alloc);
    Allocator* a = scratch.allocator();
    const f64 inf = Limits<f64>::infinity();
    const usize max_dim = max(H, max(W, D));
    const usize hw = H * W;
    const u8* bp = bw.data();
    f64* dp = out_dist.data();

    Array<f64> tmp1(total, inf, a);
    // Pass 1: along rows r for each (p, c)
    const i64 inf_steps = as<i64>(H + 1);
    for (usize p = 0; p < D; ++p) {
        for (usize c = 0; c < W; ++c) {
            const usize off = p * hw + c * H;
            i64 dist = inf_steps;
            for (usize r = 0; r < H; ++r) {
                dist = (bp[off + r] != u8{0}) ? i64{0} : (dist + i64{1});
                tmp1[off + r] = (dist >= inf_steps) ? inf : as<f64>(dist);
            }
            dist = inf_steps;
            for (usize r = H; r-- > 0;) {
                dist = (bp[off + r] != u8{0}) ? i64{0} : (dist + i64{1});
                const f64 bd = as<f64>(dist);
                if (dist < inf_steps && bd < tmp1[off + r]) tmp1[off + r] = bd;
                const f64 best = tmp1[off + r];
                tmp1[off + r] = is_inf(best) ? inf : (best * best);
            }
        }
    }

    Array<f64> line_in(max_dim, a);
    Array<f64> line_out(max_dim, a);
    Array<i64> vbuf(max_dim, a);
    Array<f64> zbuf(max_dim + 1, a);

    // Pass 2: along cols c for each (p, r) -> write to dp
    for (usize p = 0; p < D; ++p) {
        for (usize r = 0; r < H; ++r) {
            for (usize c = 0; c < W; ++c) line_in[c] = tmp1[p * hw + c * H + r];
            dt_1d_parabolic(ArrayRef<f64>(line_in.data(), W), MutArrayRef<f64>(line_out.data(), W),
                            MutArrayRef<i64>(vbuf.data(), W), MutArrayRef<f64>(zbuf.data(), W + 1));
            for (usize c = 0; c < W; ++c) dp[p * hw + c * H + r] = line_out[c];
        }
    }

    // Pass 3: along pages p for each (c, r) -> sqrt to dp
    for (usize c = 0; c < W; ++c) {
        for (usize r = 0; r < H; ++r) {
            for (usize p = 0; p < D; ++p) line_in[p] = dp[p * hw + c * H + r];
            dt_1d_parabolic(ArrayRef<f64>(line_in.data(), D), MutArrayRef<f64>(line_out.data(), D),
                            MutArrayRef<i64>(vbuf.data(), D), MutArrayRef<f64>(zbuf.data(), D + 1));
            for (usize p = 0; p < D; ++p) {
                const f64 sq = line_out[p];
                dp[p * hw + c * H + r] = is_inf(sq) ? inf : keel::sqrt(sq);
            }
        }
    }
    return Error::ok();
}

Error bwdist_idx_3d(VolRef<u8> bw, MutVolRef<u32> out_idx, Allocator* alloc) {
    const usize H = bw.extent(0), W = bw.extent(1), D = bw.extent(2);
    const usize total = H * W * D;
    if (bw.empty() || out_idx.extent(0) != H || out_idx.extent(1) != W ||
        out_idx.extent(2) != D) {
        return Error{ErrorCode::InvalidArgument, 0};
    }
    ArenaTemp scratch = get_scratch(alloc);
    Allocator* a = scratch.allocator();
    const f64 inf = Limits<f64>::infinity();
    const usize max_dim = max(H, max(W, D));
    const usize hw = H * W;
    const u8* bp = bw.data();
    u32* ip = out_idx.data();

    Array<f64> d1(total, inf, a);
    Array<f64> d2(total, inf, a);
    Array<u32> idx1(total, u32{0}, a);

    const i64 inf_steps = as<i64>(H + 1);
    for (usize p = 0; p < D; ++p) {
        for (usize c = 0; c < W; ++c) {
            const usize off = p * hw + c * H;
            i64 dist = inf_steps;
            u32 cur_idx = u32{0};
            for (usize r = 0; r < H; ++r) {
                if (bp[off + r] != u8{0}) {
                    dist = 0;
                    cur_idx = as<u32>(off + r + 1);
                } else {
                    dist += 1;
                }
                d1[off + r] = (dist >= inf_steps) ? inf : as<f64>(dist);
                idx1[off + r] = cur_idx;
            }
            dist = inf_steps;
            cur_idx = u32{0};
            for (usize r = H; r-- > 0;) {
                if (bp[off + r] != u8{0}) {
                    dist = 0;
                    cur_idx = as<u32>(off + r + 1);
                } else {
                    dist += 1;
                }
                const f64 bd = as<f64>(dist);
                // Strictly `<`: on tie, keep smaller r (forward pass linear index).
                if (dist < inf_steps && bd < d1[off + r]) {
                    d1[off + r] = bd;
                    idx1[off + r] = cur_idx;
                }
                const f64 best = d1[off + r];
                d1[off + r] = is_inf(best) ? inf : (best * best);
            }
        }
    }

    Array<f64> f_in(max_dim, a), d_out(max_dim, a);
    Array<u32> idx_in(max_dim, a), idx_out(max_dim, a);
    Array<i64> vbuf(max_dim, a);
    Array<f64> zbuf(max_dim + 1, a);

    // Pass 2: along cols c
    for (usize p = 0; p < D; ++p) {
        for (usize r = 0; r < H; ++r) {
            for (usize c = 0; c < W; ++c) {
                const usize pos = p * hw + c * H + r;
                f_in[c] = d1[pos];
                idx_in[c] = idx1[pos];
            }
            dt_1d_parabolic_idx(ArrayRef<f64>(f_in.data(), W), ArrayRef<u32>(idx_in.data(), W),
                                MutArrayRef<f64>(d_out.data(), W), MutArrayRef<u32>(idx_out.data(), W),
                                MutArrayRef<i64>(vbuf.data(), W), MutArrayRef<f64>(zbuf.data(), W + 1));
            for (usize c = 0; c < W; ++c) {
                const usize pos = p * hw + c * H + r;
                d2[pos] = d_out[c];
                ip[pos] = idx_out[c];
            }
        }
    }

    // Pass 3: along pages p -> write final 1-based idx into ip
    for (usize c = 0; c < W; ++c) {
        for (usize r = 0; r < H; ++r) {
            for (usize p = 0; p < D; ++p) {
                const usize pos = p * hw + c * H + r;
                f_in[p] = d2[pos];
                idx_in[p] = ip[pos];
            }
            dt_1d_parabolic_idx(ArrayRef<f64>(f_in.data(), D), ArrayRef<u32>(idx_in.data(), D),
                                MutArrayRef<f64>(d_out.data(), D), MutArrayRef<u32>(idx_out.data(), D),
                                MutArrayRef<i64>(vbuf.data(), D), MutArrayRef<f64>(zbuf.data(), D + 1));
            for (usize p = 0; p < D; ++p) {
                ip[p * hw + c * H + r] = idx_out[p];
            }
        }
    }
    return Error::ok();
}

Result<BoundariesResult> bwboundaries_2d(MatRef<u8> bw, i32 conn, MutMatRef<i32> out_labels,
                                         Allocator* alloc) {
    const usize height = bw.rows();
    const usize width = bw.cols();
    const usize total = height * width;
    if (bw.empty() || out_labels.rows() != height || out_labels.cols() != width) {
        return ErrorCode::InvalidArgument;
    }
    if (conn != 4) {
        conn = 8;
    }
    BoundariesResult res(alloc);
    ArenaTemp scratch = keel::get_scratch(alloc);
    Allocator* a = scratch.allocator();
    KEEL_TRY_ASSIGN(const i32 num_labels_out, bwlabel_2d(bw, conn, out_labels, a));
    res.num_labels = num_labels_out;
    res.offsets.push_back(0);
    if (num_labels_out == 0) {
        return res;
    }

    const i32* labels_col_major = out_labels.data();
    const i32 h = as<i32>(height);
    const i32 w = as<i32>(width);
    // Start-pixel scan: first encounter in row-major order is topmost-leftmost.
    Array<i32> start_r(a);
    start_r.assign(as<usize>(num_labels_out) + 1, i32{-1});
    Array<i32> start_c(a);
    start_c.assign(as<usize>(num_labels_out) + 1, i32{-1});
    i32 remaining = num_labels_out;
    for (i32 r = 0; r < h && remaining > 0; ++r) {
        for (i32 c = 0; c < w; ++c) {
            const i32 lab = labels_col_major[as<usize>(c) * height + as<usize>(r)];
            if (lab > 0 && start_r[as<usize>(lab)] < 0) {
                start_r[as<usize>(lab)] = r;
                start_c[as<usize>(lab)] = c;
                --remaining;
            }
        }
    }

    static constexpr i32 kDr[8] = {0, 1, 1, 1, 0, -1, -1, -1};
    static constexpr i32 kDc[8] = {1, 1, 0, -1, -1, -1, 0, 1};
    auto is_fg = [&](i32 r, i32 c, i32 target) noexcept -> bool {
        if (r < 0 || r >= h || c < 0 || c >= w) {
            return false;
        }
        return labels_col_major[as<usize>(c) * height + as<usize>(r)] == target;
    };

    const usize cap = total * 4;
    for (i32 lab = 1; lab <= num_labels_out; ++lab) {
        const i32 r0 = start_r[as<usize>(lab)];
        const i32 c0 = start_c[as<usize>(lab)];
        res.points.push_back(BoundaryPoint{as<i64>(r0), as<i64>(c0)});

        bool has_nb = false;
        for (i32 d = 0; d < 8; ++d) {
            if (is_fg(r0 + kDr[d], c0 + kDc[d], lab)) {
                has_nb = true;
                break;
            }
        }
        if (!has_nb) {
            res.offsets.push_back(res.points.size());
            continue;
        }

        i32 prev_dir = (conn == 8) ? 7 : 6;
        i32 cur_r = r0;
        i32 cur_c = c0;
        usize iter = 0;
        while (iter++ < cap) {
            i32 found = -1;
            for (i32 step = 1; step <= 8; ++step) {
                const i32 d = (prev_dir + step) % 8;
                if (conn == 4 && (d & 1)) {
                    continue;
                }
                if (is_fg(cur_r + kDr[d], cur_c + kDc[d], lab)) {
                    found = d;
                    break;
                }
            }
            if (found < 0) {
                break;
            }
            const i32 nr = cur_r + kDr[found];
            const i32 nc = cur_c + kDc[found];
            prev_dir = (found + 4) % 8;
            res.points.push_back(BoundaryPoint{as<i64>(nr), as<i64>(nc)});
            if (nr == r0 && nc == c0) {
                break;
            }
            cur_r = nr;
            cur_c = nc;
        }
        res.offsets.push_back(res.points.size());
    }
    return res;
}

namespace {

void trace_label_components_cw(MatRef<i32> labels, i32 num_labels, i32 conn,
                               Array<BoundaryPoint>& points, Array<usize>& offsets,
                               Array<i32>& out_start_r, Array<i32>& out_start_c,
                               Allocator* scratch_alloc) {
    if (num_labels <= 0) return;
    const usize height = labels.rows();
    const usize width = labels.cols();
    const usize total = height * width;
    const i32 h = as<i32>(height);
    const i32 w = as<i32>(width);
    const i32* lp = labels.data();
    out_start_r.assign(as<usize>(num_labels) + 1, i32{-1});
    out_start_c.assign(as<usize>(num_labels) + 1, i32{-1});

    i32 remaining = num_labels;
    for (i32 r = 0; r < h && remaining > 0; ++r) {
        for (i32 c = 0; c < w; ++c) {
            const i32 lab = lp[as<usize>(c) * height + as<usize>(r)];
            if (lab > 0 && lab <= num_labels && out_start_r[as<usize>(lab)] < 0) {
                out_start_r[as<usize>(lab)] = r;
                out_start_c[as<usize>(lab)] = c;
                --remaining;
            }
        }
    }

    static constexpr i32 kDr[8] = {0, 1, 1, 1, 0, -1, -1, -1};
    static constexpr i32 kDc[8] = {1, 1, 0, -1, -1, -1, 0, 1};
    auto is_fg = [&](i32 r, i32 c, i32 target) noexcept -> bool {
        if (r < 0 || r >= h || c < 0 || c >= w) return false;
        return lp[as<usize>(c) * height + as<usize>(r)] == target;
    };

    const usize cap = total * 4;
    for (i32 lab = 1; lab <= num_labels; ++lab) {
        const i32 r0 = out_start_r[as<usize>(lab)];
        const i32 c0 = out_start_c[as<usize>(lab)];
        if (r0 < 0) {
            offsets.push_back(points.size());
            continue;
        }
        points.push_back(BoundaryPoint{as<i64>(r0), as<i64>(c0)});
        bool has_nb = false;
        for (i32 d = 0; d < 8; ++d) {
            if (conn == 4 && (d & 1)) continue;
            if (is_fg(r0 + kDr[d], c0 + kDc[d], lab)) {
                has_nb = true;
                break;
            }
        }
        if (!has_nb) {
            offsets.push_back(points.size());
            continue;
        }
        i32 prev_dir = (conn == 8) ? 7 : 6;
        i32 cur_r = r0, cur_c = c0;
        usize iter = 0;
        while (iter++ < cap) {
            i32 found = -1;
            for (i32 step = 1; step <= 8; ++step) {
                const i32 d = (prev_dir + step) % 8;
                if (conn == 4 && (d & 1)) continue;
                if (is_fg(cur_r + kDr[d], cur_c + kDc[d], lab)) {
                    found = d;
                    break;
                }
            }
            if (found < 0) break;
            const i32 nr = cur_r + kDr[found];
            const i32 nc = cur_c + kDc[found];
            prev_dir = (found + 4) % 8;
            points.push_back(BoundaryPoint{as<i64>(nr), as<i64>(nc)});
            if (nr == r0 && nc == c0) break;
            cur_r = nr;
            cur_c = nc;
        }
        offsets.push_back(points.size());
    }
    keel::discard(scratch_alloc);
}

} // namespace

Result<BoundariesHolesResult> bwboundaries_holes_2d(
    MatRef<u8> bw, i32 conn, bool include_holes, MutMatRef<i32> out_labels, Allocator* alloc) {
    const usize height = bw.rows(), width = bw.cols(), total = height * width;
    if (bw.empty() || out_labels.rows() != height || out_labels.cols() != width) {
        return ErrorCode::InvalidArgument;
    }
    if (conn != 4) conn = 8;

    BoundariesHolesResult res(alloc);
    res.offsets.push_back(0);
    ArenaTemp scratch = keel::get_scratch(alloc);
    Allocator* a = scratch.allocator();

    Array<i32> l_obj(total, 0, a);
    KEEL_TRY_ASSIGN(const i32 n_obj,
                    bwlabel_2d(bw, conn, MutMatRef<i32>(l_obj.as_mut_ref(), height, width), a));
    res.num_objects = n_obj;
    copy_n(l_obj.data(), total, out_labels.data());

    Array<i32> obj_r(a), obj_c(a);
    trace_label_components_cw(MatRef<i32>(l_obj.as_ref(), height, width), n_obj, conn,
                              res.points, res.offsets, obj_r, obj_c, a);
    if (!include_holes || total == 0) {
        return res;
    }

    const i32 bg_conn = (conn == 8) ? 4 : 8;
    Array<u8> filled(total, u8{0}, a);
    KEEL_TRY(imfill_holes(bw, bg_conn, MutMatRef<u8>(filled.as_mut_ref(), height, width), a));
    Array<u8> holes_bw(total, u8{0}, a);
    const u8* bp = bw.data();
    for (usize i = 0; i < total; ++i) {
        holes_bw[i] = (filled[i] != u8{0} && bp[i] == u8{0}) ? u8{1} : u8{0};
    }

    Array<i32> l_holes(total, 0, a);
    KEEL_TRY_ASSIGN(const i32 n_holes,
                    bwlabel_2d(MatRef<u8>(holes_bw.as_ref(), height, width), bg_conn,
                               MutMatRef<i32>(l_holes.as_mut_ref(), height, width), a));
    res.num_holes = n_holes;
    if (n_holes == 0) {
        return res;
    }

    Array<i32> hole_r(a), hole_c(a);
    trace_label_components_cw(MatRef<i32>(l_holes.as_ref(), height, width), n_holes, bg_conn,
                              res.points, res.offsets, hole_r, hole_c, a);

    i32* out_lp = out_labels.data();
    for (usize i = 0; i < total; ++i) {
        if (l_holes[i] > 0) {
            out_lp[i] = n_obj + l_holes[i];
        }
    }

    for (i32 h_idx = 1; h_idx <= n_holes; ++h_idx) {
        const i32 r0 = hole_r[as<usize>(h_idx)];
        const i32 c0 = hole_c[as<usize>(h_idx)];
        if (r0 > 0) {
            const i32 p_obj = l_obj[as<usize>(c0) * height + as<usize>(r0 - 1)];
            if (p_obj > 0) {
                res.adj_children_1based.push_back(as<f64>(n_obj + h_idx));
                res.adj_parents_1based.push_back(as<f64>(p_obj));
            }
        }
    }
    for (i32 o_idx = 1; o_idx <= n_obj; ++o_idx) {
        const i32 r0 = obj_r[as<usize>(o_idx)];
        const i32 c0 = obj_c[as<usize>(o_idx)];
        if (r0 > 0) {
            const i32 p_hole = l_holes[as<usize>(c0) * height + as<usize>(r0 - 1)];
            if (p_hole > 0) {
                res.adj_children_1based.push_back(as<f64>(o_idx));
                res.adj_parents_1based.push_back(as<f64>(n_obj + p_hole));
            }
        }
    }
    return res;
}

Result<f64> region_perimeter_2d(MatRef<i32> labels, i32 label, i32 start_row, i32 start_col,
                                Allocator* alloc) {
    const usize height = labels.rows();
    const usize width = labels.cols();
    const i32 h = as<i32>(height);
    const i32 w = as<i32>(width);
    if (labels.empty() || label <= 0 || start_row < 0 || start_row >= h || start_col < 0 ||
        start_col >= w) {
        return ErrorCode::InvalidArgument;
    }
    const i32* labels_col_major = labels.data();
    if (labels_col_major[as<usize>(start_col) * height + as<usize>(start_row)] != label) {
        return ErrorCode::InvalidArgument;
    }
    static constexpr i32 kDr8[8] = {-1, -1, 0, 1, 1, 1, 0, -1};
    static constexpr i32 kDc8[8] = {0, 1, 1, 1, 0, -1, -1, -1};
    auto fg = [&](i32 r, i32 c) noexcept -> bool {
        return r >= 0 && r < h && c >= 0 && c < w &&
               labels_col_major[as<usize>(c) * height + as<usize>(r)] == label;
    };
    ArenaTemp scratch = keel::get_scratch(alloc);
    Allocator* a = scratch.allocator();
    Array<i32> br(a);
    Array<i32> bc(a);
    br.reserve(64);
    bc.reserve(64);
    br.push_back(start_row);
    bc.push_back(start_col);
    i32 back_dir = 6;
    i32 cr = start_row;
    i32 cc = start_col;
    const usize cap = height * width * 4 + 8;
    while (br.size() < cap) {
        bool found = false;
        for (i32 k = 0; k < 8; ++k) {
            const i32 d = (back_dir + k + 1) % 8;
            const i32 nr = cr + kDr8[d];
            const i32 nc = cc + kDc8[d];
            if (fg(nr, nc)) {
                br.push_back(nr);
                bc.push_back(nc);
                cr = nr;
                cc = nc;
                back_dir = (d + 4) % 8;
                found = true;
                break;
            }
        }
        if (!found) {
            break;
        }
        if (cr == start_row && cc == start_col && br.size() >= 2) {
            break;
        }
    }
    const usize n = br.size();
    if (n < 3) {
        return 0.0;
    }
    const usize steps = n - 1;
    auto step_type = [&](usize i) noexcept -> i32 {
        const i32 dr = br[i + 1] - br[i];
        const i32 dc = bc[i + 1] - bc[i];
        return (dr == 0) ? 0 : ((dc == 0) ? 1 : 2);
    };
    i64 ne = 0;
    i64 no = 0;
    i64 nc = 0;
    for (usize i = 0; i < steps; ++i) {
        const i32 t = step_type(i);
        if (t == 2) {
            ++no;
        } else {
            ++ne;
        }
        if (t != step_type((i + 1) % steps)) {
            ++nc;
        }
    }
    return 0.980 * as<f64>(ne) + 1.406 * as<f64>(no) - 0.091 * as<f64>(nc);
}

namespace {

Error populate_region_topology(MatRef<i32> labels, MutArrayRef<RegionProps2D> out_props,
                               Allocator* a) {
    const usize H = labels.rows();
    const i32* lp = labels.data();
    for (usize idx = 0; idx < out_props.size(); ++idx) {
        RegionProps2D& p = out_props[idx];
        if (p.area <= 0) {
            p.filled_area = 0;
            p.euler_number = 0.0;
            continue;
        }
        const i32 r0 = p.min_row, c0 = p.min_col;
        const usize bh = as<usize>(p.max_row - r0 + 1);
        const usize bw = as<usize>(p.max_col - c0 + 1);
        Array<u8> sub(bh * bw, u8{0}, a);
        Array<u8> filled(bh * bw, u8{0}, a);
        const i32 target = as<i32>(idx + 1);
        for (usize cc = 0; cc < bw; ++cc) {
            const usize src_col = as<usize>(c0) + cc;
            for (usize rr = 0; rr < bh; ++rr) {
                if (lp[src_col * H + as<usize>(r0) + rr] == target) {
                    sub[cc * bh + rr] = u8{1};
                }
            }
        }
        p.euler_number = bweuler_2d(MatRef<u8>(sub.as_ref(), bh, bw), 8).value_or(0.0);
        KEEL_TRY(imfill_holes(MatRef<u8>(sub.as_ref(), bh, bw), 4,
                              MutMatRef<u8>(filled.as_mut_ref(), bh, bw), a));
        i64 fcnt = 0;
        for (usize i = 0; i < filled.size(); ++i) {
            if (filled[i] != u8{0}) ++fcnt;
        }
        p.filled_area = fcnt;
    }
    return Error::ok();
}

} // namespace

Result<Array<RegionProps2D>> region_props_2d(MatRef<i32> labels, i32 num_labels,
                                             RegionPropFlags prop_flags, Allocator* alloc) {
    const usize height = labels.rows();
    const usize width = labels.cols();
    if (labels.empty() || num_labels < 0) {
        return ErrorCode::InvalidArgument;
    }
    Allocator* out_alloc = alloc ? alloc : default_allocator();
    Array<RegionProps2D> out_props(out_alloc);
    if (num_labels == 0) {
        return out_props;
    }
    const usize k_cnt = as<usize>(num_labels);
    out_props.resize(k_cnt);

    const bool need_moments = (prop_flags & RegionPropFlags::Ellipse) != RegionPropFlags::Basic;
    const bool need_perim = (prop_flags & RegionPropFlags::Perimeter) != RegionPropFlags::Basic;
    const bool need_topo = (prop_flags & RegionPropFlags::Topology) != RegionPropFlags::Basic;

    ArenaTemp scratch = keel::get_scratch(alloc);
    Allocator* a = scratch.allocator();

    Array<f64> sum_x(a);
    sum_x.assign(k_cnt, 0.0);
    Array<f64> sum_y(a);
    sum_y.assign(k_cnt, 0.0);
    Array<f64> sum_xx(a);
    Array<f64> sum_yy(a);
    Array<f64> sum_xy(a);
    if (need_moments) {
        sum_xx.assign(k_cnt, 0.0);
        sum_yy.assign(k_cnt, 0.0);
        sum_xy.assign(k_cnt, 0.0);
    }
    Array<i32> first_r(a);
    first_r.assign(k_cnt, i32{-1});
    Array<i32> first_c(a);
    first_c.assign(k_cnt, i32{-1});

    for (usize i = 0; i < k_cnt; ++i) {
        out_props[i].min_col = Limits<i32>::kMax;
        out_props[i].min_row = Limits<i32>::kMax;
        out_props[i].max_col = Limits<i32>::kMin;
        out_props[i].max_row = Limits<i32>::kMin;
    }

    const i32* labels_col_major = labels.data();
    const i32 h = as<i32>(height);
    const i32 w = as<i32>(width);
    // Scan row-major so first_r/first_c is topmost-leftmost per label.
    for (i32 r = 0; r < h; ++r) {
        for (i32 c = 0; c < w; ++c) {
            const i32 lab = labels_col_major[as<usize>(c) * height + as<usize>(r)];
            if (lab <= 0 || lab > num_labels) {
                continue;
            }
            const usize idx = as<usize>(lab - 1);
            RegionProps2D& p = out_props[idx];
            ++p.area;
            if (first_r[idx] < 0) {
                first_r[idx] = r;
                first_c[idx] = c;
            }
            const f64 cf = as<f64>(c);
            const f64 rf = as<f64>(r);
            sum_x[idx] += cf;
            sum_y[idx] += rf;
            if (need_moments) {
                sum_xx[idx] += cf * cf;
                sum_yy[idx] += rf * rf;
                sum_xy[idx] += cf * rf;
            }
            if (c < p.min_col) {
                p.min_col = c;
            }
            if (r < p.min_row) {
                p.min_row = r;
            }
            if (c > p.max_col) {
                p.max_col = c;
            }
            if (r > p.max_row) {
                p.max_row = r;
            }
        }
    }

    for (usize idx = 0; idx < k_cnt; ++idx) {
        RegionProps2D& p = out_props[idx];
        finalize_region_props_row(p, sum_x[idx], sum_y[idx], need_moments,
                                  need_moments ? sum_xx[idx] : 0.0,
                                  need_moments ? sum_yy[idx] : 0.0,
                                  need_moments ? sum_xy[idx] : 0.0);
        if (need_perim && p.area > 0 && first_r[idx] >= 0) {
            KEEL_TRY_ASSIGN(
                p.perimeter,
                region_perimeter_2d(labels, as<i32>(idx + 1), first_r[idx], first_c[idx], a));
        }
    }
    if (need_topo) {
        KEEL_TRY(populate_region_topology(labels, out_props.as_mut_ref(), a));
    }
    return out_props;
}

namespace {

Result<Array<RegionProps2D>> compute_props_from_runs(
    usize height, usize width, const ColumnRuns& cr, RegionPropFlags prop_flags,
    Allocator* out_alloc, Allocator* a) {
    const usize k_cnt = as<usize>(cr.num_labels);
    Array<RegionProps2D> out_props(out_alloc);
    if (k_cnt == 0) {
        return out_props;
    }
    out_props.resize(k_cnt);

    const bool need_moments = (prop_flags & RegionPropFlags::Ellipse) != RegionPropFlags::Basic;
    const bool need_perim = (prop_flags & RegionPropFlags::Perimeter) != RegionPropFlags::Basic;
    const bool need_topo = (prop_flags & RegionPropFlags::Topology) != RegionPropFlags::Basic;

    Array<f64> sum_x(a);
    sum_x.assign(k_cnt, 0.0);
    Array<f64> sum_y(a);
    sum_y.assign(k_cnt, 0.0);
    Array<f64> sum_xx(a);
    Array<f64> sum_yy(a);
    Array<f64> sum_xy(a);
    if (need_moments) {
        sum_xx.assign(k_cnt, 0.0);
        sum_yy.assign(k_cnt, 0.0);
        sum_xy.assign(k_cnt, 0.0);
    }
    Array<i32> first_r(a);
    Array<i32> first_c(a);
    if (need_perim) {
        first_r.assign(k_cnt, -1);
        first_c.assign(k_cnt, -1);
    }

    for (usize i = 0; i < k_cnt; ++i) {
        out_props[i].min_col = Limits<i32>::kMax;
        out_props[i].min_row = Limits<i32>::kMax;
        out_props[i].max_col = Limits<i32>::kMin;
        out_props[i].max_row = Limits<i32>::kMin;
    }

    for (const BwRun& run : cr.runs) {
        const usize idx = as<usize>(run.label - 1);
        RegionProps2D& p = out_props[idx];
        const i64 len_i = as<i64>(run.r1 - run.r0 + 1);
        p.area += len_i;
        if (need_perim && first_r[idx] < 0) {
            first_r[idx] = run.r0;
            first_c[idx] = run.c;
        }
        if (run.c < p.min_col) {
            p.min_col = run.c;
        }
        if (run.c > p.max_col) {
            p.max_col = run.c;
        }
        if (run.r0 < p.min_row) {
            p.min_row = run.r0;
        }
        if (run.r1 > p.max_row) {
            p.max_row = run.r1;
        }
        const f64 len = as<f64>(len_i);
        const f64 cf = as<f64>(run.c);
        const f64 sy = as<f64>((len_i * as<i64>(run.r0 + run.r1)) / i64{2});
        sum_x[idx] += len * cf;
        sum_y[idx] += sy;
        if (need_moments) {
            sum_xx[idx] += len * cf * cf;
            sum_yy[idx] += sum_sq_0_to(run.r1) - sum_sq_0_to(run.r0 - 1);
            sum_xy[idx] += cf * sy;
        }
    }

    Array<i32> labels(a);
    if (need_perim || need_topo) {
        labels.assign(height * width, i32{0});
        i32* lptr = labels.data();
        for (const BwRun& run : cr.runs) {
            i32* col_ptr = lptr + as<usize>(run.c) * height;
            fill(col_ptr + run.r0, col_ptr + run.r1 + 1, run.label);
        }
    }

    for (usize idx = 0; idx < k_cnt; ++idx) {
        RegionProps2D& p = out_props[idx];
        finalize_region_props_row(p, sum_x[idx], sum_y[idx], need_moments,
                                  need_moments ? sum_xx[idx] : 0.0,
                                  need_moments ? sum_yy[idx] : 0.0,
                                  need_moments ? sum_xy[idx] : 0.0);
        if (need_perim && p.area > 0 && first_r[idx] >= 0) {
            KEEL_TRY_ASSIGN(
                p.perimeter,
                region_perimeter_2d(MatRef<i32>(labels.as_ref(), height, width),
                                    as<i32>(idx + 1), first_r[idx], first_c[idx], a));
        }
    }
    if (need_topo) {
        KEEL_TRY(populate_region_topology(MatRef<i32>(labels.as_ref(), height, width),
                                          out_props.as_mut_ref(), a));
    }
    return out_props;
}

} // namespace

Result<Array<RegionProps2D>> region_props_bw_2d(MatRef<u8> bw, i32 conn,
                                                RegionPropFlags prop_flags, Allocator* alloc) {
    if (bw.empty()) {
        return ErrorCode::InvalidArgument;
    }
    if (conn != 4) {
        conn = 8;
    }
    Allocator* out_alloc = alloc ? alloc : default_allocator();
    ArenaTemp scratch = keel::get_scratch(alloc);
    Allocator* a = scratch.allocator();
    const ColumnRuns cr = extract_column_runs(bw, conn, a);
    return compute_props_from_runs(bw.rows(), bw.cols(), cr, prop_flags, out_alloc, a);
}

Result<RegionPropsBwRunsResult> region_props_bw_runs_2d(
    MatRef<u8> bw, i32 conn, RegionPropFlags prop_flags, Allocator* alloc) {
    if (bw.empty()) {
        return ErrorCode::InvalidArgument;
    }
    if (conn != 4) {
        conn = 8;
    }
    Allocator* out_alloc = alloc ? alloc : default_allocator();
    ArenaTemp scratch = keel::get_scratch(alloc);
    Allocator* a = scratch.allocator();
    ColumnRuns cr = extract_column_runs(bw, conn, a, out_alloc);
    KEEL_TRY_ASSIGN(Array<RegionProps2D> props,
                    compute_props_from_runs(bw.rows(), bw.cols(), cr, prop_flags, out_alloc, a));
    return RegionPropsBwRunsResult{keel::move(props), keel::move(cr.runs)};
}

Error region_component_attrs(ArrayRef<i32> pixel_rows, ArrayRef<i32> pixel_cols,
                             ArrayRef<usize> comp_offsets, usize height, usize width, i32 conn,
                             RegionAttr attr, MatRef<f64> marker, MutArrayRef<f64> out_values,
                             Allocator* alloc) {
    if (pixel_rows.size() != pixel_cols.size() || comp_offsets.size() == 0) {
        return Error{ErrorCode::InvalidArgument, 0};
    }
    const usize num_comps = comp_offsets.size() - 1;
    if (out_values.size() != num_comps) {
        return Error{ErrorCode::InvalidArgument, 0};
    }
    const bool needs_marker =
        (attr == RegionAttr::MinIntensity || attr == RegionAttr::MaxIntensity ||
         attr == RegionAttr::MeanIntensity);
    if (needs_marker && (marker.rows() != height || marker.cols() != width)) {
        return Error{ErrorCode::InvalidArgument, 0};
    }
    const f64* marker_col_major = marker.data();
    ArenaTemp scratch = keel::get_scratch(alloc);
    for (usize k = 0; k < num_comps; ++k) {
        ArenaTemp comp_scratch = scratch.arena().begin_temp();
        Allocator* a = comp_scratch.allocator();
        const usize beg = comp_offsets[k];
        const usize end = comp_offsets[k + 1];
        if (beg > end || end > pixel_rows.size()) {
            return Error{ErrorCode::InvalidArgument, 0};
        }
        const usize n = end - beg;
        if (n == 0) {
            out_values[k] =
                (attr == RegionAttr::Circularity || attr == RegionAttr::Solidity ||
                 attr == RegionAttr::MinIntensity || attr == RegionAttr::MaxIntensity ||
                 attr == RegionAttr::MeanIntensity)
                    ? kNaN
                    : 0.0;
            continue;
        }
        ArrayRef<i32> rs(pixel_rows.data() + beg, n);
        ArrayRef<i32> cs(pixel_cols.data() + beg, n);
        i32 rmin = Limits<i32>::kMax;
        i32 rmax = Limits<i32>::kMin;
        i32 cmin = Limits<i32>::kMax;
        i32 cmax = Limits<i32>::kMin;
        for (usize i = 0; i < n; ++i) {
            if (needs_marker &&
                (rs[i] < 0 || cs[i] < 0 || as<usize>(rs[i]) >= height ||
                 as<usize>(cs[i]) >= width)) {
                return Error{ErrorCode::InvalidArgument, 0};
            }
            if (rs[i] < rmin) {
                rmin = rs[i];
            }
            if (rs[i] > rmax) {
                rmax = rs[i];
            }
            if (cs[i] < cmin) {
                cmin = cs[i];
            }
            if (cs[i] > cmax) {
                cmax = cs[i];
            }
        }
        f64 val = 0.0;
        switch (attr) {
            case RegionAttr::Area:
                val = as<f64>(n);
                break;
            case RegionAttr::EquivDiameter:
                val = 2.0 * keel::sqrt(as<f64>(n) / kPi);
                break;
            case RegionAttr::Extent: {
                const i32 bw = cmax - cmin + 1;
                const i32 bh = rmax - rmin + 1;
                val = (bw > 0 && bh > 0) ? (as<f64>(n) / (as<f64>(bw) * as<f64>(bh))) : 0.0;
                break;
            }
            case RegionAttr::MajorAxisLength:
                val = compute_comp_axis(rs, cs).major;
                break;
            case RegionAttr::MinorAxisLength:
                val = compute_comp_axis(rs, cs).minor;
                break;
            case RegionAttr::Eccentricity:
                val = compute_comp_axis(rs, cs).eccentricity;
                break;
            case RegionAttr::Orientation:
                val = compute_comp_axis(rs, cs).orientation_deg;
                break;
            case RegionAttr::Perimeter:
                val = comp_perimeter_th(rs, cs, rmin, rmax, cmin, cmax, a);
                break;
            case RegionAttr::PerimeterOld:
                val = comp_perimeter_old(rs, cs, rmin, rmax, cmin, cmax, a);
                break;
            case RegionAttr::Circularity: {
                const f64 per = comp_perimeter_th(rs, cs, rmin, rmax, cmin, cmax, a);
                val = (per > 0.0) ? (4.0 * kPi * as<f64>(n) / (per * per)) : kNaN;
                break;
            }
            case RegionAttr::ConvexArea:
                val = comp_convex_area(rs, cs, a);
                break;
            case RegionAttr::Solidity: {
                const f64 ca = comp_convex_area(rs, cs, a);
                val = (ca > 0.0) ? (as<f64>(n) / ca) : kNaN;
                break;
            }
            case RegionAttr::EulerNumber:
                val = comp_euler(rs, cs, rmin, rmax, cmin, cmax, conn, a);
                break;
            case RegionAttr::FilledArea:
                val = comp_filled_area(rs, cs, rmin, rmax, cmin, cmax, a);
                break;
            case RegionAttr::MinIntensity: {
                f64 m = Limits<f64>::infinity();
                for (usize i = 0; i < n; ++i) {
                    const f64 v = marker_col_major[as<usize>(cs[i]) * height + as<usize>(rs[i])];
                    if (v < m) {
                        m = v;
                    }
                }
                val = m;
                break;
            }
            case RegionAttr::MaxIntensity: {
                f64 m = -Limits<f64>::infinity();
                for (usize i = 0; i < n; ++i) {
                    const f64 v = marker_col_major[as<usize>(cs[i]) * height + as<usize>(rs[i])];
                    if (v > m) {
                        m = v;
                    }
                }
                val = m;
                break;
            }
            case RegionAttr::MeanIntensity: {
                f64 s = 0.0;
                for (usize i = 0; i < n; ++i) {
                    s += marker_col_major[as<usize>(cs[i]) * height + as<usize>(rs[i])];
                }
                val = s / as<f64>(n);
                break;
            }
        }
        out_values[k] = val;
    }
    return Error::ok();
}

Result<ChainCodeResult> freeman_chain_code(ArrayRef<f64> rows, ArrayRef<f64> cols,
                                           Allocator* alloc) {
    if (rows.size() != cols.size()) {
        return ErrorCode::InvalidArgument;
    }
    Allocator* a = alloc ? alloc : default_allocator();
    ChainCodeResult out{Array<f64>(a), Array<f64>(a)};
    const usize n = rows.size();
    if (n == 0) {
        return out;
    }
    const bool closed = (rows[0] == rows[n - 1] && cols[0] == cols[n - 1]);
    const usize n_codes = closed ? (n - 1) : n;
    out.fcc.resize(n_codes);
    out.diff.resize(n_codes);

    auto dir_code = [](i32 dr, i32 dc) noexcept -> f64 {
        if (dr == -1 && dc == -1) return 3.0;
        if (dr == -1 && dc == 0) return 2.0;
        if (dr == -1 && dc == 1) return 1.0;
        if (dr == 0 && dc == -1) return 4.0;
        if (dr == 0 && dc == 1) return 0.0;
        if (dr == 1 && dc == -1) return 5.0;
        if (dr == 1 && dc == 0) return 6.0;
        if (dr == 1 && dc == 1) return 7.0;
        return kNaN;
    };

    for (usize k = 0; k < n_codes; ++k) {
        const usize next = (k + 1 < n) ? (k + 1) : 0;
        const f64 df_r = rows[next] - rows[k];
        const f64 df_c = cols[next] - cols[k];
        if (!is_finite(df_r) || !is_finite(df_c) || keel::abs(df_r) > 1.5 || keel::abs(df_c) > 1.5) {
            out.fcc[k] = kNaN;
            continue;
        }
        const i32 dr = as<i32>(keel::round(df_r));
        const i32 dc = as<i32>(keel::round(df_c));
        out.fcc[k] = dir_code(dr, dc);
    }
    for (usize k = 0; k < n_codes; ++k) {
        const f64 ca = out.fcc[k];
        const f64 cb = out.fcc[(k + 1) % n_codes];
        f64 m = keel::fmod(cb - ca, 8.0);
        if (m < 0.0) {
            m += 8.0;
        }
        out.diff[k] = m;
    }
    return out;
}

} // namespace stem::image
