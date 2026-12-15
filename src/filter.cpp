// stemcpp/image/src/filter.cpp
// Pure zero-STL 2D/3D spatial, statistical, frequency, and denoising filters.

#include "stem/image.h"

#include "image_kernels.h"
#include "keel/algo.h"
#include "keel/arena.h"
#include "keel/array.h"
#include "keel/fft.h"
#include "keel/math.h"
#include "keel/thread_pool.h"

using namespace keel;

namespace stem::image {

namespace {

inline i32 fold_index(i32 i, i32 n, PadMode m) noexcept {
    if (n <= 0) {
        return 0;
    }
    if (i >= 0 && i < n) {
        return i;
    }
    switch (m) {
        case PadMode::Replicate:
            return clamp(i, 0, n - 1);
        case PadMode::Symmetric: {
            const i32 period = 2 * n;
            i32 j = i % period;
            if (j < 0) {
                j += period;
            }
            if (j >= n) {
                j = period - 1 - j;
            }
            return j;
        }
        case PadMode::Circular: {
            i32 j = i % n;
            if (j < 0) {
                j += n;
            }
            return j;
        }
        case PadMode::Constant:
            return clamp(i, 0, n - 1);
    }
    return clamp(i, 0, n - 1);
}

inline f64 sample_padded_2d(const f64* img, i32 r, i32 c, i32 h, i32 w, PadMode mode,
                            f64 pv) noexcept {
    if (mode == PadMode::Constant) {
        if (r < 0 || r >= h || c < 0 || c >= w) {
            return pv;
        }
    } else {
        r = fold_index(r, h, mode);
        c = fold_index(c, w, mode);
    }
    return img[as<usize>(c) * as<usize>(h) + as<usize>(r)];
}

inline f64 sample_sym_2d(const f64* img, i32 r, i32 c, i32 h, i32 w) noexcept {
    r = fold_index(r, h, PadMode::Symmetric);
    c = fold_index(c, w, PadMode::Symmetric);
    return img[as<usize>(c) * as<usize>(h) + as<usize>(r)];
}

template <typename T>
inline T med9_typed(T p[9]) noexcept {
    auto pix_sort = [&](usize a, usize b) noexcept {
        const T av = p[a];
        const T bv = p[b];
        if (av > bv) {
            p[a] = bv;
            p[b] = av;
        }
    };
    pix_sort(1, 2);
    pix_sort(4, 5);
    pix_sort(7, 8);
    pix_sort(0, 1);
    pix_sort(3, 4);
    pix_sort(6, 7);
    pix_sort(1, 2);
    pix_sort(4, 5);
    pix_sort(7, 8);
    pix_sort(0, 3);
    pix_sort(5, 8);
    pix_sort(4, 7);
    pix_sort(3, 6);
    pix_sort(1, 4);
    pix_sort(2, 5);
    pix_sort(4, 7);
    pix_sort(4, 2);
    pix_sort(6, 4);
    pix_sort(4, 2);
    return p[4];
}

inline f64 med9(f64 p[9]) noexcept {
    return med9_typed<f64>(p);
}

inline u8 med9_u8(u8 p[9]) noexcept {
    return med9_typed<u8>(p);
}

// In-place quickselect: puts the k-th smallest element at `data[k]` and partitions
// `data[0..k-1] <= data[k] <= data[k+1..n-1]`.
void nth_select_f64(f64* data, usize n, usize k) noexcept {
    if (n <= 1 || k >= n) {
        return;
    }
    usize lo = 0;
    usize hi = n - 1;
    while (lo < hi) {
        if (hi - lo <= 16) {
            for (usize i = lo + 1; i <= hi; ++i) {
                const f64 v = data[i];
                usize j = i;
                while (j > lo && data[j - 1] > v) {
                    data[j] = data[j - 1];
                    --j;
                }
                data[j] = v;
            }
            return;
        }
        const usize mid = lo + (hi - lo) / 2;
        if (data[mid] < data[lo]) {
            swap(data[mid], data[lo]);
        }
        if (data[hi] < data[lo]) {
            swap(data[hi], data[lo]);
        }
        if (data[hi] < data[mid]) {
            swap(data[hi], data[mid]);
        }
        const f64 pivot = data[mid];
        swap(data[mid], data[hi - 1]);
        usize i = lo;
        usize j = hi - 1;
        for (;;) {
            while (++i < hi - 1 && data[i] < pivot) {
            }
            while (--j > lo && data[j] > pivot) {
            }
            if (i >= j) {
                break;
            }
            swap(data[i], data[j]);
        }
        swap(data[i], data[hi - 1]);
        if (k == i) {
            return;
        }
        if (k < i) {
            hi = i - 1;
        } else {
            lo = i + 1;
        }
    }
}

f64 median_of_buffer(f64* data, usize n) noexcept {
    if (n == 0) {
        return 0.0;
    }
    const usize mid = n / 2;
    nth_select_f64(data, n, mid);
    f64 med = data[mid];
    if ((n & 1) == 0) {
        f64 left_max = -Limits<f64>::infinity();
        for (usize i = 0; i < mid; ++i) {
            if (data[i] > left_max) {
                left_max = data[i];
            }
        }
        med = 0.5 * (left_max + med);
    }
    return med;
}

Array<f64> gauss1d_kernel(f64 sigma, Allocator* alloc) {
    if (!(sigma > 0.0)) {
        sigma = 0.5;
    }
    i32 half = as<i32>(keel::ceil(2.0 * sigma));
    if (half < 1) {
        half = 1;
    }
    const i32 k_len = 2 * half + 1;
    Array<f64> k(as<usize>(k_len), 0.0, alloc);
    f64 sum = 0.0;
    const f64 inv2s2 = 0.5 / (sigma * sigma);
    for (i32 i = -half; i <= half; ++i) {
        const f64 w = keel::exp(-as<f64>(i * i) * inv2s2);
        k[as<usize>(i + half)] = w;
        sum += w;
    }
    const f64 inv = 1.0 / sum;
    for (usize i = 0; i < k.size(); ++i) {
        k[i] *= inv;
    }
    return k;
}

Array<f64> gauss1d_kernel_len(f64 sigma, i32 k_len, Allocator* alloc) {
    if (k_len <= 0) {
        return gauss1d_kernel(sigma, alloc);
    }
    if ((k_len & 1) == 0) {
        k_len += 1;
    }
    const i32 half = k_len / 2;
    Array<f64> k(as<usize>(k_len), 0.0, alloc);
    f64 sum = 0.0;
    const f64 inv2s2 = 0.5 / (sigma * sigma);
    for (i32 i = -half; i <= half; ++i) {
        const f64 w = keel::exp(-as<f64>(i * i) * inv2s2);
        k[as<usize>(i + half)] = w;
        sum += w;
    }
    const f64 inv = (sum > 0.0) ? (1.0 / sum) : 1.0;
    for (usize i = 0; i < k.size(); ++i) {
        k[i] *= inv;
    }
    return k;
}

inline f64 sample_padded_1d(const f64* src, usize stride, usize base, i32 idx, i32 n, PadMode mode,
                            f64 pad_value) noexcept {
    if (mode == PadMode::Constant && (idx < 0 || idx >= n)) {
        return pad_value;
    }
    const i32 s = fold_index(idx, n, mode);
    return src[base + as<usize>(s) * stride];
}

struct Off2D {
    i32 dr;
    i32 dc;
};

struct Off3D {
    i32 dr;
    i32 dc;
    i32 dp;
};

void build_domain_offsets_3d(VolRef<u8> domain, Array<Off3D>& offs) {
    const usize dom_h = domain.extent(0);
    const usize dom_w = domain.extent(1);
    const usize dom_d = domain.extent(2);
    offs.clear();
    offs.reserve(dom_h * dom_w * dom_d);
    const i32 rh = as<i32>(dom_h) / 2;
    const i32 ch = as<i32>(dom_w) / 2;
    const i32 ph = as<i32>(dom_d) / 2;
    const usize dom_plane = dom_h * dom_w;
    const u8* dom = domain.data();
    for (usize p = 0; p < dom_d; ++p) {
        for (usize c = 0; c < dom_w; ++c) {
            for (usize r = 0; r < dom_h; ++r) {
                if (dom[p * dom_plane + c * dom_h + r] != 0) {
                    offs.push_back(Off3D{as<i32>(r) - rh, as<i32>(c) - ch, as<i32>(p) - ph});
                }
            }
        }
    }
}

void build_domain_offsets(MatRef<u8> domain, Array<Off2D>& offs) {
    const usize dom_h = domain.rows();
    const usize dom_w = domain.cols();
    offs.clear();
    offs.reserve(dom_h * dom_w);
    const i32 rh = as<i32>(dom_h) / 2;
    const i32 ch = as<i32>(dom_w) / 2;
    const u8* dom = domain.data();
    for (usize c = 0; c < dom_w; ++c) {
        for (usize r = 0; r < dom_h; ++r) {
            if (dom[c * dom_h + r] != 0) {
                offs.push_back(Off2D{as<i32>(r) - rh, as<i32>(c) - ch});
            }
        }
    }
}

} // namespace

Error padarray(VolRef<f64> src, i32 pre_r, i32 post_r, i32 pre_c, i32 post_c, i32 pre_p,
               i32 post_p, PadMode mode, f64 pad_value, MutVolRef<f64> out) noexcept {
    if (src.empty() || pre_r < 0 || post_r < 0 || pre_c < 0 || post_c < 0 || pre_p < 0 ||
        post_p < 0) {
        return Error{ErrorCode::InvalidArgument, 0};
    }
    const usize height = src.extent(0);
    const usize width = src.extent(1);
    const usize pages = src.extent(2);
    const i32 h = as<i32>(height);
    const i32 w = as<i32>(width);
    const i32 p = as<i32>(pages);
    const i32 h2 = h + pre_r + post_r;
    const i32 w2 = w + pre_c + post_c;
    const i32 p2 = p + pre_p + post_p;
    if (out.extent(0) != as<usize>(h2) || out.extent(1) != as<usize>(w2) ||
        out.extent(2) != as<usize>(p2)) {
        return Error{ErrorCode::InvalidArgument, 0};
    }

    const f64* src_col_major = src.data();
    f64* out_col_major = out.data();
    const usize plane = height * width;
    const usize plane2 = as<usize>(h2) * as<usize>(w2);

    for (i32 pi = 0; pi < p2; ++pi) {
        const i32 p_src_raw = pi - pre_p;
        for (i32 ci = 0; ci < w2; ++ci) {
            const i32 c_src_raw = ci - pre_c;
            for (i32 ri = 0; ri < h2; ++ri) {
                const i32 r_src_raw = ri - pre_r;
                f64 v = pad_value;
                if (mode == PadMode::Constant) {
                    if (r_src_raw >= 0 && r_src_raw < h && c_src_raw >= 0 && c_src_raw < w &&
                        p_src_raw >= 0 && p_src_raw < p) {
                        v = src_col_major[as<usize>(p_src_raw) * plane +
                                          as<usize>(c_src_raw) * height + as<usize>(r_src_raw)];
                    }
                } else {
                    const i32 rs = fold_index(r_src_raw, h, mode);
                    const i32 cs = fold_index(c_src_raw, w, mode);
                    const i32 ps = fold_index(p_src_raw, p, mode);
                    v = src_col_major[as<usize>(ps) * plane + as<usize>(cs) * height +
                                      as<usize>(rs)];
                }
                out_col_major[as<usize>(pi) * plane2 + as<usize>(ci) * as<usize>(h2) +
                              as<usize>(ri)] = v;
            }
        }
    }
    return Error::ok();
}

Result<Kernel2D> fspecial_average(i32 rows, i32 cols, Allocator* alloc) {
    if (rows <= 0 || cols <= 0) {
        return ErrorCode::InvalidArgument;
    }
    const usize r = as<usize>(rows);
    const usize c = as<usize>(cols);
    const f64 w = 1.0 / (as<f64>(rows) * as<f64>(cols));
    Kernel2D out;
    out.rows = r;
    out.cols = c;
    out.data = Array<f64>(r * c, w, alloc);
    return out;
}

Result<Kernel2D> fspecial_gaussian(i32 rows, i32 cols, f64 sigma, Allocator* alloc) {
    if (rows <= 0 || cols <= 0 || !is_finite(sigma) || !(sigma > 0.0)) {
        return ErrorCode::InvalidArgument;
    }
    const usize ru = as<usize>(rows);
    const usize cu = as<usize>(cols);
    Kernel2D out;
    out.rows = ru;
    out.cols = cu;
    out.data = Array<f64>(ru * cu, 0.0, alloc);

    const f64 cy = as<f64>(rows - 1) * 0.5;
    const f64 cx = as<f64>(cols - 1) * 0.5;
    const f64 inv2s2 = 1.0 / (2.0 * sigma * sigma);
    f64 sum = 0.0;
    for (i32 c = 0; c < cols; ++c) {
        const f64 dx = as<f64>(c) - cx;
        for (i32 r = 0; r < rows; ++r) {
            const f64 dy = as<f64>(r) - cy;
            const f64 v = keel::exp(-(dx * dx + dy * dy) * inv2s2);
            out.data[as<usize>(c) * ru + as<usize>(r)] = v;
            sum += v;
        }
    }
    if (sum > 0.0) {
        for (usize i = 0; i < out.data.size(); ++i) {
            out.data[i] /= sum;
        }
    }
    return out;
}

Result<Kernel2D> fspecial_laplacian(f64 alpha, Allocator* alloc) {
    if (!is_finite(alpha)) {
        return ErrorCode::InvalidArgument;
    }
    alpha = clamp(alpha, 0.0, 1.0);
    const f64 s = 1.0 / (alpha + 1.0);
    Kernel2D out;
    out.rows = 3;
    out.cols = 3;
    out.data = Array<f64>(9, 0.0, alloc);
    const f64 corner = s * alpha;
    const f64 edge = s * (1.0 - alpha);
    const f64 k[9] = {
        corner, edge,    corner,
        edge,   -4.0 * s, edge,
        corner, edge,    corner,
    };
    for (usize i = 0; i < 9; ++i) {
        out.data[i] = k[i];
    }
    return out;
}

Result<Kernel2D> fspecial_log(i32 rows, i32 cols, f64 sigma, Allocator* alloc) {
    if (rows <= 0 || cols <= 0 || !is_finite(sigma) || !(sigma > 0.0)) {
        return ErrorCode::InvalidArgument;
    }
    const usize ru = as<usize>(rows);
    const usize cu = as<usize>(cols);
    const usize n = ru * cu;
    Kernel2D out;
    out.rows = ru;
    out.cols = cu;
    out.data = Array<f64>(n, 0.0, alloc);

    ArenaTemp scratch = get_scratch(alloc);
    Array<f64> g(n, 0.0, scratch.allocator());

    const f64 cy = as<f64>(rows - 1) * 0.5;
    const f64 cx = as<f64>(cols - 1) * 0.5;
    const f64 s2 = sigma * sigma;
    f64 gsum = 0.0;
    for (i32 c = 0; c < cols; ++c) {
        const f64 dx = as<f64>(c) - cx;
        for (i32 r = 0; r < rows; ++r) {
            const f64 dy = as<f64>(r) - cy;
            const f64 e = keel::exp(-(dx * dx + dy * dy) / (2.0 * s2));
            g[as<usize>(c) * ru + as<usize>(r)] = e;
            gsum += e;
        }
    }
    if (gsum > 0.0) {
        for (usize i = 0; i < n; ++i) {
            g[i] /= gsum;
        }
    }
    f64 mean = 0.0;
    for (i32 c = 0; c < cols; ++c) {
        const f64 dx = as<f64>(c) - cx;
        for (i32 r = 0; r < rows; ++r) {
            const f64 dy = as<f64>(r) - cy;
            const f64 rsq = dx * dx + dy * dy;
            const usize idx = as<usize>(c) * ru + as<usize>(r);
            const f64 val = (rsq - 2.0 * s2) / (s2 * s2) * g[idx];
            out.data[idx] = val;
            mean += val;
        }
    }
    mean /= as<f64>(n);
    for (usize i = 0; i < n; ++i) {
        out.data[i] -= mean;
    }
    return out;
}

Result<Kernel2D> fspecial_sobel(Allocator* alloc) {
    Kernel2D out;
    out.rows = 3;
    out.cols = 3;
    out.data = Array<f64>(9, 0.0, alloc);
    const f64 k[9] = {1.0, 0.0, -1.0, 2.0, 0.0, -2.0, 1.0, 0.0, -1.0};
    for (usize i = 0; i < 9; ++i) {
        out.data[i] = k[i];
    }
    return out;
}

Result<Kernel2D> fspecial_prewitt(Allocator* alloc) {
    Kernel2D out;
    out.rows = 3;
    out.cols = 3;
    out.data = Array<f64>(9, 0.0, alloc);
    const f64 k[9] = {1.0, 0.0, -1.0, 1.0, 0.0, -1.0, 1.0, 0.0, -1.0};
    for (usize i = 0; i < 9; ++i) {
        out.data[i] = k[i];
    }
    return out;
}

Result<Kernel2D> fspecial_disk(f64 radius, Allocator* alloc) {
    if (!is_finite(radius) || !(radius > 0.0) || radius > 1e5) {
        return ErrorCode::InvalidArgument;
    }
    const i32 crad = as<i32>(keel::ceil(radius - 0.5));
    const i32 side = 2 * crad + 1;
    const usize su = as<usize>(side);
    const f64 r2 = radius * radius;
    Kernel2D out;
    out.rows = su;
    out.cols = su;
    out.data = Array<f64>(su * su, 0.0, alloc);

    auto clamp1 = [](f64 v) noexcept -> f64 { return clamp(v, -1.0, 1.0); };
    auto sq = [](f64 v) noexcept -> f64 { return v * v; };

    for (i32 ii = 0; ii < side; ++ii) {
        for (i32 jj = 0; jj < side; ++jj) {
            const f64 y = as<f64>(-crad + ii);
            const f64 x = as<f64>(-crad + jj);
            const f64 ax = keel::abs(x);
            const f64 ay = keel::abs(y);
            const f64 maxxy = max(ax, ay);
            const f64 minxy = min(ax, ay);
            const f64 m1 = (r2 < sq(maxxy + 0.5) + sq(minxy - 0.5))
                               ? (minxy - 0.5)
                               : keel::sqrt(max(0.0, r2 - sq(maxxy + 0.5)));
            const f64 m2 = (r2 > sq(maxxy - 0.5) + sq(minxy + 0.5))
                               ? (minxy + 0.5)
                               : keel::sqrt(max(0.0, r2 - sq(maxxy - 0.5)));
            const bool mask =
                ((r2 < sq(maxxy + 0.5) + sq(minxy + 0.5)) &&
                 (r2 > sq(maxxy - 0.5) + sq(minxy - 0.5))) ||
                ((minxy == 0.0) && (maxxy - 0.5 < radius) && (maxxy + 0.5 >= radius));
            f64 s = 0.0;
            if (mask) {
                const f64 a1 = keel::asin(clamp1(m1 / radius));
                const f64 a2 = keel::asin(clamp1(m2 / radius));
                s = r2 * (0.5 * (a2 - a1) + 0.25 * (keel::sin(2.0 * a2) - keel::sin(2.0 * a1))) -
                    (maxxy - 0.5) * (m2 - m1) + (m1 - minxy + 0.5);
            }
            if (sq(maxxy + 0.5) + sq(minxy + 0.5) < r2) {
                s += 1.0;
            }
            out.data[as<usize>(jj) * su + as<usize>(ii)] = s;
        }
    }

    auto at = [&](i32 i, i32 j) noexcept -> f64& {
        return out.data[as<usize>(j) * su + as<usize>(i)];
    };
    at(crad, crad) = min(kPi * r2, kPi * 0.5);
    if (crad > 0 && radius > as<f64>(crad) - 0.5 && r2 < sq(as<f64>(crad) - 0.5) + 0.25) {
        const f64 mm = keel::sqrt(max(0.0, r2 - sq(as<f64>(crad) - 0.5)));
        const f64 mmn = mm / radius;
        const f64 am = keel::asin(clamp1(mmn));
        const f64 sg0 =
            2.0 * (r2 * (0.5 * am + 0.25 * keel::sin(2.0 * am)) - mm * (as<f64>(crad) - 0.5));
        at(2 * crad, crad) = sg0;
        at(crad, 2 * crad) = sg0;
        at(crad, 0) = sg0;
        at(0, crad) = sg0;
        at(2 * crad - 1, crad) -= sg0;
        at(crad, 2 * crad - 1) -= sg0;
        at(crad, 1) -= sg0;
        at(1, crad) -= sg0;
    }
    at(crad, crad) = min(at(crad, crad), 1.0);

    f64 sum = 0.0;
    for (usize i = 0; i < out.data.size(); ++i) {
        sum += out.data[i];
    }
    if (sum > 0.0) {
        for (usize i = 0; i < out.data.size(); ++i) {
            out.data[i] /= sum;
        }
    }
    return out;
}

Result<Kernel2D> fspecial_motion(f64 length, f64 theta_deg, Allocator* alloc) {
    if (!is_finite(length) || !is_finite(theta_deg) || length > 1e5) {
        return ErrorCode::InvalidArgument;
    }
    constexpr f64 kEps = Limits<f64>::kEpsilon;
    constexpr f64 kLineWdt = 1.0;
    const f64 len = max(1.0, length);
    const f64 half = (len - 1.0) * 0.5;
    f64 tmod = keel::fmod(theta_deg, 180.0);
    if (tmod < 0.0) {
        tmod += 180.0;
    }
    const f64 phi = tmod / 180.0 * kPi;
    const f64 cosphi = keel::cos(phi);
    const f64 sinphi = keel::sin(phi);
    const f64 xsign = (cosphi > 0.0) ? 1.0 : (cosphi < 0.0 ? -1.0 : 0.0);

    const i64 sx = as<i64>(keel::trunc(half * cosphi + kLineWdt * xsign - len * kEps));
    const i64 sy = as<i64>(keel::trunc(half * sinphi + kLineWdt - len * kEps));
    const i32 ncol = as<i32>(abs(sx)) + 1;
    const i32 nrow = as<i32>(sy) + 1;

    ArenaTemp scratch = get_scratch(alloc);
    Array<f64> d_half(as<usize>(nrow) * as<usize>(ncol), 0.0, scratch.allocator());
    for (i32 r = 0; r < nrow; ++r) {
        for (i32 c = 0; c < ncol; ++c) {
            const f64 x = as<f64>(c) * xsign;
            const f64 y = as<f64>(r);
            f64 d = y * cosphi - x * sinphi;
            const f64 rad = keel::hypot(x, y);
            if (rad >= half && keel::abs(d) <= kLineWdt) {
                const f64 x2 = (cosphi != 0.0) ? (half - keel::abs((x + d * sinphi) / cosphi)) : 0.0;
                d = keel::sqrt(d * d + x2 * x2);
            }
            f64 w = kLineWdt + kEps - keel::abs(d);
            if (w < 0.0) {
                w = 0.0;
            }
            d_half[as<usize>(r) * as<usize>(ncol) + as<usize>(c)] = w;
        }
    }

    const i32 h = 2 * nrow - 1;
    const i32 w = 2 * ncol - 1;
    const usize hu = as<usize>(h);
    const usize wu = as<usize>(w);
    Array<f64> hm(hu * wu, 0.0, scratch.allocator());
    auto dat = [&](i32 r, i32 c) noexcept -> f64 {
        return d_half[as<usize>(r) * as<usize>(ncol) + as<usize>(c)];
    };
    for (i32 r = 0; r < nrow; ++r) {
        for (i32 c = 0; c < ncol; ++c) {
            hm[as<usize>(r) * wu + as<usize>(c)] = dat(nrow - 1 - r, ncol - 1 - c);
        }
    }
    for (i32 r = 0; r < nrow; ++r) {
        for (i32 c = 0; c < ncol; ++c) {
            hm[as<usize>(nrow - 1 + r) * wu + as<usize>(ncol - 1 + c)] = dat(r, c);
        }
    }

    f64 s = 0.0;
    for (usize i = 0; i < hm.size(); ++i) {
        s += hm[i];
    }
    s += kEps * len * len;
    for (usize i = 0; i < hm.size(); ++i) {
        hm[i] /= s;
    }

    Kernel2D out;
    out.rows = hu;
    out.cols = wu;
    out.data = Array<f64>(hu * wu, 0.0, alloc);
    for (i32 c = 0; c < w; ++c) {
        for (i32 r = 0; r < h; ++r) {
            const i32 rr = (cosphi > 0.0) ? (h - 1 - r) : r;
            out.data[as<usize>(c) * hu + as<usize>(r)] = hm[as<usize>(rr) * wu + as<usize>(c)];
        }
    }
    return out;
}

Result<Kernel2D> fspecial_unsharp(f64 alpha, Allocator* alloc) {
    if (!(alpha >= 0.0 && alpha <= 1.0)) {
        return ErrorCode::InvalidArgument;
    }
    const f64 d = alpha + 1.0;
    Kernel2D out;
    out.rows = 3;
    out.cols = 3;
    out.data = Array<f64>(9, 0.0, alloc);
    const f64 k[9] = {
        -alpha / d,        (alpha - 1.0) / d, -alpha / d,
        (alpha - 1.0) / d, (alpha + 5.0) / d, (alpha - 1.0) / d,
        -alpha / d,        (alpha - 1.0) / d, -alpha / d,
    };
    for (usize i = 0; i < 9; ++i) {
        out.data[i] = k[i];
    }
    return out;
}

Error imfilter_2d(MatRef<f64> img, MatRef<f64> kernel, const ImfilterOptions& opts,
                  MutMatRef<f64> out) noexcept {
    if (img.empty() || kernel.empty()) {
        return Error{ErrorCode::InvalidArgument, 0};
    }
    const usize height = img.rows();
    const usize width = img.cols();
    const usize k_h = kernel.rows();
    const usize k_w = kernel.cols();
    const usize out_h = opts.full ? (height + k_h - 1) : height;
    const usize out_w = opts.full ? (width + k_w - 1) : width;
    if (out.rows() != out_h || out.cols() != out_w) {
        return Error{ErrorCode::InvalidArgument, 0};
    }

    const i32 h = as<i32>(height);
    const i32 w = as<i32>(width);
    const i32 kh = as<i32>(k_h);
    const i32 kw = as<i32>(k_w);
    const i32 half_r = (kh - 1) / 2;
    const i32 half_c = (kw - 1) / 2;
    const f64* src = img.data();
    const f64* kdata = kernel.data();
    f64* dst = out.data();

    auto get_k = [&](i32 ki, i32 kj) noexcept -> f64 {
        const i32 kki = opts.flip_kernel ? (kh - 1 - ki) : ki;
        const i32 kkj = opts.flip_kernel ? (kw - 1 - kj) : kj;
        return kdata[as<usize>(kkj) * k_h + as<usize>(kki)];
    };

    if (opts.full) {
        const i32 oh = as<i32>(out_h);
        const i32 ow = as<i32>(out_w);
        for (i32 oc = 0; oc < ow; ++oc) {
            for (i32 orow = 0; orow < oh; ++orow) {
                f64 s = 0.0;
                for (i32 kj = 0; kj < kw; ++kj) {
                    const i32 c_in = oc + kj - (kw - 1);
                    for (i32 ki = 0; ki < kh; ++ki) {
                        const i32 r_in = orow + ki - (kh - 1);
                        s += get_k(ki, kj) *
                             sample_padded_2d(src, r_in, c_in, h, w, opts.boundary, opts.pad_value);
                    }
                }
                dst[as<usize>(oc) * out_h + as<usize>(orow)] = s;
            }
        }
        return Error::ok();
    }

    const i32 ir0 = max(0, half_r);
    const i32 ir1 = min(h, h - kh + 1 + half_r);
    const i32 ic0 = max(0, half_c);
    const i32 ic1 = min(w, w - kw + 1 + half_c);

    if (ir1 > ir0 && ic1 > ic0) {
        detail::imfilter_interior_f64(src, dst, height, ic0, ic1, ir0, ir1, kh, kw,
                                      half_r, half_c, kdata, opts.flip_kernel);
    }

    for (i32 oc = 0; oc < w; ++oc) {
        const bool col_interior = (oc >= ic0 && oc < ic1);
        for (i32 orow = 0; orow < h; ++orow) {
            if (col_interior && orow >= ir0 && orow < ir1) {
                continue;
            }
            f64 s = 0.0;
            for (i32 kj = 0; kj < kw; ++kj) {
                const i32 c_in = oc + kj - half_c;
                for (i32 ki = 0; ki < kh; ++ki) {
                    const i32 r_in = orow + ki - half_r;
                    s += get_k(ki, kj) *
                         sample_padded_2d(src, r_in, c_in, h, w, opts.boundary, opts.pad_value);
                }
            }
            dst[as<usize>(oc) * height + as<usize>(orow)] = s;
        }
    }
    return Error::ok();
}

Error imfilter_pages_2d(VolRef<f64> vol, MatRef<f64> kernel, const ImfilterOptions& opts,
                        MutVolRef<f64> out) noexcept {
    if (vol.empty() || kernel.empty()) {
        return Error{ErrorCode::InvalidArgument, 0};
    }
    const usize h = vol.extent(0);
    const usize w = vol.extent(1);
    const usize pages = vol.extent(2);
    const usize out_h = opts.full ? (h + kernel.rows() - 1) : h;
    const usize out_w = opts.full ? (w + kernel.cols() - 1) : w;
    if (out.extent(0) != out_h || out.extent(1) != out_w || out.extent(2) != pages) {
        return Error{ErrorCode::InvalidArgument, 0};
    }
    const usize in_plane = h * w;
    const usize out_plane = out_h * out_w;
    for (usize p = 0; p < pages; ++p) {
        KEEL_TRY(imfilter_2d(
            MatRef<f64>(ArrayRef<f64>(vol.data() + p * in_plane, in_plane), h, w),
            kernel, opts,
            MutMatRef<f64>(MutArrayRef<f64>(out.data() + p * out_plane, out_plane), out_h, out_w)));
    }
    return Error::ok();
}

Error imfilter_3d(VolRef<f64> vol, VolRef<f64> kernel, const ImfilterOptions& opts,
                  MutVolRef<f64> out) noexcept {
    if (vol.empty() || kernel.empty()) {
        return Error{ErrorCode::InvalidArgument, 0};
    }
    const usize h = vol.extent(0);
    const usize w = vol.extent(1);
    const usize d = vol.extent(2);
    const usize k_h = kernel.extent(0);
    const usize k_w = kernel.extent(1);
    const usize k_d = kernel.extent(2);
    const usize out_h = opts.full ? (h + k_h - 1) : h;
    const usize out_w = opts.full ? (w + k_w - 1) : w;
    const usize out_d = opts.full ? (d + k_d - 1) : d;
    if (out.extent(0) != out_h || out.extent(1) != out_w || out.extent(2) != out_d) {
        return Error{ErrorCode::InvalidArgument, 0};
    }

    const i32 hi = as<i32>(h), wi = as<i32>(w), di = as<i32>(d);
    const i32 kh = as<i32>(k_h), kw = as<i32>(k_w), kd = as<i32>(k_d);
    const i32 off_r = opts.full ? (kh - 1) : ((kh - 1) / 2);
    const i32 off_c = opts.full ? (kw - 1) : ((kw - 1) / 2);
    const i32 off_p = opts.full ? (kd - 1) : ((kd - 1) / 2);
    const usize in_plane = h * w;
    const usize k_plane = k_h * k_w;
    const usize out_plane = out_h * out_w;
    const f64* src = vol.data();
    const f64* kdata = kernel.data();
    f64* dst = out.data();

    for (usize op = 0; op < out_d; ++op) {
        for (usize oc = 0; oc < out_w; ++oc) {
            for (usize orow = 0; orow < out_h; ++orow) {
                f64 s = 0.0;
                for (i32 kp = 0; kp < kd; ++kp) {
                    const i32 p_raw = as<i32>(op) + kp - off_p;
                    const i32 kkp = opts.flip_kernel ? (kd - 1 - kp) : kp;
                    const bool p_oob = (p_raw < 0 || p_raw >= di);
                    const i32 ps = p_oob ? fold_index(p_raw, di, opts.boundary) : p_raw;
                    for (i32 kj = 0; kj < kw; ++kj) {
                        const i32 c_raw = as<i32>(oc) + kj - off_c;
                        const i32 kkj = opts.flip_kernel ? (kw - 1 - kj) : kj;
                        const bool c_oob = (c_raw < 0 || c_raw >= wi);
                        const i32 cs = c_oob ? fold_index(c_raw, wi, opts.boundary) : c_raw;
                        for (i32 ki = 0; ki < kh; ++ki) {
                            const i32 r_raw = as<i32>(orow) + ki - off_r;
                            const i32 kki = opts.flip_kernel ? (kh - 1 - ki) : ki;
                            const f64 kv = kdata[as<usize>(kkp) * k_plane + as<usize>(kkj) * k_h +
                                                 as<usize>(kki)];
                            if (opts.boundary == PadMode::Constant &&
                                (p_oob || c_oob || r_raw < 0 || r_raw >= hi)) {
                                s += kv * opts.pad_value;
                            } else {
                                const i32 rs = (r_raw < 0 || r_raw >= hi)
                                                   ? fold_index(r_raw, hi, opts.boundary)
                                                   : r_raw;
                                s += kv * src[as<usize>(ps) * in_plane + as<usize>(cs) * h +
                                              as<usize>(rs)];
                            }
                        }
                    }
                }
                dst[op * out_plane + oc * out_h + orow] = s;
            }
        }
    }
    return Error::ok();
}

Error gaussian_filter_2d_ex(VolRef<f64> vol, f64 sig_r, f64 sig_c, i32 fs_r, i32 fs_c,
                            PadMode pad_mode, f64 pad_value, MutVolRef<f64> out,
                            Allocator* alloc) {
    if (vol.empty() || out.extent(0) != vol.extent(0) || out.extent(1) != vol.extent(1) ||
        out.extent(2) != vol.extent(2) || !is_finite(sig_r) || !is_finite(sig_c) ||
        !(sig_r > 0.0) || !(sig_c > 0.0)) {
        return Error{ErrorCode::InvalidArgument, 0};
    }
    const usize h = vol.extent(0);
    const usize w = vol.extent(1);
    const usize pages = vol.extent(2);
    const usize plane = h * w;
    ArenaTemp scratch = get_scratch(alloc);
    const Array<f64> kr = gauss1d_kernel_len(sig_r, fs_r, scratch.allocator());
    const Array<f64> kc = gauss1d_kernel_len(sig_c, fs_c, scratch.allocator());
    const i32 hr = as<i32>(kr.size()) / 2;
    const i32 hc = as<i32>(kc.size()) / 2;
    const i32 hi = as<i32>(h);
    const i32 wi = as<i32>(w);
    Array<f64> tmp(plane, 0.0, scratch.allocator());

    for (usize p = 0; p < pages; ++p) {
        const f64* in_p = vol.data() + p * plane;
        f64* out_p = out.data() + p * plane;
        for (i32 c = 0; c < wi; ++c) {
            const usize base = as<usize>(c) * h;
            for (i32 r = 0; r < hi; ++r) {
                f64 acc = 0.0;
                for (i32 k = -hr; k <= hr; ++k) {
                    acc += kr[as<usize>(k + hr)] *
                           sample_padded_1d(in_p, 1u, base, r + k, hi, pad_mode, pad_value);
                }
                tmp[base + as<usize>(r)] = acc;
            }
        }
        for (i32 r = 0; r < hi; ++r) {
            const usize base = as<usize>(r);
            for (i32 c = 0; c < wi; ++c) {
                f64 acc = 0.0;
                for (i32 k = -hc; k <= hc; ++k) {
                    acc += kc[as<usize>(k + hc)] *
                           sample_padded_1d(tmp.data(), h, base, c + k, wi, pad_mode, pad_value);
                }
                out_p[as<usize>(c) * h + as<usize>(r)] = acc;
            }
        }
    }
    return Error::ok();
}

Error gaussian_filter_3d_ex(VolRef<f64> vol, f64 sig_r, f64 sig_c, f64 sig_p, i32 fs_r, i32 fs_c,
                            i32 fs_p, PadMode pad_mode, f64 pad_value, MutVolRef<f64> out,
                            Allocator* alloc) {
    const usize h = vol.extent(0), w = vol.extent(1), pages = vol.extent(2);
    const usize plane = h * w;
    const usize total = plane * pages;
    if (vol.empty() || out.extent(0) != h || out.extent(1) != w || out.extent(2) != pages ||
        !is_finite(sig_r) || !is_finite(sig_c) || !is_finite(sig_p) || !(sig_r > 0.0) ||
        !(sig_c > 0.0) || !(sig_p > 0.0)) {
        return Error{ErrorCode::InvalidArgument, 0};
    }
    ArenaTemp scratch = get_scratch(alloc);
    const Array<f64> kr = gauss1d_kernel_len(sig_r, fs_r, scratch.allocator());
    const Array<f64> kc = gauss1d_kernel_len(sig_c, fs_c, scratch.allocator());
    const Array<f64> kp = gauss1d_kernel_len(sig_p, fs_p, scratch.allocator());
    const i32 hr = as<i32>(kr.size()) / 2;
    const i32 hc = as<i32>(kc.size()) / 2;
    const i32 hp = as<i32>(kp.size()) / 2;
    const i32 hi = as<i32>(h), wi = as<i32>(w), pi = as<i32>(pages);
    Array<f64> tmp1(total, 0.0, scratch.allocator());
    Array<f64> tmp2(total, 0.0, scratch.allocator());

    const f64* src = vol.data();
    f64* dst = out.data();
    for (i32 p = 0; p < pi; ++p) {
        for (i32 c = 0; c < wi; ++c) {
            const usize base = as<usize>(p) * plane + as<usize>(c) * h;
            for (i32 r = 0; r < hi; ++r) {
                f64 acc = 0.0;
                for (i32 k = -hr; k <= hr; ++k) {
                    acc += kr[as<usize>(k + hr)] *
                           sample_padded_1d(src, 1u, base, r + k, hi, pad_mode, pad_value);
                }
                tmp1[base + as<usize>(r)] = acc;
            }
        }
    }
    for (i32 p = 0; p < pi; ++p) {
        for (i32 r = 0; r < hi; ++r) {
            const usize base = as<usize>(p) * plane + as<usize>(r);
            for (i32 c = 0; c < wi; ++c) {
                f64 acc = 0.0;
                for (i32 k = -hc; k <= hc; ++k) {
                    acc += kc[as<usize>(k + hc)] *
                           sample_padded_1d(tmp1.data(), h, base, c + k, wi, pad_mode, pad_value);
                }
                tmp2[as<usize>(p) * plane + as<usize>(c) * h + as<usize>(r)] = acc;
            }
        }
    }
    for (i32 c = 0; c < wi; ++c) {
        for (i32 r = 0; r < hi; ++r) {
            const usize base = as<usize>(c) * h + as<usize>(r);
            for (i32 p = 0; p < pi; ++p) {
                f64 acc = 0.0;
                for (i32 k = -hp; k <= hp; ++k) {
                    acc += kp[as<usize>(k + hp)] *
                           sample_padded_1d(tmp2.data(), plane, base, p + k, pi, pad_mode, pad_value);
                }
                dst[as<usize>(p) * plane + base] = acc;
            }
        }
    }
    return Error::ok();
}

Error box_filter_2d_ex(VolRef<f64> vol, i32 fh, i32 fw, PadMode pad_mode, f64 pad_value,
                       f64 norm_factor, MutVolRef<f64> out, Allocator* alloc) {
    const usize h = vol.extent(0), w = vol.extent(1), pages = vol.extent(2);
    if (vol.empty() || fh <= 0 || fw <= 0 || (fh & 1) == 0 || (fw & 1) == 0 ||
        out.extent(0) != h || out.extent(1) != w || out.extent(2) != pages ||
        !is_finite(norm_factor)) {
        return Error{ErrorCode::InvalidArgument, 0};
    }
    const i32 hr = fh / 2, hc = fw / 2;
    const i32 hi = as<i32>(h), wi = as<i32>(w);
    const usize plane = h * w;
    ArenaTemp scratch = get_scratch(alloc);
    Array<f64> tmp(plane, 0.0, scratch.allocator());

    for (usize p = 0; p < pages; ++p) {
        const f64* in_p = vol.data() + p * plane;
        f64* out_p = out.data() + p * plane;
        for (i32 c = 0; c < wi; ++c) {
            const usize base = as<usize>(c) * h;
            for (i32 r = 0; r < hi; ++r) {
                f64 acc = 0.0;
                for (i32 k = -hr; k <= hr; ++k) {
                    acc += sample_padded_1d(in_p, 1u, base, r + k, hi, pad_mode, pad_value);
                }
                tmp[base + as<usize>(r)] = acc;
            }
        }
        for (i32 r = 0; r < hi; ++r) {
            const usize base = as<usize>(r);
            for (i32 c = 0; c < wi; ++c) {
                f64 acc = 0.0;
                for (i32 k = -hc; k <= hc; ++k) {
                    acc += sample_padded_1d(tmp.data(), h, base, c + k, wi, pad_mode, pad_value);
                }
                out_p[as<usize>(c) * h + as<usize>(r)] = acc * norm_factor;
            }
        }
    }
    return Error::ok();
}

Error box_filter_3d_ex(VolRef<f64> vol, i32 fh, i32 fw, i32 fp, PadMode pad_mode, f64 pad_value,
                       f64 norm_factor, MutVolRef<f64> out, Allocator* alloc) {
    const usize h = vol.extent(0), w = vol.extent(1), pages = vol.extent(2);
    const usize plane = h * w, total = plane * pages;
    if (vol.empty() || fh <= 0 || fw <= 0 || fp <= 0 || (fh & 1) == 0 || (fw & 1) == 0 ||
        (fp & 1) == 0 || out.extent(0) != h || out.extent(1) != w || out.extent(2) != pages ||
        !is_finite(norm_factor)) {
        return Error{ErrorCode::InvalidArgument, 0};
    }
    const i32 hr = fh / 2, hc = fw / 2, hp = fp / 2;
    const i32 hi = as<i32>(h), wi = as<i32>(w), pi = as<i32>(pages);
    ArenaTemp scratch = get_scratch(alloc);
    Array<f64> tmp1(total, 0.0, scratch.allocator());
    Array<f64> tmp2(total, 0.0, scratch.allocator());
    const f64* src = vol.data();
    f64* dst = out.data();

    for (i32 p = 0; p < pi; ++p) {
        for (i32 c = 0; c < wi; ++c) {
            const usize base = as<usize>(p) * plane + as<usize>(c) * h;
            for (i32 r = 0; r < hi; ++r) {
                f64 acc = 0.0;
                for (i32 k = -hr; k <= hr; ++k) {
                    acc += sample_padded_1d(src, 1u, base, r + k, hi, pad_mode, pad_value);
                }
                tmp1[base + as<usize>(r)] = acc;
            }
        }
    }
    for (i32 p = 0; p < pi; ++p) {
        for (i32 r = 0; r < hi; ++r) {
            const usize base = as<usize>(p) * plane + as<usize>(r);
            for (i32 c = 0; c < wi; ++c) {
                f64 acc = 0.0;
                for (i32 k = -hc; k <= hc; ++k) {
                    acc += sample_padded_1d(tmp1.data(), h, base, c + k, wi, pad_mode, pad_value);
                }
                tmp2[as<usize>(p) * plane + as<usize>(c) * h + as<usize>(r)] = acc;
            }
        }
    }
    for (i32 c = 0; c < wi; ++c) {
        for (i32 r = 0; r < hi; ++r) {
            const usize base = as<usize>(c) * h + as<usize>(r);
            for (i32 p = 0; p < pi; ++p) {
                f64 acc = 0.0;
                for (i32 k = -hp; k <= hp; ++k) {
                    acc += sample_padded_1d(tmp2.data(), plane, base, p + k, pi, pad_mode, pad_value);
                }
                dst[as<usize>(p) * plane + base] = acc * norm_factor;
            }
        }
    }
    return Error::ok();
}

Error box_filter_2d_replicate(MatRef<u8> in, i32 filter_size, MutMatRef<u8> out, Allocator* alloc) {
    const usize height = in.rows();
    const usize width = in.cols();
    const usize n = height * width;
    if (in.empty() || out.rows() != height || out.cols() != width) {
        return Error{ErrorCode::InvalidArgument, 0};
    }
    if (filter_size <= 0) {
        filter_size = 3;
    }
    if ((filter_size & 1) == 0) {
        filter_size += 1;
    }

    const u8* in_col_major = in.data();
    u8* out_col_major = out.data();
    const i32 k = filter_size;
    const i32 hk = (k - 1) / 2;
    const i32 h = as<i32>(height);
    const i32 w = as<i32>(width);
    const i32 hs = h + 2 * hk + 1;
    const i32 ws = w + 2 * hk + 1;

    ArenaTemp scratch = get_scratch(alloc);
    if (as<u64>(hs) * as<u64>(ws) * u64{255} < (u64{1} << 32) &&
        as<u64>(k) * as<u64>(k) * u64{511} < (u64{1} << 32)) {
        Array<u32> sat(as<usize>(hs) * as<usize>(ws), u32{0}, scratch.allocator());
        auto q = [&](i32 r, i32 c) noexcept -> u32& {
            return sat[as<usize>(c) * as<usize>(hs) + as<usize>(r)];
        };
        for (i32 c = 1; c < ws; ++c) {
            const i32 sc = clamp((c - 1) - hk, 0, w - 1);
            const usize src_col = as<usize>(sc) * height;
            for (i32 r = 1; r < hs; ++r) {
                const i32 sr = clamp((r - 1) - hk, 0, h - 1);
                q(r, c) = as<u32>(in_col_major[src_col + as<usize>(sr)]) + q(r - 1, c) +
                          q(r, c - 1) - q(r - 1, c - 1);
            }
        }
        const u32 k2 = as<u32>(k) * as<u32>(k);
        for (i32 c = 0; c < w; ++c) {
            for (i32 r = 0; r < h; ++r) {
                const u32 sum = (q(r + k, c + k) + q(r, c)) - (q(r, c + k) + q(r + k, c));
                out_col_major[as<usize>(c) * height + as<usize>(r)] =
                    as<u8>((u32{2} * sum + k2) / (u32{2} * k2));
            }
        }
        return Error::ok();
    }

    Array<f64> in_f(n, scratch.allocator());
    Array<f64> out_f(n, scratch.allocator());
    for (usize i = 0; i < n; ++i) {
        in_f[i] = as<f64>(in_col_major[i]);
    }
    KEEL_TRY(box_filter_2d_replicate(MatRef<f64>(in_f.as_ref(), height, width), k,
                                     MutMatRef<f64>(out_f.as_mut_ref(), height, width),
                                     scratch.allocator()));
    for (usize i = 0; i < n; ++i) {
        const f64 v = clamp(out_f[i], 0.0, 255.0);
        out_col_major[i] = as<u8>(keel::round(v));
    }
    return Error::ok();
}

Error integral_box_filter_2d(VolRef<f64> sat, i32 fh, i32 fw, f64 norm_factor,
                             MutVolRef<f64> out) noexcept {
    const usize h1 = sat.extent(0);
    const usize w1 = sat.extent(1);
    const usize pages = sat.extent(2);
    if (sat.empty() || fh <= 0 || fw <= 0 || (fh & 1) == 0 || (fw & 1) == 0 || h1 < 2 || w1 < 2) {
        return Error{ErrorCode::InvalidArgument, 0};
    }
    const usize h = h1 - 1;
    const usize w = w1 - 1;
    if (as<usize>(fh) > h || as<usize>(fw) > w) {
        return Error{ErrorCode::InvalidArgument, 0};
    }
    const usize out_h = h - as<usize>(fh) + 1;
    const usize out_w = w - as<usize>(fw) + 1;
    if (out.extent(0) != out_h || out.extent(1) != out_w || out.extent(2) != pages) {
        return Error{ErrorCode::InvalidArgument, 0};
    }
    const usize in_plane = h1 * w1;
    const usize out_plane = out_h * out_w;
    const f64* sat_col_major = sat.data();
    f64* out_col_major = out.data();

    for (usize c = 0; c < pages; ++c) {
        const usize base = c * in_plane;
        const usize out_base = c * out_plane;
        for (usize oj = 0; oj < out_w; ++oj) {
            const usize c0 = oj;
            const usize c1 = oj + as<usize>(fw);
            for (usize oi = 0; oi < out_h; ++oi) {
                const usize r0 = oi;
                const usize r1 = oi + as<usize>(fh);
                const f64 s = sat_col_major[base + c1 * h1 + r1] -
                              sat_col_major[base + c1 * h1 + r0] -
                              sat_col_major[base + c0 * h1 + r1] +
                              sat_col_major[base + c0 * h1 + r0];
                out_col_major[out_base + oj * out_h + oi] = s * norm_factor;
            }
        }
    }
    return Error::ok();
}

Error integral_box_filter_3d(VolRef<f64> sat, i32 fh, i32 fw, i32 fp, f64 norm_factor,
                             MutVolRef<f64> out) noexcept {
    const usize h1 = sat.extent(0);
    const usize w1 = sat.extent(1);
    const usize d1 = sat.extent(2);
    if (sat.empty() || fh <= 0 || fw <= 0 || fp <= 0 || (fh & 1) == 0 || (fw & 1) == 0 ||
        (fp & 1) == 0 || h1 < 2 || w1 < 2 || d1 < 2) {
        return Error{ErrorCode::InvalidArgument, 0};
    }
    const usize h = h1 - 1;
    const usize w = w1 - 1;
    const usize d = d1 - 1;
    if (as<usize>(fh) > h || as<usize>(fw) > w || as<usize>(fp) > d) {
        return Error{ErrorCode::InvalidArgument, 0};
    }
    const usize out_h = h - as<usize>(fh) + 1;
    const usize out_w = w - as<usize>(fw) + 1;
    const usize out_d = d - as<usize>(fp) + 1;
    if (out.extent(0) != out_h || out.extent(1) != out_w || out.extent(2) != out_d) {
        return Error{ErrorCode::InvalidArgument, 0};
    }
    const usize plane = h1 * w1;
    const f64* sat_col_major = sat.data();
    f64* out_col_major = out.data();

    auto iat = [&](usize r, usize c, usize p) noexcept -> f64 {
        return sat_col_major[p * plane + c * h1 + r];
    };

    for (usize ok = 0; ok < out_d; ++ok) {
        const usize p0 = ok;
        const usize p1 = ok + as<usize>(fp);
        for (usize oj = 0; oj < out_w; ++oj) {
            const usize c0 = oj;
            const usize c1 = oj + as<usize>(fw);
            for (usize oi = 0; oi < out_h; ++oi) {
                const usize r0 = oi;
                const usize r1 = oi + as<usize>(fh);
                const f64 s = iat(r1, c1, p1) - iat(r0, c1, p1) - iat(r1, c0, p1) -
                              iat(r1, c1, p0) + iat(r0, c0, p1) + iat(r0, c1, p0) +
                              iat(r1, c0, p0) - iat(r0, c0, p0);
                out_col_major[ok * out_h * out_w + oj * out_h + oi] = s * norm_factor;
            }
        }
    }
    return Error::ok();
}

Error modefilt(VolRef<u8> src, i32 fh, i32 fw, i32 fd, PadMode pad_mode,
               MutVolRef<u8> out) noexcept {
    const bool is_3d = (fd > 0);
    if (src.empty() || fh <= 0 || fw <= 0 || (fh & 1) == 0 || (fw & 1) == 0 ||
        (is_3d && (fd & 1) == 0)) {
        return Error{ErrorCode::InvalidArgument, 0};
    }
    const usize height = src.extent(0);
    const usize width = src.extent(1);
    const usize pages = src.extent(2);
    const usize d_eff = is_3d ? pages : 1u;
    if (out.extent(0) != height || out.extent(1) != width || out.extent(2) < d_eff) {
        return Error{ErrorCode::InvalidArgument, 0};
    }
    const usize plane = height * width;
    const u8* src_col_major = src.data();
    u8* out_col_major = out.data();

    const i32 h = as<i32>(height);
    const i32 w = as<i32>(width);
    const i32 d = as<i32>(d_eff);
    const i32 hh = fh / 2;
    const i32 hw = fw / 2;
    const i32 hd = is_3d ? (fd / 2) : 0;

    auto reflect = [&](i32 v, i32 n) noexcept -> i32 {
        if (pad_mode == PadMode::Constant) {
            return (v < 0 || v >= n) ? -1 : v;
        }
        return fold_index(v, n, pad_mode);
    };

    for (i32 p = 0; p < d; ++p) {
        for (i32 c = 0; c < w; ++c) {
            for (i32 r = 0; r < h; ++r) {
                i32 hist[256] = {};
                for (i32 dp = -hd; dp <= hd; ++dp) {
                    const i32 ps = is_3d ? reflect(p + dp, d) : 0;
                    for (i32 dc = -hw; dc <= hw; ++dc) {
                        const i32 cs = reflect(c + dc, w);
                        for (i32 dr = -hh; dr <= hh; ++dr) {
                            const i32 rs = reflect(r + dr, h);
                            u8 v = 0;
                            if (rs >= 0 && cs >= 0 && (!is_3d || ps >= 0)) {
                                v = src_col_major[as<usize>(ps) * plane + as<usize>(cs) * height +
                                                  as<usize>(rs)];
                            }
                            ++hist[v];
                        }
                    }
                }
                i32 best_val = 0;
                i32 best_cnt = -1;
                for (i32 v = 0; v < 256; ++v) {
                    if (hist[v] > best_cnt) {
                        best_cnt = hist[v];
                        best_val = v;
                    }
                }
                const u8 center = src_col_major[as<usize>(p) * plane + as<usize>(c) * height +
                                                as<usize>(r)];
                if (hist[center] == best_cnt) {
                    best_val = as<i32>(center);
                }
                out_col_major[as<usize>(p) * plane + as<usize>(c) * height + as<usize>(r)] =
                    as<u8>(best_val);
            }
        }
    }
    return Error::ok();
}

Error modefilt(VolRef<f64> src, i32 fh, i32 fw, i32 fd, PadMode pad_mode, MutVolRef<f64> out,
               Allocator* alloc) {
    const bool is_3d = (fd > 0);
    if (src.empty() || fh <= 0 || fw <= 0 || (fh & 1) == 0 || (fw & 1) == 0 ||
        (is_3d && (fd & 1) == 0)) {
        return Error{ErrorCode::InvalidArgument, 0};
    }
    const usize height = src.extent(0);
    const usize width = src.extent(1);
    const usize pages = src.extent(2);
    const usize d_eff = is_3d ? pages : 1u;
    if (out.extent(0) != height || out.extent(1) != width || out.extent(2) < d_eff) {
        return Error{ErrorCode::InvalidArgument, 0};
    }
    const usize plane = height * width;
    const f64* src_col_major = src.data();
    f64* out_col_major = out.data();

    const i32 h = as<i32>(height);
    const i32 w = as<i32>(width);
    const i32 d = as<i32>(d_eff);
    const i32 hh = fh / 2;
    const i32 hw = fw / 2;
    const i32 hd = is_3d ? (fd / 2) : 0;

    auto reflect = [&](i32 v, i32 n) noexcept -> i32 {
        if (pad_mode == PadMode::Constant) {
            return (v < 0 || v >= n) ? -1 : v;
        }
        return fold_index(v, n, pad_mode);
    };

    ArenaTemp scratch = get_scratch(alloc);
    Array<f64> vals(scratch.allocator());
    vals.reserve(as<usize>(fh) * as<usize>(fw) * as<usize>(is_3d ? fd : 1));

    for (i32 p = 0; p < d; ++p) {
        for (i32 c = 0; c < w; ++c) {
            for (i32 r = 0; r < h; ++r) {
                vals.clear();
                for (i32 dp = -hd; dp <= hd; ++dp) {
                    const i32 ps = is_3d ? reflect(p + dp, d) : 0;
                    for (i32 dc = -hw; dc <= hw; ++dc) {
                        const i32 cs = reflect(c + dc, w);
                        for (i32 dr = -hh; dr <= hh; ++dr) {
                            const i32 rs = reflect(r + dr, h);
                            if (rs < 0 || cs < 0 || (is_3d && ps < 0)) {
                                if (pad_mode == PadMode::Constant) {
                                    vals.push_back(0.0);
                                }
                            } else {
                                const f64 val = src_col_major[as<usize>(ps) * plane +
                                                              as<usize>(cs) * height +
                                                              as<usize>(rs)];
                                if (!is_nan(val)) {
                                    vals.push_back(val);
                                }
                            }
                        }
                    }
                }
                if (vals.empty()) {
                    out_col_major[as<usize>(p) * plane + as<usize>(c) * height + as<usize>(r)] =
                        kNaN;
                    continue;
                }
                sort(vals.as_mut_ref());
                const f64 center = src_col_major[as<usize>(p) * plane + as<usize>(c) * height +
                                                 as<usize>(r)];
                i32 best_cnt = -1;
                f64 best_val = 0.0;
                for (usize vi = 0; vi < vals.size();) {
                    usize vj = vi + 1;
                    while (vj < vals.size() && vals[vj] == vals[vi]) {
                        ++vj;
                    }
                    const i32 cnt = as<i32>(vj - vi);
                    if (cnt > best_cnt || (cnt == best_cnt && vals[vi] == center)) {
                        best_cnt = cnt;
                        best_val = vals[vi];
                    }
                    vi = vj;
                }
                out_col_major[as<usize>(p) * plane + as<usize>(c) * height + as<usize>(r)] =
                    best_val;
            }
        }
    }
    return Error::ok();
}

Error medfilt2(MatRef<u8> src, i32 rows, i32 cols, MutMatRef<u8> out, Allocator* alloc) {
    const usize height = src.rows();
    const usize width = src.cols();
    const usize n = height * width;
    if (src.empty() || rows <= 0 || cols <= 0 || out.rows() != height || out.cols() != width) {
        return Error{ErrorCode::InvalidArgument, 0};
    }

    const u8* src_col_major = src.data();
    u8* out_col_major = out.data();
    ArenaTemp scratch = get_scratch(alloc);
    if (rows == 3 && cols == 3) {
        Array<u8> src_copy(scratch.allocator());
        if (out_col_major == src_col_major) {
            src_copy.resize_uninit(n);
            for (usize i = 0; i < n; ++i) src_copy[i] = src_col_major[i];
            src_col_major = src_copy.data();
        }
        const i32 h = as<i32>(height);
        const i32 w = as<i32>(width);
        auto run_cols = [&](usize cb, usize ce) noexcept {
            for (usize oc_u = cb; oc_u < ce; ++oc_u) {
                const i32 oc = as<i32>(oc_u);
                u8* dcol = out_col_major + oc_u * height;
                if (h >= 3 && oc >= 1 && oc + 1 < w) {
                    const u8* c0 = src_col_major + as<usize>(oc - 1) * height;
                    const u8* c1 = src_col_major + oc_u * height;
                    const u8* c2 = src_col_major + as<usize>(oc + 1) * height;
                    {
                        u8 p[9] = {u8{0}, c0[0], c0[1], u8{0}, c1[0], c1[1], u8{0}, c2[0], c2[1]};
                        dcol[0] = med9_u8(p);
                    }
                    for (i32 r = 1; r + 1 < h; ++r) {
                        u8 p[9] = {
                            c0[r - 1], c0[r], c0[r + 1],
                            c1[r - 1], c1[r], c1[r + 1],
                            c2[r - 1], c2[r], c2[r + 1]
                        };
                        dcol[r] = med9_u8(p);
                    }
                    {
                        const i32 r = h - 1;
                        u8 p[9] = {c0[r - 1], c0[r], u8{0}, c1[r - 1], c1[r], u8{0}, c2[r - 1], c2[r], u8{0}};
                        dcol[r] = med9_u8(p);
                    }
                } else {
                    for (i32 r = 0; r < h; ++r) {
                        u8 p[9];
                        usize m = 0;
                        for (i32 kj = -1; kj <= 1; ++kj) {
                            const i32 c_in = oc + kj;
                            for (i32 ki = -1; ki <= 1; ++ki) {
                                const i32 r_in = r + ki;
                                p[m++] = (r_in < 0 || r_in >= h || c_in < 0 || c_in >= w)
                                             ? u8{0}
                                             : src_col_major[as<usize>(c_in) * height + as<usize>(r_in)];
                            }
                        }
                        dcol[r] = med9_u8(p);
                    }
                }
            }
        };
        if (n >= 16384u && width > 1u) {
            parallel_for(width, usize{1}, run_cols);
        } else {
            run_cols(usize{0}, width);
        }
        return Error::ok();
    }
    if ((rows & 1) != 0 && (cols & 1) != 0) {
        const i32 h = as<i32>(height);
        const i32 w = as<i32>(width);
        const i32 hr = (rows - 1) / 2;
        const i32 hc = (cols - 1) / 2;
        const i32 hp = h + rows - 1;
        const i32 wp = w + cols - 1;
        Array<u8> pp(as<usize>(hp) * as<usize>(wp), u8{0}, scratch.allocator());
        for (i32 c = 0; c < w; ++c) {
            const usize scol = as<usize>(c) * height;
            u8* pcol = pp.data() + as<usize>(c + hc) * as<usize>(hp) + as<usize>(hr);
            for (i32 r = 0; r < h; ++r) {
                pcol[r] = src_col_major[scol + as<usize>(r)];
            }
        }

        const i32 th = (rows * cols) / 2;
        i32 hist[256];
        for (i32 oc = 0; oc < w; ++oc) {
            for (i32 i = 0; i < 256; ++i) {
                hist[i] = 0;
            }
            for (i32 wc = 0; wc < cols; ++wc) {
                const u8* col = pp.data() + as<usize>(oc + wc) * as<usize>(hp);
                for (i32 wr = 0; wr < rows; ++wr) {
                    ++hist[col[wr]];
                }
            }
            i32 med = 0;
            i32 below = 0;
            while (below + hist[med] <= th) {
                below += hist[med];
                ++med;
            }
            out_col_major[as<usize>(oc) * height] = as<u8>(med);

            for (i32 orow = 1; orow < h; ++orow) {
                const i32 r_out = orow - 1;
                const i32 r_in = orow + rows - 1;
                for (i32 wc = 0; wc < cols; ++wc) {
                    const u8* col = pp.data() + as<usize>(oc + wc) * as<usize>(hp);
                    const u8 vo = col[r_out];
                    --hist[vo];
                    if (as<i32>(vo) < med) {
                        --below;
                    }
                    const u8 vi = col[r_in];
                    ++hist[vi];
                    if (as<i32>(vi) < med) {
                        ++below;
                    }
                }
                while (below > th) {
                    --med;
                    below -= hist[med];
                }
                while (below + hist[med] <= th) {
                    below += hist[med];
                    ++med;
                }
                out_col_major[as<usize>(oc) * height + as<usize>(orow)] = as<u8>(med);
            }
        }
        return Error::ok();
    }

    Array<f64> src_f(n, scratch.allocator());
    Array<f64> out_f(n, scratch.allocator());
    for (usize i = 0; i < n; ++i) {
        src_f[i] = as<f64>(src_col_major[i]);
    }
    KEEL_TRY(medfilt2(MatRef<f64>(src_f.as_ref(), height, width), rows, cols,
                      MutMatRef<f64>(out_f.as_mut_ref(), height, width), scratch.allocator()));
    for (usize i = 0; i < n; ++i) {
        out_col_major[i] = as<u8>(keel::round(clamp(out_f[i], 0.0, 255.0)));
    }
    return Error::ok();
}

Error medfilt2(MatRef<f64> src_mat, i32 rows, i32 cols, MutMatRef<f64> out, Allocator* alloc) {
    const usize height = src_mat.rows();
    const usize width = src_mat.cols();
    const usize n = height * width;
    if (src_mat.empty() || rows <= 0 || cols <= 0 || out.rows() != height || out.cols() != width) {
        return Error{ErrorCode::InvalidArgument, 0};
    }

    ArenaTemp scratch = get_scratch(alloc);
    Array<f64> src_copy(scratch.allocator());
    const f64* src = src_mat.data();
    f64* out_col_major = out.data();
    if (out_col_major == src) {
        src_copy.resize(n);
        for (usize i = 0; i < n; ++i) src_copy[i] = src[i];
        src = src_copy.data();
    }

    const i32 h = as<i32>(height);
    const i32 w = as<i32>(width);
    if (rows == 3 && cols == 3) {
        const usize thres = (n >= 16384u && width > 1u) ? usize{1} : (width + usize{1});
        bool any_nan = false;
        for (usize i = 0; i < n; ++i) {
            if (is_nan(src[i])) {
                any_nan = true;
                break;
            }
        }
        parallel_for(width, thres, [&](usize cb, usize ce) noexcept {
            for (usize oc_u = cb; oc_u < ce; ++oc_u) {
                const i32 oc = as<i32>(oc_u);
                f64* dcol = out_col_major + oc_u * height;
                if (!any_nan && h >= 3 && oc >= 1 && oc + 1 < w) {
                    const f64* c0 = src + as<usize>(oc - 1) * height;
                    const f64* c1 = src + oc_u * height;
                    const f64* c2 = src + as<usize>(oc + 1) * height;
                    {
                        f64 p[9] = {0.0, c0[0], c0[1], 0.0, c1[0], c1[1], 0.0, c2[0], c2[1]};
                        dcol[0] = med9(p);
                    }
                    for (i32 r = 1; r + 1 < h; ++r) {
                        f64 p[9] = {
                            c0[r - 1], c0[r], c0[r + 1],
                            c1[r - 1], c1[r], c1[r + 1],
                            c2[r - 1], c2[r], c2[r + 1]
                        };
                        dcol[r] = med9(p);
                    }
                    {
                        const i32 r = h - 1;
                        f64 p[9] = {c0[r - 1], c0[r], 0.0, c1[r - 1], c1[r], 0.0, c2[r - 1], c2[r], 0.0};
                        dcol[r] = med9(p);
                    }
                } else {
                    for (i32 orow = 0; orow < h; ++orow) {
                        f64 p[9];
                        usize m = 0;
                        bool win_nan = false;
                        for (i32 kj = -1; kj <= 1; ++kj) {
                            const i32 c_in = oc + kj;
                            for (i32 ki = -1; ki <= 1; ++ki) {
                                const i32 r_in = orow + ki;
                                const f64 v = (r_in < 0 || r_in >= h || c_in < 0 || c_in >= w)
                                                  ? 0.0
                                                  : src[as<usize>(c_in) * height + as<usize>(r_in)];
                                if (is_nan(v)) {
                                    win_nan = true;
                                }
                                p[m++] = v;
                            }
                        }
                        dcol[orow] = win_nan ? median_of_buffer(p, 9) : med9(p);
                    }
                }
            }
        });
        return Error::ok();
    }

    const i32 half_r = rows / 2;
    const i32 half_c = cols / 2;
    Array<f64> window(as<usize>(rows) * as<usize>(cols), 0.0, scratch.allocator());

    for (i32 oc = 0; oc < w; ++oc) {
        for (i32 orow = 0; orow < h; ++orow) {
            usize idx = 0;
            for (i32 kj = 0; kj < cols; ++kj) {
                const i32 c_in = oc + kj - half_c;
                for (i32 ki = 0; ki < rows; ++ki) {
                    const i32 r_in = orow + ki - half_r;
                    window[idx++] = (r_in < 0 || r_in >= h || c_in < 0 || c_in >= w)
                                        ? 0.0
                                        : src[as<usize>(c_in) * height + as<usize>(r_in)];
                }
            }
            out_col_major[as<usize>(oc) * height + as<usize>(orow)] =
                median_of_buffer(window.data(), idx);
        }
    }
    return Error::ok();
}

Error medfilt2_ex(MatRef<f64> src_mat, i32 rows, i32 cols, PadMode pad_mode, f64 pad_value,
                  MutMatRef<f64> out, Allocator* alloc) {
    if (pad_mode == PadMode::Constant && pad_value == 0.0) {
        return medfilt2(src_mat, rows, cols, out, alloc);
    }
    const usize height = src_mat.rows();
    const usize width = src_mat.cols();
    const usize n = height * width;
    if (src_mat.empty() || rows <= 0 || cols <= 0 || out.rows() != height || out.cols() != width) {
        return Error{ErrorCode::InvalidArgument, 0};
    }

    ArenaTemp scratch = get_scratch(alloc);
    Array<f64> src_copy(scratch.allocator());
    const f64* src = src_mat.data();
    f64* out_col_major = out.data();
    if (out_col_major == src) {
        src_copy.resize(n);
        for (usize i = 0; i < n; ++i) src_copy[i] = src[i];
        src = src_copy.data();
    }

    const i32 h = as<i32>(height);
    const i32 w = as<i32>(width);
    if (rows == 3 && cols == 3) {
        bool any_nan = (pad_mode == PadMode::Constant && is_nan(pad_value));
        if (!any_nan) {
            for (usize i = 0; i < n; ++i) {
                if (is_nan(src[i])) {
                    any_nan = true;
                    break;
                }
            }
        }
        const usize thres = (n >= 16384u && width > 1u) ? usize{1} : (width + usize{1});
        parallel_for(width, thres, [&](usize cb, usize ce) noexcept {
            for (usize oc_u = cb; oc_u < ce; ++oc_u) {
                const i32 oc = as<i32>(oc_u);
                f64* dcol = out_col_major + oc_u * height;
                if (!any_nan && h >= 3 && oc >= 1 && oc + 1 < w) {
                    const f64* c0 = src + as<usize>(oc - 1) * height;
                    const f64* c1 = src + oc_u * height;
                    const f64* c2 = src + as<usize>(oc + 1) * height;
                    {
                        f64 p[9];
                        usize m = 0;
                        for (i32 kj = -1; kj <= 1; ++kj) {
                            for (i32 ki = -1; ki <= 1; ++ki) {
                                p[m++] = sample_padded_2d(src, ki, oc + kj, h, w, pad_mode, pad_value);
                            }
                        }
                        dcol[0] = med9(p);
                    }
                    for (i32 r = 1; r + 1 < h; ++r) {
                        f64 p[9] = {
                            c0[r - 1], c0[r], c0[r + 1],
                            c1[r - 1], c1[r], c1[r + 1],
                            c2[r - 1], c2[r], c2[r + 1]
                        };
                        dcol[r] = med9(p);
                    }
                    {
                        const i32 r = h - 1;
                        f64 p[9];
                        usize m = 0;
                        for (i32 kj = -1; kj <= 1; ++kj) {
                            for (i32 ki = -1; ki <= 1; ++ki) {
                                p[m++] = sample_padded_2d(src, r + ki, oc + kj, h, w, pad_mode, pad_value);
                            }
                        }
                        dcol[r] = med9(p);
                    }
                } else {
                    for (i32 orow = 0; orow < h; ++orow) {
                        f64 p[9];
                        usize m = 0;
                        bool win_nan = false;
                        for (i32 kj = -1; kj <= 1; ++kj) {
                            for (i32 ki = -1; ki <= 1; ++ki) {
                                const f64 v = sample_padded_2d(
                                    src, orow + ki, oc + kj, h, w, pad_mode, pad_value);
                                if (is_nan(v)) {
                                    win_nan = true;
                                }
                                p[m++] = v;
                            }
                        }
                        dcol[orow] = win_nan ? median_of_buffer(p, 9) : med9(p);
                    }
                }
            }
        });
        return Error::ok();
    }

    const i32 half_r = rows / 2;
    const i32 half_c = cols / 2;
    Array<f64> window(as<usize>(rows) * as<usize>(cols), 0.0, scratch.allocator());

    for (i32 oc = 0; oc < w; ++oc) {
        for (i32 orow = 0; orow < h; ++orow) {
            usize idx = 0;
            for (i32 kj = 0; kj < cols; ++kj) {
                const i32 c_in = oc + kj - half_c;
                for (i32 ki = 0; ki < rows; ++ki) {
                    const i32 r_in = orow + ki - half_r;
                    window[idx++] = sample_padded_2d(src, r_in, c_in, h, w, pad_mode, pad_value);
                }
            }
            out_col_major[as<usize>(oc) * height + as<usize>(orow)] =
                median_of_buffer(window.data(), idx);
        }
    }
    return Error::ok();
}

Error imsharpen_2d(MatRef<f64> img, f64 radius, f64 amount, f64 threshold, MutMatRef<f64> out,
                   Allocator* alloc) {
    const usize height = img.rows();
    const usize width = img.cols();
    const usize n = height * width;
    if (img.empty() || out.rows() != height || out.cols() != width || !is_finite(amount) ||
        !is_finite(threshold) || !(threshold >= 0.0 && threshold <= 1.0) ||
        (radius > 0.0 && (!is_finite(radius) || radius > 1e6))) {
        return Error{ErrorCode::InvalidArgument, 0};
    }
    if (!(radius > 0.0)) {
        radius = 1.0;
    }
    i32 fs = 2 * as<i32>(keel::ceil(2.0 * radius)) + 1;
    if (fs < 3) {
        fs = 3;
    }
    if ((fs & 1) == 0) {
        fs += 1;
    }

    ArenaTemp scratch = get_scratch(alloc);
    Array<f64> blurred(n, 0.0, scratch.allocator());
    KEEL_TRY(gaussian_filter_2d(img, radius, fs, false,
                                MutMatRef<f64>(blurred.as_mut_ref(), height, width),
                                scratch.allocator()));

    const f64* img_col_major = img.data();
    f64* out_col_major = out.data();
    if (threshold == 0.0) {
        for (usize i = 0; i < n; ++i) {
            out_col_major[i] = img_col_major[i] + amount * (img_col_major[i] - blurred[i]);
        }
        return Error::ok();
    }

    Array<f64> high(n, 0.0, scratch.allocator());
    f64 max_abs = 0.0;
    for (usize i = 0; i < n; ++i) {
        const f64 v = img_col_major[i] - blurred[i];
        high[i] = v;
        const f64 a = keel::abs(v);
        if (a > max_abs) {
            max_abs = a;
        }
    }
    const f64 thr_abs = threshold * max_abs;
    for (usize i = 0; i < n; ++i) {
        const f64 hval = (keel::abs(high[i]) < thr_abs) ? 0.0 : high[i];
        out_col_major[i] = img_col_major[i] + amount * hval;
    }
    return Error::ok();
}

Error imbilatfilt_2d_ex(MatRef<f64> img, f64 degree_of_smoothing, f64 spatial_sigma,
                         i32 nhood_size, PadMode pad_mode, f64 pad_value, MutMatRef<f64> out,
                         Allocator* alloc) {
    const usize height = img.rows();
    const usize width = img.cols();
    if (img.empty() || out.rows() != height || out.cols() != width ||
        !is_finite(degree_of_smoothing) || !(degree_of_smoothing > 0.0) ||
        !is_finite(spatial_sigma) || !(spatial_sigma > 0.0) || spatial_sigma > 1e6 ||
        nhood_size < 1 || (nhood_size % 2) == 0) {
        return Error{ErrorCode::InvalidArgument, 0};
    }

    const i32 half = (nhood_size - 1) / 2;
    const f64 inv2ss = 0.5 / (spatial_sigma * spatial_sigma);
    const f64 inv2dos = 0.5 / degree_of_smoothing;

    ArenaTemp scratch = get_scratch(alloc);
    Array<f64> sw(as<usize>(nhood_size) * as<usize>(nhood_size), 0.0, scratch.allocator());
    for (i32 di = -half; di <= half; ++di) {
        for (i32 dj = -half; dj <= half; ++dj) {
            sw[as<usize>(di + half) * as<usize>(nhood_size) + as<usize>(dj + half)] =
                keel::exp(-as<f64>(di * di + dj * dj) * inv2ss);
        }
    }

    const usize mp = height + as<usize>(2 * half);
    const usize wp = width + as<usize>(2 * half);
    Array<f64> padded(mp * wp, 0.0, scratch.allocator());
    KEEL_TRY(padarray(img, half, half, half, half, pad_mode, pad_value,
                      MutMatRef<f64>(padded.as_mut_ref(), mp, wp)));

    const f64* img_col_major = img.data();
    f64* out_col_major = out.data();
    for (usize c = 0; c < width; ++c) {
        const i32 pc = as<i32>(c) + half;
        for (usize r = 0; r < height; ++r) {
            const i32 pr = as<i32>(r) + half;
            const f64 ic = img_col_major[c * height + r];
            f64 sum_w = 0.0;
            f64 sum_delta = 0.0;
            for (i32 dj = -half; dj <= half; ++dj) {
                const usize col_off = as<usize>(pc + dj) * mp;
                for (i32 di = -half; di <= half; ++di) {
                    const f64 v = padded[col_off + as<usize>(pr + di)];
                    const f64 dv = v - ic;
                    const f64 wt = sw[as<usize>(di + half) * as<usize>(nhood_size) + as<usize>(dj + half)] *
                                   keel::exp(-(dv * dv) * inv2dos);
                    sum_w += wt;
                    sum_delta += wt * dv;
                }
            }
            out_col_major[c * height + r] = (sum_w > 0.0) ? (ic + sum_delta / sum_w) : ic;
        }
    }
    return Error::ok();
}

Error imbilatfilt_rgb_ex(VolRef<f64> rgb, f64 degree_of_smoothing, f64 spatial_sigma,
                          i32 nhood_size, PadMode pad_mode, f64 pad_value, MutVolRef<f64> out,
                          Allocator* alloc) {
    const usize height = rgb.extent(0);
    const usize width = rgb.extent(1);
    const usize chans = rgb.extent(2);
    if (rgb.empty() || chans != 3u || out.extent(0) != height || out.extent(1) != width ||
        out.extent(2) != 3u || !is_finite(degree_of_smoothing) || !(degree_of_smoothing > 0.0) ||
        !is_finite(spatial_sigma) || !(spatial_sigma > 0.0) || spatial_sigma > 1e6 ||
        nhood_size < 1 || (nhood_size % 2) == 0) {
        return Error{ErrorCode::InvalidArgument, 0};
    }

    const i32 half = (nhood_size - 1) / 2;
    const f64 inv2ss = 0.5 / (spatial_sigma * spatial_sigma);
    const f64 inv2dos = 0.5 / degree_of_smoothing;

    ArenaTemp scratch = get_scratch(alloc);
    Array<f64> sw(as<usize>(nhood_size) * as<usize>(nhood_size), 0.0, scratch.allocator());
    for (i32 di = -half; di <= half; ++di) {
        for (i32 dj = -half; dj <= half; ++dj) {
            sw[as<usize>(di + half) * as<usize>(nhood_size) + as<usize>(dj + half)] =
                keel::exp(-as<f64>(di * di + dj * dj) * inv2ss);
        }
    }

    const usize hw = height * width;
    const usize mp = height + as<usize>(2 * half);
    const usize wp = width + as<usize>(2 * half);
    const usize mwp = mp * wp;
    Array<f64> pad0(mwp, 0.0, scratch.allocator());
    Array<f64> pad1(mwp, 0.0, scratch.allocator());
    Array<f64> pad2(mwp, 0.0, scratch.allocator());
    const f64* src = rgb.data();
    KEEL_TRY(padarray(MatRef<f64>(ArrayRef<f64>(src + 0u * hw, hw), height, width), half, half,
                      half, half, pad_mode, pad_value, MutMatRef<f64>(pad0.as_mut_ref(), mp, wp)));
    KEEL_TRY(padarray(MatRef<f64>(ArrayRef<f64>(src + 1u * hw, hw), height, width), half, half,
                      half, half, pad_mode, pad_value, MutMatRef<f64>(pad1.as_mut_ref(), mp, wp)));
    KEEL_TRY(padarray(MatRef<f64>(ArrayRef<f64>(src + 2u * hw, hw), height, width), half, half,
                      half, half, pad_mode, pad_value, MutMatRef<f64>(pad2.as_mut_ref(), mp, wp)));

    f64* dst = out.data();
    for (usize c = 0; c < width; ++c) {
        const i32 pc = as<i32>(c) + half;
        for (usize r = 0; r < height; ++r) {
            const i32 pr = as<i32>(r) + half;
            const usize idx = c * height + r;
            const f64 c0 = src[0u * hw + idx];
            const f64 c1 = src[1u * hw + idx];
            const f64 c2 = src[2u * hw + idx];
            f64 sum_w = 0.0;
            f64 sd0 = 0.0;
            f64 sd1 = 0.0;
            f64 sd2 = 0.0;
            for (i32 dj = -half; dj <= half; ++dj) {
                const usize col_off = as<usize>(pc + dj) * mp;
                for (i32 di = -half; di <= half; ++di) {
                    const usize pi = col_off + as<usize>(pr + di);
                    const f64 d0 = pad0[pi] - c0;
                    const f64 d1 = pad1[pi] - c1;
                    const f64 d2 = pad2[pi] - c2;
                    const f64 dist2 = d0 * d0 + d1 * d1 + d2 * d2;
                    const f64 wt = sw[as<usize>(di + half) * as<usize>(nhood_size) + as<usize>(dj + half)] *
                                   keel::exp(-dist2 * inv2dos);
                    sum_w += wt;
                    sd0 += wt * d0;
                    sd1 += wt * d1;
                    sd2 += wt * d2;
                }
            }
            if (sum_w > 0.0) {
                dst[0u * hw + idx] = c0 + sd0 / sum_w;
                dst[1u * hw + idx] = c1 + sd1 / sum_w;
                dst[2u * hw + idx] = c2 + sd2 / sum_w;
            } else {
                dst[0u * hw + idx] = c0;
                dst[1u * hw + idx] = c1;
                dst[2u * hw + idx] = c2;
            }
        }
    }
    return Error::ok();
}

Error imbilatfilt_2d(MatRef<f64> img, f64 degree_of_smoothing, f64 spatial_sigma,
                     MutMatRef<f64> out, Allocator* alloc) {
    const f64 eff_sigma = (spatial_sigma > 0.0) ? spatial_sigma : 1.0;
    const i32 half = max(1, as<i32>(keel::ceil(2.0 * eff_sigma)));
    return imbilatfilt_2d_ex(img, degree_of_smoothing, eff_sigma, 2 * half + 1,
                             PadMode::Replicate, 0.0, out, alloc);
}

Error stdfilt_2d(MatRef<f64> img, MatRef<u8> domain, MutMatRef<f64> out, Allocator* alloc) {
    const usize height = img.rows();
    const usize width = img.cols();
    const usize n = height * width;
    if (img.empty() || domain.empty() || out.rows() != height || out.cols() != width) {
        return Error{ErrorCode::InvalidArgument, 0};
    }

    const usize dom_h = domain.rows();
    const usize dom_w = domain.cols();
    const i32 h = as<i32>(height);
    const i32 w = as<i32>(width);
    const i32 kh = as<i32>(dom_h);
    const i32 kw = as<i32>(dom_w);
    const f64* img_col_major = img.data();
    const u8* domain_col_major = domain.data();
    f64* out_col_major = out.data();

    bool rect = (kh > 0 && kw > 0);
    for (usize i = 0; rect && i < dom_h * dom_w; ++i) {
        if (domain_col_major[i] == 0) {
            rect = false;
        }
    }

    ArenaTemp scratch = get_scratch(alloc);
    if (rect) {
        const i32 rh = kh / 2;
        const i32 ch = kw / 2;
        const f64 count = as<f64>(kh) * as<f64>(kw);
        const i32 hs = h + kh;
        const i32 ws = w + kw;
        Array<f64> sx(as<usize>(hs) * as<usize>(ws), 0.0, scratch.allocator());
        Array<f64> sxx(as<usize>(hs) * as<usize>(ws), 0.0, scratch.allocator());
        auto x_at = [&](i32 r, i32 c) noexcept -> f64& {
            return sx[as<usize>(c) * as<usize>(hs) + as<usize>(r)];
        };
        auto xx_at = [&](i32 r, i32 c) noexcept -> f64& {
            return sxx[as<usize>(c) * as<usize>(hs) + as<usize>(r)];
        };
        for (i32 c = 1; c < ws; ++c) {
            const i32 sc = fold_index((c - 1) - ch, w, PadMode::Symmetric);
            const usize scol = as<usize>(sc) * height;
            for (i32 r = 1; r < hs; ++r) {
                const i32 sr = fold_index((r - 1) - rh, h, PadMode::Symmetric);
                const f64 p = img_col_major[scol + as<usize>(sr)];
                x_at(r, c) = p + x_at(r - 1, c) + x_at(r, c - 1) - x_at(r - 1, c - 1);
                xx_at(r, c) = p * p + xx_at(r - 1, c) + xx_at(r, c - 1) - xx_at(r - 1, c - 1);
            }
        }
        for (i32 c = 0; c < w; ++c) {
            for (i32 r = 0; r < h; ++r) {
                const f64 s =
                    x_at(r + kh, c + kw) - x_at(r, c + kw) - x_at(r + kh, c) + x_at(r, c);
                const f64 s2 =
                    xx_at(r + kh, c + kw) - xx_at(r, c + kw) - xx_at(r + kh, c) + xx_at(r, c);
                f64 var = (count > 1.0) ? ((s2 - s * s / count) / (count - 1.0)) : 0.0;
                if (var < 0.0) {
                    var = 0.0;
                }
                out_col_major[as<usize>(c) * height + as<usize>(r)] = keel::sqrt(var);
            }
        }
        return Error::ok();
    }

    Array<Off2D> offs(scratch.allocator());
    build_domain_offsets(domain, offs);
    const usize m = offs.size();
    if (m == 0) {
        for (usize i = 0; i < n; ++i) {
            out_col_major[i] = 0.0;
        }
        return Error::ok();
    }
    for (i32 c = 0; c < w; ++c) {
        for (i32 r = 0; r < h; ++r) {
            f64 sum = 0.0;
            for (usize k = 0; k < m; ++k) {
                sum += sample_sym_2d(img_col_major, r + offs[k].dr, c + offs[k].dc, h, w);
            }
            const f64 mu = sum / as<f64>(m);
            f64 v = 0.0;
            for (usize k = 0; k < m; ++k) {
                const f64 d =
                    sample_sym_2d(img_col_major, r + offs[k].dr, c + offs[k].dc, h, w) - mu;
                v += d * d;
            }
            out_col_major[as<usize>(c) * height + as<usize>(r)] =
                (m > 1) ? keel::sqrt(v / as<f64>(m - 1)) : 0.0;
        }
    }
    return Error::ok();
}

Error stdfilt_3d(VolRef<f64> vol, VolRef<u8> domain, MutVolRef<f64> out, Allocator* alloc) {
    const usize height = vol.extent(0), width = vol.extent(1), pages = vol.extent(2);
    const usize n = height * width * pages;
    if (vol.empty() || domain.empty() || out.extent(0) != height || out.extent(1) != width ||
        out.extent(2) != pages) {
        return Error{ErrorCode::InvalidArgument, 0};
    }
    ArenaTemp scratch = get_scratch(alloc);
    Array<Off3D> offs(scratch.allocator());
    build_domain_offsets_3d(domain, offs);
    const usize m = offs.size();
    f64* out_cm = out.data();
    if (m == 0) {
        fill(out_cm, out_cm + n, 0.0);
        return Error::ok();
    }
    const f64* src = vol.data();
    const usize plane = height * width;
    const i32 hi = as<i32>(height), wi = as<i32>(width), pi = as<i32>(pages);
    for (i32 p = 0; p < pi; ++p) {
        for (i32 c = 0; c < wi; ++c) {
            for (i32 r = 0; r < hi; ++r) {
                f64 sum = 0.0;
                for (usize k = 0; k < m; ++k) {
                    const usize rs = as<usize>(fold_index(r + offs[k].dr, hi, PadMode::Symmetric));
                    const usize cs = as<usize>(fold_index(c + offs[k].dc, wi, PadMode::Symmetric));
                    const usize ps = as<usize>(fold_index(p + offs[k].dp, pi, PadMode::Symmetric));
                    sum += src[ps * plane + cs * height + rs];
                }
                const f64 mu = sum / as<f64>(m);
                f64 v = 0.0;
                for (usize k = 0; k < m; ++k) {
                    const usize rs = as<usize>(fold_index(r + offs[k].dr, hi, PadMode::Symmetric));
                    const usize cs = as<usize>(fold_index(c + offs[k].dc, wi, PadMode::Symmetric));
                    const usize ps = as<usize>(fold_index(p + offs[k].dp, pi, PadMode::Symmetric));
                    const f64 diff = src[ps * plane + cs * height + rs] - mu;
                    v += diff * diff;
                }
                out_cm[as<usize>(p) * plane + as<usize>(c) * height + as<usize>(r)] =
                    (m > 1) ? keel::sqrt(v / as<f64>(m - 1)) : 0.0;
            }
        }
    }
    return Error::ok();
}

Error ordfilt2_2d(MatRef<f64> img, i32 nth, MatRef<u8> domain, ArrayRef<f64> additive_offsets,
                  PadMode boundary, f64 pad_value, MutMatRef<f64> out, Allocator* alloc) {
    const usize height = img.rows();
    const usize width = img.cols();
    const usize n = height * width;
    const usize dom_h = domain.rows();
    const usize dom_w = domain.cols();
    const usize dom_n = dom_h * dom_w;
    if (img.empty() || domain.empty() || out.rows() != height || out.cols() != width) {
        return Error{ErrorCode::InvalidArgument, 0};
    }

    const bool has_s = (additive_offsets.size() == dom_n);
    const i32 rh = as<i32>(dom_h) / 2;
    const i32 ch = as<i32>(dom_w) / 2;
    const f64* img_col_major = img.data();
    const u8* domain_col_major = domain.data();
    f64* out_col_major = out.data();

    struct OffS {
        i32 dr;
        i32 dc;
        f64 s;
    };
    ArenaTemp scratch = get_scratch(alloc);
    Array<OffS> offs(scratch.allocator());
    offs.reserve(dom_n);
    for (usize c = 0; c < dom_w; ++c) {
        for (usize r = 0; r < dom_h; ++r) {
            const usize idx = c * dom_h + r;
            if (domain_col_major[idx] != 0) {
                const f64 sv = has_s ? additive_offsets[idx] : 0.0;
                offs.push_back(OffS{as<i32>(r) - rh, as<i32>(c) - ch, sv});
            }
        }
    }
    const i32 m = as<i32>(offs.size());
    if (m == 0) {
        for (usize i = 0; i < n; ++i) {
            out_col_major[i] = 0.0;
        }
        return Error::ok();
    }
    if (nth < 0 || nth >= m) {
        return Error{ErrorCode::InvalidArgument, 0};
    }

    const i32 h = as<i32>(height);
    const i32 w = as<i32>(width);
    Array<f64> nb(as<usize>(m), 0.0, scratch.allocator());
    const usize target = as<usize>(nth);

    for (i32 c = 0; c < w; ++c) {
        for (i32 r = 0; r < h; ++r) {
            for (i32 k = 0; k < m; ++k) {
                const OffS& o = offs[as<usize>(k)];
                nb[as<usize>(k)] =
                    sample_padded_2d(img_col_major, r + o.dr, c + o.dc, h, w, boundary, pad_value) +
                    o.s;
            }
            nth_select_f64(nb.data(), as<usize>(m), target);
            out_col_major[as<usize>(c) * height + as<usize>(r)] = nb[target];
        }
    }
    return Error::ok();
}

Error entropyfilt_2d(MatRef<u8> img, i32 nbins, MatRef<u8> domain, MutMatRef<f64> out,
                     Allocator* alloc) {
    const usize height = img.rows();
    const usize width = img.cols();
    const usize n = height * width;
    if (img.empty() || domain.empty() || nbins <= 0 || nbins > 256 || out.rows() != height ||
        out.cols() != width) {
        return Error{ErrorCode::InvalidArgument, 0};
    }

    const u8* img_col_major = img.data();
    f64* out_col_major = out.data();
    ArenaTemp scratch = get_scratch(alloc);
    Array<Off2D> offs(scratch.allocator());
    build_domain_offsets(domain, offs);
    const usize m = offs.size();
    if (m == 0) {
        for (usize i = 0; i < n; ++i) {
            out_col_major[i] = 0.0;
        }
        return Error::ok();
    }

    const i32 h = as<i32>(height);
    const i32 w = as<i32>(width);
    const f64 total = as<f64>(m);
    i32 hist[256];

    for (i32 c = 0; c < w; ++c) {
        for (i32 r = 0; r < h; ++r) {
            for (i32 b = 0; b < nbins; ++b) {
                hist[b] = 0;
            }
            for (usize k = 0; k < m; ++k) {
                const i32 rs = fold_index(r + offs[k].dr, h, PadMode::Symmetric);
                const i32 cs = fold_index(c + offs[k].dc, w, PadMode::Symmetric);
                i32 b = as<i32>(img_col_major[as<usize>(cs) * height + as<usize>(rs)]);
                if (b >= nbins) {
                    b = nbins - 1;
                }
                ++hist[b];
            }
            f64 h_bits = 0.0;
            for (i32 b = 0; b < nbins; ++b) {
                if (hist[b] <= 0) {
                    continue;
                }
                const f64 p = as<f64>(hist[b]) / total;
                h_bits -= p * keel::log2(p);
            }
            out_col_major[as<usize>(c) * height + as<usize>(r)] = h_bits;
        }
    }
    return Error::ok();
}

Error rangefilt_2d(MatRef<f64> img, MatRef<u8> domain, MutMatRef<f64> out, Allocator* alloc) {
    const usize height = img.rows();
    const usize width = img.cols();
    const usize n = height * width;
    if (img.empty() || domain.empty() || out.rows() != height || out.cols() != width) {
        return Error{ErrorCode::InvalidArgument, 0};
    }

    const f64* img_col_major = img.data();
    f64* out_col_major = out.data();
    ArenaTemp scratch = get_scratch(alloc);
    Array<Off2D> offs(scratch.allocator());
    build_domain_offsets(domain, offs);
    const usize m = offs.size();
    if (m == 0) {
        for (usize i = 0; i < n; ++i) {
            out_col_major[i] = 0.0;
        }
        return Error::ok();
    }

    const i32 h = as<i32>(height);
    const i32 w = as<i32>(width);
    const f64 pos_inf = Limits<f64>::infinity();
    for (i32 c = 0; c < w; ++c) {
        for (i32 r = 0; r < h; ++r) {
            f64 mn = pos_inf;
            f64 mx = -pos_inf;
            for (usize k = 0; k < m; ++k) {
                const f64 v = sample_sym_2d(img_col_major, r + offs[k].dr, c + offs[k].dc, h, w);
                if (v < mn) {
                    mn = v;
                }
                if (v > mx) {
                    mx = v;
                }
            }
            out_col_major[as<usize>(c) * height + as<usize>(r)] = mx - mn;
        }
    }
    return Error::ok();
}

Error rangefilt_3d(VolRef<f64> vol, VolRef<u8> domain, MutVolRef<f64> out, Allocator* alloc) {
    const usize height = vol.extent(0), width = vol.extent(1), pages = vol.extent(2);
    const usize n = height * width * pages;
    if (vol.empty() || domain.empty() || out.extent(0) != height || out.extent(1) != width ||
        out.extent(2) != pages) {
        return Error{ErrorCode::InvalidArgument, 0};
    }
    ArenaTemp scratch = get_scratch(alloc);
    Array<Off3D> offs(scratch.allocator());
    build_domain_offsets_3d(domain, offs);
    const usize m = offs.size();
    f64* out_cm = out.data();
    if (m == 0) {
        fill(out_cm, out_cm + n, 0.0);
        return Error::ok();
    }
    const f64* src = vol.data();
    const usize plane = height * width;
    const i32 hi = as<i32>(height), wi = as<i32>(width), pi = as<i32>(pages);
    const f64 pos_inf = Limits<f64>::infinity();
    for (i32 p = 0; p < pi; ++p) {
        for (i32 c = 0; c < wi; ++c) {
            for (i32 r = 0; r < hi; ++r) {
                f64 mn = pos_inf;
                f64 mx = -pos_inf;
                for (usize k = 0; k < m; ++k) {
                    const usize rs = as<usize>(fold_index(r + offs[k].dr, hi, PadMode::Symmetric));
                    const usize cs = as<usize>(fold_index(c + offs[k].dc, wi, PadMode::Symmetric));
                    const usize ps = as<usize>(fold_index(p + offs[k].dp, pi, PadMode::Symmetric));
                    const f64 v = src[ps * plane + cs * height + rs];
                    if (v < mn) mn = v;
                    if (v > mx) mx = v;
                }
                out_cm[as<usize>(p) * plane + as<usize>(c) * height + as<usize>(r)] = mx - mn;
            }
        }
    }
    return Error::ok();
}

Result<f64> wiener2_2d(MatRef<f64> unit_img, usize nh, usize nw, f64 noise_in, MutMatRef<f64> out,
                       Allocator* alloc) {
    const usize height = unit_img.rows();
    const usize width = unit_img.cols();
    const usize n = height * width;
    if (unit_img.empty() || out.rows() != height || out.cols() != width ||
        (!is_nan(noise_in) && (!is_finite(noise_in) || noise_in < 0.0))) {
        return ErrorCode::InvalidArgument;
    }
    if (nh == 0) {
        nh = 3;
    }
    if (nw == 0) {
        nw = 3;
    }

    const f64* unit_col_major = unit_img.data();
    f64* out_col_major = out.data();
    const usize hs = height + 1;
    const usize ws = width + 1;
    ArenaTemp scratch = get_scratch(alloc);
    Array<f64> sat1(hs * ws, 0.0, scratch.allocator());
    Array<f64> sat2(hs * ws, 0.0, scratch.allocator());
    auto s1 = [&](usize r, usize c) noexcept -> f64& { return sat1[c * hs + r]; };
    auto s2 = [&](usize r, usize c) noexcept -> f64& { return sat2[c * hs + r]; };

    for (usize c = 1; c < ws; ++c) {
        for (usize r = 1; r < hs; ++r) {
            const f64 v = unit_col_major[(c - 1) * height + (r - 1)];
            s1(r, c) = v + s1(r - 1, c) + s1(r, c - 1) - s1(r - 1, c - 1);
            s2(r, c) = v * v + s2(r - 1, c) + s2(r, c - 1) - s2(r - 1, c - 1);
        }
    }

    const i64 hi = as<i64>(height);
    const i64 wi = as<i64>(width);
    const i64 r_lo_off = as<i64>((nh - 1) / 2);
    const i64 r_hi_off = as<i64>(nh / 2);
    const i64 c_lo_off = as<i64>((nw - 1) / 2);
    const i64 c_hi_off = as<i64>(nw / 2);
    const f64 inv_area = 1.0 / as<f64>(nh * nw);

    Array<f64> mean_im(n, 0.0, scratch.allocator());
    Array<f64> var_im(n, 0.0, scratch.allocator());
    f64 var_sum = 0.0;

    for (i64 c = 0; c < wi; ++c) {
        const usize c0 = as<usize>(max<i64>(0, c - c_lo_off));
        const usize c1 = as<usize>(min<i64>(wi, c + c_hi_off + 1));
        for (i64 r = 0; r < hi; ++r) {
            const usize r0 = as<usize>(max<i64>(0, r - r_lo_off));
            const usize r1 = as<usize>(min<i64>(hi, r + r_hi_off + 1));
            const f64 sum1 = s1(r1, c1) - s1(r0, c1) - s1(r1, c0) + s1(r0, c0);
            const f64 sum2 = s2(r1, c1) - s2(r0, c1) - s2(r1, c0) + s2(r0, c0);
            const f64 mu = sum1 * inv_area;
            const f64 ms = sum2 * inv_area;
            const f64 vr = max(0.0, ms - mu * mu);
            const usize idx = as<usize>(c) * height + as<usize>(r);
            mean_im[idx] = mu;
            var_im[idx] = vr;
            var_sum += vr;
        }
    }

    f64 noise = noise_in;
    if (is_nan(noise)) {
        noise = var_sum / as<f64>(n);
    }

    for (usize i = 0; i < n; ++i) {
        f64 vo = var_im[i] - noise;
        if (vo < 0.0) {
            vo = 0.0;
        }
        const f64 denom = vo + noise;
        const f64 wt = (denom > 0.0) ? (vo / denom) : 0.0;
        out_col_major[i] = mean_im[i] + wt * (unit_col_major[i] - mean_im[i]);
    }
    return noise;
}

Error imboxfilt3(VolRef<f64> vol, i32 fh, i32 fw, i32 fp, MutVolRef<f64> out, Allocator* alloc) {
    const usize height = vol.extent(0);
    const usize width = vol.extent(1);
    const usize pages = vol.extent(2);
    const usize total = height * width * pages;
    if (vol.empty() || out.extent(0) != height || out.extent(1) != width ||
        out.extent(2) != pages) {
        return Error{ErrorCode::InvalidArgument, 0};
    }
    if (fh <= 0) fh = 3;
    if (fw <= 0) fw = 3;
    if (fp <= 0) fp = 3;
    if ((fh & 1) == 0) fh += 1;
    if ((fw & 1) == 0) fw += 1;
    if ((fp & 1) == 0) fp += 1;

    const f64* vol_col_major = vol.data();
    f64* out_col_major = out.data();
    const i32 h = as<i32>(height);
    const i32 w = as<i32>(width);
    const i32 p_cnt = as<i32>(pages);
    const i32 hh = fh / 2;
    const i32 hw = fw / 2;
    const i32 hp = fp / 2;
    const usize plane = height * width;

    ArenaTemp scratch = get_scratch(alloc);
    Array<f64> tmp1(total, 0.0, scratch.allocator());
    Array<f64> tmp2(total, 0.0, scratch.allocator());

    // Pass 1: H axis
    for (i32 p = 0; p < p_cnt; ++p) {
        for (i32 c = 0; c < w; ++c) {
            for (i32 r = 0; r < h; ++r) {
                f64 acc = 0.0;
                for (i32 k = -hh; k <= hh; ++k) {
                    const i32 rs = fold_index(r + k, h, PadMode::Replicate);
                    acc += vol_col_major[as<usize>(p) * plane + as<usize>(c) * height +
                                         as<usize>(rs)];
                }
                tmp1[as<usize>(p) * plane + as<usize>(c) * height + as<usize>(r)] =
                    acc / as<f64>(fh);
            }
        }
    }
    // Pass 2: W axis
    for (i32 p = 0; p < p_cnt; ++p) {
        for (i32 r = 0; r < h; ++r) {
            for (i32 c = 0; c < w; ++c) {
                f64 acc = 0.0;
                for (i32 k = -hw; k <= hw; ++k) {
                    const i32 cs = fold_index(c + k, w, PadMode::Replicate);
                    acc += tmp1[as<usize>(p) * plane + as<usize>(cs) * height + as<usize>(r)];
                }
                tmp2[as<usize>(p) * plane + as<usize>(c) * height + as<usize>(r)] =
                    acc / as<f64>(fw);
            }
        }
    }
    // Pass 3: P axis
    for (i32 p = 0; p < p_cnt; ++p) {
        for (i32 c = 0; c < w; ++c) {
            for (i32 r = 0; r < h; ++r) {
                f64 acc = 0.0;
                for (i32 k = -hp; k <= hp; ++k) {
                    const i32 ps = fold_index(p + k, p_cnt, PadMode::Replicate);
                    acc += tmp2[as<usize>(ps) * plane + as<usize>(c) * height + as<usize>(r)];
                }
                out_col_major[as<usize>(p) * plane + as<usize>(c) * height + as<usize>(r)] =
                    acc / as<f64>(fp);
            }
        }
    }
    return Error::ok();
}

Error imgaussfilt3(VolRef<f64> vol, f64 sig_h, f64 sig_w, f64 sig_p, MutVolRef<f64> out,
                   Allocator* alloc) {
    const usize height = vol.extent(0);
    const usize width = vol.extent(1);
    const usize pages = vol.extent(2);
    const usize total = height * width * pages;
    if (vol.empty() || out.extent(0) != height || out.extent(1) != width ||
        out.extent(2) != pages || (sig_h > 0.0 && (!is_finite(sig_h) || sig_h > 1e6)) ||
        (sig_w > 0.0 && (!is_finite(sig_w) || sig_w > 1e6)) ||
        (sig_p > 0.0 && (!is_finite(sig_p) || sig_p > 1e6))) {
        return Error{ErrorCode::InvalidArgument, 0};
    }

    ArenaTemp scratch = get_scratch(alloc);
    const Array<f64> kh = gauss1d_kernel(sig_h, scratch.allocator());
    const Array<f64> kw = gauss1d_kernel(sig_w, scratch.allocator());
    const Array<f64> kp = gauss1d_kernel(sig_p, scratch.allocator());
    const i32 hh = as<i32>(kh.size()) / 2;
    const i32 hw = as<i32>(kw.size()) / 2;
    const i32 hp = as<i32>(kp.size()) / 2;

    const f64* vol_col_major = vol.data();
    f64* out_col_major = out.data();
    const i32 h = as<i32>(height);
    const i32 w = as<i32>(width);
    const i32 p_cnt = as<i32>(pages);
    const usize plane = height * width;

    Array<f64> tmp1(total, 0.0, scratch.allocator());
    Array<f64> tmp2(total, 0.0, scratch.allocator());

    for (i32 p = 0; p < p_cnt; ++p) {
        for (i32 c = 0; c < w; ++c) {
            for (i32 r = 0; r < h; ++r) {
                f64 acc = 0.0;
                for (i32 k = -hh; k <= hh; ++k) {
                    const i32 rs = fold_index(r + k, h, PadMode::Replicate);
                    acc += kh[as<usize>(k + hh)] *
                           vol_col_major[as<usize>(p) * plane + as<usize>(c) * height +
                                         as<usize>(rs)];
                }
                tmp1[as<usize>(p) * plane + as<usize>(c) * height + as<usize>(r)] = acc;
            }
        }
    }
    for (i32 p = 0; p < p_cnt; ++p) {
        for (i32 r = 0; r < h; ++r) {
            for (i32 c = 0; c < w; ++c) {
                f64 acc = 0.0;
                for (i32 k = -hw; k <= hw; ++k) {
                    const i32 cs = fold_index(c + k, w, PadMode::Replicate);
                    acc += kw[as<usize>(k + hw)] *
                           tmp1[as<usize>(p) * plane + as<usize>(cs) * height + as<usize>(r)];
                }
                tmp2[as<usize>(p) * plane + as<usize>(c) * height + as<usize>(r)] = acc;
            }
        }
    }
    for (i32 p = 0; p < p_cnt; ++p) {
        for (i32 c = 0; c < w; ++c) {
            for (i32 r = 0; r < h; ++r) {
                f64 acc = 0.0;
                for (i32 k = -hp; k <= hp; ++k) {
                    const i32 ps = fold_index(p + k, p_cnt, PadMode::Replicate);
                    acc += kp[as<usize>(k + hp)] *
                           tmp2[as<usize>(ps) * plane + as<usize>(c) * height + as<usize>(r)];
                }
                out_col_major[as<usize>(p) * plane + as<usize>(c) * height + as<usize>(r)] = acc;
            }
        }
    }
    return Error::ok();
}

Error medfilt3_ex(VolRef<f64> vol, i32 m, i32 n, i32 p, PadMode pad_mode, f64 pad_value,
                  MutVolRef<f64> out, Allocator* alloc) {
    if (m <= 0) m = 3;
    if (n <= 0) n = 3;
    if (p <= 0) p = 3;
    const usize height = vol.extent(0);
    const usize width = vol.extent(1);
    const usize pages = vol.extent(2);
    if (vol.empty() || (m & 1) == 0 || (n & 1) == 0 || (p & 1) == 0 || out.extent(0) != height ||
        out.extent(1) != width || out.extent(2) != pages) {
        return Error{ErrorCode::InvalidArgument, 0};
    }
    const usize plane = height * width;
    const usize total = plane * pages;

    const i32 h = as<i32>(height);
    const i32 w = as<i32>(width);
    const i32 d = as<i32>(pages);
    const i32 hm = m / 2;
    const i32 hn = n / 2;
    const i32 hp = p / 2;
    const usize nbhd = as<usize>(m) * as<usize>(n) * as<usize>(p);

    ArenaTemp scratch = get_scratch(alloc);
    Array<f64> src_copy(scratch.allocator());
    const f64* src = vol.data();
    f64* out_col_major = out.data();
    if (out_col_major == src) {
        src_copy.resize(total);
        for (usize i = 0; i < total; ++i) src_copy[i] = src[i];
        src = src_copy.data();
    }
    Array<f64> window(nbhd, 0.0, scratch.allocator());

    for (i32 pi = 0; pi < d; ++pi) {
        for (i32 ci = 0; ci < w; ++ci) {
            for (i32 ri = 0; ri < h; ++ri) {
                usize idx = 0;
                for (i32 kp = -hp; kp <= hp; ++kp) {
                    const i32 p_raw = pi + kp;
                    const bool p_oob = (p_raw < 0 || p_raw >= d);
                    const i32 ps = p_oob ? fold_index(p_raw, d, pad_mode) : p_raw;
                    for (i32 kc = -hn; kc <= hn; ++kc) {
                        const i32 c_raw = ci + kc;
                        const bool c_oob = (c_raw < 0 || c_raw >= w);
                        const i32 cs = c_oob ? fold_index(c_raw, w, pad_mode) : c_raw;
                        for (i32 kr = -hm; kr <= hm; ++kr) {
                            const i32 r_raw = ri + kr;
                            if (pad_mode == PadMode::Constant &&
                                (p_oob || c_oob || r_raw < 0 || r_raw >= h)) {
                                window[idx++] = pad_value;
                            } else {
                                const i32 rs = (r_raw < 0 || r_raw >= h)
                                                   ? fold_index(r_raw, h, pad_mode)
                                                   : r_raw;
                                window[idx++] = src[as<usize>(ps) * plane + as<usize>(cs) * height +
                                                    as<usize>(rs)];
                            }
                        }
                    }
                }
                out_col_major[as<usize>(pi) * plane + as<usize>(ci) * height + as<usize>(ri)] =
                    median_of_buffer(window.data(), idx);
            }
        }
    }
    return Error::ok();
}

Error medfilt3(VolRef<f64> vol, i32 m, i32 n, i32 p, MutVolRef<f64> out, Allocator* alloc) {
    return medfilt3_ex(vol, m, n, p, PadMode::Symmetric, 0.0, out, alloc);
}

Error convmtx2(MatRef<f64> h, usize m, usize n, MutMatRef<f64> out) noexcept {
    const usize h_rows = h.rows();
    const usize h_cols = h.cols();
    if (h.empty() || m == 0 || n == 0) {
        return Error{ErrorCode::InvalidArgument, 0};
    }
    const usize out_rows = m + h_rows - 1;
    const usize out_cols = n + h_cols - 1;
    const usize p_rows = out_rows * out_cols;
    const usize q_cols = m * n;
    if (out.rows() != p_rows || out.cols() != q_cols) {
        return Error{ErrorCode::InvalidArgument, 0};
    }
    const f64* h_col_major = h.data();
    f64* out_col_major = out.data();
    for (usize i = 0; i < p_rows * q_cols; ++i) {
        out_col_major[i] = 0.0;
    }

    for (usize c_in = 0; c_in < n; ++c_in) {
        for (usize r_in = 0; r_in < m; ++r_in) {
            const usize k = c_in * m + r_in;
            for (usize j = 0; j < h_cols; ++j) {
                for (usize i = 0; i < h_rows; ++i) {
                    const f64 hv = h_col_major[j * h_rows + i];
                    if (hv == 0.0) {
                        continue;
                    }
                    const usize out_r = r_in + i;
                    const usize out_c = c_in + j;
                    const usize p_idx = out_c * out_rows + out_r;
                    out_col_major[k * p_rows + p_idx] = hv;
                }
            }
        }
    }
    return Error::ok();
}

Error convmtx2_triplets(MatRef<f64> h, usize m, usize n, Array<i64>& out_rows,
                        Array<i64>& out_cols, Array<f64>& out_vals) {
    const usize h_rows = h.rows();
    const usize h_cols = h.cols();
    if (h.empty() || m == 0 || n == 0) {
        return Error{ErrorCode::InvalidArgument, 0};
    }
    const usize out_rows_n = m + h_rows - 1;
    const f64* h_cm = h.data();
    out_rows.clear();
    out_cols.clear();
    out_vals.clear();
    for (usize c_in = 0; c_in < n; ++c_in) {
        for (usize r_in = 0; r_in < m; ++r_in) {
            const i64 k = as<i64>(c_in * m + r_in);
            for (usize j = 0; j < h_cols; ++j) {
                for (usize i = 0; i < h_rows; ++i) {
                    const f64 hv = h_cm[j * h_rows + i];
                    if (hv == 0.0) continue;
                    const i64 p_idx = as<i64>((c_in + j) * out_rows_n + (r_in + i));
                    out_rows.push_back(p_idx);
                    out_cols.push_back(k);
                    out_vals.push_back(hv);
                }
            }
        }
    }
    return Error::ok();
}

Error freqz2_2d(MatRef<f64> h, MutMatRef<c64> out_h, MutArrayRef<f64> out_f1,
                MutArrayRef<f64> out_f2, Allocator* alloc) {
    const usize h_rows = h.rows();
    const usize h_cols = h.cols();
    const usize m = out_h.rows();
    const usize n = out_h.cols();
    if (out_h.empty() || out_f1.size() != m || out_f2.size() != n) {
        return Error{ErrorCode::InvalidArgument, 0};
    }
    for (usize i = 0; i < m; ++i) {
        out_f1[i] = -1.0 + 2.0 * as<f64>(i) / as<f64>(m);
    }
    for (usize j = 0; j < n; ++j) {
        out_f2[j] = -1.0 + 2.0 * as<f64>(j) / as<f64>(n);
    }
    c64* out_h_col_major = out_h.data();
    if (h.empty()) {
        for (usize i = 0; i < m * n; ++i) {
            out_h_col_major[i] = c64(0.0, 0.0);
        }
        return Error::ok();
    }

    const f64* h_col_major = h.data();
    const f64 cp = as<f64>((h_rows - 1) / 2);
    const f64 cq = as<f64>((h_cols - 1) / 2);
    ArenaTemp scratch = get_scratch(alloc);
    Array<c64> phase_p_i(m * h_rows, c64(0.0, 0.0), scratch.allocator());
    Array<c64> phase_q_j(n * h_cols, c64(0.0, 0.0), scratch.allocator());

    for (usize i = 0; i < m; ++i) {
        for (usize p = 0; p < h_rows; ++p) {
            const f64 a = kPi * out_f1[i] * (as<f64>(p) - cp);
            phase_p_i[p + i * h_rows] = c64(keel::cos(a), keel::sin(a));
        }
    }
    for (usize j = 0; j < n; ++j) {
        for (usize q = 0; q < h_cols; ++q) {
            const f64 a = kPi * out_f2[j] * (as<f64>(q) - cq);
            phase_q_j[q + j * h_cols] = c64(keel::cos(a), keel::sin(a));
        }
    }

    for (usize j = 0; j < n; ++j) {
        for (usize i = 0; i < m; ++i) {
            c64 sum(0.0, 0.0);
            for (usize q = 0; q < h_cols; ++q) {
                const c64 pq = phase_q_j[q + j * h_cols];
                for (usize p = 0; p < h_rows; ++p) {
                    sum += h_col_major[p + q * h_rows] * (phase_p_i[p + i * h_rows] * pq);
                }
            }
            out_h_col_major[i + j * m] = sum;
        }
    }
    return Error::ok();
}

Error imdiffusefilt_2d(MatRef<f64> img_mat, ArrayRef<f64> grad_thresh_per_iter, bool maximal_conn,
                       bool exponential_cond, MutMatRef<f64> out, Allocator* alloc) {
    const usize height = img_mat.rows();
    const usize width = img_mat.cols();
    const usize n = height * width;
    if (img_mat.empty() || out.rows() != height || out.cols() != width) {
        return Error{ErrorCode::InvalidArgument, 0};
    }
    for (usize i = 0; i < grad_thresh_per_iter.size(); ++i) {
        if (!(grad_thresh_per_iter[i] > 0.0) || !is_finite(grad_thresh_per_iter[i])) {
            return Error{ErrorCode::InvalidArgument, 0};
        }
    }
    const f64* img_col_major = img_mat.data();
    f64* out_col_major = out.data();
    if (grad_thresh_per_iter.empty()) {
        for (usize i = 0; i < n; ++i) {
            out_col_major[i] = img_col_major[i];
        }
        return Error::ok();
    }

    ArenaTemp scratch = get_scratch(alloc);
    Array<f64> img(ArrayRef<f64>(img_col_major, n), scratch.allocator());
    Array<f64> upd(n, 0.0, scratch.allocator());
    const usize mp = height + 2;
    const usize wp = width + 2;
    Array<f64> pad(mp * wp, 0.0, scratch.allocator());

    auto conductance = [exponential_cond](f64 diff, f64 k_val) noexcept -> f64 {
        const f64 r = diff / k_val;
        if (exponential_cond) {
            return keel::exp(-(r * r));
        }
        return 1.0 / (1.0 + r * r);
    };

    const f64 rate = maximal_conn ? (1.0 / 8.0) : (1.0 / 4.0);
    constexpr f64 kInvDiag2 = 0.5;

    for (usize it = 0; it < grad_thresh_per_iter.size(); ++it) {
        const f64 k_val = grad_thresh_per_iter[it];

        for (usize c = 0; c < width; ++c) {
            for (usize r = 0; r < height; ++r) {
                pad[(c + 1) * mp + (r + 1)] = img[c * height + r];
            }
            pad[(c + 1) * mp + 0] = img[c * height + 0];
            pad[(c + 1) * mp + mp - 1] = img[c * height + height - 1];
        }
        for (usize r = 0; r < mp; ++r) {
            pad[0 * mp + r] = pad[1 * mp + r];
            pad[(wp - 1) * mp + r] = pad[width * mp + r];
        }

        auto p_at = [&](usize r, usize c) noexcept -> f64 { return pad[c * mp + r]; };

        for (usize c = 0; c < width; ++c) {
            for (usize r = 0; r < height; ++r) {
                const f64 ci = img[c * height + r];
                const f64 dn = p_at(r, c + 1) - ci;
                const f64 ds = p_at(r + 2, c + 1) - ci;
                const f64 de = p_at(r + 1, c + 2) - ci;
                const f64 dw = p_at(r + 1, c) - ci;
                f64 delta = conductance(dn, k_val) * dn + conductance(ds, k_val) * ds +
                            conductance(de, k_val) * de + conductance(dw, k_val) * dw;
                if (maximal_conn) {
                    const f64 dnw = p_at(r, c) - ci;
                    const f64 dne = p_at(r, c + 2) - ci;
                    const f64 dsw = p_at(r + 2, c) - ci;
                    const f64 dse = p_at(r + 2, c + 2) - ci;
                    delta += kInvDiag2 * (conductance(dnw, k_val) * dnw +
                                          conductance(dne, k_val) * dne +
                                          conductance(dsw, k_val) * dsw +
                                          conductance(dse, k_val) * dse);
                }
                upd[c * height + r] = ci + rate * delta;
            }
        }
        swap(img, upd);
    }

    for (usize i = 0; i < n; ++i) {
        out_col_major[i] = img[i];
    }
    return Error::ok();
}

Error imdiffusefilt_3d(VolRef<f64> vol, ArrayRef<f64> grad_thresh_per_iter, bool maximal_conn,
                       bool exponential_cond, MutVolRef<f64> out, Allocator* alloc) {
    const usize height = vol.extent(0);
    const usize width = vol.extent(1);
    const usize depth = vol.extent(2);
    const usize hw = height * width;
    const usize n = hw * depth;
    if (vol.empty() || out.extent(0) != height || out.extent(1) != width || out.extent(2) != depth) {
        return Error{ErrorCode::InvalidArgument, 0};
    }
    for (usize i = 0; i < grad_thresh_per_iter.size(); ++i) {
        if (!(grad_thresh_per_iter[i] > 0.0) || !is_finite(grad_thresh_per_iter[i])) {
            return Error{ErrorCode::InvalidArgument, 0};
        }
    }
    const f64* vol_col_major = vol.data();
    f64* out_col_major = out.data();
    if (grad_thresh_per_iter.empty()) {
        for (usize i = 0; i < n; ++i) out_col_major[i] = vol_col_major[i];
        return Error::ok();
    }

    ArenaTemp scratch = get_scratch(alloc);
    Array<f64> cur(ArrayRef<f64>(vol_col_major, n), scratch.allocator());
    Array<f64> upd(n, 0.0, scratch.allocator());
    const usize mp = height + 2u;
    const usize wp = width + 2u;
    const usize dp = depth + 2u;
    const usize mwp = mp * wp;
    Array<f64> pad(mwp * dp, 0.0, scratch.allocator());

    auto conductance = [exponential_cond](f64 diff, f64 k_val) noexcept -> f64 {
        const f64 r = diff / k_val;
        return exponential_cond ? keel::exp(-(r * r)) : (1.0 / (1.0 + r * r));
    };

    const f64 rate = maximal_conn ? (3.0 / 44.0) : (1.0 / 6.0);
    auto clamp_idx3 = [](i64 v, usize dim) noexcept -> usize {
        if (v < 0) return 0u;
        if (v >= as<i64>(dim)) return dim - 1u;
        return as<usize>(v);
    };

    for (usize it = 0; it < grad_thresh_per_iter.size(); ++it) {
        const f64 k_val = grad_thresh_per_iter[it];
        for (usize pz = 0; pz < dp; ++pz) {
            const usize sz = clamp_idx3(as<i64>(pz) - 1, depth);
            for (usize pc = 0; pc < wp; ++pc) {
                const usize sc = clamp_idx3(as<i64>(pc) - 1, width);
                for (usize pr = 0; pr < mp; ++pr) {
                    const usize sr = clamp_idx3(as<i64>(pr) - 1, height);
                    pad[pz * mwp + pc * mp + pr] = cur[sz * hw + sc * height + sr];
                }
            }
        }

        for (usize z = 0; z < depth; ++z) {
            for (usize c = 0; c < width; ++c) {
                for (usize r = 0; r < height; ++r) {
                    const f64 ci = cur[z * hw + c * height + r];
                    f64 delta = 0.0;
                    for (i32 dz = -1; dz <= 1; ++dz) {
                        const usize zoff = as<usize>(as<i32>(z) + 1 + dz) * mwp;
                        for (i32 dc = -1; dc <= 1; ++dc) {
                            const usize coff = zoff + as<usize>(as<i32>(c) + 1 + dc) * mp;
                            for (i32 dr = -1; dr <= 1; ++dr) {
                                const i32 manhattan = keel::abs(dr) + keel::abs(dc) + keel::abs(dz);
                                if (manhattan == 0) continue;
                                if (!maximal_conn && manhattan > 1) continue;
                                const f64 w = (manhattan == 1) ? 1.0
                                            : ((manhattan == 2) ? 0.5 : (1.0 / 3.0));
                                const f64 df = pad[coff + as<usize>(as<i32>(r) + 1 + dr)] - ci;
                                delta += w * conductance(df, k_val) * df;
                            }
                        }
                    }
                    upd[z * hw + c * height + r] = ci + rate * delta;
                }
            }
        }
        swap(cur, upd);
    }

    for (usize i = 0; i < n; ++i) out_col_major[i] = cur[i];
    return Error::ok();
}

usize gabor_kernel_size(f64 wavelength, f64 sfb, f64 aspect) noexcept {
    if (!is_finite(wavelength) || !(wavelength >= 2.0) || !is_finite(sfb) || !(sfb > 0.0) ||
        !is_finite(aspect) || !(aspect > 0.0)) {
        return 0u;
    }
    const f64 ratio = (sfb > 60.0) ? 1.0 : ((keel::pow(2.0, sfb) + 1.0) / (keel::pow(2.0, sfb) - 1.0));
    const f64 sx = wavelength / kPi * keel::sqrt(keel::log(2.0) * 0.5) * ratio;
    const f64 sy = sx / aspect;
    const i32 rx = as<i32>(keel::ceil(7.0 * sx));
    const i32 ry = as<i32>(keel::ceil(7.0 * sy));
    const i32 rad = max(rx, ry);
    return as<usize>(2 * rad + 1);
}

Error gabor_spatial_kernel(f64 wavelength, f64 orientation_deg, f64 sfb, f64 aspect,
                           MutMatRef<c64> out) noexcept {
    if (!is_finite(wavelength) || !(wavelength >= 2.0) || !is_finite(orientation_deg) ||
        !is_finite(sfb) || !(sfb > 0.0) || !is_finite(aspect) || !(aspect > 0.0)) {
        return Error{ErrorCode::InvalidArgument, 0};
    }
    const f64 ratio = (sfb > 60.0) ? 1.0 : ((keel::pow(2.0, sfb) + 1.0) / (keel::pow(2.0, sfb) - 1.0));
    const f64 sx = wavelength / kPi * keel::sqrt(keel::log(2.0) * 0.5) * ratio;
    const f64 sy = sx / aspect;
    const i32 rx = as<i32>(keel::ceil(7.0 * sx));
    const i32 ry = as<i32>(keel::ceil(7.0 * sy));
    const i32 rad = max(rx, ry);
    const usize sz = as<usize>(2 * rad + 1);
    if (out.rows() != sz || out.cols() != sz) {
        return Error{ErrorCode::InvalidArgument, 0};
    }
    const f64 th = -orientation_deg * kPi / 180.0;
    const f64 ct = keel::cos(th);
    const f64 st = keel::sin(th);
    const f64 inv2sx2 = 0.5 / (sx * sx);
    const f64 inv2sy2 = 0.5 / (sy * sy);
    const f64 freq2pi = kTau / wavelength;
    c64* dst = out.data();
    for (usize c = 0; c < sz; ++c) {
        const f64 x = as<f64>(as<i32>(c) - rad);
        for (usize r = 0; r < sz; ++r) {
            const f64 y = as<f64>(as<i32>(r) - rad);
            const f64 xp = x * ct + y * st;
            const f64 yp = -x * st + y * ct;
            const f64 env = keel::exp(-(xp * xp * inv2sx2 + yp * yp * inv2sy2));
            const f64 phase = freq2pi * xp;
            dst[c * sz + r] = c64(env * keel::cos(phase), env * keel::sin(phase));
        }
    }
    return Error::ok();
}

Error imgaborfilt_2d(MatRef<f64> img, f64 wavelength, f64 orientation_deg, f64 sfb, f64 aspect,
                     MutMatRef<f64> out_mag, MutMatRef<f64> out_phase, Allocator* alloc) {
    const usize height = img.rows();
    const usize width = img.cols();
    if (img.empty() || !is_finite(wavelength) || !(wavelength >= 2.0) ||
        !is_finite(orientation_deg) || !is_finite(sfb) || !(sfb > 0.0) || !is_finite(aspect) ||
        !(aspect > 0.0) || out_mag.rows() != height || out_mag.cols() != width ||
        out_phase.rows() != height || out_phase.cols() != width) {
        return Error{ErrorCode::InvalidArgument, 0};
    }

    const f64 ratio = (sfb > 60.0) ? 1.0 : ((keel::pow(2.0, sfb) + 1.0) / (keel::pow(2.0, sfb) - 1.0));
    const f64 sigma_x = wavelength / kPi * keel::sqrt(keel::log(2.0) * 0.5) * ratio;
    const f64 sigma_y = sigma_x / aspect;
    if (!is_finite(sigma_x) || !is_finite(sigma_y) || sigma_x > 1e5 || sigma_y > 1e5) {
        return Error{ErrorCode::InvalidArgument, 0};
    }
    const i32 rx = as<i32>(keel::ceil(7.0 * sigma_x));
    const i32 ry = as<i32>(keel::ceil(7.0 * sigma_y));
    const i32 r = max(rx, ry);
    const usize ru = as<usize>(r);
    const usize mp = height + 2 * ru;
    const usize np = width + 2 * ru;
    const usize np_pix = mp * np;

    ArenaTemp scratch = get_scratch(alloc);
    Array<f64> apad(np_pix, 0.0, scratch.allocator());
    KEEL_TRY(padarray(img, r, r, r, r, PadMode::Replicate, 0.0,
                      MutMatRef<f64>(apad.as_mut_ref(), mp, np)));

    Array<c64> buf0(np_pix, c64(0.0, 0.0), scratch.allocator());
    Array<c64> buf1(np_pix, c64(0.0, 0.0), scratch.allocator());
    for (usize i = 0; i < np_pix; ++i) {
        buf0[i] = c64(apad[i], 0.0);
    }

    const usize dims[2] = {mp, np};
    KEEL_TRY_ASSIGN(const fft::FftBatchLayout lay0,
                    fft::FftBatchLayout::from_col_major(ArrayRef<usize>(dims, 2), 0));
    KEEL_TRY_ASSIGN(const fft::FftBatchLayout lay1,
                    fft::FftBatchLayout::from_col_major(ArrayRef<usize>(dims, 2), 1));
    KEEL_TRY(fft::fft_batch(buf0.as_ref(), lay0, buf1.as_mut_ref(), scratch.allocator()));
    KEEL_TRY(fft::fft_batch(buf1.as_ref(), lay1, buf0.as_mut_ref(), scratch.allocator()));

    auto build_freq = [&](usize nlen, Array<f64>& out_f) {
        out_f.resize(nlen);
        if (nlen == 1) {
            out_f[0] = 0.0;
            return;
        }
        const f64 nl = as<f64>(nlen);
        const f64 lo = ((nlen & 1) != 0) ? (-0.5 + 1.0 / (2.0 * nl)) : -0.5;
        const f64 hi = ((nlen & 1) != 0) ? (0.5 - 1.0 / (2.0 * nl)) : (0.5 - 1.0 / nl);
        const f64 step = (hi - lo) / as<f64>(nlen - 1);
        for (usize i = 0; i < nlen; ++i) {
            out_f[i] = lo + step * as<f64>(i);
        }
    };
    Array<f64> u(scratch.allocator());
    Array<f64> v(scratch.allocator());
    build_freq(np, u);
    build_freq(mp, v);

    const f64 theta_rad = orientation_deg * kPi / 180.0;
    const f64 cos_t = keel::cos(theta_rad);
    const f64 sin_t = keel::sin(theta_rad);
    const f64 sigma_u = 1.0 / (2.0 * kPi * sigma_x);
    const f64 sigma_v = 1.0 / (2.0 * kPi * sigma_y);
    const f64 freq = 1.0 / wavelength;
    const f64 a_const = 2.0 * kPi * sigma_x * sigma_y;

    Array<f64> h_mask(np_pix, 0.0, scratch.allocator());
    for (usize c = 0; c < np; ++c) {
        const f64 uc = u[c];
        for (usize r2 = 0; r2 < mp; ++r2) {
            const f64 vc = v[r2];
            const f64 upr = uc * cos_t - vc * sin_t;
            const f64 vpr = uc * sin_t + vc * cos_t;
            const f64 e = -0.5 * ((upr - freq) * (upr - freq) / (sigma_u * sigma_u) +
                                  vpr * vpr / (sigma_v * sigma_v));
            h_mask[c * mp + r2] = a_const * keel::exp(e);
        }
    }

    const usize ar = mp - (mp / 2);
    const usize ac = np - (np / 2);
    for (usize c = 0; c < np; ++c) {
        const usize cs = (c + ac) % np;
        for (usize r2 = 0; r2 < mp; ++r2) {
            const usize rs = (r2 + ar) % mp;
            const f64 hs = h_mask[cs * mp + rs];
            const usize idx = c * mp + r2;
            buf0[idx] = c64(buf0[idx].real() * hs, buf0[idx].imag() * hs);
        }
    }

    KEEL_TRY(fft::ifft_batch(buf0.as_ref(), lay0, buf1.as_mut_ref(), scratch.allocator()));
    KEEL_TRY(fft::ifft_batch(buf1.as_ref(), lay1, buf0.as_mut_ref(), scratch.allocator()));

    f64* out_mag_col_major = out_mag.data();
    f64* out_phase_col_major = out_phase.data();
    for (usize c = 0; c < width; ++c) {
        for (usize rr = 0; rr < height; ++rr) {
            const c64 z = buf0[(c + ru) * mp + (rr + ru)];
            const usize dst = c * height + rr;
            out_mag_col_major[dst] = keel::hypot(z.real(), z.imag());
            if (out_phase_col_major != nullptr) {
                out_phase_col_major[dst] = keel::atan2(z.imag(), z.real());
            }
        }
    }
    return Error::ok();
}

Error imgaborfilt_bank_2d(MatRef<f64> img, ArrayRef<f64> wavelengths, ArrayRef<f64> orientations,
                          ArrayRef<f64> sfbs, ArrayRef<f64> aspects, MutVolRef<f64> out_mag,
                          MutVolRef<f64> out_phase, Allocator* alloc) {
    const usize height = img.rows();
    const usize width = img.cols();
    const usize k_cnt = wavelengths.size();
    if (img.empty() || k_cnt == 0u || orientations.size() != k_cnt || sfbs.size() != k_cnt ||
        aspects.size() != k_cnt || out_mag.extent(0) != height || out_mag.extent(1) != width ||
        out_mag.extent(2) != k_cnt) {
        return Error{ErrorCode::InvalidArgument, 0};
    }
    const bool want_phase = (out_phase.extent(0) == height && out_phase.extent(1) == width &&
                             out_phase.extent(2) == k_cnt);
    const usize hw = height * width;
    ArenaTemp scratch = get_scratch(alloc);
    Array<f64> dummy_phase(want_phase ? 0u : hw, 0.0, scratch.allocator());
    for (usize k = 0; k < k_cnt; ++k) {
        f64* mag_ptr = out_mag.data() + k * hw;
        f64* phs_ptr = want_phase ? (out_phase.data() + k * hw) : dummy_phase.data();
        KEEL_TRY(imgaborfilt_2d(
            img, wavelengths[k], orientations[k], sfbs[k], aspects[k],
            MutMatRef<f64>(MutArrayRef<f64>(mag_ptr, hw), height, width),
            MutMatRef<f64>(MutArrayRef<f64>(phs_ptr, hw), height, width),
            scratch.allocator()));
    }
    return Error::ok();
}

f64 immerkaer_dos_2d(MatRef<f64> img) noexcept {
    const usize height = img.rows();
    const usize width = img.cols();
    if (height < 3 || width < 3 || img.empty()) {
        return 1.0;
    }
    const f64* img_col_major = img.data();
    static constexpr f32 kLap[3][3] = {
        {1.0f, -2.0f, 1.0f}, {-2.0f, 4.0f, -2.0f}, {1.0f, -2.0f, 1.0f}};
    const usize mp = height + 2;
    const usize wp = width + 2;
    f32 sum_abs = 0.0f;
    for (usize oc = 0; oc < wp; ++oc) {
        for (usize orr = 0; orr < mp; ++orr) {
            f32 s = 0.0f;
            for (i32 i = 0; i < 3; ++i) {
                const i64 ir = as<i64>(orr) - as<i64>(i);
                if (ir < 0 || as<usize>(ir) >= height) {
                    continue;
                }
                for (i32 j = 0; j < 3; ++j) {
                    const i64 ic = as<i64>(oc) - as<i64>(j);
                    if (ic < 0 || as<usize>(ic) >= width) {
                        continue;
                    }
                    s += kLap[i][j] *
                         as<f32>(img_col_major[as<usize>(ic) * height + as<usize>(ir)]);
                }
            }
            sum_abs += keel::abs(s);
        }
    }
    const f32 dos =
        sum_abs * sqrt(as<f32>(kPi) * 0.5f) / (6.0f * as<f32>(width - 2) * as<f32>(height - 2));
    return (dos == 0.0f) ? as<f64>(Limits<f32>::kEpsilon) : as<f64>(dos);
}

Result<f64> imnlmfilt_2d(MatRef<f64> img, f64 dos, i32 swsize, i32 cwsize, MutMatRef<f64> out,
                         Allocator* alloc) {
    const usize height = img.rows();
    const usize width = img.cols();
    if (height < 21 || width < 21 || swsize < 1 || (swsize & 1) == 0 || cwsize < 1 ||
        (cwsize & 1) == 0 || cwsize > swsize || as<usize>(swsize) > min(height, width) ||
        is_nan(dos) || (dos >= 0.0 && (!is_finite(dos) || !(dos > 0.0))) ||
        out.rows() != height || out.cols() != width) {
        return ErrorCode::InvalidArgument;
    }

    const f64 h_val = (dos < 0.0) ? immerkaer_dos_2d(img) : dos;
    const f64* img_col_major = img.data();
    f64* out_col_major = out.data();

    const i32 sh = (swsize - 1) / 2;
    const i32 ch = (cwsize - 1) / 2;
    const i32 pad = sh + ch;
    const usize mp = height + as<usize>(2 * pad);
    const usize wp = width + as<usize>(2 * pad);

    ArenaTemp scratch = get_scratch(alloc);
    Array<f64> padded(mp * wp, 0.0, scratch.allocator());
    KEEL_TRY(padarray(img, pad, pad, pad, pad, PadMode::Replicate, 0.0,
                      MutMatRef<f64>(padded.as_mut_ref(), mp, wp)));

    const f64 inv_h2 = 1.0 / (h_val * h_val);
    const f64 inv_cwsq = 1.0 / as<f64>(cwsize * cwsize);
    const usize pad_u = as<usize>(pad);

    for (usize c = 0; c < width; ++c) {
        for (usize r = 0; r < height; ++r) {
            const usize pr = r + pad_u;
            const usize pc = c + pad_u;
            const f64 ic = img_col_major[c * height + r];
            f64 sum_w = 0.0;
            f64 sum_w_delta = 0.0;

            for (i32 dc = -sh; dc <= sh; ++dc) {
                for (i32 dr = -sh; dr <= sh; ++dr) {
                    const usize qr = as<usize>(as<i64>(pr) + as<i64>(dr));
                    const usize qc = as<usize>(as<i64>(pc) + as<i64>(dc));
                    f64 d2 = 0.0;
                    if (dr != 0 || dc != 0) {
                        for (i32 ac = -ch; ac <= ch; ++ac) {
                            const usize p_col = as<usize>(as<i64>(pc) + as<i64>(ac)) * mp;
                            const usize q_col = as<usize>(as<i64>(qc) + as<i64>(ac)) * mp;
                            for (i32 ar = -ch; ar <= ch; ++ar) {
                                const f64 a = padded[p_col + as<usize>(as<i64>(pr) + as<i64>(ar))];
                                const f64 b = padded[q_col + as<usize>(as<i64>(qr) + as<i64>(ar))];
                                const f64 diff = a - b;
                                d2 += diff * diff;
                            }
                        }
                        d2 *= inv_cwsq;
                    }
                    const f64 wt = (dr == 0 && dc == 0) ? 1.0 : keel::exp(-d2 * inv_h2);
                    sum_w += wt;
                    sum_w_delta += wt * (padded[qc * mp + qr] - ic);
                }
            }
            out_col_major[c * height + r] = (sum_w > 0.0) ? (ic + sum_w_delta / sum_w) : ic;
        }
    }
    return h_val;
}

} // namespace stem::image
