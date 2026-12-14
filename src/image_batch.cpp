#include "stem/image.h"

#include "keel/algo.h"
#include "keel/math.h"

namespace stem::image {

namespace {

template <typename T>
void raw_to_planar_impl(ArrayRef<T> cfa, usize m, usize n, MutArrayRef<T> out) noexcept {
    const usize mp = m / 2u;
    const usize np = n / 2u;
    const usize plane = mp * np;
    if (mp == 0u || np == 0u || cfa.size() < m * n || out.size() < 4u * plane) return;
    const T* src = cfa.data();
    T* dst = out.data();
    for (usize cp = 0u; cp < np; ++cp) {
        const usize c2 = 2u * cp;
        const usize col0 = c2 * m;
        const usize col1 = (c2 + 1u) * m;
        const usize col_out = cp * mp;
        for (usize rp = 0u; rp < mp; ++rp) {
            const usize r2 = 2u * rp;
            const usize base = col_out + rp;
            dst[base] = src[col0 + r2];
            dst[base + plane] = src[col1 + r2];
            dst[base + 2u * plane] = src[col0 + r2 + 1u];
            dst[base + 3u * plane] = src[col1 + r2 + 1u];
        }
    }
}

template <typename T>
void planar_to_raw_impl(ArrayRef<T> planar, usize mp, usize np, MutArrayRef<T> out) noexcept {
    const usize m = 2u * mp;
    const usize n = 2u * np;
    const usize plane = mp * np;
    if (mp == 0u || np == 0u || planar.size() < 4u * plane || out.size() < m * n) return;
    const T* src = planar.data();
    T* dst = out.data();
    for (usize cp = 0u; cp < np; ++cp) {
        const usize c2 = 2u * cp;
        const usize col0 = c2 * m;
        const usize col1 = (c2 + 1u) * m;
        const usize col_in = cp * mp;
        for (usize rp = 0u; rp < mp; ++rp) {
            const usize r2 = 2u * rp;
            const usize base = col_in + rp;
            dst[col0 + r2] = src[base];
            dst[col1 + r2] = src[base + plane];
            dst[col0 + r2 + 1u] = src[base + 2u * plane];
            dst[col1 + r2 + 1u] = src[base + 3u * plane];
        }
    }
}

} // namespace

void raw_to_planar(ArrayRef<u8> cfa, usize m, usize n, MutArrayRef<u8> out) noexcept {
    raw_to_planar_impl(cfa, m, n, out);
}
void raw_to_planar(ArrayRef<u16> cfa, usize m, usize n, MutArrayRef<u16> out) noexcept {
    raw_to_planar_impl(cfa, m, n, out);
}
void raw_to_planar(ArrayRef<u32> cfa, usize m, usize n, MutArrayRef<u32> out) noexcept {
    raw_to_planar_impl(cfa, m, n, out);
}
void raw_to_planar(ArrayRef<u64> cfa, usize m, usize n, MutArrayRef<u64> out) noexcept {
    raw_to_planar_impl(cfa, m, n, out);
}

void planar_to_raw(ArrayRef<u8> planar, usize mp, usize np, MutArrayRef<u8> out) noexcept {
    planar_to_raw_impl(planar, mp, np, out);
}
void planar_to_raw(ArrayRef<u16> planar, usize mp, usize np, MutArrayRef<u16> out) noexcept {
    planar_to_raw_impl(planar, mp, np, out);
}
void planar_to_raw(ArrayRef<u32> planar, usize mp, usize np, MutArrayRef<u32> out) noexcept {
    planar_to_raw_impl(planar, mp, np, out);
}
void planar_to_raw(ArrayRef<u64> planar, usize mp, usize np, MutArrayRef<u64> out) noexcept {
    planar_to_raw_impl(planar, mp, np, out);
}

void imarith_binary(ArithOp op, ArrayRef<f64> x, ArrayRef<f64> y, MutArrayRef<f64> out) noexcept {
    const usize n = out.size();
    if (n == 0u || x.empty() || y.empty()) return;
    const bool x_scalar = (x.size() == 1u);
    const bool y_scalar = (y.size() == 1u);
    const f64* xp = x.data();
    const f64* yp = y.data();
    f64* op_ptr = out.data();
    for (usize i = 0u; i < n; ++i) {
        const f64 a = xp[x_scalar ? 0u : i];
        const f64 b = yp[y_scalar ? 0u : i];
        switch (op) {
            case ArithOp::Add: op_ptr[i] = a + b; break;
            case ArithOp::Subtract: op_ptr[i] = a - b; break;
            case ArithOp::Multiply: op_ptr[i] = a * b; break;
            case ArithOp::Divide:
                if (b == 0.0) {
                    if (a > 0.0) op_ptr[i] = Limits<f64>::infinity();
                    else if (a < 0.0) op_ptr[i] = -Limits<f64>::infinity();
                    else op_ptr[i] = Limits<f64>::quiet_nan();
                } else {
                    op_ptr[i] = a / b;
                }
                break;
            case ArithOp::AbsDiff: op_ptr[i] = keel::abs(a - b); break;
        }
    }
}

void imarith_complement(ArrayRef<f64> x, f64 cmax, MutArrayRef<f64> out) noexcept {
    const usize n = (x.size() < out.size()) ? x.size() : out.size();
    for (usize i = 0u; i < n; ++i) out[i] = cmax - x[i];
}

void saturate_logical_u8(ArrayRef<f64> in, MutArrayRef<u8> out) noexcept {
    const usize n = (in.size() < out.size()) ? in.size() : out.size();
    for (usize i = 0u; i < n; ++i) {
        const f64 v = in[i];
        out[i] = (!keel::is_nan(v) && keel::round_saturate<u8>(v) != 0u) ? u8{1} : u8{0};
    }
}

void lincomb_accumulate(ArrayRef<f64> img, f64 coef, MutArrayRef<f64> acc) noexcept {
    const usize n = (img.size() < acc.size()) ? img.size() : acc.size();
    for (usize i = 0u; i < n; ++i) acc[i] += coef * img[i];
}

void add_scalar(MutArrayRef<f64> arr, f64 bias) noexcept {
    const usize n = arr.size();
    for (usize i = 0u; i < n; ++i) arr[i] += bias;
}

void imapplymatrix_real(MatRef<f64> m, ArrayRef<f64> x_planar, usize plane,
                        MutArrayRef<f64> out_planar) noexcept {
    const usize mrows = m.rows();
    const usize mcols = m.cols();
    if (mrows == 0u || plane == 0u) return;
    for (usize r = 0u; r < mrows; ++r) {
        for (usize i = 0u; i < plane; ++i) {
            f64 acc = 0.0;
            for (usize c = 0u; c < mcols; ++c) {
                acc += m.data()[c * mrows + r] * x_planar[c * plane + i];
            }
            out_planar[r * plane + i] = acc;
        }
    }
}

void imapplymatrix_complex(MatRef<c64> m, ArrayRef<c64> x_planar, usize plane,
                           MutArrayRef<c64> out_planar) noexcept {
    const usize mrows = m.rows();
    const usize mcols = m.cols();
    if (mrows == 0u || plane == 0u) return;
    for (usize r = 0u; r < mrows; ++r) {
        for (usize i = 0u; i < plane; ++i) {
            c64 acc(0.0, 0.0);
            for (usize c = 0u; c < mcols; ++c) {
                acc += m.data()[c * mrows + r] * x_planar[c * plane + i];
            }
            out_planar[r * plane + i] = acc;
        }
    }
}

void imapplymatrix_add_bias(MutArrayRef<f64> out_planar, usize mrows, usize plane,
                            ArrayRef<f64> bias) noexcept {
    if (mrows == 0u || plane == 0u || bias.empty() || out_planar.size() < mrows * plane) return;
    const bool scalar = (bias.size() == 1u);
    for (usize r = 0u; r < mrows; ++r) {
        const f64 b = scalar ? bias[0] : bias[r];
        const usize off = r * plane;
        for (usize i = 0u; i < plane; ++i) out_planar[off + i] += b;
    }
}

void imapplymatrix_add_bias_complex(MutArrayRef<c64> out_planar, usize mrows, usize plane,
                                    ArrayRef<c64> bias) noexcept {
    if (mrows == 0u || plane == 0u || bias.empty() || out_planar.size() < mrows * plane) return;
    const bool scalar = (bias.size() == 1u);
    for (usize r = 0u; r < mrows; ++r) {
        const c64 b = scalar ? bias[0] : bias[r];
        const usize off = r * plane;
        for (usize i = 0u; i < plane; ++i) out_planar[off + i] += b;
    }
}

void to_unit_f32(ArrayRef<f64> in, f64 scale, f64 offset, bool clamp_01,
                 MutArrayRef<f32> out) noexcept {
    const usize n = (in.size() < out.size()) ? in.size() : out.size();
    for (usize i = 0u; i < n; ++i) {
        f32 v = as<f32>((in[i] + offset) * scale);
        if (clamp_01) {
            if (v < 0.0f) v = 0.0f;
            if (v > 1.0f) v = 1.0f;
        }
        out[i] = v;
    }
}

void clamp01(ArrayRef<f32> in, MutArrayRef<f32> out) noexcept {
    const usize n = (in.size() < out.size()) ? in.size() : out.size();
    for (usize i = 0u; i < n; ++i) {
        f32 v = in[i];
        if (v < 0.0f) v = 0.0f;
        if (v > 1.0f) v = 1.0f;
        out[i] = v;
    }
}

void clamp01_to_f64(ArrayRef<f32> in, MutArrayRef<f64> out) noexcept {
    const usize n = (in.size() < out.size()) ? in.size() : out.size();
    for (usize i = 0u; i < n; ++i) {
        f64 v = as<f64>(in[i]);
        if (v < 0.0) v = 0.0;
        if (v > 1.0) v = 1.0;
        out[i] = v;
    }
}

void scale_clamp_f64(ArrayRef<f64> in, f64 scale, f64 bias, f64 lo, f64 hi,
                     MutArrayRef<f64> out) noexcept {
    const usize n = (in.size() < out.size()) ? in.size() : out.size();
    for (usize i = 0u; i < n; ++i) {
        f64 v = in[i] * scale + bias;
        if (v < lo) v = lo;
        if (v > hi) v = hi;
        out[i] = v;
    }
}

void scale_clamp_f32_to_f64(ArrayRef<f32> in, f64 scale, f64 bias, f64 lo, f64 hi,
                            MutArrayRef<f64> out) noexcept {
    const usize n = (in.size() < out.size()) ? in.size() : out.size();
    for (usize i = 0u; i < n; ++i) {
        f64 v = as<f64>(in[i]) * scale + bias;
        if (v < lo) v = lo;
        if (v > hi) v = hi;
        out[i] = v;
    }
}

bool validate_positive_integers(ArrayRef<f64> v) noexcept {
    for (f64 x : v) {
        if (!keel::is_finite(x) || x <= 0.0 || keel::floor(x) != x) return false;
    }
    return true;
}

i32 validate_scale_weights(ArrayRef<f64> sw, i32 num_scales) noexcept {
    if (sw.empty()) return 0;
    if (as<i32>(sw.size()) != num_scales) return 1;
    f64 sum = 0.0;
    for (f64 v : sw) {
        if (v < 0.0) return 2;
        sum += v;
    }
    if (sum <= 0.0) return 3;
    return 0;
}

bool multissim_dims_ok(usize h, usize w, usize d, i32 num_scales, bool is_3d) noexcept {
    for (i32 i = 1; i < num_scales; ++i) {
        if (h <= 1u || w <= 1u || (is_3d && d <= 1u)) return false;
        h = (h + 1u) / 2u;
        w = (w + 1u) / 2u;
        if (is_3d) d = (d + 1u) / 2u;
    }
    return true;
}

i32 validate_ftrans2_inputs(ArrayRef<f64> b, ArrayRef<f64> t) noexcept {
    const usize l = b.size();
    bool all_zero = true;
    for (usize i = 0u; i < l; ++i) {
        if (b[i] != 0.0) {
            all_zero = false;
            break;
        }
    }
    if (all_zero) return 1;

    const f64 sqrt_eps = keel::sqrt(Limits<f64>::kEpsilon);
    for (usize i = 0u; i < l; ++i) {
        if (keel::abs(b[i] - b[l - 1u - i]) > sqrt_eps) return 2;
    }

    if (!t.empty()) {
        bool t_zero = true;
        for (f64 x : t) {
            if (x != 0.0) {
                t_zero = false;
                break;
            }
        }
        if (t_zero) return 3;
    }
    return 0;
}

namespace {

template <typename T>
void crop_4d_impl(ArrayRef<T> src, usize H, usize W, usize D, usize T_dim,
                  usize y0, usize x0, usize z0, usize outH, usize outW, usize outD,
                  MutArrayRef<T> dst) noexcept {
    const usize plane_in = H * W;
    const usize vol_in = plane_in * D;
    const usize plane_out = outH * outW;
    const usize vol_out = plane_out * outD;
    for (usize tt = 0u; tt < T_dim; ++tt) {
        const usize t_in = tt * vol_in;
        const usize t_out = tt * vol_out;
        for (usize p = 0u; p < outD; ++p) {
            const usize p_in = t_in + (z0 + p) * plane_in;
            const usize p_out = t_out + p * plane_out;
            for (usize c = 0u; c < outW; ++c) {
                const T* sp = src.data() + p_in + (x0 + c) * H + y0;
                T* dp = dst.data() + p_out + c * outH;
                keel::copy_n(sp, outH, dp);
            }
        }
    }
}

} // namespace

usize count_nonzero_u8(ArrayRef<u8> mask) noexcept {
    usize cnt = 0u;
    for (u8 v : mask) {
        if (v != 0u) ++cnt;
    }
    return cnt;
}

void transpose_row_to_col_u8(ArrayRef<u8> src_rowmajor, usize H, usize W,
                             MutArrayRef<u8> dst_colmajor) noexcept {
    if (src_rowmajor.size() < H * W || dst_colmajor.size() < H * W) return;
    const u8* src = src_rowmajor.data();
    u8* dst = dst_colmajor.data();
    for (usize r = 0u; r < H; ++r) {
        const usize row_off = r * W;
        for (usize c = 0u; c < W; ++c) {
            dst[c * H + r] = src[row_off + c];
        }
    }
}

void cc_append_linear_indices_1based(ArrayRef<f64> idx1, i32 H,
                                     Array<i32>& pixel_rows,
                                     Array<i32>& pixel_cols,
                                     Array<usize>& comp_offsets) {
    for (f64 v : idx1) {
        const usize u = as<usize>(v);
        if (u == 0u) {
            pixel_rows.push_back(0);
            pixel_cols.push_back(0);
            continue;
        }
        const i32 idx0 = as<i32>(u - 1u);
        const i32 col = idx0 / H;
        const i32 row = idx0 - col * H;
        pixel_rows.push_back(row);
        pixel_cols.push_back(col);
    }
    comp_offsets.push_back(pixel_rows.size());
}

usize filter_component_mask(ArrayRef<f64> vals, f64 p_min, f64 p_max,
                            usize keep_n, bool keep_largest,
                            MutArrayRef<u8> keep_out,
                            Allocator* alloc) {
    const usize K = vals.size();
    if (K == 0u || keep_out.size() < K) return 0u;
    keel::fill(keep_out.data(), keep_out.data() + K, u8{0u});
    if (keep_n > 0u) {
        Array<usize> idx(K, alloc);
        for (usize i = 0u; i < K; ++i) idx[i] = i;
        if (keep_largest) {
            keel::stable_sort(idx.begin(), idx.end(),
                              [&](usize a, usize b) { return vals[a] > vals[b]; });
        } else {
            keel::stable_sort(idx.begin(), idx.end(),
                              [&](usize a, usize b) { return vals[a] < vals[b]; });
        }
        const usize p = keel::min(keep_n, K);
        const f64 cutoff = vals[idx[p - 1u]];
        for (usize i = 0u; i < K; ++i) {
            if (keep_largest ? (vals[i] >= cutoff) : (vals[i] <= cutoff)) {
                keep_out[i] = 1u;
            }
        }
    } else {
        for (usize i = 0u; i < K; ++i) {
            keep_out[i] = (vals[i] >= p_min && vals[i] <= p_max) ? 1u : 0u;
        }
    }
    return count_nonzero_u8(ArrayRef<u8>(keep_out.data(), K));
}

void paint_kept_components(ArrayRef<i32> pixel_rows, ArrayRef<i32> pixel_cols,
                           ArrayRef<usize> comp_offsets, ArrayRef<u8> keep,
                           i32 H, MutArrayRef<u8> bw_out) noexcept {
    keel::fill(bw_out.begin(), bw_out.end(), u8{0u});
    const usize K = keep.size();
    for (usize k = 0u; k < K; ++k) {
        if (keep[k] == 0u) continue;
        const usize beg = comp_offsets[k];
        const usize end = comp_offsets[k + 1u];
        for (usize i = beg; i < end; ++i) {
            const usize idx = as<usize>(pixel_cols[i] * H + pixel_rows[i]);
            if (idx < bw_out.size()) bw_out[idx] = 1u;
        }
    }
}

void gradient3_mag_az_elev(ArrayRef<f64> gx, ArrayRef<f64> gy, ArrayRef<f64> gz,
                           MutArrayRef<f64> mag, MutArrayRef<f64> az_deg,
                           MutArrayRef<f64> elev_deg) noexcept {
    const usize n = gx.size();
    const f64 d2r = 180.0 / keel::kPi;
    for (usize i = 0u; i < n; ++i) {
        const f64 x = gx[i], y = gy[i], z = gz[i];
        const f64 rxy = keel::hypot(x, y);
        mag[i] = keel::hypot(rxy, z);
        az_deg[i] = keel::atan2(-y, x) * d2r;
        elev_deg[i] = keel::atan2(z, rxy) * d2r;
    }
}

void gradient2_mag_dir(ArrayRef<f64> gx, ArrayRef<f64> gy,
                       MutArrayRef<f64> mag, MutArrayRef<f64> dir_deg) noexcept {
    const usize n = gx.size();
    const bool need_dir = !dir_deg.empty();
    const f64 d2r = 180.0 / keel::kPi;
    for (usize i = 0u; i < n; ++i) {
        const f64 x = gx[i], y = gy[i];
        mag[i] = keel::sqrt(x * x + y * y);
        if (need_dir) dir_deg[i] = keel::atan2(-y, x) * d2r;
    }
}

void unpack_boundary_points_1based(ArrayRef<BoundaryPoint> pts, bool col_first,
                                   MutArrayRef<f64> out_k_by_2) noexcept {
    const usize K = pts.size();
    if (out_k_by_2.size() < 2u * K) return;
    f64* od = out_k_by_2.data();
    for (usize i = 0u; i < K; ++i) {
        const f64 r1 = as<f64>(pts[i].row + 1);
        const f64 c1 = as<f64>(pts[i].col + 1);
        od[i] = col_first ? c1 : r1;
        od[K + i] = col_first ? r1 : c1;
    }
}

void pack_boundary_points_1based(ArrayRef<f64> peaks_p_by_2, usize n_peaks,
                                 MutArrayRef<BoundaryPoint> out) noexcept {
    if (peaks_p_by_2.size() < 2u * n_peaks || out.size() < n_peaks) return;
    for (usize k = 0u; k < n_peaks; ++k) {
        out[k].row = as<i64>(peaks_p_by_2[k]) - 1;
        out[k].col = as<i64>(peaks_p_by_2[n_peaks + k]) - 1;
    }
}

bool build_or_validate_hough_theta(ArrayRef<f64> theta_in, Array<f64>& theta_out) {
    theta_out.clear();
    if (theta_in.empty()) {
        theta_out.reserve(180u);
        for (i32 k = -90; k <= 89; ++k) theta_out.push_back(as<f64>(k));
        return true;
    }
    for (f64 v : theta_in) {
        if (v < -90.0 || v >= 90.0) return false;
    }
    theta_out.reserve(theta_in.size());
    for (f64 v : theta_in) theta_out.push_back(v);
    return true;
}

void unpack_circles_1based(ArrayRef<CircleDetection> circles,
                           MutArrayRef<f64> centers_k_by_2,
                           MutArrayRef<f64> radii,
                           MutArrayRef<f64> metric) noexcept {
    const usize K = circles.size();
    if (centers_k_by_2.size() < 2u * K || radii.size() < K || metric.size() < K) return;
    f64* cp = centers_k_by_2.data();
    f64* rp = radii.data();
    f64* mp = metric.data();
    for (usize k = 0u; k < K; ++k) {
        cp[k] = circles[k].center_x + 1.0;
        cp[K + k] = circles[k].center_y + 1.0;
        rp[k] = circles[k].radius;
        mp[k] = circles[k].metric;
    }
}

void crop_4d(ArrayRef<u8> src, usize H, usize W, usize D, usize T_dim,
             usize y0, usize x0, usize z0, usize outH, usize outW, usize outD,
             MutArrayRef<u8> dst) noexcept {
    crop_4d_impl(src, H, W, D, T_dim, y0, x0, z0, outH, outW, outD, dst);
}
void crop_4d(ArrayRef<u16> src, usize H, usize W, usize D, usize T_dim,
             usize y0, usize x0, usize z0, usize outH, usize outW, usize outD,
             MutArrayRef<u16> dst) noexcept {
    crop_4d_impl(src, H, W, D, T_dim, y0, x0, z0, outH, outW, outD, dst);
}
void crop_4d(ArrayRef<u32> src, usize H, usize W, usize D, usize T_dim,
             usize y0, usize x0, usize z0, usize outH, usize outW, usize outD,
             MutArrayRef<u32> dst) noexcept {
    crop_4d_impl(src, H, W, D, T_dim, y0, x0, z0, outH, outW, outD, dst);
}
void crop_4d(ArrayRef<u64> src, usize H, usize W, usize D, usize T_dim,
             usize y0, usize x0, usize z0, usize outH, usize outW, usize outD,
             MutArrayRef<u64> dst) noexcept {
    crop_4d_impl(src, H, W, D, T_dim, y0, x0, z0, outH, outW, outD, dst);
}
void crop_4d(ArrayRef<c64> src, usize H, usize W, usize D, usize T_dim,
             usize y0, usize x0, usize z0, usize outH, usize outW, usize outD,
             MutArrayRef<c64> dst) noexcept {
    crop_4d_impl(src, H, W, D, T_dim, y0, x0, z0, outH, outW, outD, dst);
}

void axes2pix_real(f64 n, f64 e0, f64 e1, ArrayRef<f64> coords,
                   MutArrayRef<f64> out) noexcept {
    const bool degenerate = (n == 1.0) || (e0 == e1);
    const f64 pixel_width = degenerate ? 1.0 : (e1 - e0) / (n - 1.0);
    const usize N = coords.size();
    for (usize i = 0u; i < N; ++i) {
        const f64 a = coords[i];
        out[i] = degenerate ? (a - e0 + 1.0) : ((a - e0) / pixel_width + 1.0);
    }
}

void axes2pix_complex(f64 n, c64 e0, c64 e1, ArrayRef<c64> coords,
                      MutArrayRef<c64> out) noexcept {
    const bool degenerate = (n == 1.0) || (e0 == e1);
    const c64 pixel_width = degenerate ? c64(1.0, 0.0) : (e1 - e0) / (n - 1.0);
    const usize N = coords.size();
    for (usize i = 0u; i < N; ++i) {
        const c64 a = coords[i];
        out[i] = degenerate ? (a - e0 + 1.0) : ((a - e0) / pixel_width + 1.0);
    }
}

bool all_non_nan(ArrayRef<f64> data) noexcept {
    for (f64 v : data) {
        if (keel::is_nan(v)) return false;
    }
    return true;
}

void round_to_i32(ArrayRef<f64> src, MutArrayRef<i32> dst) noexcept {
    const usize N = src.size();
    for (usize i = 0u; i < N; ++i) {
        dst[i] = as<i32>(keel::round(src[i]));
    }
}

usize label2idx_csr(ArrayRef<f64> L, Array<f64>& indices_1based,
                    Array<usize>& offsets, Allocator* alloc) {
    const usize N = L.size();
    i64 max_lab = 0;
    for (usize i = 0u; i < N; ++i) {
        const i64 v = as<i64>(keel::round(L[i]));
        if (v > max_lab) max_lab = v;
    }
    offsets.clear();
    indices_1based.clear();
    if (max_lab <= 0) {
        offsets.resize(1u, 0u);
        return 0u;
    }
    const usize K = as<usize>(max_lab);
    Array<usize> counts(K + 1u, 0u, alloc);
    for (usize i = 0u; i < N; ++i) {
        const i64 v = as<i64>(keel::round(L[i]));
        if (v > 0) ++counts[as<usize>(v)];
    }
    offsets.resize(K + 1u, 0u);
    for (usize k = 1u; k <= K; ++k) {
        offsets[k] = offsets[k - 1u] + counts[k];
    }
    const usize total_pos = offsets[K];
    indices_1based.resize(total_pos, 0.0);
    Array<usize> cur(K + 1u, 0u, alloc);
    for (usize k = 1u; k <= K; ++k) cur[k] = offsets[k - 1u];
    for (usize i = 0u; i < N; ++i) {
        const i64 v = as<i64>(keel::round(L[i]));
        if (v > 0) {
            const usize u = as<usize>(v);
            indices_1based[cur[u]++] = as<f64>(i + 1u);
        }
    }
    return K;
}

i32 parse_seed_indices_1based(ArrayRef<f64> seeds, usize max_n, Array<usize>& out) {
    out.clear();
    out.reserve(seeds.size());
    for (f64 sv : seeds) {
        if (!(sv >= 1.0) || sv != keel::floor(sv)) return 1;
        const usize idx = as<usize>(sv) - 1u;
        if (idx >= max_n) return 2;
        out.push_back(idx);
    }
    return 0;
}

void imoverlay_u8(ArrayRef<f64> img, usize H, usize W, bool is_rgb,
                  f64 scale, f64 offset, ArrayRef<u8> bw, ArrayRef<f64> color3,
                  MutArrayRef<u8> out_rgb) noexcept {
    const usize plane = H * W;
    if (color3.size() < 3u || out_rgb.size() < plane * 3u) return;
    const f64 c0 = color3[0], c1 = color3[1], c2 = color3[2];
    const bool float_color = (c0 <= 1.0 && c1 <= 1.0 && c2 <= 1.0);
    const f64 c_in[3] = {c0, c1, c2};
    u8 c_byte[3]{};
    for (usize k = 0u; k < 3u; ++k) {
        const f64 v = keel::clamp(float_color ? c_in[k] * 255.0 : c_in[k], 0.0, 255.0);
        c_byte[k] = as<u8>(keel::round_i64(v));
    }
    for (usize c = 0u; c < 3u; ++c) {
        const usize src_base = is_rgb ? c * plane : 0u;
        const usize dst_base = c * plane;
        for (usize i = 0u; i < plane; ++i) {
            if (bw[i] != 0u) {
                out_rgb[dst_base + i] = c_byte[c];
            } else {
                const f64 w = (img[src_base + i] + offset) * scale;
                out_rgb[dst_base + i] = as<u8>(keel::round_i64(keel::clamp(w, 0.0, 255.0)));
            }
        }
    }
}

void gather_rows_2col(ArrayRef<f64> mat_n_by_2, usize n_rows,
                      ArrayRef<i32> keep_indices,
                      MutArrayRef<f64> out_m_by_2) noexcept {
    const usize m = keep_indices.size();
    for (usize j = 0u; j < m; ++j) {
        const usize k = as<usize>(keep_indices[j]);
        out_m_by_2[j] = mat_n_by_2[k];
        out_m_by_2[j + m] = mat_n_by_2[k + n_rows];
    }
}

} // namespace stem::image
