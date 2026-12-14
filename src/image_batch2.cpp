#include "stem/image.h"

#include "keel/algo.h"
#include "keel/math.h"
#include "keel/memory.h"

namespace stem::image {

namespace {

template <typename Int>
void unit_f64_to_int_impl(ArrayRef<f64> src, f64 scale, f64 bias_after,
                          MutArrayRef<Int> dst) noexcept {
    constexpr f64 clamp_lo = as<f64>(Limits<Int>::kLowest);
    constexpr f64 clamp_hi = as<f64>(Limits<Int>::kMax);
    const usize n = src.size();
    for (usize i = 0u; i < n; ++i) {
        const f64 v = src[i];
        if (keel::is_nan(v)) {
            dst[i] = Int{};
            continue;
        }
        const f64 u = keel::clamp(v, 0.0, 1.0);
        const f64 t = keel::clamp(keel::trunc(u * scale + 0.5) + bias_after, clamp_lo, clamp_hi);
        dst[i] = as<Int>(as<i64>(t));
    }
}

template <typename Int>
bool gray2ind_quantize_impl(ArrayRef<f64> src, bool check_unit,
                            f64 low, f64 scale, i32 n,
                            MutArrayRef<Int> dst) noexcept {
    constexpr f64 clamp_hi = as<f64>(Limits<Int>::kMax);
    const usize N = src.size();
    const f64 k = as<f64>(n - 1) / scale;
    if (check_unit) {
        for (usize i = 0u; i < N; ++i) {
            const f64 v = src[i];
            if (v < 0.0 || v > 1.0) return false;
        }
    }
    for (usize i = 0u; i < N; ++i) {
        const f64 v = as<f64>(keel::round_i64((src[i] - low) * k));
        dst[i] = as<Int>(keel::clamp(v, 0.0, clamp_hi));
    }
    return true;
}

template <typename Int>
void ind2gray_int_impl(ArrayRef<Int> idx0, ArrayRef<f64> gray_m, f64 scale,
                       MutArrayRef<Int> dst) noexcept {
    constexpr f64 clamp_hi = as<f64>(Limits<Int>::kMax);
    const usize N = idx0.size();
    const usize M = gray_m.size();
    if (N == 0u || M == 0u) return;
    for (usize i = 0u; i < N; ++i) {
        usize k = as<usize>(idx0[i]);
        if (k >= M) k = M - 1u;
        const f64 scaled = keel::clamp(gray_m[k] * scale, 0.0, clamp_hi);
        dst[i] = as<Int>(keel::round_i64(scaled));
    }
}

usize count_le_prefix(ArrayRef<f64> sorted_thresh, f64 iv) noexcept {
    usize cnt = 0u;
    for (f64 th : sorted_thresh) {
        if (th <= iv) ++cnt;
        else break;
    }
    return cnt;
}

template <typename T>
void transpose_interleaved_to_planar_typed(const T* src, T* dst,
                                           usize H, usize W, usize C) noexcept {
    constexpr usize kTile = 32u;
    const usize plane = H * W;
    if (C == 1u) {
        T tile[kTile][kTile + 1u]{};
        for (usize r0 = 0u; r0 < H; r0 += kTile) {
            const usize nr = keel::min(kTile, H - r0);
            for (usize c0 = 0u; c0 < W; c0 += kTile) {
                const usize nc = keel::min(kTile, W - c0);
                for (usize dr = 0u; dr < nr; ++dr) {
                    const T* row = src + (r0 + dr) * W + c0;
                    for (usize dc = 0u; dc < nc; ++dc) tile[dc][dr] = row[dc];
                }
                for (usize dc = 0u; dc < nc; ++dc) {
                    keel::mem_copy(dst + (c0 + dc) * H + r0, tile[dc], nr * sizeof(T));
                }
            }
        }
        return;
    }
    if (C == 3u) {
        T tile0[kTile][kTile + 1u]{};
        T tile1[kTile][kTile + 1u]{};
        T tile2[kTile][kTile + 1u]{};
        T* dst0 = dst;
        T* dst1 = dst + plane;
        T* dst2 = dst + 2u * plane;
        for (usize r0 = 0u; r0 < H; r0 += kTile) {
            const usize nr = keel::min(kTile, H - r0);
            for (usize c0 = 0u; c0 < W; c0 += kTile) {
                const usize nc = keel::min(kTile, W - c0);
                for (usize dr = 0u; dr < nr; ++dr) {
                    const T* row = src + ((r0 + dr) * W + c0) * 3u;
                    for (usize dc = 0u; dc < nc; ++dc) {
                        tile0[dc][dr] = row[dc * 3u + 0u];
                        tile1[dc][dr] = row[dc * 3u + 1u];
                        tile2[dc][dr] = row[dc * 3u + 2u];
                    }
                }
                for (usize dc = 0u; dc < nc; ++dc) {
                    const usize off = (c0 + dc) * H + r0;
                    keel::mem_copy(dst0 + off, tile0[dc], nr * sizeof(T));
                    keel::mem_copy(dst1 + off, tile1[dc], nr * sizeof(T));
                    keel::mem_copy(dst2 + off, tile2[dc], nr * sizeof(T));
                }
            }
        }
        return;
    }
    for (usize r = 0u; r < H; ++r) {
        const T* row = src + r * W * C;
        for (usize c = 0u; c < W; ++c) {
            const usize dst_base = c * H + r;
            const T* px = row + c * C;
            for (usize ch = 0u; ch < C; ++ch) {
                dst[ch * plane + dst_base] = px[ch];
            }
        }
    }
}

template <typename T>
void transpose_planar_to_interleaved_typed(const T* src, T* dst,
                                           usize H, usize W, usize C) noexcept {
    constexpr usize kTile = 32u;
    const usize plane = H * W;
    if (C == 1u) {
        T tile[kTile][kTile + 1u]{};
        for (usize c0 = 0u; c0 < W; c0 += kTile) {
            const usize nc = keel::min(kTile, W - c0);
            for (usize r0 = 0u; r0 < H; r0 += kTile) {
                const usize nr = keel::min(kTile, H - r0);
                for (usize dc = 0u; dc < nc; ++dc) {
                    const T* col = src + (c0 + dc) * H + r0;
                    for (usize dr = 0u; dr < nr; ++dr) tile[dr][dc] = col[dr];
                }
                for (usize dr = 0u; dr < nr; ++dr) {
                    keel::mem_copy(dst + (r0 + dr) * W + c0, tile[dr], nc * sizeof(T));
                }
            }
        }
        return;
    }
    if (C == 3u) {
        T tile0[kTile][kTile + 1u]{};
        T tile1[kTile][kTile + 1u]{};
        T tile2[kTile][kTile + 1u]{};
        const T* src0 = src;
        const T* src1 = src + plane;
        const T* src2 = src + 2u * plane;
        for (usize c0 = 0u; c0 < W; c0 += kTile) {
            const usize nc = keel::min(kTile, W - c0);
            for (usize r0 = 0u; r0 < H; r0 += kTile) {
                const usize nr = keel::min(kTile, H - r0);
                for (usize dc = 0u; dc < nc; ++dc) {
                    const usize off = (c0 + dc) * H + r0;
                    for (usize dr = 0u; dr < nr; ++dr) {
                        tile0[dr][dc] = src0[off + dr];
                        tile1[dr][dc] = src1[off + dr];
                        tile2[dr][dc] = src2[off + dr];
                    }
                }
                for (usize dr = 0u; dr < nr; ++dr) {
                    T* row = dst + ((r0 + dr) * W + c0) * 3u;
                    for (usize dc = 0u; dc < nc; ++dc) {
                        row[dc * 3u + 0u] = tile0[dr][dc];
                        row[dc * 3u + 1u] = tile1[dr][dc];
                        row[dc * 3u + 2u] = tile2[dr][dc];
                    }
                }
            }
        }
        return;
    }
    for (usize r = 0u; r < H; ++r) {
        for (usize c = 0u; c < W; ++c) {
            for (usize ch = 0u; ch < C; ++ch) {
                dst[(r * W + c) * C + ch] = src[ch * plane + c * H + r];
            }
        }
    }
}

template <typename T>
void ga_to_rgba_planar_impl(const T* src, usize H, usize W, T* dst) noexcept {
    const usize plane = H * W;
    for (usize r = 0u; r < H; ++r) {
        for (usize c = 0u; c < W; ++c) {
            const T g = src[(r * W + c) * 2u + 0u];
            const T a = src[(r * W + c) * 2u + 1u];
            const usize idx = c * H + r;
            dst[0u * plane + idx] = g;
            dst[1u * plane + idx] = g;
            dst[2u * plane + idx] = g;
            dst[3u * plane + idx] = a;
        }
    }
}

} // namespace

void u8_to_unit_f32(ArrayRef<u8> src, MutArrayRef<f32> dst) noexcept {
    const usize n = src.size();
    for (usize i = 0u; i < n; ++i) dst[i] = as<f32>(as<f64>(src[i]) / 255.0);
}

void u16_to_unit_f32(ArrayRef<u16> src, MutArrayRef<f32> dst) noexcept {
    const usize n = src.size();
    for (usize i = 0u; i < n; ++i) dst[i] = as<f32>(as<f64>(src[i]) / 65535.0);
}

void i16_to_unit_f32(ArrayRef<i16> src, MutArrayRef<f32> dst) noexcept {
    const usize n = src.size();
    for (usize i = 0u; i < n; ++i) dst[i] = as<f32>((as<f64>(src[i]) + 32768.0) / 65535.0);
}

void unit_f64_to_u8(ArrayRef<f64> src, MutArrayRef<u8> dst) noexcept {
    unit_f64_to_int_impl(src, 255.0, 0.0, dst);
}

void unit_f64_to_u16(ArrayRef<f64> src, MutArrayRef<u16> dst) noexcept {
    unit_f64_to_int_impl(src, 65535.0, 0.0, dst);
}

void unit_f64_to_i16(ArrayRef<f64> src, MutArrayRef<i16> dst) noexcept {
    unit_f64_to_int_impl(src, 65535.0, -32768.0, dst);
}

void u8_to_u16_bitrep(ArrayRef<u8> src, MutArrayRef<u16> dst) noexcept {
    const usize n = src.size();
    for (usize i = 0u; i < n; ++i) {
        const u16 s = as<u16>(src[i]);
        dst[i] = as<u16>((s << 8u) | s);
    }
}

void u8_to_i16_bitrep(ArrayRef<u8> src, MutArrayRef<i16> dst) noexcept {
    const usize n = src.size();
    for (usize i = 0u; i < n; ++i) {
        const u16 s = as<u16>(src[i]);
        const i32 u = as<i32>((s << 8u) | s);
        dst[i] = as<i16>(u - 32768);
    }
}

void u16_to_u8_div257(ArrayRef<u16> src, MutArrayRef<u8> dst) noexcept {
    const usize n = src.size();
    for (usize i = 0u; i < n; ++i) {
        dst[i] = as<u8>(keel::clamp<i64>(keel::round_i64(as<f64>(src[i]) / 257.0), 0, 255));
    }
}

void u16_to_i16_bias(ArrayRef<u16> src, MutArrayRef<i16> dst) noexcept {
    const usize n = src.size();
    for (usize i = 0u; i < n; ++i) {
        dst[i] = as<i16>(as<i32>(src[i]) - 32768);
    }
}

void i16_to_u16_bias(ArrayRef<i16> src, MutArrayRef<u16> dst) noexcept {
    const usize n = src.size();
    for (usize i = 0u; i < n; ++i) {
        dst[i] = as<u16>(as<i32>(src[i]) + 32768);
    }
}

void i16_to_u8_div257(ArrayRef<i16> src, MutArrayRef<u8> dst) noexcept {
    const usize n = src.size();
    for (usize i = 0u; i < n; ++i) {
        const f64 u16 = as<f64>(src[i]) + 32768.0;
        dst[i] = as<u8>(keel::clamp<i64>(keel::round_i64(u16 / 257.0), 0, 255));
    }
}

void mat2gray_f64(ArrayRef<f64> src, f64 lo, f64 hi, MutArrayRef<f64> dst) noexcept {
    const usize n = src.size();
    if (keel::is_nan(lo) || keel::is_nan(hi)) {
        lo = Limits<f64>::infinity();
        hi = -Limits<f64>::infinity();
        for (usize i = 0u; i < n; ++i) {
            const f64 v = src[i];
            if (keel::is_nan(v)) continue;
            if (v < lo) lo = v;
            if (v > hi) hi = v;
        }
        if (!keel::is_finite(lo) || !keel::is_finite(hi)) {
            lo = 0.0;
            hi = 0.0;
        }
    }
    if (lo == hi) {
        keel::fill(dst.data(), dst.data() + n, 1.0);
        return;
    }
    const f64 inv = 1.0 / (hi - lo);
    for (usize i = 0u; i < n; ++i) {
        dst[i] = keel::clamp((src[i] - lo) * inv, 0.0, 1.0);
    }
}

bool is_unit_range_nonempty_f64(ArrayRef<f64> v) noexcept {
    bool any_real = false;
    for (f64 x : v) {
        if (keel::is_nan(x)) continue;
        if (x < 0.0 || x > 1.0) return false;
        any_real = true;
    }
    return any_real;
}

bool is_positive_integers_nonempty_f64(ArrayRef<f64> v) noexcept {
    if (v.empty()) return false;
    for (f64 x : v) {
        if (!keel::is_finite(x) || x < 1.0 || x != keel::floor(x)) return false;
    }
    return true;
}

bool all_zero_or_one_f64(ArrayRef<f64> v) noexcept {
    for (f64 x : v) {
        if (keel::is_nan(x)) return false;
        if (x != 0.0 && x != 1.0) return false;
    }
    return true;
}

void nonzero_nonnan_to_u8(ArrayRef<f64> src, MutArrayRef<u8> dst) noexcept {
    const usize n = src.size();
    for (usize i = 0u; i < n; ++i) {
        const f64 v = src[i];
        dst[i] = (v != 0.0 && !keel::is_nan(v)) ? 1u : 0u;
    }
}

void fill_gray_colormap(MutArrayRef<f64> map_n_by_3, usize n) noexcept {
    if (n == 0u || map_n_by_3.size() < 3u * n) return;
    if (n == 1u) {
        map_n_by_3[0u] = map_n_by_3[1u] = map_n_by_3[2u] = 0.0;
        return;
    }
    const f64 denom = as<f64>(n - 1u);
    for (usize i = 0u; i < n; ++i) {
        const f64 v = as<f64>(i) / denom;
        map_n_by_3[0u * n + i] = v;
        map_n_by_3[1u * n + i] = v;
        map_n_by_3[2u * n + i] = v;
    }
}

bool gray2ind_quantize_u8(ArrayRef<f64> src, bool check_unit,
                          f64 low, f64 scale, i32 n,
                          MutArrayRef<u8> dst) noexcept {
    return gray2ind_quantize_impl(src, check_unit, low, scale, n, dst);
}

bool gray2ind_quantize_u16(ArrayRef<f64> src, bool check_unit,
                           f64 low, f64 scale, i32 n,
                           MutArrayRef<u16> dst) noexcept {
    return gray2ind_quantize_impl(src, check_unit, low, scale, n, dst);
}

void colormap_to_gray(ArrayRef<f64> map_m_by_3, usize m, MutArrayRef<f64> gray_m) noexcept {
    constexpr f64 Cr = 0.298936021293775;
    constexpr f64 Cg = 0.587043074451121;
    constexpr f64 Cb = 0.114020904255103;
    for (usize k = 0u; k < m; ++k) {
        const f64 r = map_m_by_3[0u * m + k];
        const f64 g = map_m_by_3[1u * m + k];
        const f64 b = map_m_by_3[2u * m + k];
        gray_m[k] = Cr * r + Cg * g + Cb * b;
    }
}

void ind2gray_float(ArrayRef<f64> idx1, ArrayRef<f64> gray_m, MutArrayRef<f64> dst) noexcept {
    const usize N = idx1.size();
    const i64 M = as<i64>(gray_m.size());
    if (N == 0u || M <= 0) return;
    for (usize i = 0u; i < N; ++i) {
        i64 k = as<i64>(idx1[i]);
        if (k < 1) k = 1;
        if (k > M) k = M;
        dst[i] = gray_m[as<usize>(k - 1)];
    }
}

void ind2gray_u8(ArrayRef<u8> idx0, ArrayRef<f64> gray_m, MutArrayRef<u8> dst) noexcept {
    ind2gray_int_impl(idx0, gray_m, 255.0, dst);
}

void ind2gray_u16(ArrayRef<u16> idx0, ArrayRef<f64> gray_m, MutArrayRef<u16> dst) noexcept {
    ind2gray_int_impl(idx0, gray_m, 65535.0, dst);
}

void ind2rgb_planar(ArrayRef<f64> idx, bool is_float_1based,
                    ArrayRef<f64> map_m_by_3, usize m,
                    MutArrayRef<f64> out_planar_3n) noexcept {
    const usize N = idx.size();
    if (N == 0u || m == 0u || out_planar_3n.size() < 3u * N) return;
    const i64 M = as<i64>(m);
    for (usize i = 0u; i < N; ++i) {
        i64 k = 0;
        const f64 v = idx[i];
        if (!keel::is_finite(v)) {
            k = M - 1;
        } else {
            k = as<i64>(v);
            if (is_float_1based) k -= 1;
        }
        if (k < 0) k = 0;
        if (k >= M) k = M - 1;
        const usize ku = as<usize>(k);
        out_planar_3n[0u * N + i] = map_m_by_3[0u * m + ku];
        out_planar_3n[1u * N + i] = map_m_by_3[1u * m + ku];
        out_planar_3n[2u * N + i] = map_m_by_3[2u * m + ku];
    }
}

void intlut_apply(ArrayRef<f64> a_vals, i64 shift, ArrayRef<f64> lut_vals,
                  MutArrayRef<f64> out_vals) noexcept {
    const usize N = a_vals.size();
    const usize L = lut_vals.size();
    for (usize i = 0u; i < N; ++i) {
        const usize idx = as<usize>(as<i64>(a_vals[i]) + shift);
        out_vals[i] = (idx < L) ? lut_vals[idx] : 0.0;
    }
}

void imhist_unit(ArrayRef<f64> unit, i32 n, f64 lo, f64 hi,
                 MutArrayRef<f64> counts_out, MutArrayRef<f64> bins_out) noexcept {
    const usize nb = as<usize>(n);
    keel::fill(counts_out.data(), counts_out.data() + nb, 0.0);
    for (f64 u : unit) {
        if (keel::is_nan(u)) continue;
        i32 bin = as<i32>(keel::round(u * as<f64>(n - 1)));
        if (bin < 0) bin = 0;
        if (bin >= n) bin = n - 1;
        counts_out[as<usize>(bin)] += 1.0;
    }
    const f64 step = (n > 1) ? (hi - lo) / as<f64>(n - 1) : 0.0;
    for (i32 i = 0; i < n; ++i) {
        bins_out[as<usize>(i)] = lo + as<f64>(i) * step;
    }
}

void threshold_ge_u8(ArrayRef<f64> src, f64 thresh, MutArrayRef<u8> dst) noexcept {
    const usize n = src.size();
    for (usize i = 0u; i < n; ++i) dst[i] = (src[i] >= thresh) ? 1u : 0u;
}

void clamp_round_to_char(ArrayRef<f64> src, f64 lo, f64 hi, MutArrayRef<char> dst) noexcept {
    const usize n = src.size();
    for (usize i = 0u; i < n; ++i) {
        f64 s = (src[i] >= 0.0) ? keel::floor(src[i] + 0.5) : keel::ceil(src[i] - 0.5);
        s = keel::clamp(s, lo, hi);
        dst[i] = as<char>(as<i32>(s));
    }
}

void binarize_scalar_gt(ArrayRef<f64> u, f64 thresh, MutArrayRef<u8> out) noexcept {
    const usize n = u.size();
    for (usize i = 0u; i < n; ++i) out[i] = (u[i] > thresh) ? 1u : 0u;
}

void binarize_array_gt(ArrayRef<f64> u, ArrayRef<f64> thresh, MutArrayRef<u8> out) noexcept {
    const usize n = u.size();
    for (usize i = 0u; i < n; ++i) out[i] = (u[i] > thresh[i]) ? 1u : 0u;
}

void imquantize_levels(ArrayRef<f64> u, ArrayRef<f64> sorted_levels, MutArrayRef<f64> out) noexcept {
    const usize N = u.size();
    const usize L = sorted_levels.size();
    for (usize i = 0u; i < N; ++i) {
        const f64 v = u[i];
        usize cls = 1u;
        for (usize k = 0u; k < L; ++k) {
            if (v <= sorted_levels[k]) break;
            ++cls;
        }
        out[i] = as<f64>(cls);
    }
}

void grayslice_uniform_thresholds(i32 n, bool is_float, f64 scale, f64 bias,
                                  Array<f64>& thresh_out) {
    thresh_out.clear();
    if (n <= 1) return;
    const f64 n_scalar = as<f64>(n);
    const usize k_max = as<usize>(n - 1);
    thresh_out.reserve(k_max);
    for (usize k = 1u; k <= k_max; ++k) {
        const f64 v_unit = as<f64>(k) / n_scalar;
        const f64 v_class = is_float ? v_unit : (keel::round(v_unit * scale) + bias);
        thresh_out.push_back(v_class);
    }
}

void clamp_thresholds_to_image_minmax(ArrayRef<f64> img, MutArrayRef<f64> sorted_thresh) noexcept {
    if (img.empty() || sorted_thresh.empty()) return;
    f64 imin = Limits<f64>::infinity();
    f64 imax = -Limits<f64>::infinity();
    for (f64 v : img) {
        if (v < imin) imin = v;
        if (v > imax) imax = v;
    }
    for (f64& th : sorted_thresh) {
        if (th < imin) th = imin;
        if (th > imax) th = imax;
    }
}

void grayslice_quantize_u8(ArrayRef<f64> img, ArrayRef<f64> sorted_thresh,
                           MutArrayRef<u8> out) noexcept {
    const usize N = img.size();
    for (usize i = 0u; i < N; ++i) {
        const usize cnt = count_le_prefix(sorted_thresh, img[i]);
        out[i] = as<u8>(cnt > 255u ? 255u : cnt);
    }
}

void grayslice_quantize_f64(ArrayRef<f64> img, ArrayRef<f64> sorted_thresh,
                            MutArrayRef<f64> out) noexcept {
    const usize N = img.size();
    for (usize i = 0u; i < N; ++i) {
        const usize cnt = count_le_prefix(sorted_thresh, img[i]);
        out[i] = as<f64>(cnt) + 1.0;
    }
}

bool is_nearly_real_c64(ArrayRef<c64> data, f64 rel_tol) noexcept {
    f64 max_re = 0.0;
    f64 max_im = 0.0;
    for (const c64& z : data) {
        const f64 ar = keel::abs(z.re);
        const f64 ai = keel::abs(z.im);
        if (ar > max_re) max_re = ar;
        if (ai > max_im) max_im = ai;
    }
    return max_im <= rel_tol * keel::max(1.0, max_re);
}

bool bestblk_compute(ArrayRef<f64> ims, i64 k_max, MutArrayRef<f64> out) noexcept {
    const usize nd = ims.size();
    for (usize d = 0u; d < nd; ++d) {
        const i64 dim = as<i64>(keel::floor(ims[d]));
        if (dim < 1) return false;
        if (dim <= k_max) {
            out[d] = as<f64>(dim);
            continue;
        }
        const f64 lo_d = keel::min(as<f64>(dim) / 10.0, as<f64>(k_max) / 2.0);
        const i64 lo = keel::max<i64>(1, as<i64>(keel::ceil(lo_d)));
        i64 best_p = k_max;
        i64 best_pad = ((k_max - dim % k_max) % k_max + k_max) % k_max;
        for (i64 p = k_max - 1; p >= lo; --p) {
            const i64 pad = ((p - dim % p) % p + p) % p;
            if (pad < best_pad) {
                best_pad = pad;
                best_p = p;
            }
        }
        out[d] = as<f64>(best_p);
    }
    return true;
}

usize ceil_pow2(usize n) noexcept {
    usize p = 1u;
    while (p < n) p <<= 1u;
    return p ? p : 1u;
}

void mul_c64(ArrayRef<c64> a, ArrayRef<c64> b, MutArrayRef<c64> out) noexcept {
    const usize n = a.size();
    for (usize i = 0u; i < n; ++i) out[i] = a[i] * b[i];
}

void deconvwnr_pages(VolRef<f64> img, MatRef<f64> psf, ArrayRef<f64> su,
                     ArrayRef<f64> sx, MutVolRef<f64> out, Allocator* alloc) {
    const usize H = img.extent(0);
    const usize W = img.extent(1);
    const usize P = img.extent(2);
    const usize plane = H * W;
    for (usize pg = 0u; pg < P; ++pg) {
        keel::discard(deconvwnr_2d(
            MatRef<f64>(ArrayRef<f64>(img.data() + pg * plane, plane), H, W),
            psf, su, sx,
            MutMatRef<f64>(MutArrayRef<f64>(out.data() + pg * plane, plane), H, W),
            alloc));
    }
}

bool all_zero_f64(ArrayRef<f64> data) noexcept {
    for (f64 v : data) {
        if (v != 0.0) return false;
    }
    return true;
}

void interleaved_to_planar_bytes(ArrayRef<u8> src, usize H, usize W, usize C,
                                 usize elem_bytes, MutArrayRef<u8> dst) noexcept {
    if (H == 0u || W == 0u || C == 0u) return;
    if (elem_bytes == 1u) {
        transpose_interleaved_to_planar_typed(src.data(), dst.data(), H, W, C);
    } else if (elem_bytes == 2u) {
        transpose_interleaved_to_planar_typed(
            reinterpret_cast<const u16*>(src.data()),
            reinterpret_cast<u16*>(dst.data()), H, W, C);
    } else if (elem_bytes == 4u) {
        transpose_interleaved_to_planar_typed(
            reinterpret_cast<const u32*>(src.data()),
            reinterpret_cast<u32*>(dst.data()), H, W, C);
    } else if (elem_bytes == 8u) {
        transpose_interleaved_to_planar_typed(
            reinterpret_cast<const u64*>(src.data()),
            reinterpret_cast<u64*>(dst.data()), H, W, C);
    }
}

void planar_to_interleaved_bytes(ArrayRef<u8> src, usize H, usize W, usize C,
                                 usize elem_bytes, MutArrayRef<u8> dst) noexcept {
    if (H == 0u || W == 0u || C == 0u) return;
    if (elem_bytes == 1u) {
        transpose_planar_to_interleaved_typed(src.data(), dst.data(), H, W, C);
    } else if (elem_bytes == 2u) {
        transpose_planar_to_interleaved_typed(
            reinterpret_cast<const u16*>(src.data()),
            reinterpret_cast<u16*>(dst.data()), H, W, C);
    } else if (elem_bytes == 4u) {
        transpose_planar_to_interleaved_typed(
            reinterpret_cast<const u32*>(src.data()),
            reinterpret_cast<u32*>(dst.data()), H, W, C);
    } else if (elem_bytes == 8u) {
        transpose_planar_to_interleaved_typed(
            reinterpret_cast<const u64*>(src.data()),
            reinterpret_cast<u64*>(dst.data()), H, W, C);
    }
}

void ga_interleaved_to_rgba_planar_u8(ArrayRef<u8> src, usize H, usize W,
                                      MutArrayRef<u8> dst) noexcept {
    ga_to_rgba_planar_impl(src.data(), H, W, dst.data());
}

void ga_interleaved_to_rgba_planar_u16(ArrayRef<u16> src, usize H, usize W,
                                       MutArrayRef<u16> dst) noexcept {
    ga_to_rgba_planar_impl(src.data(), H, W, dst.data());
}

void palette_interleaved_to_colmajor(ArrayRef<u16> pal_rgb, usize K, f64 scale,
                                     MutArrayRef<f64> out_k_by_3) noexcept {
    for (usize k = 0u; k < K; ++k) {
        out_k_by_3[0u * K + k] = as<f64>(pal_rgb[3u * k + 0u]) * scale;
        out_k_by_3[1u * K + k] = as<f64>(pal_rgb[3u * k + 1u]) * scale;
        out_k_by_3[2u * K + k] = as<f64>(pal_rgb[3u * k + 2u]) * scale;
    }
}

void colmajor_palette_to_interleaved_u16(ArrayRef<f64> cmap_colmajor, usize K, f64 scale,
                                         MutArrayRef<u16> out_pal_rgb) noexcept {
    for (usize k = 0u; k < K; ++k) {
        for (usize ch = 0u; ch < 3u; ++ch) {
            const f64 v = keel::clamp(cmap_colmajor[ch * K + k], 0.0, 1.0);
            out_pal_rgb[3u * k + ch] = as<u16>(keel::round_i64(v * scale));
        }
    }
}

void planar_f64_to_interleaved_u8_clamp(ArrayRef<f64> src_planar, usize H, usize W, usize C,
                                        MutArrayRef<u8> dst_interleaved) noexcept {
    const usize plane = H * W;
    for (usize r = 0u; r < H; ++r) {
        for (usize c = 0u; c < W; ++c) {
            for (usize ch = 0u; ch < C; ++ch) {
                const usize idx = (C == 1u) ? (c * H + r) : (ch * plane + c * H + r);
                const f64 dv = keel::clamp(src_planar[idx], 0.0, 255.0);
                dst_interleaved[(r * W + c) * C + ch] = as<u8>(as<i32>(dv));
            }
        }
    }
}

void indexed_u8_to_float(ArrayRef<u8> in, MutArrayRef<f64> out) noexcept {
    const usize n = in.size();
    for (usize i = 0u; i < n; ++i) out[i] = as<f64>(in[i]) + 1.0;
}

void indexed_u16_to_float(ArrayRef<u16> in, MutArrayRef<f64> out) noexcept {
    const usize n = in.size();
    for (usize i = 0u; i < n; ++i) out[i] = as<f64>(in[i]) + 1.0;
}

Error indexed_float_to_u8(ArrayRef<f64> in, MutArrayRef<u8> out) noexcept {
    const usize n = in.size();
    if (out.size() < n) return ErrorCode::InvalidArgument;
    for (usize i = 0u; i < n; ++i) {
        const f64 v = in[i];
        if (!keel::is_finite(v) || v < 1.0) return ErrorCode::OutOfRange;
        out[i] = as<u8>(keel::clamp(keel::round(v - 1.0), 0.0, 255.0));
    }
    return Error::ok();
}

Error indexed_float_to_u16(ArrayRef<f64> in, MutArrayRef<u16> out) noexcept {
    const usize n = in.size();
    if (out.size() < n) return ErrorCode::InvalidArgument;
    for (usize i = 0u; i < n; ++i) {
        const f64 v = in[i];
        if (!keel::is_finite(v) || v < 1.0) return ErrorCode::OutOfRange;
        out[i] = as<u16>(keel::clamp(keel::round(v - 1.0), 0.0, 65535.0));
    }
    return Error::ok();
}

Error indexed_u16_to_u8(ArrayRef<u16> in, MutArrayRef<u8> out) noexcept {
    const usize n = in.size();
    if (out.size() < n) return ErrorCode::InvalidArgument;
    for (usize i = 0u; i < n; ++i) {
        if (in[i] > u16{255}) return ErrorCode::OutOfRange;
        out[i] = as<u8>(in[i]);
    }
    return Error::ok();
}

void indexed_u8_to_u16(ArrayRef<u8> in, MutArrayRef<u16> out) noexcept {
    const usize n = in.size();
    for (usize i = 0u; i < n; ++i) out[i] = as<u16>(in[i]);
}

} // namespace stem::image
