#include "stem/image.h"

#include "keel/algo.h"
#include "keel/math.h"
#include "keel/memory.h"

namespace stem::image {

namespace {

template <typename T>
void pad_zeros_3d_impl(ArrayRef<T> src, usize H, usize W, usize C, usize outH, usize outW,
                       MutArrayRef<T> dst) noexcept {
    if (H == 0u || W == 0u || C == 0u) return;
    const usize copyH = keel::min(H, outH);
    const usize copyW = keel::min(W, outW);
    for (usize ch = 0u; ch < C; ++ch) {
        for (usize c = 0u; c < copyW; ++c) {
            const usize src_off = ch * H * W + c * H;
            const usize dst_off = ch * outH * outW + c * outH;
            if (src_off + copyH <= src.size() && dst_off + copyH <= dst.size()) {
                keel::copy_n(src.data() + src_off, copyH, dst.data() + dst_off);
            }
        }
    }
}

[[nodiscard]] u8 saturate_unit_to_u8(f64 v) noexcept {
    f64 w = keel::round(v * 255.0);
    if (w < 0.0) w = 0.0;
    if (w > 255.0) w = 255.0;
    return as<u8>(w);
}

} // namespace

void transpose_nx3_cm_to_rm_f64(ArrayRef<f64> src_cm, usize n_rows, MutArrayRef<f64> dst_rm) noexcept {
    if (n_rows == 0u || src_cm.size() < 3u * n_rows || dst_rm.size() < 3u * n_rows) return;
    for (usize r = 0u; r < n_rows; ++r) {
        dst_rm[r * 3u + 0u] = src_cm[0u * n_rows + r];
        dst_rm[r * 3u + 1u] = src_cm[1u * n_rows + r];
        dst_rm[r * 3u + 2u] = src_cm[2u * n_rows + r];
    }
}

void lab_u8_to_f64_planar(ArrayRef<u8> src_3n, usize npix, MutArrayRef<f64> dst_3n) noexcept {
    if (npix == 0u || src_3n.size() < 3u * npix || dst_3n.size() < 3u * npix) return;
    for (usize p = 0u; p < npix; ++p) {
        dst_3n[0u * npix + p] = as<f64>(src_3n[0u * npix + p]) * (100.0 / 255.0);
        dst_3n[1u * npix + p] = as<f64>(src_3n[1u * npix + p]) - 128.0;
        dst_3n[2u * npix + p] = as<f64>(src_3n[2u * npix + p]) - 128.0;
    }
}

void lab_u16_to_f64_planar(ArrayRef<u16> src_3n, usize npix, MutArrayRef<f64> dst_3n) noexcept {
    if (npix == 0u || src_3n.size() < 3u * npix || dst_3n.size() < 3u * npix) return;
    for (usize p = 0u; p < npix; ++p) {
        dst_3n[0u * npix + p] = as<f64>(src_3n[0u * npix + p]) * (100.0 / 65280.0);
        dst_3n[1u * npix + p] = as<f64>(src_3n[1u * npix + p]) * (255.0 / 65280.0) - 128.0;
        dst_3n[2u * npix + p] = as<f64>(src_3n[2u * npix + p]) * (255.0 / 65280.0) - 128.0;
    }
}

void lab_f64_to_u8_planar(ArrayRef<f64> src_3n, usize npix, MutArrayRef<u8> dst_3n) noexcept {
    if (npix == 0u || src_3n.size() < 3u * npix || dst_3n.size() < 3u * npix) return;
    for (usize p = 0u; p < npix; ++p) {
        for (usize ch = 0u; ch < 3u; ++ch) {
            const usize idx = ch * npix + p;
            const f64 v = src_3n[idx];
            if (keel::is_nan(v)) {
                dst_3n[idx] = u8{255u};
                continue;
            }
            f64 w = (ch == 0u) ? ((v * 255.0) / 100.0) : (v + 128.0);
            if (w < 0.0) w = 0.0;
            if (w > 255.0) w = 255.0;
            dst_3n[idx] = as<u8>(keel::round_i64(w));
        }
    }
}

void lab_u16_to_u8(ArrayRef<u16> src, MutArrayRef<u8> dst) noexcept {
    const usize n = keel::min(src.size(), dst.size());
    for (usize i = 0u; i < n; ++i) {
        f64 w = as<f64>(src[i]) / 256.0;
        if (w < 0.0) w = 0.0;
        if (w > 255.0) w = 255.0;
        dst[i] = as<u8>(keel::round_i64(w));
    }
}

void lab_f64_to_u16_planar(ArrayRef<f64> src_3n, usize npix, MutArrayRef<u16> dst_3n) noexcept {
    if (npix == 0u || src_3n.size() < 3u * npix || dst_3n.size() < 3u * npix) return;
    for (usize p = 0u; p < npix; ++p) {
        for (usize ch = 0u; ch < 3u; ++ch) {
            const usize idx = ch * npix + p;
            const f64 v = src_3n[idx];
            if (keel::is_nan(v)) {
                dst_3n[idx] = u16{65535u};
                continue;
            }
            f64 w = (ch == 0u) ? ((v * 65280.0) / 100.0) : ((v + 128.0) * (65280.0 / 255.0));
            if (w < 0.0) w = 0.0;
            if (w > 65535.0) w = 65535.0;
            dst_3n[idx] = as<u16>(keel::round_i64(w));
        }
    }
}

void lab_u8_to_u16(ArrayRef<u8> src, MutArrayRef<u16> dst) noexcept {
    const usize n = keel::min(src.size(), dst.size());
    for (usize i = 0u; i < n; ++i) {
        dst[i] = as<u16>(as<u16>(src[i]) * u16{256u});
    }
}

void colorgradient_interp(ArrayRef<f64> colors_k_by_3, usize K, ArrayRef<f64> weights,
                          i32 n, MutArrayRef<f64> out_n_by_3, Allocator* alloc) {
    if (K < 2u || n < 2 || colors_k_by_3.size() < 3u * K ||
        out_n_by_3.size() < 3u * as<usize>(n)) {
        return;
    }
    const usize intervals = K - 1u;
    f64 total = 0.0;
    for (usize i = 0u; i < intervals; ++i) {
        total += weights.empty() ? 1.0 : weights[i];
    }
    if (total == 0.0) total = 1.0;

    keel::ArenaTemp scratch = keel::get_scratch(alloc);
    Array<i32> wpos(K, 0, scratch.allocator());
    f64 acc = 0.0;
    wpos[0] = 1;
    for (usize i = 0u; i < intervals; ++i) {
        acc += weights.empty() ? 1.0 : weights[i];
        wpos[i + 1u] = as<i32>(1 + keel::round_i64(as<f64>(n - 1) * acc / total));
    }

    const usize nu = as<usize>(n);
    f64* md = out_n_by_3.data();
    for (usize i = 0u; i < intervals; ++i) {
        const i32 p0 = wpos[i];
        const i32 p1 = wpos[i + 1u];
        if (p0 == p1) continue;
        const i32 len = p1 - p0 + 1;
        for (usize ch = 0u; ch < 3u; ++ch) {
            const f64 a = colors_k_by_3[ch * K + i];
            const f64 b = colors_k_by_3[ch * K + i + 1u];
            for (i32 k = 0; k < len; ++k) {
                const f64 t = (len == 1) ? 0.0 : as<f64>(k) / as<f64>(len - 1);
                md[ch * nu + as<usize>(p0 - 1 + k)] = a + t * (b - a);
            }
        }
    }
}

void xyz_u16_to_f64(ArrayRef<u16> src, MutArrayRef<f64> dst) noexcept {
    constexpr f64 inv32768 = 1.0 / 32768.0;
    const usize n = keel::min(src.size(), dst.size());
    for (usize i = 0u; i < n; ++i) {
        dst[i] = as<f64>(src[i]) * inv32768;
    }
}

void xyz_f64_to_u16(ArrayRef<f64> src, MutArrayRef<u16> dst) noexcept {
    const usize n = keel::min(src.size(), dst.size());
    for (usize i = 0u; i < n; ++i) {
        const f64 v = src[i] * 32768.0;
        i64 r = (v <= 0.0) ? i64{0} : keel::round_i64(v);
        if (r < i64{0}) r = i64{0};
        if (r > i64{65535}) r = i64{65535};
        dst[i] = as<u16>(r);
    }
}

i32 contrast_gray_colormap(ArrayRef<f64> x, i32 m, Array<f64>& out_n_by_3,
                           usize& out_rows, Allocator* alloc) {
    out_rows = 0u;
    out_n_by_3.clear();
    if (m < 2 || x.empty()) return 1;
    const usize nx = x.size();
    f64 xmin = x[0];
    f64 xmax = xmin;
    for (usize i = 1u; i < nx; ++i) {
        const f64 v = x[i];
        if (v < xmin) xmin = v;
        if (v > xmax) xmax = v;
    }
    const f64 range = xmax - xmin;
    if (!(range > 0.0)) return 1;

    keel::ArenaTemp scratch = keel::get_scratch(alloc);
    Array<f64> sorted(scratch.allocator());
    sorted.reserve(nx + as<usize>(m + 1));
    const f64 inv_range = 1.0 / range;
    const f64 m1 = as<f64>(m - 1);
    for (usize i = 0u; i < nx; ++i) {
        sorted.push_back(keel::round(m1 * (x[i] - xmin) * inv_range));
    }
    for (i32 k = 0; k <= m; ++k) {
        sorted.push_back(as<f64>(k));
    }
    keel::sort(sorted.begin(), sorted.end());

    Array<f64> f(scratch.allocator());
    f.reserve(as<usize>(m));
    for (usize i = 0u; i + 1u < sorted.size(); ++i) {
        if (sorted[i + 1u] != sorted[i]) {
            f.push_back(as<f64>(i + 1u));
        }
    }
    if (f.empty()) return 0;

    const f64 fmax = f.back();
    const usize N = f.size();
    out_rows = N;
    out_n_by_3.resize(3u * N);
    f64* od = out_n_by_3.data();
    for (usize i = 0u; i < N; ++i) {
        const f64 v = f[i] / fmax;
        od[0u * N + i] = v;
        od[1u * N + i] = v;
        od[2u * N + i] = v;
    }
    return 0;
}

void brighten_pow(ArrayRef<f64> map, f64 gamma, MutArrayRef<f64> out) noexcept {
    const usize n = keel::min(map.size(), out.size());
    for (usize i = 0u; i < n; ++i) {
        out[i] = keel::pow(map[i], gamma);
    }
}

void delta_e_cie76_planar(ArrayRef<f64> lab1_3n, ArrayRef<f64> lab2_3n, usize plane,
                          MutArrayRef<f64> out_n) noexcept {
    if (plane == 0u || lab1_3n.size() < 3u * plane || lab2_3n.size() < 3u * plane ||
        out_n.size() < plane) {
        return;
    }
    for (usize i = 0u; i < plane; ++i) {
        const f64 dl = lab1_3n[0u * plane + i] - lab2_3n[0u * plane + i];
        const f64 da = lab1_3n[1u * plane + i] - lab2_3n[1u * plane + i];
        const f64 db = lab1_3n[2u * plane + i] - lab2_3n[2u * plane + i];
        out_n[i] = keel::sqrt(dl * dl + da * da + db * db);
    }
}

void cmap2gray_nx3(ArrayRef<f64> cmap_n_by_3, usize N, MutArrayRef<f64> out_n_by_3) noexcept {
    if (N == 0u || cmap_n_by_3.size() < 3u * N || out_n_by_3.size() < 3u * N) return;
    colormap_to_gray(cmap_n_by_3, N, out_n_by_3.slice(0u, N));
    keel::copy_n(out_n_by_3.data(), N, out_n_by_3.data() + N);
    keel::copy_n(out_n_by_3.data(), N, out_n_by_3.data() + 2u * N);
}

i32 label2rgb_planar_u8(ArrayRef<f64> L, usize plane, ArrayRef<f64> cmap_n_by_3,
                        usize N, ArrayRef<f64> bg3, MutArrayRef<u8> out_3n) noexcept {
    if (plane == 0u || L.size() < plane || cmap_n_by_3.size() < 3u * N ||
        bg3.size() < 3u || out_3n.size() < 3u * plane) {
        return 0;
    }
    const u8 bg_r = saturate_unit_to_u8(bg3[0]);
    const u8 bg_g = saturate_unit_to_u8(bg3[1]);
    const u8 bg_b = saturate_unit_to_u8(bg3[2]);

    for (usize i = 0u; i < plane; ++i) {
        const f64 lv = L[i];
        const i64 lab = as<i64>(lv);
        if (!keel::is_finite(lv) || lv < 0.0 || as<f64>(lab) != lv) {
            return 1;
        }
        if (lab == 0) {
            out_3n[0u * plane + i] = bg_r;
            out_3n[1u * plane + i] = bg_g;
            out_3n[2u * plane + i] = bg_b;
        } else {
            const usize row = as<usize>(lab) - 1u;
            if (row >= N) return 2;
            out_3n[0u * plane + i] = saturate_unit_to_u8(cmap_n_by_3[0u * N + row]);
            out_3n[1u * plane + i] = saturate_unit_to_u8(cmap_n_by_3[1u * N + row]);
            out_3n[2u * plane + i] = saturate_unit_to_u8(cmap_n_by_3[2u * N + row]);
        }
    }
    return 0;
}

void cmunique_prep_indices_0based(ArrayRef<f64> x_vals, bool is_zero_based_int,
                                  MutArrayRef<usize> idx_0based) noexcept {
    const usize n = keel::min(x_vals.size(), idx_0based.size());
    if (is_zero_based_int) {
        for (usize i = 0u; i < n; ++i) {
            idx_0based[i] = as<usize>(x_vals[i]);
        }
    } else {
        for (usize i = 0u; i < n; ++i) {
            idx_0based[i] = as<usize>(x_vals[i]) - 1u;
        }
    }
}

usize max_plus_one_usize(ArrayRef<usize> idx_0based) noexcept {
    usize max_c = 0u;
    for (usize i = 0u; i < idx_0based.size(); ++i) {
        const usize v = idx_0based[i] + 1u;
        if (v > max_c) max_c = v;
    }
    return max_c;
}

void replicate_gray_to_3planes(ArrayRef<f64> gray_n, MutArrayRef<f64> out_3n) noexcept {
    const usize n = gray_n.size();
    if (n == 0u || out_3n.size() < 3u * n) return;
    keel::copy_n(gray_n.data(), n, out_3n.data());
    keel::copy_n(gray_n.data(), n, out_3n.data() + n);
    keel::copy_n(gray_n.data(), n, out_3n.data() + 2u * n);
}

void pad_zeros_3d(ArrayRef<u8> src, usize H, usize W, usize C, usize outH, usize outW,
                  MutArrayRef<u8> dst) noexcept {
    pad_zeros_3d_impl(src, H, W, C, outH, outW, dst);
}

void pad_zeros_3d(ArrayRef<u16> src, usize H, usize W, usize C, usize outH, usize outW,
                  MutArrayRef<u16> dst) noexcept {
    pad_zeros_3d_impl(src, H, W, C, outH, outW, dst);
}

void pad_zeros_3d(ArrayRef<u32> src, usize H, usize W, usize C, usize outH, usize outW,
                  MutArrayRef<u32> dst) noexcept {
    pad_zeros_3d_impl(src, H, W, C, outH, outW, dst);
}

void pad_zeros_3d(ArrayRef<u64> src, usize H, usize W, usize C, usize outH, usize outW,
                  MutArrayRef<u64> dst) noexcept {
    pad_zeros_3d_impl(src, H, W, C, outH, outW, dst);
}

void pad_zeros_3d(ArrayRef<c64> src, usize H, usize W, usize C, usize outH, usize outW,
                  MutArrayRef<c64> dst) noexcept {
    pad_zeros_3d_impl(src, H, W, C, outH, outW, dst);
}

void scale_f64_to_unit_f32(ArrayRef<f64> src, MutArrayRef<f32> dst) noexcept {
    const usize n = keel::min(src.size(), dst.size());
    if (n == 0u) return;
    f32 mn = Limits<f32>::infinity();
    f32 mx = -Limits<f32>::infinity();
    for (usize i = 0u; i < n; ++i) {
        const f32 v = as<f32>(src[i]);
        dst[i] = v;
        if (v < mn) mn = v;
        if (v > mx) mx = v;
    }
    if (mn == mx) return;
    const f32 inv = 1.0f / (mx - mn);
    for (usize i = 0u; i < n; ++i) {
        dst[i] = (dst[i] - mn) * inv;
    }
}

void scale_two_f64_to_unit_f32(ArrayRef<f64> a, ArrayRef<f64> b, MutArrayRef<f32> out_a,
                               MutArrayRef<f32> out_b) noexcept {
    f32 mn = Limits<f32>::infinity();
    f32 mx = -Limits<f32>::infinity();
    for (usize i = 0u; i < a.size(); ++i) {
        const f32 v = as<f32>(a[i]);
        if (v < mn) mn = v;
        if (v > mx) mx = v;
    }
    for (usize i = 0u; i < b.size(); ++i) {
        const f32 v = as<f32>(b[i]);
        if (v < mn) mn = v;
        if (v > mx) mx = v;
    }
    const f32 span = mx - mn;
    const usize na = keel::min(a.size(), out_a.size());
    for (usize i = 0u; i < na; ++i) {
        const f32 v = as<f32>(a[i]);
        out_a[i] = (mn == mx) ? v : ((v - mn) / span);
    }
    const usize nb = keel::min(b.size(), out_b.size());
    for (usize i = 0u; i < nb; ++i) {
        const f32 v = as<f32>(b[i]);
        out_b[i] = (mn == mx) ? v : ((v - mn) / span);
    }
}

void replicate_plane_3x_u8(ArrayRef<u8> gray_hw, MutArrayRef<u8> rgb_3hw) noexcept {
    const usize plane = gray_hw.size();
    if (plane == 0u || rgb_3hw.size() < 3u * plane) return;
    keel::copy_n(gray_hw.data(), plane, rgb_3hw.data());
    keel::copy_n(gray_hw.data(), plane, rgb_3hw.data() + plane);
    keel::copy_n(gray_hw.data(), plane, rgb_3hw.data() + 2u * plane);
}

bool parse_imfuse_channels(ArrayRef<f64> ch_in, MutArrayRef<i32> ch_out3) noexcept {
    if (ch_in.size() != 3u || ch_out3.size() < 3u) return false;
    for (usize k = 0u; k < 3u; ++k) {
        const f64 v = ch_in[k];
        if (v != 0.0 && v != 1.0 && v != 2.0) return false;
        ch_out3[k] = as<i32>(v);
    }
    return true;
}

void imfuse_falsecolor_u8(ArrayRef<u8> a_hw, ArrayRef<u8> b_hw, ArrayRef<i32> ch3,
                          MutArrayRef<u8> out_3hw) noexcept {
    const usize plane = a_hw.size();
    if (plane == 0u || b_hw.size() < plane || ch3.size() < 3u || out_3hw.size() < 3u * plane) {
        return;
    }
    for (usize p = 0u; p < 3u; ++p) {
        const u8* src = (ch3[p] == 1) ? a_hw.data() : ((ch3[p] == 2) ? b_hw.data() : nullptr);
        u8* dst = out_3hw.data() + p * plane;
        if (src != nullptr) {
            keel::mem_copy(dst, src, plane);
        }
    }
}

void imfuse_blend_u8(ArrayRef<u8> a, ArrayRef<u8> b, MutArrayRef<u8> out) noexcept {
    const usize n = keel::min(out.size(), keel::min(a.size(), b.size()));
    for (usize i = 0u; i < n; ++i) {
        const f32 v = 0.5f * as<f32>(a[i]) + 0.5f * as<f32>(b[i]);
        i32 rv = as<i32>(v + 0.5f);
        if (rv < 0) rv = 0;
        else if (rv > 255) rv = 255;
        out[i] = as<u8>(rv);
    }
}

void abs_diff_f64_to_f32(ArrayRef<f64> a, ArrayRef<f64> b, MutArrayRef<f32> out) noexcept {
    const usize n = keel::min(out.size(), keel::min(a.size(), b.size()));
    for (usize i = 0u; i < n; ++i) {
        out[i] = keel::abs(as<f32>(a[i]) - as<f32>(b[i]));
    }
}

void fill_checkerboard_16x16_u8(MutArrayRef<u8> out_256) noexcept {
    if (out_256.size() < 256u) return;
    for (usize c = 0u; c < 16u; ++c) {
        for (usize r = 0u; r < 16u; ++r) {
            const usize br = r / 8u;
            const usize bc = c / 8u;
            out_256[c * 16u + r] = as<u8>((br + bc + 1u) % 2u);
        }
    }
}

void imfuse_select_mask_u8(ArrayRef<u8> a, ArrayRef<u8> b, ArrayRef<u8> mask_hw, usize plane,
                           usize C, MutArrayRef<u8> out) noexcept {
    if (plane == 0u || C == 0u || mask_hw.size() < plane ||
        a.size() < C * plane || b.size() < C * plane || out.size() < C * plane) {
        return;
    }
    for (usize ch = 0u; ch < C; ++ch) {
        const u8* a_ch = a.data() + ch * plane;
        const u8* b_ch = b.data() + ch * plane;
        u8* r_ch = out.data() + ch * plane;
        for (usize i = 0u; i < plane; ++i) {
            r_ch[i] = (mask_hw[i] != 0u) ? a_ch[i] : b_ch[i];
        }
    }
}

void imfuse_montage_u8(ArrayRef<u8> a, usize Wa, ArrayRef<u8> b, usize Wb, usize H, usize C,
                       MutArrayRef<u8> out) noexcept {
    const usize Wt = Wa + Wb;
    if (H == 0u || Wt == 0u || C == 0u || out.size() < H * Wt * C) return;
    for (usize ch = 0u; ch < C; ++ch) {
        for (usize c = 0u; c < Wa; ++c) {
            keel::copy_n(a.data() + ch * H * Wa + c * H, H, out.data() + ch * H * Wt + c * H);
        }
        for (usize c = 0u; c < Wb; ++c) {
            keel::copy_n(b.data() + ch * H * Wb + c * H, H,
                         out.data() + ch * H * Wt + (Wa + c) * H);
        }
    }
}

i32 tonemap_log_normalize(ArrayRef<f64> hdr, MutArrayRef<f64> out) noexcept {
    const usize n = keel::min(hdr.size(), out.size());
    f64 min_nz = Limits<f64>::infinity();
    bool any_nz = false;
    for (usize i = 0u; i < n; ++i) {
        const f64 v = hdr[i];
        if (v < 0.0) return -1;
        out[i] = v;
        if (v != 0.0) {
            any_nz = true;
            if (v < min_nz) min_nz = v;
        }
    }
    if (!any_nz) return 0;

    f64 gmin = Limits<f64>::infinity();
    f64 gmax = -Limits<f64>::infinity();
    for (usize i = 0u; i < n; ++i) {
        const f64 d = (out[i] == 0.0) ? min_nz : out[i];
        const f64 v = keel::log2(d);
        out[i] = v;
        if (v < gmin) gmin = v;
        if (v > gmax) gmax = v;
    }
    const f64 span = gmax - gmin;
    if (span > 0.0) {
        const f64 inv = 1.0 / span;
        for (usize i = 0u; i < n; ++i) {
            out[i] = (out[i] - gmin) * inv;
        }
    } else {
        keel::zero(out.slice(0u, n));
    }
    return 1;
}

void scale_inplace_f64(MutArrayRef<f64> arr, f64 factor) noexcept {
    for (usize i = 0u; i < arr.size(); ++i) {
        arr[i] *= factor;
    }
}

void tonemap_recombine_lab(ArrayRef<f64> l_adj_01, f64 saturation, usize plane,
                           MutArrayRef<f64> lab_3n) noexcept {
    if (plane == 0u || l_adj_01.size() < plane || lab_3n.size() < 3u * plane) return;
    for (usize i = 0u; i < plane; ++i) {
        lab_3n[i] = l_adj_01[i] * 100.0;
        lab_3n[plane + i] *= saturation;
        lab_3n[2u * plane + i] *= saturation;
    }
}

void permute_cmap_by_uniforms(ArrayRef<f64> cmap_n_by_3, usize N, ArrayRef<f64> uniforms_n,
                              MutArrayRef<f64> out_n_by_3, Allocator* alloc) {
    if (N == 0u || cmap_n_by_3.size() < 3u * N || uniforms_n.size() < N ||
        out_n_by_3.size() < 3u * N) {
        return;
    }
    keel::ArenaTemp scratch = keel::get_scratch(alloc);
    Array<usize> p(N, scratch.allocator());
    keel::iota(p.as_mut_ref(), usize{0u});
    keel::stable_sort(p.begin(), p.end(), [&](usize a, usize b) {
        return uniforms_n[a] < uniforms_n[b];
    });
    for (usize i = 0u; i < N; ++i) {
        const usize src = p[i];
        out_n_by_3[0u * N + i] = cmap_n_by_3[0u * N + src];
        out_n_by_3[1u * N + i] = cmap_n_by_3[1u * N + src];
        out_n_by_3[2u * N + i] = cmap_n_by_3[2u * N + src];
    }
}

bool extract_nonneg_int_labels(ArrayRef<f64> src, MutArrayRef<i32> dst, i32& max_label_out) noexcept {
    max_label_out = 0;
    const usize n = keel::min(src.size(), dst.size());
    for (usize i = 0u; i < n; ++i) {
        const f64 v = src[i];
        if (v < 0.0 || keel::floor(v) != v || !keel::is_finite(v)) return false;
        const i32 iv = as<i32>(v);
        dst[i] = iv;
        if (iv > max_label_out) max_label_out = iv;
    }
    return true;
}

i32 parse_labeloverlay_included(ArrayRef<f64> inc_in, bool is_empty, i32 max_label,
                                Array<i32>& included_out) {
    included_out.clear();
    if (is_empty) {
        for (i32 k = 1; k <= max_label; ++k) {
            included_out.push_back(k);
        }
        return 0;
    }
    included_out.reserve(inc_in.size());
    for (usize i = 0u; i < inc_in.size(); ++i) {
        const f64 v = inc_in[i];
        if (v < 0.0 || keel::floor(v) != v || !keel::is_finite(v)) {
            return 1;
        }
        included_out.push_back(as<i32>(v));
    }
    for (usize i = 0u; i < included_out.size(); ++i) {
        if (included_out[i] > max_label) return 2;
    }
    return 0;
}

void labeloverlay_blend_u8(ArrayRef<f64> a_unit, usize plane, bool a_is_rgb,
                           ArrayRef<i32> labels, ArrayRef<f64> cmap_n_by_3, usize n_cmap,
                           ArrayRef<i32> included, f64 alpha_val, MutArrayRef<u8> out_rgb_3n,
                           Allocator* alloc) {
    if (plane == 0u || n_cmap == 0u || labels.size() < plane ||
        cmap_n_by_3.size() < 3u * n_cmap || out_rgb_3n.size() < 3u * plane ||
        a_unit.size() < (a_is_rgb ? 3u * plane : plane)) {
        return;
    }
    bool zero_in_included = false;
    for (usize i = 0u; i < included.size(); ++i) {
        if (included[i] == 0) {
            zero_in_included = true;
            break;
        }
    }

    keel::ArenaTemp scratch = keel::get_scratch(alloc);
    const usize alpha_len = zero_in_included ? n_cmap : (n_cmap + 1u);
    Array<f64> alphamap(alpha_len, 0.0, scratch.allocator());
    if (zero_in_included) {
        for (usize i = 0u; i < included.size(); ++i) {
            const i32 k = included[i];
            if (k >= 0 && as<usize>(k) < n_cmap) {
                alphamap[as<usize>(k)] = alpha_val;
            }
        }
    } else {
        for (usize i = 0u; i < included.size(); ++i) {
            const i32 k = included[i];
            if (k >= 1 && as<usize>(k) <= n_cmap) {
                alphamap[as<usize>(k)] = alpha_val;
            }
        }
    }

    for (usize p = 0u; p < plane; ++p) {
        i32 aidx = labels[p];
        if (aidx < 0) aidx = 0;
        if (as<usize>(aidx) >= alpha_len) aidx = as<i32>(alpha_len - 1u);
        const f64 a = alphamap[as<usize>(aidx)];
        const usize cmap_row = zero_in_included ? as<usize>(aidx)
                                                : ((aidx == 0) ? usize{0u} : as<usize>(aidx - 1));
        for (usize ch = 0u; ch < 3u; ++ch) {
            const f64 apx = a_unit[(a_is_rgb ? (ch * plane) : usize{0u}) + p];
            const f64 cpx = cmap_n_by_3[ch * n_cmap + cmap_row];
            f64 w = keel::round((1.0 - a) * (apx * 255.0) + a * (cpx * 255.0));
            if (w < 0.0) w = 0.0;
            if (w > 255.0) w = 255.0;
            out_rgb_3n[ch * plane + p] = as<u8>(w);
        }
    }
}

void complex_extract_real(ArrayRef<c64> src, MutArrayRef<f64> dst) noexcept {
    const usize n = keel::min(src.size(), dst.size());
    for (usize i = 0u; i < n; ++i) {
        dst[i] = src[i].real();
    }
}

void complex_extract_imag(ArrayRef<c64> src, MutArrayRef<f64> dst) noexcept {
    const usize n = keel::min(src.size(), dst.size());
    for (usize i = 0u; i < n; ++i) {
        dst[i] = src[i].imag();
    }
}

void complex_combine_conv(ArrayRef<f64> rr, ArrayRef<f64> ri, ArrayRef<f64> ir, ArrayRef<f64> ii,
                          MutArrayRef<c64> out) noexcept {
    const usize n = out.size();
    if (rr.size() < n || ri.size() < n || ir.size() < n || ii.size() < n) return;
    for (usize i = 0u; i < n; ++i) {
        out[i] = c64(rr[i] - ii[i], ri[i] + ir[i]);
    }
}

void complex_replace_real(ArrayRef<f64> new_re, ArrayRef<c64> orig, MutArrayRef<c64> out) noexcept {
    const usize n = keel::min(out.size(), keel::min(new_re.size(), orig.size()));
    for (usize i = 0u; i < n; ++i) {
        out[i] = c64(new_re[i], orig[i].imag());
    }
}

void imnoise_gaussian_unit(ArrayRef<f64> unit_in, f64 mean, ArrayRef<f64> normal_noise,
                           MutArrayRef<f64> unit_out) noexcept {
    const usize n = keel::min(unit_out.size(), keel::min(unit_in.size(), normal_noise.size()));
    for (usize i = 0u; i < n; ++i) {
        unit_out[i] = keel::clamp(unit_in[i] + mean + normal_noise[i], 0.0, 1.0);
    }
}

void imnoise_salt_pepper_unit(ArrayRef<f64> unit_in, f64 density, ArrayRef<f64> uniforms,
                              MutArrayRef<f64> unit_out) noexcept {
    const usize n = keel::min(unit_out.size(), keel::min(unit_in.size(), uniforms.size()));
    const f64 half_d = density * 0.5;
    for (usize i = 0u; i < n; ++i) {
        f64 x = unit_in[i];
        const f64 u = uniforms[i];
        if (u < half_d) x = 0.0;
        else if (u < density) x = 1.0;
        unit_out[i] = keel::clamp(x, 0.0, 1.0);
    }
}

void imnoise_salt_pepper_c64(ArrayRef<c64> in, f64 density, ArrayRef<f64> uniforms,
                             MutArrayRef<c64> out) noexcept {
    const usize n = keel::min(out.size(), keel::min(in.size(), uniforms.size()));
    const f64 half_d = density * 0.5;
    for (usize i = 0u; i < n; ++i) {
        c64 z = in[i];
        const f64 u = uniforms[i];
        if (u < half_d) z = c64(0.0, 0.0);
        else if (u < density) z = c64(1.0, 0.0);
        out[i] = z;
    }
}

void imnoise_speckle_unit(ArrayRef<f64> unit_in, ArrayRef<f64> normal_noise,
                          MutArrayRef<f64> unit_out) noexcept {
    const usize n = keel::min(unit_out.size(), keel::min(unit_in.size(), normal_noise.size()));
    for (usize i = 0u; i < n; ++i) {
        const f64 x = unit_in[i];
        unit_out[i] = keel::clamp(x + x * normal_noise[i], 0.0, 1.0);
    }
}

void imnoise_localvar_unit(ArrayRef<f64> unit_in, ArrayRef<f64> local_var,
                           ArrayRef<f64> std_normal, MutArrayRef<f64> unit_out) noexcept {
    const usize n = keel::min(unit_out.size(),
                              keel::min(unit_in.size(), keel::min(local_var.size(), std_normal.size())));
    for (usize i = 0u; i < n; ++i) {
        const f64 v = keel::max(local_var[i], 0.0);
        unit_out[i] = keel::clamp(unit_in[i] + std_normal[i] * keel::sqrt(v), 0.0, 1.0);
    }
}

void imnoise_localvar_interp_unit(ArrayRef<f64> unit_in, ArrayRef<f64> map_intensity,
                                  ArrayRef<f64> map_var, ArrayRef<f64> std_normal,
                                  MutArrayRef<f64> unit_out) noexcept {
    const usize n = keel::min(unit_out.size(), keel::min(unit_in.size(), std_normal.size()));
    const usize m = keel::min(map_intensity.size(), map_var.size());
    if (m == 0u) return;
    for (usize i = 0u; i < n; ++i) {
        const f64 x = unit_in[i];
        f64 v = map_var[0];
        if (m > 1u) {
            if (x <= map_intensity[0]) {
                v = map_var[0];
            } else if (x >= map_intensity[m - 1u]) {
                v = map_var[m - 1u];
            } else {
                for (usize j = 0u; j + 1u < m; ++j) {
                    const f64 x0 = map_intensity[j];
                    const f64 x1 = map_intensity[j + 1u];
                    if (x >= x0 && x <= x1) {
                        const f64 dx = x1 - x0;
                        const f64 t = (dx > 0.0) ? ((x - x0) / dx) : 0.0;
                        v = map_var[j] + t * (map_var[j + 1u] - map_var[j]);
                        break;
                    }
                }
            }
        }
        v = keel::max(v, 0.0);
        unit_out[i] = keel::clamp(x + std_normal[i] * keel::sqrt(v), 0.0, 1.0);
    }
}

void gaussian_filter_pages(VolRef<f64> src, f64 sigma, i32 ksize, bool zero_pad,
                           MutVolRef<f64> dst, Allocator* alloc) {
    const usize H = src.extent(0);
    const usize W = src.extent(1);
    const usize P = src.extent(2);
    const usize plane = H * W;
    if (plane == 0u || P == 0u) return;
    keel::ArenaTemp scratch = keel::get_scratch(alloc);
    for (usize p = 0u; p < P; ++p) {
        const usize base = p * plane;
        keel::discard(gaussian_filter_2d(
            MatRef<f64>(ArrayRef<f64>(src.data() + base, plane), H, W),
            sigma, ksize, zero_pad,
            MutMatRef<f64>(MutArrayRef<f64>(dst.data() + base, plane), H, W),
            scratch.allocator()));
    }
}

void select_by_mask_c64(ArrayRef<c64> base, ArrayRef<c64> masked, ArrayRef<u8> mask,
                        MutArrayRef<c64> out) noexcept {
    const usize n = keel::min(out.size(), keel::min(mask.size(), keel::min(base.size(), masked.size())));
    for (usize i = 0u; i < n; ++i) {
        out[i] = (mask[i] != 0u) ? masked[i] : base[i];
    }
}

void select_by_mask_f64(ArrayRef<f64> base, ArrayRef<f64> masked, ArrayRef<u8> mask,
                        MutArrayRef<f64> out) noexcept {
    const usize n = keel::min(out.size(), keel::min(mask.size(), keel::min(base.size(), masked.size())));
    for (usize i = 0u; i < n; ++i) {
        out[i] = (mask[i] != 0u) ? masked[i] : base[i];
    }
}

bool all_positive_finite_f64(ArrayRef<f64> vals) noexcept {
    for (usize i = 0u; i < vals.size(); ++i) {
        const f64 v = vals[i];
        if (!(v > 0.0) || !keel::is_finite(v)) return false;
    }
    return true;
}

Error crop_or_pad_2d_f64(MatRef<f64> src, MutMatRef<f64> dst) noexcept {
    const usize H = src.rows(), W = src.cols();
    const usize dH = dst.rows(), dW = dst.cols();
    keel::fill(MutArrayRef<f64>(dst.data(), dH * dW), 0.0);
    const usize copyH = keel::min(H, dH);
    const usize copyW = keel::min(W, dW);
    for (usize c = 0u; c < copyW; ++c) {
        keel::copy_n(src.data() + c * H, copyH, dst.data() + c * dH);
    }
    return Error::ok();
}

void count_labels_1based(ArrayRef<i32> labels, usize num_labels, MutArrayRef<usize> counts) noexcept {
    keel::fill(counts, usize{0u});
    for (usize i = 0u; i < labels.size(); ++i) {
        const i32 l = labels[i];
        if (l >= 1 && as<usize>(l) <= num_labels) {
            counts[as<usize>(l) - 1u] += 1u;
        }
    }
}

void scatter_labels_linear_1based(ArrayRef<i32> labels, usize num_labels,
                                  MutArrayRef<f64*> out_ptrs) noexcept {
    for (usize i = 0u; i < labels.size(); ++i) {
        const i32 l = labels[i];
        if (l >= 1 && as<usize>(l) <= num_labels) {
            const usize idx = as<usize>(l) - 1u;
            if (out_ptrs[idx]) {
                *(out_ptrs[idx])++ = as<f64>(i + 1u);
            }
        }
    }
}

bool is_constant_f64(ArrayRef<f64> data) noexcept {
    if (data.empty()) return true;
    const f64 first = data[0];
    if (!keel::is_finite(first)) return false;
    for (usize i = 1u; i < data.size(); ++i) {
        if (data[i] != first) return false;
    }
    return true;
}

} // namespace stem::image
