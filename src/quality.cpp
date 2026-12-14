#include "stem/image.h"

#include "keel/arena.h"
#include "keel/array.h"
#include "keel/math.h"

using namespace keel;

namespace stem::image {

Result<f64> mse(ArrayRef<f64> a, ArrayRef<f64> b) noexcept {
    if (a.empty() || a.size() != b.size()) {
        return ErrorCode::InvalidArgument;
    }
    const usize n = a.size();
    f64 sum = 0.0;
    for (usize i = 0; i < n; ++i) {
        if (keel::is_nan(a[i]) || keel::is_nan(b[i])) {
            return ErrorCode::InvalidArgument;
        }
        const f64 d = a[i] - b[i];
        sum += d * d;
    }
    return sum / as<f64>(n);
}

Result<f64> mse(ArrayRef<c64> a, ArrayRef<c64> b) noexcept {
    if (a.empty() || a.size() != b.size()) {
        return ErrorCode::InvalidArgument;
    }
    const usize n = a.size();
    f64 sum = 0.0;
    for (usize i = 0; i < n; ++i) {
        if (keel::is_nan(a[i].real()) || keel::is_nan(a[i].imag()) ||
            keel::is_nan(b[i].real()) || keel::is_nan(b[i].imag())) {
            return ErrorCode::InvalidArgument;
        }
        const c64 d = a[i] - b[i];
        sum += d.real() * d.real() + d.imag() * d.imag();
    }
    return sum / as<f64>(n);
}

Result<f64> psnr(ArrayRef<f64> a, ArrayRef<f64> b, f64 peak) noexcept {
    if (!(peak > 0.0) || !keel::is_finite(peak)) {
        return ErrorCode::InvalidArgument;
    }
    KEEL_TRY_ASSIGN(const f64 m, mse(a, b));
    if (m == 0.0) return Limits<f64>::infinity();
    return 10.0 * keel::log10((peak * peak) / m);
}

f64 mean2(ArrayRef<f64> img) noexcept {
    const usize n = img.size();
    if (n == 0) return Limits<f64>::quiet_nan();
    f64 s = 0.0;
    for (usize i = 0; i < n; ++i) {
        s += img[i];
    }
    return s / as<f64>(n);
}

f64 std2(ArrayRef<f64> img) noexcept {
    const usize n = img.size();
    if (n == 0) return Limits<f64>::quiet_nan();
    if (n == 1) return 0.0;
    const f64 mu = mean2(img);
    f64 v = 0.0;
    for (usize i = 0; i < n; ++i) {
        const f64 d = img[i] - mu;
        v += d * d;
    }
    return keel::sqrt(v / as<f64>(n - 1));
}

Error gaussian_kernel_2d(f64 sigma, MutMatRef<f64> out) noexcept {
    if (out.empty() || !(sigma > 0.0) || !keel::is_finite(sigma)) {
        return Error{ErrorCode::InvalidArgument, 0};
    }
    const usize height = out.rows();
    const usize width = out.cols();
    const usize total = out.size();
    f64* out_col_major = out.data();

    const f64 cy = 0.5 * as<f64>(height - 1);
    const f64 cx = 0.5 * as<f64>(width - 1);
    const f64 inv_2s2 = 1.0 / (2.0 * sigma * sigma);
    f64 sum = 0.0;
    for (usize c = 0; c < width; ++c) {
        const f64 dx = as<f64>(c) - cx;
        for (usize r = 0; r < height; ++r) {
            const f64 dy = as<f64>(r) - cy;
            const f64 v = keel::exp(-(dx * dx + dy * dy) * inv_2s2);
            out_col_major[c * height + r] = v;
            sum += v;
        }
    }
    if (sum > 0.0) {
        const f64 inv_sum = 1.0 / sum;
        for (usize i = 0; i < total; ++i) {
            out_col_major[i] *= inv_sum;
        }
    }
    return Error::ok();
}

Error correlate_2d_replicate(MatRef<f64> img, MatRef<f64> kernel, MutMatRef<f64> out) noexcept {
    if (img.empty() || kernel.empty() || out.rows() != img.rows() || out.cols() != img.cols()) {
        return Error{ErrorCode::InvalidArgument, 0};
    }
    const usize height = img.rows();
    const usize width = img.cols();
    const usize kh = kernel.rows();
    const usize kw = kernel.cols();
    const f64* img_col_major = img.data();
    const f64* kernel_col_major = kernel.data();
    f64* out_col_major = out.data();

    const i64 h_i = as<i64>(height);
    const i64 w_i = as<i64>(width);
    const i64 cy = as<i64>(kh / 2);
    const i64 cx = as<i64>(kw / 2);

    for (usize c = 0; c < width; ++c) {
        for (usize r = 0; r < height; ++r) {
            f64 acc = 0.0;
            for (usize kc = 0; kc < kw; ++kc) {
                i64 sc = as<i64>(c) + as<i64>(kc) - cx;
                if (sc < 0) sc = 0;
                else if (sc >= w_i) sc = w_i - 1;
                const usize sc_u = as<usize>(sc);
                const usize k_col_off = kc * kh;
                const usize s_col_off = sc_u * height;
                for (usize kr = 0; kr < kh; ++kr) {
                    i64 sr = as<i64>(r) + as<i64>(kr) - cy;
                    if (sr < 0) sr = 0;
                    else if (sr >= h_i) sr = h_i - 1;
                    acc += img_col_major[s_col_off + as<usize>(sr)] *
                           kernel_col_major[k_col_off + kr];
                }
            }
            out_col_major[c * height + r] = acc;
        }
    }
    return Error::ok();
}

Result<f64> ssim(MatRef<f64> a, MatRef<f64> b, f64 dynamic_range, Allocator* alloc) {
    if (!(dynamic_range > 0.0) || !keel::is_finite(dynamic_range) || a.empty() ||
        b.rows() != a.rows() || b.cols() != a.cols()) {
        return ErrorCode::InvalidArgument;
    }
    const usize height = a.rows();
    const usize width = a.cols();
    const usize total = a.size();

    f64 kernel_buf[11 * 11]{};
    KEEL_TRY(gaussian_kernel_2d(1.5, MutMatRef<f64>(MutArrayRef<f64>(kernel_buf, 121u), 11u, 11u)));
    const MatRef<f64> kernel_view(ArrayRef<f64>(kernel_buf, 121u), 11u, 11u);

    ArenaTemp scratch = keel::get_scratch(alloc);
    Array<f64> mu_a(total, scratch.allocator());
    Array<f64> mu_b(total, scratch.allocator());
    Array<f64> aa(total, scratch.allocator());
    Array<f64> bb(total, scratch.allocator());
    Array<f64> ab(total, scratch.allocator());
    Array<f64> sa2(total, scratch.allocator());
    Array<f64> sb2(total, scratch.allocator());
    Array<f64> sab(total, scratch.allocator());

    KEEL_TRY(correlate_2d_replicate(a, kernel_view, MutMatRef<f64>(mu_a.as_mut_ref(), height, width)));
    KEEL_TRY(correlate_2d_replicate(b, kernel_view, MutMatRef<f64>(mu_b.as_mut_ref(), height, width)));

    const f64* a_ptr = a.data();
    const f64* b_ptr = b.data();
    for (usize i = 0; i < total; ++i) {
        const f64 av = a_ptr[i];
        const f64 bv = b_ptr[i];
        aa[i] = av * av;
        bb[i] = bv * bv;
        ab[i] = av * bv;
    }

    KEEL_TRY(correlate_2d_replicate(MatRef<f64>(aa.as_ref(), height, width), kernel_view,
                                    MutMatRef<f64>(sa2.as_mut_ref(), height, width)));
    KEEL_TRY(correlate_2d_replicate(MatRef<f64>(bb.as_ref(), height, width), kernel_view,
                                    MutMatRef<f64>(sb2.as_mut_ref(), height, width)));
    KEEL_TRY(correlate_2d_replicate(MatRef<f64>(ab.as_ref(), height, width), kernel_view,
                                    MutMatRef<f64>(sab.as_mut_ref(), height, width)));

    constexpr f64 k1 = 0.01;
    constexpr f64 k2 = 0.03;
    const f64 c1 = (k1 * dynamic_range) * (k1 * dynamic_range);
    const f64 c2 = (k2 * dynamic_range) * (k2 * dynamic_range);

    f64 sum = 0.0;
    usize cnt = 0;
    for (usize i = 0; i < total; ++i) {
        const f64 ma = mu_a[i];
        const f64 mb = mu_b[i];
        const f64 va = keel::max(0.0, sa2[i] - ma * ma);
        const f64 vb = keel::max(0.0, sb2[i] - mb * mb);
        const f64 cov = sab[i] - ma * mb;

        const f64 num = (2.0 * ma * mb + c1) * (2.0 * cov + c2);
        const f64 den = (ma * ma + mb * mb + c1) * (va + vb + c2);
        if (den > 0.0) {
            sum += num / den;
            ++cnt;
        }
    }
    return (cnt > 0) ? (sum / as<f64>(cnt)) : 1.0;
}

f64 corr2(ArrayRef<f64> a, ArrayRef<f64> b) noexcept {
    const usize n = a.size();
    if (n == 0u || b.size() != n) return Limits<f64>::quiet_nan();
    f64 sa = 0.0;
    f64 sb = 0.0;
    for (usize i = 0u; i < n; ++i) {
        sa += a[i];
        sb += b[i];
    }
    const f64 ma = sa / as<f64>(n);
    const f64 mb = sb / as<f64>(n);
    f64 cov = 0.0;
    f64 va = 0.0;
    f64 vb = 0.0;
    for (usize i = 0u; i < n; ++i) {
        const f64 da = a[i] - ma;
        const f64 db = b[i] - mb;
        cov += da * db;
        va += da * da;
        vb += db * db;
    }
    const f64 denom = keel::sqrt(va * vb);
    if (!(denom > 0.0)) return Limits<f64>::quiet_nan();
    return cov / denom;
}

namespace {

Array<f64> default_msssim_weights(i32 n, Allocator* alloc) {
    if (n < 1) n = 1;
    Array<f64> w(as<usize>(n), 0.0, alloc);
    if (n == 1) {
        w[0] = 1.0;
        return w;
    }
    const f64 half = as<f64>(n - 1) * 0.5;
    f64 s = 0.0;
    for (i32 i = 0; i < n; ++i) {
        const f64 x = as<f64>(i) - half;
        w[as<usize>(i)] = keel::exp(-0.5 * x * x);
        s += w[as<usize>(i)];
    }
    for (usize i = 0u; i < w.size(); ++i) w[i] /= s;
    return w;
}

inline usize clamp_idx(i64 idx, usize n) noexcept {
    if (idx < 0) return 0u;
    if (idx >= as<i64>(n)) return n - 1u;
    return as<usize>(idx);
}

template <typename Real>
Array<Real> build_gauss_kernel_1d_t(f64 sigma, Allocator* alloc) {
    const i32 fsz_i = 2 * as<i32>(keel::ceil(sigma * 3.0)) + 1;
    const usize fsz = as<usize>(fsz_i);
    Array<Real> gk1d(fsz, as<Real>(0.0), alloc);
    const f64 half = as<f64>(fsz_i - 1) * 0.5;
    f64 ks = 0.0;
    for (i32 i = 0; i < fsz_i; ++i) {
        const f64 x = (as<f64>(i) - half) / sigma;
        const f64 w = keel::exp(-0.5 * x * x);
        gk1d[as<usize>(i)] = as<Real>(w);
        ks += w;
    }
    const f64 inv = (ks > 0.0) ? (1.0 / ks) : 1.0;
    for (usize i = 0u; i < fsz; ++i) {
        gk1d[i] = as<Real>(as<f64>(gk1d[i]) * inv);
    }
    return gk1d;
}

template <typename Real>
void gauss2d_separable_t(const Real* in, usize h, usize w, ArrayRef<Real> k, Real* tmp,
                         Real* out) noexcept {
    const i32 kn = as<i32>(k.size());
    const i32 half = kn / 2;
    for (usize c = 0u; c < w; ++c) {
        for (usize r = 0u; r < h; ++r) {
            Real s = as<Real>(0.0);
            for (i32 j = -half; j <= half; ++j) {
                const usize rr = clamp_idx(as<i64>(r) + j, h);
                s += k[as<usize>(j + half)] * in[c * h + rr];
            }
            tmp[c * h + r] = s;
        }
    }
    for (usize c = 0u; c < w; ++c) {
        for (usize r = 0u; r < h; ++r) {
            Real s = as<Real>(0.0);
            for (i32 j = -half; j <= half; ++j) {
                const usize cc = clamp_idx(as<i64>(c) + j, w);
                s += k[as<usize>(j + half)] * tmp[cc * h + r];
            }
            out[c * h + r] = s;
        }
    }
}

template <typename Real>
void compute_ssim_terms_t(ArrayRef<Real> mu_a, ArrayRef<Real> mu_b, ArrayRef<Real> sa2,
                          ArrayRef<Real> sb2, ArrayRef<Real> sab, Real c1, Real c2,
                          bool include_luminance, MutArrayRef<Real> out) noexcept {
    const usize total = out.size();
    const Real zero = as<Real>(0.0);
    const Real one = as<Real>(1.0);
    const Real two = as<Real>(2.0);
    for (usize i = 0u; i < total; ++i) {
        const Real mua = mu_a[i];
        const Real mub = mu_b[i];
        const Real mu_xy = mua * mub;
        const Real mux2 = mua * mua;
        const Real muy2 = mub * mub;
        const Real vx = keel::max(zero, sa2[i] - mux2);
        const Real vy = keel::max(zero, sb2[i] - muy2);
        const Real cov = sab[i] - mu_xy;
        const Real num2 = two * cov + c2;
        const Real den2 = vx + vy + c2;
        Real m = one;
        if (include_luminance) {
            const Real num1 = two * mu_xy + c1;
            const Real den1 = mux2 + muy2 + c1;
            m = (den1 != zero && den2 != zero) ? ((num1 * num2) / (den1 * den2)) : one;
        } else {
            m = (den2 != zero) ? (num2 / den2) : one;
        }
        if (m > one) m = one;
        out[i] = m;
    }
}

void compute_ssim_terms(ArrayRef<f64> mu_a, ArrayRef<f64> mu_b, ArrayRef<f64> sa2,
                        ArrayRef<f64> sb2, ArrayRef<f64> sab, f64 c1, f64 c2,
                        bool include_luminance, MutArrayRef<f64> out) noexcept {
    compute_ssim_terms_t<f64>(mu_a, mu_b, sa2, sb2, sab, c1, c2, include_luminance, out);
}

void gauss3d_separable(const f64* in, usize h, usize w, usize d, ArrayRef<f64> k, f64* tmp1,
                       f64* tmp2, f64* out) noexcept {
    const i32 kn = as<i32>(k.size());
    const i32 half = kn / 2;
    const usize plane = h * w;
    for (usize z = 0u; z < d; ++z) {
        for (usize c = 0u; c < w; ++c) {
            for (usize r = 0u; r < h; ++r) {
                f64 s = 0.0;
                for (i32 j = -half; j <= half; ++j) {
                    const usize rr = clamp_idx(as<i64>(r) + j, h);
                    s += k[as<usize>(j + half)] * in[z * plane + c * h + rr];
                }
                tmp1[z * plane + c * h + r] = s;
            }
        }
    }
    for (usize z = 0u; z < d; ++z) {
        for (usize c = 0u; c < w; ++c) {
            for (usize r = 0u; r < h; ++r) {
                f64 s = 0.0;
                for (i32 j = -half; j <= half; ++j) {
                    const usize cc = clamp_idx(as<i64>(c) + j, w);
                    s += k[as<usize>(j + half)] * tmp1[z * plane + cc * h + r];
                }
                tmp2[z * plane + c * h + r] = s;
            }
        }
    }
    for (usize z = 0u; z < d; ++z) {
        for (usize c = 0u; c < w; ++c) {
            for (usize r = 0u; r < h; ++r) {
                f64 s = 0.0;
                for (i32 j = -half; j <= half; ++j) {
                    const usize zz = clamp_idx(as<i64>(z) + j, d);
                    s += k[as<usize>(j + half)] * tmp2[zz * plane + c * h + r];
                }
                out[z * plane + c * h + r] = s;
            }
        }
    }
}

template <typename Real, typename MapT>
Result<Real> multissim_2d_impl(MatRef<Real> a, MatRef<Real> b, i32 num_scales,
                               ArrayRef<f64> scale_weights, f64 sigma, f64 dynamic_range,
                               Array<MapT>* out_maps, Allocator* alloc) {
    if (num_scales < 1 || !keel::is_finite(sigma) || !(sigma > 0.0) || !(dynamic_range > 0.0) ||
        a.empty() || a.rows() != b.rows() || a.cols() != b.cols()) {
        return ErrorCode::InvalidArgument;
    }
    usize th = a.rows();
    usize tw = a.cols();
    for (i32 s = 1; s < num_scales; ++s) {
        if (th <= 1u || tw <= 1u) return ErrorCode::InvalidArgument;
        th = (th + 1u) / 2u;
        tw = (tw + 1u) / 2u;
    }

    ArenaTemp scratch = get_scratch(alloc);
    Allocator* const sa = scratch.allocator();

    Array<f64> sw = scale_weights.empty() ? default_msssim_weights(num_scales, sa)
                                          : Array<f64>(scale_weights, sa);
    if (as<i32>(sw.size()) != num_scales) return ErrorCode::InvalidArgument;
    f64 sw_sum = 0.0;
    for (usize i = 0u; i < sw.size(); ++i) {
        if (sw[i] < 0.0) return ErrorCode::InvalidArgument;
        sw_sum += sw[i];
    }
    if (!(sw_sum > 0.0)) return ErrorCode::InvalidArgument;
    for (usize i = 0u; i < sw.size(); ++i) sw[i] /= sw_sum;

    const Array<Real> gk1d = build_gauss_kernel_1d_t<Real>(sigma, sa);
    const Real c1 = as<Real>((0.01 * dynamic_range) * (0.01 * dynamic_range));
    const Real c2 = as<Real>((0.03 * dynamic_range) * (0.03 * dynamic_range));

    usize cur_h = a.rows();
    usize cur_w = a.cols();
    Array<Real> cur_a(a.flat(), sa);
    Array<Real> cur_b(b.flat(), sa);

    if (out_maps) out_maps->clear();

    f64 total_log_score = 0.0;
    bool has_log = true;
    f64 total_score = 1.0;

    for (i32 sc = 0; sc < num_scales; ++sc) {
        const bool last = (sc == num_scales - 1);
        const usize n_px = cur_h * cur_w;

        Array<Real> tmp(n_px, as<Real>(0.0), sa);
        Array<Real> mu_a(n_px, as<Real>(0.0), sa);
        Array<Real> mu_b(n_px, as<Real>(0.0), sa);
        Array<Real> aa(n_px, as<Real>(0.0), sa);
        Array<Real> bb(n_px, as<Real>(0.0), sa);
        Array<Real> ab(n_px, as<Real>(0.0), sa);
        Array<Real> sa2(n_px, as<Real>(0.0), sa);
        Array<Real> sb2(n_px, as<Real>(0.0), sa);
        Array<Real> sab(n_px, as<Real>(0.0), sa);
        Array<Real> smap(n_px, as<Real>(0.0), alloc);

        for (usize i = 0u; i < n_px; ++i) {
            aa[i] = cur_a[i] * cur_a[i];
            bb[i] = cur_b[i] * cur_b[i];
            ab[i] = cur_a[i] * cur_b[i];
        }
        gauss2d_separable_t(cur_a.data(), cur_h, cur_w, gk1d.as_ref(), tmp.data(), mu_a.data());
        gauss2d_separable_t(cur_b.data(), cur_h, cur_w, gk1d.as_ref(), tmp.data(), mu_b.data());
        gauss2d_separable_t(aa.data(), cur_h, cur_w, gk1d.as_ref(), tmp.data(), sa2.data());
        gauss2d_separable_t(bb.data(), cur_h, cur_w, gk1d.as_ref(), tmp.data(), sb2.data());
        gauss2d_separable_t(ab.data(), cur_h, cur_w, gk1d.as_ref(), tmp.data(), sab.data());

        compute_ssim_terms_t<Real>(mu_a.as_ref(), mu_b.as_ref(), sa2.as_ref(), sb2.as_ref(),
                                   sab.as_ref(), c1, c2, last, smap.as_mut_ref());

        f64 sum_map = 0.0;
        for (usize i = 0u; i < n_px; ++i) sum_map += as<f64>(smap[i]);
        const f64 mean_map = sum_map / as<f64>(n_px);
        const f64 exp_w = sw[as<usize>(sc)];
        const f64 base = (exp_w != keel::floor(exp_w) && mean_map < 0.0) ? 0.0 : mean_map;
        total_score *= keel::pow(base, exp_w);
        if (mean_map > 0.0) {
            total_log_score += exp_w * keel::log(mean_map);
        } else {
            has_log = false;
        }
        if (out_maps) {
            MapT item(alloc);
            item.height = cur_h;
            item.width = cur_w;
            item.data = keel::move(smap);
            out_maps->push_back(keel::move(item));
        }
        if (!last) {
            const usize next_h = (cur_h + 1u) / 2u;
            const usize next_w = (cur_w + 1u) / 2u;
            Array<Real> next_a(next_h * next_w, as<Real>(0.0), sa);
            Array<Real> next_b(next_h * next_w, as<Real>(0.0), sa);
            const Real quarter = as<Real>(0.25);
            for (usize c = 0u; c < next_w; ++c) {
                const usize c0 = c * 2u;
                const usize c1_i = (c0 + 1u < cur_w) ? (c0 + 1u) : (cur_w - 1u);
                for (usize r = 0u; r < next_h; ++r) {
                    const usize r0 = r * 2u;
                    const usize r1_i = (r0 + 1u < cur_h) ? (r0 + 1u) : (cur_h - 1u);
                    next_a[c * next_h + r] =
                        quarter * (cur_a[c0 * cur_h + r0] + cur_a[c0 * cur_h + r1_i] +
                                   cur_a[c1_i * cur_h + r0] + cur_a[c1_i * cur_h + r1_i]);
                    next_b[c * next_h + r] =
                        quarter * (cur_b[c0 * cur_h + r0] + cur_b[c0 * cur_h + r1_i] +
                                   cur_b[c1_i * cur_h + r0] + cur_b[c1_i * cur_h + r1_i]);
                }
            }
            cur_h = next_h;
            cur_w = next_w;
            cur_a = keel::move(next_a);
            cur_b = keel::move(next_b);
        }
    }
    return as<Real>(has_log ? keel::exp(total_log_score) : total_score);
}

} // namespace

Result<f64> ssim_nd(VolRef<f64> a, VolRef<f64> b, bool is_3d, const SsimOptions& opts,
                    MutVolRef<f64> out_map, Allocator* alloc) {
    if (!(opts.radius > 0.0) || !keel::is_finite(opts.radius) ||
        !(opts.dynamic_range > 0.0) || !keel::is_finite(opts.dynamic_range) || a.empty() ||
        a.extent(0) != b.extent(0) || a.extent(1) != b.extent(1) || a.extent(2) != b.extent(2)) {
        return ErrorCode::InvalidArgument;
    }
    for (usize k = 0u; k < 3u; ++k) {
        if (!keel::is_finite(opts.exponents[k]) || opts.exponents[k] < 0.0) {
            return ErrorCode::InvalidArgument;
        }
        if (opts.use_custom_consts && (!keel::is_finite(opts.reg[k]) || opts.reg[k] < 0.0)) {
            return ErrorCode::InvalidArgument;
        }
    }
    const usize h = a.extent(0);
    const usize w = a.extent(1);
    const usize d = is_3d ? a.extent(2) : 1u;
    const usize total = a.size();
    if (!out_map.empty() && (out_map.extent(0) != a.extent(0) || out_map.extent(1) != a.extent(1) ||
                             out_map.extent(2) != a.extent(2))) {
        return ErrorCode::InvalidArgument;
    }

    ArenaTemp scratch = get_scratch(alloc);
    Allocator* const sa = scratch.allocator();
    const Array<f64> gk1d = build_gauss_kernel_1d_t<f64>(opts.radius, sa);

    Array<f64> tmp1(total, 0.0, sa);
    Array<f64> tmp2(is_3d ? total : 0u, 0.0, sa);
    Array<f64> mu_a(total, 0.0, sa);
    Array<f64> mu_b(total, 0.0, sa);
    Array<f64> aa(total, 0.0, sa);
    Array<f64> bb(total, 0.0, sa);
    Array<f64> ab(total, 0.0, sa);
    Array<f64> sa2(total, 0.0, sa);
    Array<f64> sb2(total, 0.0, sa);
    Array<f64> sab(total, 0.0, sa);

    const f64* ap = a.data();
    const f64* bp = b.data();
    for (usize i = 0u; i < total; ++i) {
        aa[i] = ap[i] * ap[i];
        bb[i] = bp[i] * bp[i];
        ab[i] = ap[i] * bp[i];
    }

    auto smooth = [&](const f64* src, f64* dst) noexcept {
        if (is_3d) {
            gauss3d_separable(src, h, w, d, gk1d.as_ref(), tmp1.data(), tmp2.data(), dst);
        } else {
            gauss2d_separable_t(src, h, w, gk1d.as_ref(), tmp1.data(), dst);
        }
    };
    smooth(ap, mu_a.data());
    smooth(bp, mu_b.data());
    smooth(aa.data(), sa2.data());
    smooth(bb.data(), sb2.data());
    smooth(ab.data(), sab.data());

    const f64 c1 = opts.use_custom_consts ? opts.reg[0] : (0.01 * opts.dynamic_range) * (0.01 * opts.dynamic_range);
    const f64 c2 = opts.use_custom_consts ? opts.reg[1] : (0.03 * opts.dynamic_range) * (0.03 * opts.dynamic_range);
    const f64 c3 = opts.use_custom_consts ? opts.reg[2] : (0.5 * c2);
    const f64 e0 = opts.exponents[0];
    const f64 e1 = opts.exponents[1];
    const f64 e2 = opts.exponents[2];
    const bool unit_exp = (e0 == 1.0 && e1 == 1.0 && e2 == 1.0 && (!opts.use_custom_consts || c3 == 0.5 * c2));

    f64* map_ptr = out_map.empty() ? nullptr : out_map.data();
    f64 sum = 0.0;
    for (usize i = 0u; i < total; ++i) {
        const f64 ma = mu_a[i];
        const f64 mb = mu_b[i];
        const f64 ma2 = ma * ma;
        const f64 mb2 = mb * mb;
        const f64 va = keel::max(0.0, sa2[i] - ma2);
        const f64 vb = keel::max(0.0, sb2[i] - mb2);
        const f64 cov = sab[i] - ma * mb;
        f64 val = 1.0;
        if (unit_exp) {
            const f64 den = (ma2 + mb2 + c1) * (va + vb + c2);
            if (den > 0.0) val = ((2.0 * ma * mb + c1) * (2.0 * cov + c2)) / den;
        } else {
            const f64 sa_v = keel::sqrt(va);
            const f64 sb_v = keel::sqrt(vb);
            const f64 d1 = ma2 + mb2 + c1;
            const f64 d2 = va + vb + c2;
            const f64 d3 = sa_v * sb_v + c3;
            const f64 l = (e0 == 0.0 || d1 == 0.0) ? 1.0 : keel::pow((2.0 * ma * mb + c1) / d1, e0);
            const f64 c = (e1 == 0.0 || d2 == 0.0) ? 1.0 : keel::pow((2.0 * sa_v * sb_v + c2) / d2, e1);
            const f64 sraw = (d3 > 0.0) ? ((cov + c3) / d3) : 1.0;
            const f64 s = (e2 == 0.0) ? 1.0 : ((e2 == 1.0) ? sraw : keel::pow(keel::max(0.0, sraw), e2));
            val = l * c * s;
        }
        if (map_ptr) map_ptr[i] = val;
        sum += val;
    }
    return sum / as<f64>(total);
}

Result<f64> multissim_2d(MatRef<f64> a, MatRef<f64> b, i32 num_scales, ArrayRef<f64> scale_weights,
                         f64 sigma, f64 dynamic_range, Array<MultiSsimScaleMap2D>* out_maps,
                         Allocator* alloc) {
    return multissim_2d_impl<f64, MultiSsimScaleMap2D>(a, b, num_scales, scale_weights, sigma,
                                                      dynamic_range, out_maps, alloc);
}

Result<f32> multissim_2d_f32(MatRef<f32> a, MatRef<f32> b, i32 num_scales,
                             ArrayRef<f64> scale_weights, f64 sigma, f64 dynamic_range,
                             Array<MultiSsimScaleMap2DF32>* out_maps, Allocator* alloc) {
    return multissim_2d_impl<f32, MultiSsimScaleMap2DF32>(a, b, num_scales, scale_weights, sigma,
                                                         dynamic_range, out_maps, alloc);
}

Result<f64> multissim_3d(VolRef<f64> a, VolRef<f64> b, i32 num_scales, ArrayRef<f64> scale_weights,
                         f64 sigma, f64 dynamic_range, Array<MultiSsimScaleMap3D>* out_maps,
                         Allocator* alloc) {
    if (num_scales < 1 || !keel::is_finite(sigma) || !(sigma > 0.0) || !(dynamic_range > 0.0) ||
        a.empty() || a.extent(0) != b.extent(0) || a.extent(1) != b.extent(1) ||
        a.extent(2) != b.extent(2)) {
        return ErrorCode::InvalidArgument;
    }
    usize th = a.extent(0);
    usize tw = a.extent(1);
    usize td = a.extent(2);
    for (i32 s = 1; s < num_scales; ++s) {
        if (th <= 1u || tw <= 1u || td <= 1u) return ErrorCode::InvalidArgument;
        th = (th + 1u) / 2u;
        tw = (tw + 1u) / 2u;
        td = (td + 1u) / 2u;
    }

    ArenaTemp scratch = get_scratch(alloc);
    Allocator* const sa = scratch.allocator();

    Array<f64> sw = scale_weights.empty() ? default_msssim_weights(num_scales, sa)
                                          : Array<f64>(scale_weights, sa);
    if (as<i32>(sw.size()) != num_scales) return ErrorCode::InvalidArgument;
    f64 sw_sum = 0.0;
    for (usize i = 0u; i < sw.size(); ++i) {
        if (sw[i] < 0.0) return ErrorCode::InvalidArgument;
        sw_sum += sw[i];
    }
    if (!(sw_sum > 0.0)) return ErrorCode::InvalidArgument;
    for (usize i = 0u; i < sw.size(); ++i) sw[i] /= sw_sum;

    const i32 fsz_i = 2 * as<i32>(keel::ceil(sigma * 3.0)) + 1;
    const usize fsz = as<usize>(fsz_i);
    Array<f64> gk1d(fsz, 0.0, sa);
    const f64 half = as<f64>(fsz_i - 1) * 0.5;
    f64 ks = 0.0;
    for (i32 i = 0; i < fsz_i; ++i) {
        const f64 x = (as<f64>(i) - half) / sigma;
        gk1d[as<usize>(i)] = keel::exp(-0.5 * x * x);
        ks += gk1d[as<usize>(i)];
    }
    for (usize i = 0u; i < fsz; ++i) gk1d[i] /= ks;

    const f64 c1 = (0.01 * dynamic_range) * (0.01 * dynamic_range);
    const f64 c2 = (0.03 * dynamic_range) * (0.03 * dynamic_range);

    usize cur_h = a.extent(0);
    usize cur_w = a.extent(1);
    usize cur_d = a.extent(2);
    Array<f64> cur_a(a.flat(), sa);
    Array<f64> cur_b(b.flat(), sa);

    if (out_maps) out_maps->clear();

    f64 total_log_score = 0.0;
    bool has_log = true;
    f64 total_score = 1.0;

    for (i32 sc = 0; sc < num_scales; ++sc) {
        const bool last = (sc == num_scales - 1);
        const usize n_px = cur_h * cur_w * cur_d;

        Array<f64> tmp1(n_px, 0.0, sa);
        Array<f64> tmp2(n_px, 0.0, sa);
        Array<f64> mu_a(n_px, 0.0, sa);
        Array<f64> mu_b(n_px, 0.0, sa);
        Array<f64> aa(n_px, 0.0, sa);
        Array<f64> bb(n_px, 0.0, sa);
        Array<f64> ab(n_px, 0.0, sa);
        Array<f64> sa2(n_px, 0.0, sa);
        Array<f64> sb2(n_px, 0.0, sa);
        Array<f64> sab(n_px, 0.0, sa);
        Array<f64> smap(n_px, 0.0, alloc);

        for (usize i = 0u; i < n_px; ++i) {
            aa[i] = cur_a[i] * cur_a[i];
            bb[i] = cur_b[i] * cur_b[i];
            ab[i] = cur_a[i] * cur_b[i];
        }
        gauss3d_separable(cur_a.data(), cur_h, cur_w, cur_d, gk1d.as_ref(), tmp1.data(),
                          tmp2.data(), mu_a.data());
        gauss3d_separable(cur_b.data(), cur_h, cur_w, cur_d, gk1d.as_ref(), tmp1.data(),
                          tmp2.data(), mu_b.data());
        gauss3d_separable(aa.data(), cur_h, cur_w, cur_d, gk1d.as_ref(), tmp1.data(), tmp2.data(),
                          sa2.data());
        gauss3d_separable(bb.data(), cur_h, cur_w, cur_d, gk1d.as_ref(), tmp1.data(), tmp2.data(),
                          sb2.data());
        gauss3d_separable(ab.data(), cur_h, cur_w, cur_d, gk1d.as_ref(), tmp1.data(), tmp2.data(),
                          sab.data());

        compute_ssim_terms(mu_a.as_ref(), mu_b.as_ref(), sa2.as_ref(), sb2.as_ref(), sab.as_ref(),
                           c1, c2, last, smap.as_mut_ref());

        const f64 mean_map = mean2(smap.as_ref());
        const f64 exp_w = sw[as<usize>(sc)];
        const f64 base = (exp_w != keel::floor(exp_w) && mean_map < 0.0) ? 0.0 : mean_map;
        total_score *= keel::pow(base, exp_w);
        if (mean_map > 0.0) {
            total_log_score += exp_w * keel::log(mean_map);
        } else {
            has_log = false;
        }
        if (out_maps) {
            MultiSsimScaleMap3D item(alloc);
            item.height = cur_h;
            item.width = cur_w;
            item.depth = cur_d;
            item.data = keel::move(smap);
            out_maps->push_back(keel::move(item));
        }
        if (!last) {
            const usize next_h = (cur_h + 1u) / 2u;
            const usize next_w = (cur_w + 1u) / 2u;
            const usize next_d = (cur_d + 1u) / 2u;
            const usize cur_plane = cur_h * cur_w;
            const usize next_plane = next_h * next_w;
            Array<f64> next_a(next_plane * next_d, 0.0, sa);
            Array<f64> next_b(next_plane * next_d, 0.0, sa);
            for (usize z = 0u; z < next_d; ++z) {
                const usize z0 = z * 2u;
                const usize z1 = (z0 + 1u < cur_d) ? (z0 + 1u) : (cur_d - 1u);
                for (usize c = 0u; c < next_w; ++c) {
                    const usize c0 = c * 2u;
                    const usize c1_i = (c0 + 1u < cur_w) ? (c0 + 1u) : (cur_w - 1u);
                    for (usize r = 0u; r < next_h; ++r) {
                        const usize r0 = r * 2u;
                        const usize r1_i = (r0 + 1u < cur_h) ? (r0 + 1u) : (cur_h - 1u);
                        auto box8 = [&](const Array<f64>& v) {
                            return 0.125 *
                                   (v[z0 * cur_plane + c0 * cur_h + r0] +
                                    v[z0 * cur_plane + c0 * cur_h + r1_i] +
                                    v[z0 * cur_plane + c1_i * cur_h + r0] +
                                    v[z0 * cur_plane + c1_i * cur_h + r1_i] +
                                    v[z1 * cur_plane + c0 * cur_h + r0] +
                                    v[z1 * cur_plane + c0 * cur_h + r1_i] +
                                    v[z1 * cur_plane + c1_i * cur_h + r0] +
                                    v[z1 * cur_plane + c1_i * cur_h + r1_i]);
                        };
                        next_a[z * next_plane + c * next_h + r] = box8(cur_a);
                        next_b[z * next_plane + c * next_h + r] = box8(cur_b);
                    }
                }
            }
            cur_h = next_h;
            cur_w = next_w;
            cur_d = next_d;
            cur_a = keel::move(next_a);
            cur_b = keel::move(next_b);
        }
    }
    return has_log ? keel::exp(total_log_score) : total_score;
}

} // namespace stem::image
