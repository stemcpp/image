#include "stem/image.h"

#include "keel/algo.h"
#include "keel/arena.h"
#include "keel/math.h"

using namespace keel;

namespace stem::image {

namespace {

inline i32 clamp_idx(i32 i, i32 n) noexcept {
    if (i < 0) return 0;
    if (i >= n) return n - 1;
    return i;
}

inline i32 sym_half_idx(i32 i, i32 n) noexcept {
    if (n <= 1) return 0;
    const i32 cycle = 2 * n;
    i32 m = ((i % cycle) + cycle) % cycle;
    if (m >= n) m = cycle - 1 - m;
    return m;
}

inline usize mirror_no_edge(usize i, usize n) noexcept {
    if (n <= 1) return 0;
    if (i < n) return i;
    const usize period = 2 * n - 2;
    const usize k = (period > 0) ? (i % period) : 0;
    return (k < n) ? k : (period - k);
}

void clip_histogram(f64* hist, i32 nbins, f64 clip_limit) noexcept {
    f64 total_excess = 0.0;
    for (i32 b = 0; b < nbins; ++b) {
        if (hist[b] > clip_limit) total_excess += hist[b] - clip_limit;
    }

    const f64 avg_incr = keel::floor(total_excess / as<f64>(nbins));
    const f64 upper_limit = clip_limit - avg_incr;
    for (i32 k = 0; k < nbins; ++k) {
        if (hist[k] > clip_limit) {
            hist[k] = clip_limit;
        } else if (hist[k] > upper_limit) {
            total_excess -= (clip_limit - hist[k]);
            hist[k] = clip_limit;
        } else {
            total_excess -= avg_incr;
            hist[k] += avg_incr;
        }
    }

    i32 k = 0;
    i32 stale = 0;
    while (total_excess > 0.0) {
        const f64 before = total_excess;
        i32 step = as<i32>(keel::floor(as<f64>(nbins) / total_excess));
        if (step < 1) step = 1;
        for (i32 m = k; m < nbins; m += step) {
            if (hist[m] < clip_limit) {
                const f64 add = min(1.0, min(total_excess, clip_limit - hist[m]));
                hist[m] += add;
                total_excess -= add;
                if (total_excess <= 0.0) break;
            }
        }
        if (total_excess >= before) {
            if (++stale >= nbins) break;
        } else {
            stale = 0;
        }
        if (++k >= nbins) k = 0;
    }
}

f64 map_probability(f64 p, ClaheDistribution dist, f64 alpha, f64 out_min, f64 out_max) noexcept {
    const f64 span = out_max - out_min;
    constexpr f64 kEps = Limits<f64>::kEpsilon;
    switch (dist) {
        case ClaheDistribution::Rayleigh: {
            const f64 hconst = 2.0 * alpha * alpha;
            const f64 vmax = 1.0 - keel::exp(-1.0 / hconst);
            f64 val = vmax * p;
            if (val >= 1.0) val = 1.0 - kEps;
            const f64 temp = keel::sqrt(-hconst * keel::log(1.0 - val));
            return min(out_min + temp * span, out_max);
        }
        case ClaheDistribution::Exponential: {
            const f64 vmax = 1.0 - keel::exp(-alpha);
            f64 val = vmax * p;
            if (val >= 1.0) val = 1.0 - kEps;
            const f64 temp = -(1.0 / alpha) * keel::log(1.0 - val);
            return min(out_min + temp * span, out_max);
        }
        case ClaheDistribution::Uniform:
        default:
            return min(out_min + p * span, out_max);
    }
}

inline i32 level_of_unit(f64 u, i32 bins) noexcept {
    if (is_nan(u) || u <= 0.0) return 0;
    if (u >= 1.0) return bins - 1;
    i32 b = as<i32>(keel::round(u * as<f64>(bins - 1)));
    if (b < 0) b = 0;
    if (b >= bins) b = bins - 1;
    return b;
}

} // namespace

Error gaussian_filter_2d_aniso(MatRef<f64> in, f64 sigma_r, f64 sigma_c,
                               i32 filter_size_r, i32 filter_size_c,
                               bool symmetric_pad, MutMatRef<f64> out, Allocator* alloc) {
    if (in.empty() || out.rows() != in.rows() || out.cols() != in.cols()) {
        return Error{ErrorCode::InvalidArgument, 0};
    }
    const usize height = in.rows();
    const usize width = in.cols();
    const usize n = in.size();
    const f64* in_col_major = in.data();
    f64* out_col_major = out.data();
    if (!is_finite(sigma_r) || sigma_r < 0.0 || sigma_r > 1e6 ||
        !is_finite(sigma_c) || sigma_c < 0.0 || sigma_c > 1e6) {
        return Error{ErrorCode::InvalidArgument, 0};
    }
    auto normalize_fsize = [](i32 fs, f64 sig) noexcept -> i32 {
        if (fs <= 0) {
            fs = (sig > 0.0) ? (2 * as<i32>(keel::ceil(2.0 * sig)) + 1) : 1;
            if (sig > 0.0 && fs < 3) fs = 3;
        }
        if ((fs % 2) == 0) fs += 1;
        return fs;
    };
    filter_size_r = normalize_fsize(filter_size_r, sigma_r);
    filter_size_c = normalize_fsize(filter_size_c, sigma_c);
    if (!(sigma_r > 0.0) && !(sigma_c > 0.0)) {
        for (usize i = 0; i < n; ++i) out_col_major[i] = in_col_major[i];
        return Error::ok();
    }

    auto build_gauss = [](f64 sig, i32 fs, Array<f64>& kout) {
        kout.resize(as<usize>(fs), 0.0);
        if (!(sig > 0.0) || fs <= 1) {
            kout[0] = 1.0;
            return;
        }
        const f64 cx = as<f64>(fs - 1) / 2.0;
        const f64 inv2s2 = 1.0 / (2.0 * sig * sig);
        f64 gsum = 0.0;
        for (i32 i = 0; i < fs; ++i) {
            const f64 d = as<f64>(i) - cx;
            kout[as<usize>(i)] = keel::exp(-d * d * inv2s2);
            gsum += kout[as<usize>(i)];
        }
        if (gsum > 0.0) {
            for (i32 i = 0; i < fs; ++i) kout[as<usize>(i)] /= gsum;
        }
    };

    ArenaTemp scratch = keel::get_scratch(alloc);
    Allocator* sa = scratch.allocator();
    Array<f64> gr(sa), gc(sa);
    build_gauss(sigma_r, filter_size_r, gr);
    build_gauss(sigma_c, filter_size_c, gc);
    const i32 hr = (as<i32>(gr.size()) - 1) / 2;
    const i32 hc = (as<i32>(gc.size()) - 1) / 2;
    const i32 kr_sz = as<i32>(gr.size());
    const i32 kc_sz = as<i32>(gc.size());

    const i32 ih = as<i32>(height);
    const i32 iw = as<i32>(width);
    Array<f64> tmp(n, 0.0, sa);

    // Pass 1: horizontal (along cols)
    for (i32 c = 0; c < iw; ++c) {
        const usize dst_col = as<usize>(c) * height;
        for (i32 r = 0; r < ih; ++r) {
            f64 acc = 0.0;
            for (i32 k = 0; k < kc_sz; ++k) {
                const i32 sc = symmetric_pad ? sym_half_idx(c + k - hc, iw)
                                             : clamp_idx(c + k - hc, iw);
                acc += gc[as<usize>(k)] * in_col_major[as<usize>(sc) * height + as<usize>(r)];
            }
            tmp[dst_col + as<usize>(r)] = acc;
        }
    }

    // Pass 2: vertical (along rows)
    for (i32 c = 0; c < iw; ++c) {
        const usize col_off = as<usize>(c) * height;
        for (i32 r = 0; r < ih; ++r) {
            f64 acc = 0.0;
            for (i32 k = 0; k < kr_sz; ++k) {
                const i32 sr = symmetric_pad ? sym_half_idx(r + k - hr, ih)
                                             : clamp_idx(r + k - hr, ih);
                acc += gr[as<usize>(k)] * tmp[col_off + as<usize>(sr)];
            }
            out_col_major[col_off + as<usize>(r)] = acc;
        }
    }
    return Error::ok();
}

Error gaussian_filter_2d(MatRef<f64> in, f64 sigma, i32 filter_size, bool symmetric_pad,
                         MutMatRef<f64> out, Allocator* alloc) {
    return gaussian_filter_2d_aniso(in, sigma, sigma, filter_size, filter_size, symmetric_pad,
                                    out, alloc);
}

Error stretchlim_unit(VolRef<f64> unit_planar_vol, i32 nbins, f64 low_tol, f64 high_tol,
                      MutArrayRef<f64> out_lo_hi, Allocator* alloc) {
    if (unit_planar_vol.empty() || nbins < 2 ||
        out_lo_hi.size() != 2 * unit_planar_vol.extent(2)) {
        return Error{ErrorCode::InvalidArgument, 0};
    }
    const usize plane_len = unit_planar_vol.extent(0) * unit_planar_vol.extent(1);
    const usize channels = unit_planar_vol.extent(2);
    const f64* unit_planar = unit_planar_vol.data();
    if (low_tol < 0.0) low_tol = 0.01;
    if (high_tol > 1.0 || high_tol <= low_tol) high_tol = 0.99;

    ArenaTemp scratch = keel::get_scratch(alloc);
    Array<usize> hist(as<usize>(nbins), usize{0}, scratch.allocator());
    const f64 nf = as<f64>(plane_len);

    for (usize ch = 0; ch < channels; ++ch) {
        for (i32 k = 0; k < nbins; ++k) hist[as<usize>(k)] = 0;
        const usize off = ch * plane_len;
        for (usize i = 0; i < plane_len; ++i) {
            const i32 bin = level_of_unit(unit_planar[off + i], nbins);
            hist[as<usize>(bin)]++;
        }
        usize cum = 0;
        i32 low = nbins - 1;
        i32 high = nbins - 1;
        bool found_low = false;
        bool found_high = false;
        for (i32 k = 0; k < nbins; ++k) {
            cum += hist[as<usize>(k)];
            if (!found_low && as<f64>(cum) > low_tol * nf) {
                low = k;
                found_low = true;
            }
            if (!found_high && as<f64>(cum) >= high_tol * nf) {
                high = k;
                found_high = true;
            }
            if (found_low && found_high) break;
        }
        if (high <= low) high = min(nbins - 1, low + 1);
        out_lo_hi[ch * 2 + 0] = as<f64>(low) / as<f64>(nbins - 1);
        out_lo_hi[ch * 2 + 1] = as<f64>(high) / as<f64>(nbins - 1);
    }
    return Error::ok();
}

Error imadjust_unit(ArrayRef<f64> unit_in, f64 low_in, f64 high_in, f64 low_out,
                    f64 high_out, f64 gamma, MutArrayRef<f64> unit_out) noexcept {
    if (unit_in.size() != unit_out.size()) return Error{ErrorCode::InvalidArgument, 0};
    if (is_nan(low_out)) low_out = 0.0;
    if (is_nan(high_out)) high_out = 1.0;
    if (!is_finite(gamma) || gamma <= 0.0) gamma = 1.0;

    const f64 range = high_in - low_in;
    const f64 inv_range = (range != 0.0) ? (1.0 / range) : 0.0;
    const f64 out_span = high_out - low_out;
    for (usize i = 0; i < unit_in.size(); ++i) {
        const f64 t = clamp((unit_in[i] - low_in) * inv_range, 0.0, 1.0);
        unit_out[i] = keel::pow(t, gamma) * out_span + low_out;
    }
    return Error::ok();
}

Error histeq_unit(ArrayRef<f64> unit_in, i32 nbins, MutArrayRef<f64> unit_out,
                  Allocator* alloc) {
    if (unit_in.size() != unit_out.size()) return Error{ErrorCode::InvalidArgument, 0};
    if (nbins <= 0) nbins = 64;
    if (nbins < 2) nbins = 2;
    const usize n = unit_in.size();
    if (n == 0) return Error::ok();

    ArenaTemp scratch = keel::get_scratch(alloc);
    Allocator* sa = scratch.allocator();
    Array<f64> counts(as<usize>(nbins), 0.0, sa);
    f64 total = 0.0;
    for (usize i = 0; i < n; ++i) {
        const f64 u = unit_in[i];
        if (is_nan(u)) continue;
        counts[as<usize>(level_of_unit(u, nbins))] += 1.0;
        total += 1.0;
    }
    if (total <= 0.0) {
        for (usize i = 0; i < n; ++i) unit_out[i] = unit_in[i];
        return Error::ok();
    }

    Array<f64> cdf(as<usize>(nbins), 0.0, sa);
    f64 acc = 0.0;
    for (i32 i = 0; i < nbins; ++i) {
        acc += counts[as<usize>(i)];
        cdf[as<usize>(i)] = acc / total;
    }
    for (usize i = 0; i < n; ++i) {
        unit_out[i] = is_nan(unit_in[i]) ? kNaN : cdf[as<usize>(level_of_unit(unit_in[i], nbins))];
    }
    return Error::ok();
}

Error clahe_2d(MatRef<f64> img_mat, const ClaheOptions& opts, MutMatRef<f64> out,
               Allocator* alloc) {
    if (img_mat.empty() || out.rows() != img_mat.rows() || out.cols() != img_mat.cols()) {
        return Error{ErrorCode::InvalidArgument, 0};
    }
    const usize height = img_mat.rows();
    const usize width = img_mat.cols();
    const f64* img_col_major = img_mat.data();
    f64* out_col_major = out.data();
    const i32 num_tiles_r = opts.num_tiles_r;
    const i32 num_tiles_c = opts.num_tiles_c;
    const f64 clip_limit = opts.clip_limit;
    const i32 nbins = opts.nbins;
    const ClaheDistribution dist = opts.distribution;
    const f64 alpha = opts.alpha;
    const f64 class_lo = opts.class_lo;
    const f64 class_hi = opts.class_hi;
    const bool range_original = opts.range_original;

    if (num_tiles_r < 2 || num_tiles_c < 2 || nbins < 2 || !is_finite(clip_limit) ||
        !(clip_limit >= 0.0 && clip_limit <= 1.0) || !is_finite(class_lo) || !is_finite(class_hi)) {
        return Error{ErrorCode::InvalidArgument, 0};
    }
    if (dist != ClaheDistribution::Uniform && (!is_finite(alpha) || !(alpha > 0.0))) {
        return Error{ErrorCode::InvalidArgument, 0};
    }

    f64 in_min = class_lo;
    f64 in_max = class_hi;
    f64 out_min = class_lo;
    f64 out_max = class_hi;
    if (range_original) {
        f64 mn = Limits<f64>::infinity();
        f64 mx = -Limits<f64>::infinity();
        for (usize i = 0; i < height * width; ++i) {
            const f64 v = img_col_major[i];
            if (v < mn) mn = v;
            if (v > mx) mx = v;
        }
        if (!is_finite(mn) || !is_finite(mx)) {
            mn = class_lo;
            mx = class_hi;
        }
        in_min = out_min = mn;
        in_max = out_max = mx;
    }
    if (!(in_max > in_min)) {
        in_min = class_lo;
        in_max = class_hi;
    }
    if (!(in_max > in_min)) {
        in_min = 0.0;
        in_max = 1.0;
    }

    const usize unit_r = 2 * as<usize>(num_tiles_r);
    const usize unit_c = 2 * as<usize>(num_tiles_c);
    const usize pad_b = (unit_r - (height % unit_r)) % unit_r;
    const usize pad_r = (unit_c - (width % unit_c)) % unit_c;
    const usize hp = height + pad_b;
    const usize wp = width + pad_r;
    const usize tile_h = hp / as<usize>(num_tiles_r);
    const usize tile_w = wp / as<usize>(num_tiles_c);

    ArenaTemp scratch = keel::get_scratch(alloc);
    Allocator* sa = scratch.allocator();
    Array<f64> img(hp * wp, 0.0, sa);
    for (usize c = 0; c < wp; ++c) {
        const usize sc = mirror_no_edge(c, width);
        for (usize r = 0; r < hp; ++r) {
            const usize sr = mirror_no_edge(r, height);
            img[c * hp + r] = img_col_major[sc * height + sr];
        }
    }

    const f64 scale_bin = (in_max > in_min) ? (as<f64>(nbins - 1) / (in_max - in_min)) : 0.0;
    auto bin_of = [&](f64 v) noexcept -> i32 {
        if (is_nan(v) || v <= in_min) return 0;
        if (v >= in_max) return nbins - 1;
        i32 b = as<i32>(keel::round((v - in_min) * scale_bin));
        if (b < 0) b = 0;
        if (b >= nbins) b = nbins - 1;
        return b;
    };

    const usize n_tiles = as<usize>(num_tiles_r) * as<usize>(num_tiles_c);
    const f64 num_pix = as<f64>(tile_h * tile_w);
    const f64 min_clip = keel::ceil(num_pix / as<f64>(nbins));
    const f64 clip_count = min_clip + keel::round(clip_limit * (num_pix - min_clip));

    Array<f64> luts(n_tiles * as<usize>(nbins), 0.0, sa);
    Array<f64> hist(as<usize>(nbins), 0.0, sa);

    for (i32 tr = 0; tr < num_tiles_r; ++tr) {
        for (i32 tc = 0; tc < num_tiles_c; ++tc) {
            for (i32 b = 0; b < nbins; ++b) hist[as<usize>(b)] = 0.0;
            const usize r0 = as<usize>(tr) * tile_h;
            const usize c0 = as<usize>(tc) * tile_w;
            for (usize cc = 0; cc < tile_w; ++cc) {
                for (usize rr = 0; rr < tile_h; ++rr) {
                    hist[as<usize>(bin_of(img[(c0 + cc) * hp + (r0 + rr)]))] += 1.0;
                }
            }
            clip_histogram(hist.data(), nbins, clip_count);
            f64* lut =
                luts.data() + (as<usize>(tr) * as<usize>(num_tiles_c) + as<usize>(tc)) * as<usize>(nbins);
            const bool round_lut = (out_max - out_min > 1.5);
            f64 cum = 0.0;
            for (i32 b = 0; b < nbins; ++b) {
                cum += hist[as<usize>(b)];
                const f64 mp = map_probability(cum / num_pix, dist, alpha, out_min, out_max);
                lut[b] = round_lut ? keel::round(mp) : mp;
            }
        }
    }

    auto lut_at = [&](i32 tr, i32 tc) noexcept -> const f64* {
        return luts.data() +
               (as<usize>(tr) * as<usize>(num_tiles_c) + as<usize>(tc)) * as<usize>(nbins);
    };

    Array<f64> out_pad(hp * wp, 0.0, sa);
    usize reg_row0 = 0;
    for (i32 kr = 0; kr <= num_tiles_r; ++kr) {
        usize reg_h = 0;
        i32 tr_u = 0;
        i32 tr_l = 0;
        if (kr == 0) {
            reg_h = tile_h / 2;
            tr_u = 0;
            tr_l = 0;
        } else if (kr == num_tiles_r) {
            reg_h = tile_h / 2;
            tr_u = num_tiles_r - 1;
            tr_l = num_tiles_r - 1;
        } else {
            reg_h = tile_h;
            tr_u = kr - 1;
            tr_l = kr;
        }

        usize reg_col0 = 0;
        for (i32 kc = 0; kc <= num_tiles_c; ++kc) {
            usize reg_w = 0;
            i32 tc_l = 0;
            i32 tc_r = 0;
            if (kc == 0) {
                reg_w = tile_w / 2;
                tc_l = 0;
                tc_r = 0;
            } else if (kc == num_tiles_c) {
                reg_w = tile_w / 2;
                tc_l = num_tiles_c - 1;
                tc_r = num_tiles_c - 1;
            } else {
                reg_w = tile_w;
                tc_l = kc - 1;
                tc_r = kc;
            }

            const f64* lut_ul = lut_at(tr_u, tc_l);
            const f64* lut_ur = lut_at(tr_u, tc_r);
            const f64* lut_bl = lut_at(tr_l, tc_l);
            const f64* lut_br = lut_at(tr_l, tc_r);
            const f64 norm_factor = as<f64>(reg_h) * as<f64>(reg_w);

            for (usize rr = 0; rr < reg_h; ++rr) {
                const usize r = reg_row0 + rr;
                const f64 row_w = as<f64>(rr);
                const f64 row_rev = as<f64>(reg_h - rr);
                for (usize cc = 0; cc < reg_w; ++cc) {
                    const usize c = reg_col0 + cc;
                    const f64 col_w = as<f64>(cc);
                    const f64 col_rev = as<f64>(reg_w - cc);
                    const i32 bin = bin_of(img[c * hp + r]);
                    out_pad[c * hp + r] =
                        (row_rev * (col_rev * lut_ul[bin] + col_w * lut_ur[bin]) +
                         row_w * (col_rev * lut_bl[bin] + col_w * lut_br[bin])) /
                        norm_factor;
                }
            }
            reg_col0 += reg_w;
        }
        reg_row0 += reg_h;
    }

    const f64 lo = min(out_min, out_max);
    const f64 hi = max(out_min, out_max);
    for (usize c = 0; c < width; ++c) {
        for (usize r = 0; r < height; ++r) {
            out_col_major[c * height + r] = clamp(out_pad[c * hp + r], lo, hi);
        }
    }
    return Error::ok();
}

Result<f64> multithresh_otsu(ArrayRef<f64> data, i32 num_levels, bool integer_scale,
                             MutArrayRef<f64> out_thresh, Allocator* alloc) {
    if (num_levels < 1 || num_levels > 5 || out_thresh.size() != as<usize>(num_levels)) {
        return ErrorCode::InvalidArgument;
    }

    constexpr i32 kBins = 256;
    const usize m = data.size();
    f64 min_a = 0.0;
    f64 max_a = 0.0;
    bool any_finite = false;
    for (usize i = 0; i < m; ++i) {
        const f64 x = data[i];
        if (!is_finite(x)) continue;
        if (!any_finite) {
            min_a = max_a = x;
            any_finite = true;
        } else {
            if (x < min_a) min_a = x;
            if (x > max_a) max_a = x;
        }
    }

    auto to_bin = [&](f64 x) noexcept -> i32 {
        if (is_nan(x)) return -1;
        if (max_a == min_a) return 0;
        if (is_inf(x)) return (x > 0.0) ? 255 : 0;
        i64 b = 0;
        if (integer_scale) {
            const f32 fs = as<f32>(x - min_a) / as<f32>(max_a - min_a);
            b = as<i64>(keel::round(as<f64>(fs * 255.0f)));
        } else {
            const f64 s = (x - min_a) / (max_a - min_a);
            b = as<i64>(keel::round(s * 255.0));
        }
        return clamp(as<i32>(b), i32{0}, i32{255});
    };

    f64 counts[kBins]{};
    f64 total = 0.0;
    for (usize i = 0; i < m; ++i) {
        const i32 b = to_bin(data[i]);
        if (b >= 0) {
            counts[b] += 1.0;
            total += 1.0;
        }
    }

    if (total <= 0.0 || max_a == min_a) {
        for (i32 k = 0; k < num_levels; ++k) out_thresh[as<usize>(k)] = min_a;
        return 0.0;
    }

    f64 omega[kBins]{};
    f64 mu[kBins]{};
    f64 cum = 0.0;
    f64 cumm = 0.0;
    for (i32 j = 0; j < kBins; ++j) {
        const f64 p = counts[j] / total;
        cum += p;
        cumm += p * as<f64>(j + 1);
        omega[j] = cum;
        mu[j] = cumm;
    }
    const f64 mu_t = mu[kBins - 1];

    f64 thresh_bins[5]{};
    f64 best_var = 0.0;

    if (num_levels == 1) {
        f64 best = -Limits<f64>::infinity();
        f64 tie_sum = 0.0;
        usize tie_cnt = 0;
        for (i32 t = 0; t < kBins; ++t) {
            const f64 o = omega[t];
            if (o <= 0.0 || o >= 1.0) continue;
            const f64 num = mu_t * o - mu[t];
            const f64 s = num * num / (o * (1.0 - o));
            if (!is_finite(s)) continue;
            if (s > best) {
                best = s;
                tie_sum = as<f64>(t);
                tie_cnt = 1;
            } else if (s == best) {
                tie_sum += as<f64>(t);
                tie_cnt += 1;
            }
        }
        thresh_bins[0] = (tie_cnt > 0) ? (tie_sum / as<f64>(tie_cnt)) : 0.0;
        best_var = best;
    } else if (num_levels == 2) {
        f64 best = -Limits<f64>::infinity();
        f64 sr = 0.0;
        f64 sc = 0.0;
        usize tie_cnt = 0;
        for (i32 r = 0; r < kBins; ++r) {
            const f64 o0 = omega[r];
            if (o0 <= 0.0) continue;
            const f64 mu0t = mu_t - mu[r] / o0;
            for (i32 c = r + 1; c < kBins; ++c) {
                const f64 o1 = omega[c] - omega[r];
                if (o1 <= 0.0) continue;
                const f64 mu1t = mu_t - (mu[c] - mu[r]) / o1;
                const f64 o2 = 1.0 - (o0 + o1);
                if (o2 <= 0.0) continue;
                const f64 term1 = o0 * mu0t * mu0t;
                const f64 term2 = o1 * mu1t * mu1t;
                const f64 q = o0 * mu0t + o1 * mu1t;
                const f64 term3 = q * q / o2;
                const f64 s = term1 + term2 + term3;
                if (!is_finite(s)) continue;
                if (s > best) {
                    best = s;
                    sr = as<f64>(r);
                    sc = as<f64>(c);
                    tie_cnt = 1;
                } else if (s == best) {
                    sr += as<f64>(r);
                    sc += as<f64>(c);
                    tie_cnt += 1;
                }
            }
        }
        const f64 den = (tie_cnt > 0) ? as<f64>(tie_cnt) : 1.0;
        thresh_bins[0] = sr / den;
        thresh_bins[1] = sc / den;
        best_var = best;
    } else {
        f64 o_pre[kBins + 1]{};
        f64 m_pre[kBins + 1]{};
        for (i32 j = 0; j < kBins; ++j) {
            o_pre[j + 1] = omega[j];
            m_pre[j + 1] = mu[j];
        }
        auto seg_score = [&](i32 lo, i32 hi) noexcept -> f64 {
            const f64 w = o_pre[hi + 1] - o_pre[lo];
            if (w <= 0.0) return 0.0;
            const f64 s = m_pre[hi + 1] - m_pre[lo];
            return s * s / w;
        };
        if (num_levels == 3) {
            f64 best = -Limits<f64>::infinity();
            f64 sum_t1_all = 0.0, sum_t2_all = 0.0, sum_t3_all = 0.0;
            f64 total_ties = 0.0;
            for (i32 t2 = 1; t2 < kBins - 1; ++t2) {
                if (o_pre[t2 + 1] - o_pre[0] <= 0.0 || o_pre[kBins] - o_pre[t2 + 1] <= 0.0) continue;
                f64 best_l = -Limits<f64>::infinity();
                f64 sum_t1 = 0.0;
                f64 cnt_l = 0.0;
                for (i32 t1 = 0; t1 < t2; ++t1) {
                    if (o_pre[t1 + 1] - o_pre[0] <= 0.0 || o_pre[t2 + 1] - o_pre[t1 + 1] <= 0.0) continue;
                    const f64 sl = seg_score(0, t1) + seg_score(t1 + 1, t2);
                    if (cnt_l == 0.0) {
                        best_l = sl; sum_t1 = as<f64>(t1); cnt_l = 1.0;
                    } else {
                        const f64 tl = 1e-12 * max(1.0, keel::abs(best_l));
                        if (sl > best_l + tl) {
                            best_l = sl; sum_t1 = as<f64>(t1); cnt_l = 1.0;
                        } else if (keel::abs(sl - best_l) <= tl) {
                            sum_t1 += as<f64>(t1); cnt_l += 1.0;
                        }
                    }
                }
                f64 best_r = -Limits<f64>::infinity();
                f64 sum_t3 = 0.0;
                f64 cnt_r = 0.0;
                for (i32 t3 = t2 + 1; t3 < kBins - 1; ++t3) {
                    if (o_pre[t3 + 1] - o_pre[t2 + 1] <= 0.0 || o_pre[kBins] - o_pre[t3 + 1] <= 0.0) continue;
                    const f64 sr = seg_score(t2 + 1, t3) + seg_score(t3 + 1, kBins - 1);
                    if (cnt_r == 0.0) {
                        best_r = sr; sum_t3 = as<f64>(t3); cnt_r = 1.0;
                    } else {
                        const f64 tr = 1e-12 * max(1.0, keel::abs(best_r));
                        if (sr > best_r + tr) {
                            best_r = sr; sum_t3 = as<f64>(t3); cnt_r = 1.0;
                        } else if (keel::abs(sr - best_r) <= tr) {
                            sum_t3 += as<f64>(t3); cnt_r += 1.0;
                        }
                    }
                }
                if (cnt_l <= 0.0 || cnt_r <= 0.0) continue;
                const f64 s = best_l + best_r - mu_t * mu_t;
                const f64 w = cnt_l * cnt_r;
                if (total_ties == 0.0) {
                    best = s;
                    sum_t1_all = sum_t1 * cnt_r;
                    sum_t2_all = as<f64>(t2) * w;
                    sum_t3_all = sum_t3 * cnt_l;
                    total_ties = w;
                } else {
                    const f64 tg = 1e-12 * max(1.0, keel::abs(best));
                    if (s > best + tg) {
                        best = s;
                        sum_t1_all = sum_t1 * cnt_r;
                        sum_t2_all = as<f64>(t2) * w;
                        sum_t3_all = sum_t3 * cnt_l;
                        total_ties = w;
                    } else if (keel::abs(s - best) <= tg) {
                        sum_t1_all += sum_t1 * cnt_r;
                        sum_t2_all += as<f64>(t2) * w;
                        sum_t3_all += sum_t3 * cnt_l;
                        total_ties += w;
                    }
                }
            }
            const f64 den = (total_ties > 0.0) ? total_ties : 1.0;
            thresh_bins[0] = sum_t1_all / den;
            thresh_bins[1] = sum_t2_all / den;
            thresh_bins[2] = sum_t3_all / den;
            best_var = best;
        } else {
        ArenaTemp scratch = keel::get_scratch(alloc);
        Allocator* sa = scratch.allocator();
        const i32 K = num_levels + 1;
        const f64 neg = -Limits<f64>::infinity();
        Array<f64> dp(as<usize>(K + 1) * kBins, neg, sa);
        Array<i32> back(as<usize>(K + 1) * kBins, i32{-1}, sa);
        for (i32 t = 0; t < kBins; ++t) dp[as<usize>(kBins + t)] = seg_score(0, t);
        for (i32 k = 2; k <= K; ++k) {
            for (i32 t = k - 1; t < kBins; ++t) {
                f64 best_v = neg;
                i32 best_p = -1;
                for (i32 tp = k - 2; tp < t; ++tp) {
                    const f64 prev = dp[as<usize>((k - 1) * kBins + tp)];
                    if (prev == neg) continue;
                    const f64 v = prev + seg_score(tp + 1, t);
                    if (v > best_v) {
                        best_v = v;
                        best_p = tp;
                    }
                }
                dp[as<usize>(k * kBins + t)] = best_v;
                back[as<usize>(k * kBins + t)] = best_p;
            }
        }
        i32 bounds[6]{};
        bounds[K - 1] = kBins - 1;
        for (i32 k = K; k >= 2; --k) {
            bounds[k - 2] = back[as<usize>(k * kBins + bounds[k - 1])];
        }
        for (i32 k = 0; k < num_levels; ++k) thresh_bins[k] = as<f64>(bounds[k]);
        best_var = dp[as<usize>(K * kBins + (kBins - 1))] - mu_t * mu_t;
        }
    }

    for (i32 k = 0; k < num_levels; ++k) {
        f64 v = min_a + thresh_bins[k] / 255.0 * (max_a - min_a);
        if (integer_scale) v = keel::round(v);
        out_thresh[as<usize>(k)] = v;
    }

    f64 denom = 0.0;
    for (i32 j = 0; j < kBins; ++j) {
        const f64 p = counts[j] / total;
        const f64 d = as<f64>(j + 1) - mu_t;
        denom += p * d * d;
    }
    return (denom > 0.0 && is_finite(best_var)) ? (best_var / denom) : 0.0;
}

Error imhist_indexed(ArrayRef<f64> x_vals, bool is_zero_based_int, usize ncolors,
                     MutArrayRef<f64> counts, MutArrayRef<f64> bins) noexcept {
    if (ncolors == 0u || counts.size() != ncolors || bins.size() != ncolors) {
        return Error{ErrorCode::InvalidArgument, 0};
    }
    for (usize i = 0u; i < ncolors; ++i) {
        counts[i] = 0.0;
        bins[i] = as<f64>(is_zero_based_int ? i : (i + 1u));
    }
    const i64 hi = as<i64>(ncolors - 1u);
    for (usize i = 0u; i < x_vals.size(); ++i) {
        const f64 v = x_vals[i];
        if (is_nan(v)) continue;
        const f64 f = keel::floor(v);
        i64 idx = is_zero_based_int ? as<i64>(f) : (as<i64>(f) - 1);
        if (idx < 0) idx = 0;
        if (idx > hi) idx = hi;
        counts[as<usize>(idx)] += 1.0;
    }
    return Error::ok();
}

Error histeq_match_hgram(ArrayRef<f64> unit_in, ArrayRef<f64> hgram, i32 npts,
                         MutArrayRef<f64> unit_out, MutArrayRef<f64> out_T,
                         Allocator* alloc) {
    const usize nbins_u = hgram.size();
    const i32 nbins = as<i32>(nbins_u);
    if (nbins_u < 2u || npts < 2 || unit_in.size() != unit_out.size()) {
        return Error{ErrorCode::InvalidArgument, 0};
    }
    if (!out_T.empty() && out_T.size() != as<usize>(npts)) {
        return Error{ErrorCode::InvalidArgument, 0};
    }
    f64 sum_h = 0.0;
    for (usize b = 0u; b < nbins_u; ++b) {
        const f64 h = hgram[b];
        if (!is_finite(h) || h < 0.0) return Error{ErrorCode::InvalidArgument, 0};
        sum_h += h;
    }
    if (!(sum_h > 0.0)) return Error{ErrorCode::InvalidArgument, 0};

    const usize ni = unit_in.size();
    ArenaTemp scratch = keel::get_scratch(alloc);
    Allocator* sa = scratch.allocator();

    if (ni == 0u) {
        for (i32 j = 0; j < as<i32>(out_T.size()); ++j) {
            out_T[as<usize>(j)] = as<f64>(j) / as<f64>(npts - 1);
        }
        return Error::ok();
    }

    const f64 scale = as<f64>(ni) / sum_h;
    Array<f64> cumd(nbins_u, 0.0, sa);
    {
        f64 acc = 0.0;
        for (i32 b = 0; b < nbins; ++b) {
            acc += hgram[as<usize>(b)] * scale;
            cumd[as<usize>(b)] = acc;
        }
    }

    Array<f64> nn(as<usize>(npts), 0.0, sa);
    for (usize i = 0u; i < ni; ++i) {
        if (!is_nan(unit_in[i])) nn[as<usize>(level_of_unit(unit_in[i], npts))] += 1.0;
    }
    Array<f64> cum(as<usize>(npts), 0.0, sa);
    {
        f64 acc = 0.0;
        for (i32 j = 0; j < npts; ++j) {
            acc += nn[as<usize>(j)];
            cum[as<usize>(j)] = acc;
        }
    }

    const f64 clamp_thr = -as<f64>(ni) * keel::sqrt(Limits<f64>::kEpsilon);
    const f64 denom = as<f64>(nbins - 1);
    Array<f64> T(as<usize>(npts), 0.0, sa);
    for (i32 j = 0; j < npts; ++j) {
        const f64 tol = (j == 0 || j == npts - 1) ? 0.0 : (nn[as<usize>(j)] * 0.5);
        const f64 base = tol - cum[as<usize>(j)];
        f64 best = 0.0;
        i32 bi = 0;
        bool have = false;
        for (i32 i = 0; i < nbins; ++i) {
            f64 e = cumd[as<usize>(i)] + base;
            if (e < clamp_thr) e = as<f64>(ni);
            if (!have || e < best) {
                best = e;
                bi = i;
                have = true;
            }
        }
        T[as<usize>(j)] = as<f64>(bi) / denom;
    }

    if (!out_T.empty()) {
        for (i32 j = 0; j < npts; ++j) out_T[as<usize>(j)] = T[as<usize>(j)];
    }
    for (usize i = 0u; i < ni; ++i) {
        unit_out[i] = is_nan(unit_in[i]) ? kNaN : T[as<usize>(level_of_unit(unit_in[i], npts))];
    }
    return Error::ok();
}

HisteqColormapStatus histeq_indexed_colormap(
    ArrayRef<f64> idx_vals,
    bool is_zero_based,
    ArrayRef<f64> cmap_col_major,
    usize ncolors,
    ArrayRef<f64> hgram,
    MutArrayRef<f64> out_newmap,
    MutArrayRef<f64> out_T,
    Allocator* alloc) {
    const usize npts = max<usize>(2u, ncolors);
    if (ncolors < 1u || cmap_col_major.size() != 3u * ncolors || out_newmap.size() != 3u * ncolors ||
        out_T.size() != npts) {
        return HisteqColormapStatus::BadMap;
    }

    ArenaTemp scratch = keel::get_scratch(alloc);
    Allocator* sa = scratch.allocator();
    Array<f64> old_y(ncolors, 0.0, sa);
    for (usize k = 0u; k < ncolors; ++k) {
        const f64 r = cmap_col_major[k];
        const f64 g = cmap_col_major[k + ncolors];
        const f64 b = cmap_col_major[k + 2u * ncolors];
        if (!is_finite(r) || r < 0.0 || r > 1.0 ||
            !is_finite(g) || g < 0.0 || g > 1.0 ||
            !is_finite(b) || b < 0.0 || b > 1.0) {
            return HisteqColormapStatus::BadMap;
        }
        const f64 y = 0.2989360212937755 * r + 0.5870430744511212 * g + 0.1140209042551033 * b;
        old_y[k] = clamp(y, 0.0, 1.0);
    }

    ArrayRef<f64> eff_hgram = hgram;
    Array<f64> flat_hgram(sa);
    if (!hgram.empty()) {
        if (hgram.size() < 2u) {
            return HisteqColormapStatus::BadHgram;
        }
        f64 hsum = 0.0;
        for (usize i = 0u; i < hgram.size(); ++i) {
            if (!is_finite(hgram[i]) || hgram[i] < 0.0) {
                return HisteqColormapStatus::BadHgram;
            }
            hsum += hgram[i];
        }
        if (!(hsum > 0.0)) {
            return HisteqColormapStatus::BadHgram;
        }
    } else {
        flat_hgram.resize(npts, 1.0);
        eff_hgram = flat_hgram.as_ref();
    }

    const usize n = idx_vals.size();
    Array<f64> pix_y(n, 0.0, sa);
    for (usize i = 0u; i < n; ++i) {
        const f64 raw = idx_vals[i];
        if (is_nan(raw)) {
            pix_y[i] = old_y[0u];
            continue;
        }
        i64 idx = is_zero_based ? as<i64>(keel::floor(raw)) : (as<i64>(keel::floor(raw)) - i64{1});
        if (idx < i64{0}) idx = i64{0};
        if (idx >= as<i64>(ncolors)) idx = as<i64>(ncolors) - i64{1};
        pix_y[i] = old_y[as<usize>(idx)];
    }

    Array<f64> eq_pix(n, 0.0, sa);
    if (histeq_match_hgram(pix_y.as_ref(), eff_hgram, as<i32>(npts), eq_pix.as_mut_ref(), out_T, sa)
            .is_err()) {
        return HisteqColormapStatus::BadHgram;
    }

    const f64 denom_npts = as<f64>(npts - 1u);
    for (usize k = 0u; k < ncolors; ++k) {
        const i32 lvl = (npts > 1u)
            ? clamp(as<i32>(keel::floor(old_y[k] * denom_npts)), i32{0}, as<i32>(npts) - i32{1})
            : i32{0};
        const f64 new_y = out_T[as<usize>(lvl)];
        if (old_y[k] > 0.0) {
            const f64 scale = new_y / old_y[k];
            out_newmap[k]                 = clamp(cmap_col_major[k] * scale, 0.0, 1.0);
            out_newmap[k + ncolors]       = clamp(cmap_col_major[k + ncolors] * scale, 0.0, 1.0);
            out_newmap[k + 2u * ncolors]  = clamp(cmap_col_major[k + 2u * ncolors] * scale, 0.0, 1.0);
        } else {
            const f64 y_clamped = clamp(new_y, 0.0, 1.0);
            out_newmap[k]                 = y_clamped;
            out_newmap[k + ncolors]       = y_clamped;
            out_newmap[k + 2u * ncolors]  = y_clamped;
        }
    }
    return HisteqColormapStatus::Ok;
}

Error imhistmatch_unit(ArrayRef<f64> in_unit, ArrayRef<f64> ref_unit, i32 npts, i32 nbins,
                       MutArrayRef<f64> out_unit, MutArrayRef<f64> out_hgram,
                       Allocator* alloc) {
    if (nbins <= 0) nbins = 64;
    if (nbins < 2) nbins = 2;
    if (npts < 2 || in_unit.size() != out_unit.size()) return Error{ErrorCode::InvalidArgument, 0};
    if (!out_hgram.empty() && out_hgram.size() != as<usize>(nbins)) {
        return Error{ErrorCode::InvalidArgument, 0};
    }

    const usize ni = in_unit.size();
    const usize nr = ref_unit.size();
    if (ni == 0 || nr == 0) {
        if (!out_hgram.empty()) {
            for (i32 b = 0; b < nbins; ++b) out_hgram[as<usize>(b)] = 0.0;
        }
        return Error::ok();
    }

    ArenaTemp scratch = keel::get_scratch(alloc);
    Allocator* sa = scratch.allocator();
    Array<f64> hgram(as<usize>(nbins), 0.0, sa);
    for (usize i = 0; i < nr; ++i) {
        if (!is_nan(ref_unit[i])) hgram[as<usize>(level_of_unit(ref_unit[i], nbins))] += 1.0;
    }
    if (!out_hgram.empty()) {
        for (i32 b = 0; b < nbins; ++b) out_hgram[as<usize>(b)] = hgram[as<usize>(b)];
    }
    return histeq_match_hgram(in_unit, hgram.as_ref(), npts, out_unit, {}, alloc);
}

Error adaptthresh_nd(VolRef<f64> unit_vol, f64 sensitivity,
                     i32 nh_r, i32 nh_c, i32 nh_p,
                     AdaptThreshStat stat, bool dark_foreground,
                     MutVolRef<f64> out, Allocator* alloc) {
    if (unit_vol.empty() || out.extent(0) != unit_vol.extent(0) ||
        out.extent(1) != unit_vol.extent(1) || out.extent(2) != unit_vol.extent(2)) {
        return Error{ErrorCode::InvalidArgument, 0};
    }
    if (!(sensitivity >= 0.0 && sensitivity <= 1.0)) return Error{ErrorCode::InvalidArgument, 0};
    const usize H = unit_vol.extent(0);
    const usize W = unit_vol.extent(1);
    const usize P = unit_vol.extent(2);
    const usize plane = H * W;
    const usize n = plane * P;

    auto resolve_nh = [](i32 v, usize dim) noexcept -> i32 {
        if (v > 0) return ((v & 1) == 0) ? (v + 1) : v;
        i32 d = 2 * as<i32>(dim / 16u) + 1;
        return (d < 1) ? 1 : d;
    };
    nh_r = resolve_nh(nh_r, H);
    nh_c = resolve_nh(nh_c, W);
    nh_p = (P == 1u) ? 1 : resolve_nh(nh_p, P);

    ArenaTemp scratch = keel::get_scratch(alloc);
    Allocator* sa = scratch.allocator();
    Array<f64> local_stat(n, 0.0, sa);
    const f64* src = unit_vol.data();

    const i32 ih = as<i32>(H), iw = as<i32>(W), ip = as<i32>(P);
    const i32 hr = (nh_r - 1) / 2;
    const i32 hc = (nh_c - 1) / 2;
    const i32 hp = (nh_p - 1) / 2;

    if (stat == AdaptThreshStat::Gaussian) {
        const f64 sig_r = as<f64>(nh_r), sig_c = as<f64>(nh_c);
        const i32 fs_r = 2 * as<i32>(keel::ceil(2.0 * sig_r)) + 1;
        const i32 fs_c = 2 * as<i32>(keel::ceil(2.0 * sig_c)) + 1;
        Array<f64> tmp2d(n, 0.0, sa);
        for (usize p = 0u; p < P; ++p) {
            KEEL_TRY(gaussian_filter_2d_aniso(
                MatRef<f64>(ArrayRef<f64>(src + p * plane, plane), H, W),
                sig_r, sig_c, fs_r, fs_c, false,
                MutMatRef<f64>(MutArrayRef<f64>(tmp2d.data() + p * plane, plane), H, W), sa));
        }
        if (P == 1u || nh_p <= 1) {
            for (usize i = 0u; i < n; ++i) local_stat[i] = tmp2d[i];
        } else {
            const f64 sig_p = as<f64>(nh_p);
            const i32 fs_p = 2 * as<i32>(keel::ceil(2.0 * sig_p)) + 1;
            const i32 hgp = (fs_p - 1) / 2;
            const f64 cx = as<f64>(fs_p - 1) / 2.0;
            const f64 inv2s2 = 1.0 / (2.0 * sig_p * sig_p);
            Array<f64> gp(as<usize>(fs_p), 0.0, sa);
            f64 gsum = 0.0;
            for (i32 k = 0; k < fs_p; ++k) {
                const f64 d = as<f64>(k) - cx;
                gp[as<usize>(k)] = keel::exp(-d * d * inv2s2);
                gsum += gp[as<usize>(k)];
            }
            for (i32 k = 0; k < fs_p; ++k) gp[as<usize>(k)] /= gsum;
            for (i32 p = 0; p < ip; ++p) {
                const usize dst_off = as<usize>(p) * plane;
                for (usize i = 0u; i < plane; ++i) {
                    f64 acc = 0.0;
                    for (i32 k = 0; k < fs_p; ++k) {
                        const i32 sp = clamp_idx(p + k - hgp, ip);
                        acc += gp[as<usize>(k)] * tmp2d[as<usize>(sp) * plane + i];
                    }
                    local_stat[dst_off + i] = acc;
                }
            }
        }
    } else if (stat == AdaptThreshStat::Mean) {
        Array<f64> t1(n, 0.0, sa);
        Array<f64> t2(n, 0.0, sa);
        const f64 inv_r = 1.0 / as<f64>(nh_r);
        const f64 inv_c = 1.0 / as<f64>(nh_c);
        const f64 inv_p = 1.0 / as<f64>(nh_p);
        for (i32 p = 0; p < ip; ++p) {
            const usize poff = as<usize>(p) * plane;
            for (i32 c = 0; c < iw; ++c) {
                const usize coff = poff + as<usize>(c) * H;
                for (i32 r = 0; r < ih; ++r) {
                    f64 acc = 0.0;
                    for (i32 dr = -hr; dr <= hr; ++dr) acc += src[coff + as<usize>(clamp_idx(r + dr, ih))];
                    t1[coff + as<usize>(r)] = acc * inv_r;
                }
            }
        }
        for (i32 p = 0; p < ip; ++p) {
            const usize poff = as<usize>(p) * plane;
            for (i32 c = 0; c < iw; ++c) {
                const usize coff = poff + as<usize>(c) * H;
                for (i32 r = 0; r < ih; ++r) {
                    f64 acc = 0.0;
                    for (i32 dc = -hc; dc <= hc; ++dc) acc += t1[poff + as<usize>(clamp_idx(c + dc, iw)) * H + as<usize>(r)];
                    t2[coff + as<usize>(r)] = acc * inv_c;
                }
            }
        }
        if (P == 1u || nh_p == 1) {
            for (usize i = 0u; i < n; ++i) local_stat[i] = t2[i];
        } else {
            for (i32 p = 0; p < ip; ++p) {
                const usize poff = as<usize>(p) * plane;
                for (usize i = 0u; i < plane; ++i) {
                    f64 acc = 0.0;
                    for (i32 dp = -hp; dp <= hp; ++dp) acc += t2[as<usize>(clamp_idx(p + dp, ip)) * plane + i];
                    local_stat[poff + i] = acc * inv_p;
                }
            }
        }
    } else {
        const usize wsize = as<usize>(nh_r) * as<usize>(nh_c) * as<usize>(nh_p);
        Array<f64> win(wsize, 0.0, sa);
        for (i32 p = 0; p < ip; ++p) {
            const usize poff = as<usize>(p) * plane;
            for (i32 c = 0; c < iw; ++c) {
                const usize coff = poff + as<usize>(c) * H;
                for (i32 r = 0; r < ih; ++r) {
                    usize k = 0u;
                    for (i32 dp = -hp; dp <= hp; ++dp) {
                        const usize sp = as<usize>(sym_half_idx(p + dp, ip)) * plane;
                        for (i32 dc = -hc; dc <= hc; ++dc) {
                            const usize sc = sp + as<usize>(sym_half_idx(c + dc, iw)) * H;
                            for (i32 dr = -hr; dr <= hr; ++dr) {
                                win[k++] = src[sc + as<usize>(sym_half_idx(r + dr, ih))];
                            }
                        }
                    }
                    keel::sort(win.data(), win.data() + wsize);
                    local_stat[coff + as<usize>(r)] = win[wsize / 2u];
                }
            }
        }
    }

    const f64 scale = dark_foreground ? (0.4 + sensitivity) : (1.6 - sensitivity);
    f64* out_ptr = out.data();
    for (usize i = 0u; i < n; ++i) {
        out_ptr[i] = clamp(local_stat[i] * scale, 0.0, 1.0);
    }
    return Error::ok();
}

Error adaptthresh_2d(MatRef<f64> unit_img, f64 sensitivity, i32 neighborhood, bool gaussian,
                     MutMatRef<f64> out, Allocator* alloc) {
    if (unit_img.empty() || out.rows() != unit_img.rows() || out.cols() != unit_img.cols()) {
        return Error{ErrorCode::InvalidArgument, 0};
    }
    const AdaptThreshStat st = gaussian ? AdaptThreshStat::Gaussian : AdaptThreshStat::Mean;
    return adaptthresh_nd(
        VolRef<f64>(ArrayRef<f64>(unit_img.data(), unit_img.size()), unit_img.rows(), unit_img.cols(), 1u),
        sensitivity, neighborhood, neighborhood, 1, st, false,
        MutVolRef<f64>(MutArrayRef<f64>(out.data(), out.size()), out.rows(), out.cols(), 1u), alloc);
}

Error flatfield_2d_ex(VolRef<f64> unit_planar, f64 sigma_r, f64 sigma_c,
                      i32 filter_size_r, i32 filter_size_c, MatRef<u8> mask,
                      MutVolRef<f64> out_planar, Allocator* alloc) {
    if (unit_planar.empty() || out_planar.extent(0) != unit_planar.extent(0) ||
        out_planar.extent(1) != unit_planar.extent(1) ||
        out_planar.extent(2) != unit_planar.extent(2)) {
        return Error{ErrorCode::InvalidArgument, 0};
    }
    const usize height = unit_planar.extent(0);
    const usize width = unit_planar.extent(1);
    const usize pages = unit_planar.extent(2);
    const usize plane = height * width;
    if (!mask.empty() && (mask.rows() != height || mask.cols() != width)) {
        return Error{ErrorCode::InvalidArgument, 0};
    }
    if (!is_finite(sigma_r) || !(sigma_r > 0.0) || sigma_r > 1e6 ||
        !is_finite(sigma_c) || !(sigma_c > 0.0) || sigma_c > 1e6) {
        return Error{ErrorCode::InvalidArgument, 0};
    }

    const bool have_mask = !mask.empty();
    const u8* mask_col_major = mask.data();
    ArenaTemp scratch = keel::get_scratch(alloc);
    Allocator* sa = scratch.allocator();
    Array<f64> blurred(plane, 0.0, sa);
    constexpr f64 kEps = 1e-12;

    auto masked_mean = [&](ArrayRef<f64> arr) noexcept -> f64 {
        if (have_mask) {
            usize cnt = 0u;
            f64 acc = 0.0;
            for (usize i = 0u; i < plane; ++i) {
                if (mask_col_major[i] != 0u) {
                    acc += arr[i];
                    ++cnt;
                }
            }
            return (cnt > 0u) ? (acc / as<f64>(cnt)) : 0.0;
        }
        f64 acc = 0.0;
        for (usize i = 0u; i < plane; ++i) acc += arr[i];
        return acc / as<f64>(plane);
    };

    if (pages == 3u) {
        Array<f64> vchan(plane, 0.0, sa);
        const f64* rp = unit_planar.data();
        const f64* gp = rp + plane;
        const f64* bp = gp + plane;
        for (usize i = 0u; i < plane; ++i) {
            vchan[i] = max(rp[i], max(gp[i], bp[i]));
        }
        KEEL_TRY(gaussian_filter_2d_aniso(
            MatRef<f64>(vchan.as_ref(), height, width), sigma_r, sigma_c,
            filter_size_r, filter_size_c, true,
            MutMatRef<f64>(blurred.as_mut_ref(), height, width), sa));
        const f64 mean_v = masked_mean(vchan.as_ref());
        for (usize p = 0u; p < 3u; ++p) {
            const f64* ap = unit_planar.data() + p * plane;
            f64* op = out_planar.data() + p * plane;
            for (usize i = 0u; i < plane; ++i) {
                const f64 f = blurred[i];
                op[i] = (f > kEps) ? (ap[i] * mean_v / f) : ap[i];
            }
        }
        return Error::ok();
    }

    for (usize p = 0u; p < pages; ++p) {
        const ArrayRef<f64> ap(unit_planar.data() + p * plane, plane);
        KEEL_TRY(gaussian_filter_2d_aniso(
            MatRef<f64>(ap, height, width), sigma_r, sigma_c,
            filter_size_r, filter_size_c, true,
            MutMatRef<f64>(blurred.as_mut_ref(), height, width), sa));
        const f64 mean_a = masked_mean(ap);
        f64* op = out_planar.data() + p * plane;
        for (usize i = 0u; i < plane; ++i) {
            const f64 f = blurred[i];
            op[i] = (f > kEps) ? (ap[i] * mean_a / f) : ap[i];
        }
    }
    return Error::ok();
}

Error flatfield_2d(VolRef<f64> unit_planar, f64 sigma, MatRef<u8> mask, MutVolRef<f64> out_planar,
                   Allocator* alloc) {
    return flatfield_2d_ex(unit_planar, sigma, sigma, 0, 0, mask, out_planar, alloc);
}

Error wcodemat(VolRef<f64> x, i32 nb, WcodematMode mode, bool absol, MutVolRef<f64> out) noexcept {
    if (nb < 1 || x.empty() || out.extent(0) != x.extent(0) || out.extent(1) != x.extent(1) ||
        out.extent(2) != x.extent(2)) {
        return Error{ErrorCode::InvalidArgument, 0};
    }
    const usize height = x.extent(0);
    const usize width = x.extent(1);
    const usize pages = x.extent(2);
    const usize n = x.size();
    const f64* x_col_major = x.data();
    f64* out_col_major = out.data();

    auto vget = [&](usize i) noexcept -> f64 {
        const f64 v = x_col_major[i];
        return absol ? keel::abs(v) : v;
    };
    auto encode = [&](f64 v, f64 mn, f64 mx) noexcept -> f64 {
        const f64 span = mx - mn;
        if (span == 0.0) return 0.0;
        f64 y = keel::floor((v - mn) / span * as<f64>(nb));
        return clamp(y, 0.0, as<f64>(nb - 1));
    };

    if (mode == WcodematMode::Mat) {
        f64 mn = Limits<f64>::infinity();
        f64 mx = -Limits<f64>::infinity();
        for (usize i = 0; i < n; ++i) {
            const f64 v = vget(i);
            if (v < mn) mn = v;
            if (v > mx) mx = v;
        }
        for (usize i = 0; i < n; ++i) out_col_major[i] = encode(vget(i), mn, mx);
    } else if (mode == WcodematMode::Row) {
        const usize plane = height * width;
        for (usize p = 0; p < pages; ++p) {
            const usize poff = p * plane;
            for (usize r = 0; r < height; ++r) {
                f64 mn = Limits<f64>::infinity();
                f64 mx = -Limits<f64>::infinity();
                for (usize c = 0; c < width; ++c) {
                    const f64 v = vget(poff + c * height + r);
                    if (v < mn) mn = v;
                    if (v > mx) mx = v;
                }
                for (usize c = 0; c < width; ++c) {
                    out_col_major[poff + c * height + r] =
                        encode(vget(poff + c * height + r), mn, mx);
                }
            }
        }
    } else {
        const usize plane = height * width;
        for (usize p = 0; p < pages; ++p) {
            const usize poff = p * plane;
            for (usize c = 0; c < width; ++c) {
                f64 mn = Limits<f64>::infinity();
                f64 mx = -Limits<f64>::infinity();
                for (usize r = 0; r < height; ++r) {
                    const f64 v = vget(poff + c * height + r);
                    if (v < mn) mn = v;
                    if (v > mx) mx = v;
                }
                for (usize r = 0; r < height; ++r) {
                    out_col_major[poff + c * height + r] =
                        encode(vget(poff + c * height + r), mn, mx);
                }
            }
        }
    }
    return Error::ok();
}

f64 shannon_entropy(ArrayRef<f64> hist_counts) noexcept {
    f64 total = 0.0;
    for (usize i = 0; i < hist_counts.size(); ++i) {
        if (hist_counts[i] > 0.0 && is_finite(hist_counts[i])) total += hist_counts[i];
    }
    if (!(total > 0.0)) return 0.0;
    f64 h = 0.0;
    for (usize i = 0; i < hist_counts.size(); ++i) {
        if (!(hist_counts[i] > 0.0) || !is_finite(hist_counts[i])) continue;
        const f64 p = hist_counts[i] / total;
        h -= p * (keel::log(p) / kLn2);
    }
    return h;
}

} // namespace stem::image
