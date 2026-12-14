#include "stem/image.h"

#include "keel/math.h"

using namespace keel;

namespace stem::image {

namespace {

constexpr f64 kGAtRb[25] = {
    0.0, 0.0, -1.0, 0.0, 0.0,
    0.0, 0.0,  2.0, 0.0, 0.0,
   -1.0, 2.0,  4.0, 2.0, -1.0,
    0.0, 0.0,  2.0, 0.0, 0.0,
    0.0, 0.0, -1.0, 0.0, 0.0,
};

constexpr f64 kCAtGSameRow[25] = {
    0.0,  0.0, 0.5,  0.0,  0.0,
    0.0, -1.0, 0.0, -1.0,  0.0,
   -1.0,  4.0, 5.0,  4.0, -1.0,
    0.0, -1.0, 0.0, -1.0,  0.0,
    0.0,  0.0, 0.5,  0.0,  0.0,
};

constexpr f64 kCAtGDiffRow[25] = {
    0.0,  0.0, -1.0,  0.0, 0.0,
    0.0, -1.0,  4.0, -1.0, 0.0,
    0.5,  0.0,  5.0,  0.0, 0.5,
    0.0, -1.0,  4.0, -1.0, 0.0,
    0.0,  0.0, -1.0,  0.0, 0.0,
};

constexpr f64 kCAtC2[25] = {
    0.0,   0.0, -1.5, 0.0,  0.0,
    0.0,   2.0,  0.0, 2.0,  0.0,
   -1.5,   0.0,  6.0, 0.0, -1.5,
    0.0,   2.0,  0.0, 2.0,  0.0,
    0.0,   0.0, -1.5, 0.0,  0.0,
};

inline i32 mirror1(i32 k, i32 n) noexcept {
    if (n <= 1) return 0;
    const i32 period = 2 * (n - 1);
    i32 m = k % period;
    if (m < 0) m += period;
    if (m >= n) m = period - m;
    return m;
}

inline f64 sample_m(const f64* mosaic, i32 r, i32 c, usize m, usize n) noexcept {
    const i32 rp = mirror1(r, as<i32>(m));
    const i32 cp = mirror1(c, as<i32>(n));
    return mosaic[as<usize>(rp) + as<usize>(cp) * m];
}

inline f64 conv5(const f64* mosaic, i32 r, i32 c, usize m, usize n, const f64* k) noexcept {
    f64 acc = 0.0;
    for (i32 dr = -2; dr <= 2; ++dr) {
        for (i32 dc = -2; dc <= 2; ++dc) {
            const f64 w = k[(dr + 2) * 5 + (dc + 2)];
            if (w != 0.0) {
                acc += w * sample_m(mosaic, r + dr, c + dc, m, n);
            }
        }
    }
    return acc * 0.125;
}

inline f64 clamp_pixel(f64 v, f64 max_val) noexcept {
    if (keel::is_nan(v)) return v;
    if (v < 0.0) v = 0.0;
    if (max_val > 0.0 && v > max_val) v = max_val;
    return v;
}

} // namespace

Error demosaic_mhc(MatRef<f64> mosaic, BayerPattern pattern, f64 max_val, MutMatRef<f64> out_r,
                   MutMatRef<f64> out_g, MutMatRef<f64> out_b) noexcept {
    const usize height = mosaic.rows();
    const usize width = mosaic.cols();
    if (mosaic.empty() || height < 2u || width < 2u || (height % 2u) != 0u ||
        (width % 2u) != 0u || keel::is_nan(max_val) || out_r.rows() != height ||
        out_r.cols() != width || out_g.rows() != height || out_g.cols() != width ||
        out_b.rows() != height || out_b.cols() != width) {
        return Error{ErrorCode::InvalidArgument, 0};
    }

    i32 r_par_r = 1;
    i32 r_par_c = 1;
    i32 b_par_r = 0;
    i32 b_par_c = 0;
    switch (pattern) {
        case BayerPattern::Rggb: r_par_r = 1; r_par_c = 1; b_par_r = 0; b_par_c = 0; break;
        case BayerPattern::Bggr: r_par_r = 0; r_par_c = 0; b_par_r = 1; b_par_c = 1; break;
        case BayerPattern::Grbg: r_par_r = 1; r_par_c = 0; b_par_r = 0; b_par_c = 1; break;
        case BayerPattern::Gbrg: r_par_r = 0; r_par_c = 1; b_par_r = 1; b_par_c = 0; break;
    }

    const f64* m_ptr = mosaic.data();
    f64* r_ptr = out_r.data();
    f64* g_ptr = out_g.data();
    f64* b_ptr = out_b.data();

    for (i32 c = 0; c < as<i32>(width); ++c) {
        const i32 c1 = c + 1;
        for (i32 r = 0; r < as<i32>(height); ++r) {
            const i32 r1 = r + 1;
            const bool is_r = ((r1 & 1) == r_par_r) && ((c1 & 1) == r_par_c);
            const bool is_b = ((r1 & 1) == b_par_r) && ((c1 & 1) == b_par_c);

            f64 rv = 0.0;
            f64 gv = 0.0;
            f64 bv = 0.0;
            const f64 mv = sample_m(m_ptr, r, c, height, width);
            if (is_r) {
                rv = mv;
                gv = conv5(m_ptr, r, c, height, width, kGAtRb);
                bv = conv5(m_ptr, r, c, height, width, kCAtC2);
            } else if (is_b) {
                bv = mv;
                gv = conv5(m_ptr, r, c, height, width, kGAtRb);
                rv = conv5(m_ptr, r, c, height, width, kCAtC2);
            } else {
                gv = mv;
                const bool g_in_r_row = ((r1 & 1) == r_par_r);
                if (g_in_r_row) {
                    rv = conv5(m_ptr, r, c, height, width, kCAtGSameRow);
                    bv = conv5(m_ptr, r, c, height, width, kCAtGDiffRow);
                } else {
                    rv = conv5(m_ptr, r, c, height, width, kCAtGDiffRow);
                    bv = conv5(m_ptr, r, c, height, width, kCAtGSameRow);
                }
            }

            const usize idx = as<usize>(r) + as<usize>(c) * height;
            auto finalize = [max_val](f64 v) noexcept -> f64 {
                const f64 cl = clamp_pixel(v, max_val);
                return (max_val > 0.0) ? keel::floor(cl) : cl;
            };
            r_ptr[idx] = finalize(rv);
            g_ptr[idx] = finalize(gv);
            b_ptr[idx] = finalize(bv);
        }
    }
    return Error::ok();
}

} // namespace stem::image
