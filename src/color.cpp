#include "stem/image.h"

#include "image_kernels.h"
#include "keel/algo.h"
#include "keel/arena.h"
#include "keel/hash_map.h"
#include "keel/hash_set.h"
#include "keel/math.h"
#include "keel/static_array.h"

using namespace keel;

namespace stem::image {

namespace {

constexpr f64 kXyzXn = 0.95047;
constexpr f64 kXyzYn = 1.00000;
constexpr f64 kXyzZn = 1.08883;

[[nodiscard]] f64 f_lab(f64 t) noexcept {
    constexpr f64 delta = 6.0 / 29.0;
    constexpr f64 delta3 = delta * delta * delta;
    if (t > delta3) {
        return keel::cbrt(t);
    }
    return t / (3.0 * delta * delta) + 4.0 / 29.0;
}

[[nodiscard]] f64 finv_lab(f64 t) noexcept {
    constexpr f64 delta = 6.0 / 29.0;
    if (t > delta) {
        return t * t * t;
    }
    return 3.0 * delta * delta * (t - 4.0 / 29.0);
}

[[nodiscard]] f64 signed_srgb_encode(f64 c) noexcept {
    return (c >= 0.0) ? linear_to_srgb(c) : -linear_to_srgb(-c);
}

template <typename Fn>
Error apply_planar3(ArrayRef<f64> a, ArrayRef<f64> b, ArrayRef<f64> c, MutArrayRef<f64> o0,
                    MutArrayRef<f64> o1, MutArrayRef<f64> o2, Fn fn) noexcept {
    const usize n = a.size();
    if (b.size() != n || c.size() != n || o0.size() < n || o1.size() < n || o2.size() < n) {
        return Error{ErrorCode::InvalidArgument, 0};
    }
    for (usize i = 0; i < n; ++i) {
        const Color3 out = fn(a[i], b[i], c[i]);
        o0[i] = out.c0;
        o1[i] = out.c1;
        o2[i] = out.c2;
    }
    return Error::ok();
}

} // namespace

f64 rgb_to_gray(f64 r, f64 g, f64 b) noexcept {
    return detail::kLumaR * r + detail::kLumaG * g + detail::kLumaB * b;
}

f64 srgb_to_linear(f64 c) noexcept {
    return (c <= 0.04045) ? (c / 12.92) : keel::pow((c + 0.055) / 1.055, 2.4);
}

f64 linear_to_srgb(f64 c) noexcept {
    return (c <= 0.0031308) ? (12.92 * c) : (1.055 * keel::pow(c, 1.0 / 2.4) - 0.055);
}

Color3 rgb_to_hsv(f64 r, f64 g, f64 b) noexcept {
    if (keel::is_nan(r) || keel::is_nan(g) || keel::is_nan(b)) {
        return Color3{kNaN, kNaN, kNaN};
    }
    const f64 cmax = keel::max(r, keel::max(g, b));
    const f64 cmin = keel::min(r, keel::min(g, b));
    const f64 delta = cmax - cmin;
    f64 h = 0.0;
    if (delta > 0.0) {
        if (cmax == r) {
            h = keel::fmod((g - b) / delta, 6.0) / 6.0;
        } else if (cmax == g) {
            h = ((b - r) / delta + 2.0) / 6.0;
        } else {
            h = ((r - g) / delta + 4.0) / 6.0;
        }
        if (h < 0.0) h += 1.0;
    }
    const f64 s = (cmax == 0.0) ? 0.0 : (delta / cmax);
    return Color3{h, s, cmax};
}

Color3 hsv_to_rgb(f64 h, f64 s, f64 v) noexcept {
    if (!keel::is_finite(h) || keel::is_nan(s) || keel::is_nan(v)) {
        return Color3{kNaN, kNaN, kNaN};
    }
    h = h - keel::floor(h);
    const f64 h6 = h * 6.0;
    i32 sector = as<i32>(keel::floor(h6));
    const f64 f = h6 - as<f64>(sector);
    sector = ((sector % 6) + 6) % 6;
    const f64 p = v * (1.0 - s);
    const f64 q = v * (1.0 - s * f);
    const f64 t = v * (1.0 - s * (1.0 - f));
    switch (sector) {
        case 0: return Color3{v, t, p};
        case 1: return Color3{q, v, p};
        case 2: return Color3{p, v, t};
        case 3: return Color3{p, q, v};
        case 4: return Color3{t, p, v};
        default: return Color3{v, p, q};
    }
}

Color3 rgb_to_ntsc(f64 r, f64 g, f64 b) noexcept {
    const f64 y = 0.2989360212937755 * r + 0.5870430744511212 * g + 0.1140209042551033 * b;
    const f64 i = 0.5959457430707994 * r - 0.2743886357457893 * g - 0.3215571073250100 * b;
    const f64 q = 0.2114973403068283 * r - 0.5229106903029738 * g + 0.3114133499961453 * b;
    return Color3{y, i, q};
}

Color3 ntsc_to_rgb(f64 y, f64 i, f64 q) noexcept {
    f64 r = y + 0.956 * i + 0.621 * q;
    f64 g = y - 0.272 * i - 0.647 * q;
    f64 b = y - 1.106 * i + 1.703 * q;
    if (r < 0.0) r = 0.0;
    if (g < 0.0) g = 0.0;
    if (b < 0.0) b = 0.0;
    const f64 m = keel::max(r, keel::max(g, b));
    if (m > 1.0) {
        r /= m;
        g /= m;
        b /= m;
    }
    return Color3{r, g, b};
}

Color3 rgb_to_ycbcr(f64 r, f64 g, f64 b) noexcept {
    const f64 y = (65.481 * r + 128.553 * g + 24.966 * b + 16.0) / 255.0;
    const f64 cb = (-37.797 * r - 74.203 * g + 112.0 * b + 128.0) / 255.0;
    const f64 cr = (112.0 * r - 93.786 * g - 18.214 * b + 128.0) / 255.0;
    return Color3{y, cb, cr};
}

Color3 ycbcr_to_rgb(f64 y, f64 cb, f64 cr) noexcept {
    const f64 yp = 255.0 * y - 16.0;
    const f64 cbp = 255.0 * cb - 128.0;
    const f64 crp = 255.0 * cr - 128.0;
    const f64 r = keel::clamp(
        0.0045662100456621011 * yp + 1.1808799897946412e-09 * cbp + 0.0062589289699439363 * crp,
        0.0, 1.0);
    const f64 g = keel::clamp(
        0.0045662100456621011 * yp - 0.0015363236860449021 * cbp - 0.003188110949655707 * crp,
        0.0, 1.0);
    const f64 b = keel::clamp(
        0.0045662100456621011 * yp + 0.0079107162335547414 * cbp + 1.1977497040190077e-08 * crp,
        0.0, 1.0);
    return Color3{r, g, b};
}

Color3 rgb_to_xyz(f64 r, f64 g, f64 b) noexcept {
    const f64 rl = srgb_to_linear(r);
    const f64 gl = srgb_to_linear(g);
    const f64 bl = srgb_to_linear(b);
    const f64 x = 0.4124564 * rl + 0.3575761 * gl + 0.1804375 * bl;
    const f64 y = 0.2126729 * rl + 0.7151522 * gl + 0.0721750 * bl;
    const f64 z = 0.0193339 * rl + 0.1191920 * gl + 0.9503041 * bl;
    return Color3{x, y, z};
}

Color3 xyz_to_rgb(f64 x, f64 y, f64 z) noexcept {
    const f64 rl = 3.2404542 * x - 1.5371385 * y - 0.4985314 * z;
    const f64 gl = -0.9692660 * x + 1.8760108 * y + 0.0415560 * z;
    const f64 bl = 0.0556434 * x - 0.2040259 * y + 1.0572252 * z;
    return Color3{signed_srgb_encode(rl), signed_srgb_encode(gl), signed_srgb_encode(bl)};
}

Color3 xyz_to_lab(f64 x, f64 y, f64 z) noexcept {
    const f64 fx = f_lab(x / kXyzXn);
    const f64 fy = f_lab(y / kXyzYn);
    const f64 fz = f_lab(z / kXyzZn);
    return Color3{116.0 * fy - 16.0, 500.0 * (fx - fy), 200.0 * (fy - fz)};
}

Color3 lab_to_xyz(f64 l, f64 a, f64 b) noexcept {
    const f64 fy = (l + 16.0) / 116.0;
    const f64 fx = fy + a / 500.0;
    const f64 fz = fy - b / 200.0;
    return Color3{kXyzXn * finv_lab(fx), kXyzYn * finv_lab(fy), kXyzZn * finv_lab(fz)};
}

Color3 rgb_to_lab(f64 r, f64 g, f64 b) noexcept {
    const Color3 xyz = rgb_to_xyz(r, g, b);
    return xyz_to_lab(xyz.c0, xyz.c1, xyz.c2);
}

Color3 lab_to_rgb(f64 l, f64 a, f64 b) noexcept {
    const Color3 xyz = lab_to_xyz(l, a, b);
    return xyz_to_rgb(xyz.c0, xyz.c1, xyz.c2);
}

Error rgb_to_gray_planar(ArrayRef<f64> r, ArrayRef<f64> g, ArrayRef<f64> b,
                         MutArrayRef<f64> gray) noexcept {
    const usize n = r.size();
    if (g.size() != n || b.size() != n || gray.size() < n) {
        return Error{ErrorCode::InvalidArgument, 0};
    }
    if (n == 0) {
        return Error::ok();
    }
    detail::rgb_to_gray_f64(r.data(), g.data(), b.data(), gray.data(), n);
    return Error::ok();
}

Error rgb_to_gray_planar(ArrayRef<f32> r, ArrayRef<f32> g, ArrayRef<f32> b,
                         MutArrayRef<f32> gray) noexcept {
    const usize n = r.size();
    if (g.size() != n || b.size() != n || gray.size() < n) {
        return Error{ErrorCode::InvalidArgument, 0};
    }
    if (n == 0) {
        return Error::ok();
    }
    detail::rgb_to_gray_f32(r.data(), g.data(), b.data(), gray.data(), n);
    return Error::ok();
}

Error rgb_to_gray_planar(ArrayRef<u8> r, ArrayRef<u8> g, ArrayRef<u8> b,
                         MutArrayRef<u8> gray) noexcept {
    const usize n = r.size();
    if (g.size() != n || b.size() != n || gray.size() < n) {
        return Error{ErrorCode::InvalidArgument, 0};
    }
    if (n == 0) {
        return Error::ok();
    }
    detail::rgb_to_gray_u8(r.data(), g.data(), b.data(), gray.data(), n);
    return Error::ok();
}

Error rgb_to_gray_planar(ArrayRef<u16> r, ArrayRef<u16> g, ArrayRef<u16> b,
                         MutArrayRef<u16> gray) noexcept {
    const usize n = r.size();
    if (g.size() != n || b.size() != n || gray.size() < n) {
        return Error{ErrorCode::InvalidArgument, 0};
    }
    if (n == 0) {
        return Error::ok();
    }
    detail::rgb_to_gray_u16(r.data(), g.data(), b.data(), gray.data(), n);
    return Error::ok();
}

Error rgb_to_gray_planar(ArrayRef<i16> r, ArrayRef<i16> g, ArrayRef<i16> b,
                         MutArrayRef<i16> gray) noexcept {
    const usize n = r.size();
    if (g.size() != n || b.size() != n || gray.size() < n) {
        return Error{ErrorCode::InvalidArgument, 0};
    }
    if (n == 0) {
        return Error::ok();
    }
    detail::rgb_to_gray_i16(r.data(), g.data(), b.data(), gray.data(), n);
    return Error::ok();
}

Error rgb_to_hsv_planar(ArrayRef<f64> r, ArrayRef<f64> g, ArrayRef<f64> b, MutArrayRef<f64> h,
                        MutArrayRef<f64> s, MutArrayRef<f64> v) noexcept {
    return apply_planar3(r, g, b, h, s, v, rgb_to_hsv);
}

Error hsv_to_rgb_planar(ArrayRef<f64> h, ArrayRef<f64> s, ArrayRef<f64> v, MutArrayRef<f64> r,
                        MutArrayRef<f64> g, MutArrayRef<f64> b) noexcept {
    return apply_planar3(h, s, v, r, g, b, hsv_to_rgb);
}

Error rgb_to_ycbcr_planar(ArrayRef<f64> r, ArrayRef<f64> g, ArrayRef<f64> b,
                          MutArrayRef<f64> y, MutArrayRef<f64> cb,
                          MutArrayRef<f64> cr) noexcept {
    return apply_planar3(r, g, b, y, cb, cr, rgb_to_ycbcr);
}

Error ycbcr_to_rgb_planar(ArrayRef<f64> y, ArrayRef<f64> cb, ArrayRef<f64> cr,
                          MutArrayRef<f64> r, MutArrayRef<f64> g,
                          MutArrayRef<f64> b) noexcept {
    return apply_planar3(y, cb, cr, r, g, b, ycbcr_to_rgb);
}

Error rgb_to_xyz_planar(ArrayRef<f64> r, ArrayRef<f64> g, ArrayRef<f64> b, MutArrayRef<f64> x,
                        MutArrayRef<f64> y, MutArrayRef<f64> z) noexcept {
    return apply_planar3(r, g, b, x, y, z, rgb_to_xyz);
}

Error xyz_to_rgb_planar(ArrayRef<f64> x, ArrayRef<f64> y, ArrayRef<f64> z, MutArrayRef<f64> r,
                        MutArrayRef<f64> g, MutArrayRef<f64> b) noexcept {
    return apply_planar3(x, y, z, r, g, b, xyz_to_rgb);
}

Error xyz_to_lab_planar(ArrayRef<f64> x, ArrayRef<f64> y, ArrayRef<f64> z, MutArrayRef<f64> l,
                        MutArrayRef<f64> a, MutArrayRef<f64> b) noexcept {
    return apply_planar3(x, y, z, l, a, b, xyz_to_lab);
}

Error lab_to_xyz_planar(ArrayRef<f64> l, ArrayRef<f64> a, ArrayRef<f64> b, MutArrayRef<f64> x,
                        MutArrayRef<f64> y, MutArrayRef<f64> z) noexcept {
    return apply_planar3(l, a, b, x, y, z, lab_to_xyz);
}

Error rgb_to_lab_planar(ArrayRef<f64> r, ArrayRef<f64> g, ArrayRef<f64> b, MutArrayRef<f64> l,
                        MutArrayRef<f64> a, MutArrayRef<f64> out_b) noexcept {
    return apply_planar3(r, g, b, l, a, out_b, rgb_to_lab);
}

Error lab_to_rgb_planar(ArrayRef<f64> l, ArrayRef<f64> a, ArrayRef<f64> in_b,
                        MutArrayRef<f64> r, MutArrayRef<f64> g, MutArrayRef<f64> b) noexcept {
    return apply_planar3(l, a, in_b, r, g, b, lab_to_rgb);
}

namespace {

constexpr f64 kMBt2020D65[9] = {
    0.637010191411101,     0.144615027396969, 0.168844781191930,
    0.262721717361640,     0.677989275502262, 0.059289007136098,
    4.994515405547190e-17, 0.028072328847647, 1.060757671152350,
};

struct BtWideParams {
    f64 alpha;
    f64 beta;
    f64 black_level;
    f64 nominal_peak;
};

bool resolve_bt_params(i32 bps, WideColorSpace cs, BtWideParams& out) noexcept {
    if (bps != 10 && bps != 12) {
        return false;
    }
    if (cs == WideColorSpace::Bt2020) {
        if (bps == 10) {
            out = BtWideParams{1.099, 0.018, 64.0, 940.0};
        } else {
            out = BtWideParams{1.0993, 0.0181, 256.0, 3760.0};
        }
        return true;
    }
    out = (bps == 10) ? BtWideParams{1.099, 0.018, 64.0, 940.0}
                      : BtWideParams{1.099, 0.018, 256.0, 3760.0};
    return true;
}

f64 bt_rgb2lin(f64 v, f64 alpha, f64 beta) noexcept {
    if (v < 4.5 * beta) {
        return v / 4.5;
    }
    return keel::pow((v + alpha - 1.0) / alpha, 1.0 / 0.45);
}

f64 bt_lin2rgb(f64 v, f64 alpha, f64 beta) noexcept {
    if (v < beta) {
        return 4.5 * v;
    }
    return alpha * keel::pow(v, 0.45) - (alpha - 1.0);
}

f64 hlg_rgb2lin(f64 v) noexcept {
    constexpr f64 a = 0.17883277;
    constexpr f64 b = 1.0 - 4.0 * a;
    const f64 c = 0.5 - a * keel::log(4.0 * a);
    if (v <= 0.5) {
        return (v * v) / 3.0;
    }
    return (keel::exp((v - c) / a) + b) / 12.0;
}

f64 hlg_lin2rgb(f64 v) noexcept {
    if (!(v > 0.0)) return 0.0;
    constexpr f64 a = 0.17883277;
    constexpr f64 b = 1.0 - 4.0 * a;
    const f64 c = 0.5 - a * keel::log(4.0 * a);
    if (v <= 1.0 / 12.0) {
        return keel::sqrt(3.0 * v);
    }
    return a * keel::log(12.0 * v - b) + c;
}

void mat3_inv(const f64 m[9], f64 inv[9]) noexcept {
    const f64 a = m[0];
    const f64 b = m[1];
    const f64 c = m[2];
    const f64 d = m[3];
    const f64 e = m[4];
    const f64 f = m[5];
    const f64 g = m[6];
    const f64 h = m[7];
    const f64 i = m[8];
    const f64 c00 = e * i - f * h;
    const f64 c01 = -(d * i - f * g);
    const f64 c02 = d * h - e * g;
    const f64 det = a * c00 + b * c01 + c * c02;
    const f64 id = 1.0 / det;
    inv[0] = c00 * id;
    inv[1] = -(b * i - c * h) * id;
    inv[2] = (b * f - c * e) * id;
    inv[3] = c01 * id;
    inv[4] = (a * i - c * g) * id;
    inv[5] = -(a * f - c * d) * id;
    inv[6] = c02 * id;
    inv[7] = -(a * h - b * g) * id;
    inv[8] = (a * e - b * d) * id;
}

u16 clamp_round_half_up_u16(f64 v) noexcept {
    if (!(v > 0.0)) return 0;
    if (v >= 65535.0) return 65535;
    return as<u16>(v + 0.5);
}

u16 clamp_round_u16(f64 v) noexcept {
    if (!keel::is_finite(v)) {
        return (v > 0.0) ? u16{65535} : u16{0};
    }
    const f64 r = keel::round(v);
    if (r <= 0.0) return 0;
    if (r >= 65535.0) return 65535;
    return as<u16>(r);
}

} // namespace

Error rgbwide_to_ycbcr_planar(ArrayRef<u16> r, ArrayRef<u16> g, ArrayRef<u16> b,
                              i32 bits_per_sample, MutArrayRef<u16> y, MutArrayRef<u16> cb,
                              MutArrayRef<u16> cr) noexcept {
    if (bits_per_sample != 10 && bits_per_sample != 12) {
        return Error{ErrorCode::InvalidArgument, 0};
    }
    const usize n = r.size();
    if (g.size() != n || b.size() != n || y.size() != n || cb.size() != n || cr.size() != n) {
        return Error{ErrorCode::InvalidArgument, 0};
    }
    const f64 black_level = (bits_per_sample == 10) ? 64.0 : 256.0;
    const f64 nominal_peak = (bits_per_sample == 10) ? 940.0 : 3760.0;
    const f64 nominal_range = nominal_peak - black_level;
    const f64 scale = (bits_per_sample == 10) ? 4.0 : 16.0;
    for (usize i = 0; i < n; ++i) {
        const f64 rn = (as<f64>(r[i]) - black_level) / nominal_range;
        const f64 gn = (as<f64>(g[i]) - black_level) / nominal_range;
        const f64 bn = (as<f64>(b[i]) - black_level) / nominal_range;
        const f64 yv = 0.2627 * rn + 0.6780 * gn + 0.0593 * bn;
        const f64 cbv = (bn - yv) / 1.8814;
        const f64 crv = (rn - yv) / 1.4746;
        y[i] = clamp_round_half_up_u16((219.0 * yv + 16.0) * scale);
        cb[i] = clamp_round_half_up_u16((224.0 * cbv + 128.0) * scale);
        cr[i] = clamp_round_half_up_u16((224.0 * crv + 128.0) * scale);
    }
    return Error::ok();
}

Error ycbcr_to_rgbwide_planar(ArrayRef<u16> y, ArrayRef<u16> cb, ArrayRef<u16> cr,
                              i32 bits_per_sample, MutArrayRef<u16> r, MutArrayRef<u16> g,
                              MutArrayRef<u16> b) noexcept {
    if (bits_per_sample != 10 && bits_per_sample != 12) {
        return Error{ErrorCode::InvalidArgument, 0};
    }
    const usize n = y.size();
    if (cb.size() != n || cr.size() != n || r.size() != n || g.size() != n || b.size() != n) {
        return Error{ErrorCode::InvalidArgument, 0};
    }
    const f64 yzero = (bits_per_sample == 10) ? 64.0 : 256.0;
    const f64 yrange = (bits_per_sample == 10) ? 876.0 : 3504.0;
    const f64 chromazero = (bits_per_sample == 10) ? 512.0 : 2048.0;
    const f64 chromarange = (bits_per_sample == 10) ? 896.0 : 3584.0;
    const f64 black_level = yzero;
    const f64 nominal_range = yrange;
    for (usize i = 0; i < n; ++i) {
        const f64 yn = (as<f64>(y[i]) - yzero) / yrange;
        const f64 cbn = (as<f64>(cb[i]) - chromazero) / chromarange;
        const f64 crn = (as<f64>(cr[i]) - chromazero) / chromarange;
        const f64 rv = 1.4746 * crn + yn;
        const f64 bv = 1.8814 * cbn + yn;
        const f64 gv = (yn - 0.2627 * rv - 0.0593 * bv) / 0.6780;
        r[i] = clamp_round_half_up_u16(rv * nominal_range + black_level);
        g[i] = clamp_round_half_up_u16(gv * nominal_range + black_level);
        b[i] = clamp_round_half_up_u16(bv * nominal_range + black_level);
    }
    return Error::ok();
}

Error rgbwide_to_xyz_planar(ArrayRef<f64> r, ArrayRef<f64> g, ArrayRef<f64> b,
                            i32 bits_per_sample, WideColorSpace cs, MutArrayRef<f64> x,
                            MutArrayRef<f64> y, MutArrayRef<f64> z) noexcept {
    BtWideParams p{};
    if (!resolve_bt_params(bits_per_sample, cs, p)) {
        return Error{ErrorCode::InvalidArgument, 0};
    }
    const usize n = r.size();
    if (g.size() != n || b.size() != n || x.size() != n || y.size() != n || z.size() != n) {
        return Error{ErrorCode::InvalidArgument, 0};
    }
    const f64 nominal_range = p.nominal_peak - p.black_level;
    const bool use_hlg = (cs == WideColorSpace::Bt2100Hlg);
    for (usize i = 0; i < n; ++i) {
        const f64 nr = (r[i] - p.black_level) / nominal_range;
        const f64 ng = (g[i] - p.black_level) / nominal_range;
        const f64 nb = (b[i] - p.black_level) / nominal_range;
        const f64 lr = use_hlg ? hlg_rgb2lin(nr) : bt_rgb2lin(nr, p.alpha, p.beta);
        const f64 lg = use_hlg ? hlg_rgb2lin(ng) : bt_rgb2lin(ng, p.alpha, p.beta);
        const f64 lb = use_hlg ? hlg_rgb2lin(nb) : bt_rgb2lin(nb, p.alpha, p.beta);
        x[i] = kMBt2020D65[0] * lr + kMBt2020D65[1] * lg + kMBt2020D65[2] * lb;
        y[i] = kMBt2020D65[3] * lr + kMBt2020D65[4] * lg + kMBt2020D65[5] * lb;
        z[i] = kMBt2020D65[6] * lr + kMBt2020D65[7] * lg + kMBt2020D65[8] * lb;
    }
    return Error::ok();
}

Error xyz_to_rgbwide_planar(ArrayRef<f64> x, ArrayRef<f64> y, ArrayRef<f64> z,
                            i32 bits_per_sample, WideColorSpace cs, MutArrayRef<u16> r,
                            MutArrayRef<u16> g, MutArrayRef<u16> b) noexcept {
    BtWideParams p{};
    if (!resolve_bt_params(bits_per_sample, cs, p)) {
        return Error{ErrorCode::InvalidArgument, 0};
    }
    const usize n = x.size();
    if (y.size() != n || z.size() != n || r.size() != n || g.size() != n || b.size() != n) {
        return Error{ErrorCode::InvalidArgument, 0};
    }
    const f64 nominal_range = p.nominal_peak - p.black_level;
    const bool use_hlg = (cs == WideColorSpace::Bt2100Hlg);
    f64 minv[9];
    mat3_inv(kMBt2020D65, minv);
    for (usize i = 0; i < n; ++i) {
        const f64 lr = max(0.0, minv[0] * x[i] + minv[1] * y[i] + minv[2] * z[i]);
        const f64 lg = max(0.0, minv[3] * x[i] + minv[4] * y[i] + minv[5] * z[i]);
        const f64 lb = max(0.0, minv[6] * x[i] + minv[7] * y[i] + minv[8] * z[i]);
        const f64 nr = use_hlg ? hlg_lin2rgb(lr) : bt_lin2rgb(lr, p.alpha, p.beta);
        const f64 ng = use_hlg ? hlg_lin2rgb(lg) : bt_lin2rgb(lg, p.alpha, p.beta);
        const f64 nb = use_hlg ? hlg_lin2rgb(lb) : bt_lin2rgb(lb, p.alpha, p.beta);
        r[i] = clamp_round_u16(nr * nominal_range + p.black_level);
        g[i] = clamp_round_u16(ng * nominal_range + p.black_level);
        b[i] = clamp_round_u16(nb * nominal_range + p.black_level);
    }
    return Error::ok();
}

Error rgb_to_ind_nearest_planar(ArrayRef<f64> r, ArrayRef<f64> g, ArrayRef<f64> b,
                                ArrayRef<f64> cmap_r, ArrayRef<f64> cmap_g,
                                ArrayRef<f64> cmap_b,
                                MutArrayRef<u32> out_idx_0based) noexcept {
    const usize n = r.size();
    const usize k_cnt = cmap_r.size();
    if (g.size() != n || b.size() != n || out_idx_0based.size() != n || cmap_g.size() != k_cnt
        || cmap_b.size() != k_cnt || k_cnt == 0) {
        return Error{ErrorCode::InvalidArgument, 0};
    }
    for (usize i = 0; i < n; ++i) {
        const f64 rv = r[i];
        const f64 gv = g[i];
        const f64 bv = b[i];
        f64 best_dist = Limits<f64>::infinity();
        usize best_k = 0;
        for (usize k = 0; k < k_cnt; ++k) {
            const f64 dr = rv - cmap_r[k];
            const f64 dg = gv - cmap_g[k];
            const f64 db = bv - cmap_b[k];
            const f64 d2 = dr * dr + dg * dg + db * db;
            if (d2 < best_dist) {
                best_dist = d2;
                best_k = k;
            }
        }
        out_idx_0based[i] = as<u32>(best_k);
    }
    return Error::ok();
}

Result<PlanarColormap> colormap_unique(ArrayRef<usize> idx_0based_in, ArrayRef<f64> map_r,
                                       ArrayRef<f64> map_g, ArrayRef<f64> map_b,
                                       MutArrayRef<usize> out_idx_0based, Allocator* alloc) {
    const usize m = map_r.size();
    const usize n = idx_0based_in.size();
    if (map_g.size() != m || map_b.size() != m || out_idx_0based.size() != n) {
        return ErrorCode::InvalidArgument;
    }
    PlanarColormap out(alloc);
    if (m == 0) {
        if (n == 0) return out;
        return ErrorCode::InvalidArgument;
    }
    for (usize k = 0; k < m; ++k) {
        if (!keel::is_finite(map_r[k]) || !keel::is_finite(map_g[k]) ||
            !keel::is_finite(map_b[k])) {
            return ErrorCode::InvalidArgument;
        }
    }

    ArenaTemp scratch = keel::get_scratch(alloc);
    Allocator* a = scratch.allocator();
    constexpr f64 kTol = 1.0 / 1024.0;
    Array<f64> qr(a);
    Array<f64> qg(a);
    Array<f64> qb(a);
    qr.resize(m);
    qg.resize(m);
    qb.resize(m);
    for (usize k = 0; k < m; ++k) {
        qr[k] = keel::round(map_r[k] / kTol) * kTol;
        qg[k] = keel::round(map_g[k] / kTol) * kTol;
        qb[k] = keel::round(map_b[k] / kTol) * kTol;
    }

    Array<usize> ndx(a);
    ndx.resize(m);
    for (usize k = 0; k < m; ++k) {
        ndx[k] = k;
    }
    sort(ndx.begin(), ndx.end(), [&](usize x, usize y) noexcept {
        if (qb[x] != qb[y]) return qb[x] < qb[y];
        if (qg[x] != qg[y]) return qg[x] < qg[y];
        return qr[x] < qr[y];
    });

    Array<usize> pos(a);
    pos.resize(m);
    for (usize k = 0; k < m; ++k) {
        pos[ndx[k]] = k;
    }

    Array<u8> dup(a);
    dup.assign(m > 0 ? (m - 1) : 0, u8{0});
    for (usize k = 0; k + 1 < m; ++k) {
        const usize x = ndx[k];
        const usize y = ndx[k + 1];
        const bool same = (keel::abs(qr[x] - qr[y]) < kTol) && (keel::abs(qg[x] - qg[y]) < kTol)
                       && (keel::abs(qb[x] - qb[y]) < kTol);
        dup[k] = same ? u8{1} : u8{0};
    }

    Array<usize> loc(a);
    loc.resize(m);
    usize csum = 0;
    for (usize k = 0; k < m; ++k) {
        loc[k] = k - csum;
        if (k < dup.size()) {
            csum += dup[k];
        }
    }

    for (usize i = 0; i < n; ++i) {
        const usize orig = idx_0based_in[i];
        if (orig >= m) {
            return ErrorCode::InvalidArgument;
        }
        out_idx_0based[i] = loc[pos[orig]];
    }

    Array<usize> kept_ndx(a);
    kept_ndx.reserve(m);
    for (usize k = 0; k < m; ++k) {
        if (!(k < dup.size() && dup[k])) {
            kept_ndx.push_back(ndx[k]);
        }
    }
    const usize nmap1 = kept_ndx.size();

    Array<usize> nuse(a);
    nuse.assign(nmap1, usize{0});
    for (usize i = 0; i < n; ++i) {
        if (out_idx_0based[i] < nmap1) {
            ++nuse[out_idx_0based[i]];
        }
    }

    Array<usize> loc2(a);
    loc2.resize(nmap1);
    usize unused_so_far = 0;
    for (usize k = 0; k < nmap1; ++k) {
        if (nuse[k] == 0) {
            ++unused_so_far;
        }
        loc2[k] = k - unused_so_far;
    }
    for (usize i = 0; i < n; ++i) {
        out_idx_0based[i] = loc2[out_idx_0based[i]];
    }

    for (usize k = 0; k < nmap1; ++k) {
        if (nuse[k] > 0) {
            const usize src = kept_ndx[k];
            out.r.push_back(qr[src]);
            out.g.push_back(qg[src]);
            out.b.push_back(qb[src]);
        }
    }
    return out;
}

Result<PlanarColormap> greedy_graph_coloring_2d(MatRef<i32> labels, ArrayRef<f64> cmap_r,
                                                ArrayRef<f64> cmap_g, ArrayRef<f64> cmap_b,
                                                Allocator* alloc) {
    if (labels.empty()) {
        return ErrorCode::InvalidArgument;
    }
    const usize height = labels.rows();
    const usize width = labels.cols();
    const usize total = labels.size();
    const ArrayRef<i32> labels_col_major(labels.data(), total);
    const usize nc_in = cmap_r.size();
    if (cmap_g.size() != nc_in || cmap_b.size() != nc_in || nc_in == 0) {
        return ErrorCode::InvalidArgument;
    }
    PlanarColormap out(alloc);

    bool tf_zero = false;
    for (usize i = 0; i < total; ++i) {
        if (labels_col_major[i] < 0) {
            return ErrorCode::InvalidArgument;
        }
        if (labels_col_major[i] == 0) {
            tf_zero = true;
        }
    }
    if (tf_zero) {
        for (usize i = 0; i < total; ++i) {
            if (labels_col_major[i] == Limits<i32>::kMax) {
                return ErrorCode::InvalidArgument;
            }
        }
    }

    ArenaTemp scratch = keel::get_scratch(alloc);
    Allocator* a = scratch.allocator();
    Array<i32> lab(a);
    lab.resize(total);
    for (usize i = 0; i < total; ++i) {
        lab[i] = labels_col_major[i] + (tf_zero ? 1 : 0);
    }

    Array<f64> cr(a);
    Array<f64> cg(a);
    Array<f64> cb(a);
    if (tf_zero) {
        cr.reserve(nc_in + 1);
        cg.reserve(nc_in + 1);
        cb.reserve(nc_in + 1);
        cr.push_back(cmap_r[0]);
        cg.push_back(cmap_g[0]);
        cb.push_back(cmap_b[0]);
    }
    for (usize i = 0; i < nc_in; ++i) {
        cr.push_back(cmap_r[i]);
        cg.push_back(cmap_g[i]);
        cb.push_back(cmap_b[i]);
    }
    const usize nc = cr.size();

    // Build 8-conn adjacency edges between distinct labels.
    struct Edge {
        i32 u;
        i32 v;
    };
    Array<Edge> edges(a);
    i32 max_label = 0;
    for (usize r = 0; r < height; ++r) {
        for (usize c = 0; c < width; ++c) {
            const i32 u = lab[c * height + r];
            if (u > max_label) max_label = u;
            static constexpr i32 kOff[4][2] = {{1, 0}, {0, 1}, {1, 1}, {1, -1}};
            for (i32 oi = 0; oi < 4; ++oi) {
                const usize rr = r + as<usize>(kOff[oi][0]);
                const i64 cc = as<i64>(c) + kOff[oi][1];
                if (rr >= height || cc < 0 || as<usize>(cc) >= width) {
                    continue;
                }
                const i32 v = lab[as<usize>(cc) * height + rr];
                if (u == v) {
                    continue;
                }
                const i32 x = min(u, v);
                const i32 y = max(u, v);
                edges.push_back(Edge{x, y});
            }
        }
    }

    auto copy_fallback = [&]() {
        out.r.resize(nc_in);
        out.g.resize(nc_in);
        out.b.resize(nc_in);
        for (usize i = 0; i < nc_in; ++i) {
            out.r[i] = cmap_r[i];
            out.g[i] = cmap_g[i];
            out.b[i] = cmap_b[i];
        }
    };

    if (edges.empty() || max_label <= 0) {
        copy_fallback();
        return out;
    }

    sort(edges.begin(), edges.end(), [](const Edge& x, const Edge& y) noexcept {
        if (x.u != y.u) return x.u < y.u;
        return x.v < y.v;
    });
    usize u_cnt = 1;
    for (usize i = 1; i < edges.size(); ++i) {
        if (edges[i].u != edges[u_cnt - 1].u || edges[i].v != edges[u_cnt - 1].v) {
            edges[u_cnt++] = edges[i];
        }
    }
    edges.resize(u_cnt);

    // Chromatic upper bound (max degree + 1).
    HashMap<i32, i32> deg(a);
    for (usize i = 0; i < edges.size(); ++i) {
        if (i32* p = deg.get(edges[i].u)) {
            ++(*p);
        } else {
            deg.put(edges[i].u, 1);
        }
        if (i32* p = deg.get(edges[i].v)) {
            ++(*p);
        } else {
            deg.put(edges[i].v, 1);
        }
    }
    i32 max_deg = 0;
    for (const auto& kv : deg) {
        if (kv.value > max_deg) {
            max_deg = kv.value;
        }
    }
    usize pal_k = as<usize>(max_deg + 1);
    if (pal_k > nc) {
        pal_k = nc;
    }

    // Select pal_k maximally distinct colors from (cr, cg, cb).
    Array<f64> pr(a);
    Array<f64> pg(a);
    Array<f64> pb(a);
    pr.resize(pal_k);
    pg.resize(pal_k);
    pb.resize(pal_k);
    Array<u8> picked(a);
    picked.assign(nc, u8{0});
    Array<f64> dist_sum(a);
    dist_sum.assign(nc, 0.0);
    const usize last = nc - 1;
    picked[last] = 1;
    pr[0] = cr[last];
    pg[0] = cg[last];
    pb[0] = cb[last];
    for (usize i = 0; i < nc; ++i) {
        if (!picked[i]) {
            const f64 dr = cr[i] - cr[last];
            const f64 dg = cg[i] - cg[last];
            const f64 db = cb[i] - cb[last];
            dist_sum[i] = keel::sqrt(dr * dr + dg * dg + db * db);
        }
    }
    for (usize k = 1; k < pal_k; ++k) {
        i64 best = -1;
        f64 bv = -1.0;
        for (usize i = 0; i < nc; ++i) {
            if (!picked[i] && dist_sum[i] > bv) {
                bv = dist_sum[i];
                best = as<i64>(i);
            }
        }
        if (best < 0) {
            break;
        }
        const usize bu = as<usize>(best);
        picked[bu] = 1;
        pr[k] = cr[bu];
        pg[k] = cg[bu];
        pb[k] = cb[bu];
        for (usize i = 0; i < nc; ++i) {
            if (!picked[i]) {
                const f64 dr = cr[i] - cr[bu];
                const f64 dg = cg[i] - cg[bu];
                const f64 db = cb[i] - cb[bu];
                dist_sum[i] += keel::sqrt(dr * dr + dg * dg + db * db);
            }
        }
    }

    // Build CSR adjacency list for nodes 0..max_label.
    const usize num_nodes = as<usize>(max_label);
    Array<usize> adj_cnt(a);
    adj_cnt.assign(num_nodes + 1, usize{0});
    for (usize i = 0; i < edges.size(); ++i) {
        if (edges[i].u >= 0 && edges[i].v >= 0) {
            ++adj_cnt[as<usize>(edges[i].u)];
            ++adj_cnt[as<usize>(edges[i].v)];
        }
    }
    Array<usize> adj_off(a);
    adj_off.resize(num_nodes + 2);
    adj_off[0] = 0;
    for (usize i = 0; i <= num_nodes; ++i) {
        adj_off[i + 1] = adj_off[i] + adj_cnt[i];
    }
    Array<i32> adj_data(a);
    adj_data.resize(adj_off[num_nodes + 1]);
    Array<usize> adj_cur(a);
    adj_cur.resize(num_nodes + 1);
    for (usize i = 0; i <= num_nodes; ++i) {
        adj_cur[i] = adj_off[i];
    }
    for (usize i = 0; i < edges.size(); ++i) {
        if (edges[i].u >= 0 && edges[i].v >= 0) {
            adj_data[adj_cur[as<usize>(edges[i].u)]++] = edges[i].v;
            adj_data[adj_cur[as<usize>(edges[i].v)]++] = edges[i].u;
        }
    }
    for (usize i = 0; i <= num_nodes; ++i) {
        sort(adj_data.data() + adj_off[i], adj_data.data() + adj_off[i + 1]);
    }

    i32 first_node = Limits<i32>::kMax;
    for (usize i = 0; i < total; ++i) {
        if (lab[i] > 0 && lab[i] < first_node) {
            first_node = lab[i];
        }
    }
    if (first_node == Limits<i32>::kMax) {
        copy_fallback();
        return out;
    }

    Array<i32> colored_idx(a);
    colored_idx.assign(num_nodes + 1, i32{0});
    Array<u8> visited(a);
    visited.assign(num_nodes + 1, u8{0});
    Array<i32> queue(a);
    queue.reserve(num_nodes);
    queue.push_back(first_node);
    visited[as<usize>(first_node)] = 1;

    Array<f64> full_r(a);
    Array<f64> full_g(a);
    Array<f64> full_b(a);
    full_r.assign(nc, 0.0);
    full_g.assign(nc, 0.0);
    full_b.assign(nc, 0.0);

    usize head = 0;
    Array<i32> vis_nb(a);
    while (head < queue.size()) {
        const i32 cur = queue[head++];
        vis_nb.clear();
        const usize beg = adj_off[as<usize>(cur)];
        const usize end = adj_off[as<usize>(cur) + 1];
        for (usize j = beg; j < end; ++j) {
            const i32 nb = adj_data[j];
            if (!visited[as<usize>(nb)]) {
                visited[as<usize>(nb)] = 1;
                queue.push_back(nb);
            } else {
                vis_nb.push_back(nb);
            }
        }
        i32 new_idx = 1;
        if (head > 1) {
            HashSet<i32> used(a);
            for (usize j = 0; j < vis_nb.size(); ++j) {
                const i32 ci = colored_idx[as<usize>(vis_nb[j])];
                if (ci != 0) {
                    used.insert(ci);
                }
            }
            while (used.contains(new_idx)) {
                ++new_idx;
            }
            if (new_idx > as<i32>(pal_k)) {
                new_idx = as<i32>(pal_k);
            }
        }
        colored_idx[as<usize>(cur)] = new_idx;
        if (cur >= 1 && as<usize>(cur - 1) < nc) {
            full_r[as<usize>(cur - 1)] = pr[as<usize>(new_idx - 1)];
            full_g[as<usize>(cur - 1)] = pg[as<usize>(new_idx - 1)];
            full_b[as<usize>(cur - 1)] = pb[as<usize>(new_idx - 1)];
        }
    }

    for (usize i = 0; i < nc; ++i) {
        const usize l1 = i + 1;
        if (l1 <= num_nodes && !visited[l1]) {
            full_r[i] = cr[i];
            full_g[i] = cg[i];
            full_b[i] = cb[i];
        }
    }

    const usize offset = tf_zero ? 1 : 0;
    out.r.resize(nc_in);
    out.g.resize(nc_in);
    out.b.resize(nc_in);
    for (usize i = 0; i < nc_in; ++i) {
        out.r[i] = full_r[i + offset];
        out.g[i] = full_g[i + offset];
        out.b[i] = full_b[i + offset];
    }
    return out;
}

namespace {

[[nodiscard]] constexpr usize pixel_sample_bytes(PixelSampleType t) noexcept {
    switch (t) {
        case PixelSampleType::U8:
        case PixelSampleType::I8:
            return 1u;
        case PixelSampleType::U16:
        case PixelSampleType::I16:
            return 2u;
        case PixelSampleType::U32:
        case PixelSampleType::I32:
        case PixelSampleType::F32:
            return 4u;
        case PixelSampleType::F64:
            return 8u;
    }
    return 0u;
}

template <typename FloatT>
[[nodiscard]] Error interleaved_to_planar_impl(ByteRef interleaved, usize width, usize height,
                                               usize channels, usize row_stride_bytes,
                                               PixelSampleType sample_type,
                                               MutVolRef<FloatT> out_planar,
                                               bool normalize_integers) noexcept {
    if (width == 0u || height == 0u || channels == 0u || out_planar.empty() ||
        out_planar.extent(0) != height || out_planar.extent(1) != width ||
        out_planar.extent(2) != channels) {
        return Error{ErrorCode::InvalidArgument, 0};
    }
    const usize bps = pixel_sample_bytes(sample_type);
    if (bps == 0u || channels > Limits<usize>::kMax / bps ||
        width > Limits<usize>::kMax / (channels * bps)) {
        return Error{ErrorCode::InvalidArgument, 0};
    }
    const usize tight_row = width * channels * bps;
    const usize stride = (row_stride_bytes != 0u) ? row_stride_bytes : tight_row;
    if (stride < tight_row) return Error{ErrorCode::InvalidArgument, 0};
    if (height > 1u && stride > (Limits<usize>::kMax - tight_row) / (height - 1u)) {
        return Error{ErrorCode::OutOfRange, 0};
    }
    const usize required = (height - 1u) * stride + tight_row;
    if (interleaved.size() < required) return Error{ErrorCode::InvalidArgument, 0};

    const usize plane_stride = height * width;
    FloatT* dst = out_planar.data();
    const u8* src_base = interleaved.data();

    for (usize r = 0u; r < height; ++r) {
        const u8* row = src_base + r * stride;
        for (usize c = 0u; c < width; ++c) {
            const u8* px = row + c * channels * bps;
            const usize col_row_idx = c * height + r;
            for (usize ch = 0u; ch < channels; ++ch) {
                const u8* sp = px + ch * bps;
                f64 val = 0.0;
                switch (sample_type) {
                    case PixelSampleType::U8: {
                        const u8 v = sp[0];
                        val = normalize_integers ? (as<f64>(v) / 255.0) : as<f64>(v);
                        break;
                    }
                    case PixelSampleType::U16: {
                        u16 v = 0;
                        mem_copy(&v, sp, 2u);
                        val = normalize_integers ? (as<f64>(v) / 65535.0) : as<f64>(v);
                        break;
                    }
                    case PixelSampleType::U32: {
                        u32 v = 0;
                        mem_copy(&v, sp, 4u);
                        val = normalize_integers ? (as<f64>(v) / 4294967295.0) : as<f64>(v);
                        break;
                    }
                    case PixelSampleType::I8: {
                        i8 v = 0;
                        mem_copy(&v, sp, 1u);
                        val = normalize_integers ? ((as<f64>(v) + 128.0) / 255.0) : as<f64>(v);
                        break;
                    }
                    case PixelSampleType::I16: {
                        i16 v = 0;
                        mem_copy(&v, sp, 2u);
                        val = normalize_integers ? ((as<f64>(v) + 32768.0) / 65535.0) : as<f64>(v);
                        break;
                    }
                    case PixelSampleType::I32: {
                        i32 v = 0;
                        mem_copy(&v, sp, 4u);
                        val = normalize_integers ? ((as<f64>(v) + 2147483648.0) / 4294967295.0)
                                                 : as<f64>(v);
                        break;
                    }
                    case PixelSampleType::F32: {
                        f32 v = 0.0f;
                        mem_copy(&v, sp, 4u);
                        val = as<f64>(v);
                        break;
                    }
                    case PixelSampleType::F64: {
                        mem_copy(&val, sp, 8u);
                        break;
                    }
                }
                dst[ch * plane_stride + col_row_idx] = as<FloatT>(val);
            }
        }
    }
    return Error::ok();
}

template <typename FloatT>
[[nodiscard]] Error planar_to_interleaved_impl(VolRef<FloatT> in_planar, usize row_stride_bytes,
                                               PixelSampleType sample_type,
                                               MutByteRef out_interleaved,
                                               bool normalized_integers) noexcept {
    if (in_planar.empty()) return Error{ErrorCode::InvalidArgument, 0};
    const usize height = in_planar.extent(0);
    const usize width = in_planar.extent(1);
    const usize channels = in_planar.extent(2);
    const usize bps = pixel_sample_bytes(sample_type);
    if (bps == 0u || channels > Limits<usize>::kMax / bps ||
        width > Limits<usize>::kMax / (channels * bps)) {
        return Error{ErrorCode::InvalidArgument, 0};
    }
    const usize tight_row = width * channels * bps;
    const usize stride = (row_stride_bytes != 0u) ? row_stride_bytes : tight_row;
    if (stride < tight_row) return Error{ErrorCode::InvalidArgument, 0};
    if (height > 1u && stride > (Limits<usize>::kMax - tight_row) / (height - 1u)) {
        return Error{ErrorCode::OutOfRange, 0};
    }
    const usize required = (height - 1u) * stride + tight_row;
    if (out_interleaved.size() < required) return Error{ErrorCode::InvalidArgument, 0};

    const usize plane_stride = height * width;
    const FloatT* src = in_planar.data();
    u8* dst_base = out_interleaved.data();

    for (usize r = 0u; r < height; ++r) {
        u8* row = dst_base + r * stride;
        for (usize c = 0u; c < width; ++c) {
            u8* px = row + c * channels * bps;
            const usize col_row_idx = c * height + r;
            for (usize ch = 0u; ch < channels; ++ch) {
                f64 val = as<f64>(src[ch * plane_stride + col_row_idx]);
                if (keel::is_nan(val)) val = 0.0;
                u8* dp = px + ch * bps;
                switch (sample_type) {
                    case PixelSampleType::U8: {
                        const f64 sc = normalized_integers ? (val * 255.0) : val;
                        dp[0] = as<u8>(keel::clamp(keel::round(sc), 0.0, 255.0));
                        break;
                    }
                    case PixelSampleType::U16: {
                        const f64 sc = normalized_integers ? (val * 65535.0) : val;
                        const u16 v = as<u16>(keel::clamp(keel::round(sc), 0.0, 65535.0));
                        mem_copy(dp, &v, 2u);
                        break;
                    }
                    case PixelSampleType::U32: {
                        const f64 sc = normalized_integers ? (val * 4294967295.0) : val;
                        const u32 v = as<u32>(keel::clamp(keel::round(sc), 0.0, 4294967295.0));
                        mem_copy(dp, &v, 4u);
                        break;
                    }
                    case PixelSampleType::I8: {
                        const f64 sc = normalized_integers ? (val * 255.0 - 128.0) : val;
                        const i8 v = as<i8>(keel::clamp(keel::round(sc), -128.0, 127.0));
                        mem_copy(dp, &v, 1u);
                        break;
                    }
                    case PixelSampleType::I16: {
                        const f64 sc = normalized_integers ? (val * 65535.0 - 32768.0) : val;
                        const i16 v = as<i16>(keel::clamp(keel::round(sc), -32768.0, 32767.0));
                        mem_copy(dp, &v, 2u);
                        break;
                    }
                    case PixelSampleType::I32: {
                        const f64 sc =
                            normalized_integers ? (val * 4294967295.0 - 2147483648.0) : val;
                        const i32 v =
                            as<i32>(keel::clamp(keel::round(sc), -2147483648.0, 2147483647.0));
                        mem_copy(dp, &v, 4u);
                        break;
                    }
                    case PixelSampleType::F32: {
                        const f32 v = as<f32>(val);
                        mem_copy(dp, &v, 4u);
                        break;
                    }
                    case PixelSampleType::F64: {
                        mem_copy(dp, &val, 8u);
                        break;
                    }
                }
            }
        }
    }
    return Error::ok();
}

} // namespace

Error interleaved_to_planar(ByteRef interleaved, usize width, usize height, usize channels,
                            usize row_stride_bytes, PixelSampleType sample_type,
                            bool normalize_integers, MutVolRef<f64> out_planar) noexcept {
    return interleaved_to_planar_impl<f64>(interleaved, width, height, channels, row_stride_bytes,
                                           sample_type, out_planar, normalize_integers);
}

Error planar_to_interleaved(VolRef<f64> in_planar, usize row_stride_bytes,
                            PixelSampleType sample_type, bool normalized_integers,
                            MutByteRef out_interleaved) noexcept {
    return planar_to_interleaved_impl<f64>(in_planar, row_stride_bytes, sample_type,
                                           out_interleaved, normalized_integers);
}

Error interleaved_to_planar(ByteRef interleaved, usize width, usize height, usize channels,
                            usize row_stride_bytes, PixelSampleType sample_type,
                            bool normalize_integers, MutVolRef<f32> out_planar) noexcept {
    return interleaved_to_planar_impl<f32>(interleaved, width, height, channels, row_stride_bytes,
                                           sample_type, out_planar, normalize_integers);
}

Error planar_to_interleaved(VolRef<f32> in_planar, usize row_stride_bytes,
                            PixelSampleType sample_type, bool normalized_integers,
                            MutByteRef out_interleaved) noexcept {
    return planar_to_interleaved_impl<f32>(in_planar, row_stride_bytes, sample_type,
                                           out_interleaved, normalized_integers);
}

Error rgb_to_ntsc_planar(ArrayRef<f64> r, ArrayRef<f64> g, ArrayRef<f64> b, MutArrayRef<f64> y,
                         MutArrayRef<f64> i, MutArrayRef<f64> q) noexcept {
    const usize n = r.size();
    if (g.size() != n || b.size() != n || y.size() < n || i.size() < n || q.size() < n) {
        return Error{ErrorCode::InvalidArgument, 0};
    }
    for (usize k = 0u; k < n; ++k) {
        const Color3 c = rgb_to_ntsc(r[k], g[k], b[k]);
        y[k] = c.c0;
        i[k] = c.c1;
        q[k] = c.c2;
    }
    return Error::ok();
}

Error ntsc_to_rgb_planar(ArrayRef<f64> y, ArrayRef<f64> i, ArrayRef<f64> q, MutArrayRef<f64> r,
                         MutArrayRef<f64> g, MutArrayRef<f64> b) noexcept {
    const usize n = y.size();
    if (i.size() != n || q.size() != n || r.size() < n || g.size() < n || b.size() < n) {
        return Error{ErrorCode::InvalidArgument, 0};
    }
    for (usize k = 0u; k < n; ++k) {
        const Color3 c = ntsc_to_rgb(y[k], i[k], q[k]);
        r[k] = c.c0;
        g[k] = c.c1;
        b[k] = c.c2;
    }
    return Error::ok();
}

namespace {

inline f64 srgb_to_lin_signed_1(f64 x) noexcept {
    const f64 s = (x < 0.0) ? -1.0 : 1.0;
    const f64 ax = keel::abs(x);
    if (ax < 0.04045) return s * (ax / 12.92);
    return s * keel::pow((ax + 0.055) / 1.055, 2.4);
}

inline f64 lin_to_srgb_signed_1(f64 x) noexcept {
    const f64 s = (x < 0.0) ? -1.0 : 1.0;
    const f64 ax = keel::abs(x);
    if (ax <= 0.0031308) return s * (12.92 * ax);
    return s * (1.055 * keel::pow(ax, 1.0 / 2.4) - 0.055);
}

inline void wavelength_to_rgb_1(f64 lambda, f64 gamma, f64& r, f64& g, f64& b) noexcept {
    r = 0.0;
    g = 0.0;
    b = 0.0;
    if (lambda < 380.0 || lambda > 780.0 || keel::is_nan(lambda)) return;
    if (lambda < 440.0) {
        r = -(lambda - 440.0) / 60.0;
        b = 1.0;
    } else if (lambda < 490.0) {
        g = (lambda - 440.0) / 50.0;
        b = 1.0;
    } else if (lambda < 510.0) {
        g = 1.0;
        b = -(lambda - 510.0) / 20.0;
    } else if (lambda < 580.0) {
        r = (lambda - 510.0) / 70.0;
        g = 1.0;
    } else if (lambda < 645.0) {
        r = 1.0;
        g = -(lambda - 645.0) / 65.0;
    } else {
        r = 1.0;
    }
    f64 factor = 0.0;
    if (lambda >= 380.0 && lambda < 420.0) {
        factor = 0.3 + 0.7 * (lambda - 380.0) / 40.0;
    } else if (lambda <= 700.0) {
        factor = 1.0;
    } else if (lambda <= 780.0) {
        factor = 0.3 + 0.7 * (780.0 - lambda) / 80.0;
    }
    r = keel::pow(r * factor, gamma);
    g = keel::pow(g * factor, gamma);
    b = keel::pow(b * factor, gamma);
}

constexpr f64 kParulaRef64[64 * 3] = {
    0.2422, 0.1504, 0.6603, 0.2504, 0.1650, 0.7076, 0.2578, 0.1818, 0.7511, 0.2647, 0.1978, 0.7952,
    0.2706, 0.2147, 0.8364, 0.2751, 0.2342, 0.8710, 0.2783, 0.2559, 0.8991, 0.2803, 0.2782, 0.9221,
    0.2813, 0.3006, 0.9414, 0.2810, 0.3228, 0.9579, 0.2795, 0.3447, 0.9717, 0.2760, 0.3667, 0.9829,
    0.2699, 0.3892, 0.9906, 0.2602, 0.4123, 0.9952, 0.2440, 0.4358, 0.9988, 0.2206, 0.4603, 0.9973,
    0.1963, 0.4847, 0.9892, 0.1834, 0.5074, 0.9798, 0.1786, 0.5289, 0.9682, 0.1764, 0.5499, 0.9520,
    0.1687, 0.5703, 0.9359, 0.1540, 0.5902, 0.9218, 0.1460, 0.6091, 0.9079, 0.1380, 0.6276, 0.8973,
    0.1248, 0.6459, 0.8883, 0.1113, 0.6635, 0.8763, 0.0952, 0.6798, 0.8598, 0.0689, 0.6948, 0.8394,
    0.0297, 0.7082, 0.8163, 0.0036, 0.7203, 0.7917, 0.0067, 0.7312, 0.7660, 0.0433, 0.7411, 0.7394,
    0.0964, 0.7500, 0.7120, 0.1408, 0.7584, 0.6842, 0.1717, 0.7670, 0.6554, 0.1938, 0.7758, 0.6251,
    0.2161, 0.7843, 0.5923, 0.2470, 0.7918, 0.5567, 0.2906, 0.7973, 0.5188, 0.3406, 0.8008, 0.4789,
    0.3909, 0.8029, 0.4354, 0.4456, 0.8024, 0.3909, 0.5044, 0.7993, 0.3480, 0.5616, 0.7942, 0.3045,
    0.6174, 0.7876, 0.2612, 0.6720, 0.7793, 0.2227, 0.7242, 0.7698, 0.1910, 0.7738, 0.7598, 0.1646,
    0.8203, 0.7498, 0.1535, 0.8634, 0.7406, 0.1596, 0.9035, 0.7330, 0.1774, 0.9393, 0.7288, 0.2100,
    0.9728, 0.7298, 0.2394, 0.9956, 0.7434, 0.2371, 0.9970, 0.7659, 0.2199, 0.9952, 0.7893, 0.2028,
    0.9892, 0.8136, 0.1885, 0.9786, 0.8386, 0.1766, 0.9676, 0.8639, 0.1643, 0.9610, 0.8890, 0.1537,
    0.9597, 0.9135, 0.1423, 0.9628, 0.9373, 0.1265, 0.9691, 0.9606, 0.1064, 0.9769, 0.9839, 0.0805,
};

} // namespace

Error srgb_to_linear_signed(ArrayRef<f64> in, MutArrayRef<f64> out) noexcept {
    if (out.size() < in.size()) return Error{ErrorCode::InvalidArgument, 0};
    for (usize i = 0u; i < in.size(); ++i) out[i] = srgb_to_lin_signed_1(in[i]);
    return Error::ok();
}

Error srgb_to_linear_signed(ArrayRef<f32> in, MutArrayRef<f32> out) noexcept {
    if (out.size() < in.size()) return Error{ErrorCode::InvalidArgument, 0};
    for (usize i = 0u; i < in.size(); ++i) out[i] = as<f32>(srgb_to_lin_signed_1(as<f64>(in[i])));
    return Error::ok();
}

Error linear_to_srgb_signed(ArrayRef<f64> in, MutArrayRef<f64> out) noexcept {
    if (out.size() < in.size()) return Error{ErrorCode::InvalidArgument, 0};
    for (usize i = 0u; i < in.size(); ++i) out[i] = lin_to_srgb_signed_1(in[i]);
    return Error::ok();
}

Error linear_to_srgb_signed(ArrayRef<f32> in, MutArrayRef<f32> out) noexcept {
    if (out.size() < in.size()) return Error{ErrorCode::InvalidArgument, 0};
    for (usize i = 0u; i < in.size(); ++i) out[i] = as<f32>(lin_to_srgb_signed_1(as<f64>(in[i])));
    return Error::ok();
}

Error wavelength_to_rgb_planar(ArrayRef<f64> lambda_nm, f64 gamma, MutArrayRef<f64> out_r,
                               MutArrayRef<f64> out_g, MutArrayRef<f64> out_b) noexcept {
    const usize n = lambda_nm.size();
    if (!(gamma >= 0.0 && gamma <= 1.0) || out_r.size() < n || out_g.size() < n ||
        out_b.size() < n) {
        return Error{ErrorCode::InvalidArgument, 0};
    }
    for (usize i = 0u; i < n; ++i) {
        wavelength_to_rgb_1(lambda_nm[i], gamma, out_r[i], out_g[i], out_b[i]);
    }
    return Error::ok();
}

Error colorangle_rgb(ArrayRef<f64> rgb1_row_major, ArrayRef<f64> rgb2_row_major,
                     MutArrayRef<f64> out_deg) noexcept {
    if ((rgb1_row_major.size() % 3u) != 0u || (rgb2_row_major.size() % 3u) != 0u) {
        return Error{ErrorCode::InvalidArgument, 0};
    }
    const usize na = rgb1_row_major.size() / 3u;
    const usize nb = rgb2_row_major.size() / 3u;
    if (na != nb && na != 1u && nb != 1u) {
        return Error{ErrorCode::InvalidArgument, 0};
    }
    const usize n = keel::max(na, nb);
    if (out_deg.size() < n) return Error{ErrorCode::InvalidArgument, 0};
    for (usize i = 0u; i < n; ++i) {
        const f64* ai = &rgb1_row_major[(na == 1u ? 0u : i) * 3u];
        const f64* bi = &rgb2_row_major[(nb == 1u ? 0u : i) * 3u];
        const f64 dot_v = ai[0] * bi[0] + ai[1] * bi[1] + ai[2] * bi[2];
        const f64 nrm_a = keel::sqrt(ai[0] * ai[0] + ai[1] * ai[1] + ai[2] * ai[2]);
        const f64 nrm_b = keel::sqrt(bi[0] * bi[0] + bi[1] * bi[1] + bi[2] * bi[2]);
        if (nrm_a == 0.0 && nrm_b == 0.0) {
            out_deg[i] = 0.0;
        } else if (nrm_a == 0.0 || nrm_b == 0.0) {
            out_deg[i] = Limits<f64>::quiet_nan();
        } else {
            const f64 c = keel::clamp(dot_v / (nrm_a * nrm_b), -1.0, 1.0);
            out_deg[i] = keel::acos(c) * (180.0 / keel::kPi);
        }
    }
    return Error::ok();
}

Error generate_colormap(ColormapKind kind, MutMatRef<f64> out_nx3, Allocator* alloc) {
    const usize n = out_nx3.rows();
    if (out_nx3.cols() != 3u) return Error{ErrorCode::InvalidArgument, 0};
    if (n == 0u) return Error::ok();
    f64* od = out_nx3.data();
    const i32 ni = as<i32>(n);

    switch (kind) {
        case ColormapKind::Gray: {
            if (n == 1u) {
                od[0] = 0.0;
                od[1] = 0.0;
                od[2] = 0.0;
                return Error::ok();
            }
            const f64 inv = 1.0 / as<f64>(n - 1u);
            for (usize i = 0u; i < n; ++i) {
                const f64 v = as<f64>(i) * inv;
                od[0u * n + i] = v;
                od[1u * n + i] = v;
                od[2u * n + i] = v;
            }
            return Error::ok();
        }
        case ColormapKind::Hot: {
            if (n == 1u) {
                od[0] = 1.0;
                od[1] = 1.0;
                od[2] = 1.0;
                return Error::ok();
            }
            if (n == 2u) {
                od[0] = 1.0;
                od[1] = 1.0;
                od[2] = 1.0;
                od[3] = 1.0;
                od[4] = 0.5;
                od[5] = 1.0;
                return Error::ok();
            }
            const i32 idx = as<i32>(keel::floor(0.375 * as<f64>(ni)));
            for (i32 i = 0; i < ni; ++i) {
                const usize ui = as<usize>(i);
                od[0u * n + ui] = (i < idx) ? (as<f64>(i + 1) / as<f64>(idx)) : 1.0;
                od[1u * n + ui] = (i < idx)       ? 0.0
                                  : (i < 2 * idx) ? (as<f64>(i - idx + 1) / as<f64>(idx))
                                                  : 1.0;
                od[2u * n + ui] =
                    (i < 2 * idx) ? 0.0 : (as<f64>(i - 2 * idx + 1) / as<f64>(ni - 2 * idx));
            }
            return Error::ok();
        }
        case ColormapKind::Cool: {
            if (n == 1u) {
                od[0] = 0.0;
                od[1] = 1.0;
                od[2] = 1.0;
                return Error::ok();
            }
            const f64 inv = 1.0 / as<f64>(n - 1u);
            for (usize i = 0u; i < n; ++i) {
                const f64 r = as<f64>(i) * inv;
                od[0u * n + i] = r;
                od[1u * n + i] = 1.0 - r;
                od[2u * n + i] = 1.0;
            }
            return Error::ok();
        }
        case ColormapKind::Spring: {
            if (n == 1u) {
                od[0] = 1.0;
                od[1] = 0.0;
                od[2] = 1.0;
                return Error::ok();
            }
            const f64 inv = 1.0 / as<f64>(n - 1u);
            for (usize i = 0u; i < n; ++i) {
                const f64 g = as<f64>(i) * inv;
                od[0u * n + i] = 1.0;
                od[1u * n + i] = g;
                od[2u * n + i] = 1.0 - g;
            }
            return Error::ok();
        }
        case ColormapKind::Summer: {
            if (n == 1u) {
                od[0] = 0.0;
                od[1] = 0.5;
                od[2] = 0.4;
                return Error::ok();
            }
            const f64 inv = 1.0 / as<f64>(n - 1u);
            for (usize i = 0u; i < n; ++i) {
                const f64 r = as<f64>(i) * inv;
                od[0u * n + i] = r;
                od[1u * n + i] = 0.5 + 0.5 * r;
                od[2u * n + i] = 0.4;
            }
            return Error::ok();
        }
        case ColormapKind::Autumn: {
            if (n == 1u) {
                od[0] = 1.0;
                od[1] = 0.0;
                od[2] = 0.0;
                return Error::ok();
            }
            const f64 inv = 1.0 / as<f64>(n - 1u);
            for (usize i = 0u; i < n; ++i) {
                od[0u * n + i] = 1.0;
                od[1u * n + i] = as<f64>(i) * inv;
                od[2u * n + i] = 0.0;
            }
            return Error::ok();
        }
        case ColormapKind::Winter: {
            if (n == 1u) {
                od[0] = 0.0;
                od[1] = 0.0;
                od[2] = 1.0;
                return Error::ok();
            }
            const f64 inv = 1.0 / as<f64>(n - 1u);
            for (usize i = 0u; i < n; ++i) {
                const f64 g = as<f64>(i) * inv;
                od[0u * n + i] = 0.0;
                od[1u * n + i] = g;
                od[2u * n + i] = 1.0 - 0.5 * g;
            }
            return Error::ok();
        }
        case ColormapKind::Copper: {
            if (n == 1u) {
                od[0] = 0.0;
                od[1] = 0.0;
                od[2] = 0.0;
                return Error::ok();
            }
            const f64 inv = 1.0 / as<f64>(n - 1u);
            for (usize i = 0u; i < n; ++i) {
                const f64 x = as<f64>(i) * inv;
                od[0u * n + i] = keel::min(1.0, 1.25 * x);
                od[1u * n + i] = 0.7812 * x;
                od[2u * n + i] = 0.4975 * x;
            }
            return Error::ok();
        }
        case ColormapKind::Pink: {
            if (n == 1u) {
                const f64 v = keel::sqrt(1.0 / 3.0);
                od[0] = v;
                od[1] = v;
                od[2] = v;
                return Error::ok();
            }
            if (n == 2u) {
                const f64 s = keel::sqrt(1.0 / 3.0);
                const f64 s2 = keel::sqrt(1.0 / 6.0);
                od[0] = s;
                od[1] = 1.0;
                od[2] = s;
                od[3] = 1.0;
                od[4] = s2;
                od[5] = 1.0;
                return Error::ok();
            }
            ArenaTemp scratch = get_scratch(alloc);
            Allocator* const sa = scratch.allocator();
            const i32 idx = as<i32>(keel::floor(0.375 * as<f64>(ni)));
            const f64 base = 1.0 / (3.0 * as<f64>(idx));
            const f64 inv = 1.0 / as<f64>(n - 1u);
            Array<f64> r(n, 0.0, sa);
            Array<f64> g(n, 0.0, sa);
            Array<f64> b(n, 0.0, sa);
            const f64 r_end = (2.0 / 3.0) * as<f64>(idx - 1) * inv + 1.0 / 3.0;
            if (idx == 1) {
                r[0] = base;
            } else {
                for (i32 i = 0; i < idx; ++i) {
                    r[as<usize>(i)] = base + (r_end - base) * as<f64>(i) / as<f64>(idx - 1);
                }
            }
            for (i32 i = idx; i < ni; ++i) {
                r[as<usize>(i)] = (2.0 / 3.0) * as<f64>(i) * inv + 1.0 / 3.0;
            }
            for (i32 i = 0; i < idx; ++i) {
                g[as<usize>(i)] = (2.0 / 3.0) * as<f64>(i) * inv;
            }
            {
                const f64 a = (2.0 / 3.0) * as<f64>(idx - 1) * inv;
                const f64 bb = (2.0 / 3.0) * as<f64>(2 * idx - 1) * inv + 1.0 / 3.0;
                const i32 len = idx + 1;
                for (i32 j = 0; j < len; ++j) {
                    const i32 pos = idx - 1 + j;
                    if (pos >= 0 && pos < ni) {
                        g[as<usize>(pos)] = a + (bb - a) * as<f64>(j) / as<f64>(len - 1);
                    }
                }
            }
            for (i32 i = 2 * idx; i < ni; ++i) {
                g[as<usize>(i)] = (2.0 / 3.0) * as<f64>(i) * inv + 1.0 / 3.0;
            }
            const i32 upto = keel::min(2 * idx, ni);
            for (i32 i = 0; i < upto; ++i) {
                b[as<usize>(i)] = (2.0 / 3.0) * as<f64>(i) * inv;
            }
            {
                const i32 b_start = 2 * idx - 1;
                if (b_start >= 0 && b_start < ni) {
                    const i32 len = ni - 2 * idx + 1;
                    const f64 a = (2.0 / 3.0) * as<f64>(b_start) * inv;
                    for (i32 j = 0; j < len; ++j) {
                        const i32 pos = b_start + j;
                        if (pos >= ni) break;
                        b[as<usize>(pos)] = a + (1.0 - a) * as<f64>(j) / as<f64>(len - 1);
                    }
                }
            }
            for (usize i = 0u; i < n; ++i) {
                od[0u * n + i] = keel::sqrt(r[i]);
                od[1u * n + i] = keel::sqrt(g[i]);
                od[2u * n + i] = keel::sqrt(b[i]);
            }
            return Error::ok();
        }
        case ColormapKind::Bone: {
            if (n == 1u) {
                od[0] = 0.125;
                od[1] = 0.125;
                od[2] = 0.125;
                return Error::ok();
            }
            if (n == 2u) {
                od[0] = 0.0625;
                od[1] = 1.0;
                od[2] = 0.125;
                od[3] = 1.0;
                od[4] = 0.125;
                od[5] = 1.0;
                return Error::ok();
            }
            ArenaTemp scratch = get_scratch(alloc);
            Allocator* const sa = scratch.allocator();
            const f64 inv = 1.0 / as<f64>(n - 1u);
            auto x = [inv](i32 i) { return as<f64>(i) * inv; };
            Array<f64> r(n, 0.0, sa);
            Array<f64> g(n, 0.0, sa);
            Array<f64> b(n, 0.0, sa);

            const i32 idx_r = as<i32>(keel::floor(0.75 * as<f64>(ni)));
            const i32 nel_r = ni - idx_r + 1;
            const i32 rem8 = ni % 8;
            f64 base_r = 0.0;
            if (rem8 == 2 || rem8 == 4) {
                base_r = 1.0 / (16.0 + 2.0 * as<f64>(ni - rem8));
            } else if (rem8 == 5 || rem8 == 7) {
                base_r = 1.0 / (24.0 + 2.0 * as<f64>(ni - rem8));
            }
            for (i32 i = 0; i < idx_r; ++i) r[as<usize>(i)] = 0.875 * x(i);
            {
                const f64 a = 0.875 * x(idx_r - 1) + base_r;
                for (i32 j = 0; j < nel_r; ++j) {
                    const i32 pos = idx_r - 1 + j;
                    if (pos >= 0 && pos < ni) {
                        r[as<usize>(pos)] = a + (1.0 - a) * as<f64>(j) / as<f64>(nel_r - 1);
                    }
                }
            }
            const i32 idx_g = as<i32>(keel::floor(0.375 * as<f64>(ni)));
            for (i32 i = 0; i < idx_g; ++i) g[as<usize>(i)] = 0.875 * x(i);
            {
                const i32 len = idx_g + 1;
                const f64 a = 0.875 * x(idx_g - 1);
                const f64 bb = 0.875 * x(2 * idx_g - 1) + 0.125;
                for (i32 j = 0; j < len; ++j) {
                    const i32 pos = idx_g - 1 + j;
                    if (pos >= 0 && pos < ni) {
                        g[as<usize>(pos)] = a + (bb - a) * as<f64>(j) / as<f64>(len - 1);
                    }
                }
            }
            for (i32 i = 2 * idx_g; i < ni; ++i) g[as<usize>(i)] = 0.875 * x(i) + 0.125;
            {
                const f64 a = 1.0 / (8.0 * as<f64>(idx_g));
                const f64 bb = 0.875 * x(idx_g - 1) + 0.125;
                for (i32 j = 0; j < idx_g; ++j) {
                    if (j < ni) {
                        b[as<usize>(j)] = a + (bb - a) * as<f64>(j) / as<f64>(idx_g - 1);
                    }
                }
            }
            for (i32 i = idx_g - 1; i < ni; ++i) b[as<usize>(i)] = 0.875 * x(i) + 0.125;
            for (usize i = 0u; i < n; ++i) {
                od[0u * n + i] = r[i];
                od[1u * n + i] = g[i];
                od[2u * n + i] = b[i];
            }
            return Error::ok();
        }
        case ColormapKind::Hsv: {
            if (n == 1u) {
                od[0] = 1.0;
                od[1] = 0.0;
                od[2] = 0.0;
                return Error::ok();
            }
            const f64 inv = 1.0 / as<f64>(n);
            for (usize i = 0u; i < n; ++i) {
                const Color3 c = hsv_to_rgb(as<f64>(i) * inv, 1.0, 1.0);
                od[0u * n + i] = c.c0;
                od[1u * n + i] = c.c1;
                od[2u * n + i] = c.c2;
            }
            return Error::ok();
        }
        case ColormapKind::Flag: {
            static constexpr f64 kFlag[4][3] = {
                {1.0, 0.0, 0.0}, {1.0, 1.0, 1.0}, {0.0, 0.0, 1.0}, {0.0, 0.0, 0.0}};
            for (usize i = 0u; i < n; ++i) {
                const usize k = i % 4u;
                od[0u * n + i] = kFlag[k][0];
                od[1u * n + i] = kFlag[k][1];
                od[2u * n + i] = kFlag[k][2];
            }
            return Error::ok();
        }
        case ColormapKind::Prism: {
            static constexpr f64 kPrism[6][3] = {{1.0, 0.0, 0.0},       {1.0, 0.5, 0.0},
                                                 {1.0, 1.0, 0.0},       {0.0, 1.0, 0.0},
                                                 {0.0, 0.0, 1.0},       {2.0 / 3.0, 0.0, 1.0}};
            for (usize i = 0u; i < n; ++i) {
                const usize k = i % 6u;
                od[0u * n + i] = kPrism[k][0];
                od[1u * n + i] = kPrism[k][1];
                od[2u * n + i] = kPrism[k][2];
            }
            return Error::ok();
        }
        case ColormapKind::Lines: {
            if (n == 1u) {
                od[0] = 0.0;
                od[1] = 0.0;
                od[2] = 1.0;
                return Error::ok();
            }
            static constexpr f64 kLines[7][3] = {{0.066, 0.443, 0.745}, {0.866, 0.329, 0.000},
                                                 {0.929, 0.694, 0.125}, {0.521, 0.086, 0.819},
                                                 {0.231, 0.666, 0.196}, {0.184, 0.745, 0.937},
                                                 {0.819, 0.015, 0.545}};
            for (usize i = 0u; i < n; ++i) {
                const usize k = i % 7u;
                od[0u * n + i] = kLines[k][0];
                od[1u * n + i] = kLines[k][1];
                od[2u * n + i] = kLines[k][2];
            }
            return Error::ok();
        }
        case ColormapKind::White: {
            keel::fill_n(od, 3u * n, 1.0);
            return Error::ok();
        }
        case ColormapKind::Jet: {
            keel::fill_n(od, 3u * n, 0.0);
            const i32 q = (ni + 3) / 4;
            const i32 ulen = 3 * q - 1;
            auto u_at = [q](i32 i) -> f64 {
                if (i <= q) return as<f64>(i) / as<f64>(q);
                if (i <= 2 * q - 1) return 1.0;
                return as<f64>(3 * q - i) / as<f64>(q);
            };
            const i32 gbase = (q + 1) / 2 - ((ni % 4 == 1) ? 1 : 0);
            i32 rcount = 0;
            i32 gcount = 0;
            i32 bcount = 0;
            for (i32 k = 1; k <= ulen; ++k) {
                const i32 g_i = gbase + k;
                const i32 r_i = g_i + q;
                const i32 b_i = g_i - q;
                if (r_i >= 1 && r_i <= ni) {
                    ++rcount;
                    od[0u * n + as<usize>(r_i - 1)] = u_at(rcount);
                }
                if (g_i >= 1 && g_i <= ni) {
                    ++gcount;
                    od[1u * n + as<usize>(g_i - 1)] = u_at(gcount);
                }
                if (b_i >= 1 && b_i <= ni) ++bcount;
            }
            i32 bsofar = 0;
            for (i32 k = 1; k <= ulen; ++k) {
                const i32 g_i = gbase + k;
                const i32 b_i = g_i - q;
                if (b_i >= 1 && b_i <= ni) {
                    ++bsofar;
                    od[2u * n + as<usize>(b_i - 1)] = u_at(ulen - bcount + bsofar);
                }
            }
            return Error::ok();
        }
        case ColormapKind::Parula: {
            if (n == 1u) {
                od[0] = kParulaRef64[0];
                od[1] = kParulaRef64[1];
                od[2] = kParulaRef64[2];
                return Error::ok();
            }
            for (usize i = 0u; i < n; ++i) {
                const f64 t = as<f64>(i) / as<f64>(n - 1u);
                const f64 src = t * 63.0;
                i32 lo = as<i32>(keel::floor(src));
                i32 hi = lo + 1;
                if (hi > 63) {
                    hi = 63;
                    lo = 62;
                }
                if (lo < 0) {
                    lo = 0;
                    hi = 1;
                }
                const f64 a = src - as<f64>(lo);
                for (usize ch = 0u; ch < 3u; ++ch) {
                    od[ch * n + i] =
                        (1.0 - a) * kParulaRef64[as<usize>(lo) * 3u + ch] +
                        a * kParulaRef64[as<usize>(hi) * 3u + ch];
                }
            }
            return Error::ok();
        }
    }
    return Error{ErrorCode::InvalidArgument, 0};
}

} // namespace stem::image
