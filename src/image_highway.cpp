#include "image_kernels.h"

#include "keel/math.h"

#undef HWY_TARGET_INCLUDE
#define HWY_TARGET_INCLUDE "image_highway.cpp"
#include <hwy/foreach_target.h>
#include <hwy/highway.h>

HWY_BEFORE_NAMESPACE();
namespace stem::image::detail {
namespace HWY_NAMESPACE {

namespace hn = hwy::HWY_NAMESPACE;

void RgbToGrayU8(const u8* r, const u8* g, const u8* b, u8* out, usize n) {
    const hn::ScalableTag<u32> d32;
    const hn::Rebind<u8, decltype(d32)> d8;
    const usize lanes = hn::Lanes(d32);

    const auto c_r = hn::Set(d32, u32{5015318u});
    const auto c_g = hn::Set(d32, u32{9848950u});
    const auto c_b = hn::Set(d32, u32{1912953u});
    const auto c_bias = hn::Set(d32, u32{8388608u});

    usize i = 0;
    for (; i + lanes <= n; i += lanes) {
        const auto rv = hn::PromoteTo(d32, hn::LoadU(d8, r + i));
        const auto gv = hn::PromoteTo(d32, hn::LoadU(d8, g + i));
        const auto bv = hn::PromoteTo(d32, hn::LoadU(d8, b + i));
        const auto acc = hn::Add(hn::Add(hn::Mul(rv, c_r), hn::Mul(gv, c_g)),
                                 hn::Add(hn::Mul(bv, c_b), c_bias));
        const auto y = hn::DemoteTo(d8, hn::ShiftRight<24>(acc));
        hn::StoreU(y, d8, out + i);
    }
    for (; i < n; ++i) {
        const u32 acc = u32{5015318u} * as<u32>(r[i]) + u32{9848950u} * as<u32>(g[i]) +
                        u32{1912953u} * as<u32>(b[i]) + u32{8388608u};
        out[i] = as<u8>(acc >> 24);
    }
}

void RgbToGrayU16(const u16* r, const u16* g, const u16* b, u16* out, usize n) {
    const hn::ScalableTag<f64> df;
    const hn::Rebind<u32, decltype(df)> du32;
    const hn::Rebind<u16, decltype(df)> du16;
    const usize lanes = hn::Lanes(df);

    const auto kr = hn::Set(df, kLumaR);
    const auto kg = hn::Set(df, kLumaG);
    const auto kb = hn::Set(df, kLumaB);
    const auto c_zero = hn::Zero(df);
    const auto c_max = hn::Set(df, 65535.0);
    const auto c_half = hn::Set(df, 0.5);

    usize i = 0;
    for (; i + lanes <= n; i += lanes) {
        const auto rv = hn::PromoteTo(df, hn::PromoteTo(du32, hn::LoadU(du16, r + i)));
        const auto gv = hn::PromoteTo(df, hn::PromoteTo(du32, hn::LoadU(du16, g + i)));
        const auto bv = hn::PromoteTo(df, hn::PromoteTo(du32, hn::LoadU(du16, b + i)));
        auto y = hn::MulAdd(kr, rv, hn::MulAdd(kg, gv, hn::Mul(kb, bv)));
        y = hn::Clamp(y, c_zero, c_max);
        y = hn::Add(y, c_half);
        hn::StoreU(hn::DemoteTo(du16, hn::DemoteTo(du32, y)), du16, out + i);
    }
    for (; i < n; ++i) {
        const f64 y = kLumaR * as<f64>(r[i]) + kLumaG * as<f64>(g[i]) + kLumaB * as<f64>(b[i]);
        out[i] = as<u16>(keel::clamp(keel::round(y), 0.0, 65535.0));
    }
}

void RgbToGrayI16(const i16* r, const i16* g, const i16* b, i16* out, usize n) {
    const hn::ScalableTag<f64> df;
    const hn::Rebind<i32, decltype(df)> di32;
    const hn::Rebind<i16, decltype(df)> di16;
    const usize lanes = hn::Lanes(df);

    const auto kr = hn::Set(df, kLumaR);
    const auto kg = hn::Set(df, kLumaG);
    const auto kb = hn::Set(df, kLumaB);
    const auto c_zero = hn::Zero(df);
    const auto c_lo = hn::Set(df, -32768.0);
    const auto c_hi = hn::Set(df, 32767.0);
    const auto c_half = hn::Set(df, 0.5);

    usize i = 0;
    for (; i + lanes <= n; i += lanes) {
        const auto rv = hn::PromoteTo(df, hn::PromoteTo(di32, hn::LoadU(di16, r + i)));
        const auto gv = hn::PromoteTo(df, hn::PromoteTo(di32, hn::LoadU(di16, g + i)));
        const auto bv = hn::PromoteTo(df, hn::PromoteTo(di32, hn::LoadU(di16, b + i)));
        auto y = hn::MulAdd(kr, rv, hn::MulAdd(kg, gv, hn::Mul(kb, bv)));
        y = hn::Clamp(y, c_lo, c_hi);
        y = hn::IfThenElse(hn::Ge(y, c_zero), hn::Add(y, c_half), hn::Sub(y, c_half));
        hn::StoreU(hn::DemoteTo(di16, hn::DemoteTo(di32, y)), di16, out + i);
    }
    for (; i < n; ++i) {
        const f64 y = kLumaR * as<f64>(r[i]) + kLumaG * as<f64>(g[i]) + kLumaB * as<f64>(b[i]);
        out[i] = as<i16>(keel::clamp(keel::round(y), -32768.0, 32767.0));
    }
}

void RgbToGrayF32(const f32* r, const f32* g, const f32* b, f32* out, usize n) {
    const hn::ScalableTag<f64> df;
    const hn::Rebind<f32, decltype(df)> df32;
    const usize lanes = hn::Lanes(df);
    const auto kr = hn::Set(df, kLumaR);
    const auto kg = hn::Set(df, kLumaG);
    const auto kb = hn::Set(df, kLumaB);
    usize i = 0;
    for (; i + lanes <= n; i += lanes) {
        const auto rv = hn::PromoteTo(df, hn::LoadU(df32, r + i));
        const auto gv = hn::PromoteTo(df, hn::LoadU(df32, g + i));
        const auto bv = hn::PromoteTo(df, hn::LoadU(df32, b + i));
        const auto y = hn::MulAdd(kr, rv, hn::MulAdd(kg, gv, hn::Mul(kb, bv)));
        hn::StoreU(hn::DemoteTo(df32, y), df32, out + i);
    }
    for (; i < n; ++i) {
        out[i] = as<f32>(kLumaR * as<f64>(r[i]) + kLumaG * as<f64>(g[i]) + kLumaB * as<f64>(b[i]));
    }
}

void RgbToGrayF64(const f64* r, const f64* g, const f64* b, f64* out, usize n) {
    const hn::ScalableTag<f64> df;
    const usize lanes = hn::Lanes(df);
    const auto kr = hn::Set(df, kLumaR);
    const auto kg = hn::Set(df, kLumaG);
    const auto kb = hn::Set(df, kLumaB);
    usize i = 0;
    for (; i + lanes <= n; i += lanes) {
        const auto y = hn::MulAdd(kr, hn::LoadU(df, r + i),
                                  hn::MulAdd(kg, hn::LoadU(df, g + i),
                                             hn::Mul(kb, hn::LoadU(df, b + i))));
        hn::StoreU(y, df, out + i);
    }
    for (; i < n; ++i) {
        out[i] = kLumaR * r[i] + kLumaG * g[i] + kLumaB * b[i];
    }
}

void InvertNonzeroToU8(const u8* ext, u8* out, usize n) {
    const hn::ScalableTag<u8> d8;
    const usize lanes = hn::Lanes(d8);
    const auto zero = hn::Zero(d8);
    const auto one = hn::Set(d8, u8{1});
    usize i = 0;
    for (; i + lanes <= n; i += lanes) {
        const auto v = hn::LoadU(d8, ext + i);
        const auto mask = hn::Eq(v, zero);
        hn::StoreU(hn::IfThenElseZero(mask, one), d8, out + i);
    }
    for (; i < n; ++i) {
        out[i] = (ext[i] != u8{0}) ? u8{0} : u8{1};
    }
}

void U8ToF64(const u8* src, f64* dst, usize n) {
    const hn::ScalableTag<f64> df;
    const hn::Rebind<u32, decltype(df)> du32;
    const hn::Rebind<u8, decltype(df)> du8;
    const usize lanes = hn::Lanes(df);
    usize i = 0;
    for (; i + lanes <= n; i += lanes) {
        const auto v = hn::PromoteTo(df, hn::PromoteTo(du32, hn::LoadU(du8, src + i)));
        hn::StoreU(v, df, dst + i);
    }
    for (; i < n; ++i) {
        dst[i] = as<f64>(src[i]);
    }
}

void ImfilterInteriorF64(const f64* src, f64* dst, usize height,
                         i32 ic0, i32 ic1, i32 ir0, i32 ir1,
                         i32 kh, i32 kw, i32 half_r, i32 half_c,
                         const f64* kdata, bool flip_kernel) {
    const hn::ScalableTag<f64> df;
    const usize lanes = hn::Lanes(df);
    const i32 lanes_i = as<i32>(lanes);

    auto get_k = [&](i32 ki, i32 kj) noexcept -> f64 {
        const i32 kki = flip_kernel ? (kh - 1 - ki) : ki;
        const i32 kkj = flip_kernel ? (kw - 1 - kj) : kj;
        return kdata[as<usize>(kkj) * as<usize>(kh) + as<usize>(kki)];
    };

    f64 kbuf[256];
    const bool use_kbuf = (kh * kw <= 256);
    if (use_kbuf) {
        for (i32 kj = 0; kj < kw; ++kj) {
            for (i32 ki = 0; ki < kh; ++ki) {
                kbuf[kj * kh + ki] = get_k(ki, kj);
            }
        }
    }
    auto kwgt = [&](i32 ki, i32 kj) noexcept -> f64 {
        return use_kbuf ? kbuf[kj * kh + ki] : get_k(ki, kj);
    };

    if (kh == 1) {
        for (i32 oc = ic0; oc < ic1; ++oc) {
            f64* dcol = dst + as<usize>(oc) * height;
            i32 r = ir0;
            for (; r + 2 * lanes_i <= ir1; r += 2 * lanes_i) {
                auto acc0 = hn::Zero(df);
                auto acc1 = hn::Zero(df);
                for (i32 kj = 0; kj < kw; ++kj) {
                    const f64 wt = kwgt(0, kj);
                    const auto vwt = hn::Set(df, wt);
                    const f64* scol = src + as<usize>(oc + kj - half_c) * height + as<usize>(r - half_r);
                    acc0 = hn::MulAdd(vwt, hn::LoadU(df, scol), acc0);
                    acc1 = hn::MulAdd(vwt, hn::LoadU(df, scol + lanes), acc1);
                }
                hn::StoreU(acc0, df, dcol + r);
                hn::StoreU(acc1, df, dcol + r + lanes_i);
            }
            for (; r + lanes_i <= ir1; r += lanes_i) {
                auto acc = hn::Zero(df);
                for (i32 kj = 0; kj < kw; ++kj) {
                    const auto vwt = hn::Set(df, kwgt(0, kj));
                    const f64* scol = src + as<usize>(oc + kj - half_c) * height + as<usize>(r - half_r);
                    acc = hn::MulAdd(vwt, hn::LoadU(df, scol), acc);
                }
                hn::StoreU(acc, df, dcol + r);
            }
            for (; r < ir1; ++r) {
                f64 s = 0.0;
                for (i32 kj = 0; kj < kw; ++kj) {
                    s += kwgt(0, kj) * src[as<usize>(oc + kj - half_c) * height + as<usize>(r - half_r)];
                }
                dcol[r] = s;
            }
        }
        return;
    }

    if (kw == 1) {
        for (i32 oc = ic0; oc < ic1; ++oc) {
            f64* dcol = dst + as<usize>(oc) * height;
            const f64* col_base = src + as<usize>(oc - half_c) * height;
            i32 r = ir0;
            for (; r + 2 * lanes_i <= ir1; r += 2 * lanes_i) {
                auto acc0 = hn::Zero(df);
                auto acc1 = hn::Zero(df);
                const f64* cptr = col_base + as<usize>(r - half_r);
                for (i32 ki = 0; ki < kh; ++ki) {
                    const auto vwt = hn::Set(df, kwgt(ki, 0));
                    const f64* scol = cptr + ki;
                    acc0 = hn::MulAdd(vwt, hn::LoadU(df, scol), acc0);
                    acc1 = hn::MulAdd(vwt, hn::LoadU(df, scol + lanes), acc1);
                }
                hn::StoreU(acc0, df, dcol + r);
                hn::StoreU(acc1, df, dcol + r + lanes_i);
            }
            for (; r + lanes_i <= ir1; r += lanes_i) {
                auto acc = hn::Zero(df);
                const f64* cptr = col_base + as<usize>(r - half_r);
                for (i32 ki = 0; ki < kh; ++ki) {
                    const auto vwt = hn::Set(df, kwgt(ki, 0));
                    acc = hn::MulAdd(vwt, hn::LoadU(df, cptr + ki), acc);
                }
                hn::StoreU(acc, df, dcol + r);
            }
            for (; r < ir1; ++r) {
                f64 s = 0.0;
                const f64* cptr = col_base + as<usize>(r - half_r);
                for (i32 ki = 0; ki < kh; ++ki) {
                    s += kwgt(ki, 0) * cptr[ki];
                }
                dcol[r] = s;
            }
        }
        return;
    }

    for (i32 oc = ic0; oc < ic1; ++oc) {
        f64* dcol = dst + as<usize>(oc) * height;
        i32 r = ir0;
        for (; r + 2 * lanes_i <= ir1; r += 2 * lanes_i) {
            auto acc0 = hn::Zero(df);
            auto acc1 = hn::Zero(df);
            for (i32 kj = 0; kj < kw; ++kj) {
                const f64* cptr = src + as<usize>(oc + kj - half_c) * height + as<usize>(r - half_r);
                for (i32 ki = 0; ki < kh; ++ki) {
                    const auto vwt = hn::Set(df, kwgt(ki, kj));
                    const f64* scol = cptr + ki;
                    acc0 = hn::MulAdd(vwt, hn::LoadU(df, scol), acc0);
                    acc1 = hn::MulAdd(vwt, hn::LoadU(df, scol + lanes), acc1);
                }
            }
            hn::StoreU(acc0, df, dcol + r);
            hn::StoreU(acc1, df, dcol + r + lanes_i);
        }
        for (; r + lanes_i <= ir1; r += lanes_i) {
            auto acc = hn::Zero(df);
            for (i32 kj = 0; kj < kw; ++kj) {
                const f64* cptr = src + as<usize>(oc + kj - half_c) * height + as<usize>(r - half_r);
                for (i32 ki = 0; ki < kh; ++ki) {
                    const auto vwt = hn::Set(df, kwgt(ki, kj));
                    acc = hn::MulAdd(vwt, hn::LoadU(df, cptr + ki), acc);
                }
            }
            hn::StoreU(acc, df, dcol + r);
        }
        for (; r < ir1; ++r) {
            f64 s = 0.0;
            for (i32 kj = 0; kj < kw; ++kj) {
                const f64* cptr = src + as<usize>(oc + kj - half_c) * height + as<usize>(r - half_r);
                for (i32 ki = 0; ki < kh; ++ki) {
                    s += kwgt(ki, kj) * cptr[ki];
                }
            }
            dcol[r] = s;
        }
    }
}

f64 CannyGradMagF64(const f64* gx, const f64* gy, f64* mag, usize n) {
    const hn::ScalableTag<f64> df;
    const usize lanes = hn::Lanes(df);
    auto vmax = hn::Zero(df);
    usize i = 0;
    for (; i + lanes <= n; i += lanes) {
        const auto x = hn::LoadU(df, gx + i);
        const auto y = hn::LoadU(df, gy + i);
        const auto m = hn::Sqrt(hn::MulAdd(x, x, hn::Mul(y, y)));
        hn::StoreU(m, df, mag + i);
        vmax = hn::Max(vmax, m);
    }
    f64 max_mag = hn::ReduceMax(df, vmax);
    for (; i < n; ++i) {
        const f64 m = keel::sqrt(gx[i] * gx[i] + gy[i] * gy[i]);
        mag[i] = m;
        if (m > max_mag) {
            max_mag = m;
        }
    }
    return max_mag;
}

void MinInplaceU8(u8* dst, const u8* src, usize n) {
    const hn::ScalableTag<u8> d8;
    const usize lanes = hn::Lanes(d8);
    usize i = 0;
    for (; i + lanes <= n; i += lanes) {
        const auto a = hn::LoadU(d8, dst + i);
        const auto b = hn::LoadU(d8, src + i);
        hn::StoreU(hn::Min(a, b), d8, dst + i);
    }
    for (; i < n; ++i) {
        if (src[i] < dst[i]) dst[i] = src[i];
    }
}

void MaxInplaceU8(u8* dst, const u8* src, usize n) {
    const hn::ScalableTag<u8> d8;
    const usize lanes = hn::Lanes(d8);
    usize i = 0;
    for (; i + lanes <= n; i += lanes) {
        const auto a = hn::LoadU(d8, dst + i);
        const auto b = hn::LoadU(d8, src + i);
        hn::StoreU(hn::Max(a, b), d8, dst + i);
    }
    for (; i < n; ++i) {
        if (src[i] > dst[i]) dst[i] = src[i];
    }
}

void AndInplaceU64(u64* dst, const u64* src, usize n_words) {
    const hn::ScalableTag<u64> d64;
    const usize lanes = hn::Lanes(d64);
    usize i = 0;
    for (; i + lanes <= n_words; i += lanes) {
        hn::StoreU(hn::And(hn::LoadU(d64, dst + i), hn::LoadU(d64, src + i)), d64, dst + i);
    }
    for (; i < n_words; ++i) {
        dst[i] &= src[i];
    }
}

void OrInplaceU64(u64* dst, const u64* src, usize n_words) {
    const hn::ScalableTag<u64> d64;
    const usize lanes = hn::Lanes(d64);
    usize i = 0;
    for (; i + lanes <= n_words; i += lanes) {
        hn::StoreU(hn::Or(hn::LoadU(d64, dst + i), hn::LoadU(d64, src + i)), d64, dst + i);
    }
    for (; i < n_words; ++i) {
        dst[i] |= src[i];
    }
}

void BwperimInterior(const u8* bw, u8* out, usize height, usize width, i32 conn) {
    const hn::ScalableTag<u8> d8;
    const usize lanes = hn::Lanes(d8);
    const auto zero = hn::Zero(d8);
    const auto one = hn::Set(d8, u8{1});

    for (usize c = 1; c + 1 < width; ++c) {
        const u8* col_m = bw + (c - 1) * height;
        const u8* col_0 = bw + c * height;
        const u8* col_p = bw + (c + 1) * height;
        u8* dst = out + c * height;

        usize r = 1;
        for (; r + lanes <= height - 1; r += lanes) {
            const auto center = hn::Ne(hn::LoadU(d8, col_0 + r), zero);
            const auto up = hn::Ne(hn::LoadU(d8, col_0 + r - 1), zero);
            const auto dn = hn::Ne(hn::LoadU(d8, col_0 + r + 1), zero);
            const auto lf = hn::Ne(hn::LoadU(d8, col_m + r), zero);
            const auto rt = hn::Ne(hn::LoadU(d8, col_p + r), zero);
            auto interior = hn::And(hn::And(up, dn), hn::And(lf, rt));
            if (conn == 8) {
                const auto ul = hn::Ne(hn::LoadU(d8, col_m + r - 1), zero);
                const auto dl = hn::Ne(hn::LoadU(d8, col_m + r + 1), zero);
                const auto ur = hn::Ne(hn::LoadU(d8, col_p + r - 1), zero);
                const auto dr = hn::Ne(hn::LoadU(d8, col_p + r + 1), zero);
                interior = hn::And(interior, hn::And(hn::And(ul, dl), hn::And(ur, dr)));
            }
            const auto bnd = hn::AndNot(interior, center);
            hn::StoreU(hn::IfThenElseZero(bnd, one), d8, dst + r);
        }
        for (; r + 1 < height; ++r) {
            if (col_0[r] == u8{0}) {
                dst[r] = u8{0};
                continue;
            }
            bool inner = (col_0[r - 1] != u8{0}) && (col_0[r + 1] != u8{0}) &&
                         (col_m[r] != u8{0}) && (col_p[r] != u8{0});
            if (conn == 8 && inner) {
                inner = (col_m[r - 1] != u8{0}) && (col_m[r + 1] != u8{0}) &&
                        (col_p[r - 1] != u8{0}) && (col_p[r + 1] != u8{0});
            }
            dst[r] = inner ? u8{0} : u8{1};
        }
    }
}

} // namespace HWY_NAMESPACE
} // namespace stem::image::detail
HWY_AFTER_NAMESPACE();

#if HWY_ONCE

namespace stem::image::detail {

HWY_EXPORT(RgbToGrayU8);
HWY_EXPORT(RgbToGrayU16);
HWY_EXPORT(RgbToGrayI16);
HWY_EXPORT(RgbToGrayF32);
HWY_EXPORT(RgbToGrayF64);
HWY_EXPORT(InvertNonzeroToU8);
HWY_EXPORT(U8ToF64);
HWY_EXPORT(ImfilterInteriorF64);
HWY_EXPORT(CannyGradMagF64);
HWY_EXPORT(MinInplaceU8);
HWY_EXPORT(MaxInplaceU8);
HWY_EXPORT(AndInplaceU64);
HWY_EXPORT(OrInplaceU64);
HWY_EXPORT(BwperimInterior);

void rgb_to_gray_u8(const u8* r, const u8* g, const u8* b, u8* out, usize n) noexcept {
    HWY_DYNAMIC_DISPATCH(RgbToGrayU8)(r, g, b, out, n);
}

void rgb_to_gray_u16(const u16* r, const u16* g, const u16* b, u16* out, usize n) noexcept {
    HWY_DYNAMIC_DISPATCH(RgbToGrayU16)(r, g, b, out, n);
}

void rgb_to_gray_i16(const i16* r, const i16* g, const i16* b, i16* out, usize n) noexcept {
    HWY_DYNAMIC_DISPATCH(RgbToGrayI16)(r, g, b, out, n);
}

void rgb_to_gray_f32(const f32* r, const f32* g, const f32* b, f32* out, usize n) noexcept {
    HWY_DYNAMIC_DISPATCH(RgbToGrayF32)(r, g, b, out, n);
}

void rgb_to_gray_f64(const f64* r, const f64* g, const f64* b, f64* out, usize n) noexcept {
    HWY_DYNAMIC_DISPATCH(RgbToGrayF64)(r, g, b, out, n);
}

void invert_nonzero_to_u8(const u8* ext, u8* out, usize n) noexcept {
    HWY_DYNAMIC_DISPATCH(InvertNonzeroToU8)(ext, out, n);
}

void u8_to_f64(const u8* src, f64* dst, usize n) noexcept {
    HWY_DYNAMIC_DISPATCH(U8ToF64)(src, dst, n);
}

void imfilter_interior_f64(const f64* src, f64* dst, usize height,
                           i32 ic0, i32 ic1, i32 ir0, i32 ir1,
                           i32 kh, i32 kw, i32 half_r, i32 half_c,
                           const f64* kdata, bool flip_kernel) noexcept {
    HWY_DYNAMIC_DISPATCH(ImfilterInteriorF64)(src, dst, height, ic0, ic1, ir0, ir1,
                                              kh, kw, half_r, half_c, kdata, flip_kernel);
}

f64 canny_grad_mag_f64(const f64* gx, const f64* gy, f64* mag, usize n) noexcept {
    return HWY_DYNAMIC_DISPATCH(CannyGradMagF64)(gx, gy, mag, n);
}

void min_inplace_u8(u8* dst, const u8* src, usize n) noexcept {
    HWY_DYNAMIC_DISPATCH(MinInplaceU8)(dst, src, n);
}

void max_inplace_u8(u8* dst, const u8* src, usize n) noexcept {
    HWY_DYNAMIC_DISPATCH(MaxInplaceU8)(dst, src, n);
}

void and_inplace_u64(u64* dst, const u64* src, usize n_words) noexcept {
    HWY_DYNAMIC_DISPATCH(AndInplaceU64)(dst, src, n_words);
}

void or_inplace_u64(u64* dst, const u64* src, usize n_words) noexcept {
    HWY_DYNAMIC_DISPATCH(OrInplaceU64)(dst, src, n_words);
}

void bwperim_interior(const u8* bw, u8* out, usize height, usize width, i32 conn) noexcept {
    HWY_DYNAMIC_DISPATCH(BwperimInterior)(bw, out, height, width, conn);
}

} // namespace stem::image::detail

#endif // HWY_ONCE
