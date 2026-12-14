#include "stem/image.h"

#include "image_kernels.h"
#include "keel/algo.h"
#include "keel/arena.h"
#include "keel/math.h"
#include "keel/static_array.h"

using namespace keel;

namespace stem::image {

namespace {

void conv3d_replicate(const f64* vol, usize height, usize width, usize depth, const f64 k[27],
                      f64* out) noexcept {
    auto clamp_idx = [](i64 x, usize n) noexcept -> usize {
        if (x < 0) return 0;
        if (x >= as<i64>(n)) return n - 1;
        return as<usize>(x);
    };
    const usize plane = height * width;
    for (usize p = 0; p < depth; ++p) {
        for (usize c = 0; c < width; ++c) {
            for (usize r = 0; r < height; ++r) {
                f64 sum = 0.0;
                for (i32 dp = -1; dp <= 1; ++dp) {
                    const usize pp = clamp_idx(as<i64>(p) + dp, depth);
                    for (i32 dc = -1; dc <= 1; ++dc) {
                        const usize cc = clamp_idx(as<i64>(c) + dc, width);
                        for (i32 dr = -1; dr <= 1; ++dr) {
                            const usize rr = clamp_idx(as<i64>(r) + dr, height);
                            const i32 ki = (dr + 1) + 3 * (dc + 1) + 9 * (dp + 1);
                            sum += k[ki] * vol[rr + height * cc + plane * pp];
                        }
                    }
                }
                out[r + height * c + plane * p] = sum;
            }
        }
    }
}

void build_3x3x3_kernel(const f64 rows3[3][3][3], f64 k[27]) noexcept {
    for (i32 p = 0; p < 3; ++p) {
        for (i32 c = 0; c < 3; ++c) {
            for (i32 r = 0; r < 3; ++r) {
                k[r + 3 * c + 9 * p] = rows3[p][r][c];
            }
        }
    }
}

f64 max_abs(ArrayRef<f64> v) noexcept {
    f64 mx = 0.0;
    for (usize i = 0; i < v.size(); ++i) {
        const f64 a = keel::abs(v[i]);
        if (a > mx) {
            mx = a;
        }
    }
    return mx;
}

Error canny_edge_2d(MatRef<f64> img, f64 lo_in, f64 hi_in, bool thresh_specified, f64 sigma_in,
                    MutMatRef<u8> out, f64& out_lo, f64& out_hi, Allocator* a) {
    const usize height = img.rows();
    const usize width = img.cols();
    const usize total = height * width;
    u8* out_data = out.data();
    fill(out_data, out_data + total, u8{0});
    if (height < 3 || width < 3) {
        out_lo = 0.0;
        out_hi = 0.0;
        return Error::ok();
    }

    const f64 sigma = (is_nan(sigma_in) || !(sigma_in > 0.0)) ? keel::sqrt(2.0) : sigma_in;
    const f64 ssq = sigma * sigma;
    i32 hw = 1;
    for (i32 t = 1; t <= 30; ++t) {
        if (keel::exp(-as<f64>(t * t) / (2.0 * ssq)) > 1e-4) {
            hw = t;
        }
    }
    const usize l = as<usize>(2 * hw + 1);
    Array<f64> g(a);
    g.resize(l);
    Array<f64> dg(a);
    dg.resize(l);
    const f64 norm2pissq = kTau * ssq;
    for (usize i = 0; i < l; ++i) {
        const f64 x = as<f64>(as<i32>(i) - hw);
        g[i] = keel::exp(-(x * x) / (2.0 * ssq)) / norm2pissq;
    }
    dg[0] = g[1] - g[0];
    for (usize i = 1; i + 1 < l; ++i) {
        dg[i] = 0.5 * (g[i + 1] - g[i - 1]);
    }
    dg[l - 1] = g[l - 1] - g[l - 2];

    Array<f64> tmp(a);
    tmp.resize(total);
    Array<f64> gx(a);
    gx.resize(total);
    Array<f64> gy(a);
    gy.resize(total);

    const ImfilterOptions conv_opts{.boundary = PadMode::Replicate, .flip_kernel = true};
    KEEL_TRY(imfilter_2d(img, MatRef<f64>(g.as_ref(), l, 1u), conv_opts,
                         MutMatRef<f64>(tmp.as_mut_ref(), height, width)));
    KEEL_TRY(imfilter_2d(MatRef<f64>(tmp.as_ref(), height, width), MatRef<f64>(dg.as_ref(), 1u, l),
                         conv_opts, MutMatRef<f64>(gx.as_mut_ref(), height, width)));
    KEEL_TRY(imfilter_2d(img, MatRef<f64>(g.as_ref(), 1u, l), conv_opts,
                         MutMatRef<f64>(tmp.as_mut_ref(), height, width)));
    KEEL_TRY(imfilter_2d(MatRef<f64>(tmp.as_ref(), height, width), MatRef<f64>(dg.as_ref(), l, 1u),
                         conv_opts, MutMatRef<f64>(gy.as_mut_ref(), height, width)));

    Array<f64> mag(a);
    mag.resize(total);
    const f64 max_mag = detail::canny_grad_mag_f64(gx.data(), gy.data(), mag.data(), total);
    if (max_mag <= 0.0) {
        out_lo = 0.0;
        out_hi = 0.0;
        return Error::ok();
    }
    for (usize i = 0; i < total; ++i) {
        mag[i] /= max_mag;
    }

    f64 low_t = 0.0;
    f64 high_t = 0.0;
    if (!thresh_specified || is_nan(lo_in)) {
        usize bins[64] = {};
        for (usize i = 0; i < total; ++i) {
            i32 bi = as<i32>(mag[i] * 63.0);
            if (bi < 0) bi = 0;
            if (bi > 63) bi = 63;
            ++bins[as<usize>(bi)];
        }
        const f64 target = 0.7 * as<f64>(total);
        usize cum = 0;
        usize hi_idx = 63;
        for (usize i = 0; i < 64; ++i) {
            cum += bins[i];
            if (as<f64>(cum) > target) {
                hi_idx = i;
                break;
            }
        }
        high_t = as<f64>(hi_idx + 1u) / 64.0;
        low_t = 0.4 * high_t;
    } else if (is_nan(hi_in)) {
        high_t = lo_in;
        low_t = 0.4 * high_t;
    } else {
        low_t = lo_in;
        high_t = hi_in;
    }
    out_lo = low_t;
    out_hi = high_t;

    auto at = [&](usize r, usize c) noexcept -> f64 { return mag[c * height + r]; };

    Array<u8> weak(a);
    weak.assign(total, u8{0});
    struct EdgePix {
        i32 r;
        i32 c;
    };
    Array<EdgePix> stack(a);
    stack.reserve(total / 16 + 1);

    for (usize c = 1; c + 1 < width; ++c) {
        const usize col_off = c * height;
        for (usize r = 1; r + 1 < height; ++r) {
            const usize i = col_off + r;
            const f64 m = mag[i];
            if (m <= low_t) {
                continue;
            }
            const f64 ix = gx[i];
            const f64 iy = gy[i];
            const f64 ax = keel::abs(ix);
            const f64 ay = keel::abs(iy);
            f64 g1 = 0.0;
            f64 g2 = 0.0;
            if ((iy <= 0.0 && ix > -iy) || (iy >= 0.0 && ix < -iy)) {
                const f64 d = ay / ax;
                g1 = at(r, c + 1) * (1.0 - d) + at(r - 1, c + 1) * d;
                g2 = at(r, c - 1) * (1.0 - d) + at(r + 1, c - 1) * d;
            } else if ((ix > 0.0 && -iy >= ix) || (ix < 0.0 && -iy <= ix)) {
                const f64 d = ax / ay;
                g1 = at(r - 1, c) * (1.0 - d) + at(r - 1, c + 1) * d;
                g2 = at(r + 1, c) * (1.0 - d) + at(r + 1, c - 1) * d;
            } else if ((ix <= 0.0 && ix > iy) || (ix >= 0.0 && ix < iy)) {
                const f64 d = ax / ay;
                g1 = at(r - 1, c) * (1.0 - d) + at(r - 1, c - 1) * d;
                g2 = at(r + 1, c) * (1.0 - d) + at(r + 1, c + 1) * d;
            } else {
                const f64 d = ay / ax;
                g1 = at(r, c - 1) * (1.0 - d) + at(r - 1, c - 1) * d;
                g2 = at(r, c + 1) * (1.0 - d) + at(r + 1, c + 1) * d;
            }
            if (m >= g1 && m >= g2) {
                if (m > high_t) {
                    out_data[i] = u8{1};
                    stack.push_back(EdgePix{as<i32>(r), as<i32>(c)});
                } else {
                    weak[i] = u8{1};
                }
            }
        }
    }

    static constexpr i32 kDr8[8] = {-1, -1, -1, 0, 0, 1, 1, 1};
    static constexpr i32 kDc8[8] = {-1, 0, 1, -1, 1, -1, 0, 1};
    const i32 h = as<i32>(height);
    const i32 w = as<i32>(width);
    while (!stack.empty()) {
        const EdgePix p = stack.back();
        stack.pop_back();
        for (i32 k = 0; k < 8; ++k) {
            const i32 nr = p.r + kDr8[k];
            const i32 nc = p.c + kDc8[k];
            if (nr < 0 || nr >= h || nc < 0 || nc >= w) {
                continue;
            }
            const usize q = as<usize>(nc) * height + as<usize>(nr);
            if (!out_data[q] && weak[q] != u8{0}) {
                out_data[q] = u8{1};
                stack.push_back(EdgePix{nr, nc});
            }
        }
    }
    return Error::ok();
}

Error approxcanny_edge_2d(MatRef<f64> img, f64 lo_in, f64 hi_in, bool thresh_specified,
                          MutMatRef<u8> out, f64& out_lo, f64& out_hi, Allocator* a) {
    const usize height = img.rows();
    const usize width = img.cols();
    const usize total = height * width;
    u8* out_data = out.data();
    fill(out_data, out_data + total, u8{0});
    if (height < 3 || width < 3) {
        out_lo = 0.0;
        out_hi = 0.0;
        return Error::ok();
    }

    Array<f64> gx(a);
    gx.resize(total);
    Array<f64> gy(a);
    gy.resize(total);
    const f64* src = img.data();
    auto s_at = [&](i64 r, i64 c) noexcept -> f64 {
        const i64 rr = (r < 0) ? 0 : ((r >= as<i64>(height)) ? as<i64>(height) - 1 : r);
        const i64 cc = (c < 0) ? 0 : ((c >= as<i64>(width)) ? as<i64>(width) - 1 : c);
        return src[as<usize>(cc) * height + as<usize>(rr)];
    };
    Array<f64> mag(a);
    mag.resize(total);
    f64 max_mag = 0.0;
    for (usize c = 0; c < width; ++c) {
        const i64 ic = as<i64>(c);
        for (usize r = 0; r < height; ++r) {
            const i64 ir = as<i64>(r);
            const f64 a00 = s_at(ir - 1, ic - 1), a01 = s_at(ir - 1, ic), a02 = s_at(ir - 1, ic + 1);
            const f64 a10 = s_at(ir, ic - 1),     a12 = s_at(ir, ic + 1);
            const f64 a20 = s_at(ir + 1, ic - 1), a21 = s_at(ir + 1, ic), a22 = s_at(ir + 1, ic + 1);
            const f64 ix = (a02 + 2.0 * a12 + a22) - (a00 + 2.0 * a10 + a20);
            const f64 iy = (a20 + 2.0 * a21 + a22) - (a00 + 2.0 * a01 + a02);
            const usize idx = c * height + r;
            gx[idx] = ix;
            gy[idx] = iy;
            const f64 m = keel::abs(ix) + keel::abs(iy);
            mag[idx] = m;
            if (m > max_mag) max_mag = m;
        }
    }
    if (max_mag <= 0.0) {
        out_lo = 0.0;
        out_hi = 0.0;
        return Error::ok();
    }
    for (usize i = 0; i < total; ++i) {
        mag[i] /= max_mag;
    }

    f64 low_t = 0.0;
    f64 high_t = 0.0;
    if (!thresh_specified || is_nan(lo_in)) {
        usize bins[64] = {};
        for (usize i = 0; i < total; ++i) {
            i32 bi = as<i32>(mag[i] * 63.0);
            if (bi < 0) bi = 0;
            if (bi > 63) bi = 63;
            ++bins[as<usize>(bi)];
        }
        const f64 target = 0.7 * as<f64>(total);
        usize cum = 0;
        usize hi_idx = 63;
        for (usize i = 0; i < 64; ++i) {
            cum += bins[i];
            if (as<f64>(cum) > target) {
                hi_idx = i;
                break;
            }
        }
        high_t = as<f64>(hi_idx + 1u) / 64.0;
        low_t = 0.4 * high_t;
    } else if (is_nan(hi_in)) {
        high_t = lo_in;
        low_t = 0.4 * high_t;
    } else {
        low_t = lo_in;
        high_t = hi_in;
    }
    out_lo = low_t;
    out_hi = high_t;

    auto at = [&](usize r, usize c) noexcept -> f64 { return mag[c * height + r]; };
    constexpr f64 kTan675 = 2.414213562373095;
    Array<u8> weak(a);
    weak.assign(total, u8{0});
    struct EdgePix {
        i32 r;
        i32 c;
    };
    Array<EdgePix> stack(a);
    stack.reserve(total / 16 + 1);

    for (usize c = 1; c + 1 < width; ++c) {
        const usize col_off = c * height;
        for (usize r = 1; r + 1 < height; ++r) {
            const usize i = col_off + r;
            const f64 m = mag[i];
            if (m <= low_t) continue;
            const f64 ix = gx[i];
            const f64 iy = gy[i];
            const f64 ax = keel::abs(ix);
            const f64 ay = keel::abs(iy);
            bool ok = false;
            if (ax > kTan675 * ay) {
                ok = (m > at(r, c - 1) && m >= at(r, c + 1));
            } else if (ay > kTan675 * ax) {
                ok = (m > at(r - 1, c) && m >= at(r + 1, c));
            } else if (ix * iy > 0.0) {
                ok = (m > at(r - 1, c - 1) && m > at(r + 1, c + 1));
            } else {
                ok = (m > at(r - 1, c + 1) && m > at(r + 1, c - 1));
            }
            if (ok) {
                if (m > high_t) {
                    out_data[i] = u8{1};
                    stack.push_back(EdgePix{as<i32>(r), as<i32>(c)});
                } else {
                    weak[i] = u8{1};
                }
            }
        }
    }

    static constexpr i32 kDr8[8] = {-1, -1, -1, 0, 0, 1, 1, 1};
    static constexpr i32 kDc8[8] = {-1, 0, 1, -1, 1, -1, 0, 1};
    const i32 h = as<i32>(height);
    const i32 w = as<i32>(width);
    while (!stack.empty()) {
        const EdgePix p = stack.back();
        stack.pop_back();
        for (i32 k = 0; k < 8; ++k) {
            const i32 nr = p.r + kDr8[k];
            const i32 nc = p.c + kDc8[k];
            if (nr < 0 || nr >= h || nc < 0 || nc >= w) continue;
            const usize q = as<usize>(nc) * height + as<usize>(nr);
            if (!out_data[q] && weak[q] != u8{0}) {
                out_data[q] = u8{1};
                stack.push_back(EdgePix{nr, nc});
            }
        }
    }
    return Error::ok();
}

} // namespace

Error imgradientxy_2d(MatRef<f64> img, GradientMethod method, MutMatRef<f64> out_gx,
                      MutMatRef<f64> out_gy) noexcept {
    const usize height = img.rows();
    const usize width = img.cols();
    if (img.empty() || out_gx.rows() != height || out_gx.cols() != width ||
        out_gy.rows() != height || out_gy.cols() != width) {
        return Error{ErrorCode::InvalidArgument, 0};
    }
    const f64* img_col_major = img.data();
    f64* out_gx_col_major = out_gx.data();
    f64* out_gy_col_major = out_gy.data();
    const ImfilterOptions repl_opts{.boundary = PadMode::Replicate};
    // Kernels stored column-major for imfilter_2d (correlation, replicate border).
    switch (method) {
        case GradientMethod::Prewitt: {
            static constexpr f64 kKx[9] = {-1, -1, -1, 0, 0, 0, 1, 1, 1};
            static constexpr f64 kKy[9] = {-1, 0, 1, -1, 0, 1, -1, 0, 1};
            KEEL_TRY(imfilter_2d(img, MatRef<f64>(ArrayRef<f64>(kKx, 9), 3u, 3u), repl_opts,
                                 out_gx));
            KEEL_TRY(imfilter_2d(img, MatRef<f64>(ArrayRef<f64>(kKy, 9), 3u, 3u), repl_opts,
                                 out_gy));
            break;
        }
        case GradientMethod::Central: {
            for (usize r = 0; r < height; ++r) {
                for (usize c = 0; c < width; ++c) {
                    const usize idx = c * height + r;
                    if (width == 1) {
                        out_gx_col_major[idx] = 0.0;
                    } else if (c == 0) {
                        out_gx_col_major[idx] =
                            img_col_major[1 * height + r] - img_col_major[0 * height + r];
                    } else if (c == width - 1) {
                        out_gx_col_major[idx] = img_col_major[(width - 1) * height + r] -
                                                img_col_major[(width - 2) * height + r];
                    } else {
                        out_gx_col_major[idx] = 0.5 * (img_col_major[(c + 1) * height + r] -
                                                       img_col_major[(c - 1) * height + r]);
                    }
                }
            }
            for (usize c = 0; c < width; ++c) {
                const usize col_off = c * height;
                for (usize r = 0; r < height; ++r) {
                    const usize idx = col_off + r;
                    if (height == 1) {
                        out_gy_col_major[idx] = 0.0;
                    } else if (r == 0) {
                        out_gy_col_major[idx] =
                            img_col_major[col_off + 1] - img_col_major[col_off + 0];
                    } else if (r == height - 1) {
                        out_gy_col_major[idx] = img_col_major[col_off + (height - 1)] -
                                                img_col_major[col_off + (height - 2)];
                    } else {
                        out_gy_col_major[idx] = 0.5 * (img_col_major[col_off + (r + 1)] -
                                                       img_col_major[col_off + (r - 1)]);
                    }
                }
            }
            break;
        }
        case GradientMethod::Intermediate: {
            static constexpr f64 kK[2] = {-1.0, 1.0};
            KEEL_TRY(imfilter_2d(img, MatRef<f64>(ArrayRef<f64>(kK, 2), 1u, 2u), repl_opts,
                                 out_gx));
            KEEL_TRY(imfilter_2d(img, MatRef<f64>(ArrayRef<f64>(kK, 2), 2u, 1u), repl_opts,
                                 out_gy));
            break;
        }
        case GradientMethod::Sobel:
        default: {
            static constexpr f64 kKx[9] = {-1, -2, -1, 0, 0, 0, 1, 2, 1};
            static constexpr f64 kKy[9] = {-1, 0, 1, -2, 0, 2, -1, 0, 1};
            KEEL_TRY(imfilter_2d(img, MatRef<f64>(ArrayRef<f64>(kKx, 9), 3u, 3u), repl_opts,
                                 out_gx));
            KEEL_TRY(imfilter_2d(img, MatRef<f64>(ArrayRef<f64>(kKy, 9), 3u, 3u), repl_opts,
                                 out_gy));
            break;
        }
    }
    return Error::ok();
}

Error imgradient_roberts_2d(MatRef<f64> img, MutMatRef<f64> out_mag,
                            MutMatRef<f64> out_dir) noexcept {
    const usize height = img.rows();
    const usize width = img.cols();
    const usize total = height * width;
    if (img.empty() || out_mag.rows() != height || out_mag.cols() != width ||
        (!out_dir.empty() && (out_dir.rows() != height || out_dir.cols() != width))) {
        return Error{ErrorCode::InvalidArgument, 0};
    }
    ArenaTemp scratch = keel::get_scratch(nullptr);
    Array<f64> gx(total, 0.0, scratch.allocator());
    Array<f64> gy(total, 0.0, scratch.allocator());
    static constexpr f64 kRx[4] = {1.0, 0.0, 0.0, -1.0};
    static constexpr f64 kRy[4] = {0.0, -1.0, 1.0, 0.0};
    const ImfilterOptions repl_opts{.boundary = PadMode::Replicate};
    KEEL_TRY(imfilter_2d(img, MatRef<f64>(ArrayRef<f64>(kRx, 4), 2u, 2u), repl_opts,
                         MutMatRef<f64>(gx.as_mut_ref(), height, width)));
    KEEL_TRY(imfilter_2d(img, MatRef<f64>(ArrayRef<f64>(kRy, 4), 2u, 2u), repl_opts,
                         MutMatRef<f64>(gy.as_mut_ref(), height, width)));

    f64* mag_ptr = out_mag.data();
    const bool need_dir = !out_dir.empty();
    f64* dir_ptr = need_dir ? out_dir.data() : nullptr;
    const f64 r2d = 180.0 / kPi;
    for (usize i = 0; i < total; ++i) {
        const f64 x = gx[i];
        const f64 y = gy[i];
        mag_ptr[i] = keel::hypot(x, y);
        if (need_dir) {
            if (x == 0.0 && y == 0.0) {
                dir_ptr[i] = 0.0;
            } else {
                f64 ang = (keel::atan2(y, -x) - 0.75 * kPi) * r2d;
                while (ang <= -180.0) ang += 360.0;
                while (ang > 180.0) ang -= 360.0;
                dir_ptr[i] = ang;
            }
        }
    }
    return Error::ok();
}

Error imgradientxyz_3d(VolRef<f64> vol, GradientMethod method, MutVolRef<f64> out_gx,
                       MutVolRef<f64> out_gy, MutVolRef<f64> out_gz) noexcept {
    const usize height = vol.extent(0);
    const usize width = vol.extent(1);
    const usize depth = vol.extent(2);
    const usize total = height * width * depth;
    if (vol.empty() || out_gx.extent(0) != height || out_gx.extent(1) != width ||
        out_gx.extent(2) != depth || out_gy.extent(0) != height || out_gy.extent(1) != width ||
        out_gy.extent(2) != depth || out_gz.extent(0) != height || out_gz.extent(1) != width ||
        out_gz.extent(2) != depth) {
        return Error{ErrorCode::InvalidArgument, 0};
    }
    const f64* vol_col_major = vol.data();
    f64* gx_data = out_gx.data();
    f64* gy_data = out_gy.data();
    f64* gz_data = out_gz.data();

    if (method == GradientMethod::Sobel) {
        static constexpr f64 kHx[3][3][3] = {
            {{-1, 0, 1}, {-3, 0, 3}, {-1, 0, 1}},
            {{-3, 0, 3}, {-6, 0, 6}, {-3, 0, 3}},
            {{-1, 0, 1}, {-3, 0, 3}, {-1, 0, 1}},
        };
        static constexpr f64 kHy[3][3][3] = {
            {{-1, -3, -1}, {0, 0, 0}, {1, 3, 1}},
            {{-3, -6, -3}, {0, 0, 0}, {3, 6, 3}},
            {{-1, -3, -1}, {0, 0, 0}, {1, 3, 1}},
        };
        static constexpr f64 kHz[3][3][3] = {
            {{-1, -3, -1}, {-3, -6, -3}, {-1, -3, -1}},
            {{0, 0, 0}, {0, 0, 0}, {0, 0, 0}},
            {{1, 3, 1}, {3, 6, 3}, {1, 3, 1}},
        };
        f64 kx[27];
        f64 ky[27];
        f64 kz[27];
        build_3x3x3_kernel(kHx, kx);
        build_3x3x3_kernel(kHy, ky);
        build_3x3x3_kernel(kHz, kz);
        conv3d_replicate(vol_col_major, height, width, depth, kx, gx_data);
        conv3d_replicate(vol_col_major, height, width, depth, ky, gy_data);
        conv3d_replicate(vol_col_major, height, width, depth, kz, gz_data);
        return Error::ok();
    }
    if (method == GradientMethod::Prewitt) {
        static constexpr f64 kHx[3][3][3] = {
            {{-1, 0, 1}, {-1, 0, 1}, {-1, 0, 1}},
            {{-1, 0, 1}, {-1, 0, 1}, {-1, 0, 1}},
            {{-1, 0, 1}, {-1, 0, 1}, {-1, 0, 1}},
        };
        static constexpr f64 kHy[3][3][3] = {
            {{-1, -1, -1}, {0, 0, 0}, {1, 1, 1}},
            {{-1, -1, -1}, {0, 0, 0}, {1, 1, 1}},
            {{-1, -1, -1}, {0, 0, 0}, {1, 1, 1}},
        };
        static constexpr f64 kHz[3][3][3] = {
            {{-1, -1, -1}, {-1, -1, -1}, {-1, -1, -1}},
            {{0, 0, 0}, {0, 0, 0}, {0, 0, 0}},
            {{1, 1, 1}, {1, 1, 1}, {1, 1, 1}},
        };
        f64 kx[27];
        f64 ky[27];
        f64 kz[27];
        build_3x3x3_kernel(kHx, kx);
        build_3x3x3_kernel(kHy, ky);
        build_3x3x3_kernel(kHz, kz);
        conv3d_replicate(vol_col_major, height, width, depth, kx, gx_data);
        conv3d_replicate(vol_col_major, height, width, depth, ky, gy_data);
        conv3d_replicate(vol_col_major, height, width, depth, kz, gz_data);
        return Error::ok();
    }

    const usize plane = height * width;
    auto idx = [&](usize r, usize c, usize p) noexcept -> usize {
        return r + height * c + plane * p;
    };
    fill(gx_data, gx_data + total, 0.0);
    fill(gy_data, gy_data + total, 0.0);
    fill(gz_data, gz_data + total, 0.0);

    if (method == GradientMethod::Central) {
        for (usize p = 0; p < depth; ++p) {
            for (usize r = 0; r < height; ++r) {
                for (usize c = 0; c < width; ++c) {
                    if (width == 1) {
                        gx_data[idx(r, c, p)] = 0.0;
                    } else if (c == 0) {
                        gx_data[idx(r, c, p)] =
                            vol_col_major[idx(r, 1, p)] - vol_col_major[idx(r, 0, p)];
                    } else if (c == width - 1) {
                        gx_data[idx(r, c, p)] = vol_col_major[idx(r, width - 1, p)] -
                                                vol_col_major[idx(r, width - 2, p)];
                    } else {
                        gx_data[idx(r, c, p)] =
                            0.5 *
                            (vol_col_major[idx(r, c + 1, p)] - vol_col_major[idx(r, c - 1, p)]);
                    }
                }
            }
        }
        for (usize p = 0; p < depth; ++p) {
            for (usize c = 0; c < width; ++c) {
                for (usize r = 0; r < height; ++r) {
                    if (height == 1) {
                        gy_data[idx(r, c, p)] = 0.0;
                    } else if (r == 0) {
                        gy_data[idx(r, c, p)] =
                            vol_col_major[idx(1, c, p)] - vol_col_major[idx(0, c, p)];
                    } else if (r == height - 1) {
                        gy_data[idx(r, c, p)] = vol_col_major[idx(height - 1, c, p)] -
                                                vol_col_major[idx(height - 2, c, p)];
                    } else {
                        gy_data[idx(r, c, p)] =
                            0.5 *
                            (vol_col_major[idx(r + 1, c, p)] - vol_col_major[idx(r - 1, c, p)]);
                    }
                }
            }
        }
        for (usize c = 0; c < width; ++c) {
            for (usize r = 0; r < height; ++r) {
                for (usize p = 0; p < depth; ++p) {
                    if (depth == 1) {
                        gz_data[idx(r, c, p)] = 0.0;
                    } else if (p == 0) {
                        gz_data[idx(r, c, p)] =
                            vol_col_major[idx(r, c, 1)] - vol_col_major[idx(r, c, 0)];
                    } else if (p == depth - 1) {
                        gz_data[idx(r, c, p)] = vol_col_major[idx(r, c, depth - 1)] -
                                                vol_col_major[idx(r, c, depth - 2)];
                    } else {
                        gz_data[idx(r, c, p)] =
                            0.5 *
                            (vol_col_major[idx(r, c, p + 1)] - vol_col_major[idx(r, c, p - 1)]);
                    }
                }
            }
        }
        return Error::ok();
    }

    // Intermediate: forward diff with trailing slice zero.
    for (usize p = 0; p < depth; ++p) {
        for (usize r = 0; r < height; ++r) {
            for (usize c = 0; c + 1 < width; ++c) {
                gx_data[idx(r, c, p)] =
                    vol_col_major[idx(r, c + 1, p)] - vol_col_major[idx(r, c, p)];
            }
        }
    }
    for (usize p = 0; p < depth; ++p) {
        for (usize c = 0; c < width; ++c) {
            for (usize r = 0; r + 1 < height; ++r) {
                gy_data[idx(r, c, p)] =
                    vol_col_major[idx(r + 1, c, p)] - vol_col_major[idx(r, c, p)];
            }
        }
    }
    for (usize c = 0; c < width; ++c) {
        for (usize r = 0; r < height; ++r) {
            for (usize p = 0; p + 1 < depth; ++p) {
                gz_data[idx(r, c, p)] =
                    vol_col_major[idx(r, c, p + 1)] - vol_col_major[idx(r, c, p)];
            }
        }
    }
    return Error::ok();
}

Error edge_2d_ex(MatRef<f64> img, const EdgeOptions& opts, MutMatRef<u8> out, f64& out_thresh_lo,
                 f64& out_thresh_hi, MutMatRef<f64> out_gv, MutMatRef<f64> out_gh, Allocator* alloc) {
    const usize height = img.rows();
    const usize width = img.cols();
    const usize total = height * width;
    if (img.empty() || out.rows() != height || out.cols() != width) {
        return Error{ErrorCode::InvalidArgument, 0};
    }
    ArenaTemp scratch = keel::get_scratch(alloc);
    Allocator* a = scratch.allocator();
    out_thresh_lo = 0.0;
    out_thresh_hi = Limits<f64>::quiet_nan();

    if (opts.method == EdgeMethod::Canny) {
        return canny_edge_2d(img, opts.thresh_lo, opts.thresh_hi, opts.thresh_specified, opts.sigma,
                             out, out_thresh_lo, out_thresh_hi, a);
    }
    if (opts.method == EdgeMethod::ApproxCanny) {
        return approxcanny_edge_2d(img, opts.thresh_lo, opts.thresh_hi, opts.thresh_specified,
                                   out, out_thresh_lo, out_thresh_hi, a);
    }

    const ImfilterOptions repl_opts{.boundary = PadMode::Replicate};
    u8* out_col_major = out.data();
    fill(out_col_major, out_col_major + total, u8{0});

    if (opts.method == EdgeMethod::Log || opts.method == EdgeMethod::ZeroCross) {
        const f64 sigma = (is_nan(opts.sigma) || !(opts.sigma > 0.0)) ? 2.0 : opts.sigma;
        const i32 rad = max(i32{1}, as<i32>(keel::ceil(3.0 * sigma)));
        const i32 ksz = 2 * rad + 1;
        KEEL_TRY_ASSIGN(const Kernel2D klog, fspecial_log(ksz, ksz, sigma, a));
        Array<f64> y(a);
        y.resize(total);
        KEEL_TRY(imfilter_2d(img, klog.view(), repl_opts,
                             MutMatRef<f64>(y.as_mut_ref(), height, width)));
        f64 mean_abs = 0.0;
        for (usize i = 0; i < total; ++i) {
            mean_abs += keel::abs(y[i]);
        }
        mean_abs /= as<f64>(total);
        const f64 th =
            (!opts.thresh_specified || is_nan(opts.thresh_lo)) ? (0.75 * mean_abs) : opts.thresh_lo;
        out_thresh_lo = th;

        auto y_at = [&](usize r, usize c) noexcept -> f64 { return y[c * height + r]; };
        for (usize c = 1; c + 1 < width; ++c) {
            for (usize r = 1; r + 1 < height; ++r) {
                const f64 v = y_at(r, c);
                bool zc = false;
                if (v < 0.0) {
                    const f64 l = y_at(r, c - 1), ri = y_at(r, c + 1);
                    const f64 u = y_at(r - 1, c), d = y_at(r + 1, c);
                    zc = (ri > 0.0 && keel::abs(v - ri) > th) ||
                         (l > 0.0 && keel::abs(v - l) > th) ||
                         (d > 0.0 && keel::abs(v - d) > th) ||
                         (u > 0.0 && keel::abs(v - u) > th);
                } else if (v == 0.0) {
                    const f64 l = y_at(r, c - 1), ri = y_at(r, c + 1);
                    const f64 u = y_at(r - 1, c), d = y_at(r + 1, c);
                    zc = (l * ri < 0.0 && keel::abs(l - ri) > 2.0 * th) ||
                         (u * d < 0.0 && keel::abs(u - d) > 2.0 * th);
                }
                out_col_major[c * height + r] = zc ? u8{1} : u8{0};
            }
        }
        return Error::ok();
    }

    Array<f64> gx(a);
    gx.resize(total);
    Array<f64> gy(a);
    gy.resize(total);
    const f64* src = img.data();
    auto clamp_edge = [](i64 x, usize n) noexcept -> usize {
        if (x < 0) return 0u;
        if (x >= as<i64>(n)) return n - 1u;
        return as<usize>(x);
    };

    f64 scale_factor = 4.0;
    if (opts.method == EdgeMethod::Roberts) {
        scale_factor = 6.0;
        for (usize c = 0; c < width; ++c) {
            const usize c1 = (c + 1 < width) ? (c + 1) : (width - 1);
            for (usize r = 0; r < height; ++r) {
                const usize r1 = (r + 1 < height) ? (r + 1) : (height - 1);
                const f64 a00 = src[c * height + r];
                const f64 a01 = src[c1 * height + r];
                const f64 a10 = src[c * height + r1];
                const f64 a11 = src[c1 * height + r1];
                gx[c * height + r] = 0.5 * (a00 - a11);
                gy[c * height + r] = 0.5 * (a01 - a10);
            }
        }
    } else if (opts.method == EdgeMethod::Prewitt) {
        for (usize c = 0; c < width; ++c) {
            const usize cm = clamp_edge(as<i64>(c) - 1, width);
            const usize cp = clamp_edge(as<i64>(c) + 1, width);
            for (usize r = 0; r < height; ++r) {
                const usize rm = clamp_edge(as<i64>(r) - 1, height);
                const usize rp = clamp_edge(as<i64>(r) + 1, height);
                const f64 s_left = src[cm * height + rm] + src[cm * height + r] + src[cm * height + rp];
                const f64 s_right = src[cp * height + rm] + src[cp * height + r] + src[cp * height + rp];
                const f64 s_top = src[cm * height + rm] + src[c * height + rm] + src[cp * height + rm];
                const f64 s_bot = src[cm * height + rp] + src[c * height + rp] + src[cp * height + rp];
                gx[c * height + r] = (s_left - s_right) / 6.0;
                gy[c * height + r] = (s_top - s_bot) / 6.0;
            }
        }
    } else {
        // Sobel: correlate with op' (for Gv) and op = [1 2 1; 0 0 0; -1 -2 -1]/8 (for Gh) in column-major order.
        static constexpr f64 kOpT[9] = {0.125, 0.25, 0.125, 0.0, 0.0, 0.0, -0.125, -0.25, -0.125};
        static constexpr f64 kOp[9]  = {0.125, 0.0, -0.125, 0.25, 0.0, -0.25, 0.125, 0.0, -0.125};
        for (usize c = 0; c < width; ++c) {
            for (usize r = 0; r < height; ++r) {
                f64 sv = 0.0;
                f64 sh = 0.0;
                for (i32 kc = 0; kc < 3; ++kc) {
                    const usize cc = clamp_edge(as<i64>(c) + kc - 1, width);
                    for (i32 kr = 0; kr < 3; ++kr) {
                        const usize rr = clamp_edge(as<i64>(r) + kr - 1, height);
                        const f64 px = src[cc * height + rr];
                        const usize ki = as<usize>(kc) * 3u + as<usize>(kr);
                        sv += kOpT[ki] * px;
                        sh += kOp[ki] * px;
                    }
                }
                gx[c * height + r] = sv;
                gy[c * height + r] = sh;
            }
        }
    }

    if (out_gv.rows() == height && out_gv.cols() == width) {
        copy_n(gx.data(), total, out_gv.data());
    }
    if (out_gh.rows() == height && out_gh.cols() == width) {
        copy_n(gy.data(), total, out_gh.data());
    }

    const f64 kx = (opts.direction == EdgeDirection::Horizontal) ? 0.0 : 1.0;
    const f64 ky = (opts.direction == EdgeDirection::Vertical) ? 0.0 : 1.0;
    Array<f64> bv(a);
    bv.resize(total);
    Array<f64> bh(a);
    bh.resize(total);
    Array<f64> b(a);
    b.resize(total);
    f64 sum_b = 0.0;
    for (usize i = 0; i < total; ++i) {
        const f64 v2 = gx[i] * gx[i];
        const f64 h2 = gy[i] * gy[i];
        bv[i] = v2;
        bh[i] = h2;
        const f64 bi = kx * v2 + ky * h2;
        b[i] = bi;
        sum_b += bi;
    }

    f64 cutoff = 0.0;
    if (!opts.thresh_specified || is_nan(opts.thresh_lo)) {
        cutoff = scale_factor * (sum_b / as<f64>(total));
        out_thresh_lo = keel::sqrt(cutoff);
    } else {
        out_thresh_lo = opts.thresh_lo;
        cutoff = opts.thresh_lo * opts.thresh_lo;
    }

    if (!opts.thinning) {
        for (usize i = 0; i < total; ++i) {
            out_col_major[i] = (b[i] > cutoff) ? u8{1} : u8{0};
        }
        return Error::ok();
    }

    auto b_at = [&](i64 r, i64 c) noexcept -> f64 {
        if (r < 0 || r >= as<i64>(height) || c < 0 || c >= as<i64>(width)) return 0.0;
        return b[as<usize>(c) * height + as<usize>(r)];
    };

    for (usize c = 0; c < width; ++c) {
        const i64 ic = as<i64>(c);
        for (usize r = 0; r < height; ++r) {
            const i64 ir = as<i64>(r);
            const usize idx = c * height + r;
            const f64 bc = b[idx];
            if (bc <= cutoff) continue;
            bool keep = false;
            if (opts.method == EdgeMethod::Roberts) {
                const bool d1 = bv[idx] >= bh[idx];
                const bool d2 = bh[idx] >= bv[idx];
                keep = (d1 && bc >= b_at(ir - 1, ic - 1) && bc > b_at(ir + 1, ic + 1)) ||
                       (d2 && bc >= b_at(ir - 1, ic + 1) && bc > b_at(ir + 1, ic - 1));
            } else if (opts.direction == EdgeDirection::Both) {
                keep = ((bv[idx] >= bh[idx]) && bc >= b_at(ir, ic - 1) && bc > b_at(ir, ic + 1)) ||
                       ((bh[idx] >= bv[idx]) && bc >= b_at(ir - 1, ic) && bc > b_at(ir + 1, ic));
            } else if (opts.direction == EdgeDirection::Vertical) {
                keep = (bv[idx] >= bh[idx]) &&
                       ((bc >= b_at(ir, ic - 1) && bc > b_at(ir, ic + 1)) ||
                        (bc >= b_at(ir - 1, ic) && bc > b_at(ir + 1, ic)));
            } else {
                keep = (bh[idx] >= bv[idx]) &&
                       ((bc >= b_at(ir - 1, ic) && bc > b_at(ir + 1, ic)) ||
                        (bc >= b_at(ir, ic - 1) && bc > b_at(ir, ic + 1)));
            }
            if (keep) out_col_major[idx] = u8{1};
        }
    }
    return Error::ok();
}

Error edge_2d(MatRef<f64> img, EdgeMethod method, f64 thresh, MutMatRef<u8> out, Allocator* alloc) {
    EdgeOptions opts;
    opts.method = method;
    opts.thresh_lo = thresh;
    opts.thresh_specified = !is_nan(thresh);
    f64 out_lo = 0.0;
    f64 out_hi = 0.0;
    return edge_2d_ex(img, opts, out, out_lo, out_hi, {}, {}, alloc);
}

Error edge_2d(MatRef<u8> img, EdgeMethod method, f64 thresh, MutMatRef<u8> out, Allocator* alloc) {
    const usize height = img.rows();
    const usize width = img.cols();
    const usize total = height * width;
    if (img.empty() || out.rows() != height || out.cols() != width) {
        return Error{ErrorCode::InvalidArgument, 0};
    }
    ArenaTemp scratch = keel::get_scratch(alloc);
    Allocator* a = scratch.allocator();
    Array<f64> img_f64(a);
    img_f64.resize(total);
    detail::u8_to_f64(img.data(), img_f64.data(), total);
    return edge_2d(MatRef<f64>(img_f64.as_ref(), height, width), method, thresh, out, a);
}

Error cornermetric_2d(MatRef<f64> unit_img, CornerMethod method, f64 sensitivity_factor,
                      ArrayRef<f64> filter_coef, MutMatRef<f64> out, Allocator* alloc) {
    const usize height = unit_img.rows();
    const usize width = unit_img.cols();
    const usize total = height * width;
    if (height < 3 || width < 3 || out.rows() != height || out.cols() != width) {
        return Error{ErrorCode::InvalidArgument, 0};
    }
    if (method == CornerMethod::Harris &&
        (!(sensitivity_factor > 0.0) || !(sensitivity_factor < 0.25))) {
        return Error{ErrorCode::InvalidArgument, 0};
    }

    static constexpr f64 kDefaultCoef[5] = {0.12007838424321347, 0.23388075658535030,
                                            0.29208171834287243, 0.23388075658535030,
                                            0.12007838424321347};
    ArrayRef<f64> fc =
        (filter_coef.size() == 0) ? ArrayRef<f64>(kDefaultCoef, 5) : filter_coef;
    const usize lc = fc.size();
    if (lc < 3 || (lc % 2) == 0) {
        return Error{ErrorCode::InvalidArgument, 0};
    }
    const usize half_lc = lc / 2;
    const usize removed = half_lc - 1;

    ArenaTemp scratch = keel::get_scratch(alloc);
    Allocator* a = scratch.allocator();
    Array<f64> dx(a);
    dx.resize(total);
    Array<f64> dy(a);
    dy.resize(total);
    static constexpr f64 kDiff[3] = {-1.0, 0.0, 1.0};
    const ImfilterOptions conv_opts{.boundary = PadMode::Replicate, .flip_kernel = true};
    KEEL_TRY(imfilter_2d(unit_img, MatRef<f64>(ArrayRef<f64>(kDiff, 3), 1u, 3u), conv_opts,
                         MutMatRef<f64>(dx.as_mut_ref(), height, width)));
    KEEL_TRY(imfilter_2d(unit_img, MatRef<f64>(ArrayRef<f64>(kDiff, 3), 3u, 1u), conv_opts,
                         MutMatRef<f64>(dy.as_mut_ref(), height, width)));

    const usize ht = height - 2;
    const usize wt = width - 2;
    const usize nt = ht * wt;
    Array<f64> amat(a);
    amat.resize(nt);
    Array<f64> bmat(a);
    bmat.resize(nt);
    Array<f64> cmat(a);
    cmat.resize(nt);
    for (usize c = 0; c < wt; ++c) {
        for (usize r = 0; r < ht; ++r) {
            const usize src = (c + 1) * height + (r + 1);
            const f64 dxv = dx[src];
            const f64 dyv = dy[src];
            const usize dst = c * ht + r;
            amat[dst] = dxv * dxv;
            bmat[dst] = dyv * dyv;
            cmat[dst] = dxv * dyv;
        }
    }

    Array<f64> wk(a);
    wk.resize(lc * lc);
    for (usize c = 0; c < lc; ++c) {
        for (usize r = 0; r < lc; ++r) {
            wk[c * lc + r] = fc[r] * fc[c];
        }
    }

    const usize hp = ht + 2 * half_lc;
    const usize wp = wt + 2 * half_lc;
    Array<f64> padded(a);
    padded.resize(hp * wp);
    Array<f64> filt(a);
    filt.resize(hp * wp);

    auto smooth_and_crop = [&](ArrayRef<f64> src, MutArrayRef<f64> dst_hw) -> Error {
        const i32 ph = as<i32>(half_lc);
        KEEL_TRY(padarray(MatRef<f64>(src, ht, wt), ph, ph, ph, ph, PadMode::Replicate, 0.0,
                          MutMatRef<f64>(padded.as_mut_ref(), hp, wp)));
        KEEL_TRY(imfilter_2d(MatRef<f64>(padded.as_ref(), hp, wp), MatRef<f64>(wk.as_ref(), lc, lc),
                             conv_opts, MutMatRef<f64>(filt.as_mut_ref(), hp, wp)));
        for (usize c = 0; c < width; ++c) {
            for (usize r = 0; r < height; ++r) {
                dst_hw[c * height + r] = filt[(c + removed) * hp + (r + removed)];
            }
        }
        return Error::ok();
    };

    Array<f64> af(a);
    af.resize(total);
    Array<f64> bf(a);
    bf.resize(total);
    Array<f64> cf(a);
    cf.resize(total);
    KEEL_TRY(smooth_and_crop(amat.as_ref(), af.as_mut_ref()));
    KEEL_TRY(smooth_and_crop(bmat.as_ref(), bf.as_mut_ref()));
    KEEL_TRY(smooth_and_crop(cmat.as_ref(), cf.as_mut_ref()));

    f64* out_col_major = out.data();
    if (method == CornerMethod::Harris) {
        for (usize i = 0; i < total; ++i) {
            const f64 s = af[i] + bf[i];
            out_col_major[i] = af[i] * bf[i] - cf[i] * cf[i] - sensitivity_factor * s * s;
        }
    } else {
        for (usize i = 0; i < total; ++i) {
            const f64 s = af[i] + bf[i];
            const f64 d = af[i] - bf[i];
            out_col_major[i] = (s - keel::sqrt(d * d + 4.0 * cf[i] * cf[i])) * 0.5;
        }
    }
    return Error::ok();
}

Result<Array<BoundaryPoint>> corner_peaks_2d(MatRef<f64> metric, i32 max_n, f64 quality_level,
                                             Allocator* alloc) {
    const usize height = metric.rows();
    const usize width = metric.cols();
    const usize total = height * width;
    if (metric.empty() || !is_finite(quality_level) ||
        !(quality_level >= 0.0 && quality_level <= 1.0)) {
        return ErrorCode::InvalidArgument;
    }
    Array<BoundaryPoint> out_peaks(alloc);
    const f64* metric_col_major = metric.data();
    f64 mx = -Limits<f64>::infinity();
    for (usize i = 0; i < total; ++i) {
        const f64 v = metric_col_major[i];
        if (is_finite(v) && v > mx) {
            mx = v;
        }
    }
    if (!(mx > 0.0) || !is_finite(mx)) {
        return out_peaks;
    }
    const f64 thr = quality_level * mx;
    auto at = [&](usize r, usize c) noexcept -> f64 { return metric_col_major[c * height + r]; };

    ArenaTemp scratch = keel::get_scratch(alloc);
    Allocator* a = scratch.allocator();
    Array<u8> is_max(a);
    is_max.assign(total, u8{0});
    for (usize c = 0; c < width; ++c) {
        for (usize r = 0; r < height; ++r) {
            const f64 v = at(r, c);
            if (!(v > thr)) {
                continue;
            }
            bool peak = true;
            for (i32 dc = -1; dc <= 1 && peak; ++dc) {
                for (i32 dr = -1; dr <= 1 && peak; ++dr) {
                    if (dr == 0 && dc == 0) {
                        continue;
                    }
                    const i64 rr = as<i64>(r) + dr;
                    const i64 cc = as<i64>(c) + dc;
                    if (rr < 0 || cc < 0 || rr >= as<i64>(height) || cc >= as<i64>(width)) {
                        continue;
                    }
                    if (at(as<usize>(rr), as<usize>(cc)) > v) {
                        peak = false;
                    }
                }
            }
            if (peak) {
                is_max[c * height + r] = 1;
            }
        }
    }

    const f64 quantum = mx * 1e-9;
    struct Peak {
        f64 row;
        f64 col;
        i64 key;
    };
    Array<Peak> peaks(a);
    Array<u8> seen(a);
    seen.assign(total, u8{0});
    Array<usize> stack(a);
    for (usize idx = 0; idx < total; ++idx) {
        if (!is_max[idx] || seen[idx]) {
            continue;
        }
        f64 sum_r = 0.0;
        f64 sum_c = 0.0;
        f64 best = metric_col_major[idx];
        usize cnt = 0;
        stack.clear();
        stack.push_back(idx);
        seen[idx] = 1;
        while (!stack.empty()) {
            const usize p = stack.back();
            stack.pop_back();
            const usize pr = p % height;
            const usize pc = p / height;
            sum_r += as<f64>(pr);
            sum_c += as<f64>(pc);
            ++cnt;
            if (metric_col_major[p] > best) {
                best = metric_col_major[p];
            }
            for (i32 dc = -1; dc <= 1; ++dc) {
                for (i32 dr = -1; dr <= 1; ++dr) {
                    if (dr == 0 && dc == 0) {
                        continue;
                    }
                    const i64 rr = as<i64>(pr) + dr;
                    const i64 cc = as<i64>(pc) + dc;
                    if (rr < 0 || cc < 0 || rr >= as<i64>(height) || cc >= as<i64>(width)) {
                        continue;
                    }
                    const usize q = as<usize>(cc) * height + as<usize>(rr);
                    if (is_max[q] && !seen[q]) {
                        seen[q] = 1;
                        stack.push_back(q);
                    }
                }
            }
        }
        peaks.push_back(
            Peak{sum_r / as<f64>(cnt), sum_c / as<f64>(cnt), round_i64(best / quantum)});
    }

    stable_sort(peaks.begin(), peaks.end(),
                [](const Peak& x, const Peak& y) noexcept { return x.key > y.key; });
    usize k_out = peaks.size();
    if (max_n >= 0 && as<usize>(max_n) < k_out) {
        k_out = as<usize>(max_n);
    }
    out_peaks.reserve(k_out);
    for (usize i = 0; i < k_out; ++i) {
        out_peaks.push_back(BoundaryPoint{round_i64(peaks[i].row), round_i64(peaks[i].col)});
    }
    return out_peaks;
}

Result<HoughResult> hough_2d(MatRef<u8> bw, f64 rho_res, ArrayRef<f64> theta_deg,
                             Allocator* alloc) {
    const usize height = bw.rows();
    const usize width = bw.cols();
    if (bw.empty() || !(rho_res > 0.0) || !is_finite(rho_res) || theta_deg.size() == 0) {
        return ErrorCode::InvalidArgument;
    }
    const usize ntheta = theta_deg.size();
    for (usize k = 0; k < ntheta; ++k) {
        if (!is_finite(theta_deg[k])) {
            return ErrorCode::InvalidArgument;
        }
    }
    const f64 d_diag = keel::sqrt(as<f64>(height - 1) * as<f64>(height - 1) +
                            as<f64>(width - 1) * as<f64>(width - 1));
    const usize q = (d_diag == 0.0) ? 0 : as<usize>(keel::ceil(d_diag / rho_res));
    const usize nrho = 2 * q + 1;

    HoughResult res(alloc);
    res.num_rho = nrho;
    res.num_theta = ntheta;
    res.rho.resize(nrho);
    if (nrho == 1) {
        res.rho[0] = 0.0;
    } else {
        const f64 lo = -as<f64>(q) * rho_res;
        for (usize i = 0; i < nrho; ++i) {
            res.rho[i] = lo + rho_res * as<f64>(i);
        }
    }

    ArenaTemp scratch = keel::get_scratch(alloc);
    Allocator* a = scratch.allocator();
    constexpr f64 kDeg2Rad = kPi / 180.0;
    Array<f64> cos_t(a);
    cos_t.resize(ntheta);
    Array<f64> sin_t(a);
    sin_t.resize(ntheta);
    for (usize k = 0; k < ntheta; ++k) {
        cos_t[k] = keel::cos(theta_deg[k] * kDeg2Rad);
        sin_t[k] = keel::sin(theta_deg[k] * kDeg2Rad);
    }

    const u8* bw_col_major = bw.data();
    res.accumulator.assign(nrho * ntheta, 0.0);
    for (usize c = 0; c < width; ++c) {
        for (usize r = 0; r < height; ++r) {
            if (!bw_col_major[c * height + r]) {
                continue;
            }
            const f64 x = as<f64>(c);
            const f64 y = as<f64>(r);
            for (usize tk = 0; tk < ntheta; ++tk) {
                const f64 rho_val = x * cos_t[tk] + y * sin_t[tk];
                const i64 bin = round_i64(rho_val / rho_res) + as<i64>(q);
                if (bin < 0 || as<usize>(bin) >= nrho) {
                    continue;
                }
                res.accumulator[tk * nrho + as<usize>(bin)] += 1.0;
            }
        }
    }
    return res;
}

Result<Array<BoundaryPoint>> houghpeaks_2d(MatRef<f64> h_acc, usize num_peaks, f64 threshold,
                                           usize nhood_rho, usize nhood_theta,
                                           ArrayRef<f64> theta_deg, Allocator* alloc) {
    const usize nrho = h_acc.rows();
    const usize ntheta = h_acc.cols();
    const usize total = nrho * ntheta;
    if (h_acc.empty()) {
        return ErrorCode::InvalidArgument;
    }
    Array<BoundaryPoint> out_peaks(alloc);
    if (num_peaks == 0) {
        return out_peaks;
    }
    auto next_odd = [](usize v) noexcept -> usize {
        if (v < 1) v = 1;
        if ((v % 2) == 0) v += 1;
        return v;
    };
    if (nhood_rho == 0) nhood_rho = next_odd((nrho + 49) / 50);
    if (nhood_theta == 0) nhood_theta = next_odd((ntheta + 49) / 50);
    if ((nhood_rho % 2) == 0) ++nhood_rho;
    if ((nhood_theta % 2) == 0) ++nhood_theta;

    const f64* h_col_major = h_acc.data();
    f64 mx_h = -Limits<f64>::infinity();
    for (usize i = 0; i < total; ++i) {
        if (is_finite(h_col_major[i]) && h_col_major[i] > mx_h) {
            mx_h = h_col_major[i];
        }
    }
    if (!is_finite(mx_h)) {
        return out_peaks;
    }
    if (is_nan(threshold) || threshold < 0.0) {
        threshold = 0.5 * mx_h;
    }

    bool is_antisym = false;
    if (theta_deg.size() >= 2) {
        f64 min_t = theta_deg[0];
        f64 max_t = theta_deg[0];
        for (usize i = 1; i < theta_deg.size(); ++i) {
            if (theta_deg[i] < min_t) min_t = theta_deg[i];
            if (theta_deg[i] > max_t) max_t = theta_deg[i];
        }
        const f64 t_res = keel::abs(max_t - min_t) / as<f64>(theta_deg.size() - 1);
        is_antisym = keel::abs(min_t + t_res * as<f64>(nhood_theta)) <= max_t;
    } else if (theta_deg.size() == 0) {
        is_antisym = keel::abs(-90.0 + as<f64>(nhood_theta)) <= 89.0;
    }

    ArenaTemp scratch = keel::get_scratch(alloc);
    Array<f64> hwork(scratch.allocator());
    hwork.resize(total);
    copy_n(h_col_major, total, hwork.data());

    const i64 half_r = as<i64>(nhood_rho / 2);
    const i64 half_t = as<i64>(nhood_theta / 2);
    out_peaks.reserve(num_peaks);

    while (out_peaks.size() < num_peaks) {
        usize max_idx = 0;
        f64 max_v = -Limits<f64>::infinity();
        for (usize i = 0; i < total; ++i) {
            if (is_finite(hwork[i]) && hwork[i] > max_v) {
                max_v = hwork[i];
                max_idx = i;
            }
        }
        if (!(max_v >= threshold)) {
            break;
        }
        const usize p = max_idx % nrho;
        const usize q = max_idx / nrho;
        out_peaks.push_back(BoundaryPoint{as<i64>(p), as<i64>(q)});

        const i64 p1 = as<i64>(p) - half_r;
        const i64 p2 = as<i64>(p) + half_r;
        const i64 q1 = as<i64>(q) - half_t;
        const i64 q2 = as<i64>(q) + half_t;
        for (i64 qq = q1; qq <= q2; ++qq) {
            for (i64 pp = p1; pp <= p2; ++pp) {
                if (pp < 0 || pp >= as<i64>(nrho)) {
                    continue;
                }
                i64 q_wrap = qq;
                i64 p_wrap = pp;
                if (q_wrap < 0 || q_wrap >= as<i64>(ntheta)) {
                    if (is_antisym) {
                        if (q_wrap < 0) {
                            q_wrap += as<i64>(ntheta);
                        } else {
                            q_wrap -= as<i64>(ntheta);
                        }
                        p_wrap = as<i64>(nrho) - 1 - pp;
                        if (p_wrap < 0 || p_wrap >= as<i64>(nrho) || q_wrap < 0 ||
                            q_wrap >= as<i64>(ntheta)) {
                            continue;
                        }
                    } else {
                        continue;
                    }
                }
                hwork[as<usize>(q_wrap) * nrho + as<usize>(p_wrap)] = 0.0;
            }
        }
    }
    return out_peaks;
}

Result<Array<HoughLine>> houghlines_2d(MatRef<u8> bw, ArrayRef<f64> theta_deg, ArrayRef<f64> rho,
                                       ArrayRef<BoundaryPoint> peaks_0based, f64 fill_gap,
                                       f64 min_length, Allocator* alloc) {
    const usize height = bw.rows();
    const usize width = bw.cols();
    if (bw.empty() || rho.size() < 2 || theta_deg.size() == 0 || !(fill_gap > 0.0) ||
        !is_finite(fill_gap) || !(min_length > 0.0) || !is_finite(min_length)) {
        return ErrorCode::InvalidArgument;
    }
    const f64 rho_first = rho[0];
    const f64 rho_last = rho[rho.size() - 1];
    if (!is_finite(rho_first) || !is_finite(rho_last) || rho_last == rho_first) {
        return ErrorCode::InvalidArgument;
    }

    Array<HoughLine> out_lines(alloc);
    const u8* bw_col_major = bw.data();

    ArenaTemp scratch = keel::get_scratch(alloc);
    Allocator* a = scratch.allocator();
    Array<f64> px(a);
    Array<f64> py(a);
    px.reserve(height * width / 16 + 4);
    py.reserve(height * width / 16 + 4);
    for (usize c = 0; c < width; ++c) {
        for (usize r = 0; r < height; ++r) {
            if (bw_col_major[c * height + r]) {
                px.push_back(as<f64>(c));
                py.push_back(as<f64>(r));
            }
        }
    }
    const usize np = px.size();
    if (np == 0) {
        return out_lines;
    }

    constexpr f64 kDeg2Rad = kPi / 180.0;
    const f64 slope = as<f64>(rho.size() - 1) / (rho_last - rho_first);
    const f64 fillgap_sq = fill_gap * fill_gap;
    const f64 minlen_sq = min_length * min_length;

    Array<usize> idx(a);
    Array<usize> rseg(a);
    Array<usize> cseg(a);
    Array<usize> order(a);
    Array<i64> xs(a);
    Array<i64> ys(a);
    Array<usize> splits(a);

    for (usize k = 0; k < peaks_0based.size(); ++k) {
        const i64 rbin = peaks_0based[k].row;
        const i64 cbin = peaks_0based[k].col;
        if (cbin < 0 || cbin >= as<i64>(theta_deg.size()) || rbin < 0 ||
            rbin >= as<i64>(rho.size())) {
            continue;
        }
        const f64 theta_c = theta_deg[as<usize>(cbin)] * kDeg2Rad;
        const f64 cos_t = keel::cos(theta_c);
        const f64 sin_t = keel::sin(theta_c);

        idx.clear();
        for (usize i = 0; i < np; ++i) {
            const f64 rho_xy = px[i] * cos_t + py[i] * sin_t;
            const i64 bin = round_i64(slope * (rho_xy - rho_first));
            if (bin == rbin) {
                idx.push_back(i);
            }
        }
        if (idx.empty()) {
            continue;
        }

        rseg.clear();
        cseg.clear();
        for (usize i = 0; i < idx.size(); ++i) {
            rseg.push_back(as<usize>(py[idx[i]]));
            cseg.push_back(as<usize>(px[idx[i]]));
        }
        usize rmin = rseg[0];
        usize rmax = rseg[0];
        usize cmin = cseg[0];
        usize cmax = cseg[0];
        for (usize i = 1; i < rseg.size(); ++i) {
            if (rseg[i] < rmin) rmin = rseg[i];
            if (rseg[i] > rmax) rmax = rseg[i];
            if (cseg[i] < cmin) cmin = cseg[i];
            if (cseg[i] > cmax) cmax = cseg[i];
        }
        const usize r_range = rmax - rmin;
        const usize c_range = cmax - cmin;
        order.clear();
        for (usize i = 0; i < rseg.size(); ++i) {
            order.push_back(i);
        }
        if (r_range > c_range) {
            sort(order.begin(), order.end(), [&](usize x, usize y) noexcept {
                if (rseg[x] != rseg[y]) return rseg[x] < rseg[y];
                return cseg[x] < cseg[y];
            });
        } else {
            sort(order.begin(), order.end(), [&](usize x, usize y) noexcept {
                if (cseg[x] != cseg[y]) return cseg[x] < cseg[y];
                return rseg[x] < rseg[y];
            });
        }

        xs.clear();
        ys.clear();
        for (usize i = 0; i < order.size(); ++i) {
            xs.push_back(as<i64>(cseg[order[i]]));
            ys.push_back(as<i64>(rseg[order[i]]));
        }

        splits.clear();
        splits.push_back(0);
        for (usize i = 0; i + 1 < xs.size(); ++i) {
            const f64 dx = as<f64>(xs[i + 1] - xs[i]);
            const f64 dy = as<f64>(ys[i + 1] - ys[i]);
            if (dx * dx + dy * dy > fillgap_sq) {
                splits.push_back(i + 1);
            }
        }
        splits.push_back(xs.size());

        for (usize p = 0; p + 1 < splits.size(); ++p) {
            const usize lo = splits[p];
            const usize hi = splits[p + 1];
            if (hi <= lo) {
                continue;
            }
            const f64 p1x = as<f64>(xs[lo]);
            const f64 p1y = as<f64>(ys[lo]);
            const f64 p2x = as<f64>(xs[hi - 1]);
            const f64 p2y = as<f64>(ys[hi - 1]);
            const f64 d2 = (p2x - p1x) * (p2x - p1x) + (p2y - p1y) * (p2y - p1y);
            if (d2 >= minlen_sq) {
                out_lines.push_back(
                    HoughLine{p1x, p1y, p2x, p2y, theta_deg[as<usize>(cbin)], rho[as<usize>(rbin)]});
            }
        }
    }
    return out_lines;
}

Result<Array<CircleDetection>> imfindcircles_2d(MatRef<f64> gray, f64 rmin, f64 rmax,
                                                const FindCirclesOptions& opts, Allocator* alloc) {
    const usize height = gray.rows();
    const usize width = gray.cols();
    const usize total = height * width;
    if (height <= 1 || width <= 1 || !is_finite(rmin) || !is_finite(rmax) || !(rmin > 0.0) ||
        !(rmax >= rmin) || !is_finite(opts.sensitivity) || opts.sensitivity < 0.0 ||
        opts.sensitivity > 1.0 || is_nan(opts.edge_threshold) || opts.edge_threshold > 1.0) {
        return ErrorCode::InvalidArgument;
    }
    Array<CircleDetection> out_circles(alloc);
    const f64* gray_col_major = gray.data();

    // Flat image check.
    bool is_flat = true;
    for (usize i = 1; i < total; ++i) {
        if (gray_col_major[i] != gray_col_major[0]) {
            is_flat = false;
            break;
        }
    }
    if (is_flat) {
        return out_circles;
    }

    ArenaTemp scratch = keel::get_scratch(alloc);
    Allocator* a = scratch.allocator();

    // Sobel gradient (convolved with replicate padding, matching chaccum).
    static constexpr f64 kHx[9] = {-1, -2, -1, 0, 0, 0, 1, 2, 1};
    static constexpr f64 kHy[9] = {-1, 0, 1, -2, 0, 2, -1, 0, 1};
    Array<f64> gx(a);
    gx.resize(total);
    Array<f64> gy(a);
    gy.resize(total);
    const ImfilterOptions conv_opts{.boundary = PadMode::Replicate, .flip_kernel = true};
    KEEL_TRY(imfilter_2d(gray, MatRef<f64>(ArrayRef<f64>(kHx, 9), 3u, 3u), conv_opts,
                         MutMatRef<f64>(gx.as_mut_ref(), height, width)));
    KEEL_TRY(imfilter_2d(gray, MatRef<f64>(ArrayRef<f64>(kHy, 9), 3u, 3u), conv_opts,
                         MutMatRef<f64>(gy.as_mut_ref(), height, width)));

    Array<f64> grad_mag(a);
    grad_mag.resize(total);
    f64 gmax = 0.0;
    for (usize i = 0; i < total; ++i) {
        const f64 gm = opts.use_single_grad ? as<f64>(hypot(as<f32>(gx[i]), as<f32>(gy[i])))
                                            : keel::hypot(gx[i], gy[i]);
        grad_mag[i] = gm;
        if (gm > gmax) {
            gmax = gm;
        }
    }
    if (!(gmax > 0.0)) {
        return out_circles;
    }

    f64 eth = opts.edge_threshold;
    if (eth < 0.0) {
        Array<f64> gnorm(a);
        gnorm.resize(total);
        if (opts.use_single_grad) {
            const f32 gmax_f = as<f32>(gmax);
            for (usize i = 0; i < total; ++i) {
                gnorm[i] = as<f64>(as<f32>(grad_mag[i]) / gmax_f);
            }
        } else {
            for (usize i = 0; i < total; ++i) {
                gnorm[i] = grad_mag[i] / gmax;
            }
        }
        StaticArray<f64, 256> counts{};
        KEEL_TRY(histogram(gnorm.as_ref(), 0.0, 1.0, counts.as_mut_ref()));
        KEEL_TRY_ASSIGN(const OtsuResult otsu, otsu_threshold(counts.as_ref(), a));
        eth = otsu.threshold;
    }

    const f64 t = opts.use_single_grad ? as<f64>(as<f32>(gmax) * as<f32>(eth)) : (gmax * eth);

    struct EdgePix {
        f64 ex;
        f64 ey;
        f64 ux;
        f64 uy;
    };
    Array<EdgePix> edges(a);
    edges.reserve(total / 8 + 4);
    for (usize c = 0; c < width; ++c) {
        for (usize r = 0; r < height; ++r) {
            const usize idx = c * height + r;
            if (is_finite(grad_mag[idx]) && grad_mag[idx] > t) {
                const f64 ux = opts.use_single_grad
                                   ? as<f64>(as<f32>(gx[idx]) / as<f32>(grad_mag[idx]))
                                   : (gx[idx] / grad_mag[idx]);
                const f64 uy = opts.use_single_grad
                                   ? as<f64>(as<f32>(gy[idx]) / as<f32>(grad_mag[idx]))
                                   : (gy[idx] / grad_mag[idx]);
                if (is_finite(ux) && is_finite(uy)) {
                    edges.push_back(EdgePix{as<f64>(c + 1), as<f64>(r + 1), ux, uy});
                }
            }
        }
    }
    if (edges.empty()) {
        return out_circles;
    }

    Array<f64> rad_vec(a);
    if (rmin < rmax) {
        for (f64 r = rmin; r <= rmax + 1e-9; r += 0.5) {
            rad_vec.push_back(r);
        }
    } else {
        rad_vec.push_back(rmin);
    }
    const usize nr = rad_vec.size();
    const f64 pol_sign = (opts.polarity == CirclePolarity::Bright) ? 1.0 : -1.0;

    Array<f64> rr_signed(a);
    rr_signed.resize(nr);
    Array<f64> w0_re(a);
    w0_re.resize(nr);
    Array<f64> w0_im(a);
    w0_im.assign(nr, 0.0);
    const f64 ln_r1 = keel::log(rad_vec.front());
    const f64 ln_rend = keel::log(rad_vec.back());
    for (usize k = 0; k < nr; ++k) {
        rr_signed[k] = pol_sign * rad_vec[k];
        const f64 inv_circ = 1.0 / (2.0 * kPi * rad_vec[k]);
        if (opts.method == CircleMethod::PhaseCode && nr > 1) {
            const f64 phi = ((keel::log(rad_vec[k]) - ln_r1) / (ln_rend - ln_r1) * 2.0 * kPi) - kPi;
            w0_re[k] = keel::cos(phi) * inv_circ;
            w0_im[k] = keel::sin(phi) * inv_circ;
        } else {
            w0_re[k] = inv_circ;
            w0_im[k] = 0.0;
        }
    }

    Array<f64> accum_re(a);
    accum_re.assign(total, 0.0);
    Array<f64> accum_im(a);
    accum_im.assign(total, 0.0);
    const i64 ml = as<i64>(height);
    const i64 nl = as<i64>(width);
    for (usize ei = 0; ei < edges.size(); ++ei) {
        const EdgePix& ep = edges[ei];
        for (usize k = 0; k < nr; ++k) {
            const i64 xc = round_i64(ep.ex + (-rr_signed[k]) * ep.ux);
            const i64 yc = round_i64(ep.ey + (-rr_signed[k]) * ep.uy);
            if (xc >= 1 && xc <= nl && yc >= 1 && yc <= ml) {
                const usize aidx = as<usize>(xc - 1) * height + as<usize>(yc - 1);
                accum_re[aidx] += w0_re[k];
                accum_im[aidx] += w0_im[k];
            }
        }
    }

    Array<f64> accum_abs(a);
    accum_abs.resize(total);
    bool any_nz = false;
    for (usize i = 0; i < total; ++i) {
        accum_abs[i] = keel::hypot(accum_re[i], accum_im[i]);
        if (accum_abs[i] != 0.0) {
            any_nz = true;
        }
    }
    if (!any_nz) {
        return out_circles;
    }
    bool accum_flat = true;
    for (usize i = 1; i < total; ++i) {
        if (accum_abs[i] != accum_abs[0]) {
            accum_flat = false;
            break;
        }
    }
    if (accum_flat) {
        return out_circles;
    }

    Array<f64> hd_in(a);
    hd_in.resize(total);
    if (min(height, width) > 5) {
        StaticArray<f64, 25> win{};
        for (usize c = 0; c < width; ++c) {
            for (usize r = 0; r < height; ++r) {
                usize k = 0;
                for (i32 dc = -2; dc <= 2; ++dc) {
                    const i64 nc = as<i64>(c) + dc;
                    for (i32 dr = -2; dr <= 2; ++dr) {
                        const i64 nr_ = as<i64>(r) + dr;
                        if (nr_ < 0 || nr_ >= ml || nc < 0 || nc >= nl) {
                            win[k++] = 0.0;
                        } else {
                            win[k++] = accum_abs[as<usize>(nc) * height + as<usize>(nr_)];
                        }
                    }
                }
                nth_element(win.begin(), win.begin() + 12, win.end());
                hd_in[c * height + r] = win[12];
            }
        }
    } else {
        copy_n(accum_abs.data(), total, hd_in.data());
    }

    const f64 accum_thresh = 1.0 - opts.sensitivity;
    const f64 eps_t = (accum_thresh > 0.0)
                          ? (keel::nextafter(accum_thresh, Limits<f64>::infinity()) - accum_thresh)
                          : 0.0;
    const f64 supp_thresh = max(accum_thresh - eps_t, 0.0);
    Array<f64> hd(a);
    hd.resize(total);
    KEEL_TRY(imhmax_2d(MatRef<f64>(hd_in.as_ref(), height, width), supp_thresh, 8,
                       MutMatRef<f64>(hd.as_mut_ref(), height, width), a));

    static constexpr i32 kDr8[8] = {-1, 0, 1, -1, 1, -1, 0, 1};
    static constexpr i32 kDc8[8] = {-1, -1, -1, 0, 0, 1, 1, 1};
    Array<u8> visited(a);
    visited.assign(total, u8{0});
    Array<usize> comp(a);
    Array<usize> q(a);
    comp.reserve(32);
    q.reserve(32);

    struct Cand {
        f64 xc;
        f64 yc;
        f64 metric;
    };
    Array<Cand> cands(a);
    for (usize i = 0; i < total; ++i) {
        if (visited[i]) {
            continue;
        }
        visited[i] = 1;
        comp.clear();
        q.clear();
        comp.push_back(i);
        q.push_back(i);
        const f64 v0 = hd[i];
        bool has_higher = false;
        usize head = 0;
        while (head < q.size()) {
            const usize curr = q[head++];
            const i64 r = as<i64>(curr % height);
            const i64 c = as<i64>(curr / height);
            for (i32 k = 0; k < 8; ++k) {
                const i64 nr_ = r + kDr8[k];
                const i64 nc = c + kDc8[k];
                if (nr_ < 0 || nr_ >= ml || nc < 0 || nc >= nl) {
                    continue;
                }
                const usize nb = as<usize>(nc) * height + as<usize>(nr_);
                if (hd[nb] > v0) {
                    has_higher = true;
                } else if (hd[nb] == v0 && !visited[nb]) {
                    visited[nb] = 1;
                    comp.push_back(nb);
                    q.push_back(nb);
                }
            }
        }
        if (!has_higher) {
            f64 wsum = 0.0;
            f64 xsum = 0.0;
            f64 ysum = 0.0;
            for (usize j = 0; j < comp.size(); ++j) {
                const usize idx = comp[j];
                const f64 w = accum_abs[idx];
                const f64 r1 = as<f64>(idx % height) + 1.0;
                const f64 c1 = as<f64>(idx / height) + 1.0;
                wsum += w;
                xsum += c1 * w;
                ysum += r1 * w;
            }
            if (wsum > 0.0) {
                const f64 xc = xsum / wsum;
                const f64 yc = ysum / wsum;
                const i64 r_idx = clamp<i64>(round_i64(yc) - 1, 0, ml - 1);
                const i64 c_idx = clamp<i64>(round_i64(xc) - 1, 0, nl - 1);
                const f64 met = hd[as<usize>(c_idx) * height + as<usize>(r_idx)];
                if (met >= accum_thresh) {
                    cands.push_back(Cand{xc, yc, met});
                }
            }
        }
    }
    if (cands.empty()) {
        return out_circles;
    }

    stable_sort(cands.begin(), cands.end(),
                [](const Cand& x, const Cand& y) noexcept { return x.metric > y.metric; });

    out_circles.reserve(cands.size());
    for (usize k = 0; k < cands.size(); ++k) {
        f64 rad = rmin;
        if (rmin == rmax) {
            rad = rmin;
        } else if (opts.method == CircleMethod::PhaseCode) {
            const i64 r_idx = clamp<i64>(round_i64(cands[k].yc) - 1, 0, ml - 1);
            const i64 c_idx = clamp<i64>(round_i64(cands[k].xc) - 1, 0, nl - 1);
            const usize aidx = as<usize>(c_idx) * height + as<usize>(r_idx);
            const f64 cen_phase = keel::atan2(accum_im[aidx], accum_re[aidx]);
            rad = keel::exp(((cen_phase + kPi) / (2.0 * kPi) * (ln_rend - ln_r1)) + ln_r1);
        } else {
            const i64 left = max<i64>(as<i64>(keel::floor(cands[k].xc - rmax)), 1);
            const i64 right = min<i64>(as<i64>(keel::ceil(cands[k].xc + rmax)), nl);
            const i64 top = max<i64>(as<i64>(keel::floor(cands[k].yc - rmax)), 1);
            const i64 bottom = min<i64>(as<i64>(keel::ceil(cands[k].yc + rmax)), ml);
            const i64 r1_int = round_i64(rmin);
            const i64 r2_int = round_i64(rmax);
            const usize nbins = as<usize>(r2_int - r1_int + 1);
            Array<f64> hbin(a);
            hbin.assign(nbins, 0.0);
            for (i64 cc = left; cc <= right; ++cc) {
                for (i64 rr = top; rr <= bottom; ++rr) {
                    const i64 rbin = round_i64(
                        keel::hypot(as<f64>(cc) - cands[k].xc, as<f64>(rr) - cands[k].yc));
                    if (rbin >= r1_int && rbin <= r2_int) {
                        hbin[as<usize>(rbin - r1_int)] +=
                            grad_mag[as<usize>(cc - 1) * height + as<usize>(rr - 1)];
                    }
                }
            }
            f64 best_h = -1.0;
            i64 best_r = r1_int;
            for (usize b = 0; b < nbins; ++b) {
                const f64 rcur = as<f64>(r1_int + as<i64>(b));
                if (!(rcur > 0.0)) {
                    continue;
                }
                const f64 hnorm = hbin[b] / (2.0 * kPi * rcur);
                if (hnorm > best_h) {
                    best_h = hnorm;
                    best_r = r1_int + as<i64>(b);
                }
            }
            rad = as<f64>(best_r);
        }
        // Output 0-based (col, row) coordinates.
        out_circles.push_back(
            CircleDetection{cands[k].xc - 1.0, cands[k].yc - 1.0, rad, cands[k].metric});
    }
    return out_circles;
}

} // namespace stem::image
