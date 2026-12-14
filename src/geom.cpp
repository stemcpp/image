#include "stem/image.h"

#include "keel/arena.h"
#include "keel/math.h"

using namespace keel;

namespace stem::image {

namespace {

using KernelFn = f64 (*)(f64) noexcept;

inline f64 k_box(f64 x) noexcept {
    return (x >= -0.5 && x < 0.5) ? 1.0 : 0.0;
}

inline f64 k_triangle(f64 x) noexcept {
    const f64 ax = keel::abs(x);
    return (ax < 1.0) ? (1.0 - ax) : 0.0;
}

inline f64 k_cubic(f64 x) noexcept {
    const f64 a = keel::abs(x);
    if (a < 1.0) return (1.5 * a - 2.5) * a * a + 1.0;
    if (a < 2.0) return ((-0.5 * a + 2.5) * a - 4.0) * a + 2.0;
    return 0.0;
}

inline f64 sinc_pi(f64 x) noexcept {
    if (keel::abs(x) < 1e-12) return 1.0;
    const f64 px = kPi * x;
    return keel::sin(px) / px;
}

inline f64 k_lanczos2(f64 x) noexcept {
    return (keel::abs(x) < 2.0) ? (sinc_pi(x) * sinc_pi(x / 2.0)) : 0.0;
}

inline f64 k_lanczos3(f64 x) noexcept {
    return (keel::abs(x) < 3.0) ? (sinc_pi(x) * sinc_pi(x / 3.0)) : 0.0;
}

inline void resolve_kernel(ResizeKernel k, KernelFn& fn, f64& width) noexcept {
    switch (k) {
        case ResizeKernel::Box:
            fn = k_box;
            width = 1.0;
            return;
        case ResizeKernel::Triangle:
            fn = k_triangle;
            width = 2.0;
            return;
        case ResizeKernel::Cubic:
            fn = k_cubic;
            width = 4.0;
            return;
        case ResizeKernel::Lanczos2:
            fn = k_lanczos2;
            width = 4.0;
            return;
        case ResizeKernel::Lanczos3:
            fn = k_lanczos3;
            width = 6.0;
            return;
        default:
            fn = nullptr;
            width = 0.0;
            return;
    }
}

inline i32 mirror_idx(i32 i, i32 n) noexcept {
    if (n <= 1) return 0;
    const i32 cycle = 2 * n;
    i32 m = ((i % cycle) + cycle) % cycle;
    if (m >= n) m = cycle - 1 - m;
    return m;
}

inline i32 sym_idx(i32 i, i32 n) noexcept {
    return mirror_idx(i, n);
}

struct ContribTable {
    usize taps = 0;
    Array<i32> first_idx;
    Array<f64> weights; // row-major out_len x taps

    explicit ContribTable(Allocator* alloc) : first_idx(alloc), weights(alloc) {}
};

ContribTable build_contrib_table(usize out_len, f64 scale, KernelFn fn, f64 kw, bool aa,
                                 Allocator* alloc) {
    f64 scl = 1.0;
    if (aa && scale < 1.0) {
        scl = scale;
        kw = kw / scale;
    }
    const usize p = as<usize>(keel::ceil(kw)) + 2;
    ContribTable tbl(alloc);
    tbl.taps = p;
    tbl.first_idx.resize(out_len, i32{0});
    tbl.weights.resize(out_len * p, 0.0);

    for (usize o = 0; o < out_len; ++o) {
        const f64 u = (as<f64>(o) + 1.0) / scale + 0.5 * (1.0 - 1.0 / scale);
        const i32 left = as<i32>(keel::floor(u - kw / 2.0));
        tbl.first_idx[o] = left - 1;
        f64 sum = 0.0;
        f64* wrow = tbl.weights.data() + o * p;
        for (usize j = 0; j < p; ++j) {
            const f64 w = scl * fn(scl * (u - as<f64>(left + as<i32>(j))));
            wrow[j] = w;
            sum += w;
        }
        if (sum != 0.0) {
            for (usize j = 0; j < p; ++j) wrow[j] /= sum;
        }
    }
    return tbl;
}

inline f64 sample_zero_oob(ArrayRef<f64> img, usize h, usize w, usize plane_off, i32 y,
                           i32 x) noexcept {
    if (y < 0 || x < 0 || y >= as<i32>(h) || x >= as<i32>(w)) return 0.0;
    return img[plane_off + as<usize>(x) * h + as<usize>(y)];
}

inline f64 sample_bilinear(ArrayRef<f64> img, usize h, usize w, usize plane_off, f64 y,
                           f64 x) noexcept {
    const i32 y0 = as<i32>(keel::floor(y));
    const i32 x0 = as<i32>(keel::floor(x));
    const f64 dy = y - as<f64>(y0);
    const f64 dx = x - as<f64>(x0);
    const f64 v00 = sample_zero_oob(img, h, w, plane_off, y0, x0);
    const f64 v01 = sample_zero_oob(img, h, w, plane_off, y0, x0 + 1);
    const f64 v10 = sample_zero_oob(img, h, w, plane_off, y0 + 1, x0);
    const f64 v11 = sample_zero_oob(img, h, w, plane_off, y0 + 1, x0 + 1);
    return v00 * (1.0 - dy) * (1.0 - dx) + v01 * (1.0 - dy) * dx +
           v10 * dy * (1.0 - dx) + v11 * dy * dx;
}

// IEEE-754 round-half-to-even (matches std::nearbyint under default rounding).
inline i32 round_half_to_even_i32(f64 x) noexcept {
    const f64 f = keel::floor(x);
    const f64 frac = x - f;
    if (frac < 0.5) return as<i32>(f);
    if (frac > 0.5) return as<i32>(f + 1.0);
    const i32 fi = as<i32>(f);
    return ((fi & 1) == 0) ? fi : (fi + 1);
}

inline f64 maybe_quantize(f64 v, bool quantize, f64 qmin, f64 qmax) noexcept {
    if (!quantize) return v;
    if (!is_finite(v)) return 0.0;
    const f64 r = keel::round(v);
    if (r < qmin) return qmin;
    if (r > qmax) return qmax;
    return r;
}

inline f64 sample_2d_fill(ArrayRef<f64> img, usize h, usize w, usize plane_off, i32 y, i32 x,
                          f64 fill_val) noexcept {
    if (y < 0 || x < 0 || y >= as<i32>(h) || x >= as<i32>(w)) return fill_val;
    return img[plane_off + as<usize>(x) * h + as<usize>(y)];
}

inline f64 sample_3d_fill(VolRef<f64> in, i32 r, i32 c, i32 d, f64 fill_val) noexcept {
    if (r < 0 || c < 0 || d < 0 || r >= as<i32>(in.extent(0)) || c >= as<i32>(in.extent(1)) ||
        d >= as<i32>(in.extent(2))) {
        return fill_val;
    }
    return in(as<usize>(r), as<usize>(c), as<usize>(d));
}

inline f64 translate_sample_2d(ArrayRef<f64> img, usize h, usize w, usize plane_off, f64 ys, f64 xs,
                               RotateInterp interp, f64 fill_val) noexcept {
    if (interp == RotateInterp::Nearest) {
        const i32 yi = as<i32>(keel::floor(ys + 0.5));
        const i32 xi = as<i32>(keel::floor(xs + 0.5));
        return sample_2d_fill(img, h, w, plane_off, yi, xi, fill_val);
    }
    if (interp == RotateInterp::Bilinear) {
        if (ys < -1.0 || ys > as<f64>(h) || xs < -1.0 || xs > as<f64>(w)) {
            return fill_val;
        }
        const i32 y0 = as<i32>(keel::floor(ys));
        const i32 x0 = as<i32>(keel::floor(xs));
        const f64 dy = ys - as<f64>(y0);
        const f64 dx = xs - as<f64>(x0);
        const f64 v00 = sample_2d_fill(img, h, w, plane_off, y0, x0, fill_val);
        const f64 v01 = sample_2d_fill(img, h, w, plane_off, y0, x0 + 1, fill_val);
        const f64 v10 = sample_2d_fill(img, h, w, plane_off, y0 + 1, x0, fill_val);
        const f64 v11 = sample_2d_fill(img, h, w, plane_off, y0 + 1, x0 + 1, fill_val);
        return (v00 * (1.0 - dy) + v10 * dy) * (1.0 - dx) +
               (v01 * (1.0 - dy) + v11 * dy) * dx;
    }
    if (ys < -2.0 || ys > as<f64>(h) + 1.0 || xs < -2.0 || xs > as<f64>(w) + 1.0) {
        return fill_val;
    }
    const i32 y0 = as<i32>(keel::floor(ys));
    const i32 x0 = as<i32>(keel::floor(xs));
    const f64 fy = ys - as<f64>(y0);
    const f64 fx = xs - as<f64>(x0);
    f64 wy[4], wx[4];
    for (i32 k = -1; k <= 2; ++k) {
        wy[k + 1] = k_cubic(as<f64>(k) - fy);
        wx[k + 1] = k_cubic(as<f64>(k) - fx);
    }
    f64 sum = 0.0;
    for (i32 kx = -1; kx <= 2; ++kx) {
        f64 col = 0.0;
        for (i32 ky = -1; ky <= 2; ++ky) {
            col += wy[ky + 1] * sample_2d_fill(img, h, w, plane_off, y0 + ky, x0 + kx, fill_val);
        }
        sum += wx[kx + 1] * col;
    }
    return sum;
}

inline f64 translate_sample_3d(VolRef<f64> in, f64 sr, f64 sc, f64 sd, RotateInterp interp,
                               f64 fill_val) noexcept {
    if (interp == RotateInterp::Nearest) {
        return sample_3d_fill(in, as<i32>(keel::floor(sr + 0.5)), as<i32>(keel::floor(sc + 0.5)),
                              as<i32>(keel::floor(sd + 0.5)), fill_val);
    }
    const f64 h = as<f64>(in.extent(0));
    const f64 w = as<f64>(in.extent(1));
    const f64 d = as<f64>(in.extent(2));
    if (interp == RotateInterp::Bilinear) {
        if (sr < -1.0 || sr > h || sc < -1.0 || sc > w || sd < -1.0 || sd > d) {
            return fill_val;
        }
        const i32 r0 = as<i32>(keel::floor(sr));
        const i32 c0 = as<i32>(keel::floor(sc));
        const i32 d0 = as<i32>(keel::floor(sd));
        const f64 fr = sr - as<f64>(r0);
        const f64 fc = sc - as<f64>(c0);
        const f64 fd = sd - as<f64>(d0);
        const f64 c00 = (1.0 - fr) * sample_3d_fill(in, r0, c0, d0, fill_val) +
                        fr * sample_3d_fill(in, r0 + 1, c0, d0, fill_val);
        const f64 c10 = (1.0 - fr) * sample_3d_fill(in, r0, c0 + 1, d0, fill_val) +
                        fr * sample_3d_fill(in, r0 + 1, c0 + 1, d0, fill_val);
        const f64 c01 = (1.0 - fr) * sample_3d_fill(in, r0, c0, d0 + 1, fill_val) +
                        fr * sample_3d_fill(in, r0 + 1, c0, d0 + 1, fill_val);
        const f64 c11 = (1.0 - fr) * sample_3d_fill(in, r0, c0 + 1, d0 + 1, fill_val) +
                        fr * sample_3d_fill(in, r0 + 1, c0 + 1, d0 + 1, fill_val);
        const f64 c0v = (1.0 - fc) * c00 + fc * c10;
        const f64 c1v = (1.0 - fc) * c01 + fc * c11;
        return (1.0 - fd) * c0v + fd * c1v;
    }
    if (sr < -2.0 || sr > h + 1.0 || sc < -2.0 || sc > w + 1.0 || sd < -2.0 || sd > d + 1.0) {
        return fill_val;
    }
    const i32 r0 = as<i32>(keel::floor(sr));
    const i32 c0 = as<i32>(keel::floor(sc));
    const i32 d0 = as<i32>(keel::floor(sd));
    const f64 fr = sr - as<f64>(r0);
    const f64 fc = sc - as<f64>(c0);
    const f64 fd = sd - as<f64>(d0);
    f64 wr[4], wc[4], wd[4];
    for (i32 k = -1; k <= 2; ++k) {
        wr[k + 1] = k_cubic(as<f64>(k) - fr);
        wc[k + 1] = k_cubic(as<f64>(k) - fc);
        wd[k + 1] = k_cubic(as<f64>(k) - fd);
    }
    f64 sum = 0.0;
    for (i32 kd = -1; kd <= 2; ++kd) {
        f64 plane = 0.0;
        for (i32 kc = -1; kc <= 2; ++kc) {
            f64 col = 0.0;
            for (i32 kr = -1; kr <= 2; ++kr) {
                col += wr[kr + 1] * sample_3d_fill(in, r0 + kr, c0 + kc, d0 + kd, fill_val);
            }
            plane += wc[kc + 1] * col;
        }
        sum += wd[kd + 1] * plane;
    }
    return sum;
}

inline f64 snap_near_int(f64 v) noexcept {
    const f64 r = keel::round(v);
    return (keel::abs(v - r) < 1e-9) ? r : v;
}

} // namespace

Error resize_2d(VolRef<f64> in, const Resize2DOptions& opts, MutVolRef<f64> out, Allocator* alloc) {
    if (in.empty() || out.empty() || in.extent(2) != out.extent(2)) {
        return Error{ErrorCode::InvalidArgument, 0};
    }
    const usize in_h = in.extent(0);
    const usize in_w = in.extent(1);
    const usize channels = in.extent(2);
    const usize out_h = out.extent(0);
    const usize out_w = out.extent(1);
    const f64 scale_y = (opts.scale_y > 0.0) ? opts.scale_y : (as<f64>(out_h) / as<f64>(in_h));
    const f64 scale_x = (opts.scale_x > 0.0) ? opts.scale_x : (as<f64>(out_w) / as<f64>(in_w));
    const ResizeKernel kernel = opts.kernel;
    const bool antialias = opts.antialias;
    if (!is_finite(scale_y) || !is_finite(scale_x) || !(scale_y > 0.0) || !(scale_x > 0.0)) {
        return Error{ErrorCode::InvalidArgument, 0};
    }

    ArenaTemp scratch = keel::get_scratch(alloc);
    Allocator* sa = scratch.allocator();

    ArrayRef<f64> in_col_major(in.data(), in.size());
    MutArrayRef<f64> out_col_major(out.data(), out.size());
    Array<f64> src_copy(sa);
    ArrayRef<f64> src = in_col_major;
    if (out_col_major.data() == in_col_major.data()) {
        src_copy.resize(in_col_major.size());
        for (usize i = 0; i < in_col_major.size(); ++i) src_copy[i] = in_col_major[i];
        src = src_copy.as_ref();
    }

    if (kernel == ResizeKernel::Nearest) {
        const f64 sx = as<f64>(in_w) / as<f64>(out_w);
        const f64 sy = as<f64>(in_h) / as<f64>(out_h);
        const i32 ih = as<i32>(in_h);
        const i32 iw = as<i32>(in_w);
        for (usize c = 0; c < channels; ++c) {
            const usize in_off = c * in_h * in_w;
            const usize out_off = c * out_h * out_w;
            for (usize yo = 0; yo < out_h; ++yo) {
                const f64 ys = (as<f64>(yo) + 0.5) * sy - 0.5;
                i32 yi = as<i32>(keel::floor(ys + 0.5));
                if (yi < 0) yi = 0;
                if (yi >= ih) yi = ih - 1;
                for (usize xo = 0; xo < out_w; ++xo) {
                    const f64 xs = (as<f64>(xo) + 0.5) * sx - 0.5;
                    i32 xi = as<i32>(keel::floor(xs + 0.5));
                    if (xi < 0) xi = 0;
                    if (xi >= iw) xi = iw - 1;
                    out_col_major[out_off + xo * out_h + yo] =
                        src[in_off + as<usize>(xi) * in_h + as<usize>(yi)];
                }
            }
        }
        return Error::ok();
    }

    KernelFn fn = nullptr;
    f64 kw = 0.0;
    resolve_kernel(kernel, fn, kw);
    const ContribTable cy = build_contrib_table(out_h, scale_y, fn, kw, antialias, sa);
    const ContribTable cx = build_contrib_table(out_w, scale_x, fn, kw, antialias, sa);

    const i32 ih = as<i32>(in_h);
    const i32 iw = as<i32>(in_w);
    if (scale_y <= scale_x) {
        Array<f64> tmp(out_h * in_w, 0.0, sa);
        for (usize c = 0; c < channels; ++c) {
            const usize in_off = c * in_h * in_w;
            const usize out_off = c * out_h * out_w;
            for (usize x = 0; x < in_w; ++x) {
                for (usize y = 0; y < out_h; ++y) {
                    const i32 first = cy.first_idx[y];
                    const f64* wrow = cy.weights.data() + y * cy.taps;
                    f64 v = 0.0;
                    for (usize j = 0; j < cy.taps; ++j) {
                        const i32 yi = mirror_idx(first + as<i32>(j), ih);
                        v += wrow[j] * src[in_off + x * in_h + as<usize>(yi)];
                    }
                    tmp[y + x * out_h] =
                        maybe_quantize(v, opts.quantize_intermediate, opts.quantize_min,
                                       opts.quantize_max);
                }
            }
            for (usize x = 0; x < out_w; ++x) {
                const i32 first = cx.first_idx[x];
                const f64* wrow = cx.weights.data() + x * cx.taps;
                for (usize y = 0; y < out_h; ++y) {
                    f64 v = 0.0;
                    for (usize j = 0; j < cx.taps; ++j) {
                        const i32 xi = mirror_idx(first + as<i32>(j), iw);
                        v += wrow[j] * tmp[y + as<usize>(xi) * out_h];
                    }
                    out_col_major[out_off + x * out_h + y] =
                        maybe_quantize(v, opts.quantize_intermediate, opts.quantize_min,
                                       opts.quantize_max);
                }
            }
        }
    } else {
        Array<f64> tmp(in_h * out_w, 0.0, sa);
        for (usize c = 0; c < channels; ++c) {
            const usize in_off = c * in_h * in_w;
            const usize out_off = c * out_h * out_w;
            for (usize x = 0; x < out_w; ++x) {
                const i32 first = cx.first_idx[x];
                const f64* wrow = cx.weights.data() + x * cx.taps;
                for (usize y = 0; y < in_h; ++y) {
                    f64 v = 0.0;
                    for (usize j = 0; j < cx.taps; ++j) {
                        const i32 xi = mirror_idx(first + as<i32>(j), iw);
                        v += wrow[j] * src[in_off + as<usize>(xi) * in_h + y];
                    }
                    tmp[y + x * in_h] =
                        maybe_quantize(v, opts.quantize_intermediate, opts.quantize_min,
                                       opts.quantize_max);
                }
            }
            for (usize x = 0; x < out_w; ++x) {
                for (usize y = 0; y < out_h; ++y) {
                    const i32 first = cy.first_idx[y];
                    const f64* wrow = cy.weights.data() + y * cy.taps;
                    f64 v = 0.0;
                    for (usize j = 0; j < cy.taps; ++j) {
                        const i32 yi = mirror_idx(first + as<i32>(j), ih);
                        v += wrow[j] * tmp[as<usize>(yi) + x * in_h];
                    }
                    out_col_major[out_off + x * out_h + y] =
                        maybe_quantize(v, opts.quantize_intermediate, opts.quantize_min,
                                       opts.quantize_max);
                }
            }
        }
    }
    return Error::ok();
}

Error resize_3d(VolRef<f64> in, const Resize3DOptions& opts, MutVolRef<f64> out, Allocator* alloc) {
    if (in.empty() || out.empty()) {
        return Error{ErrorCode::InvalidArgument, 0};
    }
    const usize in_r = in.extent(0);
    const usize in_c = in.extent(1);
    const usize in_d = in.extent(2);
    const usize out_r = out.extent(0);
    const usize out_c = out.extent(1);
    const usize out_d = out.extent(2);
    const f64 scale_y = (opts.scale_y > 0.0) ? opts.scale_y : (as<f64>(out_r) / as<f64>(in_r));
    const f64 scale_x = (opts.scale_x > 0.0) ? opts.scale_x : (as<f64>(out_c) / as<f64>(in_c));
    const f64 scale_z = (opts.scale_z > 0.0) ? opts.scale_z : (as<f64>(out_d) / as<f64>(in_d));
    const ResizeKernel kernel = opts.kernel;
    const bool antialias = opts.antialias;
    if (!is_finite(scale_y) || !is_finite(scale_x) || !is_finite(scale_z) ||
        !(scale_y > 0.0) || !(scale_x > 0.0) || !(scale_z > 0.0)) {
        return Error{ErrorCode::InvalidArgument, 0};
    }

    ArenaTemp scratch = keel::get_scratch(alloc);
    Allocator* sa = scratch.allocator();

    ArrayRef<f64> in_col_major(in.data(), in.size());
    MutArrayRef<f64> out_col_major(out.data(), out.size());
    Array<f64> src_copy(sa);
    ArrayRef<f64> src = in_col_major;
    if (out_col_major.data() == in_col_major.data()) {
        src_copy.resize(in_col_major.size());
        for (usize i = 0; i < in_col_major.size(); ++i) src_copy[i] = in_col_major[i];
        src = src_copy.as_ref();
    }

    const i32 ir = as<i32>(in_r);
    const i32 ic = as<i32>(in_c);
    const i32 id = as<i32>(in_d);

    if (kernel == ResizeKernel::Nearest) {
        auto u_coord = [](f64 o1, f64 sc) noexcept {
            return o1 / sc + 0.5 * (1.0 - 1.0 / sc);
        };
        for (usize z = 0; z < out_d; ++z) {
            const f64 uz = u_coord(as<f64>(z) + 1.0, scale_z);
            const i32 zi = mirror_idx(as<i32>(keel::floor(uz + 0.5)) - 1, id);
            for (usize x = 0; x < out_c; ++x) {
                const f64 ux = u_coord(as<f64>(x) + 1.0, scale_x);
                const i32 xi = mirror_idx(as<i32>(keel::floor(ux + 0.5)) - 1, ic);
                for (usize y = 0; y < out_r; ++y) {
                    const f64 uy = u_coord(as<f64>(y) + 1.0, scale_y);
                    const i32 yi = mirror_idx(as<i32>(keel::floor(uy + 0.5)) - 1, ir);
                    out_col_major[y + x * out_r + z * out_r * out_c] =
                        src[as<usize>(yi) + as<usize>(xi) * in_r +
                            as<usize>(zi) * in_r * in_c];
                }
            }
        }
        return Error::ok();
    }

    KernelFn fn = nullptr;
    f64 kw = 0.0;
    resolve_kernel(kernel, fn, kw);
    const ContribTable cy = build_contrib_table(out_r, scale_y, fn, kw, antialias, sa);
    const ContribTable cx = build_contrib_table(out_c, scale_x, fn, kw, antialias, sa);
    const ContribTable cz = build_contrib_table(out_d, scale_z, fn, kw, antialias, sa);

    Array<f64> tmp1(out_r * in_c * in_d, 0.0, sa);
    for (usize z = 0; z < in_d; ++z) {
        for (usize x = 0; x < in_c; ++x) {
            for (usize y = 0; y < out_r; ++y) {
                const i32 first = cy.first_idx[y];
                const f64* wrow = cy.weights.data() + y * cy.taps;
                f64 s = 0.0;
                for (usize j = 0; j < cy.taps; ++j) {
                    const i32 yi = mirror_idx(first + as<i32>(j), ir);
                    s += wrow[j] * src[as<usize>(yi) + x * in_r + z * in_r * in_c];
                }
                tmp1[y + x * out_r + z * out_r * in_c] =
                    maybe_quantize(s, opts.quantize_intermediate, opts.quantize_min,
                                   opts.quantize_max);
            }
        }
    }

    Array<f64> tmp2(out_r * out_c * in_d, 0.0, sa);
    for (usize z = 0; z < in_d; ++z) {
        for (usize x = 0; x < out_c; ++x) {
            const i32 first = cx.first_idx[x];
            const f64* wrow = cx.weights.data() + x * cx.taps;
            for (usize y = 0; y < out_r; ++y) {
                f64 s = 0.0;
                for (usize j = 0; j < cx.taps; ++j) {
                    const i32 xi = mirror_idx(first + as<i32>(j), ic);
                    s += wrow[j] * tmp1[y + as<usize>(xi) * out_r + z * out_r * in_c];
                }
                tmp2[y + x * out_r + z * out_r * out_c] =
                    maybe_quantize(s, opts.quantize_intermediate, opts.quantize_min,
                                   opts.quantize_max);
            }
        }
    }

    for (usize z = 0; z < out_d; ++z) {
        const i32 first = cz.first_idx[z];
        const f64* wrow = cz.weights.data() + z * cz.taps;
        for (usize x = 0; x < out_c; ++x) {
            for (usize y = 0; y < out_r; ++y) {
                f64 s = 0.0;
                for (usize j = 0; j < cz.taps; ++j) {
                    const i32 zi = mirror_idx(first + as<i32>(j), id);
                    s += wrow[j] * tmp2[y + x * out_r + as<usize>(zi) * out_r * out_c];
                }
                out_col_major[y + x * out_r + z * out_r * out_c] =
                    maybe_quantize(s, opts.quantize_intermediate, opts.quantize_min,
                                   opts.quantize_max);
            }
        }
    }
    return Error::ok();
}

ImageDims2D rotate_2d_dims(usize in_h, usize in_w, f64 angle_deg, bool crop) noexcept {
    if (!is_finite(angle_deg)) {
        return ImageDims2D{in_h, in_w};
    }
    f64 a = keel::fmod(angle_deg, 360.0);
    if (a < 0.0) a += 360.0;
    const i64 kk = as<i64>(keel::round(a / 90.0));
    if (keel::abs(a - as<f64>(kk) * 90.0) < 1e-9) {
        const i32 k = as<i32>(((kk % 4) + 4) % 4);
        const usize hl = (k % 2 == 0) ? in_h : in_w;
        const usize wl = (k % 2 == 0) ? in_w : in_h;
        return ImageDims2D{crop ? in_h : hl, crop ? in_w : wl};
    }
    if (crop) {
        return ImageDims2D{in_h, in_w};
    }
    const f64 rad = angle_deg * (kPi / 180.0);
    const f64 co = keel::cos(rad);
    const f64 si = keel::sin(rad);
    const f64 hd = as<f64>(in_h);
    const f64 wd = as<f64>(in_w);
    const f64 raw_h = keel::abs(hd * co) + keel::abs(wd * si);
    const f64 raw_w = keel::abs(wd * co) + keel::abs(hd * si);
    usize out_h = as<usize>(keel::ceil(snap_near_int(raw_h)));
    usize out_w = as<usize>(keel::ceil(snap_near_int(raw_w)));
    if (out_h < 1) out_h = 1;
    if (out_w < 1) out_w = 1;
    return ImageDims2D{out_h, out_w};
}

inline f64 keys_cubic_weight(f64 t) noexcept {
    const f64 x = keel::abs(t);
    if (x <= 1.0) return (1.5 * x - 2.5) * x * x + 1.0;
    if (x < 2.0) return ((-0.5 * x + 2.5) * x - 4.0) * x + 2.0;
    return 0.0;
}

inline f64 sample_bicubic(ArrayRef<f64> in, usize in_h, usize in_w, usize in_off, f64 ys,
                          f64 xs) noexcept {
    const i64 ix = as<i64>(keel::floor(xs));
    const i64 iy = as<i64>(keel::floor(ys));
    const i64 ih = as<i64>(in_h);
    const i64 iw = as<i64>(in_w);
    if (ix + 2 < 0 || ix - 1 >= iw || iy + 2 < 0 || iy - 1 >= ih) {
        return 0.0;
    }
    const f64 fx = xs - as<f64>(ix);
    const f64 fy = ys - as<f64>(iy);
    f64 wx[4], wy[4];
    for (i32 k = 0; k < 4; ++k) {
        wx[k] = keys_cubic_weight(fx - as<f64>(k - 1));
        wy[k] = keys_cubic_weight(fy - as<f64>(k - 1));
    }
    const f64* src = in.data() + in_off;
    f64 sum = 0.0;
    for (i32 kx = 0; kx < 4; ++kx) {
        const i64 xx = ix + kx - 1;
        if (xx < 0 || xx >= iw) continue;
        const f64* col = src + as<usize>(xx) * in_h;
        f64 col_sum = 0.0;
        for (i32 ky = 0; ky < 4; ++ky) {
            const i64 yy = iy + ky - 1;
            if (yy < 0 || yy >= ih) continue;
            col_sum += wy[ky] * col[as<usize>(yy)];
        }
        sum += wx[kx] * col_sum;
    }
    return sum;
}

Error rotate_2d(VolRef<f64> in, f64 angle_deg, RotateInterp interp, bool crop,
                MutVolRef<f64> out) noexcept {
    if (!is_finite(angle_deg) || in.empty() || out.empty() || in.extent(2) != out.extent(2)) {
        return Error{ErrorCode::InvalidArgument, 0};
    }
    const usize in_h = in.extent(0);
    const usize in_w = in.extent(1);
    const usize channels = in.extent(2);
    const usize out_h = out.extent(0);
    const usize out_w = out.extent(1);
    const ArrayRef<f64> in_col_major(in.data(), in.size());
    MutArrayRef<f64> out_col_major(out.data(), out.size());

    f64 a = keel::fmod(angle_deg, 360.0);
    if (a < 0.0) a += 360.0;
    const i64 kk = as<i64>(keel::round(a / 90.0));
    if (keel::abs(a - as<f64>(kk) * 90.0) < 1e-9) {
        const i32 k = as<i32>(((kk % 4) + 4) % 4);
        const usize hl = (k % 2 == 0) ? in_h : in_w;
        const usize wl = (k % 2 == 0) ? in_w : in_h;
        i64 row_off = 0;
        i64 col_off = 0;
        if (crop) {
            row_off = as<i64>(keel::floor((as<f64>(hl) - as<f64>(in_h)) / 2.0));
            col_off = as<i64>(keel::floor((as<f64>(wl) - as<f64>(in_w)) / 2.0));
            if (k == 3 && ((as<i64>(hl) - as<i64>(in_h)) & i64{1})) {
                row_off += 1;
            }
        }
        const i64 ih = as<i64>(in_h);
        const i64 iw = as<i64>(in_w);
        for (usize c = 0; c < channels; ++c) {
            const usize in_off = c * in_h * in_w;
            const usize out_off = c * out_h * out_w;
            for (usize i = 0; i < out_h; ++i) {
                for (usize j = 0; j < out_w; ++j) {
                    const i64 li = as<i64>(i) + row_off;
                    const i64 lj = as<i64>(j) + col_off;
                    f64 v = 0.0;
                    if (li >= 0 && li < as<i64>(hl) && lj >= 0 && lj < as<i64>(wl)) {
                        i64 sr = 0;
                        i64 sc = 0;
                        switch (k) {
                            case 0: sr = li; sc = lj; break;
                            case 1: sr = lj; sc = iw - 1 - li; break;
                            case 2: sr = ih - 1 - li; sc = iw - 1 - lj; break;
                            default: sr = ih - 1 - lj; sc = li; break;
                        }
                        v = sample_zero_oob(in_col_major, in_h, in_w, in_off, as<i32>(sr),
                                            as<i32>(sc));
                    }
                    out_col_major[out_off + j * out_h + i] = v;
                }
            }
        }
        return Error::ok();
    }

    const f64 rad = angle_deg * (kPi / 180.0);
    const f64 co = keel::cos(rad);
    const f64 si = keel::sin(rad);
    const f64 cy_out = (as<f64>(out_h) - 1.0) / 2.0;
    const f64 cx_out = (as<f64>(out_w) - 1.0) / 2.0;
    const f64 cy_in = (as<f64>(in_h) - 1.0) / 2.0;
    const f64 cx_in = (as<f64>(in_w) - 1.0) / 2.0;

    for (usize c = 0; c < channels; ++c) {
        const usize in_off = c * in_h * in_w;
        const usize out_off = c * out_h * out_w;
        for (usize y = 0; y < out_h; ++y) {
            const f64 dy = as<f64>(y) - cy_out;
            for (usize x = 0; x < out_w; ++x) {
                const f64 dx = as<f64>(x) - cx_out;
                const f64 xs = co * dx - si * dy + cx_in;
                const f64 ys = si * dx + co * dy + cy_in;
                f64 v = 0.0;
                if (interp == RotateInterp::Nearest) {
                    const i32 yi = round_half_to_even_i32(ys);
                    const i32 xi = round_half_to_even_i32(xs);
                    v = sample_zero_oob(in_col_major, in_h, in_w, in_off, yi, xi);
                } else if (interp == RotateInterp::Bicubic) {
                    v = sample_bicubic(in_col_major, in_h, in_w, in_off, ys, xs);
                } else {
                    v = sample_bilinear(in_col_major, in_h, in_w, in_off, ys, xs);
                }
                out_col_major[out_off + x * out_h + y] = v;
            }
        }
    }
    return Error::ok();
}

ImageDims2D translate_2d_dims(usize in_h, usize in_w, f64 dx, f64 dy, bool full_view) noexcept {
    if (!full_view) return ImageDims2D{in_h, in_w};
    const f64 x_min = keel::min(0.5, 0.5 + dx);
    const f64 x_max = keel::max(as<f64>(in_w) + 0.5, as<f64>(in_w) + 0.5 + dx);
    const f64 y_min = keel::min(0.5, 0.5 + dy);
    const f64 y_max = keel::max(as<f64>(in_h) + 0.5, as<f64>(in_h) + 0.5 + dy);
    return ImageDims2D{as<usize>(keel::ceil(y_max - y_min)), as<usize>(keel::ceil(x_max - x_min))};
}

Error translate_2d(VolRef<f64> in, const Translate2DOptions& opts, MutVolRef<f64> out) noexcept {
    if (!is_finite(opts.dx) || !is_finite(opts.dy) || in.empty() || out.empty() ||
        out.extent(2) != in.extent(2)) {
        return Error{ErrorCode::InvalidArgument, 0};
    }
    const usize channels = in.extent(2);
    if (!opts.fill_values.empty() && opts.fill_values.size() != 1u &&
        opts.fill_values.size() != channels) {
        return Error{ErrorCode::InvalidArgument, 0};
    }
    const usize in_h = in.extent(0);
    const usize in_w = in.extent(1);
    const usize out_h = out.extent(0);
    const usize out_w = out.extent(1);
    const ImageDims2D expected = translate_2d_dims(in_h, in_w, opts.dx, opts.dy, opts.full_view);
    if (out_h != expected.height || out_w != expected.width) {
        return Error{ErrorCode::InvalidArgument, 0};
    }
    const f64 ox = opts.full_view ? (keel::min(0.5, 0.5 + opts.dx) - 0.5) : 0.0;
    const f64 oy = opts.full_view ? (keel::min(0.5, 0.5 + opts.dy) - 0.5) : 0.0;
    const ArrayRef<f64> in_col_major(in.data(), in.size());
    MutArrayRef<f64> out_col_major(out.data(), out.size());

    for (usize c = 0; c < channels; ++c) {
        const f64 fill_c = opts.fill_values.empty()
                               ? 0.0
                               : (opts.fill_values.size() == 1u ? opts.fill_values[0]
                                                                : opts.fill_values[c]);
        const usize in_off = c * in_h * in_w;
        const usize out_off = c * out_h * out_w;
        for (usize x = 0; x < out_w; ++x) {
            const f64 xs = ox + as<f64>(x) - opts.dx;
            for (usize y = 0; y < out_h; ++y) {
                const f64 ys = oy + as<f64>(y) - opts.dy;
                out_col_major[out_off + x * out_h + y] = translate_sample_2d(
                    in_col_major, in_h, in_w, in_off, ys, xs, opts.interp, fill_c);
            }
        }
    }
    return Error::ok();
}

ImageDims3D translate_3d_dims(usize in_h, usize in_w, usize in_d, f64 dx, f64 dy, f64 dz,
                              bool full_view) noexcept {
    if (!full_view) return ImageDims3D{in_h, in_w, in_d};
    const f64 x_min = keel::min(0.5, 0.5 + dx);
    const f64 x_max = keel::max(as<f64>(in_w) + 0.5, as<f64>(in_w) + 0.5 + dx);
    const f64 y_min = keel::min(0.5, 0.5 + dy);
    const f64 y_max = keel::max(as<f64>(in_h) + 0.5, as<f64>(in_h) + 0.5 + dy);
    const f64 z_min = keel::min(0.5, 0.5 + dz);
    const f64 z_max = keel::max(as<f64>(in_d) + 0.5, as<f64>(in_d) + 0.5 + dz);
    return ImageDims3D{as<usize>(keel::ceil(y_max - y_min)), as<usize>(keel::ceil(x_max - x_min)),
                       as<usize>(keel::ceil(z_max - z_min))};
}

Error translate_3d(VolRef<f64> in, const Translate3DOptions& opts, MutVolRef<f64> out) noexcept {
    if (!is_finite(opts.dx) || !is_finite(opts.dy) || !is_finite(opts.dz) || in.empty() ||
        out.empty()) {
        return Error{ErrorCode::InvalidArgument, 0};
    }
    const usize in_h = in.extent(0);
    const usize in_w = in.extent(1);
    const usize in_d = in.extent(2);
    const ImageDims3D expected =
        translate_3d_dims(in_h, in_w, in_d, opts.dx, opts.dy, opts.dz, opts.full_view);
    if (out.extent(0) != expected.height || out.extent(1) != expected.width ||
        out.extent(2) != expected.depth) {
        return Error{ErrorCode::InvalidArgument, 0};
    }
    const f64 ox = opts.full_view ? (keel::min(0.5, 0.5 + opts.dx) - 0.5) : 0.0;
    const f64 oy = opts.full_view ? (keel::min(0.5, 0.5 + opts.dy) - 0.5) : 0.0;
    const f64 oz = opts.full_view ? (keel::min(0.5, 0.5 + opts.dz) - 0.5) : 0.0;
    for (usize z = 0; z < expected.depth; ++z) {
        const f64 sd = oz + as<f64>(z) - opts.dz;
        for (usize x = 0; x < expected.width; ++x) {
            const f64 sc = ox + as<f64>(x) - opts.dx;
            for (usize y = 0; y < expected.height; ++y) {
                const f64 sr = oy + as<f64>(y) - opts.dy;
                out(y, x, z) = translate_sample_3d(in, sr, sc, sd, opts.interp, opts.fill_value);
            }
        }
    }
    return Error::ok();
}

Error pyramid_reduce_2d(VolRef<f64> in, const PyramidOptions& opts, MutVolRef<f64> out,
                        Allocator* alloc) {
    static constexpr f64 kBurt[5] = {1.0 / 16.0, 4.0 / 16.0, 6.0 / 16.0, 4.0 / 16.0, 1.0 / 16.0};
    if (in.empty()) return Error{ErrorCode::InvalidArgument, 0};
    const usize h = in.extent(0);
    const usize w = in.extent(1);
    const usize channels = in.extent(2);
    const usize out_h = (h + 1) / 2;
    const usize out_w = (w + 1) / 2;
    if (out.extent(0) != out_h || out.extent(1) != out_w || out.extent(2) != channels) {
        return Error{ErrorCode::InvalidArgument, 0};
    }
    const ArrayRef<f64> in_col_major(in.data(), in.size());
    MutArrayRef<f64> out_col_major(out.data(), out.size());

    ArenaTemp scratch = keel::get_scratch(alloc);
    const i32 ih = as<i32>(h);
    const i32 iw = as<i32>(w);
    Array<f64> tmp(out_h * w, 0.0, scratch.allocator());
    for (usize c = 0; c < channels; ++c) {
        const usize in_off = c * h * w;
        const usize out_off = c * out_h * out_w;
        for (usize cc = 0; cc < w; ++cc) {
            for (usize yo = 0; yo < out_h; ++yo) {
                const usize ys = 2 * yo;
                f64 acc = 0.0;
                for (i32 k = -2; k <= 2; ++k) {
                    const i32 rs = sym_idx(as<i32>(ys) + k, ih);
                    acc += kBurt[k + 2] * in_col_major[in_off + cc * h + as<usize>(rs)];
                }
                tmp[cc * out_h + yo] = maybe_quantize(acc, opts.quantize_intermediate,
                                                      opts.quantize_min, opts.quantize_max);
            }
        }
        for (usize xo = 0; xo < out_w; ++xo) {
            const usize xs = 2 * xo;
            for (usize yo = 0; yo < out_h; ++yo) {
                f64 acc = 0.0;
                for (i32 k = -2; k <= 2; ++k) {
                    const i32 cs = sym_idx(as<i32>(xs) + k, iw);
                    acc += kBurt[k + 2] * tmp[as<usize>(cs) * out_h + yo];
                }
                out_col_major[out_off + xo * out_h + yo] =
                    maybe_quantize(acc, opts.quantize_intermediate, opts.quantize_min,
                                   opts.quantize_max);
            }
        }
    }
    return Error::ok();
}

Error pyramid_expand_2d(VolRef<f64> in, const PyramidOptions& opts, MutVolRef<f64> out,
                        Allocator* alloc) {
    if (in.empty()) return Error{ErrorCode::InvalidArgument, 0};
    const usize h = in.extent(0);
    const usize w = in.extent(1);
    const usize channels = in.extent(2);
    const usize out_h = 2 * h - 1;
    const usize out_w = 2 * w - 1;
    if (out.extent(0) != out_h || out.extent(1) != out_w || out.extent(2) != channels) {
        return Error{ErrorCode::InvalidArgument, 0};
    }
    const ArrayRef<f64> in_col_major(in.data(), in.size());
    MutArrayRef<f64> out_col_major(out.data(), out.size());

    ArenaTemp scratch = keel::get_scratch(alloc);
    Allocator* sa = scratch.allocator();
    const i32 ih = as<i32>(h);
    const i32 iw = as<i32>(w);
    Array<f64> tmp(out_h * w, 0.0, sa);
    for (usize c = 0; c < channels; ++c) {
        const usize in_off = c * h * w;
        const usize out_off = c * out_h * out_w;
        for (usize cc = 0; cc < w; ++cc) {
            for (usize r = 0; r < h; ++r) {
                const usize rm = as<usize>(sym_idx(as<i32>(r) - 1, ih));
                const usize rp = as<usize>(sym_idx(as<i32>(r) + 1, ih));
                const f64 even_val = (in_col_major[in_off + cc * h + rm] +
                                      6.0 * in_col_major[in_off + cc * h + r] +
                                      in_col_major[in_off + cc * h + rp]) /
                                     8.0;
                tmp[cc * out_h + 2 * r] = maybe_quantize(even_val, opts.quantize_intermediate,
                                                         opts.quantize_min, opts.quantize_max);
                if (r + 1 < h) {
                    const f64 odd_val = (in_col_major[in_off + cc * h + r] +
                                         in_col_major[in_off + cc * h + r + 1]) /
                                        2.0;
                    tmp[cc * out_h + 2 * r + 1] = maybe_quantize(
                        odd_val, opts.quantize_intermediate, opts.quantize_min, opts.quantize_max);
                }
            }
        }
        for (usize cc = 0; cc < w; ++cc) {
            const usize cm = as<usize>(sym_idx(as<i32>(cc) - 1, iw));
            const usize cp = as<usize>(sym_idx(as<i32>(cc) + 1, iw));
            for (usize r = 0; r < out_h; ++r) {
                const f64 even_val =
                    (tmp[cm * out_h + r] + 6.0 * tmp[cc * out_h + r] + tmp[cp * out_h + r]) / 8.0;
                out_col_major[out_off + (2 * cc) * out_h + r] = maybe_quantize(
                    even_val, opts.quantize_intermediate, opts.quantize_min, opts.quantize_max);
            }
            if (cc + 1 < w) {
                for (usize r = 0; r < out_h; ++r) {
                    const f64 odd_val = (tmp[cc * out_h + r] + tmp[(cc + 1) * out_h + r]) / 2.0;
                    out_col_major[out_off + (2 * cc + 1) * out_h + r] =
                        maybe_quantize(odd_val, opts.quantize_intermediate, opts.quantize_min,
                                       opts.quantize_max);
                }
            }
        }
    }
    return Error::ok();
}

} // namespace stem::image
