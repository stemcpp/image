#include "stem/image.h"

#include "keel/arena.h"
#include "keel/fft.h"
#include "keel/math.h"

using namespace keel;

namespace stem::image {

namespace {

template <typename T>
void rot90_2(ArrayRef<T> src, usize h, usize w, MutArrayRef<T> dst) noexcept {
    for (usize c = 0; c < w; ++c) {
        for (usize r = 0; r < h; ++r) {
            dst[c * h + r] = src[(w - 1 - c) * h + (h - 1 - r)];
        }
    }
}

template <typename T>
void bilinear_interp_2d(ArrayRef<T> hd, usize hh, usize wh, usize m_out, usize n_out,
                        MutArrayRef<T> out) noexcept {
    const f64 dr_src = 2.0 / as<f64>(hh);
    const f64 dc_src = 2.0 / as<f64>(wh);
    const f64 dr_dst = 2.0 / as<f64>(m_out);
    const f64 dc_dst = 2.0 / as<f64>(n_out);
    for (usize c = 0; c < n_out; ++c) {
        const f64 cx = (as<f64>(c) - as<f64>(n_out - 1) / 2.0) * dc_dst;
        const f64 sf_c = (cx + 1.0) / dc_src - 0.5;
        const i64 c0 = max<i64>(0, as<i64>(keel::floor(sf_c)));
        const i64 c1 = min<i64>(as<i64>(wh) - 1, c0 + 1);
        const f64 ac = sf_c - as<f64>(c0);
        for (usize r = 0; r < m_out; ++r) {
            const f64 cy = (as<f64>(r) - as<f64>(m_out - 1) / 2.0) * dr_dst;
            const f64 sf_r = (cy + 1.0) / dr_src - 0.5;
            const i64 r0 = max<i64>(0, as<i64>(keel::floor(sf_r)));
            const i64 r1 = min<i64>(as<i64>(hh) - 1, r0 + 1);
            const f64 ar = sf_r - as<f64>(r0);
            const T v00 = hd[as<usize>(c0) * hh + as<usize>(r0)];
            const T v01 = hd[as<usize>(c0) * hh + as<usize>(r1)];
            const T v10 = hd[as<usize>(c1) * hh + as<usize>(r0)];
            const T v11 = hd[as<usize>(c1) * hh + as<usize>(r1)];
            const T v0 = v00 + ar * (v01 - v00);
            const T v1 = v10 + ar * (v11 - v10);
            out[c * m_out + r] = v0 + ac * (v1 - v0);
        }
    }
}

template <typename T>
T linear_interp_uniform(ArrayRef<f64> xs, ArrayRef<T> ys, f64 q) noexcept {
    if (q <= xs[0]) return ys[0];
    if (q >= xs[xs.size() - 1]) return ys[ys.size() - 1];
    const f64 dx = xs[1] - xs[0];
    const f64 t = (q - xs[0]) / dx;
    usize i = as<usize>(keel::floor(t));
    if (i + 1 >= xs.size()) i = xs.size() - 2;
    const f64 a = clamp(t - as<f64>(i), 0.0, 1.0);
    return (1.0 - a) * ys[i] + a * ys[i + 1];
}

void conv2_full(ArrayRef<f64> a, usize ha, usize wa, ArrayRef<f64> b, usize hb, usize wb,
                MutArrayRef<f64> out) noexcept {
    const usize ho = ha + hb - 1;
    const usize wo = wa + wb - 1;
    for (usize i = 0; i < ho * wo; ++i) out[i] = 0.0;
    for (usize ca = 0; ca < wa; ++ca) {
        for (usize ra = 0; ra < ha; ++ra) {
            const f64 va = a[ca * ha + ra];
            if (va == 0.0) continue;
            for (usize cb = 0; cb < wb; ++cb) {
                const usize co = ca + cb;
                for (usize rb = 0; rb < hb; ++rb) {
                    out[co * ho + (ra + rb)] += va * b[cb * hb + rb];
                }
            }
        }
    }
}

} // namespace

Error fsamp2(MatRef<f64> hd, MutMatRef<f64> out, Allocator* alloc) {
    if (hd.empty() || out.rows() != hd.rows() || out.cols() != hd.cols()) {
        return Error{ErrorCode::InvalidArgument, 0};
    }
    const usize h = hd.rows();
    const usize w = hd.cols();
    const usize n = hd.size();
    const ArrayRef<f64> hd_col_major(hd.data(), n);
    MutArrayRef<f64> out_col_major(out.data(), n);

    ArenaTemp scratch = keel::get_scratch(alloc);
    Array<c64> shifted(n, c64(0.0, 0.0), scratch.allocator());
    {
        const usize hh = h / 2;
        const usize ww = w / 2;
        for (usize c = 0; c < w; ++c) {
            const usize cs = (c + ww) % w;
            for (usize r = 0; r < h; ++r) {
                const usize rs = (r + hh) % h;
                shifted[c * h + r] = c64(hd_col_major[cs * h + rs], 0.0);
            }
        }
    }

    KEEL_TRY(fft::ifft_2d_inplace(MutMatRef<c64>(shifted.as_mut_ref(), h, w),
                                  fft::FftNormalization::Backward, scratch.allocator()));

    Array<f64> real_part(n, 0.0, scratch.allocator());
    for (usize i = 0; i < n; ++i) real_part[i] = shifted[i].real();
    fft::fftshift_2d_inplace(MutMatRef<f64>(real_part.as_mut_ref(), h, w));
    rot90_2(real_part.as_ref(), h, w, out_col_major);
    return Error::ok();
}

Error fsamp2(MatRef<c64> hd, MutMatRef<c64> out, Allocator* alloc) {
    if (hd.empty() || out.rows() != hd.rows() || out.cols() != hd.cols()) {
        return Error{ErrorCode::InvalidArgument, 0};
    }
    const usize h = hd.rows();
    const usize w = hd.cols();
    const usize n = hd.size();
    MutArrayRef<c64> out_col_major(out.data(), n);

    ArenaTemp scratch = keel::get_scratch(alloc);
    Array<c64> shifted(n, c64(0.0, 0.0), scratch.allocator());
    MutMatRef<c64> shifted_mat(shifted.as_mut_ref(), h, w);
    KEEL_TRY(fft::ifftshift_2d(hd, shifted_mat));
    KEEL_TRY(fft::ifft_2d_inplace(shifted_mat, fft::FftNormalization::Backward,
                                  scratch.allocator()));
    fft::fftshift_2d_inplace(shifted_mat);
    rot90_2(shifted.as_ref(), h, w, out_col_major);
    return Error::ok();
}

namespace {

inline f64 c64_abs2(c64 z) noexcept {
    return z.real() * z.real() + z.imag() * z.imag();
}

inline c64 c64_conj(c64 z) noexcept {
    return c64(z.real(), -z.imag());
}

void solve_complex_linear(Array<c64>& mat, Array<c64>& rhs, usize n) noexcept {
    // Gaussian elimination with partial pivoting (n x n row-major).
    for (usize k = 0; k < n; ++k) {
        usize piv = k;
        f64 best = c64_abs2(mat[k * n + k]);
        for (usize i = k + 1; i < n; ++i) {
            const f64 v = c64_abs2(mat[i * n + k]);
            if (v > best) {
                best = v;
                piv = i;
            }
        }
        if (piv != k) {
            for (usize j = k; j < n; ++j) {
                const c64 tmp = mat[k * n + j];
                mat[k * n + j] = mat[piv * n + j];
                mat[piv * n + j] = tmp;
            }
            const c64 tr = rhs[k];
            rhs[k] = rhs[piv];
            rhs[piv] = tr;
        }
        const c64 diag = mat[k * n + k];
        if (c64_abs2(diag) <= 1e-30) {
            mat[k * n + k] = c64(1.0, 0.0);
            rhs[k] = c64(0.0, 0.0);
            continue;
        }
        for (usize i = k + 1; i < n; ++i) {
            const c64 factor = mat[i * n + k] / diag;
            mat[i * n + k] = c64(0.0, 0.0);
            for (usize j = k + 1; j < n; ++j) {
                mat[i * n + j] = mat[i * n + j] - factor * mat[k * n + j];
            }
            rhs[i] = rhs[i] - factor * rhs[k];
        }
    }
    for (usize ii = n; ii > 0; --ii) {
        const usize i = ii - 1;
        c64 sum = rhs[i];
        for (usize j = i + 1; j < n; ++j) {
            sum = sum - mat[i * n + j] * rhs[j];
        }
        rhs[i] = (c64_abs2(mat[i * n + i]) > 1e-30) ? (sum / mat[i * n + i]) : c64(0.0, 0.0);
    }
}

} // namespace

Error fsamp2_grid(ArrayRef<f64> f1, ArrayRef<f64> f2, ArrayRef<c64> hd,
                  usize m_out, usize n_out, MutMatRef<c64> out, Allocator* alloc) {
    const usize p_cnt = f1.size();
    const usize q_cnt = m_out * n_out;
    if (p_cnt == 0u || q_cnt == 0u || f2.size() != p_cnt || hd.size() != p_cnt ||
        out.rows() != m_out || out.cols() != n_out) {
        return Error{ErrorCode::InvalidArgument, 0};
    }

    ArenaTemp scratch = keel::get_scratch(alloc);
    Allocator* a = scratch.allocator();
    Array<f64> n1(q_cnt, 0.0, a);
    Array<f64> n2(q_cnt, 0.0, a);
    const f64 r_off = as<f64>(m_out / 2u);
    const f64 c_off = as<f64>(n_out / 2u);
    for (usize c = 0; c < n_out; ++c) {
        for (usize r = 0; r < m_out; ++r) {
            const usize q = c * m_out + r;
            n1[q] = as<f64>(c) - c_off;
            n2[q] = as<f64>(r) - r_off;
        }
    }

    Array<c64> sys(p_cnt * q_cnt, c64(0.0, 0.0), a);
    for (usize p = 0; p < p_cnt; ++p) {
        for (usize q = 0; q < q_cnt; ++q) {
            const f64 ang = -kPi * (f1[p] * n1[q] + f2[p] * n2[q]);
            sys[p * q_cnt + q] = c64(keel::cos(ang), keel::sin(ang));
        }
    }

    Array<c64> rhs(q_cnt, c64(0.0, 0.0), a);
    if (p_cnt == q_cnt) {
        for (usize i = 0; i < q_cnt; ++i) rhs[i] = hd[i];
        solve_complex_linear(sys, rhs, q_cnt);
    } else {
        Array<c64> norm_mat(q_cnt * q_cnt, c64(0.0, 0.0), a);
        for (usize i = 0; i < q_cnt; ++i) {
            for (usize j = 0; j < q_cnt; ++j) {
                c64 sum(0.0, 0.0);
                for (usize p = 0; p < p_cnt; ++p) {
                    sum = sum + c64_conj(sys[p * q_cnt + i]) * sys[p * q_cnt + j];
                }
                norm_mat[i * q_cnt + j] = sum;
            }
            c64 rsum(0.0, 0.0);
            for (usize p = 0; p < p_cnt; ++p) {
                rsum = rsum + c64_conj(sys[p * q_cnt + i]) * hd[p];
            }
            rhs[i] = rsum;
        }
        solve_complex_linear(norm_mat, rhs, q_cnt);
    }

    c64* dst = out.data();
    for (usize q = 0; q < q_cnt; ++q) {
        dst[q] = rhs[q];
    }
    return Error::ok();
}

Result<Kernel2D> ftrans2(ArrayRef<f64> b, MatRef<f64> t, Allocator* alloc) {
    const usize len = b.size();
    if (len == 0 || (len % 2) == 0) return ErrorCode::InvalidArgument;

    bool all_zero = true;
    for (usize i = 0; i < len; ++i) {
        if (!is_finite(b[i])) return ErrorCode::InvalidArgument;
        if (b[i] != 0.0) {
            all_zero = false;
        }
    }
    if (all_zero) return ErrorCode::InvalidArgument;

    const f64 sqrt_eps = keel::sqrt(Limits<f64>::kEpsilon);
    for (usize i = 0; i < len; ++i) {
        if (!(keel::abs(b[i] - b[len - 1 - i]) <= sqrt_eps)) return ErrorCode::InvalidArgument;
    }

    ArenaTemp scratch = keel::get_scratch(alloc);
    Allocator* sa = scratch.allocator();

    usize mt = 0;
    usize nt = 0;
    Array<f64> t_buf(sa);
    if (t.empty()) {
        mt = 3;
        nt = 3;
        t_buf.resize(9, 0.0);
        t_buf[0] = 1.0 / 8.0;
        t_buf[1] = 2.0 / 8.0;
        t_buf[2] = 1.0 / 8.0;
        t_buf[3] = 2.0 / 8.0;
        t_buf[4] = -4.0 / 8.0;
        t_buf[5] = 2.0 / 8.0;
        t_buf[6] = 1.0 / 8.0;
        t_buf[7] = 2.0 / 8.0;
        t_buf[8] = 1.0 / 8.0;
    } else {
        mt = t.rows();
        nt = t.cols();
        bool t_zero = true;
        t_buf.resize(mt * nt, 0.0);
        const f64* tp = t.data();
        for (usize i = 0; i < mt * nt; ++i) {
            t_buf[i] = tp[i];
            if (t_buf[i] != 0.0) t_zero = false;
        }
        if (t_zero) return ErrorCode::InvalidArgument;
    }

    const usize n = (len - 1) / 2;
    const usize shift = len / 2;
    Array<f64> a(n + 1, 0.0, sa);
    a[0] = b[shift % len];
    for (usize k = 1; k <= n; ++k) {
        a[k] = 2.0 * b[(k + shift) % len];
    }

    Kernel2D res(alloc);
    if (n == 0) {
        res.rows = 1;
        res.cols = 1;
        res.data.resize(1);
        res.data[0] = a[0];
        return res;
    }

    const usize inset_r = (mt - 1) / 2;
    const usize inset_c = (nt - 1) / 2;

    Array<f64> p0(1, 1.0, sa);
    usize hp0 = 1;
    usize wp0 = 1;
    Array<f64> p1(mt * nt, 0.0, sa);
    for (usize i = 0; i < mt * nt; ++i) p1[i] = t_buf[i];
    usize hp1 = mt;
    usize wp1 = nt;

    Array<f64> h_mat(mt * nt, 0.0, sa);
    usize hh = mt;
    usize wh = nt;
    for (usize i = 0; i < mt * nt; ++i) h_mat[i] = p1[i] * a[1];
    h_mat[inset_c * hh + inset_r] += a[0];

    usize cur_rows_off = inset_r;
    usize cur_cols_off = inset_c;
    for (usize i = 2; i <= n; ++i) {
        const usize hp2 = mt + hp1 - 1;
        const usize wp2 = nt + wp1 - 1;
        Array<f64> p2(hp2 * wp2, 0.0, sa);
        conv2_full(t_buf.as_ref(), mt, nt, p1.as_ref(), hp1, wp1, p2.as_mut_ref());
        for (usize k = 0; k < hp2 * wp2; ++k) p2[k] *= 2.0;

        cur_rows_off += inset_r;
        cur_cols_off += inset_c;
        for (usize c = 0; c < wp0; ++c) {
            for (usize r = 0; r < hp0; ++r) {
                p2[(cur_cols_off + c) * hp2 + (cur_rows_off + r)] -= p0[c * hp0 + r];
            }
        }

        Array<f64> h_new(hp2 * wp2, 0.0, sa);
        for (usize k = 0; k < hp2 * wp2; ++k) h_new[k] = p2[k] * a[i];
        for (usize c = 0; c < wh; ++c) {
            for (usize r = 0; r < hh; ++r) {
                h_new[(inset_c + c) * hp2 + (inset_r + r)] += h_mat[c * hh + r];
            }
        }

        h_mat = keel::move(h_new);
        hh = hp2;
        wh = wp2;
        p0 = keel::move(p1);
        hp0 = hp1;
        wp0 = wp1;
        p1 = keel::move(p2);
        hp1 = hp2;
        wp1 = wp2;
    }

    res.rows = hh;
    res.cols = wh;
    res.data.resize(hh * wh);
    rot90_2(h_mat.as_ref(), hh, wh, res.data.as_mut_ref());
    return res;
}

Error fwind1(MatRef<f64> hd, ArrayRef<f64> win1, ArrayRef<f64> win2, MutMatRef<f64> out,
             Allocator* alloc) {
    if (hd.empty()) return Error{ErrorCode::InvalidArgument, 0};
    const usize hh = hd.rows();
    const usize wh = hd.cols();
    const ArrayRef<f64> hd_col_major(hd.data(), hd.size());
    const usize n = win1.size();
    if (n < 2) return Error{ErrorCode::InvalidArgument, 0};

    const usize m_out = win2.empty() ? n : win2.size();
    const usize n_out = n;
    if (out.rows() != m_out || out.cols() != n_out) return Error{ErrorCode::InvalidArgument, 0};
    f64* out_col_major = out.data();

    ArenaTemp scratch = keel::get_scratch(alloc);
    Allocator* sa = scratch.allocator();

    Array<f64> w_mat(m_out * n_out, 0.0, sa);
    if (win2.empty()) {
        const f64 sqrt_eps = keel::sqrt(Limits<f64>::kEpsilon);
        for (usize i = 0; i < n; ++i) {
            if (!is_finite(win1[i]) || !(keel::abs(win1[i] - win1[n - 1 - i]) <= sqrt_eps)) {
                return Error{ErrorCode::InvalidArgument, 0};
            }
        }
        Array<f64> t(n, 0.0, sa);
        for (usize i = 0; i < n; ++i) {
            t[i] = (as<f64>(i) - as<f64>(n - 1) / 2.0) * (2.0 / as<f64>(n - 1));
        }
        for (usize c = 0; c < n; ++c) {
            for (usize r = 0; r < n; ++r) {
                const f64 rr = keel::sqrt(t[c] * t[c] + t[r] * t[r]);
                w_mat[c * n + r] =
                    (rr < t[0] || rr > t[n - 1]) ? 0.0 : linear_interp_uniform<f64>(t.as_ref(), win1, rr);
            }
        }
    } else {
        for (usize c = 0; c < n; ++c) {
            for (usize r = 0; r < m_out; ++r) {
                w_mat[c * m_out + r] = win2[r] * win1[c];
            }
        }
    }

    Array<f64> hd_interp(sa);
    ArrayRef<f64> hd_used = hd_col_major;
    if (hh != m_out || wh != n_out) {
        hd_interp.resize(m_out * n_out, 0.0);
        bilinear_interp_2d<f64>(hd_col_major, hh, wh, m_out, n_out, hd_interp.as_mut_ref());
        hd_used = hd_interp.as_ref();
    }

    Array<f64> h(m_out * n_out, 0.0, sa);
    KEEL_TRY(fsamp2(MatRef<f64>(hd_used, m_out, n_out),
                    MutMatRef<f64>(h.as_mut_ref(), m_out, n_out), sa));
    for (usize i = 0; i < m_out * n_out; ++i) {
        out_col_major[i] = h[i] * w_mat[i];
    }
    return Error::ok();
}

Error fwind1(MatRef<c64> hd, ArrayRef<c64> win1, ArrayRef<c64> win2, MutMatRef<c64> out,
             Allocator* alloc) {
    if (hd.empty()) return Error{ErrorCode::InvalidArgument, 0};
    const usize hh = hd.rows();
    const usize wh = hd.cols();
    const ArrayRef<c64> hd_col_major(hd.data(), hd.size());
    const usize n = win1.size();
    if (n < 2) return Error{ErrorCode::InvalidArgument, 0};

    const usize m_out = win2.empty() ? n : win2.size();
    const usize n_out = n;
    if (out.rows() != m_out || out.cols() != n_out) return Error{ErrorCode::InvalidArgument, 0};
    c64* out_col_major = out.data();

    ArenaTemp scratch = keel::get_scratch(alloc);
    Allocator* sa = scratch.allocator();

    Array<c64> w_mat(m_out * n_out, c64(0.0, 0.0), sa);
    if (win2.empty()) {
        const f64 sqrt_eps = keel::sqrt(Limits<f64>::kEpsilon);
        for (usize i = 0; i < n; ++i) {
            if (!is_finite(win1[i].real()) || !is_finite(win1[i].imag()) ||
                !(abs(win1[i] - win1[n - 1 - i]) <= sqrt_eps)) {
                return Error{ErrorCode::InvalidArgument, 0};
            }
        }
        Array<f64> t(n, 0.0, sa);
        for (usize i = 0; i < n; ++i) {
            t[i] = (as<f64>(i) - as<f64>(n - 1) / 2.0) * (2.0 / as<f64>(n - 1));
        }
        for (usize c = 0; c < n; ++c) {
            for (usize r = 0; r < n; ++r) {
                const f64 rr = keel::sqrt(t[c] * t[c] + t[r] * t[r]);
                w_mat[c * n + r] = (rr < t[0] || rr > t[n - 1])
                                       ? c64(0.0, 0.0)
                                       : linear_interp_uniform<c64>(t.as_ref(), win1, rr);
            }
        }
    } else {
        for (usize c = 0; c < n; ++c) {
            for (usize r = 0; r < m_out; ++r) {
                w_mat[c * m_out + r] = win2[r] * win1[c];
            }
        }
    }

    Array<c64> hd_interp(sa);
    ArrayRef<c64> hd_used = hd_col_major;
    if (hh != m_out || wh != n_out) {
        hd_interp.resize(m_out * n_out, c64(0.0, 0.0));
        bilinear_interp_2d<c64>(hd_col_major, hh, wh, m_out, n_out, hd_interp.as_mut_ref());
        hd_used = hd_interp.as_ref();
    }

    Array<c64> h(m_out * n_out, c64(0.0, 0.0), sa);
    KEEL_TRY(fsamp2(MatRef<c64>(hd_used, m_out, n_out),
                    MutMatRef<c64>(h.as_mut_ref(), m_out, n_out), sa));
    for (usize i = 0; i < m_out * n_out; ++i) {
        out_col_major[i] = h[i] * w_mat[i];
    }
    return Error::ok();
}

Error fwind2(MatRef<f64> hd, MatRef<f64> win, MutMatRef<f64> out, Allocator* alloc) {
    if (hd.empty() || win.empty()) return Error{ErrorCode::InvalidArgument, 0};
    const usize hh = hd.rows();
    const usize wh = hd.cols();
    const usize hw = win.rows();
    const usize ww = win.cols();
    const ArrayRef<f64> hd_col_major(hd.data(), hd.size());
    const ArrayRef<f64> win_col_major(win.data(), win.size());

    ArenaTemp scratch = keel::get_scratch(alloc);
    Allocator* sa = scratch.allocator();

    Array<f64> w_outer(sa);
    ArrayRef<f64> w_ref = win_col_major;
    usize mw = hw;
    usize nw = ww;
    if (hw == 1 || ww == 1) {
        const usize n = hw * ww;
        mw = n;
        nw = n;
        w_outer.resize(n * n, 0.0);
        for (usize c = 0; c < n; ++c) {
            for (usize r = 0; r < n; ++r) {
                w_outer[c * n + r] = win_col_major[r] * win_col_major[c];
            }
        }
        w_ref = w_outer.as_ref();
    }
    if (out.rows() != mw || out.cols() != nw) return Error{ErrorCode::InvalidArgument, 0};
    f64* out_col_major = out.data();

    Array<f64> hd_interp(sa);
    ArrayRef<f64> hd_used = hd_col_major;
    if (hh != mw || wh != nw) {
        hd_interp.resize(mw * nw, 0.0);
        bilinear_interp_2d<f64>(hd_col_major, hh, wh, mw, nw, hd_interp.as_mut_ref());
        hd_used = hd_interp.as_ref();
    }

    Array<f64> h(mw * nw, 0.0, sa);
    KEEL_TRY(fsamp2(MatRef<f64>(hd_used, mw, nw), MutMatRef<f64>(h.as_mut_ref(), mw, nw), sa));
    for (usize i = 0; i < mw * nw; ++i) {
        out_col_major[i] = h[i] * w_ref[i];
    }
    return Error::ok();
}

Error fwind2(MatRef<c64> hd, MatRef<c64> win, MutMatRef<c64> out, Allocator* alloc) {
    if (hd.empty() || win.empty()) return Error{ErrorCode::InvalidArgument, 0};
    const usize hh = hd.rows();
    const usize wh = hd.cols();
    const usize hw = win.rows();
    const usize ww = win.cols();
    const ArrayRef<c64> hd_col_major(hd.data(), hd.size());
    const ArrayRef<c64> win_col_major(win.data(), win.size());

    ArenaTemp scratch = keel::get_scratch(alloc);
    Allocator* sa = scratch.allocator();

    Array<c64> w_outer(sa);
    ArrayRef<c64> w_ref = win_col_major;
    usize mw = hw;
    usize nw = ww;
    if (hw == 1 || ww == 1) {
        const usize n = hw * ww;
        mw = n;
        nw = n;
        w_outer.resize(n * n, c64(0.0, 0.0));
        for (usize c = 0; c < n; ++c) {
            for (usize r = 0; r < n; ++r) {
                w_outer[c * n + r] = win_col_major[r] * win_col_major[c];
            }
        }
        w_ref = w_outer.as_ref();
    }
    if (out.rows() != mw || out.cols() != nw) return Error{ErrorCode::InvalidArgument, 0};
    c64* out_col_major = out.data();

    Array<c64> hd_interp(sa);
    ArrayRef<c64> hd_used = hd_col_major;
    if (hh != mw || wh != nw) {
        hd_interp.resize(mw * nw, c64(0.0, 0.0));
        bilinear_interp_2d<c64>(hd_col_major, hh, wh, mw, nw, hd_interp.as_mut_ref());
        hd_used = hd_interp.as_ref();
    }

    Array<c64> h(mw * nw, c64(0.0, 0.0), sa);
    KEEL_TRY(fsamp2(MatRef<c64>(hd_used, mw, nw), MutMatRef<c64>(h.as_mut_ref(), mw, nw), sa));
    for (usize i = 0; i < mw * nw; ++i) {
        out_col_major[i] = h[i] * w_ref[i];
    }
    return Error::ok();
}

} // namespace stem::image
