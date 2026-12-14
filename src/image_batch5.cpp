#include "stem/image.h"

#include "keel/algo.h"
#include "keel/arena.h"
#include "keel/math.h"
#include "keel/memory.h"

namespace stem::image {

namespace {

[[nodiscard]] f64 snap_near_int(f64 v) noexcept {
    const f64 r = keel::round(v);
    return (keel::abs(v - r) < 1e-9) ? r : v;
}

[[nodiscard]] f64 keys_cubic_weight(f64 t) noexcept {
    const f64 a = keel::abs(t);
    if (a < 1.0) return (1.5 * a - 2.5) * a * a + 1.0;
    if (a < 2.0) return ((-0.5 * a + 2.5) * a - 4.0) * a + 2.0;
    return 0.0;
}

struct RotMat3 {
    f64 m[3][3] = {{1.0, 0.0, 0.0}, {0.0, 1.0, 0.0}, {0.0, 0.0, 1.0}};
};

[[nodiscard]] RotMat3 build_rodrigues(f64 angle_deg, f64 ux, f64 uy, f64 uz, bool& ok) noexcept {
    RotMat3 R;
    const f64 norm = keel::sqrt(ux * ux + uy * uy + uz * uz);
    if (norm < 1e-15 || !keel::is_finite(norm) || !keel::is_finite(angle_deg)) {
        ok = false;
        return R;
    }
    ok = true;
    const f64 kx = ux / norm;
    const f64 ky = uy / norm;
    const f64 kz = uz / norm;
    const f64 rad = angle_deg * (keel::kPi / 180.0);
    const f64 c = keel::cos(rad);
    const f64 s = keel::sin(rad);
    const f64 omc = 1.0 - c;
    R.m[0][0] = c + kx * kx * omc;
    R.m[0][1] = kx * ky * omc - kz * s;
    R.m[0][2] = kx * kz * omc + ky * s;
    R.m[1][0] = ky * kx * omc + kz * s;
    R.m[1][1] = c + ky * ky * omc;
    R.m[1][2] = ky * kz * omc - kx * s;
    R.m[2][0] = kz * kx * omc - ky * s;
    R.m[2][1] = kz * ky * omc + kx * s;
    R.m[2][2] = c + kz * kz * omc;
    return R;
}

[[nodiscard]] f64 get_voxel(VolRef<f64> in, i64 ir, i64 ic, i64 id, f64 fill_value) noexcept {
    const i64 H = as<i64>(in.extent(0));
    const i64 W = as<i64>(in.extent(1));
    const i64 D = as<i64>(in.extent(2));
    if (ir < 0 || ir >= H || ic < 0 || ic >= W || id < 0 || id >= D) {
        return fill_value;
    }
    return in(as<usize>(ir), as<usize>(ic), as<usize>(id));
}

[[nodiscard]] f64 trilinear_sample(VolRef<f64> in, f64 sr, f64 sc, f64 sd, f64 fill_value) noexcept {
    const i64 H = as<i64>(in.extent(0));
    const i64 W = as<i64>(in.extent(1));
    const i64 D = as<i64>(in.extent(2));
    if (sr < 0.0 || sr > as<f64>(H - 1) || sc < 0.0 || sc > as<f64>(W - 1) ||
        sd < 0.0 || sd > as<f64>(D - 1)) {
        return fill_value;
    }
    const i64 r0 = as<i64>(keel::floor(sr));
    const i64 c0 = as<i64>(keel::floor(sc));
    const i64 d0 = as<i64>(keel::floor(sd));
    const i64 r1 = keel::min(r0 + 1, H - 1);
    const i64 c1 = keel::min(c0 + 1, W - 1);
    const i64 d1 = keel::min(d0 + 1, D - 1);
    const f64 fr = sr - as<f64>(r0);
    const f64 fc = sc - as<f64>(c0);
    const f64 fd = sd - as<f64>(d0);
    const f64 wr0 = 1.0 - fr;
    const f64 wc0 = 1.0 - fc;
    const f64 wd0 = 1.0 - fd;

    const f64 v000 = get_voxel(in, r0, c0, d0, fill_value);
    const f64 v010 = get_voxel(in, r0, c1, d0, fill_value);
    const f64 v100 = get_voxel(in, r1, c0, d0, fill_value);
    const f64 v110 = get_voxel(in, r1, c1, d0, fill_value);
    const f64 v001 = get_voxel(in, r0, c0, d1, fill_value);
    const f64 v011 = get_voxel(in, r0, c1, d1, fill_value);
    const f64 v101 = get_voxel(in, r1, c0, d1, fill_value);
    const f64 v111 = get_voxel(in, r1, c1, d1, fill_value);

    const f64 c00 = wr0 * v000 + fr * v100;
    const f64 c10 = wr0 * v010 + fr * v110;
    const f64 c01 = wr0 * v001 + fr * v101;
    const f64 c11 = wr0 * v011 + fr * v111;
    const f64 c0v = wc0 * c00 + fc * c10;
    const f64 c1v = wc0 * c01 + fc * c11;
    return wd0 * c0v + fd * c1v;
}

[[nodiscard]] f64 tricubic_sample(VolRef<f64> in, f64 sr, f64 sc, f64 sd, f64 fill_value) noexcept {
    const i64 H = as<i64>(in.extent(0));
    const i64 W = as<i64>(in.extent(1));
    const i64 D = as<i64>(in.extent(2));
    if (sr < 0.0 || sr > as<f64>(H - 1) || sc < 0.0 || sc > as<f64>(W - 1) ||
        sd < 0.0 || sd > as<f64>(D - 1)) {
        return fill_value;
    }
    const i64 r0 = as<i64>(keel::floor(sr));
    const i64 c0 = as<i64>(keel::floor(sc));
    const i64 d0 = as<i64>(keel::floor(sd));
    const f64 fr = sr - as<f64>(r0);
    const f64 fc = sc - as<f64>(c0);
    const f64 fd = sd - as<f64>(d0);

    f64 wr[4], wc[4], wd[4];
    for (i32 k = -1; k <= 2; ++k) {
        wr[k + 1] = keys_cubic_weight(as<f64>(k) - fr);
        wc[k + 1] = keys_cubic_weight(as<f64>(k) - fc);
        wd[k + 1] = keys_cubic_weight(as<f64>(k) - fd);
    }

    f64 sum = 0.0;
    for (i32 kd = -1; kd <= 2; ++kd) {
        for (i32 kc = -1; kc <= 2; ++kc) {
            const f64 wcd = wc[kc + 1] * wd[kd + 1];
            for (i32 kr = -1; kr <= 2; ++kr) {
                sum += wr[kr + 1] * wcd * get_voxel(in, r0 + kr, c0 + kc, d0 + kd, fill_value);
            }
        }
    }
    return sum;
}

void chamfer_relax(usize r, usize c, usize H, ChamferMetric metric, bool forward,
                   MutMatRef<f64> d) noexcept {
    const f64 diag_w = (metric == ChamferMetric::QuasiEuclidean) ? 1.4142135623730951 : 1.0;
    const bool use_diag = (metric != ChamferMetric::Cityblock);
    f64 v = d(r, c);
    if (forward) {
        if (r > 0u) v = keel::min(v, d(r - 1u, c) + 1.0);
        if (c > 0u) {
            v = keel::min(v, d(r, c - 1u) + 1.0);
            if (use_diag) {
                if (r > 0u) v = keel::min(v, d(r - 1u, c - 1u) + diag_w);
                if (r + 1u < H) v = keel::min(v, d(r + 1u, c - 1u) + diag_w);
            }
        }
    } else {
        if (r + 1u < H) v = keel::min(v, d(r + 1u, c) + 1.0);
        if (c + 1u < d.cols()) {
            v = keel::min(v, d(r, c + 1u) + 1.0);
            if (use_diag) {
                if (r + 1u < H) v = keel::min(v, d(r + 1u, c + 1u) + diag_w);
                if (r > 0u) v = keel::min(v, d(r - 1u, c + 1u) + diag_w);
            }
        }
    }
    d(r, c) = v;
}

struct FgSeed {
    i32 r = 0;
    i32 c = 0;
    u32 lin = 0u;
};

} // namespace

ImageDims3D imrotate3_output_dims(usize in_h, usize in_w, usize in_d, f64 angle_deg, f64 ux, f64 uy,
                                  f64 uz, bool crop) noexcept {
    if (crop || in_h == 0u || in_w == 0u || in_d == 0u) {
        return ImageDims3D{in_h, in_w, in_d};
    }
    bool ok = false;
    const RotMat3 R = build_rodrigues(angle_deg, ux, uy, uz, ok);
    if (!ok) {
        return ImageDims3D{in_h, in_w, in_d};
    }
    const f64 wd = as<f64>(in_w);
    const f64 hd = as<f64>(in_h);
    const f64 dd = as<f64>(in_d);
    const f64 raw_w = keel::abs(R.m[0][0]) * wd + keel::abs(R.m[0][1]) * hd + keel::abs(R.m[0][2]) * dd;
    const f64 raw_h = keel::abs(R.m[1][0]) * wd + keel::abs(R.m[1][1]) * hd + keel::abs(R.m[1][2]) * dd;
    const f64 raw_d = keel::abs(R.m[2][0]) * wd + keel::abs(R.m[2][1]) * hd + keel::abs(R.m[2][2]) * dd;
    const usize out_w = keel::max(usize{1}, as<usize>(keel::ceil(snap_near_int(raw_w))));
    const usize out_h = keel::max(usize{1}, as<usize>(keel::ceil(snap_near_int(raw_h))));
    const usize out_d = keel::max(usize{1}, as<usize>(keel::ceil(snap_near_int(raw_d))));
    return ImageDims3D{out_h, out_w, out_d};
}

Error imrotate3_resample(VolRef<f64> in, f64 angle_deg, f64 ux, f64 uy, f64 uz, RotateInterp interp,
                         f64 fill_value, MutVolRef<f64> out) noexcept {
    if (in.empty() || out.empty()) {
        return Error{ErrorCode::InvalidArgument, 0};
    }
    bool ok = false;
    const RotMat3 R = build_rodrigues(angle_deg, ux, uy, uz, ok);
    if (!ok) {
        return Error{ErrorCode::InvalidArgument, 0};
    }
    const usize in_h = in.extent(0);
    const usize in_w = in.extent(1);
    const usize in_d = in.extent(2);
    const usize out_h = out.extent(0);
    const usize out_w = out.extent(1);
    const usize out_d = out.extent(2);

    const f64 cy_in = (as<f64>(in_h) - 1.0) * 0.5;
    const f64 cx_in = (as<f64>(in_w) - 1.0) * 0.5;
    const f64 cz_in = (as<f64>(in_d) - 1.0) * 0.5;
    const f64 cy_out = (as<f64>(out_h) - 1.0) * 0.5;
    const f64 cx_out = (as<f64>(out_w) - 1.0) * 0.5;
    const f64 cz_out = (as<f64>(out_d) - 1.0) * 0.5;

    for (usize d = 0u; d < out_d; ++d) {
        const f64 dz = as<f64>(d) - cz_out;
        for (usize c = 0u; c < out_w; ++c) {
            const f64 dx = as<f64>(c) - cx_out;
            for (usize r = 0u; r < out_h; ++r) {
                const f64 dy = as<f64>(r) - cy_out;
                const f64 sc = R.m[0][0] * dx + R.m[0][1] * dy + R.m[0][2] * dz + cx_in;
                const f64 sr = R.m[1][0] * dx + R.m[1][1] * dy + R.m[1][2] * dz + cy_in;
                const f64 sd = R.m[2][0] * dx + R.m[2][1] * dy + R.m[2][2] * dz + cz_in;

                if (interp == RotateInterp::Nearest) {
                    const i64 ir = as<i64>(keel::floor(sr + 0.5));
                    const i64 ic = as<i64>(keel::floor(sc + 0.5));
                    const i64 id = as<i64>(keel::floor(sd + 0.5));
                    out(r, c, d) = get_voxel(in, ir, ic, id, fill_value);
                } else if (interp == RotateInterp::Bilinear) {
                    out(r, c, d) = trilinear_sample(in, sr, sc, sd, fill_value);
                } else {
                    out(r, c, d) = tricubic_sample(in, sr, sc, sd, fill_value);
                }
            }
        }
    }
    return Error::ok();
}

Error bwdist_chamfer_2d(MatRef<u8> bw, ChamferMetric metric, MutMatRef<f64> out_dist) noexcept {
    if (bw.empty() || out_dist.rows() != bw.rows() || out_dist.cols() != bw.cols()) {
        return Error{ErrorCode::InvalidArgument, 0};
    }
    const usize H = bw.rows();
    const usize W = bw.cols();
    const f64 inf = Limits<f64>::infinity();
    for (usize c = 0u; c < W; ++c) {
        for (usize r = 0u; r < H; ++r) {
            out_dist(r, c) = (bw(r, c) != u8{0}) ? 0.0 : inf;
        }
    }
    for (usize c = 0u; c < W; ++c) {
        for (usize r = 0u; r < H; ++r) {
            if (bw(r, c) == u8{0}) chamfer_relax(r, c, H, metric, true, out_dist);
        }
    }
    for (usize c = W; c-- > 0u;) {
        for (usize r = H; r-- > 0u;) {
            if (bw(r, c) == u8{0}) chamfer_relax(r, c, H, metric, false, out_dist);
        }
    }
    return Error::ok();
}

Error bwdist_idx_2d(MatRef<u8> bw, DistanceMetric metric, MutMatRef<u32> out_idx, Allocator* alloc) {
    if (bw.empty() || out_idx.rows() != bw.rows() || out_idx.cols() != bw.cols()) {
        return Error{ErrorCode::InvalidArgument, 0};
    }
    const usize H = bw.rows();
    const usize W = bw.cols();
    keel::ArenaTemp scratch = keel::get_scratch(alloc);
    Array<FgSeed> fg(scratch.allocator());
    for (usize c = 0u; c < W; ++c) {
        for (usize r = 0u; r < H; ++r) {
            if (bw(r, c) != u8{0}) {
                fg.push_back(FgSeed{as<i32>(r), as<i32>(c), as<u32>(c * H + r + 1u)});
            }
        }
    }

    const f64 q = keel::sqrt(2.0) - 1.0;
    const f64 inf = Limits<f64>::infinity();
    for (usize c = 0u; c < W; ++c) {
        for (usize r = 0u; r < H; ++r) {
            f64 best = inf;
            u32 bi = u32{0};
            for (usize k = 0u; k < fg.size(); ++k) {
                const FgSeed& p = fg[k];
                const f64 dr = keel::abs(as<f64>(as<i64>(r) - p.r));
                const f64 dc = keel::abs(as<f64>(as<i64>(c) - p.c));
                f64 dd = 0.0;
                switch (metric) {
                    case DistanceMetric::Cityblock: dd = dr + dc; break;
                    case DistanceMetric::Chessboard: dd = keel::max(dr, dc); break;
                    case DistanceMetric::QuasiEuclidean: dd = keel::max(dr, dc) + q * keel::min(dr, dc); break;
                    case DistanceMetric::Euclidean:
                    default: dd = dr * dr + dc * dc; break;
                }
                if (dd < best - 1e-12) {
                    best = dd;
                    bi = p.lin;
                }
            }
            out_idx(r, c) = bi;
        }
    }
    return Error::ok();
}

f64 masked_mean_f64(ArrayRef<f64> vals, ArrayRef<u8> mask) noexcept {
    const usize n = keel::min(vals.size(), mask.size());
    f64 sum = 0.0;
    usize count = 0u;
    for (usize i = 0u; i < n; ++i) {
        if (mask[i] != u8{0}) {
            sum += vals[i];
            ++count;
        }
    }
    return (count > 0u) ? (sum / as<f64>(count)) : 0.0;
}

Error indexed_mean_3d_1based(VolRef<f64> src, ArrayRef<i32> labels_1based, usize num_labels,
                             MutMatRef<f64> out_means, Allocator* alloc) {
    const usize H = src.extent(0);
    const usize W = src.extent(1);
    const usize C = src.extent(2);
    const usize npix = H * W;
    if (labels_1based.size() < npix || out_means.rows() != num_labels || out_means.cols() != C) {
        return Error{ErrorCode::InvalidArgument, 0};
    }
    if (num_labels == 0u || C == 0u) {
        return Error::ok();
    }
    keel::ArenaTemp scratch = keel::get_scratch(alloc);
    Array<usize> counts(num_labels, usize{0}, scratch.allocator());
    keel::fill(MutArrayRef<f64>(out_means.data(), out_means.size()), 0.0);

    for (usize p = 0u; p < npix; ++p) {
        const i32 lbl = labels_1based[p];
        if (lbl >= 1 && as<usize>(lbl) <= num_labels) {
            const usize idx = as<usize>(lbl - 1);
            counts[idx] += 1u;
            for (usize ch = 0u; ch < C; ++ch) {
                out_means(idx, ch) += src.data()[ch * npix + p];
            }
        }
    }
    for (usize idx = 0u; idx < num_labels; ++idx) {
        if (counts[idx] > 0u) {
            const f64 inv = 1.0 / as<f64>(counts[idx]);
            for (usize ch = 0u; ch < C; ++ch) {
                out_means(idx, ch) *= inv;
            }
        }
    }
    return Error::ok();
}

Error coords_2d_to_linear_1based(ArrayRef<i32> rows_1based, ArrayRef<i32> cols_1based, usize height,
                                 MutArrayRef<i32> out_linear_1based) noexcept {
    const usize n = rows_1based.size();
    if (cols_1based.size() != n || out_linear_1based.size() != n || height == 0u) {
        return Error{ErrorCode::InvalidArgument, 0};
    }
    const i64 h = as<i64>(height);
    for (usize i = 0u; i < n; ++i) {
        const i64 lin = (as<i64>(cols_1based[i]) - 1) * h + as<i64>(rows_1based[i]);
        out_linear_1based[i] = as<i32>(lin);
    }
    return Error::ok();
}

bool coords_2d_to_linear_1based_checked(ArrayRef<f64> cols_1based, ArrayRef<f64> rows_1based,
                                       usize height, usize width,
                                       MutArrayRef<f64> out_linear_1based) noexcept {
    const usize n = cols_1based.size();
    if (rows_1based.size() != n || out_linear_1based.size() != n) {
        return false;
    }
    for (usize i = 0u; i < n; ++i) {
        const f64 cd = cols_1based[i];
        const f64 rd = rows_1based[i];
        if (!keel::is_finite(cd) || !keel::is_finite(rd) || cd < 1.0 || rd < 1.0) {
            return false;
        }
        const usize cc = as<usize>(cd);
        const usize rr = as<usize>(rd);
        if (cc < 1u || cc > width || rr < 1u || rr > height) {
            return false;
        }
        out_linear_1based[i] = as<f64>((cc - 1u) * height + rr);
    }
    return true;
}

bool coords_3d_mean_1based_checked(VolRef<f64> src, ArrayRef<f64> cols_1based,
                                  ArrayRef<f64> rows_1based, ArrayRef<f64> pages_1based_opt,
                                  f64& out_mean) noexcept {
    const usize n = cols_1based.size();
    if (rows_1based.size() != n || (!pages_1based_opt.empty() && pages_1based_opt.size() != n)) {
        return false;
    }
    const usize H = src.extent(0);
    const usize W = src.extent(1);
    const usize P = src.extent(2);
    f64 sum = 0.0;
    usize cnt = 0u;
    for (usize i = 0u; i < n; ++i) {
        const f64 cd = cols_1based[i];
        const f64 rd = rows_1based[i];
        if (!keel::is_finite(cd) || !keel::is_finite(rd) || cd < 1.0 || rd < 1.0) {
            return false;
        }
        usize p1 = 1u;
        if (!pages_1based_opt.empty()) {
            const f64 pd = pages_1based_opt[i];
            if (!keel::is_finite(pd) || pd < 1.0) {
                return false;
            }
            p1 = as<usize>(pd);
        }
        const usize c1 = as<usize>(cd);
        const usize r1 = as<usize>(rd);
        if (c1 < 1u || c1 > W || r1 < 1u || r1 > H || p1 < 1u || p1 > P) {
            return false;
        }
        const usize lin = (r1 - 1u) + H * (c1 - 1u) + H * W * (p1 - 1u);
        sum += src.data()[lin];
        ++cnt;
    }
    out_mean = (cnt > 0u) ? (sum / as<f64>(cnt)) : 0.0;
    return true;
}

Error pad_2d_offset_f64(MatRef<f64> src, usize row_off, usize col_off, f64 fill_value,
                        MutMatRef<f64> dst) noexcept {
    if (row_off + src.rows() > dst.rows() || col_off + src.cols() > dst.cols()) {
        return Error{ErrorCode::InvalidArgument, 0};
    }
    keel::fill(MutArrayRef<f64>(dst.data(), dst.size()), fill_value);
    const usize src_h = src.rows();
    const usize src_w = src.cols();
    const usize dst_h = dst.rows();
    for (usize c = 0u; c < src_w; ++c) {
        keel::copy_n(src.data() + c * src_h, src_h, dst.data() + (col_off + c) * dst_h + row_off);
    }
    return Error::ok();
}

Error extract_2d_window_f64(MatRef<f64> src, usize top_row, usize left_col,
                            MutMatRef<f64> dst) noexcept {
    if (top_row + dst.rows() > src.rows() || left_col + dst.cols() > src.cols()) {
        return Error{ErrorCode::InvalidArgument, 0};
    }
    const usize src_h = src.rows();
    const usize win_h = dst.rows();
    const usize win_w = dst.cols();
    for (usize c = 0u; c < win_w; ++c) {
        keel::copy_n(src.data() + (left_col + c) * src_h + top_row, win_h, dst.data() + c * win_h);
    }
    return Error::ok();
}

} // namespace stem::image
