#include "stem/image.h"

#include "keel/arena.h"
#include "keel/array.h"
#include "keel/math.h"

using namespace keel;

namespace stem::image {

Error graycomatrix(MatRef<f64> img, i32 num_levels, i32 off_r, i32 off_c, f64 g_low, f64 g_high,
                   bool symmetric, MutMatRef<f64> out_glcm, Allocator* alloc) {
    if (img.empty() || num_levels < 2 || !keel::is_finite(g_low) || !keel::is_finite(g_high) ||
        !(g_high > g_low)) {
        return Error{ErrorCode::InvalidArgument, 0};
    }
    const usize nl = as<usize>(num_levels);
    if (out_glcm.rows() != nl || out_glcm.cols() != nl) {
        return Error{ErrorCode::InvalidArgument, 0};
    }

    const usize height = img.rows();
    const usize width = img.cols();
    const usize npix = img.size();
    const f64* img_col_major = img.data();
    f64* out_glcm_col_major = out_glcm.data();

    for (usize i = 0; i < nl * nl; ++i) out_glcm_col_major[i] = 0.0;

    ArenaTemp scratch = get_scratch(alloc);
    Array<i32> q(npix, -1, scratch.allocator());
    const f64 scale = as<f64>(num_levels) / (g_high - g_low);
    const f64 max_lvl = as<f64>(num_levels - 1);
    for (usize i = 0; i < npix; ++i) {
        const f64 v = img_col_major[i];
        if (keel::is_nan(v)) {
            q[i] = -1;
            continue;
        }
        const f64 scaled = keel::floor((v - g_low) * scale);
        i32 lvl = 0;
        if (scaled <= 0.0) {
            lvl = 0;
        } else if (scaled >= max_lvl) {
            lvl = num_levels - 1;
        } else {
            lvl = as<i32>(scaled);
        }
        q[i] = lvl;
    }

    for (usize c = 0; c < width; ++c) {
        const i64 c2 = as<i64>(c) + as<i64>(off_c);
        if (c2 < 0 || c2 >= as<i64>(width)) continue;
        for (usize r = 0; r < height; ++r) {
            const i64 r2 = as<i64>(r) + as<i64>(off_r);
            if (r2 < 0 || r2 >= as<i64>(height)) continue;
            const i32 i_lvl = q[r + c * height];
            const i32 j_lvl = q[as<usize>(r2) + as<usize>(c2) * height];
            if (i_lvl < 0 || j_lvl < 0) continue;
            out_glcm_col_major[as<usize>(i_lvl) + as<usize>(j_lvl) * nl] += 1.0;
            if (symmetric) {
                out_glcm_col_major[as<usize>(j_lvl) + as<usize>(i_lvl) * nl] += 1.0;
            }
        }
    }
    return Error::ok();
}

Result<GlcmProps> graycoprops(MatRef<f64> glcm) noexcept {
    if (glcm.empty() || glcm.rows() != glcm.cols()) {
        return ErrorCode::InvalidArgument;
    }
    const usize num_levels = glcm.rows();
    const f64* glcm_col_major = glcm.data();

    f64 total = 0.0;
    for (usize i = 0; i < num_levels * num_levels; ++i) {
        const f64 c = glcm_col_major[i];
        if (!(c >= 0.0) || !keel::is_finite(c)) return ErrorCode::InvalidArgument;
        total += c;
    }
    if (!(total > 0.0)) return ErrorCode::InvalidArgument;

    f64 mu_i = 0.0;
    f64 mu_j = 0.0;
    for (usize j = 0; j < num_levels; ++j) {
        for (usize i = 0; i < num_levels; ++i) {
            const f64 p = glcm_col_major[i + j * num_levels] / total;
            mu_i += as<f64>(i + 1u) * p;
            mu_j += as<f64>(j + 1u) * p;
        }
    }

    f64 var_i = 0.0;
    f64 var_j = 0.0;
    for (usize j = 0; j < num_levels; ++j) {
        for (usize i = 0; i < num_levels; ++i) {
            const f64 p = glcm_col_major[i + j * num_levels] / total;
            const f64 di = as<f64>(i + 1u) - mu_i;
            const f64 dj = as<f64>(j + 1u) - mu_j;
            var_i += di * di * p;
            var_j += dj * dj * p;
        }
    }
    const f64 sigma_i = keel::sqrt(keel::max(0.0, var_i));
    const f64 sigma_j = keel::sqrt(keel::max(0.0, var_j));

    f64 contrast = 0.0;
    f64 energy = 0.0;
    f64 homogeneity = 0.0;
    f64 correlation = 0.0;
    for (usize j = 0; j < num_levels; ++j) {
        for (usize i = 0; i < num_levels; ++i) {
            const f64 p = glcm_col_major[i + j * num_levels] / total;
            const f64 di = as<f64>(i) - as<f64>(j);
            contrast += di * di * p;
            energy += p * p;
            homogeneity += p / (1.0 + keel::abs(di));
            if (sigma_i > 0.0 && sigma_j > 0.0) {
                correlation +=
                    ((as<f64>(i + 1u) - mu_i) * (as<f64>(j + 1u) - mu_j) * p) / (sigma_i * sigma_j);
            }
        }
    }
    if (!(sigma_i > 0.0 && sigma_j > 0.0)) {
        correlation = Limits<f64>::quiet_nan();
    }

    GlcmProps out;
    out.contrast = contrast;
    out.correlation = correlation;
    out.energy = energy;
    out.homogeneity = homogeneity;
    return out;
}

Error graycomatrix_multi(MatRef<f64> img, i32 num_levels, ArrayRef<i32> off_r, ArrayRef<i32> off_c,
                         f64 g_low, f64 g_high, bool symmetric, MutVolRef<f64> out_glcm,
                         MutMatRef<f64> out_si_opt, Allocator* alloc) {
    if (img.empty() || num_levels < 2 || !keel::is_finite(g_low) || !keel::is_finite(g_high) ||
        !(g_high > g_low) || off_r.empty() || off_r.size() != off_c.size()) {
        return Error{ErrorCode::InvalidArgument, 0};
    }
    const usize nl = as<usize>(num_levels);
    const usize noff = off_r.size();
    if (out_glcm.extent(0) != nl || out_glcm.extent(1) != nl || out_glcm.extent(2) != noff) {
        return Error{ErrorCode::InvalidArgument, 0};
    }

    const usize height = img.rows();
    const usize width = img.cols();
    const usize npix = img.size();
    const f64* ip = img.data();
    f64* gp = out_glcm.data();
    const usize slice_sz = nl * nl;
    for (usize i = 0; i < slice_sz * noff; ++i) gp[i] = 0.0;

    ArenaTemp scratch = get_scratch(alloc);
    Array<i32> q(npix, -1, scratch.allocator());
    const f64 scale = as<f64>(num_levels) / (g_high - g_low);
    const f64 max_lvl = as<f64>(num_levels - 1);
    const bool write_si = !out_si_opt.empty() && out_si_opt.rows() == height && out_si_opt.cols() == width;
    f64* sip = write_si ? out_si_opt.data() : nullptr;

    for (usize i = 0; i < npix; ++i) {
        const f64 v = ip[i];
        if (keel::is_nan(v)) {
            q[i] = -1;
            if (sip) sip[i] = Limits<f64>::quiet_nan();
            continue;
        }
        const f64 scaled = keel::floor((v - g_low) * scale);
        i32 lvl = 0;
        if (scaled <= 0.0) lvl = 0;
        else if (scaled >= max_lvl) lvl = num_levels - 1;
        else lvl = as<i32>(scaled);
        q[i] = lvl;
        if (sip) sip[i] = as<f64>(lvl + 1);
    }

    for (usize k = 0; k < noff; ++k) {
        f64* gslice = gp + k * slice_sz;
        const i64 dr = as<i64>(off_r[k]);
        const i64 dc = as<i64>(off_c[k]);
        for (usize c = 0; c < width; ++c) {
            const i64 c2 = as<i64>(c) + dc;
            if (c2 < 0 || c2 >= as<i64>(width)) continue;
            for (usize r = 0; r < height; ++r) {
                const i64 r2 = as<i64>(r) + dr;
                if (r2 < 0 || r2 >= as<i64>(height)) continue;
                const i32 i_lvl = q[r + c * height];
                const i32 j_lvl = q[as<usize>(r2) + as<usize>(c2) * height];
                if (i_lvl < 0 || j_lvl < 0) continue;
                gslice[as<usize>(i_lvl) + as<usize>(j_lvl) * nl] += 1.0;
                if (symmetric) {
                    gslice[as<usize>(j_lvl) + as<usize>(i_lvl) * nl] += 1.0;
                }
            }
        }
    }
    return Error::ok();
}

} // namespace stem::image
