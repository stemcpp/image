// stemcpp/image/src/morph.cpp
// Pure zero-STL 2D/3D morphological operations.

#include "stem/image.h"

#include "bwmorph_luts.h"
#include "image_kernels.h"
#include "keel/algo.h"
#include "keel/arena.h"
#include "keel/array.h"
#include "keel/hash.h"
#include "keel/hash_set.h"
#include "keel/math.h"
#include "keel/memory.h"
#include "keel/static_array.h"
#include "keel/thread_pool.h"

using namespace keel;

namespace stem::image {

namespace {

struct GridPt {
    i32 r = 0;
    i32 c = 0;
    bool operator==(const GridPt& o) const noexcept { return r == o.r && c == o.c; }
    template <typename H>
    friend constexpr void keel_hash(H& h, const GridPt& p) noexcept
    {
        h.add(p.r, p.c);
    }
};

using GridPtSet = HashSet<GridPt>;

void minksum_periodic(GridPtSet& pts, i32 vr, i32 vc, i32 rp, Allocator* alloc) {
    GridPtSet out(alloc);
    for (const GridPt& p : pts) {
        for (i32 j = -rp; j <= rp; ++j) {
            out.insert(GridPt{p.r + j * vr, p.c + j * vc});
        }
    }
    pts = move(out);
}

Result<StrelMask> strel_disk_euclidean(f64 r, Allocator* alloc) {
    const i32 rad = as<i32>(keel::ceil(r));
    const i32 n = 2 * rad + 1;
    const usize nu = as<usize>(n);
    StrelMask out;
    out.rows = nu;
    out.cols = nu;
    out.mask = Array<u8>(nu * nu, u8{0}, alloc);
    const f64 r2 = r * r;
    for (i32 c = 0; c < n; ++c) {
        const f64 dx = as<f64>(c - rad);
        for (i32 r_idx = 0; r_idx < n; ++r_idx) {
            const f64 dy = as<f64>(r_idx - rad);
            if (dy * dy + dx * dx <= r2) {
                out.mask[as<usize>(c) * nu + as<usize>(r_idx)] = 1;
            }
        }
    }
    return out;
}

template <typename T, bool IsErode>
void block_van_herk_typed(const T* in, T* out, i32 n, i32 lo, i32 hi, T pad, T* padded, T* prefix,
                          T* suffix) noexcept {
    if (n <= 0) {
        return;
    }
    auto reduce = [](T a, T b) noexcept -> T { return IsErode ? min(a, b) : max(a, b); };
    const i32 k = hi - lo + 1;
    const i32 m = n + k - 1;
    // Window for output row r spans in[r + lo .. r + hi], which equals padded[r .. r + k - 1]
    // with padded[q] = in[q + lo] when 0 <= q + lo < n, else pad (even when lo > 0 or hi < 0).
    const i32 in_beg = clamp(-lo, i32{0}, m);
    const i32 in_end = clamp(n - lo, in_beg, m);

    for (i32 q = 0; q < in_beg; ++q) {
        padded[q] = pad;
    }
    for (i32 q = in_beg; q < in_end; ++q) {
        padded[q] = in[q + lo];
    }
    for (i32 q = in_end; q < m; ++q) {
        padded[q] = pad;
    }

    for (i32 b = 0; b < m; b += k) {
        const i32 e = min(b + k, m);
        prefix[b] = padded[b];
        for (i32 i = b + 1; i < e; ++i) {
            prefix[i] = reduce(prefix[i - 1], padded[i]);
        }
    }
    for (i32 b = 0; b < m; b += k) {
        const i32 e = min(b + k, m);
        suffix[e - 1] = padded[e - 1];
        for (i32 i = e - 2; i >= b; --i) {
            suffix[i] = reduce(suffix[i + 1], padded[i]);
        }
    }
    for (i32 r = 0; r < n; ++r) {
        out[r] = reduce(suffix[r], prefix[r + k - 1]);
    }
}

struct VanHerkRun {
    i32 lo;
    i32 hi;
    i32 dc_min;
    i32 dc_max;
};

struct VanHerkPlan {
    Array<VanHerkRun> runs;
    Array<i32> col_run;
    Array<i32> col_dc;
    i32 max_k = 1;

    explicit VanHerkPlan(Allocator* a) noexcept
        : runs(a), col_run(a), col_dc(a) {}
};

VanHerkPlan build_van_herk_plan(ArrayRef<u8> se_col_major, i32 sh, i32 sw, i32 half_r,
                                i32 half_c, Allocator* alloc) {
    VanHerkPlan plan(alloc);
    for (i32 kj = 0; kj < sw; ++kj) {
        i32 ki_lo = -1;
        i32 ki_hi = -1;
        for (i32 ki = 0; ki < sh; ++ki) {
            if (se_col_major[as<usize>(kj) * as<usize>(sh) + as<usize>(ki)] != 0) {
                if (ki_lo < 0) {
                    ki_lo = ki;
                }
                ki_hi = ki;
            }
        }
        if (ki_lo < 0) {
            continue;
        }
        const i32 lo = ki_lo - half_r;
        const i32 hi = ki_hi - half_r;
        const i32 dc = kj - half_c;
        i32 rid = -1;
        for (i32 t = 0; t < as<i32>(plan.runs.size()); ++t) {
            if (plan.runs[as<usize>(t)].lo == lo && plan.runs[as<usize>(t)].hi == hi) {
                rid = t;
                break;
            }
        }
        if (rid < 0) {
            rid = as<i32>(plan.runs.size());
            plan.runs.push_back(VanHerkRun{lo, hi, dc, dc});
        } else {
            VanHerkRun& r = plan.runs[as<usize>(rid)];
            r.dc_min = min(r.dc_min, dc);
            r.dc_max = max(r.dc_max, dc);
        }
        plan.col_run.push_back(rid);
        plan.col_dc.push_back(dc);
        plan.max_k = max(plan.max_k, hi - lo + 1);
    }
    return plan;
}

template <typename T, bool IsErode>
void morph_van_herk_tiled(const T* src, T* dst, usize height, usize width, i32 sw,
                          T init_val, const VanHerkPlan& plan, Allocator* alloc) {
    const i32 h = as<i32>(height);
    const i32 w = as<i32>(width);
    const usize n = height * width;
    constexpr i32 kTileCols = 64;
    const usize num_tiles = as<usize>((w + kTileCols - 1) / kTileCols);
    const usize thres = (n >= 16384u && num_tiles > 1u) ? usize{1} : (num_tiles + usize{1});
    const i32 max_span = kTileCols + sw;

    auto run_tiles = [&](usize tb, usize te, Allocator* tile_alloc) {
        ArenaTemp tls = get_scratch(tile_alloc);
        Array<T> buf_p(as<usize>(h + plan.max_k), tls.allocator());
        Array<T> buf_g(as<usize>(h + plan.max_k), tls.allocator());
        Array<T> buf_h(as<usize>(h + plan.max_k), tls.allocator());
        Array<T> vert_tile(as<usize>(max_span) * height, tls.allocator());

        for (usize ti = tb; ti < te; ++ti) {
            const i32 oc_beg = as<i32>(ti) * kTileCols;
            const i32 oc_end = min(w, oc_beg + kTileCols);
            const usize tile_elems = as<usize>(oc_end - oc_beg) * height;
            T* dst_tile = dst + as<usize>(oc_beg) * height;
            for (usize i = 0; i < tile_elems; ++i) {
                dst_tile[i] = init_val;
            }

            for (i32 rid = 0; rid < as<i32>(plan.runs.size()); ++rid) {
                const VanHerkRun& run = plan.runs[as<usize>(rid)];
                const i32 ic_beg = max(i32{0}, oc_beg + run.dc_min);
                const i32 ic_end = min(w, oc_end + run.dc_max);
                if (ic_beg >= ic_end) {
                    continue;
                }
                for (i32 c = ic_beg; c < ic_end; ++c) {
                    block_van_herk_typed<T, IsErode>(
                        src + as<usize>(c) * height,
                        vert_tile.data() + as<usize>(c - ic_beg) * height,
                        h, run.lo, run.hi, init_val,
                        buf_p.data(), buf_g.data(), buf_h.data());
                }
                for (i32 ci = 0; ci < as<i32>(plan.col_run.size()); ++ci) {
                    if (plan.col_run[as<usize>(ci)] != rid) {
                        continue;
                    }
                    const i32 dc = plan.col_dc[as<usize>(ci)];
                    const i32 oc0 = max(oc_beg, -dc);
                    const i32 oc1 = min(oc_end, w - dc);
                    for (i32 oc = oc0; oc < oc1; ++oc) {
                        T* dcol = dst + as<usize>(oc) * height;
                        const T* vcol = vert_tile.data() + as<usize>(oc + dc - ic_beg) * height;
                        if constexpr (IsSame<T, u8>) {
                            if constexpr (IsErode) {
                                detail::min_inplace_u8(dcol, vcol, height);
                            } else {
                                detail::max_inplace_u8(dcol, vcol, height);
                            }
                        } else {
                            for (usize r = 0; r < height; ++r) {
                                if constexpr (IsErode) {
                                    if (vcol[r] < dcol[r]) dcol[r] = vcol[r];
                                } else {
                                    if (vcol[r] > dcol[r]) dcol[r] = vcol[r];
                                }
                            }
                        }
                    }
                }
            }
        }
    };

    if (thres == usize{1}) {
        parallel_for(num_tiles, usize{1}, [&](usize tb, usize te) {
            run_tiles(tb, te, nullptr);
        });
    } else {
        run_tiles(usize{0}, num_tiles, alloc);
    }
}

bool van_herk_eligible(ArrayRef<u8> se_col_major, i32 se_h, i32 se_w, i32 half_r,
                       i32 half_c) noexcept {
    if (half_r < 0 || half_c < 0 || half_r >= se_h || half_c >= se_w) {
        return false;
    }
    if (se_col_major[as<usize>(half_c) * as<usize>(se_h) + as<usize>(half_r)] == 0) {
        return false;
    }
    for (i32 kj = 0; kj < se_w; ++kj) {
        i32 lo = -1;
        i32 hi = -1;
        for (i32 ki = 0; ki < se_h; ++ki) {
            if (se_col_major[as<usize>(kj) * as<usize>(se_h) + as<usize>(ki)] != 0) {
                if (lo < 0) {
                    lo = ki;
                }
                hi = ki;
            }
        }
        for (i32 ki = lo; ki >= 0 && ki <= hi; ++ki) {
            if (se_col_major[as<usize>(kj) * as<usize>(se_h) + as<usize>(ki)] == 0) {
                return false;
            }
        }
    }
    return true;
}

template <bool IsErode>
Error morph_flat_u8_impl(MatRef<u8> src_mat, MatRef<u8> se_mat, MutMatRef<u8> dst_mat,
                         Allocator* alloc) {
    if (src_mat.empty() || se_mat.empty() || dst_mat.rows() != src_mat.rows() ||
        dst_mat.cols() != src_mat.cols()) {
        return Error{ErrorCode::InvalidArgument, 0};
    }
    const usize height = src_mat.rows();
    const usize width = src_mat.cols();
    const usize se_h = se_mat.rows();
    const usize se_w = se_mat.cols();
    const usize n = src_mat.size();
    const ArrayRef<u8> src_col_major(src_mat.data(), n);
    const ArrayRef<u8> se_col_major(se_mat.data(), se_mat.size());
    MutArrayRef<u8> dst_col_major(dst_mat.data(), n);

    const i32 h = as<i32>(height);
    const i32 w = as<i32>(width);
    const i32 sh = as<i32>(se_h);
    const i32 sw = as<i32>(se_w);
    const i32 half_r = sh / 2;
    const i32 half_c = sw / 2;
    const u8* src = src_col_major.data();
    u8* dst = dst_col_major.data();

    ArenaTemp scratch = get_scratch(alloc);
    Array<u8> src_copy(scratch.allocator());
    if (src == dst) {
        src_copy.resize(n);
        for (usize i = 0; i < n; ++i) {
            src_copy[i] = src[i];
        }
        src = src_copy.data();
    }

    if (van_herk_eligible(se_col_major, sh, sw, half_r, half_c)) {
        const u8 init_val = IsErode ? u8{255} : u8{0};
        const VanHerkPlan plan = build_van_herk_plan(se_col_major, sh, sw, half_r, half_c, scratch.allocator());
        morph_van_herk_tiled<u8, IsErode>(src, dst, height, width, sw, init_val, plan, scratch.allocator());
        return Error::ok();
    }

    struct Off {
        i32 dr;
        i32 dc;
    };
    Array<Off> off(scratch.allocator());
    off.reserve(se_h * se_w);
    i32 dr_min = 0;
    i32 dr_max = 0;
    i32 dc_min = 0;
    i32 dc_max = 0;
    for (i32 kj = 0; kj < sw; ++kj) {
        for (i32 ki = 0; ki < sh; ++ki) {
            if (se_col_major[as<usize>(kj) * as<usize>(sh) + as<usize>(ki)] != 0) {
                const i32 dr = ki - half_r;
                const i32 dc = kj - half_c;
                off.push_back(Off{dr, dc});
                dr_min = min(dr_min, dr);
                dr_max = max(dr_max, dr);
                dc_min = min(dc_min, dc);
                dc_max = max(dc_max, dc);
            }
        }
    }
    if (off.empty()) {
        for (usize i = 0; i < n; ++i) {
            dst[i] = 0;
        }
        return Error::ok();
    }

    const i32 ir0 = max(0, -dr_min);
    const i32 ir1 = min(h, h - dr_max);
    const i32 ic0 = max(0, -dc_min);
    const i32 ic1 = min(w, w - dc_max);
    const u8 init_val = IsErode ? u8{255} : u8{0};

    if (ir1 > ir0 && ic1 > ic0) {
        const usize interior_rows = as<usize>(ir1 - ir0);
        for (i32 oc = ic0; oc < ic1; ++oc) {
            u8* dcol = dst + as<usize>(oc) * height;
            for (i32 r = ir0; r < ir1; ++r) {
                dcol[r] = init_val;
            }
            for (const Off& o : off) {
                const u8* scol = src + as<usize>(oc + o.dc) * height + o.dr;
                if constexpr (IsErode) {
                    detail::min_inplace_u8(dcol + ir0, scol + ir0, interior_rows);
                } else {
                    detail::max_inplace_u8(dcol + ir0, scol + ir0, interior_rows);
                }
            }
        }
    }

    for (i32 oc = 0; oc < w; ++oc) {
        const bool col_interior = (oc >= ic0 && oc < ic1);
        for (i32 orow = 0; orow < h; ++orow) {
            if (col_interior && orow >= ir0 && orow < ir1) {
                continue;
            }
            i32 best = 0;
            bool covered = false;
            for (const Off& o : off) {
                const i32 rc = oc + o.dc;
                const i32 rr = orow + o.dr;
                if (rc < 0 || rc >= w || rr < 0 || rr >= h) {
                    continue;
                }
                const i32 v = as<i32>(src[as<usize>(rc) * height + as<usize>(rr)]);
                if (!covered) {
                    best = v;
                    covered = true;
                } else if constexpr (IsErode) {
                    if (v < best) {
                        best = v;
                    }
                } else {
                    if (v > best) {
                        best = v;
                    }
                }
            }
            dst[as<usize>(oc) * height + as<usize>(orow)] = as<u8>(covered ? best : 0);
        }
    }
    return Error::ok();
}

template <bool IsErode>
Error morph_flat_f64_impl(MatRef<f64> src_mat, MatRef<u8> se_mat, MutMatRef<f64> dst_mat) {
    if (src_mat.empty() || se_mat.empty() || dst_mat.rows() != src_mat.rows() ||
        dst_mat.cols() != src_mat.cols()) {
        return Error{ErrorCode::InvalidArgument, 0};
    }
    const usize height = src_mat.rows();
    const usize width = src_mat.cols();
    const usize se_h = se_mat.rows();
    const usize se_w = se_mat.cols();
    const usize n = src_mat.size();
    const ArrayRef<u8> se_col_major(se_mat.data(), se_mat.size());
    const f64* src = src_mat.data();
    f64* dst = dst_mat.data();

    ArenaTemp scratch = get_scratch(nullptr);
    Array<f64> src_copy(scratch.allocator());
    if (src == dst) {
        src_copy.resize_uninit(n);
        for (usize i = 0; i < n; ++i) src_copy[i] = src[i];
        src = src_copy.data();
    }

    const i32 h = as<i32>(height);
    const i32 w = as<i32>(width);
    const i32 sh = as<i32>(se_h);
    const i32 sw = as<i32>(se_w);
    const i32 half_r = sh / 2;
    const i32 half_c = sw / 2;

    bool has_nan = false;
    for (usize i = 0; i < n; ++i) {
        if (is_nan(src[i])) {
            has_nan = true;
            break;
        }
    }

    if (!has_nan && van_herk_eligible(se_col_major, sh, sw, half_r, half_c)) {
        const f64 init_val = IsErode ? Limits<f64>::infinity() : -Limits<f64>::infinity();
        const VanHerkPlan plan = build_van_herk_plan(se_col_major, sh, sw, half_r, half_c, scratch.allocator());
        morph_van_herk_tiled<f64, IsErode>(src, dst, height, width, sw, init_val, plan, scratch.allocator());
        return Error::ok();
    }

    struct Off {
        i32 dr;
        i32 dc;
    };
    Array<Off> off(scratch.allocator());
    off.reserve(se_h * se_w);
    for (i32 kj = 0; kj < sw; ++kj) {
        for (i32 ki = 0; ki < sh; ++ki) {
            if (se_col_major[as<usize>(kj) * as<usize>(sh) + as<usize>(ki)] != 0) {
                off.push_back(Off{ki - half_r, kj - half_c});
            }
        }
    }
    if (off.empty()) {
        for (usize i = 0; i < n; ++i) {
            dst[i] = 0.0;
        }
        return Error::ok();
    }

    const f64 qnan = Limits<f64>::quiet_nan();
    const usize thres = (n >= 16384u && width > 1u) ? usize{1} : (width + usize{1});
    parallel_for(width, thres, [&](usize cb, usize ce) noexcept {
        for (usize oc_u = cb; oc_u < ce; ++oc_u) {
            const i32 oc = as<i32>(oc_u);
            f64* dcol = dst + oc_u * height;
            for (i32 orow = 0; orow < h; ++orow) {
                f64 best = 0.0;
                bool covered = false;
                bool any_nan = false;
                for (const Off& o : off) {
                    const i32 c_in = oc + o.dc;
                    const i32 r_in = orow + o.dr;
                    if (c_in < 0 || c_in >= w || r_in < 0 || r_in >= h) {
                        continue;
                    }
                    const f64 v = src[as<usize>(c_in) * height + as<usize>(r_in)];
                    if (is_nan(v)) {
                        any_nan = true;
                        continue;
                    }
                    if (!covered) {
                        best = v;
                        covered = true;
                    } else if constexpr (IsErode) {
                        if (v < best) best = v;
                    } else {
                        if (v > best) best = v;
                    }
                }
                dcol[orow] = covered ? best : (any_nan ? qnan : 0.0);
            }
        }
    });
    return Error::ok();
}

using Lut512 = StaticArray<u8, 512>;

void bwlookup3x3_u8(const u8* src, u8* dst, usize rows, usize cols, const Lut512& lut) noexcept {
    if (rows == 0 || cols == 0) {
        return;
    }
    const isize rs = as<isize>(rows);
    const isize cs = as<isize>(cols);
    for (isize c = 0; c < cs; ++c) {
        for (isize r = 0; r < rs; ++r) {
            u32 idx = 0;
            for (isize dc = -1; dc <= 1; ++dc) {
                const isize cc = c + dc;
                if (cc < 0 || cc >= cs) {
                    continue;
                }
                const isize col_base = cc * rs;
                for (isize dr = -1; dr <= 1; ++dr) {
                    const isize rr = r + dr;
                    if (rr < 0 || rr >= rs) {
                        continue;
                    }
                    if (src[col_base + rr] != 0) {
                        const u32 k = as<u32>((dr + 1) + (dc + 1) * 3);
                        idx |= (u32{1} << k);
                    }
                }
            }
            dst[c * rs + r] = lut[idx];
        }
    }
}

void bool_and(const u8* a, const u8* b, u8* out, usize n) noexcept {
    for (usize i = 0; i < n; ++i) {
        out[i] = (a[i] != 0 && b[i] != 0) ? u8{1} : u8{0};
    }
}

void bool_not(const u8* a, u8* out, usize n) noexcept {
    for (usize i = 0; i < n; ++i) {
        out[i] = (a[i] != 0) ? u8{0} : u8{1};
    }
}

void bool_and_not(const u8* a, const u8* b, u8* out, usize n) noexcept {
    for (usize i = 0; i < n; ++i) {
        out[i] = (a[i] != 0 && b[i] == 0) ? u8{1} : u8{0};
    }
}

bool bool_equal(const u8* a, const u8* b, usize n) noexcept {
    for (usize i = 0; i < n; ++i) {
        if ((a[i] != 0) != (b[i] != 0)) {
            return false;
        }
    }
    return true;
}

bool any_set(const u8* a, usize n) noexcept {
    for (usize i = 0; i < n; ++i) {
        if (a[i] != 0) {
            return true;
        }
    }
    return false;
}

void op_open(u8* bw, usize rows, usize cols, u8* tmp) noexcept {
    bwlookup3x3_u8(bw, tmp, rows, cols, detail::luterode);
    bwlookup3x3_u8(tmp, bw, rows, cols, detail::lutdilate);
}

void op_close(u8* bw, usize rows, usize cols, u8* tmp) noexcept {
    bwlookup3x3_u8(bw, tmp, rows, cols, detail::lutdilate);
    bwlookup3x3_u8(tmp, bw, rows, cols, detail::luterode);
}

void op_shrink(u8* bw, usize rows, usize cols, u8* m, u8* cand) noexcept {
    static constexpr i32 kROff[4] = {0, 1, 1, 0};
    static constexpr i32 kCOff[4] = {0, 1, 0, 1};
    for (i32 s = 0; s < 4; ++s) {
        bwlookup3x3_u8(bw, m, rows, cols, detail::lutshrink);
        bool_and_not(bw, m, cand, rows * cols);
        const usize r_off = as<usize>(kROff[s]);
        const usize c_off = as<usize>(kCOff[s]);
        for (usize c = c_off; c < cols; c += 2) {
            const usize col_base = c * rows;
            for (usize r = r_off; r < rows; r += 2) {
                bw[col_base + r] = cand[col_base + r];
            }
        }
    }
}

void op_spur(u8* bw, usize rows, usize cols, u8* end_points, u8* e, u8* t) noexcept {
    const usize n = rows * cols;
    bool_not(bw, bw, n);
    bwlookup3x3_u8(bw, end_points, rows, cols, detail::lutspur);

    static constexpr i32 kROff[4] = {0, 1, 0, 1};
    static constexpr i32 kCOff[4] = {0, 0, 1, 1};

    for (i32 s = 0; s < 4; ++s) {
        const u8* field_src = nullptr;
        if (s == 0) {
            field_src = end_points;
        } else {
            bwlookup3x3_u8(bw, e, rows, cols, detail::lutspur);
            bool_and(e, end_points, t, n);
            field_src = t;
        }
        const usize r_off = as<usize>(kROff[s]);
        const usize c_off = as<usize>(kCOff[s]);
        for (usize c = c_off; c < cols; c += 2) {
            const usize col_base = c * rows;
            for (usize r = r_off; r < rows; r += 2) {
                const usize idx = col_base + r;
                bw[idx] = ((bw[idx] != 0) != (field_src[idx] != 0)) ? u8{1} : u8{0};
            }
        }
    }
    bool_not(bw, bw, n);
}

void op_thicken(u8* bw, usize rows, usize cols, Allocator* alloc) {
    const usize n = rows * cols;
    {
        Array<u8> iso(n, alloc);
        bwlookup3x3_u8(bw, iso.data(), rows, cols, detail::lutiso);
        if (any_set(iso.data(), n)) {
            Array<u8> grow(n, alloc);
            Array<u8> one_nbr(n, alloc);
            bwlookup3x3_u8(iso.data(), grow.data(), rows, cols, detail::lutdilate);
            bwlookup3x3_u8(bw, one_nbr.data(), rows, cols, detail::lutsingle);
            for (usize i = 0; i < n; ++i) {
                if (one_nbr[i] != 0 && grow[i] != 0) {
                    bw[i] = 1;
                }
            }
        }
    }

    const usize pr = rows + 4;
    const usize pc = cols + 4;
    const usize pn = pr * pc;
    Array<u8> c(pn, u8{1}, alloc);
    for (usize cc = 0; cc < cols; ++cc) {
        const usize src_base = cc * rows;
        const usize dst_base = (cc + 2) * pr + 2;
        for (usize rr = 0; rr < rows; ++rr) {
            c[dst_base + rr] = (bw[src_base + rr] != 0) ? u8{0} : u8{1};
        }
    }

    Array<u8> c1(pn, alloc);
    Array<u8> c2(pn, alloc);
    Array<u8> d(pn, alloc);
    bwlookup3x3_u8(c.data(), c1.data(), pr, pc, detail::lutthin1);
    bwlookup3x3_u8(c1.data(), c2.data(), pr, pc, detail::lutthin2);
    bwlookup3x3_u8(c2.data(), d.data(), pr, pc, detail::lutdiag);

    for (usize i = 0; i < pn; ++i) {
        const bool keep = (c[i] != 0) && (c2[i] == 0) && (d[i] != 0);
        c[i] = (keep || c2[i] != 0) ? u8{1} : u8{0};
    }

    for (usize cc = 0; cc < pc; ++cc) {
        const usize col_base = cc * pr;
        c[col_base + 0] = 1;
        c[col_base + 1] = 1;
        c[col_base + (pr - 2)] = 1;
        c[col_base + (pr - 1)] = 1;
    }
    for (usize rr = 0; rr < pr; ++rr) {
        c[0 * pr + rr] = 1;
        c[1 * pr + rr] = 1;
        c[(pc - 2) * pr + rr] = 1;
        c[(pc - 1) * pr + rr] = 1;
    }

    for (usize cc = 0; cc < cols; ++cc) {
        const usize src_base = (cc + 2) * pr + 2;
        const usize dst_base = cc * rows;
        for (usize rr = 0; rr < rows; ++rr) {
            bw[dst_base + rr] = (c[src_base + rr] != 0) ? u8{0} : u8{1};
        }
    }
}

void op_branchpoints(u8* bw, usize rows, usize cols, Allocator* alloc) {
    const usize n = rows * cols;
    Array<u8> cset(n, alloc);
    Array<u8> bset(n, alloc);
    bwlookup3x3_u8(bw, cset.data(), rows, cols, detail::lutbranchpoints);
    bwlookup3x3_u8(bw, bset.data(), rows, cols, detail::lutbackcount4);

    Array<u8> fc(n, alloc);
    Array<u8> vp(n, alloc);
    Array<u8> vq(n, alloc);
    for (usize i = 0; i < n; ++i) {
        const u32 b = as<u32>(bset[i]);
        const bool not_e = (b != 1u);
        fc[i] = (not_e && cset[i] != 0) ? u8{1} : u8{0};
        vp[i] = (not_e && b == 2u) ? u8{1} : u8{0};
        vq[i] = (not_e && b > 2u) ? u8{1} : u8{0};
    }

    Array<u8> dset(n, alloc);
    bwlookup3x3_u8(vq.data(), dset.data(), rows, cols, detail::lutdilate);

    for (usize i = 0; i < n; ++i) {
        const bool m = (fc[i] != 0) && (vp[i] != 0) && (dset[i] != 0);
        bw[i] = (fc[i] != 0 && !m) ? u8{1} : u8{0};
    }
}

bool run_bwmorph_pass(BwmorphOp op, u8* bw, usize rows, usize cols, u8* tmp, Allocator* alloc) {
    const usize n = rows * cols;
    const Lut512* single = nullptr;
    switch (op) {
        case BwmorphOp::Dilate: single = &detail::lutdilate; break;
        case BwmorphOp::Erode: single = &detail::luterode; break;
        case BwmorphOp::Bridge: single = &detail::lutbridge; break;
        case BwmorphOp::Clean: single = &detail::lutclean; break;
        case BwmorphOp::Diag: single = &detail::lutdiag; break;
        case BwmorphOp::Endpoints: single = &detail::lutendpoints; break;
        case BwmorphOp::Fatten: single = &detail::lutfatten; break;
        case BwmorphOp::Fill: single = &detail::lutfill; break;
        case BwmorphOp::Hbreak: single = &detail::luthbreak; break;
        case BwmorphOp::Majority: single = &detail::lutmajority; break;
        case BwmorphOp::Perim4: single = &detail::lutper4; break;
        case BwmorphOp::Perim8: single = &detail::lutper8; break;
        case BwmorphOp::Remove: single = &detail::lutremove; break;
        default: break;
    }
    if (single != nullptr) {
        bwlookup3x3_u8(bw, tmp, rows, cols, *single);
        for (usize i = 0; i < n; ++i) {
            bw[i] = tmp[i];
        }
        return true;
    }

    switch (op) {
        case BwmorphOp::Open:
            op_open(bw, rows, cols, tmp);
            return true;
        case BwmorphOp::Close:
            op_close(bw, rows, cols, tmp);
            return true;
        case BwmorphOp::Bothat: {
            Array<u8> closed(ArrayRef<u8>(bw, n), alloc);
            Array<u8> ctmp(n, alloc);
            op_close(closed.data(), rows, cols, ctmp.data());
            bool_and_not(closed.data(), bw, bw, n);
            return true;
        }
        case BwmorphOp::Tophat: {
            Array<u8> opened(ArrayRef<u8>(bw, n), alloc);
            Array<u8> otmp(n, alloc);
            op_open(opened.data(), rows, cols, otmp.data());
            bool_and_not(bw, opened.data(), bw, n);
            return true;
        }
        case BwmorphOp::Thin:
            bwlookup3x3_u8(bw, tmp, rows, cols, detail::lutthin1);
            bwlookup3x3_u8(tmp, bw, rows, cols, detail::lutthin2);
            return true;
        case BwmorphOp::Skel: {
            static const Lut512* const kSkel[8] = {
                &detail::lutskel1, &detail::lutskel2, &detail::lutskel3, &detail::lutskel4,
                &detail::lutskel5, &detail::lutskel6, &detail::lutskel7, &detail::lutskel8,
            };
            for (i32 k = 0; k < 8; ++k) {
                bwlookup3x3_u8(bw, tmp, rows, cols, *kSkel[k]);
                for (usize i = 0; i < n; ++i) {
                    bw[i] = tmp[i];
                }
            }
            return true;
        }
        case BwmorphOp::Shrink: {
            Array<u8> m(n, alloc);
            Array<u8> cand(n, alloc);
            op_shrink(bw, rows, cols, m.data(), cand.data());
            return true;
        }
        case BwmorphOp::Spur: {
            Array<u8> end_points(n, alloc);
            Array<u8> e(n, alloc);
            Array<u8> t(n, alloc);
            op_spur(bw, rows, cols, end_points.data(), e.data(), t.data());
            return true;
        }
        case BwmorphOp::Thicken:
            op_thicken(bw, rows, cols, alloc);
            return true;
        case BwmorphOp::Branchpoints:
            op_branchpoints(bw, rows, cols, alloc);
            return true;
        default:
            return false;
    }
}

} // namespace

Result<StrelMask> strel_square(i32 n, Allocator* alloc) {
    if (n < 1) {
        n = 1;
    }
    const usize nu = as<usize>(n);
    StrelMask out;
    out.rows = nu;
    out.cols = nu;
    out.mask = Array<u8>(nu * nu, u8{1}, alloc);
    return out;
}

Result<StrelMask> strel_rect(i32 rows, i32 cols, Allocator* alloc) {
    if (rows < 1) {
        rows = 1;
    }
    if (cols < 1) {
        cols = 1;
    }
    const usize ru = as<usize>(rows);
    const usize cu = as<usize>(cols);
    StrelMask out;
    out.rows = ru;
    out.cols = cu;
    out.mask = Array<u8>(ru * cu, u8{1}, alloc);
    return out;
}

Result<StrelMask> strel_diamond(i32 radius, Allocator* alloc) {
    if (radius < 1) {
        radius = 1;
    }
    const i32 n = 2 * radius + 1;
    const usize nu = as<usize>(n);
    StrelMask out;
    out.rows = nu;
    out.cols = nu;
    out.mask = Array<u8>(nu * nu, u8{0}, alloc);
    for (i32 c = 0; c < n; ++c) {
        for (i32 r = 0; r < n; ++r) {
            if (abs(r - radius) + abs(c - radius) <= radius) {
                out.mask[as<usize>(c) * nu + as<usize>(r)] = 1;
            }
        }
    }
    return out;
}

Result<StrelMask> strel_disk(f64 radius, i32 n_periodic, Allocator* alloc) {
    if (!is_finite(radius) || radius > 1e5) {
        return ErrorCode::InvalidArgument;
    }
    if (radius < 1.0) {
        radius = 1.0;
    }
    const i32 r = as<i32>(keel::round(radius));
    if (r < 3 || (n_periodic != 4 && n_periodic != 6 && n_periodic != 8)) {
        return strel_disk_euclidean(radius, alloc);
    }

    struct Vec2 {
        i32 dr;
        i32 dc;
    };
    static constexpr Vec2 kB4[4] = {{1, 0}, {1, 1}, {0, 1}, {-1, 1}};
    static constexpr Vec2 kB6[6] = {{1, 0}, {1, 2}, {2, 1}, {0, 1}, {-1, 2}, {-2, 1}};
    static constexpr Vec2 kB8[8] = {{1, 0}, {2, 1},  {1, 1},  {1, 2},
                                    {0, 1}, {-1, 2}, {-1, 1}, {-2, 1}};
    const Vec2* basis = kB4;
    i32 nb = 4;
    if (n_periodic == 6) {
        basis = kB6;
        nb = 6;
    } else if (n_periodic == 8) {
        basis = kB8;
        nb = 8;
    }

    const f64 theta = keel::kPi / (2.0 * as<f64>(n_periodic));
    const f64 k = 2.0 * as<f64>(r) / (1.0 / keel::tan(theta) + 1.0 / keel::sin(theta));

    ArenaTemp scratch = get_scratch(alloc);
    GridPtSet pts(scratch.allocator());
    pts.insert(GridPt{0, 0});
    for (i32 q = 0; q < nb; ++q) {
        const i32 vr = basis[q].dr;
        const i32 vc = basis[q].dc;
        const f64 norm = keel::hypot(as<f64>(vr), as<f64>(vc));
        const i32 rp = as<i32>(keel::floor(k / norm));
        minksum_periodic(pts, vr, vc, rp, scratch.allocator());
    }

    i32 max_row = 0;
    for (const GridPt& p : pts) {
        max_row = max(max_row, abs(p.r));
    }
    const i32 radial_diff = r - max_row;
    const i32 len = 2 * (radial_diff - 1) + 1;
    if (len >= 3) {
        const i32 half = (len - 1) / 2;
        minksum_periodic(pts, 0, 1, half, scratch.allocator());
        minksum_periodic(pts, 1, 0, half, scratch.allocator());
    }

    i32 rad_r = 0;
    i32 rad_c = 0;
    for (const GridPt& p : pts) {
        rad_r = max(rad_r, abs(p.r));
        rad_c = max(rad_c, abs(p.c));
    }
    const usize h = as<usize>(2 * rad_r + 1);
    const usize w = as<usize>(2 * rad_c + 1);
    StrelMask out;
    out.rows = h;
    out.cols = w;
    out.mask = Array<u8>(h * w, u8{0}, alloc);
    for (const GridPt& p : pts) {
        const usize pr = as<usize>(p.r + rad_r);
        const usize pc = as<usize>(p.c + rad_c);
        out.mask[pc * h + pr] = 1;
    }
    return out;
}

Result<StrelMask> strel_line(f64 length, f64 theta_deg, Allocator* alloc) {
    if (!is_finite(length) || !is_finite(theta_deg) || length > 1e5) {
        return ErrorCode::InvalidArgument;
    }
    if (length < 1.0) {
        length = 1.0;
    }
    const f64 th = theta_deg * keel::kPi / 180.0;
    const i32 x = as<i32>(keel::round((length - 1.0) * 0.5 * keel::cos(th)));
    const i32 y = -as<i32>(keel::round((length - 1.0) * 0.5 * keel::sin(th)));
    const i32 ax = abs(x);
    const i32 ay = abs(y);
    const i32 h = 2 * ay + 1;
    const i32 w = 2 * ax + 1;
    const usize hu = as<usize>(h);
    const usize wu = as<usize>(w);
    StrelMask out;
    out.rows = hu;
    out.cols = wu;
    out.pages = 1;
    out.mask = Array<u8>(hu * wu, u8{0}, alloc);

    i32 r = ay - y;
    i32 c = ax - x;
    const i32 r1 = ay + y;
    const i32 c1 = ax + x;
    const i32 dr = abs(r1 - r);
    const i32 dc = abs(c1 - c);
    const i32 sr = (r < r1) ? 1 : -1;
    const i32 sc = (c < c1) ? 1 : -1;
    i32 err = dc - dr;
    for (;;) {
        if (r >= 0 && r < h && c >= 0 && c < w) {
            out.mask[as<usize>(c) * hu + as<usize>(r)] = 1;
        }
        if (r == r1 && c == c1) break;
        const i32 e2 = 2 * err;
        if (e2 > -dr) {
            err -= dr;
            c += sc;
        }
        if (e2 < dc) {
            err += dc;
            r += sr;
        }
    }
    return out;
}

Result<StrelMask> strel_octagon(i32 radius, Allocator* alloc) {
    if (radius < 0 || (radius % 3) != 0 || radius > 10000) {
        return ErrorCode::InvalidArgument;
    }
    const i32 n = 2 * radius + 1;
    const usize nu = as<usize>(n);
    const i32 diag_limit = radius + radius / 3;
    StrelMask out;
    out.rows = nu;
    out.cols = nu;
    out.pages = 1;
    out.mask = Array<u8>(nu * nu, u8{0}, alloc);
    for (i32 c = 0; c < n; ++c) {
        const i32 dc = abs(c - radius);
        for (i32 r = 0; r < n; ++r) {
            const i32 dr = abs(r - radius);
            if (dr + dc <= diag_limit) {
                out.mask[as<usize>(c) * nu + as<usize>(r)] = 1;
            }
        }
    }
    return out;
}

Result<StrelMask> strel_sphere(i32 radius, Allocator* alloc) {
    if (radius < 0 || radius > 1000) {
        return ErrorCode::InvalidArgument;
    }
    const i32 n = 2 * radius + 1;
    const usize nu = as<usize>(n);
    const i64 r2 = as<i64>(radius) * as<i64>(radius);
    StrelMask out;
    out.rows = nu;
    out.cols = nu;
    out.pages = nu;
    out.mask = Array<u8>(nu * nu * nu, u8{0}, alloc);
    for (i32 p = 0; p < n; ++p) {
        const i64 dp = as<i64>(p - radius);
        for (i32 c = 0; c < n; ++c) {
            const i64 dc = as<i64>(c - radius);
            for (i32 r = 0; r < n; ++r) {
                const i64 dr = as<i64>(r - radius);
                if (dr * dr + dc * dc + dp * dp <= r2) {
                    out.mask[(as<usize>(p) * nu + as<usize>(c)) * nu + as<usize>(r)] = 1;
                }
            }
        }
    }
    return out;
}

Result<StrelMask> strel_cube(i32 width, Allocator* alloc) {
    return strel_cuboid(width, width, width, alloc);
}

Result<StrelMask> strel_cuboid(i32 rows, i32 cols, i32 pages, Allocator* alloc) {
    if (rows < 0 || cols < 0 || pages < 0) {
        return ErrorCode::InvalidArgument;
    }
    if (rows < 1) rows = 1;
    if (cols < 1) cols = 1;
    if (pages < 1) pages = 1;
    const usize ru = as<usize>(rows);
    const usize cu = as<usize>(cols);
    const usize pu = as<usize>(pages);
    StrelMask out;
    out.rows = ru;
    out.cols = cu;
    out.pages = pu;
    out.mask = Array<u8>(ru * cu * pu, u8{1}, alloc);
    return out;
}

Error morph_erode(MatRef<u8> src, MatRef<u8> se, MutMatRef<u8> dst, Allocator* alloc) {
    return morph_flat_u8_impl<true>(src, se, dst, alloc);
}

Error morph_dilate(MatRef<u8> src, MatRef<u8> se, MutMatRef<u8> dst, Allocator* alloc) {
    return morph_flat_u8_impl<false>(src, se, dst, alloc);
}

template <bool IsErode>
void reduce_shift_down_u64(u64* buf, usize nw, usize shift, u64 fill_w) noexcept {
    const usize ws = shift / usize{64};
    const u32 bs = as<u32>(shift & usize{63});
    if (bs == u32{0}) {
        for (usize i = 0; i < nw; ++i) {
            const u64 v = (i + ws < nw) ? buf[i + ws] : fill_w;
            if constexpr (IsErode) {
                buf[i] &= v;
            } else {
                buf[i] |= v;
            }
        }
        return;
    }
    const u32 inv_bs = u32{64} - bs;
    for (usize i = 0; i < nw; ++i) {
        const u64 w0 = (i + ws < nw) ? buf[i + ws] : fill_w;
        const u64 w1 = (i + ws + usize{1} < nw) ? buf[i + ws + usize{1}] : fill_w;
        const u64 v = (w0 >> bs) | (w1 << inv_bs);
        if constexpr (IsErode) {
            buf[i] &= v;
        } else {
            buf[i] |= v;
        }
    }
}

template <bool IsErode>
Error morph_binary_impl(MatRef<u8> src_mat, MatRef<u8> se_mat, MutMatRef<u8> dst_mat,
                        Allocator* alloc) {
    if (src_mat.empty() || se_mat.empty() || dst_mat.rows() != src_mat.rows() ||
        dst_mat.cols() != src_mat.cols()) {
        return Error{ErrorCode::InvalidArgument, 0};
    }
    const usize height = src_mat.rows();
    const usize width = src_mat.cols();
    const usize se_h = se_mat.rows();
    const usize se_w = se_mat.cols();
    const usize n = src_mat.size();
    const ArrayRef<u8> se_col_major(se_mat.data(), se_mat.size());

    const i32 w = as<i32>(width);
    const i32 sh = as<i32>(se_h);
    const i32 sw = as<i32>(se_w);
    const i32 half_r = sh / 2;
    const i32 half_c = sw / 2;
    const u8* src = src_mat.data();
    u8* dst = dst_mat.data();

    ArenaTemp scratch = get_scratch(alloc);
    if (!van_herk_eligible(se_col_major, sh, sw, half_r, half_c)) {
        Array<u8> norm_src(n, scratch.allocator());
        for (usize i = 0; i < n; ++i) {
            norm_src[i] = (src[i] != u8{0}) ? u8{1} : u8{0};
        }
        return morph_flat_u8_impl<IsErode>(MatRef<u8>(norm_src.as_ref(), height, width), se_mat,
                                           dst_mat, scratch.allocator());
    }

    struct Run {
        i32 lo;
        i32 hi;
    };
    Array<Run> runs(scratch.allocator());
    Array<i32> col_run(scratch.allocator());
    Array<i32> col_dc(scratch.allocator());
    i32 min_lo = 0;
    i32 max_hi = 0;
    for (i32 kj = 0; kj < sw; ++kj) {
        i32 ki_lo = -1;
        i32 ki_hi = -1;
        for (i32 ki = 0; ki < sh; ++ki) {
            if (se_col_major[as<usize>(kj) * as<usize>(sh) + as<usize>(ki)] != u8{0}) {
                if (ki_lo < 0) {
                    ki_lo = ki;
                }
                ki_hi = ki;
            }
        }
        if (ki_lo < 0) {
            continue;
        }
        const i32 lo = ki_lo - half_r;
        const i32 hi = ki_hi - half_r;
        min_lo = min(min_lo, lo);
        max_hi = max(max_hi, hi);
        i32 rid = -1;
        for (i32 t = 0; t < as<i32>(runs.size()); ++t) {
            if (runs[as<usize>(t)].lo == lo && runs[as<usize>(t)].hi == hi) {
                rid = t;
                break;
            }
        }
        if (rid < 0) {
            rid = as<i32>(runs.size());
            runs.push_back(Run{lo, hi});
        }
        col_run.push_back(rid);
        col_dc.push_back(kj - half_c);
    }

    const usize words_per_col = (height + usize{63}) / usize{64};
    const usize top_pad_words =
        (min_lo < 0) ? ((as<usize>(-min_lo) + usize{63}) / usize{64}) : usize{0};
    const usize bot_pad_words =
        (max_hi > 0) ? ((as<usize>(max_hi) + usize{63}) / usize{64}) : usize{0};
    const usize padded_words_per_col = top_pad_words + words_per_col + bot_pad_words;
    const u64 pad_word = IsErode ? Limits<u64>::kMax : u64{0};
    const u32 rem_bits = as<u32>(height & usize{63});
    const u64 tail_mask = (rem_bits == u32{0}) ? Limits<u64>::kMax : low_bits_mask<u64>(rem_bits);

    Array<u64> src_packed(width * padded_words_per_col, pad_word, scratch.allocator());
    for (i32 c = 0; c < w; ++c) {
        const u8* scol = src + as<usize>(c) * height;
        u64* pcol = src_packed.data() + as<usize>(c) * padded_words_per_col + top_pad_words;
        for (usize wi = 0; wi < words_per_col; ++wi) {
            const usize r_base = wi * usize{64};
            const usize avail = min(usize{64}, height - r_base);
            u64 wv = (avail < usize{64} && IsErode) ? (Limits<u64>::kMax & ~tail_mask) : u64{0};
            for (usize b = 0; b < avail; ++b) {
                if (scol[r_base + b] != u8{0}) {
                    wv |= (u64{1} << b);
                }
            }
            pcol[wi] = wv;
        }
    }

    Array<u64> dst_packed(width * words_per_col, pad_word, scratch.allocator());
    Array<u64> vert_packed(width * words_per_col, scratch.allocator());
    Array<u64> col_buf(padded_words_per_col, scratch.allocator());

    for (i32 rid = 0; rid < as<i32>(runs.size()); ++rid) {
        const i32 lo = runs[as<usize>(rid)].lo;
        const i32 hi = runs[as<usize>(rid)].hi;
        const usize k = as<usize>(hi - lo + 1);
        const usize start_bit = as<usize>(as<isize>(top_pad_words * usize{64}) + as<isize>(lo));
        const usize start_word = start_bit / usize{64};
        const u32 start_rem = as<u32>(start_bit & usize{63});
        const u32 inv_rem = (start_rem == u32{0}) ? u32{0} : (u32{64} - start_rem);

        for (i32 c = 0; c < w; ++c) {
            const u64* scol = src_packed.data() + as<usize>(c) * padded_words_per_col;
            u64* cb = col_buf.data();
            mem_copy(cb, scol, padded_words_per_col * sizeof(u64));

            usize step = usize{1};
            while (step * usize{2} <= k) {
                reduce_shift_down_u64<IsErode>(cb, padded_words_per_col, step, pad_word);
                step *= usize{2};
            }
            if (step < k) {
                reduce_shift_down_u64<IsErode>(cb, padded_words_per_col, k - step, pad_word);
            }

            u64* vcol = vert_packed.data() + as<usize>(c) * words_per_col;
            if (start_rem == u32{0}) {
                mem_copy(vcol, cb + start_word, words_per_col * sizeof(u64));
            } else {
                for (usize wi = 0; wi < words_per_col; ++wi) {
                    const u64 w0 = cb[start_word + wi] >> start_rem;
                    const u64 w1 = (start_word + wi + usize{1} < padded_words_per_col)
                                       ? (cb[start_word + wi + usize{1}] << inv_rem)
                                       : u64{0};
                    vcol[wi] = w0 | w1;
                }
            }
        }

        for (i32 ci = 0; ci < as<i32>(col_run.size()); ++ci) {
            if (col_run[as<usize>(ci)] != rid) {
                continue;
            }
            const i32 dc = col_dc[as<usize>(ci)];
            const i32 oc0 = max(i32{0}, -dc);
            const i32 oc1 = min(w, w - dc);
            if (oc1 <= oc0) {
                continue;
            }
            const usize span_words = as<usize>(oc1 - oc0) * words_per_col;
            u64* dptr = dst_packed.data() + as<usize>(oc0) * words_per_col;
            const u64* vptr = vert_packed.data() + as<usize>(oc0 + dc) * words_per_col;
            if constexpr (IsErode) {
                detail::and_inplace_u64(dptr, vptr, span_words);
            } else {
                detail::or_inplace_u64(dptr, vptr, span_words);
            }
        }
    }

    for (i32 c = 0; c < w; ++c) {
        const u64* dcol_w = dst_packed.data() + as<usize>(c) * words_per_col;
        u8* dcol = dst + as<usize>(c) * height;
        for (usize wi = 0; wi < words_per_col; ++wi) {
            const usize r_base = wi * usize{64};
            const usize avail = min(usize{64}, height - r_base);
            const u64 wv = dcol_w[wi];
            for (usize b = 0; b < avail; ++b) {
                dcol[r_base + b] = as<u8>((wv >> b) & u64{1});
            }
        }
    }
    return Error::ok();
}

Error morph_erode(MatRef<f64> src, MatRef<u8> se, MutMatRef<f64> dst) noexcept {
    return morph_flat_f64_impl<true>(src, se, dst);
}

Error morph_dilate(MatRef<f64> src, MatRef<u8> se, MutMatRef<f64> dst) noexcept {
    return morph_flat_f64_impl<false>(src, se, dst);
}

Error morph_erode_binary(MatRef<u8> src, MatRef<u8> se, MutMatRef<u8> dst, Allocator* alloc) {
    return morph_binary_impl<true>(src, se, dst, alloc);
}

Error morph_dilate_binary(MatRef<u8> src, MatRef<u8> se, MutMatRef<u8> dst, Allocator* alloc) {
    return morph_binary_impl<false>(src, se, dst, alloc);
}

Error imreconstruct(MatRef<f64> marker, MatRef<f64> mask, i32 conn, MutMatRef<f64> out,
                    Allocator* alloc) {
    if (marker.empty() || mask.rows() != marker.rows() || mask.cols() != marker.cols() ||
        out.rows() != marker.rows() || out.cols() != marker.cols()) {
        return Error{ErrorCode::InvalidArgument, 0};
    }
    const usize height = marker.rows();
    const usize width = marker.cols();
    const usize n = marker.size();
    const ArrayRef<f64> marker_col_major(marker.data(), n);
    const ArrayRef<f64> mask_col_major(mask.data(), n);
    MutArrayRef<f64> out_col_major(out.data(), n);
    if (conn != 4) {
        conn = 8;
    }
    for (usize i = 0; i < n; ++i) {
        if (is_nan(marker_col_major[i]) || is_nan(mask_col_major[i])) {
            return Error{ErrorCode::InvalidArgument, 0};
        }
    }

    ArenaTemp scratch = get_scratch(alloc);
    Array<f64> mask_copy(scratch.allocator());
    ArrayRef<f64> mask_ref = mask_col_major;
    if (out_col_major.data() == mask_col_major.data()) {
        mask_copy.resize(n);
        for (usize i = 0; i < n; ++i) {
            mask_copy[i] = mask_col_major[i];
        }
        mask_ref = mask_copy.as_ref();
    }

    for (usize i = 0; i < n; ++i) {
        out_col_major[i] = min(marker_col_major[i], mask_ref[i]);
    }

    struct Off {
        i32 dr;
        i32 dc;
    };
    static constexpr Off kOff8[8] = {{-1, -1}, {-1, 0}, {-1, 1}, {0, -1},
                                     {0, 1},   {1, -1}, {1, 0},  {1, 1}};
    static constexpr Off kOff4[4] = {{-1, 0}, {0, -1}, {0, 1}, {1, 0}};
    const Off* nbr = (conn == 8) ? kOff8 : kOff4;
    const i32 nnb = (conn == 8) ? 8 : 4;

    const i32 hi = as<i32>(height);
    const i32 wi = as<i32>(width);
    auto idx_of = [height](i32 r, i32 c) noexcept -> usize {
        return as<usize>(c) * height + as<usize>(r);
    };

    // Raster pass (causal neighbors with q < i).
    for (i32 c = 0; c < wi; ++c) {
        const usize col_off = as<usize>(c) * height;
        for (i32 r = 0; r < hi; ++r) {
            const usize i = col_off + as<usize>(r);
            f64 m = out_col_major[i];
            for (i32 k = 0; k < nnb; ++k) {
                const i32 nr = r + nbr[k].dr;
                const i32 nc = c + nbr[k].dc;
                if (nr < 0 || nr >= hi || nc < 0 || nc >= wi) {
                    continue;
                }
                const usize q = idx_of(nr, nc);
                if (q < i && out_col_major[q] > m) {
                    m = out_col_major[q];
                }
            }
            out_col_major[i] = min(m, mask_ref[i]);
        }
    }

    // Anti-raster pass (anti-causal neighbors with q > i) + FIFO seeding.
    struct ReconPix {
        i32 r;
        i32 c;
    };
    Array<ReconPix> fifo(scratch.allocator());
    fifo.reserve(n / 8 + 1);
    for (i32 c = wi - 1; c >= 0; --c) {
        const usize col_off = as<usize>(c) * height;
        for (i32 r = hi - 1; r >= 0; --r) {
            const usize i = col_off + as<usize>(r);
            f64 m = out_col_major[i];
            for (i32 k = 0; k < nnb; ++k) {
                const i32 nr = r + nbr[k].dr;
                const i32 nc = c + nbr[k].dc;
                if (nr < 0 || nr >= hi || nc < 0 || nc >= wi) {
                    continue;
                }
                const usize q = idx_of(nr, nc);
                if (q > i && out_col_major[q] > m) {
                    m = out_col_major[q];
                }
            }
            out_col_major[i] = min(m, mask_ref[i]);
            for (i32 k = 0; k < nnb; ++k) {
                const i32 nr = r + nbr[k].dr;
                const i32 nc = c + nbr[k].dc;
                if (nr < 0 || nr >= hi || nc < 0 || nc >= wi) {
                    continue;
                }
                const usize q = idx_of(nr, nc);
                if (q > i && out_col_major[q] < out_col_major[i] &&
                    out_col_major[q] < mask_ref[q]) {
                    fifo.push_back(ReconPix{r, c});
                    break;
                }
            }
        }
    }

    // FIFO propagation pass.
    usize head = 0;
    while (head < fifo.size()) {
        const ReconPix p = fifo[head++];
        const usize pi = idx_of(p.r, p.c);
        const f64 jp = out_col_major[pi];
        for (i32 k = 0; k < nnb; ++k) {
            const i32 nr = p.r + nbr[k].dr;
            const i32 nc = p.c + nbr[k].dc;
            if (nr < 0 || nr >= hi || nc < 0 || nc >= wi) {
                continue;
            }
            const usize q = idx_of(nr, nc);
            if (out_col_major[q] < jp && out_col_major[q] < mask_ref[q]) {
                out_col_major[q] = min(jp, mask_ref[q]);
                fifo.push_back(ReconPix{nr, nc});
            }
        }
    }

    return Error::ok();
}

Error imfill_holes(MatRef<u8> bw, i32 conn, MutMatRef<u8> out, Allocator* alloc) {
    if (bw.empty() || out.rows() != bw.rows() || out.cols() != bw.cols()) {
        return Error{ErrorCode::InvalidArgument, 0};
    }
    const usize height = bw.rows();
    const usize width = bw.cols();
    const usize n = bw.size();
    const u8* bw_col_major = bw.data();
    u8* out_col_major = out.data();
    if (conn != 4) {
        conn = 8;
    }

    if (height <= 2 || width <= 2) {
        for (usize i = 0; i < n; ++i) {
            out_col_major[i] = (bw_col_major[i] != u8{0}) ? u8{1} : u8{0};
        }
        return Error::ok();
    }

    const i32 h = as<i32>(height);
    const i32 w = as<i32>(width);
    const i32 diag = (conn == 8) ? 1 : 0;

    ArenaTemp scratch = get_scratch(alloc);
    Array<u8> ext(n, u8{0}, scratch.allocator());
    u8* ext_data = ext.data();

    struct Span {
        i32 c;
        i32 r0;
        i32 r1;
    };
    Array<Span> stack(scratch.allocator());
    stack.reserve(width * 2 + height * 2);

    auto expand_col_span = [&](i32 c, i32 r, const u8* bw_col, u8* ext_col) {
        i32 r0 = r;
        while (r0 > 0 && bw_col[r0 - 1] == u8{0} && ext_col[r0 - 1] == u8{0}) {
            --r0;
        }
        i32 r1 = r;
        while (r1 + 1 < h && bw_col[r1 + 1] == u8{0} && ext_col[r1 + 1] == u8{0}) {
            ++r1;
        }
        fill(ext_col + r0, ext_col + r1 + 1, u8{1});
        stack.push_back(Span{c, r0, r1});
        return r1;
    };

    // Seed vertical borders (left & right columns).
    {
        const u8* bw_l = bw_col_major;
        u8* ext_l = ext_data;
        for (i32 r = 0; r < h; ++r) {
            if (bw_l[r] == u8{0} && ext_l[r] == u8{0}) {
                r = expand_col_span(0, r, bw_l, ext_l);
            }
        }
        const usize r_off = as<usize>(w - 1) * height;
        const u8* bw_r = bw_col_major + r_off;
        u8* ext_r = ext_data + r_off;
        for (i32 r = 0; r < h; ++r) {
            if (bw_r[r] == u8{0} && ext_r[r] == u8{0}) {
                r = expand_col_span(w - 1, r, bw_r, ext_r);
            }
        }
    }

    // Seed horizontal borders (top & bottom rows of interior columns).
    for (i32 c = 1; c + 1 < w; ++c) {
        const usize col_off = as<usize>(c) * height;
        const u8* bw_col = bw_col_major + col_off;
        u8* ext_col = ext_data + col_off;
        if (bw_col[0] == u8{0} && ext_col[0] == u8{0}) {
            keel::discard(expand_col_span(c, 0, bw_col, ext_col));
        }
        if (bw_col[h - 1] == u8{0} && ext_col[h - 1] == u8{0}) {
            keel::discard(expand_col_span(c, h - 1, bw_col, ext_col));
        }
    }

    // Column-span flood fill over exterior background.
    while (!stack.empty()) {
        const Span s = stack.back();
        stack.pop_back();
        const i32 nr0 = max(i32{0}, s.r0 - diag);
        const i32 nr1 = min(h - 1, s.r1 + diag);
        const i32 ncs[2] = {s.c - 1, s.c + 1};
        for (i32 side = 0; side < 2; ++side) {
            const i32 nc = ncs[side];
            if (nc < 0 || nc >= w) {
                continue;
            }
            const usize col_off = as<usize>(nc) * height;
            const u8* bw_col = bw_col_major + col_off;
            u8* ext_col = ext_data + col_off;
            for (i32 r = nr0; r <= nr1; ++r) {
                if (bw_col[r] == u8{0} && ext_col[r] == u8{0}) {
                    r = expand_col_span(nc, r, bw_col, ext_col);
                }
            }
        }
    }

    detail::invert_nonzero_to_u8(ext_data, out_col_major, n);
    return Error::ok();
}

Error imfill_holes(MatRef<f64> img, i32 conn, MutMatRef<f64> out, Allocator* alloc) {
    if (img.empty() || out.rows() != img.rows() || out.cols() != img.cols()) {
        return Error{ErrorCode::InvalidArgument, 0};
    }
    const usize height = img.rows();
    const usize width = img.cols();
    const usize n = img.size();
    const f64* img_col_major = img.data();
    f64* out_col_major = out.data();
    const f64 neg_inf = -Limits<f64>::infinity();

    ArenaTemp scratch = get_scratch(alloc);
    Array<f64> marker(n, scratch.allocator());
    Array<f64> mask(n, scratch.allocator());
    Array<f64> recon(n, scratch.allocator());
    for (usize c = 0; c < width; ++c) {
        for (usize r = 0; r < height; ++r) {
            const usize idx = c * height + r;
            const f64 ic = -img_col_major[idx];
            mask[idx] = ic;
            const bool on_rim = (r == 0 || c == 0 || r + 1 == height || c + 1 == width);
            marker[idx] = on_rim ? ic : neg_inf;
        }
    }
    KEEL_TRY(imreconstruct(MatRef<f64>(marker.as_ref(), height, width),
                           MatRef<f64>(mask.as_ref(), height, width), conn,
                           MutMatRef<f64>(recon.as_mut_ref(), height, width),
                           scratch.allocator()));
    for (usize i = 0; i < n; ++i) {
        out_col_major[i] = -recon[i];
    }
    return Error::ok();
}

Error imregionalmax_2d(MatRef<f64> img, i32 conn, MutMatRef<u8> out, Allocator* alloc) {
    if (img.empty() || out.rows() != img.rows() || out.cols() != img.cols()) {
        return Error{ErrorCode::InvalidArgument, 0};
    }
    const usize height = img.rows();
    const usize width = img.cols();
    const usize n = img.size();
    const f64* img_col_major = img.data();
    u8* out_col_major = out.data();
    if (conn != 4) {
        conn = 8;
    }
    static constexpr i32 kDr8[8] = {-1, -1, -1, 0, 0, 1, 1, 1};
    static constexpr i32 kDc8[8] = {-1, 0, 1, -1, 1, -1, 0, 1};
    static constexpr i32 kDr4[4] = {-1, 0, 0, 1};
    static constexpr i32 kDc4[4] = {0, -1, 1, 0};
    const i32* dr = (conn == 4) ? kDr4 : kDr8;
    const i32* dc = (conn == 4) ? kDc4 : kDc8;
    const i32 nnb = (conn == 4) ? 4 : 8;
    const i32 hi = as<i32>(height);
    const i32 wi = as<i32>(width);

    ArenaTemp scratch = get_scratch(alloc);
    Array<u8> visited(n, u8{0}, scratch.allocator());
    Array<usize> comp(scratch.allocator());
    Array<usize> q(scratch.allocator());
    comp.reserve(64);
    q.reserve(64);

    for (usize i = 0; i < n; ++i) {
        out_col_major[i] = 0;
    }
    for (usize i = 0; i < n; ++i) {
        if (visited[i] != 0) {
            continue;
        }
        visited[i] = 1;
        const f64 v0 = img_col_major[i];
        if (is_nan(v0)) {
            continue;
        }
        comp.clear();
        q.clear();
        comp.push_back(i);
        q.push_back(i);
        bool has_higher = false;
        usize head = 0;
        while (head < q.size()) {
            const usize curr = q[head++];
            const i32 r = as<i32>(curr % height);
            const i32 c = as<i32>(curr / height);
            for (i32 k = 0; k < nnb; ++k) {
                const i32 nr = r + dr[k];
                const i32 nc = c + dc[k];
                if (nr < 0 || nr >= hi || nc < 0 || nc >= wi) {
                    continue;
                }
                const usize nb = as<usize>(nc) * height + as<usize>(nr);
                const f64 vn = img_col_major[nb];
                if (vn > v0) {
                    has_higher = true;
                } else if (vn == v0 && visited[nb] == 0) {
                    visited[nb] = 1;
                    comp.push_back(nb);
                    q.push_back(nb);
                }
            }
        }
        if (!has_higher) {
            for (usize j = 0; j < comp.size(); ++j) {
                out_col_major[comp[j]] = 1;
            }
        }
    }
    return Error::ok();
}

Error imregionalmin_2d(MatRef<f64> img, i32 conn, MutMatRef<u8> out, Allocator* alloc) {
    if (img.empty() || out.rows() != img.rows() || out.cols() != img.cols()) {
        return Error{ErrorCode::InvalidArgument, 0};
    }
    const usize height = img.rows();
    const usize width = img.cols();
    const usize n = img.size();
    ArenaTemp scratch = get_scratch(alloc);
    Array<f64> inv(n, scratch.allocator());
    for (usize i = 0; i < n; ++i) {
        inv[i] = -img.data()[i];
    }
    return imregionalmax_2d(MatRef<f64>(inv.as_ref(), height, width), conn, out,
                            scratch.allocator());
}

Error imhmax_2d(MatRef<f64> img, f64 h, i32 conn, MutMatRef<f64> out, Allocator* alloc) {
    if (img.empty() || out.rows() != img.rows() || out.cols() != img.cols() || !is_finite(h) ||
        !(h >= 0.0)) {
        return Error{ErrorCode::InvalidArgument, 0};
    }
    const usize height = img.rows();
    const usize width = img.cols();
    const usize n = img.size();
    ArenaTemp scratch = get_scratch(alloc);
    Array<f64> marker(n, scratch.allocator());
    for (usize i = 0; i < n; ++i) {
        marker[i] = img.data()[i] - h;
    }
    return imreconstruct(MatRef<f64>(marker.as_ref(), height, width), img, conn, out,
                         scratch.allocator());
}

Error imhmin_2d(MatRef<f64> img, f64 h, i32 conn, MutMatRef<f64> out, Allocator* alloc) {
    if (img.empty() || out.rows() != img.rows() || out.cols() != img.cols() || !is_finite(h) ||
        !(h >= 0.0)) {
        return Error{ErrorCode::InvalidArgument, 0};
    }
    const usize height = img.rows();
    const usize width = img.cols();
    const usize n = img.size();
    ArenaTemp scratch = get_scratch(alloc);
    Array<f64> inv(n, scratch.allocator());
    Array<f64> j_inv(n, scratch.allocator());
    for (usize i = 0; i < n; ++i) {
        inv[i] = -img.data()[i];
    }
    KEEL_TRY(imhmax_2d(MatRef<f64>(inv.as_ref(), height, width), h, conn,
                       MutMatRef<f64>(j_inv.as_mut_ref(), height, width), scratch.allocator()));
    for (usize i = 0; i < n; ++i) {
        out.data()[i] = -j_inv[i];
    }
    return Error::ok();
}

Error imimposemin_2d(MatRef<f64> img, MatRef<u8> bw, bool is_float_class, i32 conn,
                     MutMatRef<f64> out, Allocator* alloc) {
    if (img.empty() || bw.rows() != img.rows() || bw.cols() != img.cols() ||
        out.rows() != img.rows() || out.cols() != img.cols()) {
        return Error{ErrorCode::InvalidArgument, 0};
    }
    const usize height = img.rows();
    const usize width = img.cols();
    const usize n = img.size();
    const f64* img_col_major = img.data();
    const u8* bw_col_major = bw.data();
    f64* out_col_major = out.data();

    const f64 pos_inf = Limits<f64>::infinity();
    const f64 neg_inf = -pos_inf;
    f64 min_i = pos_inf;
    f64 max_i = neg_inf;
    for (usize i = 0; i < n; ++i) {
        const f64 v = img_col_major[i];
        if (v < min_i) {
            min_i = v;
        }
        if (v > max_i) {
            max_i = v;
        }
    }
    if (!is_finite(min_i)) {
        min_i = 0.0;
    }
    if (!is_finite(max_i)) {
        max_i = 0.0;
    }
    const f64 h = is_float_class ? ((max_i - min_i) / 1000.0) : 1.0;
    const f64 cap_t = (is_finite(max_i) ? max_i : 0.0) + keel::abs(h) + 1.0;

    ArenaTemp scratch = get_scratch(alloc);
    Array<f64> m_inv(n, scratch.allocator());
    Array<f64> g_inv(n, scratch.allocator());
    Array<f64> j_inv(n, scratch.allocator());
    for (usize i = 0; i < n; ++i) {
        const bool marked = (bw_col_major[i] != 0);
        const f64 md = marked ? neg_inf : (img_col_major[i] + h);
        const f64 gd = marked ? neg_inf : pos_inf;
        m_inv[i] = cap_t - md;
        g_inv[i] = cap_t - gd;
    }
    KEEL_TRY(imreconstruct(MatRef<f64>(g_inv.as_ref(), height, width),
                           MatRef<f64>(m_inv.as_ref(), height, width), conn,
                           MutMatRef<f64>(j_inv.as_mut_ref(), height, width),
                           scratch.allocator()));
    for (usize i = 0; i < n; ++i) {
        out_col_major[i] = cap_t - j_inv[i];
    }
    return Error::ok();
}

Error imclearborder_binary(MatRef<u8> bw, i32 conn, MutMatRef<u8> out, Allocator* alloc) {
    if (bw.empty() || out.rows() != bw.rows() || out.cols() != bw.cols()) {
        return Error{ErrorCode::InvalidArgument, 0};
    }
    const usize height = bw.rows();
    const usize width = bw.cols();
    const usize n = bw.size();
    const u8* bw_col_major = bw.data();
    u8* out_col_major = out.data();

    ArenaTemp scratch = get_scratch(alloc);
    Array<f64> marker(n, scratch.allocator());
    Array<f64> mask(n, scratch.allocator());
    Array<f64> recon(n, scratch.allocator());
    for (usize c = 0; c < width; ++c) {
        for (usize r = 0; r < height; ++r) {
            const usize idx = c * height + r;
            const bool fg = (bw_col_major[idx] != 0);
            mask[idx] = fg ? 1.0 : 0.0;
            const bool on_rim = (r == 0 || c == 0 || r + 1 == height || c + 1 == width);
            marker[idx] = (on_rim && fg) ? 1.0 : 0.0;
        }
    }
    KEEL_TRY(imreconstruct(MatRef<f64>(marker.as_ref(), height, width),
                           MatRef<f64>(mask.as_ref(), height, width), conn,
                           MutMatRef<f64>(recon.as_mut_ref(), height, width),
                           scratch.allocator()));
    for (usize i = 0; i < n; ++i) {
        const bool b = (bw_col_major[i] != 0);
        const bool rim = (recon[i] != 0.0);
        out_col_major[i] = (b && !rim) ? u8{1} : u8{0};
    }
    return Error::ok();
}

Error imkeepborder_binary(MatRef<u8> bw, i32 conn, MutMatRef<u8> out, Allocator* alloc) {
    if (bw.empty() || out.rows() != bw.rows() || out.cols() != bw.cols()) {
        return Error{ErrorCode::InvalidArgument, 0};
    }
    const usize height = bw.rows();
    const usize width = bw.cols();
    const usize n = bw.size();
    const u8* bw_col_major = bw.data();
    u8* out_col_major = out.data();

    ArenaTemp scratch = get_scratch(alloc);
    Array<f64> marker(n, scratch.allocator());
    Array<f64> mask(n, scratch.allocator());
    Array<f64> recon(n, scratch.allocator());
    for (usize c = 0; c < width; ++c) {
        for (usize r = 0; r < height; ++r) {
            const usize idx = c * height + r;
            const bool fg = (bw_col_major[idx] != 0);
            mask[idx] = fg ? 1.0 : 0.0;
            const bool on_rim = (r == 0 || c == 0 || r + 1 == height || c + 1 == width);
            marker[idx] = (on_rim && fg) ? 1.0 : 0.0;
        }
    }
    KEEL_TRY(imreconstruct(MatRef<f64>(marker.as_ref(), height, width),
                           MatRef<f64>(mask.as_ref(), height, width), conn,
                           MutMatRef<f64>(recon.as_mut_ref(), height, width),
                           scratch.allocator()));
    for (usize i = 0; i < n; ++i) {
        out_col_major[i] = (recon[i] != 0.0) ? u8{1} : u8{0};
    }
    return Error::ok();
}

Error bwpack_2d(MatRef<u8> bw, MutMatRef<u32> out) noexcept {
    constexpr usize kBits = 32;
    if (bw.empty()) return Error{ErrorCode::InvalidArgument, 0};
    const usize height = bw.rows();
    const usize width = bw.cols();
    const usize out_h = (height + kBits - 1) / kBits;
    if (out.rows() != out_h || out.cols() != width) {
        return Error{ErrorCode::InvalidArgument, 0};
    }
    const u8* bw_col_major = bw.data();
    u32* out_col_major = out.data();
    for (usize c = 0; c < width; ++c) {
        for (usize orow = 0; orow < out_h; ++orow) {
            u32 word = 0;
            for (usize b = 0; b < kBits; ++b) {
                const usize r = orow * kBits + b;
                if (r >= height) {
                    break;
                }
                if (bw_col_major[c * height + r] != 0) {
                    word |= (u32{1} << b);
                }
            }
            out_col_major[c * out_h + orow] = word;
        }
    }
    return Error::ok();
}

Error bwunpack_2d(MatRef<u32> packed, MutMatRef<u8> out) noexcept {
    constexpr usize kBits = 32;
    if (packed.empty() || out.empty()) return Error{ErrorCode::InvalidArgument, 0};
    const usize packed_h = packed.rows();
    const usize width = packed.cols();
    const usize out_h = out.rows();
    if (out.cols() != width || out_h > packed_h * kBits) {
        return Error{ErrorCode::InvalidArgument, 0};
    }
    const u32* packed_col_major = packed.data();
    u8* out_col_major = out.data();
    for (usize c = 0; c < width; ++c) {
        for (usize r = 0; r < out_h; ++r) {
            const usize orow = r / kBits;
            const usize b = r % kBits;
            const u32 bit = (packed_col_major[c * packed_h + orow] >> b) & u32{1};
            out_col_major[c * out_h + r] = as<u8>(bit);
        }
    }
    return Error::ok();
}

Error bwlookup_nxn(MatRef<u8> bw, ArrayRef<f64> lut, usize n, MutMatRef<f64> out) noexcept {
    if (n == 0 || n > 5 || bw.empty() || out.rows() != bw.rows() || out.cols() != bw.cols()) {
        return Error{ErrorCode::InvalidArgument, 0};
    }
    const usize nq = n * n;
    const usize lut_len = usize{1} << nq;
    if (lut.size() < lut_len) {
        return Error{ErrorCode::InvalidArgument, 0};
    }
    const usize height = bw.rows();
    const usize width = bw.cols();
    const u8* bw_col_major = bw.data();
    f64* out_col_major = out.data();

    const isize hs = as<isize>(height);
    const isize ws = as<isize>(width);
    const isize ns = as<isize>(n);
    const isize half = as<isize>((n - 1) / 2);

    for (isize c = 0; c < ws; ++c) {
        for (isize r = 0; r < hs; ++r) {
            usize idx = 0;
            for (isize v = 0; v < ns; ++v) {
                const isize cc = c + v - half;
                if (cc < 0 || cc >= ws) {
                    continue;
                }
                const usize col_base = as<usize>(cc) * height;
                for (isize u = 0; u < ns; ++u) {
                    const isize rr = r + u - half;
                    if (rr < 0 || rr >= hs) {
                        continue;
                    }
                    if (bw_col_major[col_base + as<usize>(rr)] != 0) {
                        const usize bit_pos = (nq - 1) - (as<usize>(u) + n * as<usize>(v));
                        idx |= (usize{1} << bit_pos);
                    }
                }
            }
            out_col_major[as<usize>(c) * height + as<usize>(r)] = lut[idx];
        }
    }
    return Error::ok();
}

Error bwmorph_2d(MatRef<u8> bw, BwmorphOp op, i32 iterations, MutMatRef<u8> out, Allocator* alloc) {
    if (bw.empty() || out.rows() != bw.rows() || out.cols() != bw.cols()) {
        return Error{ErrorCode::InvalidArgument, 0};
    }
    const usize height = bw.rows();
    const usize width = bw.cols();
    const usize n = bw.size();
    const u8* bw_col_major = bw.data();
    u8* out_col_major = out.data();
    for (usize i = 0; i < n; ++i) {
        out_col_major[i] = (bw_col_major[i] != 0) ? u8{1} : u8{0};
    }
    if (iterations == 0) {
        return Error::ok();
    }

    constexpr i32 kSafetyCap = 10000;
    const i32 max_passes = (iterations < 0) ? kSafetyCap : iterations;

    ArenaTemp scratch = get_scratch(alloc);
    Array<u8> prev(n, scratch.allocator());
    Array<u8> tmp(n, scratch.allocator());

    for (i32 pass = 0; pass < max_passes; ++pass) {
        for (usize i = 0; i < n; ++i) {
            prev[i] = out_col_major[i];
        }
        ArenaTemp pass_scratch = get_scratch(alloc);
        if (!run_bwmorph_pass(op, out_col_major, height, width, tmp.data(),
                              pass_scratch.allocator())) {
            return Error{ErrorCode::InvalidArgument, 0};
        }
        if (bool_equal(out_col_major, prev.data(), n)) {
            break;
        }
    }
    return Error::ok();
}

Error bwmorph3_3d(VolRef<u8> vol, Bwmorph3Op op, MutVolRef<u8> out) noexcept {
    if (vol.empty() || out.extent(0) != vol.extent(0) || out.extent(1) != vol.extent(1) ||
        out.extent(2) != vol.extent(2)) {
        return Error{ErrorCode::InvalidArgument, 0};
    }
    const usize height = vol.extent(0);
    const usize width = vol.extent(1);
    const usize pages = vol.extent(2);
    const usize plane = height * width;
    const u8* vol_col_major = vol.data();
    u8* out_col_major = out.data();

    const i32 h = as<i32>(height);
    const i32 w = as<i32>(width);
    const i32 p_cnt = as<i32>(pages);
    auto at = [&](i32 r, i32 c, i32 p) noexcept -> i32 {
        if (r < 0 || r >= h || c < 0 || c >= w || p < 0 || p >= p_cnt) {
            return 0;
        }
        return vol_col_major[as<usize>(p) * plane + as<usize>(c) * height + as<usize>(r)] != 0 ? 1
                                                                                               : 0;
    };

    for (i32 p = 0; p < p_cnt; ++p) {
        for (i32 c = 0; c < w; ++c) {
            for (i32 r = 0; r < h; ++r) {
                const i32 centre = at(r, c, p);
                i32 count = 0;
                for (i32 dp = -1; dp <= 1; ++dp) {
                    for (i32 dc = -1; dc <= 1; ++dc) {
                        for (i32 dr = -1; dr <= 1; ++dr) {
                            count += at(r + dr, c + dc, p + dp);
                        }
                    }
                }
                const i32 faces6 = at(r - 1, c, p) + at(r + 1, c, p) + at(r, c - 1, p) +
                                   at(r, c + 1, p) + at(r, c, p - 1) + at(r, c, p + 1);
                bool v = false;
                switch (op) {
                    case Bwmorph3Op::Branchpoints: v = (centre != 0 && count > 3); break;
                    case Bwmorph3Op::Clean: v = (centre != 0 && count != 1); break;
                    case Bwmorph3Op::Endpoints: v = (centre != 0 && count == 2); break;
                    case Bwmorph3Op::Fill: v = (centre != 0 || faces6 == 6); break;
                    case Bwmorph3Op::Majority: v = (count > 13); break;
                    case Bwmorph3Op::Remove: v = (centre != 0 && faces6 != 6); break;
                }
                const usize idx = as<usize>(p) * plane + as<usize>(c) * height + as<usize>(r);
                out_col_major[idx] = v ? u8{1} : u8{0};
            }
        }
    }
    return Error::ok();
}

Result<Array<BoundaryPoint>> bwtraceboundary_2d(MatRef<u8> bw, i64 start_row, i64 start_col,
                                                i32 first_step_dir, i32 conn, usize max_points,
                                                bool clockwise, Allocator* alloc) {
    if (bw.empty() || (conn != 4 && conn != 8)) {
        return ErrorCode::InvalidArgument;
    }
    const usize height = bw.rows();
    const usize width = bw.cols();
    const u8* bw_col_major = bw.data();
    if (start_row < 0 || start_col < 0 || as<usize>(start_row) >= height ||
        as<usize>(start_col) >= width) {
        return ErrorCode::InvalidArgument;
    }
    if (first_step_dir < 0 || first_step_dir >= conn) {
        return ErrorCode::InvalidArgument;
    }
    if (bw_col_major[as<usize>(start_col) * height + as<usize>(start_row)] == 0) {
        return ErrorCode::InvalidArgument;
    }

    static constexpr i32 kDr8[8] = {-1, -1, 0, 1, 1, 1, 0, -1};
    static constexpr i32 kDc8[8] = {0, 1, 1, 1, 0, -1, -1, -1};
    static constexpr i32 kDr4[4] = {-1, 0, 1, 0};
    static constexpr i32 kDc4[4] = {0, 1, 0, -1};

    const i32 nd = conn;
    const i32* dr_tab = (conn == 8) ? kDr8 : kDr4;
    const i32* dc_tab = (conn == 8) ? kDc8 : kDc4;
    const i32 rot = clockwise ? 1 : -1;

    auto fg_at = [&](i64 r, i64 c) noexcept -> bool {
        if (r < 0 || c < 0 || as<usize>(r) >= height || as<usize>(c) >= width) {
            return false;
        }
        return bw_col_major[as<usize>(c) * height + as<usize>(r)] != 0;
    };

    Array<BoundaryPoint> out_points(alloc);
    out_points.reserve(64);
    out_points.push_back(BoundaryPoint{start_row, start_col});

    i32 back_dir = (first_step_dir + nd / 2) % nd;
    i64 cur_r = start_row;
    i64 cur_c = start_col;
    const usize cap = (max_points == 0) ? Limits<usize>::kMax : max_points;

    while (out_points.size() < cap) {
        bool found = false;
        for (i32 k = 0; k < nd; ++k) {
            const i32 d = (back_dir + rot * (k + 1) + nd * 8) % nd;
            const i64 nr = cur_r + as<i64>(dr_tab[d]);
            const i64 nc = cur_c + as<i64>(dc_tab[d]);
            if (fg_at(nr, nc)) {
                out_points.push_back(BoundaryPoint{nr, nc});
                cur_r = nr;
                cur_c = nc;
                back_dir = (d + nd / 2) % nd;
                found = true;
                break;
            }
        }
        if (!found) {
            out_points.push_back(BoundaryPoint{start_row, start_col});
            break;
        }
        if (cur_r == start_row && cur_c == start_col && out_points.size() >= 2) {
            break;
        }
    }
    return out_points;
}

namespace {

template <bool IsErode, bool IsBinary, typename T>
Error morph_nd_impl(VolRef<T> src, VolRef<u8> se, bool full_shape, MutVolRef<T> dst) noexcept {
    const usize H = src.extent(0);
    const usize W = src.extent(1);
    const usize D = src.extent(2);
    const usize sh = se.extent(0);
    const usize sw = se.extent(1);
    const usize sd = se.extent(2);
    if (H == 0 || W == 0 || D == 0 || sh == 0 || sw == 0 || sd == 0) {
        return Error{ErrorCode::InvalidArgument, 0};
    }
    const usize outH = full_shape ? (H + sh - 1) : H;
    const usize outW = full_shape ? (W + sw - 1) : W;
    const usize outD = full_shape ? (D + sd - 1) : max(D, sd);
    if (dst.extent(0) != outH || dst.extent(1) != outW || dst.extent(2) != outD) {
        return Error{ErrorCode::InvalidArgument, 0};
    }

    const i32 h = as<i32>(H);
    const i32 w = as<i32>(W);
    const i32 d = as<i32>(D);
    const i32 shi = as<i32>(sh);
    const i32 swi = as<i32>(sw);
    const i32 sdi = as<i32>(sd);
    const i32 off_r = full_shape ? (shi - 1) : (shi / 2);
    const i32 off_c = full_shape ? (swi - 1) : (swi / 2);
    const i32 off_p = full_shape ? (sdi - 1) : (sdi / 2);

    const T* sp = src.data();
    const u8* sep = se.data();
    T* dp = dst.data();
    const usize outHW = outH * outW;
    const usize inHW = H * W;
    const usize seHW = sh * sw;

    auto uncovered_val = [&]() noexcept -> T {
        if constexpr (IsSame<T, f64>) {
            return full_shape ? (IsErode ? Limits<f64>::infinity() : -Limits<f64>::infinity()) : 0.0;
        } else if constexpr (IsBinary) {
            return full_shape ? (IsErode ? u8{1} : u8{0}) : u8{0};
        } else {
            return full_shape ? (IsErode ? u8{255} : u8{0}) : u8{0};
        }
    };

    for (usize op = 0; op < outD; ++op) {
        for (usize oc = 0; oc < outW; ++oc) {
            for (usize orow = 0; orow < outH; ++orow) {
                T best = T{0};
                bool covered = false;
                bool any_nan = false;
                for (i32 kp = 0; kp < sdi; ++kp) {
                    const i32 p_in = as<i32>(op) + kp - off_p;
                    if (p_in < 0 || p_in >= d) continue;
                    for (i32 kj = 0; kj < swi; ++kj) {
                        const i32 c_in = as<i32>(oc) + kj - off_c;
                        if (c_in < 0 || c_in >= w) continue;
                        for (i32 ki = 0; ki < shi; ++ki) {
                            const usize sidx = (as<usize>(kp) * seHW) + as<usize>(kj) * sh + as<usize>(ki);
                            if (sep[sidx] == u8{0}) continue;
                            const i32 r_in = as<i32>(orow) + ki - off_r;
                            if (r_in < 0 || r_in >= h) continue;
                            const usize iidx = as<usize>(p_in) * inHW + as<usize>(c_in) * H + as<usize>(r_in);
                            T v = sp[iidx];
                            if constexpr (IsBinary) {
                                v = (v != u8{0}) ? u8{1} : u8{0};
                            } else if constexpr (IsSame<T, f64>) {
                                if (is_nan(v)) {
                                    any_nan = true;
                                    continue;
                                }
                            }
                            if (!covered) {
                                best = v;
                                covered = true;
                            } else if constexpr (IsErode) {
                                if (v < best) best = v;
                            } else {
                                if (v > best) best = v;
                            }
                        }
                    }
                }
                T outv = covered ? best : uncovered_val();
                if constexpr (IsSame<T, f64>) {
                    if (!covered && any_nan) outv = Limits<f64>::quiet_nan();
                }
                dp[op * outHW + oc * outH + orow] = outv;
            }
        }
    }
    return Error::ok();
}

struct Off3D {
    i32 dr;
    i32 dc;
    i32 dp;
};

i32 build_conn3d_offsets(i32 conn, Off3D* out_off) noexcept {
    const i32 max_dist = (conn == 6) ? 1 : ((conn == 18) ? 2 : 3);
    i32 cnt = 0;
    for (i32 dp = -1; dp <= 1; ++dp) {
        for (i32 dc = -1; dc <= 1; ++dc) {
            for (i32 dr = -1; dr <= 1; ++dr) {
                if (dr == 0 && dc == 0 && dp == 0) continue;
                if (abs(dr) + abs(dc) + abs(dp) <= max_dist) {
                    out_off[cnt++] = Off3D{dr, dc, dp};
                }
            }
        }
    }
    return cnt;
}

i32 build_conn2d_offsets(i32 conn, Off3D* out_off) noexcept {
    const i32 max_dist = (conn == 4) ? 1 : 2;
    i32 cnt = 0;
    for (i32 dc = -1; dc <= 1; ++dc) {
        for (i32 dr = -1; dr <= 1; ++dr) {
            if (dr == 0 && dc == 0) continue;
            if (abs(dr) + abs(dc) <= max_dist) {
                out_off[cnt++] = Off3D{dr, dc, 0};
            }
        }
    }
    return cnt;
}

bool on_selected_border(usize r, usize c, usize p, usize H, usize W, usize D, u32 bmask) noexcept {
    if ((bmask & 1u) != 0u && r == 0) return true;
    if ((bmask & 2u) != 0u && r + 1 == H) return true;
    if ((bmask & 4u) != 0u && c == 0) return true;
    if ((bmask & 8u) != 0u && c + 1 == W) return true;
    if (D > 1) {
        if ((bmask & 16u) != 0u && p == 0) return true;
        if ((bmask & 32u) != 0u && p + 1 == D) return true;
    }
    return false;
}

} // namespace

Error morph_erode_nd(VolRef<u8> src, VolRef<u8> se, bool full_shape, MutVolRef<u8> dst) noexcept {
    return morph_nd_impl<true, false>(src, se, full_shape, dst);
}

Error morph_dilate_nd(VolRef<u8> src, VolRef<u8> se, bool full_shape, MutVolRef<u8> dst) noexcept {
    return morph_nd_impl<false, false>(src, se, full_shape, dst);
}

Error morph_erode_nd(VolRef<f64> src, VolRef<u8> se, bool full_shape, MutVolRef<f64> dst) noexcept {
    return morph_nd_impl<true, false>(src, se, full_shape, dst);
}

Error morph_dilate_nd(VolRef<f64> src, VolRef<u8> se, bool full_shape, MutVolRef<f64> dst) noexcept {
    return morph_nd_impl<false, false>(src, se, full_shape, dst);
}

Error morph_erode_binary_nd(VolRef<u8> src, VolRef<u8> se, bool full_shape, MutVolRef<u8> dst) noexcept {
    return morph_nd_impl<true, true>(src, se, full_shape, dst);
}

Error morph_dilate_binary_nd(VolRef<u8> src, VolRef<u8> se, bool full_shape, MutVolRef<u8> dst) noexcept {
    return morph_nd_impl<false, true>(src, se, full_shape, dst);
}

namespace {

template <bool IsBinary, typename T>
Error morph_close_nd_impl(VolRef<T> src, VolRef<u8> se, T pad_val, MutVolRef<T> dst, Allocator* alloc) {
    const usize H = src.extent(0);
    const usize W = src.extent(1);
    const usize D = src.extent(2);
    const usize sh = se.extent(0);
    const usize sw = se.extent(1);
    const usize sd = se.extent(2);
    if (H == 0 || W == 0 || D == 0 || sh == 0 || sw == 0 || sd == 0 ||
        dst.extent(0) != H || dst.extent(1) != W || dst.extent(2) != D) {
        return Error{ErrorCode::InvalidArgument, 0};
    }
    const usize pre_r = sh / 2;
    const usize post_r = sh - 1 - pre_r;
    const usize pre_c = sw / 2;
    const usize post_c = sw - 1 - pre_c;
    const usize pre_p = sd / 2;
    const usize post_p = sd - 1 - pre_p;
    const usize pH = H + pre_r + post_r;
    const usize pW = W + pre_c + post_c;
    const usize pD = D + pre_p + post_p;
    const usize pTot = pH * pW * pD;

    ArenaTemp scratch = get_scratch(alloc);
    Array<T> pad_src(pTot, pad_val, scratch.allocator());
    Array<T> pad_dil(pTot, pad_val, scratch.allocator());
    Array<T> pad_ero(pTot, pad_val, scratch.allocator());

    const usize inHW = H * W;
    const usize pHW = pH * pW;
    const T* sp = src.data();
    for (usize p = 0; p < D; ++p) {
        for (usize c = 0; c < W; ++c) {
            const usize s_off = p * inHW + c * H;
            const usize d_off = (p + pre_p) * pHW + (c + pre_c) * pH + pre_r;
            if constexpr (IsBinary) {
                for (usize r = 0; r < H; ++r) {
                    pad_src[d_off + r] = (sp[s_off + r] != u8{0}) ? u8{1} : u8{0};
                }
            } else {
                copy_n(sp + s_off, H, pad_src.data() + d_off);
            }
        }
    }

    if (pD == 1 && sd == 1) {
        const MatRef<u8> se2(ArrayRef<u8>(se.data(), sh * sw), sh, sw);
        if constexpr (IsBinary) {
            KEEL_TRY(morph_dilate_binary(MatRef<u8>(pad_src.as_ref(), pH, pW), se2,
                                         MutMatRef<u8>(pad_dil.as_mut_ref(), pH, pW),
                                         scratch.allocator()));
            KEEL_TRY(morph_erode_binary(MatRef<u8>(pad_dil.as_ref(), pH, pW), se2,
                                        MutMatRef<u8>(pad_ero.as_mut_ref(), pH, pW),
                                        scratch.allocator()));
        } else if constexpr (IsSame<T, u8>) {
            KEEL_TRY(morph_dilate(MatRef<u8>(pad_src.as_ref(), pH, pW), se2,
                                  MutMatRef<u8>(pad_dil.as_mut_ref(), pH, pW),
                                  scratch.allocator()));
            KEEL_TRY(morph_erode(MatRef<u8>(pad_dil.as_ref(), pH, pW), se2,
                                 MutMatRef<u8>(pad_ero.as_mut_ref(), pH, pW),
                                 scratch.allocator()));
        } else {
            KEEL_TRY(morph_dilate(MatRef<f64>(pad_src.as_ref(), pH, pW), se2,
                                  MutMatRef<f64>(pad_dil.as_mut_ref(), pH, pW)));
            KEEL_TRY(morph_erode(MatRef<f64>(pad_dil.as_ref(), pH, pW), se2,
                                 MutMatRef<f64>(pad_ero.as_mut_ref(), pH, pW)));
        }
    } else {
        KEEL_TRY((morph_nd_impl<false, IsBinary>(VolRef<T>(pad_src.as_ref(), pH, pW, pD), se, false,
                                                MutVolRef<T>(pad_dil.as_mut_ref(), pH, pW, pD))));
        KEEL_TRY((morph_nd_impl<true, IsBinary>(VolRef<T>(pad_dil.as_ref(), pH, pW, pD), se, false,
                                               MutVolRef<T>(pad_ero.as_mut_ref(), pH, pW, pD))));
    }

    T* dp = dst.data();
    for (usize p = 0; p < D; ++p) {
        for (usize c = 0; c < W; ++c) {
            const usize s_off = (p + pre_p) * pHW + (c + pre_c) * pH + pre_r;
            const usize d_off = p * inHW + c * H;
            copy_n(pad_ero.data() + s_off, H, dp + d_off);
        }
    }
    return Error::ok();
}

} // namespace

Error morph_close_nd(VolRef<f64> src, VolRef<u8> se, f64 pad_val, MutVolRef<f64> dst, Allocator* alloc) {
    return morph_close_nd_impl<false>(src, se, pad_val, dst, alloc);
}

Error morph_close_nd(VolRef<u8> src, VolRef<u8> se, u8 pad_val, MutVolRef<u8> dst, Allocator* alloc) {
    return morph_close_nd_impl<false>(src, se, pad_val, dst, alloc);
}

Error morph_close_binary_nd(VolRef<u8> src, VolRef<u8> se, MutVolRef<u8> dst, Allocator* alloc) {
    return morph_close_nd_impl<true>(src, se, u8{0}, dst, alloc);
}

Error imreconstruct_3d(VolRef<f64> marker, VolRef<f64> mask, i32 conn, MutVolRef<f64> out,
                       Allocator* alloc) {
    const usize H = marker.extent(0);
    const usize W = marker.extent(1);
    const usize D = marker.extent(2);
    const usize n = marker.size();
    if (marker.empty() || mask.extent(0) != H || mask.extent(1) != W || mask.extent(2) != D ||
        out.extent(0) != H || out.extent(1) != W || out.extent(2) != D) {
        return Error{ErrorCode::InvalidArgument, 0};
    }
    if (conn != 6 && conn != 18) conn = 26;
    const f64* mk = marker.data();
    const f64* msk = mask.data();
    f64* op = out.data();
    for (usize i = 0; i < n; ++i) {
        if (is_nan(mk[i]) || is_nan(msk[i])) {
            return Error{ErrorCode::InvalidArgument, 0};
        }
    }
    ArenaTemp scratch = get_scratch(alloc);
    Array<f64> mask_copy(scratch.allocator());
    const f64* mask_ref = msk;
    if (op == msk) {
        mask_copy.resize(n);
        copy_n(msk, n, mask_copy.data());
        mask_ref = mask_copy.data();
    }
    for (usize i = 0; i < n; ++i) {
        op[i] = min(mk[i], mask_ref[i]);
    }

    Off3D nbr[26];
    const i32 nnb = build_conn3d_offsets(conn, nbr);
    const i32 hi = as<i32>(H), wi = as<i32>(W), di = as<i32>(D);
    const usize hw = H * W;
    auto idx_of = [H, hw](i32 r, i32 c, i32 p) noexcept -> usize {
        return as<usize>(p) * hw + as<usize>(c) * H + as<usize>(r);
    };

    for (i32 p = 0; p < di; ++p) {
        for (i32 c = 0; c < wi; ++c) {
            for (i32 r = 0; r < hi; ++r) {
                const usize i = idx_of(r, c, p);
                f64 m = op[i];
                for (i32 k = 0; k < nnb; ++k) {
                    const i32 nr = r + nbr[k].dr;
                    const i32 nc = c + nbr[k].dc;
                    const i32 np = p + nbr[k].dp;
                    if (nr < 0 || nr >= hi || nc < 0 || nc >= wi || np < 0 || np >= di) continue;
                    const usize q = idx_of(nr, nc, np);
                    if (q < i && op[q] > m) m = op[q];
                }
                op[i] = min(m, mask_ref[i]);
            }
        }
    }

    struct Coord3 {
        i32 r, c, p;
    };
    Array<Coord3> fifo(scratch.allocator());
    fifo.reserve(n / 8 + 1);
    for (i32 p = di - 1; p >= 0; --p) {
        for (i32 c = wi - 1; c >= 0; --c) {
            for (i32 r = hi - 1; r >= 0; --r) {
                const usize i = idx_of(r, c, p);
                f64 m = op[i];
                for (i32 k = 0; k < nnb; ++k) {
                    const i32 nr = r + nbr[k].dr;
                    const i32 nc = c + nbr[k].dc;
                    const i32 np = p + nbr[k].dp;
                    if (nr < 0 || nr >= hi || nc < 0 || nc >= wi || np < 0 || np >= di) continue;
                    const usize q = idx_of(nr, nc, np);
                    if (q > i && op[q] > m) m = op[q];
                }
                op[i] = min(m, mask_ref[i]);
                for (i32 k = 0; k < nnb; ++k) {
                    const i32 nr = r + nbr[k].dr;
                    const i32 nc = c + nbr[k].dc;
                    const i32 np = p + nbr[k].dp;
                    if (nr < 0 || nr >= hi || nc < 0 || nc >= wi || np < 0 || np >= di) continue;
                    const usize q = idx_of(nr, nc, np);
                    if (q > i && op[q] < op[i] && op[q] < mask_ref[q]) {
                        fifo.push_back(Coord3{r, c, p});
                        break;
                    }
                }
            }
        }
    }

    usize head = 0;
    while (head < fifo.size()) {
        const Coord3 u = fifo[head++];
        const f64 jp = op[idx_of(u.r, u.c, u.p)];
        for (i32 k = 0; k < nnb; ++k) {
            const i32 nr = u.r + nbr[k].dr;
            const i32 nc = u.c + nbr[k].dc;
            const i32 np = u.p + nbr[k].dp;
            if (nr < 0 || nr >= hi || nc < 0 || nc >= wi || np < 0 || np >= di) continue;
            const usize q = idx_of(nr, nc, np);
            if (op[q] < jp && op[q] < mask_ref[q]) {
                op[q] = min(jp, mask_ref[q]);
                fifo.push_back(Coord3{nr, nc, np});
            }
        }
    }
    return Error::ok();
}

Error imfill_holes_3d(VolRef<u8> bw, i32 conn, MutVolRef<u8> out, Allocator* alloc) {
    const usize H = bw.extent(0), W = bw.extent(1), D = bw.extent(2);
    const usize n = bw.size();
    if (bw.empty() || out.extent(0) != H || out.extent(1) != W || out.extent(2) != D) {
        return Error{ErrorCode::InvalidArgument, 0};
    }
    if (conn != 6 && conn != 18) conn = 26;
    ArenaTemp scratch = get_scratch(alloc);
    Array<u8> ext(n, u8{0}, scratch.allocator());
    Array<usize> q(scratch.allocator());
    q.reserve(n / 8 + 1);
    const u8* bp = bw.data();
    const usize hw = H * W;

    for (usize p = 0; p < D; ++p) {
        for (usize c = 0; c < W; ++c) {
            for (usize r = 0; r < H; ++r) {
                if (on_selected_border(r, c, p, H, W, D, 0x3Fu)) {
                    const usize idx = p * hw + c * H + r;
                    if (bp[idx] == u8{0} && ext[idx] == u8{0}) {
                        ext[idx] = u8{1};
                        q.push_back(idx);
                    }
                }
            }
        }
    }

    Off3D nbr[26];
    const i32 nnb = build_conn3d_offsets(conn, nbr);
    const i32 hi = as<i32>(H), wi = as<i32>(W), di = as<i32>(D);
    usize head = 0;
    while (head < q.size()) {
        const usize curr = q[head++];
        const i32 p = as<i32>(curr / hw);
        const usize rem = curr % hw;
        const i32 c = as<i32>(rem / H);
        const i32 r = as<i32>(rem % H);
        for (i32 k = 0; k < nnb; ++k) {
            const i32 nr = r + nbr[k].dr;
            const i32 nc = c + nbr[k].dc;
            const i32 np = p + nbr[k].dp;
            if (nr < 0 || nr >= hi || nc < 0 || nc >= wi || np < 0 || np >= di) continue;
            const usize nb = as<usize>(np) * hw + as<usize>(nc) * H + as<usize>(nr);
            if (bp[nb] == u8{0} && ext[nb] == u8{0}) {
                ext[nb] = u8{1};
                q.push_back(nb);
            }
        }
    }

    u8* op = out.data();
    for (usize i = 0; i < n; ++i) {
        op[i] = (ext[i] == u8{0}) ? u8{1} : u8{0};
    }
    return Error::ok();
}

Error imfill_holes_3d(VolRef<f64> img, i32 conn, MutVolRef<f64> out, Allocator* alloc) {
    const usize H = img.extent(0), W = img.extent(1), D = img.extent(2);
    const usize n = img.size();
    if (img.empty() || out.extent(0) != H || out.extent(1) != W || out.extent(2) != D) {
        return Error{ErrorCode::InvalidArgument, 0};
    }
    ArenaTemp scratch = get_scratch(alloc);
    Array<f64> marker(n, scratch.allocator());
    Array<f64> mask(n, scratch.allocator());
    Array<f64> recon(n, scratch.allocator());
    const f64 neg_inf = -Limits<f64>::infinity();
    const f64* ip = img.data();
    const usize hw = H * W;
    for (usize p = 0; p < D; ++p) {
        for (usize c = 0; c < W; ++c) {
            for (usize r = 0; r < H; ++r) {
                const usize idx = p * hw + c * H + r;
                const f64 ic = -ip[idx];
                mask[idx] = ic;
                marker[idx] = on_selected_border(r, c, p, H, W, D, 0x3Fu) ? ic : neg_inf;
            }
        }
    }
    KEEL_TRY(imreconstruct_3d(VolRef<f64>(marker.as_ref(), H, W, D),
                              VolRef<f64>(mask.as_ref(), H, W, D), conn,
                              MutVolRef<f64>(recon.as_mut_ref(), H, W, D), scratch.allocator()));
    f64* op = out.data();
    for (usize i = 0; i < n; ++i) {
        op[i] = -recon[i];
    }
    return Error::ok();
}

Error imfill_seeds(VolRef<u8> bw, ArrayRef<usize> seed_indices_0based, i32 conn, MutVolRef<u8> out,
                   Allocator* alloc) {
    const usize H = bw.extent(0), W = bw.extent(1), D = bw.extent(2);
    const usize n = bw.size();
    if (bw.empty() || out.extent(0) != H || out.extent(1) != W || out.extent(2) != D) {
        return Error{ErrorCode::InvalidArgument, 0};
    }
    const u8* bp = bw.data();
    u8* op = out.data();
    for (usize i = 0; i < n; ++i) {
        op[i] = (bp[i] != u8{0}) ? u8{1} : u8{0};
    }

    ArenaTemp scratch = get_scratch(alloc);
    Array<usize> q(scratch.allocator());
    q.reserve(seed_indices_0based.size() * 4 + 16);
    for (usize idx : seed_indices_0based) {
        if (idx < n && op[idx] == u8{0}) {
            op[idx] = u8{1};
            q.push_back(idx);
        }
    }

    Off3D nbr[26];
    const i32 nnb = (D > 1) ? build_conn3d_offsets(conn, nbr) : build_conn2d_offsets(conn, nbr);
    const i32 hi = as<i32>(H), wi = as<i32>(W), di = as<i32>(D);
    const usize hw = H * W;
    usize head = 0;
    while (head < q.size()) {
        const usize curr = q[head++];
        const i32 p = as<i32>(curr / hw);
        const usize rem = curr % hw;
        const i32 c = as<i32>(rem / H);
        const i32 r = as<i32>(rem % H);
        for (i32 k = 0; k < nnb; ++k) {
            const i32 nr = r + nbr[k].dr;
            const i32 nc = c + nbr[k].dc;
            const i32 np = p + nbr[k].dp;
            if (nr < 0 || nr >= hi || nc < 0 || nc >= wi || np < 0 || np >= di) continue;
            const usize nb = as<usize>(np) * hw + as<usize>(nc) * H + as<usize>(nr);
            if (op[nb] == u8{0}) {
                op[nb] = u8{1};
                q.push_back(nb);
            }
        }
    }
    return Error::ok();
}

Error imregionalmax_3d(VolRef<f64> img, i32 conn, MutVolRef<u8> out, Allocator* alloc) {
    const usize H = img.extent(0), W = img.extent(1), D = img.extent(2);
    const usize n = img.size();
    if (img.empty() || out.extent(0) != H || out.extent(1) != W || out.extent(2) != D) {
        return Error{ErrorCode::InvalidArgument, 0};
    }
    if (conn != 6 && conn != 18) conn = 26;
    Off3D nbr[26];
    const i32 nnb = build_conn3d_offsets(conn, nbr);
    const f64* ip = img.data();
    u8* op = out.data();
    fill(op, op + n, u8{0});

    ArenaTemp scratch = get_scratch(alloc);
    Array<u8> visited(n, u8{0}, scratch.allocator());
    Array<usize> comp(scratch.allocator());
    Array<usize> q(scratch.allocator());
    const i32 hi = as<i32>(H), wi = as<i32>(W), di = as<i32>(D);
    const usize hw = H * W;

    for (usize i = 0; i < n; ++i) {
        if (visited[i] != u8{0}) continue;
        visited[i] = u8{1};
        const f64 v0 = ip[i];
        if (is_nan(v0)) continue;
        comp.clear();
        q.clear();
        comp.push_back(i);
        q.push_back(i);
        bool has_higher = false;
        usize head = 0;
        while (head < q.size()) {
            const usize curr = q[head++];
            const i32 p = as<i32>(curr / hw);
            const usize rem = curr % hw;
            const i32 c = as<i32>(rem / H);
            const i32 r = as<i32>(rem % H);
            for (i32 k = 0; k < nnb; ++k) {
                const i32 nr = r + nbr[k].dr;
                const i32 nc = c + nbr[k].dc;
                const i32 np = p + nbr[k].dp;
                if (nr < 0 || nr >= hi || nc < 0 || nc >= wi || np < 0 || np >= di) continue;
                const usize nb = as<usize>(np) * hw + as<usize>(nc) * H + as<usize>(nr);
                const f64 vn = ip[nb];
                if (vn > v0) {
                    has_higher = true;
                } else if (vn == v0 && visited[nb] == u8{0}) {
                    visited[nb] = u8{1};
                    comp.push_back(nb);
                    q.push_back(nb);
                }
            }
        }
        if (!has_higher) {
            for (usize idx : comp) op[idx] = u8{1};
        }
    }
    return Error::ok();
}

Error imregionalmin_3d(VolRef<f64> img, i32 conn, MutVolRef<u8> out, Allocator* alloc) {
    const usize H = img.extent(0), W = img.extent(1), D = img.extent(2);
    const usize n = img.size();
    if (img.empty() || out.extent(0) != H || out.extent(1) != W || out.extent(2) != D) {
        return Error{ErrorCode::InvalidArgument, 0};
    }
    ArenaTemp scratch = get_scratch(alloc);
    Array<f64> inv(n, scratch.allocator());
    const f64* ip = img.data();
    for (usize i = 0; i < n; ++i) inv[i] = -ip[i];
    return imregionalmax_3d(VolRef<f64>(inv.as_ref(), H, W, D), conn, out, scratch.allocator());
}

Error imclearborder_nd(VolRef<u8> bw, i32 conn, MutVolRef<u8> out, Allocator* alloc) {
    const usize H = bw.extent(0), W = bw.extent(1), D = bw.extent(2);
    const usize n = bw.size();
    if (bw.empty() || out.extent(0) != H || out.extent(1) != W || out.extent(2) != D) {
        return Error{ErrorCode::InvalidArgument, 0};
    }
    if (D == 1) {
        return imclearborder_binary(MatRef<u8>(ArrayRef<u8>(bw.data(), n), H, W), conn,
                                    MutMatRef<u8>(MutArrayRef<u8>(out.data(), n), H, W), alloc);
    }
    ArenaTemp scratch = get_scratch(alloc);
    Array<f64> marker(n, 0.0, scratch.allocator());
    Array<f64> mask(n, 0.0, scratch.allocator());
    Array<f64> recon(n, 0.0, scratch.allocator());
    const u8* bp = bw.data();
    const usize hw = H * W;
    for (usize p = 0; p < D; ++p) {
        for (usize c = 0; c < W; ++c) {
            for (usize r = 0; r < H; ++r) {
                const usize idx = p * hw + c * H + r;
                if (bp[idx] != u8{0}) {
                    mask[idx] = 1.0;
                    if (on_selected_border(r, c, p, H, W, D, 0x3Fu)) marker[idx] = 1.0;
                }
            }
        }
    }
    KEEL_TRY(imreconstruct_3d(VolRef<f64>(marker.as_ref(), H, W, D),
                              VolRef<f64>(mask.as_ref(), H, W, D), conn,
                              MutVolRef<f64>(recon.as_mut_ref(), H, W, D), scratch.allocator()));
    u8* op = out.data();
    for (usize i = 0; i < n; ++i) {
        op[i] = (bp[i] != u8{0} && recon[i] == 0.0) ? u8{1} : u8{0};
    }
    return Error::ok();
}

Error imclearborder_nd(VolRef<f64> img, i32 conn, f64 class_min, MutVolRef<f64> out, Allocator* alloc) {
    const usize H = img.extent(0), W = img.extent(1), D = img.extent(2);
    const usize n = img.size();
    if (img.empty() || out.extent(0) != H || out.extent(1) != W || out.extent(2) != D) {
        return Error{ErrorCode::InvalidArgument, 0};
    }
    ArenaTemp scratch = get_scratch(alloc);
    Array<f64> recon(n, 0.0, scratch.allocator());
    KEEL_TRY(imkeepborder_nd(img, conn, 0x3Fu, class_min,
                             MutVolRef<f64>(recon.as_mut_ref(), H, W, D), scratch.allocator()));
    const f64* ip = img.data();
    f64* op = out.data();
    for (usize i = 0; i < n; ++i) {
        op[i] = ip[i] - recon[i];
    }
    return Error::ok();
}

Error imkeepborder_nd(VolRef<u8> bw, i32 conn, u32 border_mask, MutVolRef<u8> out, Allocator* alloc) {
    const usize H = bw.extent(0), W = bw.extent(1), D = bw.extent(2);
    const usize n = bw.size();
    if (bw.empty() || out.extent(0) != H || out.extent(1) != W || out.extent(2) != D) {
        return Error{ErrorCode::InvalidArgument, 0};
    }
    ArenaTemp scratch = get_scratch(alloc);
    Array<f64> marker(n, 0.0, scratch.allocator());
    Array<f64> mask(n, 0.0, scratch.allocator());
    Array<f64> recon(n, 0.0, scratch.allocator());
    const u8* bp = bw.data();
    const usize hw = H * W;
    for (usize p = 0; p < D; ++p) {
        for (usize c = 0; c < W; ++c) {
            for (usize r = 0; r < H; ++r) {
                const usize idx = p * hw + c * H + r;
                if (bp[idx] != u8{0}) {
                    mask[idx] = 1.0;
                    if (on_selected_border(r, c, p, H, W, D, border_mask)) marker[idx] = 1.0;
                }
            }
        }
    }
    if (D == 1) {
        KEEL_TRY(imreconstruct(MatRef<f64>(marker.as_ref(), H, W),
                               MatRef<f64>(mask.as_ref(), H, W), conn,
                               MutMatRef<f64>(recon.as_mut_ref(), H, W), scratch.allocator()));
    } else {
        KEEL_TRY(imreconstruct_3d(VolRef<f64>(marker.as_ref(), H, W, D),
                                  VolRef<f64>(mask.as_ref(), H, W, D), conn,
                                  MutVolRef<f64>(recon.as_mut_ref(), H, W, D), scratch.allocator()));
    }
    u8* op = out.data();
    for (usize i = 0; i < n; ++i) {
        op[i] = (recon[i] != 0.0) ? u8{1} : u8{0};
    }
    return Error::ok();
}

Error imkeepborder_nd(VolRef<f64> img, i32 conn, u32 border_mask, f64 class_min,
                      MutVolRef<f64> out, Allocator* alloc) {
    const usize H = img.extent(0), W = img.extent(1), D = img.extent(2);
    const usize n = img.size();
    if (img.empty() || out.extent(0) != H || out.extent(1) != W || out.extent(2) != D) {
        return Error{ErrorCode::InvalidArgument, 0};
    }
    ArenaTemp scratch = get_scratch(alloc);
    Array<f64> marker(n, class_min, scratch.allocator());
    const f64* ip = img.data();
    const usize hw = H * W;
    for (usize p = 0; p < D; ++p) {
        for (usize c = 0; c < W; ++c) {
            for (usize r = 0; r < H; ++r) {
                if (on_selected_border(r, c, p, H, W, D, border_mask)) {
                    const usize idx = p * hw + c * H + r;
                    marker[idx] = ip[idx];
                }
            }
        }
    }
    if (D == 1) {
        return imreconstruct(MatRef<f64>(marker.as_ref(), H, W),
                             MatRef<f64>(ArrayRef<f64>(img.data(), n), H, W), conn,
                             MutMatRef<f64>(MutArrayRef<f64>(out.data(), n), H, W), scratch.allocator());
    }
    return imreconstruct_3d(VolRef<f64>(marker.as_ref(), H, W, D), img, conn, out, scratch.allocator());
}

} // namespace stem::image
