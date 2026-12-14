#include "stem/image.h"

#include "keel/algo.h"
#include "keel/math.h"
#include "keel/memory.h"

namespace stem::image {

namespace {

[[nodiscard]] u16 read_u16(const u8* p, bool be) noexcept {
    if (be) {
        return as<u16>((as<u16>(p[0]) << 8u) | as<u16>(p[1]));
    }
    return as<u16>(as<u16>(p[0]) | (as<u16>(p[1]) << 8u));
}

[[nodiscard]] u32 read_u32(const u8* p, bool be) noexcept {
    if (be) {
        return (as<u32>(p[0]) << 24u) |
               (as<u32>(p[1]) << 16u) |
               (as<u32>(p[2]) << 8u) |
               as<u32>(p[3]);
    }
    return as<u32>(p[0]) |
           (as<u32>(p[1]) << 8u) |
           (as<u32>(p[2]) << 16u) |
           (as<u32>(p[3]) << 24u);
}

[[nodiscard]] u64 read_u64(const u8* p, bool be) noexcept {
    if (be) {
        return (as<u64>(read_u32(p, true)) << 32u) |
               as<u64>(read_u32(p + 4u, true));
    }
    return as<u64>(read_u32(p, false)) |
           (as<u64>(read_u32(p + 4u, false)) << 32u);
}

[[nodiscard]] char hex_upper_digit(u8 nibble) noexcept {
    return (nibble < 10u) ? as<char>('0' + nibble) : as<char>('A' + (nibble - 10u));
}

void append_hex4(String& out, u16 val) {
    out.push_back(hex_upper_digit(as<u8>((val >> 12u) & 0xFu)));
    out.push_back(hex_upper_digit(as<u8>((val >> 8u) & 0xFu)));
    out.push_back(hex_upper_digit(as<u8>((val >> 4u) & 0xFu)));
    out.push_back(hex_upper_digit(as<u8>(val & 0xFu)));
}

[[nodiscard]] bool parse_hex4(StringRef s, u16& out) noexcept {
    if (s.size() != 4u) return false;
    u16 acc = 0u;
    for (usize i = 0u; i < 4u; ++i) {
        const char c = s[i];
        u16 nib = 0u;
        if (c >= '0' && c <= '9') {
            nib = as<u16>(c - '0');
        } else if (c >= 'A' && c <= 'F') {
            nib = as<u16>(10 + (c - 'A'));
        } else if (c >= 'a' && c <= 'f') {
            nib = as<u16>(10 + (c - 'a'));
        } else {
            return false;
        }
        acc = as<u16>((acc << 4u) | nib);
    }
    out = acc;
    return true;
}

template <typename T>
void dicom_interleaved_rm_to_planar_cm_impl(ByteRef src, usize rows, usize cols, usize spp,
                                            usize frames, MutArrayRef<T> dst) noexcept {
    const usize total = rows * cols * spp * frames;
    if (total == 0u || src.size() < total * sizeof(T) || dst.size() < total) return;
    const u8* sb = src.data();
    T* dp = dst.data();
    if (spp == 1u && frames == 1u) {
        for (usize r = 0u; r < rows; ++r) {
            const u8* row_bytes = sb + r * cols * sizeof(T);
            for (usize c = 0u; c < cols; ++c) {
                T val{};
                keel::mem_copy(&val, row_bytes + c * sizeof(T), sizeof(T));
                dp[c * rows + r] = val;
            }
        }
        return;
    }

    for (usize f = 0u; f < frames; ++f) {
        for (usize r = 0u; r < rows; ++r) {
            for (usize c = 0u; c < cols; ++c) {
                const usize src_base = ((f * rows + r) * cols + c) * spp;
                for (usize ch = 0u; ch < spp; ++ch) {
                    T val{};
                    keel::mem_copy(&val, sb + (src_base + ch) * sizeof(T), sizeof(T));
                    const usize dst_idx = (((f * spp + ch) * cols + c) * rows) + r;
                    dp[dst_idx] = val;
                }
            }
        }
    }
}

template <typename T>
void dicom_planar_cm_to_interleaved_rm_impl(ArrayRef<T> src, usize rows, usize cols, usize spp,
                                            usize frames, MutArrayRef<u8> dst_bytes) noexcept {
    const usize total = rows * cols * spp * frames;
    if (total == 0u || src.size() < total || dst_bytes.size() < total * sizeof(T)) return;
    const T* sp = src.data();
    u8* db = dst_bytes.data();
    if (spp == 1u && frames == 1u) {
        for (usize r = 0u; r < rows; ++r) {
            u8* row_bytes = db + r * cols * sizeof(T);
            for (usize c = 0u; c < cols; ++c) {
                const T val = sp[c * rows + r];
                keel::mem_copy(row_bytes + c * sizeof(T), &val, sizeof(T));
            }
        }
        return;
    }

    for (usize f = 0u; f < frames; ++f) {
        for (usize r = 0u; r < rows; ++r) {
            for (usize c = 0u; c < cols; ++c) {
                const usize dst_base = ((f * rows + r) * cols + c) * spp;
                for (usize ch = 0u; ch < spp; ++ch) {
                    const usize src_idx = (((f * spp + ch) * cols + c) * rows) + r;
                    const T val = sp[src_idx];
                    keel::mem_copy(db + (dst_base + ch) * sizeof(T), &val, sizeof(T));
                }
            }
        }
    }
}

template <typename T>
void scatter_cc_label_impl(ArrayRef<f64> idx1, usize label, MutArrayRef<T> out) noexcept {
    const usize limit = out.size();
    T* dst = out.data();
    const T lv = as<T>(label);
    for (usize i = 0u; i < idx1.size(); ++i) {
        const usize idx = as<usize>(idx1[i]);
        if (idx > 0u && idx <= limit) {
            dst[idx - 1u] = lv;
        }
    }
}

void fill_linear_run_1based(f64*& cursor, usize base0, usize len) noexcept {
    f64* dst = cursor;
    const usize idx1 = base0 + 1u;
    for (usize i = 0u; i < len; ++i) {
        dst[i] = as<f64>(idx1 + i);
    }
    cursor = dst + len;
}

} // namespace

void dicom_decode_u16(ByteRef bytes, bool big_endian, MutArrayRef<u16> dst) noexcept {
    const usize n = keel::min(bytes.size() / 2u, dst.size());
    const u8* sb = bytes.data();
    for (usize i = 0u; i < n; ++i) {
        dst[i] = read_u16(sb + i * 2u, big_endian);
    }
}

void dicom_decode_i16(ByteRef bytes, bool big_endian, MutArrayRef<i16> dst) noexcept {
    const usize n = keel::min(bytes.size() / 2u, dst.size());
    const u8* sb = bytes.data();
    for (usize i = 0u; i < n; ++i) {
        dst[i] = as<i16>(read_u16(sb + i * 2u, big_endian));
    }
}

void dicom_decode_u32(ByteRef bytes, bool big_endian, MutArrayRef<u32> dst) noexcept {
    const usize n = keel::min(bytes.size() / 4u, dst.size());
    const u8* sb = bytes.data();
    for (usize i = 0u; i < n; ++i) {
        dst[i] = read_u32(sb + i * 4u, big_endian);
    }
}

void dicom_decode_i32(ByteRef bytes, bool big_endian, MutArrayRef<i32> dst) noexcept {
    const usize n = keel::min(bytes.size() / 4u, dst.size());
    const u8* sb = bytes.data();
    for (usize i = 0u; i < n; ++i) {
        dst[i] = as<i32>(read_u32(sb + i * 4u, big_endian));
    }
}

void dicom_decode_u64(ByteRef bytes, bool big_endian, MutArrayRef<u64> dst) noexcept {
    const usize n = keel::min(bytes.size() / 8u, dst.size());
    const u8* sb = bytes.data();
    for (usize i = 0u; i < n; ++i) {
        dst[i] = read_u64(sb + i * 8u, big_endian);
    }
}

void dicom_decode_i64(ByteRef bytes, bool big_endian, MutArrayRef<i64> dst) noexcept {
    const usize n = keel::min(bytes.size() / 8u, dst.size());
    const u8* sb = bytes.data();
    for (usize i = 0u; i < n; ++i) {
        dst[i] = as<i64>(read_u64(sb + i * 8u, big_endian));
    }
}

void dicom_decode_f32(ByteRef bytes, bool big_endian, MutArrayRef<f32> dst) noexcept {
    const usize n = keel::min(bytes.size() / 4u, dst.size());
    const u8* sb = bytes.data();
    for (usize i = 0u; i < n; ++i) {
        const u32 bits = read_u32(sb + i * 4u, big_endian);
        f32 v = 0.0f;
        keel::mem_copy(&v, &bits, sizeof(f32));
        dst[i] = v;
    }
}

void dicom_decode_f64(ByteRef bytes, bool big_endian, MutArrayRef<f64> dst) noexcept {
    const usize n = keel::min(bytes.size() / 8u, dst.size());
    const u8* sb = bytes.data();
    for (usize i = 0u; i < n; ++i) {
        const u64 bits = read_u64(sb + i * 8u, big_endian);
        f64 v = 0.0;
        keel::mem_copy(&v, &bits, sizeof(f64));
        dst[i] = v;
    }
}

String dicom_format_private_tag(u16 group, u16 element, Allocator* alloc) {
    String s(alloc);
    s.reserve(17u);
    s.append("Private_");
    append_hex4(s, group);
    s.push_back('_');
    append_hex4(s, element);
    return s;
}

bool dicom_parse_private_tag(StringRef name, u16& group, u16& element) noexcept {
    if (name.size() != 17u || !name.starts_with("Private_") || name[12] != '_') {
        return false;
    }
    return parse_hex4(name.substr(8u, 4u), group) && parse_hex4(name.substr(13u, 4u), element);
}

u16 dicom_palette_bits_per_entry(ByteRef desc_bytes, bool big_endian) noexcept {
    if (desc_bytes.size() >= 6u) {
        const u16 bpe = read_u16(desc_bytes.data() + 4u, big_endian);
        if (bpe == 8u || bpe == 16u) return bpe;
    }
    return 16u;
}

void dicom_decode_palette_lut(ByteRef r_bytes, bool r_be, ByteRef g_bytes, bool g_be,
                              ByteRef b_bytes, bool b_be, usize n, f64 scale,
                              MutArrayRef<f64> out_n_by_3) noexcept {
    if (n == 0u || out_n_by_3.size() < 3u * n) return;
    if (r_bytes.size() < 2u * n || g_bytes.size() < 2u * n || b_bytes.size() < 2u * n) return;
    const u8* rp = r_bytes.data();
    const u8* gp = g_bytes.data();
    const u8* bp = b_bytes.data();
    f64* dst = out_n_by_3.data();
    for (usize i = 0u; i < n; ++i) {
        const u16 rv = read_u16(rp + i * 2u, r_be);
        const u16 gv = read_u16(gp + i * 2u, g_be);
        const u16 bv = read_u16(bp + i * 2u, b_be);
        dst[i] = keel::clamp(as<f64>(rv) / scale, 0.0, 1.0);
        dst[n + i] = keel::clamp(as<f64>(gv) / scale, 0.0, 1.0);
        dst[2u * n + i] = keel::clamp(as<f64>(bv) / scale, 0.0, 1.0);
    }
}

void dicom_interleaved_rm_to_planar_cm(ByteRef src, usize rows, usize cols, usize spp,
                                       usize frames, MutArrayRef<u8> dst) noexcept {
    dicom_interleaved_rm_to_planar_cm_impl(src, rows, cols, spp, frames, dst);
}

void dicom_interleaved_rm_to_planar_cm(ByteRef src, usize rows, usize cols, usize spp,
                                       usize frames, MutArrayRef<i8> dst) noexcept {
    dicom_interleaved_rm_to_planar_cm_impl(src, rows, cols, spp, frames, dst);
}

void dicom_interleaved_rm_to_planar_cm(ByteRef src, usize rows, usize cols, usize spp,
                                       usize frames, MutArrayRef<u16> dst) noexcept {
    dicom_interleaved_rm_to_planar_cm_impl(src, rows, cols, spp, frames, dst);
}

void dicom_interleaved_rm_to_planar_cm(ByteRef src, usize rows, usize cols, usize spp,
                                       usize frames, MutArrayRef<i16> dst) noexcept {
    dicom_interleaved_rm_to_planar_cm_impl(src, rows, cols, spp, frames, dst);
}

void dicom_interleaved_rm_to_planar_cm(ByteRef src, usize rows, usize cols, usize spp,
                                       usize frames, MutArrayRef<u32> dst) noexcept {
    dicom_interleaved_rm_to_planar_cm_impl(src, rows, cols, spp, frames, dst);
}

void dicom_interleaved_rm_to_planar_cm(ByteRef src, usize rows, usize cols, usize spp,
                                       usize frames, MutArrayRef<i32> dst) noexcept {
    dicom_interleaved_rm_to_planar_cm_impl(src, rows, cols, spp, frames, dst);
}

void dicom_planar_cm_logical_to_interleaved_rm(ArrayRef<u8> src_logical, usize rows, usize cols,
                                               usize spp, usize frames,
                                               MutArrayRef<u8> dst_bytes) noexcept {
    dicom_planar_cm_to_interleaved_rm_impl(src_logical, rows, cols, spp, frames, dst_bytes);
    const usize count = rows * cols * spp * frames;
    const usize lim = keel::min(count, dst_bytes.size());
    for (usize i = 0u; i < lim; ++i) {
        dst_bytes[i] = (dst_bytes[i] != 0u) ? u8{1u} : u8{0u};
    }
}

void dicom_planar_cm_to_interleaved_rm(ArrayRef<u8> src, usize rows, usize cols, usize spp,
                                       usize frames, MutArrayRef<u8> dst_bytes) noexcept {
    dicom_planar_cm_to_interleaved_rm_impl(src, rows, cols, spp, frames, dst_bytes);
}

void dicom_planar_cm_to_interleaved_rm(ArrayRef<i8> src, usize rows, usize cols, usize spp,
                                       usize frames, MutArrayRef<u8> dst_bytes) noexcept {
    dicom_planar_cm_to_interleaved_rm_impl(src, rows, cols, spp, frames, dst_bytes);
}

void dicom_planar_cm_to_interleaved_rm(ArrayRef<u16> src, usize rows, usize cols, usize spp,
                                       usize frames, MutArrayRef<u8> dst_bytes) noexcept {
    dicom_planar_cm_to_interleaved_rm_impl(src, rows, cols, spp, frames, dst_bytes);
}

void dicom_planar_cm_to_interleaved_rm(ArrayRef<i16> src, usize rows, usize cols, usize spp,
                                       usize frames, MutArrayRef<u8> dst_bytes) noexcept {
    dicom_planar_cm_to_interleaved_rm_impl(src, rows, cols, spp, frames, dst_bytes);
}

void dicom_planar_cm_to_interleaved_rm(ArrayRef<u32> src, usize rows, usize cols, usize spp,
                                       usize frames, MutArrayRef<u8> dst_bytes) noexcept {
    dicom_planar_cm_to_interleaved_rm_impl(src, rows, cols, spp, frames, dst_bytes);
}

void dicom_planar_cm_to_interleaved_rm(ArrayRef<i32> src, usize rows, usize cols, usize spp,
                                       usize frames, MutArrayRef<u8> dst_bytes) noexcept {
    dicom_planar_cm_to_interleaved_rm_impl(src, rows, cols, spp, frames, dst_bytes);
}

void dicom_planar_cm_unit_f64_to_interleaved_rm_u16(ArrayRef<f64> src_unit, usize rows, usize cols,
                                                    usize spp, usize frames,
                                                    MutArrayRef<u8> dst_bytes) noexcept {
    const usize total = rows * cols * spp * frames;
    if (total == 0u || src_unit.size() < total || dst_bytes.size() < total * sizeof(u16)) return;
    const f64* sp = src_unit.data();
    u8* db = dst_bytes.data();
    for (usize f = 0u; f < frames; ++f) {
        for (usize r = 0u; r < rows; ++r) {
            for (usize c = 0u; c < cols; ++c) {
                const usize dst_base = ((f * rows + r) * cols + c) * spp;
                for (usize ch = 0u; ch < spp; ++ch) {
                    const usize src_idx = (((f * spp + ch) * cols + c) * rows) + r;
                    const f64 v = sp[src_idx];
                    const f64 clamped = keel::is_nan(v) ? 0.0 : keel::clamp(v, 0.0, 1.0);
                    const u16 q = as<u16>(keel::round(clamped * 65535.0));
                    keel::mem_copy(db + (dst_base + ch) * sizeof(u16), &q, sizeof(u16));
                }
            }
        }
    }
}

bool has_label_gt_one(ArrayRef<f64> vals) noexcept {
    for (usize i = 0u; i < vals.size(); ++i) {
        if (vals[i] > 1.5) return true;
    }
    return false;
}

i32 extract_rounded_labels(ArrayRef<f64> src, MutArrayRef<i32> dst) noexcept {
    const usize n = keel::min(src.size(), dst.size());
    i32 max_lab = 0;
    for (usize i = 0u; i < n; ++i) {
        const f64 x = src[i];
        const i32 v = (!keel::is_finite(x) || x <= 0.0) ? 0 : keel::round_sat<i32>(x);
        dst[i] = v;
        if (v > max_lab) max_lab = v;
    }
    return max_lab;
}

void bw_runs_count_per_label(ArrayRef<BwColumnRun> runs, MutArrayRef<usize> counts) noexcept {
    keel::zero(counts);
    const usize k_max = counts.size();
    for (usize i = 0u; i < runs.size(); ++i) {
        const BwColumnRun& run = runs[i];
        if (run.label <= 0) continue;
        const usize k = as<usize>(run.label - 1);
        if (k < k_max) {
            counts[k] += as<usize>(run.r1 - run.r0 + 1);
        }
    }
}

void bw_runs_scatter_linear_1based(ArrayRef<BwColumnRun> runs, usize H,
                                   MutArrayRef<f64*> cursors) noexcept {
    const usize k_max = cursors.size();
    for (usize i = 0u; i < runs.size(); ++i) {
        const BwColumnRun& run = runs[i];
        if (run.label <= 0) continue;
        const usize k = as<usize>(run.label - 1);
        if (k < k_max && cursors[k] != nullptr) {
            fill_linear_run_1based(cursors[k], as<usize>(run.c) * H + as<usize>(run.r0),
                                   as<usize>(run.r1 - run.r0 + 1));
        }
    }
}

void scatter_cc_label_1based(ArrayRef<f64> idx1, usize label, MutArrayRef<u8> out) noexcept {
    scatter_cc_label_impl(idx1, label, out);
}

void scatter_cc_label_1based(ArrayRef<f64> idx1, usize label, MutArrayRef<u16> out) noexcept {
    scatter_cc_label_impl(idx1, label, out);
}

void scatter_cc_label_1based(ArrayRef<f64> idx1, usize label, MutArrayRef<u32> out) noexcept {
    scatter_cc_label_impl(idx1, label, out);
}

void scatter_cc_label_1based(ArrayRef<f64> idx1, usize label, MutArrayRef<f64> out) noexcept {
    scatter_cc_label_impl(idx1, label, out);
}

i32 parse_cc2bw_keep_mask(ArrayRef<f64> vals, bool is_logical, usize K,
                          MutArrayRef<u8> keep_out) noexcept {
    if (keep_out.size() < K) return 1;
    keel::zero_n(keep_out.data(), K);
    if (is_logical) {
        if (vals.size() != K) return 1;
        for (usize i = 0u; i < K; ++i) {
            keep_out[i] = (vals[i] != 0.0) ? u8{1u} : u8{0u};
        }
        return 0;
    }
    for (usize i = 0u; i < vals.size(); ++i) {
        const f64 v = vals[i];
        if (!keel::is_finite(v) || v <= 0.0 || keel::floor(v) != v) {
            return 2;
        }
        const usize idx = as<usize>(v);
        if (idx > K) {
            return 3;
        }
        keep_out[idx - 1u] = u8{1u};
    }
    return 0;
}

bool is_known_regionprop_name(StringRef name) noexcept {
    static constexpr const char* kKnown[] = {
        "all", "basic",
        "area", "centroid", "boundingbox", "perimeter",
        "filledarea", "eulernumber",
        "majoraxislength", "minoraxislength", "eccentricity", "orientation",
        "equivdiameter", "extent", "pixelidxlist", "pixellist",
        "meanintensity", "maxintensity", "minintensity",
        "weightedcentroid", "pixelvalues",
    };
    for (usize i = 0u; i < sizeof(kKnown) / sizeof(kKnown[0]); ++i) {
        if (name.equals_ignore_ascii_case(kKnown[i])) return true;
    }
    return false;
}

void regionprops_accumulate_from_runs(ArrayRef<BwColumnRun> runs, usize H,
                                      MutArrayRef<f64*> pix_idx_cur,
                                      MutArrayRef<f64*> pix_col_cur,
                                      MutArrayRef<f64*> pix_row_cur,
                                      ArrayRef<f64> intensity, bool want_wcent,
                                      MutArrayRef<RegionIntensityStats> stats_out,
                                      MutArrayRef<f64*> pix_val_cur) noexcept {
    const bool need_intensity = !stats_out.empty() && !intensity.empty();
    for (usize k = 0u; k < stats_out.size(); ++k) {
        stats_out[k] = RegionIntensityStats{
            0.0, 0.0, 0.0, -Limits<f64>::infinity(), Limits<f64>::infinity()
        };
    }
    const bool w_pix_idx = !pix_idx_cur.empty();
    const bool w_pix_list = !pix_col_cur.empty() && !pix_row_cur.empty();
    const bool w_pix_val = !pix_val_cur.empty();

    if (w_pix_idx && !w_pix_list && !need_intensity) {
        bw_runs_scatter_linear_1based(runs, H, pix_idx_cur);
        return;
    }

    const f64* idata = intensity.data();
    const usize in_n = intensity.size();
    for (usize ri = 0u; ri < runs.size(); ++ri) {
        const BwColumnRun& run = runs[ri];
        if (run.label <= 0) continue;
        const usize k = as<usize>(run.label - 1);
        const usize col0 = as<usize>(run.c);
        const usize r0 = as<usize>(run.r0);
        const usize len = as<usize>(run.r1 - run.r0 + 1);
        const usize base0 = col0 * H + r0;
        const f64 x1 = as<f64>(col0 + 1u);

        if (w_pix_idx && k < pix_idx_cur.size() && pix_idx_cur[k] != nullptr) {
            fill_linear_run_1based(pix_idx_cur[k], base0, len);
        }
        if (w_pix_list && k < pix_col_cur.size() && pix_col_cur[k] != nullptr) {
            keel::fill_n(pix_col_cur[k], len, x1);
            pix_col_cur[k] += len;
            fill_linear_run_1based(pix_row_cur[k], r0, len);
        }
        if (need_intensity && k < stats_out.size()) {
            RegionIntensityStats& acc = stats_out[k];
            f64* pv = (w_pix_val && k < pix_val_cur.size()) ? pix_val_cur[k] : nullptr;
            f64 run_sum_i = 0.0;
            const usize r1_base = r0 + 1u;
            for (usize i = 0u; i < len; ++i) {
                const usize pos = base0 + i;
                const f64 iv = (pos < in_n) ? idata[pos] : 0.0;
                run_sum_i += iv;
                if (iv > acc.max_i) acc.max_i = iv;
                if (iv < acc.min_i) acc.min_i = iv;
                if (want_wcent) {
                    acc.sum_iy += iv * as<f64>(r1_base + i);
                }
                if (pv != nullptr) {
                    pv[i] = iv;
                }
            }
            acc.sum_i += run_sum_i;
            if (want_wcent) {
                acc.sum_ix += run_sum_i * x1;
            }
            if (pv != nullptr) {
                pix_val_cur[k] = pv + len;
            }
        }
    }
}

void regionprops_accumulate_from_labels(ArrayRef<i32> labels, usize H, usize W, usize K,
                                        MutArrayRef<f64*> pix_idx_cur,
                                        MutArrayRef<f64*> pix_col_cur,
                                        MutArrayRef<f64*> pix_row_cur,
                                        ArrayRef<f64> intensity, bool want_wcent,
                                        MutArrayRef<RegionIntensityStats> stats_out,
                                        MutArrayRef<f64*> pix_val_cur) noexcept {
    const bool need_intensity = !stats_out.empty() && !intensity.empty();
    for (usize k = 0u; k < stats_out.size(); ++k) {
        stats_out[k] = RegionIntensityStats{
            0.0, 0.0, 0.0, -Limits<f64>::infinity(), Limits<f64>::infinity()
        };
    }
    const bool w_pix_idx = !pix_idx_cur.empty();
    const bool w_pix_list = !pix_col_cur.empty() && !pix_row_cur.empty();
    const bool w_pix_val = !pix_val_cur.empty();
    const i32* ld = labels.data();
    const f64* idata = intensity.data();
    const usize in_n = intensity.size();
    if (labels.size() < H * W) return;

    for (usize c = 0u; c < W; ++c) {
        const usize col_off = c * H;
        const f64 x1 = as<f64>(c + 1u);
        for (usize r = 0u; r < H; ++r) {
            const usize z = col_off + r;
            const i32 lab = ld[z];
            if (lab <= 0 || as<usize>(lab) > K) continue;
            const usize k = as<usize>(lab - 1);
            const f64 y1 = as<f64>(r + 1u);
            if (w_pix_idx && k < pix_idx_cur.size() && pix_idx_cur[k] != nullptr) {
                *pix_idx_cur[k]++ = as<f64>(z + 1u);
            }
            if (w_pix_list && k < pix_col_cur.size() && pix_col_cur[k] != nullptr) {
                *pix_col_cur[k]++ = x1;
                *pix_row_cur[k]++ = y1;
            }
            if (need_intensity && k < stats_out.size()) {
                RegionIntensityStats& acc = stats_out[k];
                const f64 iv = (z < in_n) ? idata[z] : 0.0;
                acc.sum_i += iv;
                if (iv > acc.max_i) acc.max_i = iv;
                if (iv < acc.min_i) acc.min_i = iv;
                if (want_wcent) {
                    acc.sum_ix += iv * x1;
                    acc.sum_iy += iv * y1;
                }
                if (w_pix_val && k < pix_val_cur.size() && pix_val_cur[k] != nullptr) {
                    *pix_val_cur[k]++ = iv;
                }
            }
        }
    }
}

void roicolor_range(ArrayRef<f64> a, f64 lo, f64 hi, MutArrayRef<u8> out) noexcept {
    const usize n = keel::min(a.size(), out.size());
    for (usize i = 0u; i < n; ++i) {
        const f64 v = a[i];
        out[i] = (v >= lo && v <= hi) ? u8{1u} : u8{0u};
    }
}

void roicolor_values(ArrayRef<f64> a, ArrayRef<f64> vals, MutArrayRef<u8> out) noexcept {
    const usize n = keel::min(a.size(), out.size());
    const usize m = vals.size();
    for (usize i = 0u; i < n; ++i) {
        const f64 v = a[i];
        u8 b = 0u;
        for (usize k = 0u; k < m; ++k) {
            if (v == vals[k]) {
                b = 1u;
                break;
            }
        }
        out[i] = b;
    }
}

void coords_1based_to_0based_i32(ArrayRef<f64> src_1based, MutArrayRef<i32> dst_0based) noexcept {
    const usize n = keel::min(src_1based.size(), dst_0based.size());
    for (usize i = 0u; i < n; ++i) {
        dst_0based[i] = as<i32>(src_1based[i]) - 1;
    }
}

void nonzero_indices_1based(ArrayRef<u8> mask, Array<f64>& out_idx1) {
    out_idx1.clear();
    for (usize i = 0u; i < mask.size(); ++i) {
        if (mask[i] != 0u) {
            out_idx1.push_back(as<f64>(i + 1u));
        }
    }
}

void mask_zero_where_false(MutArrayRef<f64> data, ArrayRef<u8> mask) noexcept {
    const usize n = keel::min(data.size(), mask.size());
    for (usize i = 0u; i < n; ++i) {
        if (mask[i] == 0u) data[i] = 0.0;
    }
}

void logical_not_u8(ArrayRef<u8> src, MutArrayRef<u8> dst) noexcept {
    const usize n = keel::min(src.size(), dst.size());
    for (usize i = 0u; i < n; ++i) {
        dst[i] = (src[i] == 0u) ? u8{1u} : u8{0u};
    }
}

void logical_and_u8(ArrayRef<u8> a, ArrayRef<u8> b, MutArrayRef<u8> dst) noexcept {
    const usize n = keel::min(dst.size(), keel::min(a.size(), b.size()));
    for (usize i = 0u; i < n; ++i) {
        dst[i] = (a[i] != 0u && b[i] != 0u) ? u8{1u} : u8{0u};
    }
}

void logical_and_not_u8(ArrayRef<u8> a, ArrayRef<u8> b, MutArrayRef<u8> dst) noexcept {
    const usize n = keel::min(dst.size(), keel::min(a.size(), b.size()));
    for (usize i = 0u; i < n; ++i) {
        dst[i] = (a[i] != 0u && b[i] == 0u) ? u8{1u} : u8{0u};
    }
}

void mmgradm_diff_f64(ArrayRef<f64> dil, ArrayRef<f64> ero, MutArrayRef<f64> dst) noexcept {
    const usize n = dst.size();
    if (dil.empty()) {
        const usize lim = keel::min(n, ero.size());
        for (usize i = 0u; i < lim; ++i) {
            dst[i] = -ero[i];
        }
        return;
    }
    if (ero.empty()) {
        const usize lim = keel::min(n, dil.size());
        for (usize i = 0u; i < lim; ++i) {
            dst[i] = dil[i];
        }
        return;
    }
    const usize lim = keel::min(n, keel::min(dil.size(), ero.size()));
    for (usize i = 0u; i < lim; ++i) {
        dst[i] = dil[i] - ero[i];
    }
}

i32 validate_applylut_length(usize lut_len, usize& n_out) noexcept {
    n_out = 0u;
    if (lut_len == 0u) return 1;
    usize nq = 0u;
    while (nq < (sizeof(usize) * 8u - 1u) && (usize{1u} << nq) < lut_len) {
        ++nq;
    }
    if ((usize{1u} << nq) != lut_len) return 2;
    const usize n = as<usize>(keel::round(keel::sqrt(as<f64>(nq))));
    if (n * n != nq) return 3;
    n_out = n;
    return 0;
}

void makelut_fill_neighborhood(usize k, i32 nq, MutArrayRef<u8> nhood_out) noexcept {
    const i32 lim = keel::min(nq, as<i32>(nhood_out.size()));
    for (i32 i = 0; i < lim; ++i) {
        nhood_out[as<usize>(i)] = as<u8>((k >> (nq - 1 - i)) & usize{1u});
    }
}

} // namespace stem::image
