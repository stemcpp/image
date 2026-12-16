#pragma once

#include "keel/array.h"
#include "keel/complex.h"
#include "keel/core.h"
#include "keel/error.h"
#include "keel/md_ref.h"
#include "keel/memory.h"
#include "keel/ref.h"
#include "keel/result.h"
#include "keel/string.h"

namespace stem::image {

using keel::Allocator;
using keel::Array;
using keel::ArrayRef;
using keel::as;
using keel::ByteRef;
using keel::c64;
using keel::Error;
using keel::ErrorCode;
using keel::f32;
using keel::f64;
using keel::i8;
using keel::i16;
using keel::i32;
using keel::i64;
using keel::isize;
using keel::IsSame;
using keel::Limits;
using keel::MatRef;
using keel::MutArrayRef;
using keel::MutByteRef;
using keel::MutMatRef;
using keel::MutVolRef;
using keel::Result;
using keel::String;
using keel::StringRef;
using keel::u8;
using keel::u16;
using keel::u32;
using keel::u64;
using keel::usize;
using keel::VolRef;

struct Color3 {
    f64 c0 = 0.0;
    f64 c1 = 0.0;
    f64 c2 = 0.0;
};

struct OtsuResult {
    f64 threshold = 0.0;     // Normalized threshold in [0, 1] (`bin_level / (L - 1)`)
    f64 effectiveness = 0.0; // Separability metric eta = sigma_b^2 / sigma_T^2 in [0, 1]
    f64 bin_level = 0.0;     // 0-based mean of tied optimal bin indices
};

// ============================================================================
// Raster Bridge: Interleaved RowMajor (keel::imagefile) <-> Planar ColMajor
// ============================================================================
// Underlying values match `keel::imagefile::SampleType` 1-for-1 without requiring
// downstream consumers of `stem::image` to link image codecs unless needed.
enum class PixelSampleType : u8 {
    U8 = 0,
    U16 = 1,
    U32 = 2,
    I8 = 3,
    I16 = 4,
    I32 = 5,
    F32 = 6,
    F64 = 7,
};

// Converts row-major interleaved pixels (`height` rows of `width * channels` samples) into
// column-major planar `height x width x channels` floating-point data.
// When `normalize_integers == true`:
//   - unsigned integers `U8/U16/U32` map `[0, max] -> [0.0, 1.0]`
//   - signed integers `I8/I16/I32` map `[min, max] -> [0.0, 1.0]` (`(v - min) / (max - min)`)
[[nodiscard]] Error interleaved_to_planar(ByteRef interleaved, usize width, usize height,
                                          usize channels, usize row_stride_bytes,
                                          PixelSampleType sample_type, bool normalize_integers,
                                          MutVolRef<f64> out_planar) noexcept;
[[nodiscard]] inline Error interleaved_to_planar(ByteRef interleaved, usize width, usize height,
                                                 usize channels, usize row_stride_bytes,
                                                 PixelSampleType sample_type,
                                                 MutVolRef<f64> out_planar) noexcept {
    return interleaved_to_planar(interleaved, width, height, channels, row_stride_bytes,
                                 sample_type, true, out_planar);
}

[[nodiscard]] Error planar_to_interleaved(VolRef<f64> in_planar, usize row_stride_bytes,
                                          PixelSampleType sample_type, bool normalized_integers,
                                          MutByteRef out_interleaved) noexcept;
[[nodiscard]] inline Error planar_to_interleaved(VolRef<f64> in_planar, usize row_stride_bytes,
                                                 PixelSampleType sample_type,
                                                 MutByteRef out_interleaved) noexcept {
    return planar_to_interleaved(in_planar, row_stride_bytes, sample_type, true, out_interleaved);
}

[[nodiscard]] Error interleaved_to_planar(ByteRef interleaved, usize width, usize height,
                                          usize channels, usize row_stride_bytes,
                                          PixelSampleType sample_type, bool normalize_integers,
                                          MutVolRef<f32> out_planar) noexcept;
[[nodiscard]] inline Error interleaved_to_planar(ByteRef interleaved, usize width, usize height,
                                                 usize channels, usize row_stride_bytes,
                                                 PixelSampleType sample_type,
                                                 MutVolRef<f32> out_planar) noexcept {
    return interleaved_to_planar(interleaved, width, height, channels, row_stride_bytes,
                                 sample_type, true, out_planar);
}

[[nodiscard]] Error planar_to_interleaved(VolRef<f32> in_planar, usize row_stride_bytes,
                                          PixelSampleType sample_type, bool normalized_integers,
                                          MutByteRef out_interleaved) noexcept;
[[nodiscard]] inline Error planar_to_interleaved(VolRef<f32> in_planar, usize row_stride_bytes,
                                                 PixelSampleType sample_type,
                                                 MutByteRef out_interleaved) noexcept {
    return planar_to_interleaved(in_planar, row_stride_bytes, sample_type, true, out_interleaved);
}

namespace detail {
template <typename V>
concept ImageViewLike = requires(const V& v) {
    v.width;
    v.height;
    v.channels;
    v.sample_type;
    v.pixels;
};

template <typename V>
concept MutImageViewLike = requires(V& v) {
    v.width;
    v.height;
    v.channels;
    v.sample_type;
    { MutByteRef(v.pixels.data(), v.pixels.size()) };
};

template <typename V>
[[nodiscard]] constexpr usize view_stride_bytes(const V& v) noexcept {
    if constexpr (requires { v.row_stride_bytes(); }) {
        return v.row_stride_bytes();
    } else if constexpr (requires { v.row_stride_bytes; }) {
        return v.row_stride_bytes;
    } else {
        return 0u;
    }
}

[[nodiscard]] constexpr usize bridge_sample_bytes(PixelSampleType sample_type) noexcept {
    switch (sample_type) {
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
} // namespace detail

// Direct zero-dependency bridge for `keel::imagefile::ImageView` / `MutImageView` / `Image`.
template <detail::ImageViewLike View, typename T>
    requires(IsSame<T, f32> || IsSame<T, f64>)
[[nodiscard]] inline Error image_to_planar(const View& view, bool normalize_integers,
                                           MutVolRef<T> out_planar) noexcept {
    return interleaved_to_planar(ByteRef(view.pixels.data(), view.pixels.size()),
                                 as<usize>(view.width), as<usize>(view.height),
                                 as<usize>(view.channels), detail::view_stride_bytes(view),
                                 static_cast<PixelSampleType>(as<u8>(view.sample_type)),
                                 normalize_integers, out_planar);
}

template <detail::ImageViewLike View, typename T>
    requires(IsSame<T, f32> || IsSame<T, f64>)
[[nodiscard]] inline Error image_to_planar(const View& view, MutVolRef<T> out_planar) noexcept {
    return image_to_planar(view, true, out_planar);
}

template <detail::ImageViewLike View, typename T>
    requires(IsSame<T, f32> || IsSame<T, f64>)
[[nodiscard]] inline Error image_to_planar(const View& view, bool normalize_integers,
                                           MutMatRef<T> out_gray) noexcept {
    if (out_gray.empty()) return Error{ErrorCode::InvalidArgument, 0};
    return image_to_planar(
        view, normalize_integers,
        MutVolRef<T>(MutArrayRef<T>(out_gray.data(), out_gray.size()), out_gray.rows(),
                     out_gray.cols(), 1u));
}

template <detail::ImageViewLike View, typename T>
    requires(IsSame<T, f32> || IsSame<T, f64>)
[[nodiscard]] inline Error image_to_planar(const View& view, MutMatRef<T> out_gray) noexcept {
    return image_to_planar(view, true, out_gray);
}

template <detail::MutImageViewLike MutView, typename T>
    requires(IsSame<T, f32> || IsSame<T, f64>)
[[nodiscard]] inline Error planar_to_image(VolRef<T> in_planar, bool normalized_integers,
                                           MutView& dst_view) noexcept {
    if (in_planar.empty() || as<usize>(dst_view.height) != in_planar.extent(0) ||
        as<usize>(dst_view.width) != in_planar.extent(1) ||
        as<usize>(dst_view.channels) != in_planar.extent(2)) {
        return Error{ErrorCode::InvalidArgument, 0};
    }
    return planar_to_interleaved(
        in_planar, detail::view_stride_bytes(dst_view),
        static_cast<PixelSampleType>(as<u8>(dst_view.sample_type)), normalized_integers,
        MutByteRef(dst_view.pixels.data(), dst_view.pixels.size()));
}

template <detail::MutImageViewLike MutView, typename T>
    requires(IsSame<T, f32> || IsSame<T, f64>)
[[nodiscard]] inline Error planar_to_image(VolRef<T> in_planar, MutView& dst_view) noexcept {
    return planar_to_image(in_planar, true, dst_view);
}

template <detail::MutImageViewLike MutView, typename T>
    requires(IsSame<T, f32> || IsSame<T, f64>)
[[nodiscard]] inline Error planar_to_image(MatRef<T> in_gray, bool normalized_integers,
                                           MutView& dst_view) noexcept {
    if (in_gray.empty()) return Error{ErrorCode::InvalidArgument, 0};
    return planar_to_image(
        VolRef<T>(ArrayRef<T>(in_gray.data(), in_gray.size()), in_gray.rows(), in_gray.cols(), 1u),
        normalized_integers, dst_view);
}

template <detail::MutImageViewLike MutView, typename T>
    requires(IsSame<T, f32> || IsSame<T, f64>)
[[nodiscard]] inline Error planar_to_image(MatRef<T> in_gray, MutView& dst_view) noexcept {
    return planar_to_image(in_gray, true, dst_view);
}

template <typename Img, typename T>
    requires(IsSame<T, f32> || IsSame<T, f64>)
[[nodiscard]] inline Result<Img> planar_to_image(
    VolRef<T> in_planar, PixelSampleType sample_type = PixelSampleType::U8,
    bool normalized_integers = true, Allocator* alloc = nullptr) {
    if (in_planar.empty()) return ErrorCode::InvalidArgument;
    const usize h = in_planar.extent(0);
    const usize w = in_planar.extent(1);
    const usize ch = in_planar.extent(2);
    if (w > Limits<u32>::kMax || h > Limits<u32>::kMax || ch > Limits<u16>::kMax) {
        return ErrorCode::OutOfRange;
    }
    const usize bps = detail::bridge_sample_bytes(sample_type);
    if (bps == 0u) return ErrorCode::InvalidArgument;
    if (in_planar.size() > Limits<usize>::kMax / bps) {
        return ErrorCode::OutOfRange;
    }
    Img out;
    out.width = as<u32>(w);
    out.height = as<u32>(h);
    out.channels = as<u16>(ch);
    out.sample_type = static_cast<decltype(out.sample_type)>(as<u8>(sample_type));
    out.pixels = Array<u8>(in_planar.size() * bps, u8{0}, alloc);
    if (const Error err = planar_to_interleaved(in_planar, 0u, sample_type, normalized_integers,
                                                MutByteRef(out.pixels.data(), out.pixels.size()));
        !err.is_ok()) [[unlikely]] {
        return err;
    }
    return out;
}

// ============================================================================
// Color-Space Conversions (Per-Pixel)
// ============================================================================

[[nodiscard]] f64 rgb_to_gray(f64 r, f64 g, f64 b) noexcept;

[[nodiscard]] f64 srgb_to_linear(f64 c) noexcept;
[[nodiscard]] f64 linear_to_srgb(f64 c) noexcept;

[[nodiscard]] Color3 rgb_to_hsv(f64 r, f64 g, f64 b) noexcept;
[[nodiscard]] Color3 hsv_to_rgb(f64 h, f64 s, f64 v) noexcept;

[[nodiscard]] Color3 rgb_to_ntsc(f64 r, f64 g, f64 b) noexcept;
[[nodiscard]] Color3 ntsc_to_rgb(f64 y, f64 i, f64 q) noexcept;

[[nodiscard]] Color3 rgb_to_ycbcr(f64 r, f64 g, f64 b) noexcept;
[[nodiscard]] Color3 ycbcr_to_rgb(f64 y, f64 cb, f64 cr) noexcept;

[[nodiscard]] Color3 rgb_to_xyz(f64 r, f64 g, f64 b) noexcept;
[[nodiscard]] Color3 xyz_to_rgb(f64 x, f64 y, f64 z) noexcept;

[[nodiscard]] Color3 xyz_to_lab(f64 x, f64 y, f64 z) noexcept;
[[nodiscard]] Color3 lab_to_xyz(f64 l, f64 a, f64 b) noexcept;

[[nodiscard]] Color3 rgb_to_lab(f64 r, f64 g, f64 b) noexcept;
[[nodiscard]] Color3 lab_to_rgb(f64 l, f64 a, f64 b) noexcept;

// ============================================================================
// Color-Space Conversions (Planar Batches)
// ============================================================================

[[nodiscard]] Error rgb_to_gray_planar(ArrayRef<f64> r, ArrayRef<f64> g, ArrayRef<f64> b,
                                       MutArrayRef<f64> gray) noexcept;
[[nodiscard]] Error rgb_to_gray_planar(ArrayRef<f32> r, ArrayRef<f32> g, ArrayRef<f32> b,
                                       MutArrayRef<f32> gray) noexcept;
[[nodiscard]] Error rgb_to_gray_planar(ArrayRef<u8> r, ArrayRef<u8> g, ArrayRef<u8> b,
                                       MutArrayRef<u8> gray) noexcept;
[[nodiscard]] Error rgb_to_gray_planar(ArrayRef<u16> r, ArrayRef<u16> g, ArrayRef<u16> b,
                                       MutArrayRef<u16> gray) noexcept;
[[nodiscard]] Error rgb_to_gray_planar(ArrayRef<i16> r, ArrayRef<i16> g, ArrayRef<i16> b,
                                       MutArrayRef<i16> gray) noexcept;

[[nodiscard]] Error rgb_to_hsv_planar(ArrayRef<f64> r, ArrayRef<f64> g, ArrayRef<f64> b,
                                      MutArrayRef<f64> h, MutArrayRef<f64> s,
                                      MutArrayRef<f64> v) noexcept;
[[nodiscard]] Error hsv_to_rgb_planar(ArrayRef<f64> h, ArrayRef<f64> s, ArrayRef<f64> v,
                                      MutArrayRef<f64> r, MutArrayRef<f64> g,
                                      MutArrayRef<f64> b) noexcept;

[[nodiscard]] Error rgb_to_ycbcr_planar(ArrayRef<f64> r, ArrayRef<f64> g, ArrayRef<f64> b,
                                        MutArrayRef<f64> y, MutArrayRef<f64> cb,
                                        MutArrayRef<f64> cr) noexcept;
[[nodiscard]] Error ycbcr_to_rgb_planar(ArrayRef<f64> y, ArrayRef<f64> cb, ArrayRef<f64> cr,
                                        MutArrayRef<f64> r, MutArrayRef<f64> g,
                                        MutArrayRef<f64> b) noexcept;

[[nodiscard]] Error rgb_to_xyz_planar(ArrayRef<f64> r, ArrayRef<f64> g, ArrayRef<f64> b,
                                      MutArrayRef<f64> x, MutArrayRef<f64> y,
                                      MutArrayRef<f64> z) noexcept;
[[nodiscard]] Error xyz_to_rgb_planar(ArrayRef<f64> x, ArrayRef<f64> y, ArrayRef<f64> z,
                                      MutArrayRef<f64> r, MutArrayRef<f64> g,
                                      MutArrayRef<f64> b) noexcept;

[[nodiscard]] Error xyz_to_lab_planar(ArrayRef<f64> x, ArrayRef<f64> y, ArrayRef<f64> z,
                                      MutArrayRef<f64> l, MutArrayRef<f64> a,
                                      MutArrayRef<f64> b) noexcept;
[[nodiscard]] Error lab_to_xyz_planar(ArrayRef<f64> l, ArrayRef<f64> a, ArrayRef<f64> b,
                                      MutArrayRef<f64> x, MutArrayRef<f64> y,
                                      MutArrayRef<f64> z) noexcept;

[[nodiscard]] Error rgb_to_lab_planar(ArrayRef<f64> r, ArrayRef<f64> g, ArrayRef<f64> b,
                                      MutArrayRef<f64> l, MutArrayRef<f64> a,
                                      MutArrayRef<f64> out_b) noexcept;
[[nodiscard]] Error lab_to_rgb_planar(ArrayRef<f64> l, ArrayRef<f64> a, ArrayRef<f64> in_b,
                                      MutArrayRef<f64> r, MutArrayRef<f64> g,
                                      MutArrayRef<f64> b) noexcept;

// Wide-gamut BT.2020 / BT.2100 (10- or 12-bit narrow-range uint16) conversions.
enum class WideColorSpace : u8 {
    Bt2020 = 0,
    Bt2100Pq,
    Bt2100Hlg,
};

[[nodiscard]] Error rgbwide_to_ycbcr_planar(ArrayRef<u16> r, ArrayRef<u16> g, ArrayRef<u16> b,
                                            i32 bits_per_sample, MutArrayRef<u16> y,
                                            MutArrayRef<u16> cb, MutArrayRef<u16> cr) noexcept;
[[nodiscard]] Error ycbcr_to_rgbwide_planar(ArrayRef<u16> y, ArrayRef<u16> cb, ArrayRef<u16> cr,
                                            i32 bits_per_sample, MutArrayRef<u16> r,
                                            MutArrayRef<u16> g, MutArrayRef<u16> b) noexcept;
[[nodiscard]] Error rgbwide_to_xyz_planar(ArrayRef<f64> r, ArrayRef<f64> g, ArrayRef<f64> b,
                                          i32 bits_per_sample, WideColorSpace cs,
                                          MutArrayRef<f64> x, MutArrayRef<f64> y,
                                          MutArrayRef<f64> z) noexcept;
[[nodiscard]] Error xyz_to_rgbwide_planar(ArrayRef<f64> x, ArrayRef<f64> y, ArrayRef<f64> z,
                                          i32 bits_per_sample, WideColorSpace cs,
                                          MutArrayRef<u16> r, MutArrayRef<u16> g,
                                          MutArrayRef<u16> b) noexcept;

struct PlanarColormap {
    Array<f64> r;
    Array<f64> g;
    Array<f64> b;

    PlanarColormap() noexcept = default;
    explicit PlanarColormap(Allocator* alloc) noexcept : r(alloc), g(alloc), b(alloc) {}
    PlanarColormap(Array<f64> r_in, Array<f64> g_in, Array<f64> b_in) noexcept
        : r(keel::move(r_in)), g(keel::move(g_in)), b(keel::move(b_in)) {}
};

// Palette nearest-neighbor RGB quantization, colormap deduplication, and graph coloring.
[[nodiscard]] Error rgb_to_ind_nearest_planar(ArrayRef<f64> r, ArrayRef<f64> g, ArrayRef<f64> b,
                                              ArrayRef<f64> cmap_r, ArrayRef<f64> cmap_g,
                                              ArrayRef<f64> cmap_b,
                                              MutArrayRef<u32> out_idx_0based) noexcept;
[[nodiscard]] Result<PlanarColormap> colormap_unique(ArrayRef<usize> idx_0based_in,
                                                     ArrayRef<f64> map_r, ArrayRef<f64> map_g,
                                                     ArrayRef<f64> map_b,
                                                     MutArrayRef<usize> out_idx_0based,
                                                     Allocator* alloc = nullptr);
[[nodiscard]] Result<PlanarColormap> greedy_graph_coloring_2d(MatRef<i32> labels,
                                                              ArrayRef<f64> cmap_r,
                                                              ArrayRef<f64> cmap_g,
                                                              ArrayRef<f64> cmap_b,
                                                              Allocator* alloc = nullptr);

// ============================================================================
// Image Quality, Statistics & 2D Correlation
// ============================================================================

[[nodiscard]] Result<f64> mse(ArrayRef<f64> a, ArrayRef<f64> b) noexcept;
[[nodiscard]] Result<f64> mse(ArrayRef<c64> a, ArrayRef<c64> b) noexcept;
[[nodiscard]] Result<f64> psnr(ArrayRef<f64> a, ArrayRef<f64> b, f64 peak = 1.0) noexcept;

[[nodiscard]] f64 mean2(ArrayRef<f64> img) noexcept;
[[nodiscard]] f64 std2(ArrayRef<f64> img) noexcept;

// Normalized 2D Gaussian kernel (column-major `out.rows() x out.cols()`).
[[nodiscard]] Error gaussian_kernel_2d(f64 sigma, MutMatRef<f64> out) noexcept;

// Same-size 2D correlation with replicate border padding (column-major).
[[nodiscard]] Error correlate_2d_replicate(MatRef<f64> img, MatRef<f64> kernel,
                                           MutMatRef<f64> out) noexcept;

// Structural Similarity Index (Wang et al., 11x11 Gaussian sigma=1.5, replicate padding).
// Expects column-major `height x width` images scaled to `[0, dynamic_range]`.
[[nodiscard]] Result<f64> ssim(MatRef<f64> a, MatRef<f64> b, f64 dynamic_range = 1.0,
                               Allocator* alloc = nullptr);

struct SsimOptions {
    f64 radius = 1.5;
    f64 dynamic_range = 1.0;
    f64 exponents[3] = {1.0, 1.0, 1.0};
    bool use_custom_consts = false;
    f64 reg[3] = {0.0, 0.0, 0.0};
};

// 2D/3D Structural Similarity Index with configurable Gaussian radius, dynamic range,
// exponents, regularization constants, and optional per-element local SSIM map.
[[nodiscard]] Result<f64> ssim_nd(VolRef<f64> a, VolRef<f64> b, bool is_3d,
                                  const SsimOptions& opts, MutVolRef<f64> out_map,
                                  Allocator* alloc = nullptr);

// ============================================================================
// Histograms & Thresholding
// ============================================================================

// Uniform histogram of `img` over `[min_val, max_val]` into `counts` (`counts.size()` bins).
[[nodiscard]] Error histogram(ArrayRef<f64> img, f64 min_val, f64 max_val,
                              MutArrayRef<f64> counts) noexcept;

// Single-level Otsu threshold on histogram `hist_counts`.
[[nodiscard]] Result<OtsuResult> otsu_threshold(ArrayRef<f64> hist_counts,
                                                Allocator* alloc = nullptr);

// ============================================================================
// Bayer Demosaicing (Malvar-He-Cutler 5x5)
// ============================================================================

enum class BayerPattern : u8 {
    Rggb = 0,
    Bggr,
    Grbg,
    Gbrg,
};

// Demosaic an even-sized `height x width` column-major Bayer mosaic into planar R/G/B,
// clamping outputs to `[0, max_val]` (pass `max_val <= 0` to disable upper clamping).
[[nodiscard]] Error demosaic_mhc(MatRef<f64> mosaic, BayerPattern pattern, f64 max_val,
                                 MutMatRef<f64> out_r, MutMatRef<f64> out_g,
                                 MutMatRef<f64> out_b) noexcept;

// ============================================================================
// Texture Analysis (GLCM)
// ============================================================================

struct GlcmProps {
    f64 contrast = 0.0;
    f64 correlation = 0.0;
    f64 energy = 0.0;
    f64 homogeneity = 0.0;
};

// Gray-level co-occurrence matrix (`num_levels x num_levels` column-major).
[[nodiscard]] Error graycomatrix(MatRef<f64> img, i32 num_levels, i32 off_r, i32 off_c, f64 g_low,
                                 f64 g_high, bool symmetric, MutMatRef<f64> out_glcm,
                                 Allocator* alloc = nullptr);

// Multi-offset gray-level co-occurrence matrix (`num_levels x num_levels x P`) with optional scaled image `SI`.
[[nodiscard]] Error graycomatrix_multi(MatRef<f64> img, i32 num_levels, ArrayRef<i32> off_r,
                                       ArrayRef<i32> off_c, f64 g_low, f64 g_high, bool symmetric,
                                       MutVolRef<f64> out_glcm, MutMatRef<f64> out_si_opt,
                                       Allocator* alloc = nullptr);

// Haralick summary statistics on a square `num_levels x num_levels` GLCM.
[[nodiscard]] Result<GlcmProps> graycoprops(MatRef<f64> glcm) noexcept;

// ============================================================================
// Chromatic Adaptation (Bradford / Von Kries / Simple)
// ============================================================================

enum class ChromAdaptMethod : u8 {
    Bradford = 0,
    VonKries,
    Simple,
};

enum class RgbColorSpace : u8 {
    Srgb = 0,
    AdobeRgb1998,
    ProPhotoRgb,
    LinearRgb,
};

// White-balance chromatic adaptation on planar [0, 1] encoded RGB channels.
[[nodiscard]] Error chromadapt_planar(ArrayRef<f64> in_r, ArrayRef<f64> in_g, ArrayRef<f64> in_b,
                                      Color3 illuminant_rgb01, ChromAdaptMethod method,
                                      RgbColorSpace color_space, MutArrayRef<f64> out_r,
                                      MutArrayRef<f64> out_g, MutArrayRef<f64> out_b) noexcept;

// Parameterized CIE XYZ <-> Lab <-> RGB conversions supporting ColorSpace and WhitePoint.
[[nodiscard]] Error rgb_to_xyz_planar_ex(ArrayRef<f64> r, ArrayRef<f64> g, ArrayRef<f64> b,
                                         RgbColorSpace cs, const f64 wp[3],
                                         MutArrayRef<f64> out_x, MutArrayRef<f64> out_y,
                                         MutArrayRef<f64> out_z) noexcept;
[[nodiscard]] Error xyz_to_rgb_planar_ex(ArrayRef<f64> x, ArrayRef<f64> y, ArrayRef<f64> z,
                                         RgbColorSpace cs, const f64 wp[3],
                                         MutArrayRef<f64> out_r, MutArrayRef<f64> out_g,
                                         MutArrayRef<f64> out_b) noexcept;
[[nodiscard]] Error xyz_to_lab_planar_ex(ArrayRef<f64> x, ArrayRef<f64> y, ArrayRef<f64> z,
                                         const f64 wp[3], MutArrayRef<f64> out_l,
                                         MutArrayRef<f64> out_a, MutArrayRef<f64> out_b) noexcept;
[[nodiscard]] Error lab_to_xyz_planar_ex(ArrayRef<f64> l, ArrayRef<f64> a, ArrayRef<f64> b,
                                         const f64 wp[3], MutArrayRef<f64> out_x,
                                         MutArrayRef<f64> out_y, MutArrayRef<f64> out_z) noexcept;
[[nodiscard]] Error rgb_to_lab_planar_ex(ArrayRef<f64> r, ArrayRef<f64> g, ArrayRef<f64> b,
                                         RgbColorSpace cs, const f64 wp[3],
                                         MutArrayRef<f64> out_l, MutArrayRef<f64> out_a,
                                         MutArrayRef<f64> out_b) noexcept;
[[nodiscard]] Error lab_to_rgb_planar_ex(ArrayRef<f64> l, ArrayRef<f64> a, ArrayRef<f64> b,
                                         RgbColorSpace cs, const f64 wp[3],
                                         MutArrayRef<f64> out_r, MutArrayRef<f64> out_g,
                                         MutArrayRef<f64> out_b) noexcept;

// Color-space aware gamma linearization and encoding (`rgb2lin` / `lin2rgb`).
[[nodiscard]] Error rgb_to_lin_planar_ex(ArrayRef<f64> in, RgbColorSpace cs,
                                         MutArrayRef<f64> out) noexcept;
[[nodiscard]] Error lin_to_rgb_planar_ex(ArrayRef<f64> in, RgbColorSpace cs,
                                         MutArrayRef<f64> out) noexcept;

// RGB -> indexed colormap mapping (nodither / Floyd-Steinberg dither), uniform tolerance,
// and Wu minimum-variance color quantization (`out_map` is `K x 3` column-major).
[[nodiscard]] Error rgb2ind_map(ArrayRef<f64> r, ArrayRef<f64> g, ArrayRef<f64> b,
                                usize height, usize width, ArrayRef<f64> map_r,
                                ArrayRef<f64> map_g, ArrayRef<f64> map_b, bool dither,
                                MutArrayRef<u32> out_idx, Allocator* alloc = nullptr);
[[nodiscard]] Result<usize> rgb2ind_uniform_tol(ArrayRef<f64> r, ArrayRef<f64> g, ArrayRef<f64> b,
                                                usize height, usize width, f64 tol, bool dither,
                                                MutArrayRef<u32> out_idx, Array<f64>& out_map,
                                                Allocator* alloc = nullptr);
[[nodiscard]] Result<usize> rgb2ind_minvar_quant(ArrayRef<f64> r, ArrayRef<f64> g, ArrayRef<f64> b,
                                                 usize height, usize width, usize max_colors,
                                                 bool dither, MutArrayRef<u32> out_idx,
                                                 Array<f64>& out_map, Allocator* alloc = nullptr);

// ============================================================================
// 3D Filter Kernels & 2D Windowed FIR Design
// ============================================================================

enum class Axis3D : u8 {
    X = 0,
    Y,
    Z,
};

struct Kernel3D {
    usize height = 0;
    usize width = 0;
    usize depth = 0;
    Array<f64> data;

    Kernel3D() noexcept = default;
    explicit Kernel3D(Allocator* alloc) noexcept : data(alloc) {}
    Kernel3D(usize h_in, usize w_in, usize d_in, Array<f64> data_in) noexcept
        : height(h_in), width(w_in), depth(d_in), data(keel::move(data_in)) {}

    [[nodiscard]] VolRef<f64> view() const noexcept KEEL_LIFETIMEBOUND {
        return VolRef<f64>(data.as_ref(), height, width, depth);
    }
};

[[nodiscard]] Error fspecial3_average(MutVolRef<f64> out) noexcept;
[[nodiscard]] Error fspecial3_gaussian(f64 sr, f64 sc, f64 sp, MutVolRef<f64> out) noexcept;
[[nodiscard]] Result<Kernel3D> fspecial3_ellipsoid(f64 ar, f64 ac, f64 ap,
                                                   Allocator* alloc = nullptr);
[[nodiscard]] Error fspecial3_laplacian(f64 gamma1, f64 gamma2, MutVolRef<f64> out_3x3x3) noexcept;
[[nodiscard]] Error fspecial3_log(f64 sr, f64 sc, f64 sp, MutVolRef<f64> out,
                                  Allocator* alloc = nullptr);
[[nodiscard]] Error fspecial3_gradient(bool sobel, Axis3D axis, MutVolRef<f64> out_3x3x3) noexcept;

// ============================================================================
// Multiscale Frangi Vesselness (fibermetric) & Local Laplacian Filtering
// ============================================================================

[[nodiscard]] Error fibermetric_2d(MatRef<f64> img, ArrayRef<f64> thickness, f64 sensitivity,
                                   bool bright, MutMatRef<f64> out, Allocator* alloc = nullptr);
[[nodiscard]] Error fibermetric_3d(VolRef<f64> vol, ArrayRef<f64> thickness, f64 sensitivity,
                                   bool bright, MutVolRef<f64> out, Allocator* alloc = nullptr);

// Fast Local Laplacian filter (Aubry-Paris-Hasinoff-Kautz-Durand 2014).
// Pass `num_intensity_levels <= 0` for automatic level selection from `alpha`.
[[nodiscard]] Error local_laplacian_gray(MatRef<f32> in, f32 sigma, f32 alpha, f32 beta,
                                         i32 num_intensity_levels, MutMatRef<f32> out,
                                         Allocator* alloc = nullptr);
[[nodiscard]] Error local_laplacian_rgb(MatRef<f32> in_r, MatRef<f32> in_g, MatRef<f32> in_b,
                                        f32 sigma, f32 alpha, f32 beta, i32 num_intensity_levels,
                                        bool process_luminance, MutMatRef<f32> out_r,
                                        MutMatRef<f32> out_g, MutMatRef<f32> out_b,
                                        Allocator* alloc = nullptr);

// ============================================================================
// Illumination Estimation & Perceptual Color Difference (CIE94 / CIEDE2000)
// ============================================================================

enum class ColorDiffStandard : u8 {
    Cie94 = 0,
    Ciede2000,
};

// White-patch top-percentile illuminant estimator (`mask` empty => all pixels selected).
[[nodiscard]] Result<Color3> illumwhite_planar(ArrayRef<f64> r, ArrayRef<f64> g, ArrayRef<f64> b,
                                               ByteRef mask = {}, f64 percentile = 1.0,
                                               Allocator* alloc = nullptr);

// Grey-world trimmed Minkowski-norm illuminant estimator (`mask` empty => all pixels selected).
[[nodiscard]] Result<Color3> illumgray_planar(ArrayRef<f64> r, ArrayRef<f64> g, ArrayRef<f64> b,
                                              ByteRef mask = {}, f64 p_lo = 0.0, f64 p_hi = 0.0,
                                              f64 norm_exp = 1.0, Allocator* alloc = nullptr);

// Cheng-Prasad-Brown (2014) PCA illuminant estimator (`mask` empty => all pixels selected).
[[nodiscard]] Result<Color3> illumpca_planar(ArrayRef<f64> r, ArrayRef<f64> g, ArrayRef<f64> b,
                                             ByteRef mask = {}, f64 percentage = 3.5,
                                             Allocator* alloc = nullptr);
[[nodiscard]] Result<Color3> illumpca_planar_f32(ArrayRef<f32> r, ArrayRef<f32> g, ArrayRef<f32> b,
                                                 ByteRef mask = {}, f64 percentage = 3.5,
                                                 Allocator* alloc = nullptr);

[[nodiscard]] f64 delta_e_94(Color3 lab1, Color3 lab2, f64 kL = 1.0, f64 kC = 1.0, f64 kH = 1.0,
                             f64 K1 = 0.045, f64 K2 = 0.015) noexcept;

[[nodiscard]] f64 delta_e_2000(Color3 lab1, Color3 lab2, f64 kL = 1.0, f64 kC = 1.0, f64 kH = 1.0,
                               f64 K1 = 0.045, f64 K2 = 0.015) noexcept;

[[nodiscard]] Error colordiff_lab_planar(ArrayRef<f64> l1, ArrayRef<f64> a1, ArrayRef<f64> b1,
                                         ArrayRef<f64> l2, ArrayRef<f64> a2, ArrayRef<f64> b2,
                                         ColorDiffStandard standard, f64 kL, f64 kC, f64 kH,
                                         f64 K1, f64 K2, MutArrayRef<f64> out) noexcept;

// ============================================================================
// Geometric Resampling, Rotation, Translation & Burt-Adelson Pyramids
// ============================================================================

enum class ResizeKernel : u8 {
    Nearest = 0,
    Box,
    Triangle,
    Cubic,
    Lanczos2,
    Lanczos3,
};

struct Resize2DOptions {
    f64 scale_y = 0.0; // <= 0 uses exact ratio `out.rows() / in.rows()`
    f64 scale_x = 0.0; // <= 0 uses exact ratio `out.cols() / in.cols()`
    ResizeKernel kernel = ResizeKernel::Cubic;
    bool antialias = true;
    bool quantize_intermediate = false;
    f64 quantize_min = 0.0;
    f64 quantize_max = 0.0;
};

struct Resize3DOptions {
    f64 scale_y = 0.0; // <= 0 uses exact ratio `out.extent(0) / in.extent(0)`
    f64 scale_x = 0.0; // <= 0 uses exact ratio `out.extent(1) / in.extent(1)`
    f64 scale_z = 0.0; // <= 0 uses exact ratio `out.extent(2) / in.extent(2)`
    ResizeKernel kernel = ResizeKernel::Cubic;
    bool antialias = true;
    bool quantize_intermediate = false;
    f64 quantize_min = 0.0;
    f64 quantize_max = 0.0;
};

// Column-major `in_h x in_w x channels` -> `out_h x out_w x channels`.
[[nodiscard]] Error resize_2d(VolRef<f64> in, const Resize2DOptions& opts, MutVolRef<f64> out,
                              Allocator* alloc = nullptr);
[[nodiscard]] inline Error resize_2d(VolRef<f64> in, MutVolRef<f64> out,
                                     Allocator* alloc = nullptr) {
    return resize_2d(in, Resize2DOptions{}, out, alloc);
}
[[nodiscard]] inline Error resize_2d(MatRef<f64> in, const Resize2DOptions& opts,
                                     MutMatRef<f64> out, Allocator* alloc = nullptr) {
    if (in.empty() || out.empty()) return Error{ErrorCode::InvalidArgument, 0};
    return resize_2d(VolRef<f64>(ArrayRef<f64>(in.data(), in.size()), in.rows(), in.cols(), 1u),
                     opts,
                     MutVolRef<f64>(MutArrayRef<f64>(out.data(), out.size()), out.rows(),
                                    out.cols(), 1u),
                     alloc);
}
[[nodiscard]] inline Error resize_2d(MatRef<f64> in, MutMatRef<f64> out,
                                     Allocator* alloc = nullptr) {
    return resize_2d(in, Resize2DOptions{}, out, alloc);
}

// Column-major `in_r x in_c x in_d` -> `out_r x out_c x out_d`.
[[nodiscard]] Error resize_3d(VolRef<f64> in, const Resize3DOptions& opts, MutVolRef<f64> out,
                              Allocator* alloc = nullptr);
[[nodiscard]] inline Error resize_3d(VolRef<f64> in, MutVolRef<f64> out,
                                     Allocator* alloc = nullptr) {
    return resize_3d(in, Resize3DOptions{}, out, alloc);
}

enum class RotateInterp : u8 {
    Nearest = 0,
    Bilinear,
    Bicubic,
};

struct ImageDims2D {
    usize height = 0;
    usize width = 0;
};

struct ImageDims3D {
    usize height = 0;
    usize width = 0;
    usize depth = 0;
};

[[nodiscard]] ImageDims2D rotate_2d_dims(usize in_h, usize in_w, f64 angle_deg,
                                         bool crop = false) noexcept;

[[nodiscard]] Error rotate_2d(VolRef<f64> in, f64 angle_deg, RotateInterp interp, bool crop,
                              MutVolRef<f64> out) noexcept;
[[nodiscard]] inline Error rotate_2d(MatRef<f64> in, f64 angle_deg, RotateInterp interp, bool crop,
                                     MutMatRef<f64> out) noexcept {
    if (in.empty() || out.empty()) return Error{ErrorCode::InvalidArgument, 0};
    return rotate_2d(VolRef<f64>(ArrayRef<f64>(in.data(), in.size()), in.rows(), in.cols(), 1u),
                     angle_deg, interp, crop,
                     MutVolRef<f64>(MutArrayRef<f64>(out.data(), out.size()), out.rows(),
                                    out.cols(), 1u));
}

struct Translate2DOptions {
    f64 dx = 0.0;
    f64 dy = 0.0;
    RotateInterp interp = RotateInterp::Bilinear;
    bool full_view = false;
    ArrayRef<f64> fill_values; // empty => 0.0; size 1 => broadcast; size == C => per-channel
};

struct Translate3DOptions {
    f64 dx = 0.0;
    f64 dy = 0.0;
    f64 dz = 0.0;
    RotateInterp interp = RotateInterp::Bilinear;
    bool full_view = false;
    f64 fill_value = 0.0;
};

[[nodiscard]] ImageDims2D translate_2d_dims(usize in_h, usize in_w, f64 dx, f64 dy,
                                            bool full_view) noexcept;
[[nodiscard]] Error translate_2d(VolRef<f64> in, const Translate2DOptions& opts,
                                 MutVolRef<f64> out) noexcept;
[[nodiscard]] inline Error translate_2d(VolRef<f64> in, f64 dx, f64 dy, MutVolRef<f64> out) noexcept {
    Translate2DOptions opts;
    opts.dx = dx;
    opts.dy = dy;
    return translate_2d(in, opts, out);
}
[[nodiscard]] inline Error translate_2d(MatRef<f64> in, f64 dx, f64 dy,
                                        MutMatRef<f64> out) noexcept {
    if (in.empty() || out.empty()) return Error{ErrorCode::InvalidArgument, 0};
    return translate_2d(VolRef<f64>(ArrayRef<f64>(in.data(), in.size()), in.rows(), in.cols(), 1u),
                        dx, dy,
                        MutVolRef<f64>(MutArrayRef<f64>(out.data(), out.size()), out.rows(),
                                       out.cols(), 1u));
}

[[nodiscard]] ImageDims3D translate_3d_dims(usize in_h, usize in_w, usize in_d, f64 dx, f64 dy,
                                            f64 dz, bool full_view) noexcept;
[[nodiscard]] Error translate_3d(VolRef<f64> in, const Translate3DOptions& opts,
                                 MutVolRef<f64> out) noexcept;

struct PyramidOptions {
    bool quantize_intermediate = false;
    f64 quantize_min = 0.0;
    f64 quantize_max = 0.0;
};

[[nodiscard]] Error pyramid_reduce_2d(VolRef<f64> in, const PyramidOptions& opts, MutVolRef<f64> out,
                                      Allocator* alloc = nullptr);
[[nodiscard]] inline Error pyramid_reduce_2d(VolRef<f64> in, MutVolRef<f64> out,
                                             Allocator* alloc = nullptr) {
    return pyramid_reduce_2d(in, PyramidOptions{}, out, alloc);
}
[[nodiscard]] inline Error pyramid_reduce_2d(MatRef<f64> in, MutMatRef<f64> out,
                                             Allocator* alloc = nullptr) {
    if (in.empty() || out.empty()) return Error{ErrorCode::InvalidArgument, 0};
    return pyramid_reduce_2d(
        VolRef<f64>(ArrayRef<f64>(in.data(), in.size()), in.rows(), in.cols(), 1u),
        PyramidOptions{},
        MutVolRef<f64>(MutArrayRef<f64>(out.data(), out.size()), out.rows(), out.cols(), 1u),
        alloc);
}

[[nodiscard]] Error pyramid_expand_2d(VolRef<f64> in, const PyramidOptions& opts, MutVolRef<f64> out,
                                      Allocator* alloc = nullptr);
[[nodiscard]] inline Error pyramid_expand_2d(VolRef<f64> in, MutVolRef<f64> out,
                                             Allocator* alloc = nullptr) {
    return pyramid_expand_2d(in, PyramidOptions{}, out, alloc);
}
[[nodiscard]] inline Error pyramid_expand_2d(MatRef<f64> in, MutMatRef<f64> out,
                                             Allocator* alloc = nullptr) {
    if (in.empty() || out.empty()) return Error{ErrorCode::InvalidArgument, 0};
    return pyramid_expand_2d(
        VolRef<f64>(ArrayRef<f64>(in.data(), in.size()), in.rows(), in.cols(), 1u),
        PyramidOptions{},
        MutVolRef<f64>(MutArrayRef<f64>(out.data(), out.size()), out.rows(), out.cols(), 1u),
        alloc);
}

// ============================================================================
// 2D FIR Filter Design (fsamp2 / ftrans2 / fwind1 / fwind2)
// ============================================================================

struct Kernel2D {
    usize rows = 0;
    usize cols = 0;
    Array<f64> data;

    Kernel2D() noexcept = default;
    explicit Kernel2D(Allocator* alloc) noexcept : data(alloc) {}
    Kernel2D(usize rows_in, usize cols_in, Array<f64> data_in) noexcept
        : rows(rows_in), cols(cols_in), data(keel::move(data_in)) {}

    [[nodiscard]] MatRef<f64> view() const noexcept KEEL_LIFETIMEBOUND {
        return MatRef<f64>(data.as_ref(), rows, cols);
    }
};

[[nodiscard]] Error fsamp2(MatRef<f64> hd, MutMatRef<f64> out, Allocator* alloc = nullptr);
[[nodiscard]] Error fsamp2(MatRef<c64> hd, MutMatRef<c64> out, Allocator* alloc = nullptr);
[[nodiscard]] Error fsamp2_grid(ArrayRef<f64> f1, ArrayRef<f64> f2, ArrayRef<c64> hd,
                              usize m_out, usize n_out, MutMatRef<c64> out,
                              Allocator* alloc = nullptr);

// Pass empty `t` for the default 3x3 McClellan transformation.
[[nodiscard]] Result<Kernel2D> ftrans2(ArrayRef<f64> b, MatRef<f64> t = {},
                                       Allocator* alloc = nullptr);

// Pass empty `win2` for Huang's radial 1-window method; non-empty `win2` for separable `win2 * win1^T`.
[[nodiscard]] Error fwind1(MatRef<f64> hd, ArrayRef<f64> win1, ArrayRef<f64> win2,
                           MutMatRef<f64> out, Allocator* alloc = nullptr);
[[nodiscard]] Error fwind1(MatRef<c64> hd, ArrayRef<c64> win1, ArrayRef<c64> win2,
                           MutMatRef<c64> out, Allocator* alloc = nullptr);

[[nodiscard]] Error fwind2(MatRef<f64> hd, MatRef<f64> win, MutMatRef<f64> out,
                           Allocator* alloc = nullptr);
[[nodiscard]] Error fwind2(MatRef<c64> hd, MatRef<c64> win, MutMatRef<c64> out,
                           Allocator* alloc = nullptr);

// ============================================================================
// Box Filter, Guided Image Filter & Dark-Channel Prior Dehazing
// ============================================================================

[[nodiscard]] Error box_filter_2d_replicate(MatRef<f64> in, i32 filter_size, MutMatRef<f64> out,
                                            Allocator* alloc = nullptr);
[[nodiscard]] Error box_filter_2d_replicate(MatRef<u8> in, i32 filter_size, MutMatRef<u8> out,
                                            Allocator* alloc = nullptr);

// Pass empty `guide` (`MatRef<f64>{}`) for self-guided filtering (`guide = img`).
[[nodiscard]] Error guided_filter_gray(MatRef<f64> img, MatRef<f64> guide, i32 nhood, f64 eps,
                                       MutMatRef<f64> out, Allocator* alloc = nullptr);

enum class DehazeMethod : u8 {
    SimpleDcp = 0,
    ApproxDcp,
};

enum class DehazeContrast : u8 {
    Global = 0,
    Boost,
    None,
};

template <typename T>
struct DehazeOptionsT {
    T amount = as<T>(1.0);
    DehazeMethod method = DehazeMethod::SimpleDcp;
    ArrayRef<T> atm_override{}; // Empty => estimate atmospheric light automatically
    DehazeContrast contrast = DehazeContrast::Global;
    T boost_amount = as<T>(0.1);
};

using DehazeOptions = DehazeOptionsT<f64>;
using DehazeOptionsF32 = DehazeOptionsT<f32>;

// Dark-channel prior dehazing on planar [0, 1] `height x width x channels` (channels = 1 or 3).
// `out_thickness` (`height x width`) and `out_atm` (`channels`) may be empty if unused.
[[nodiscard]] Error dehaze(VolRef<f64> in_planar, const DehazeOptions& opts,
                           MutVolRef<f64> out_planar, MutMatRef<f64> out_thickness = {},
                           MutArrayRef<f64> out_atm = {}, Allocator* alloc = nullptr);
[[nodiscard]] inline Error dehaze(VolRef<f64> in_planar, MutVolRef<f64> out_planar,
                                  Allocator* alloc = nullptr) {
    return dehaze(in_planar, DehazeOptions{}, out_planar, {}, {}, alloc);
}
[[nodiscard]] Error dehaze(VolRef<f32> in_planar, const DehazeOptionsF32& opts,
                           MutVolRef<f32> out_planar, MutMatRef<f32> out_thickness = {},
                           MutArrayRef<f32> out_atm = {}, Allocator* alloc = nullptr);
[[nodiscard]] inline Error dehaze(VolRef<f32> in_planar, MutVolRef<f32> out_planar,
                                  Allocator* alloc = nullptr) {
    return dehaze(in_planar, DehazeOptionsF32{}, out_planar, {}, {}, alloc);
}

// ============================================================================
// Contrast Enhancement, Adaptive Thresholding, Multi-Otsu & Flat-Fielding
// ============================================================================

// Separable 2D Gaussian blur (`symmetric_pad == false` => replicate, `true` => half-sample mirror).
[[nodiscard]] Error gaussian_filter_2d_aniso(MatRef<f64> in, f64 sigma_r, f64 sigma_c,
                                             i32 filter_size_r, i32 filter_size_c,
                                             bool symmetric_pad, MutMatRef<f64> out,
                                             Allocator* alloc = nullptr);
[[nodiscard]] Error gaussian_filter_2d(MatRef<f64> in, f64 sigma, i32 filter_size,
                                       bool symmetric_pad, MutMatRef<f64> out,
                                       Allocator* alloc = nullptr);

// Per-channel histogram stretch limits on unit [0, 1] planar data (`out_lo_hi` has length 2*channels).
[[nodiscard]] Error stretchlim_unit(VolRef<f64> unit_planar, i32 nbins, f64 low_tol, f64 high_tol,
                                    MutArrayRef<f64> out_lo_hi, Allocator* alloc = nullptr);
[[nodiscard]] inline Error stretchlim_unit(MatRef<f64> unit_img, i32 nbins, f64 low_tol,
                                           f64 high_tol, MutArrayRef<f64> out_lo_hi,
                                           Allocator* alloc = nullptr) {
    if (unit_img.empty()) return Error{ErrorCode::InvalidArgument, 0};
    return stretchlim_unit(
        VolRef<f64>(ArrayRef<f64>(unit_img.data(), unit_img.size()), unit_img.rows(),
                    unit_img.cols(), 1u),
        nbins, low_tol, high_tol, out_lo_hi, alloc);
}

// Gamma-mapped contrast adjustment on unit [0, 1] data.
[[nodiscard]] Error imadjust_unit(ArrayRef<f64> unit_in, f64 low_in, f64 high_in, f64 low_out,
                                  f64 high_out, f64 gamma, MutArrayRef<f64> unit_out) noexcept;

// Global histogram equalization on unit [0, 1] data.
[[nodiscard]] Error histeq_unit(ArrayRef<f64> unit_in, i32 nbins, MutArrayRef<f64> unit_out,
                                Allocator* alloc = nullptr);

// Match `unit_in` histogram to target bin counts `hgram` (`out_T` optional length `npts`).
[[nodiscard]] Error histeq_match_hgram(ArrayRef<f64> unit_in, ArrayRef<f64> hgram, i32 npts,
                                       MutArrayRef<f64> unit_out, MutArrayRef<f64> out_T = {},
                                       Allocator* alloc = nullptr);

enum class HisteqColormapStatus : u8 {
    Ok = 0,
    BadMap = 1,
    BadHgram = 2,
};

// Equalize a Kx3 column-major [0, 1] RGB colormap `cmap_col_major` (size 3*ncolors)
// for indexed image values `idx_vals` (`is_zero_based` for uint8/uint16/logical).
// If `hgram` is empty, uses a uniform target histogram of length `npts = max(2, ncolors)`.
// Writes equalized Kx3 colormap to `out_newmap` (size 3*ncolors) and curve to `out_T` (size `npts`).
[[nodiscard]] HisteqColormapStatus histeq_indexed_colormap(
    ArrayRef<f64> idx_vals,
    bool is_zero_based,
    ArrayRef<f64> cmap_col_major,
    usize ncolors,
    ArrayRef<f64> hgram,
    MutArrayRef<f64> out_newmap,
    MutArrayRef<f64> out_T,
    Allocator* alloc = nullptr);

// Indexed image histogram (`counts` and `bins` must have size `ncolors`).
[[nodiscard]] Error imhist_indexed(ArrayRef<f64> x_vals, bool is_zero_based_int, usize ncolors,
                                   MutArrayRef<f64> counts, MutArrayRef<f64> bins) noexcept;

enum class ClaheDistribution : u8 {
    Uniform = 0,
    Rayleigh,
    Exponential,
};

struct ClaheOptions {
    i32 num_tiles_r = 8;
    i32 num_tiles_c = 8;
    f64 clip_limit = 0.01;
    i32 nbins = 256;
    ClaheDistribution distribution = ClaheDistribution::Uniform;
    f64 alpha = 0.4;
    f64 class_lo = 0.0;
    f64 class_hi = 1.0;
    bool range_original = false;
};

// Contrast Limited Adaptive Histogram Equalization (Zuiderveld 1994) on 2D column-major image.
[[nodiscard]] Error clahe_2d(MatRef<f64> img, const ClaheOptions& opts, MutMatRef<f64> out,
                             Allocator* alloc = nullptr);
[[nodiscard]] inline Error clahe_2d(MatRef<f64> img, MutMatRef<f64> out,
                                    Allocator* alloc = nullptr) {
    return clahe_2d(img, ClaheOptions{}, out, alloc);
}

// Multi-level Otsu thresholding (1 <= num_levels <= 5; writes `out_thresh` of length `num_levels`
// and returns the separability effectiveness metric in `[0, 1]`).
[[nodiscard]] Result<f64> multithresh_otsu(ArrayRef<f64> data, i32 num_levels, bool integer_scale,
                                           MutArrayRef<f64> out_thresh,
                                           Allocator* alloc = nullptr);

// Gonzalez histogram matching of `in_unit` to `ref_unit` (`out_hgram` may be empty or length `nbins`).
[[nodiscard]] Error imhistmatch_unit(ArrayRef<f64> in_unit, ArrayRef<f64> ref_unit, i32 npts,
                                     i32 nbins, MutArrayRef<f64> out_unit,
                                     MutArrayRef<f64> out_hgram = {}, Allocator* alloc = nullptr);

// Locally adaptive threshold map on [0, 1] 2D/3D image.
enum class AdaptThreshStat : u8 {
    Mean = 0,
    Median,
    Gaussian,
};

[[nodiscard]] Error adaptthresh_nd(VolRef<f64> unit_vol, f64 sensitivity,
                                   i32 nh_r, i32 nh_c, i32 nh_p,
                                   AdaptThreshStat stat, bool dark_foreground,
                                   MutVolRef<f64> out, Allocator* alloc = nullptr);
[[nodiscard]] Error adaptthresh_2d(MatRef<f64> unit_img, f64 sensitivity, i32 neighborhood,
                                   bool gaussian, MutMatRef<f64> out, Allocator* alloc = nullptr);

// 2D flat-field illumination correction (`mask` may be empty or `height x width`).
[[nodiscard]] Error flatfield_2d_ex(VolRef<f64> unit_planar, f64 sigma_r, f64 sigma_c,
                                    i32 filter_size_r, i32 filter_size_c, MatRef<u8> mask,
                                    MutVolRef<f64> out_planar, Allocator* alloc = nullptr);
[[nodiscard]] Error flatfield_2d(VolRef<f64> unit_planar, f64 sigma, MatRef<u8> mask,
                                 MutVolRef<f64> out_planar, Allocator* alloc = nullptr);
[[nodiscard]] inline Error flatfield_2d(MatRef<f64> unit_img, f64 sigma, MatRef<u8> mask,
                                        MutMatRef<f64> out, Allocator* alloc = nullptr) {
    if (unit_img.empty() || out.empty()) return Error{ErrorCode::InvalidArgument, 0};
    return flatfield_2d(
        VolRef<f64>(ArrayRef<f64>(unit_img.data(), unit_img.size()), unit_img.rows(),
                    unit_img.cols(), 1u),
        sigma, mask,
        MutVolRef<f64>(MutArrayRef<f64>(out.data(), out.size()), out.rows(), out.cols(), 1u),
        alloc);
}

enum class WcodematMode : u8 {
    Mat = 0,
    Row,
    Col,
};

// Pseudo-color quantization into 0..nb-1 levels (`Mat` / `Row` / `Col`).
[[nodiscard]] Error wcodemat(VolRef<f64> x, i32 nb, WcodematMode mode, bool absol,
                             MutVolRef<f64> out) noexcept;
[[nodiscard]] inline Error wcodemat(MatRef<f64> x, i32 nb, WcodematMode mode, bool absol,
                                    MutMatRef<f64> out) noexcept {
    if (x.empty() || out.empty()) return Error{ErrorCode::InvalidArgument, 0};
    return wcodemat(
        VolRef<f64>(ArrayRef<f64>(x.data(), x.size()), x.rows(), x.cols(), 1u), nb, mode, absol,
        MutVolRef<f64>(MutArrayRef<f64>(out.data(), out.size()), out.rows(), out.cols(), 1u));
}

// Shannon entropy in bits (`-sum p_i log2(p_i)`) from histogram bin counts.
[[nodiscard]] f64 shannon_entropy(ArrayRef<f64> hist_counts) noexcept;

// ============================================================================
// Morphological Operations (2D & 3D)
// ============================================================================

struct StrelMask {
    usize rows = 0;
    usize cols = 0;
    usize pages = 1;
    Array<u8> mask; // 0/1 column-major (rows * cols * pages)

    StrelMask() noexcept = default;
    explicit StrelMask(Allocator* alloc) noexcept : mask(alloc) {}
    StrelMask(usize rows_in, usize cols_in, Array<u8> mask_in) noexcept
        : rows(rows_in), cols(cols_in), pages(1), mask(keel::move(mask_in)) {}
    StrelMask(usize rows_in, usize cols_in, usize pages_in, Array<u8> mask_in) noexcept
        : rows(rows_in), cols(cols_in), pages(pages_in), mask(keel::move(mask_in)) {}

    [[nodiscard]] MatRef<u8> view() const noexcept KEEL_LIFETIMEBOUND {
        return MatRef<u8>(mask.as_ref(), rows, cols);
    }
    [[nodiscard]] VolRef<u8> view_3d() const noexcept KEEL_LIFETIMEBOUND {
        return VolRef<u8>(mask.as_ref(), rows, cols, pages);
    }
};

[[nodiscard]] Result<StrelMask> strel_square(i32 n, Allocator* alloc = nullptr);
[[nodiscard]] Result<StrelMask> strel_rect(i32 rows, i32 cols, Allocator* alloc = nullptr);
[[nodiscard]] Result<StrelMask> strel_diamond(i32 radius, Allocator* alloc = nullptr);
[[nodiscard]] Result<StrelMask> strel_disk(f64 radius, i32 n_periodic = 4,
                                           Allocator* alloc = nullptr);
[[nodiscard]] Result<StrelMask> strel_line(f64 length, f64 theta_deg, Allocator* alloc = nullptr);
[[nodiscard]] Result<StrelMask> strel_octagon(i32 radius, Allocator* alloc = nullptr);
[[nodiscard]] Result<StrelMask> strel_sphere(i32 radius, Allocator* alloc = nullptr);
[[nodiscard]] Result<StrelMask> strel_cube(i32 width, Allocator* alloc = nullptr);
[[nodiscard]] Result<StrelMask> strel_cuboid(i32 rows, i32 cols, i32 pages, Allocator* alloc = nullptr);

// Flat structuring element erosion/dilation on column-major u8 or f64 images,
// plus bit-packed binary 0/non-zero masks (2D/3D, 'same'/'full', close with pad_val).
[[nodiscard]] Error morph_erode(MatRef<u8> src, MatRef<u8> se, MutMatRef<u8> dst,
                                Allocator* alloc = nullptr);
[[nodiscard]] Error morph_dilate(MatRef<u8> src, MatRef<u8> se, MutMatRef<u8> dst,
                                 Allocator* alloc = nullptr);
[[nodiscard]] Error morph_erode(MatRef<f64> src, MatRef<u8> se, MutMatRef<f64> dst) noexcept;
[[nodiscard]] Error morph_dilate(MatRef<f64> src, MatRef<u8> se, MutMatRef<f64> dst) noexcept;
[[nodiscard]] Error morph_erode_binary(MatRef<u8> src, MatRef<u8> se, MutMatRef<u8> dst,
                                       Allocator* alloc = nullptr);
[[nodiscard]] Error morph_dilate_binary(MatRef<u8> src, MatRef<u8> se, MutMatRef<u8> dst,
                                        Allocator* alloc = nullptr);
[[nodiscard]] Error morph_erode_nd(VolRef<u8> src, VolRef<u8> se, bool full_shape,
                                   MutVolRef<u8> dst) noexcept;
[[nodiscard]] Error morph_dilate_nd(VolRef<u8> src, VolRef<u8> se, bool full_shape,
                                    MutVolRef<u8> dst) noexcept;
[[nodiscard]] Error morph_erode_nd(VolRef<f64> src, VolRef<u8> se, bool full_shape,
                                   MutVolRef<f64> dst) noexcept;
[[nodiscard]] Error morph_dilate_nd(VolRef<f64> src, VolRef<u8> se, bool full_shape,
                                    MutVolRef<f64> dst) noexcept;
[[nodiscard]] Error morph_erode_binary_nd(VolRef<u8> src, VolRef<u8> se, bool full_shape,
                                          MutVolRef<u8> dst) noexcept;
[[nodiscard]] Error morph_dilate_binary_nd(VolRef<u8> src, VolRef<u8> se, bool full_shape,
                                           MutVolRef<u8> dst) noexcept;
[[nodiscard]] Error morph_close_nd(VolRef<f64> src, VolRef<u8> se, f64 pad_val,
                                   MutVolRef<f64> dst, Allocator* alloc = nullptr);
[[nodiscard]] Error morph_close_nd(VolRef<u8> src, VolRef<u8> se, u8 pad_val,
                                   MutVolRef<u8> dst, Allocator* alloc = nullptr);
[[nodiscard]] Error morph_close_binary_nd(VolRef<u8> src, VolRef<u8> se,
                                          MutVolRef<u8> dst, Allocator* alloc = nullptr);

// Morphological reconstruction by dilation (Vincent 1993 fast hybrid algorithm, 2D & 3D).
[[nodiscard]] Error imreconstruct(MatRef<f64> marker, MatRef<f64> mask, i32 conn,
                                  MutMatRef<f64> out, Allocator* alloc = nullptr);
[[nodiscard]] Error imreconstruct_3d(VolRef<f64> marker, VolRef<f64> mask, i32 conn,
                                     MutVolRef<f64> out, Allocator* alloc = nullptr);

// Fill interior holes or seed-connected background regions in binary (0/1) or grayscale f64 2D/3D images.
[[nodiscard]] Error imfill_holes(MatRef<u8> bw, i32 conn, MutMatRef<u8> out,
                                 Allocator* alloc = nullptr);
[[nodiscard]] Error imfill_holes(MatRef<f64> img, i32 conn, MutMatRef<f64> out,
                                 Allocator* alloc = nullptr);
[[nodiscard]] Error imfill_holes_3d(VolRef<u8> bw, i32 conn, MutVolRef<u8> out,
                                    Allocator* alloc = nullptr);
[[nodiscard]] Error imfill_holes_3d(VolRef<f64> img, i32 conn, MutVolRef<f64> out,
                                    Allocator* alloc = nullptr);
[[nodiscard]] Error imfill_seeds(VolRef<u8> bw, ArrayRef<usize> seed_indices_0based, i32 conn,
                                 MutVolRef<u8> out, Allocator* alloc = nullptr);

// Regional maxima / minima (output 0/1 mask, 2D & 3D).
[[nodiscard]] Error imregionalmax_2d(MatRef<f64> img, i32 conn, MutMatRef<u8> out,
                                     Allocator* alloc = nullptr);
[[nodiscard]] Error imregionalmin_2d(MatRef<f64> img, i32 conn, MutMatRef<u8> out,
                                     Allocator* alloc = nullptr);
[[nodiscard]] Error imregionalmax_3d(VolRef<f64> img, i32 conn, MutVolRef<u8> out,
                                     Allocator* alloc = nullptr);
[[nodiscard]] Error imregionalmin_3d(VolRef<f64> img, i32 conn, MutVolRef<u8> out,
                                     Allocator* alloc = nullptr);

// H-maxima / H-minima transforms.
[[nodiscard]] Error imhmax_2d(MatRef<f64> img, f64 h, i32 conn, MutMatRef<f64> out,
                              Allocator* alloc = nullptr);
[[nodiscard]] Error imhmin_2d(MatRef<f64> img, f64 h, i32 conn, MutMatRef<f64> out,
                              Allocator* alloc = nullptr);

// Minima imposition (Soille 1999). `is_float_class` chooses h = (max-min)/1000 vs h = 1.
[[nodiscard]] Error imimposemin_2d(MatRef<f64> img, MatRef<u8> bw, bool is_float_class, i32 conn,
                                   MutMatRef<f64> out, Allocator* alloc = nullptr);

// Clear or keep foreground/intensity structures touching selected border faces (bits: 1=top, 2=bottom, 4=left, 8=right, 16=front, 32=back).
[[nodiscard]] Error imclearborder_binary(MatRef<u8> bw, i32 conn, MutMatRef<u8> out,
                                         Allocator* alloc = nullptr);
[[nodiscard]] Error imkeepborder_binary(MatRef<u8> bw, i32 conn, MutMatRef<u8> out,
                                        Allocator* alloc = nullptr);
[[nodiscard]] Error imclearborder_nd(VolRef<u8> bw, i32 conn, MutVolRef<u8> out,
                                     Allocator* alloc = nullptr);
[[nodiscard]] Error imclearborder_nd(VolRef<f64> img, i32 conn, f64 class_min, MutVolRef<f64> out,
                                     Allocator* alloc = nullptr);
[[nodiscard]] Error imkeepborder_nd(VolRef<u8> bw, i32 conn, u32 border_mask, MutVolRef<u8> out,
                                    Allocator* alloc = nullptr);
[[nodiscard]] Error imkeepborder_nd(VolRef<f64> img, i32 conn, u32 border_mask, f64 class_min,
                                    MutVolRef<f64> out, Allocator* alloc = nullptr);

// Pack / unpack binary 2D images into 32-bit column words (`packed_h = ceil(height / 32)`).
[[nodiscard]] Error bwpack_2d(MatRef<u8> bw, MutMatRef<u32> out) noexcept;
[[nodiscard]] Error bwunpack_2d(MatRef<u32> packed, MutMatRef<u8> out) noexcept;

// General n x n binary neighborhood LUT filter (`lut.size() == 2^(n*n)`).
[[nodiscard]] Error bwlookup_nxn(MatRef<u8> bw, ArrayRef<f64> lut, usize n,
                                 MutMatRef<f64> out) noexcept;

enum class BwmorphOp : u8 {
    Dilate = 0,
    Erode,
    Bridge,
    Clean,
    Diag,
    Endpoints,
    Fatten,
    Fill,
    Hbreak,
    Majority,
    Perim4,
    Perim8,
    Remove,
    Open,
    Close,
    Bothat,
    Tophat,
    Thin,
    Skel,
    Shrink,
    Spur,
    Thicken,
    Branchpoints,
};

// Binary 2D morphology (`iterations < 0` repeats until convergence).
[[nodiscard]] Error bwmorph_2d(MatRef<u8> bw, BwmorphOp op, i32 iterations, MutMatRef<u8> out,
                               Allocator* alloc = nullptr);

enum class Bwmorph3Op : u8 {
    Branchpoints = 0,
    Clean,
    Endpoints,
    Fill,
    Majority,
    Remove,
};

// Binary 3D volume morphology (column-major `height x width x pages`).
[[nodiscard]] Error bwmorph3_3d(VolRef<u8> vol, Bwmorph3Op op, MutVolRef<u8> out) noexcept;

struct BoundaryPoint {
    i64 row = 0; // 0-based
    i64 col = 0; // 0-based
};

// Moore-Neighbor boundary tracing on 2D binary image.
// `first_step_dir`: 0..7 for 8-conn (N,NE,E,SE,S,SW,W,NW); 0..3 for 4-conn (N,E,S,W).
// `max_points == 0` traces the full closed contour.
[[nodiscard]] Result<Array<BoundaryPoint>> bwtraceboundary_2d(
    MatRef<u8> bw, i64 start_row, i64 start_col, i32 first_step_dir, i32 conn = 8,
    usize max_points = 0, bool clockwise = true, Allocator* alloc = nullptr);

// ============================================================================
// Spatial, Statistical, 3D & Denoising Filters
// ============================================================================

enum class PadMode : u8 {
    Constant = 0,
    Replicate,
    Symmetric,
    Circular,
};

// Pad a 2D/3D column-major array (`height x width x pages`).
[[nodiscard]] Error padarray(VolRef<f64> src, i32 pre_r, i32 post_r, i32 pre_c, i32 post_c,
                             i32 pre_p, i32 post_p, PadMode mode, f64 pad_value,
                             MutVolRef<f64> out) noexcept;
[[nodiscard]] inline Error padarray(MatRef<f64> src, i32 pre_r, i32 post_r, i32 pre_c, i32 post_c,
                                    PadMode mode, f64 pad_value, MutMatRef<f64> out) noexcept {
    if (src.empty() || out.empty()) return Error{ErrorCode::InvalidArgument, 0};
    return padarray(VolRef<f64>(ArrayRef<f64>(src.data(), src.size()), src.rows(), src.cols(), 1u),
                    pre_r, post_r, pre_c, post_c, 0, 0, mode, pad_value,
                    MutVolRef<f64>(MutArrayRef<f64>(out.data(), out.size()), out.rows(), out.cols(),
                                   1u));
}

// Standard 2D filter kernel factories (`fspecial`).
[[nodiscard]] Result<Kernel2D> fspecial_average(i32 rows, i32 cols, Allocator* alloc = nullptr);
[[nodiscard]] Result<Kernel2D> fspecial_gaussian(i32 rows, i32 cols, f64 sigma,
                                                 Allocator* alloc = nullptr);
[[nodiscard]] Result<Kernel2D> fspecial_laplacian(f64 alpha = 0.2, Allocator* alloc = nullptr);
[[nodiscard]] Result<Kernel2D> fspecial_log(i32 rows, i32 cols, f64 sigma,
                                            Allocator* alloc = nullptr);
[[nodiscard]] Result<Kernel2D> fspecial_sobel(Allocator* alloc = nullptr);
[[nodiscard]] Result<Kernel2D> fspecial_prewitt(Allocator* alloc = nullptr);
[[nodiscard]] Result<Kernel2D> fspecial_disk(f64 radius, Allocator* alloc = nullptr);
[[nodiscard]] Result<Kernel2D> fspecial_motion(f64 length, f64 theta_deg,
                                               Allocator* alloc = nullptr);
[[nodiscard]] Result<Kernel2D> fspecial_unsharp(f64 alpha = 0.2, Allocator* alloc = nullptr);

struct ImfilterOptions {
    PadMode boundary = PadMode::Constant;
    f64 pad_value = 0.0;
    bool full = false;
    bool flip_kernel = false;
};

// 2D correlation (`flip_kernel == false`) or convolution (`flip_kernel == true`).
// Output size is `(height + k_h - 1) x (width + k_w - 1)` when `full == true`, else `height x width`.
[[nodiscard]] Error imfilter_2d(MatRef<f64> img, MatRef<f64> kernel, const ImfilterOptions& opts,
                                MutMatRef<f64> out) noexcept;
[[nodiscard]] inline Error imfilter_2d(MatRef<f64> img, MatRef<f64> kernel,
                                       MutMatRef<f64> out) noexcept {
    return imfilter_2d(img, kernel, ImfilterOptions{}, out);
}
[[nodiscard]] Error imfilter_pages_2d(VolRef<f64> vol, MatRef<f64> kernel,
                                      const ImfilterOptions& opts, MutVolRef<f64> out) noexcept;
[[nodiscard]] Error imfilter_3d(VolRef<f64> vol, VolRef<f64> kernel, const ImfilterOptions& opts,
                                MutVolRef<f64> out) noexcept;

// Generalized 2D/3D separable Gaussian and box filters supporting arbitrary padding and normalization.
[[nodiscard]] Error gaussian_filter_2d_ex(VolRef<f64> vol, f64 sig_r, f64 sig_c,
                                          i32 fs_r, i32 fs_c, PadMode pad_mode, f64 pad_value,
                                          MutVolRef<f64> out, Allocator* alloc = nullptr);
[[nodiscard]] Error gaussian_filter_3d_ex(VolRef<f64> vol, f64 sig_r, f64 sig_c, f64 sig_p,
                                          i32 fs_r, i32 fs_c, i32 fs_p, PadMode pad_mode,
                                          f64 pad_value, MutVolRef<f64> out,
                                          Allocator* alloc = nullptr);
[[nodiscard]] Error box_filter_2d_ex(VolRef<f64> vol, i32 fh, i32 fw, PadMode pad_mode,
                                     f64 pad_value, f64 norm_factor, MutVolRef<f64> out,
                                     Allocator* alloc = nullptr);
[[nodiscard]] Error box_filter_3d_ex(VolRef<f64> vol, i32 fh, i32 fw, i32 fp, PadMode pad_mode,
                                     f64 pad_value, f64 norm_factor, MutVolRef<f64> out,
                                     Allocator* alloc = nullptr);

// 2D / 3D box filter on precomputed integral images `(h1 x w1 [x pages])` or `(h1 x w1 x d1)`.
[[nodiscard]] Error integral_box_filter_2d(VolRef<f64> sat, i32 fh, i32 fw, f64 norm_factor,
                                           MutVolRef<f64> out) noexcept;
[[nodiscard]] inline Error integral_box_filter_2d(MatRef<f64> sat, i32 fh, i32 fw, f64 norm_factor,
                                                  MutMatRef<f64> out) noexcept {
    if (sat.empty() || out.empty()) return Error{ErrorCode::InvalidArgument, 0};
    return integral_box_filter_2d(
        VolRef<f64>(ArrayRef<f64>(sat.data(), sat.size()), sat.rows(), sat.cols(), 1u), fh, fw,
        norm_factor,
        MutVolRef<f64>(MutArrayRef<f64>(out.data(), out.size()), out.rows(), out.cols(), 1u));
}
[[nodiscard]] Error integral_box_filter_3d(VolRef<f64> sat, i32 fh, i32 fw, i32 fp,
                                           f64 norm_factor, MutVolRef<f64> out) noexcept;

// 2D / 3D mode filter (`fd == 0` => 2D; `pad_mode` in {Symmetric, Replicate, Constant}).
[[nodiscard]] Error modefilt(VolRef<u8> src, i32 fh, i32 fw, i32 fd, PadMode pad_mode,
                             MutVolRef<u8> out) noexcept;
[[nodiscard]] Error modefilt(VolRef<f64> src, i32 fh, i32 fw, i32 fd, PadMode pad_mode,
                             MutVolRef<f64> out, Allocator* alloc = nullptr);

// 2D median filter (zero-padded borders; Huang O(W) sliding histogram for odd u8, med9 for 3x3 f64).
[[nodiscard]] Error medfilt2(MatRef<u8> src, i32 rows, i32 cols, MutMatRef<u8> out,
                             Allocator* alloc = nullptr);
[[nodiscard]] Error medfilt2(MatRef<f64> src, i32 rows, i32 cols, MutMatRef<f64> out,
                             Allocator* alloc = nullptr);
[[nodiscard]] Error medfilt2_ex(MatRef<f64> src, i32 rows, i32 cols, PadMode pad_mode,
                                f64 pad_value, MutMatRef<f64> out, Allocator* alloc = nullptr);

// Unsharp masking (`I + amount * mask * (I - gauss(I, radius))`).
[[nodiscard]] Error imsharpen_2d(MatRef<f64> img, f64 radius, f64 amount, f64 threshold,
                                 MutMatRef<f64> out, Allocator* alloc = nullptr);

// Edge-preserving bilateral filter (replicate border, and generalized 2D / RGB forms).
[[nodiscard]] Error imbilatfilt_2d(MatRef<f64> img, f64 degree_of_smoothing, f64 spatial_sigma,
                                   MutMatRef<f64> out, Allocator* alloc = nullptr);
[[nodiscard]] Error imbilatfilt_2d_ex(MatRef<f64> img, f64 degree_of_smoothing, f64 spatial_sigma,
                                      i32 nhood_size, PadMode pad_mode, f64 pad_value,
                                      MutMatRef<f64> out, Allocator* alloc = nullptr);
[[nodiscard]] Error imbilatfilt_rgb_ex(VolRef<f64> rgb, f64 degree_of_smoothing, f64 spatial_sigma,
                                       i32 nhood_size, PadMode pad_mode, f64 pad_value,
                                       MutVolRef<f64> out, Allocator* alloc = nullptr);

// Local standard deviation, general 0-based order-statistic (`0 <= nth < domain_nnz`), local entropy, and local range filters.
[[nodiscard]] Error stdfilt_2d(MatRef<f64> img, MatRef<u8> domain, MutMatRef<f64> out,
                               Allocator* alloc = nullptr);
[[nodiscard]] Error stdfilt_3d(VolRef<f64> vol, VolRef<u8> domain, MutVolRef<f64> out,
                               Allocator* alloc = nullptr);
[[nodiscard]] Error ordfilt2_2d(MatRef<f64> img, i32 nth, MatRef<u8> domain,
                                ArrayRef<f64> additive_offsets, PadMode boundary, f64 pad_value,
                                MutMatRef<f64> out, Allocator* alloc = nullptr);
[[nodiscard]] Error entropyfilt_2d(MatRef<u8> img, i32 nbins, MatRef<u8> domain,
                                   MutMatRef<f64> out, Allocator* alloc = nullptr);
[[nodiscard]] Error rangefilt_2d(MatRef<f64> img, MatRef<u8> domain, MutMatRef<f64> out,
                                 Allocator* alloc = nullptr);
[[nodiscard]] Error rangefilt_3d(VolRef<f64> vol, VolRef<u8> domain, MutVolRef<f64> out,
                                 Allocator* alloc = nullptr);

// Adaptive 2D Wiener filter (`noise_in` NaN => estimate as mean local variance; returns noise power).
[[nodiscard]] Result<f64> wiener2_2d(MatRef<f64> unit_img, usize nh, usize nw, f64 noise_in,
                                     MutMatRef<f64> out, Allocator* alloc = nullptr);

// 3D separable box, separable Gaussian (replicate border), and 3D median (symmetric border).
[[nodiscard]] Error imboxfilt3(VolRef<f64> vol, i32 fh, i32 fw, i32 fp, MutVolRef<f64> out,
                               Allocator* alloc = nullptr);
[[nodiscard]] Error imgaussfilt3(VolRef<f64> vol, f64 sig_h, f64 sig_w, f64 sig_p,
                                 MutVolRef<f64> out, Allocator* alloc = nullptr);
[[nodiscard]] Error medfilt3(VolRef<f64> vol, i32 m, i32 n, i32 p, MutVolRef<f64> out,
                             Allocator* alloc = nullptr);
[[nodiscard]] Error medfilt3_ex(VolRef<f64> vol, i32 m, i32 n, i32 p, PadMode pad_mode,
                                f64 pad_value, MutVolRef<f64> out, Allocator* alloc = nullptr);

// 2D convolution Toeplitz matrix (`((m+h_rows-1)*(n+h_cols-1)) x (m*n)`).
[[nodiscard]] Error convmtx2(MatRef<f64> h, usize m, usize n, MutMatRef<f64> out) noexcept;
[[nodiscard]] Error convmtx2_triplets(MatRef<f64> h, usize m, usize n,
                                      Array<i64>& out_rows, Array<i64>& out_cols,
                                      Array<f64>& out_vals);

// 2D frequency response (`out_h` is `m x n` col-major, `out_f1` length `m`, `out_f2` length `n`).
[[nodiscard]] Error freqz2_2d(MatRef<f64> h, MutMatRef<c64> out_h, MutArrayRef<f64> out_f1,
                              MutArrayRef<f64> out_f2, Allocator* alloc = nullptr);

// Perona-Malik 2D and 3D anisotropic diffusion.
[[nodiscard]] Error imdiffusefilt_2d(MatRef<f64> img, ArrayRef<f64> grad_thresh_per_iter,
                                     bool maximal_conn, bool exponential_cond, MutMatRef<f64> out,
                                     Allocator* alloc = nullptr);
[[nodiscard]] Error imdiffusefilt_3d(VolRef<f64> vol, ArrayRef<f64> grad_thresh_per_iter,
                                     bool maximal_conn, bool exponential_cond, MutVolRef<f64> out,
                                     Allocator* alloc = nullptr);

// 2D Gabor spatial kernel and FFT-domain filtering (single and bank).
[[nodiscard]] usize gabor_kernel_size(f64 wavelength, f64 sfb, f64 aspect) noexcept;
[[nodiscard]] Error gabor_spatial_kernel(f64 wavelength, f64 orientation_deg, f64 sfb, f64 aspect,
                                         MutMatRef<c64> out) noexcept;
[[nodiscard]] Error imgaborfilt_2d(MatRef<f64> img, f64 wavelength, f64 orientation_deg, f64 sfb,
                                   f64 aspect, MutMatRef<f64> out_mag, MutMatRef<f64> out_phase,
                                   Allocator* alloc = nullptr);
[[nodiscard]] Error imgaborfilt_bank_2d(MatRef<f64> img, ArrayRef<f64> wavelengths,
                                        ArrayRef<f64> orientations, ArrayRef<f64> sfbs,
                                        ArrayRef<f64> aspects, MutVolRef<f64> out_mag,
                                        MutVolRef<f64> out_phase = {},
                                        Allocator* alloc = nullptr);

// Immerkaer (1996) noise standard deviation estimate & Non-Local Means 2D denoising (returns est_dos).
[[nodiscard]] f64 immerkaer_dos_2d(MatRef<f64> img) noexcept;
[[nodiscard]] Result<f64> imnlmfilt_2d(MatRef<f64> img, f64 dos, i32 swsize, i32 cwsize,
                                       MutMatRef<f64> out, Allocator* alloc = nullptr);

// ============================================================================
// Image Transforms, Test Patterns, Correlation & Deconvolution
// ============================================================================

enum class PhantomModel : u8 {
    ModifiedSheppLogan = 0,
    SheppLogan,
};

// Orthonormal N x N Type-II DCT basis matrix (`dctmtx`).
[[nodiscard]] Error dct_matrix(MutMatRef<f64> out) noexcept;

// Separable 2D Type-II DCT and Type-III IDCT (`height x width` col-major).
[[nodiscard]] Error dct_2d(MatRef<f64> in, MutMatRef<f64> out, Allocator* alloc = nullptr);
[[nodiscard]] Error idct_2d(MatRef<f64> in, MutMatRef<f64> out, Allocator* alloc = nullptr);

// 2D and 3D integral images (zero-bordered `(h+1) x (w+1) [x (d+1)]` col-major, and rotated `(h+1) x (w+2)`).
[[nodiscard]] Error integral_image_2d(MatRef<f64> in, MutMatRef<f64> out_sat) noexcept;
[[nodiscard]] Error integral_image_2d_rotated(MatRef<f64> in, MutMatRef<f64> out_rsat) noexcept;
[[nodiscard]] Error integral_image_3d(VolRef<f64> in, MutVolRef<f64> out_sat) noexcept;

// Standard 10 x 6 Shepp-Logan ellipse table and `n x n` phantom rasterizer.
[[nodiscard]] Error phantom_ellipses(PhantomModel model, MutMatRef<f64> out_10x6) noexcept;
[[nodiscard]] Error phantom_from_ellipses(MatRef<f64> ellipses_nx6, MutMatRef<f64> out_nxn,
                                          Allocator* alloc = nullptr);

// Checkerboard test image (`(2*tiles_y*side) x (2*tiles_x*side)` col-major).
[[nodiscard]] Error checkerboard(usize side, usize tiles_y, usize tiles_x, MutMatRef<f64> out,
                                 Allocator* alloc = nullptr);

// Point-spread function <-> optical transfer function conversions.
[[nodiscard]] Error psf_to_otf(MatRef<f64> psf, MutMatRef<c64> out_otf,
                               Allocator* alloc = nullptr);
[[nodiscard]] Error otf_to_psf(MatRef<c64> otf, MutMatRef<c64> out_psf,
                               Allocator* alloc = nullptr);

// Normalized 2D cross-correlation (`(ih+th-1) x (iw+tw-1)` col-major).
[[nodiscard]] Error normxcorr2(MatRef<f64> templ, MatRef<f64> img, MutMatRef<f64> out,
                               Allocator* alloc = nullptr);

// 2D Wiener deconvolution (`ncorr`/`icorr` size 1 for scalar spectrum or `height*width` ACF).
[[nodiscard]] Error deconvwnr_2d(MatRef<f64> img, MatRef<f64> psf, ArrayRef<f64> ncorr_col_major,
                                 ArrayRef<f64> icorr_col_major, MutMatRef<f64> out,
                                 Allocator* alloc = nullptr);

// 2D edge taper for FFT-based deconvolution.
[[nodiscard]] Error edgetaper_2d(MatRef<f64> img, MatRef<f64> psf, MutMatRef<f64> out,
                                 Allocator* alloc = nullptr);

// 2D Tikhonov-regularized deconvolution (`regop` empty uses default 3x3 Laplacian; returns lambda).
[[nodiscard]] Result<f64> deconvreg_2d(MatRef<f64> img, MatRef<f64> psf, f64 noise_power,
                                       f64 lambda_lo, f64 lambda_hi, MatRef<f64> regop,
                                       MutMatRef<f64> out, Allocator* alloc = nullptr);

// ============================================================================
// Connected Components, Distance Transform & Region Descriptors
// ============================================================================

enum class RegionPropFlags : u32 {
    Basic = 0u,
    Ellipse = 1u << 0,
    Perimeter = 1u << 1,
    Topology = 1u << 2,
};

[[nodiscard]] constexpr RegionPropFlags operator|(RegionPropFlags a, RegionPropFlags b) noexcept {
    return static_cast<RegionPropFlags>(as<u32>(a) | as<u32>(b));
}
[[nodiscard]] constexpr RegionPropFlags operator&(RegionPropFlags a, RegionPropFlags b) noexcept {
    return static_cast<RegionPropFlags>(as<u32>(a) & as<u32>(b));
}
[[nodiscard]] constexpr RegionPropFlags operator~(RegionPropFlags a) noexcept {
    return static_cast<RegionPropFlags>(~as<u32>(a));
}

struct RegionProps2D {
    i64 area = 0;
    f64 centroid_x = 0.0; // 0-based column mean
    f64 centroid_y = 0.0; // 0-based row mean
    i32 min_col = 0;
    i32 min_row = 0;
    i32 max_col = 0;
    i32 max_row = 0;
    f64 major_axis_length = 0.0;
    f64 minor_axis_length = 0.0;
    f64 eccentricity = 0.0;
    f64 orientation_deg = 0.0;
    f64 equiv_diameter = 0.0;
    f64 extent = 0.0;
    f64 perimeter = 0.0;
    i64 filled_area = 0;
    f64 euler_number = 0.0;
};

enum class RegionAttr : u8 {
    Area = 0,
    Circularity,
    ConvexArea,
    Eccentricity,
    EquivDiameter,
    EulerNumber,
    Extent,
    FilledArea,
    MajorAxisLength,
    MaxIntensity,
    MeanIntensity,
    MinIntensity,
    MinorAxisLength,
    Orientation,
    Perimeter,
    PerimeterOld,
    Solidity,
};

// 2D / 3D connected component labeling (column-major scan order, returns num_labels).
[[nodiscard]] Result<i32> bwlabel_2d(MatRef<u8> bw, i32 conn, MutMatRef<i32> out_labels,
                                     Allocator* alloc = nullptr);
[[nodiscard]] Result<i32> bwlabel_3d(VolRef<u8> vol, i32 conn, MutVolRef<i32> out_labels,
                                     Allocator* alloc = nullptr);

// Contiguous vertical foreground span [r0..r1] in column `c` with canonical
// 1..num_labels component id, ordered lexicographically by (c, r0).
struct BwColumnRun {
    i32 c = 0;
    i32 r0 = 0;
    i32 r1 = 0;
    i32 label = 0;
};

struct BwColumnRunsResult {
    i32 num_labels = 0;
    Array<BwColumnRun> runs;

    BwColumnRunsResult() noexcept = default;
    explicit BwColumnRunsResult(Allocator* alloc) noexcept : runs(alloc) {}
    BwColumnRunsResult(i32 num_labels_in, Array<BwColumnRun> runs_in) noexcept
        : num_labels(num_labels_in), runs(keel::move(runs_in)) {}
};

// Extract connected-component column runs directly from a 2D binary mask
// without materializing a full H*W label matrix.
[[nodiscard]] Result<BwColumnRunsResult> bw_column_runs_2d(
    MatRef<u8> bw, i32 conn = 8, Allocator* alloc = nullptr);

// Binary perimeter, area (Pratt), area opening, area filter, seed-based component selection, Euler number.
[[nodiscard]] Error bwperim_2d(MatRef<u8> bw, i32 conn, MutMatRef<u8> out) noexcept;
[[nodiscard]] Error bwperim_3d(VolRef<u8> bw, i32 conn, MutVolRef<u8> out) noexcept;
[[nodiscard]] Result<f64> bwarea_2d(MatRef<u8> bw) noexcept;
[[nodiscard]] Error bwareaopen_2d(MatRef<u8> bw, i32 min_area, i32 conn, MutMatRef<u8> out,
                                  Allocator* alloc = nullptr);
[[nodiscard]] Error bwareaopen_3d(VolRef<u8> bw, i32 min_area, i32 conn, MutVolRef<u8> out,
                                  Allocator* alloc = nullptr);
[[nodiscard]] Error bwareafilt_2d(MatRef<u8> bw, f64 lo, f64 hi, usize n_keep, bool keep_largest,
                                  i32 conn, MutMatRef<u8> out, Allocator* alloc = nullptr);
[[nodiscard]] Error bwselect_2d(MatRef<u8> bw, ArrayRef<i32> seed_rows, ArrayRef<i32> seed_cols,
                                i32 conn, MutMatRef<u8> out, Allocator* alloc = nullptr);
[[nodiscard]] Result<f64> bweuler_2d(MatRef<u8> bw, i32 conn) noexcept;

// Exact O(N) Euclidean distance transform (Felzenszwalb-Huttenlocher 2004, 2D & 3D).
[[nodiscard]] Error bwdist_euclidean_2d(MatRef<u8> bw, MutMatRef<f64> out_dist,
                                        Allocator* alloc = nullptr);
[[nodiscard]] Error bwdist_euclidean_3d(VolRef<u8> bw, MutVolRef<f64> out_dist,
                                        Allocator* alloc = nullptr);
[[nodiscard]] Error bwdist_idx_3d(VolRef<u8> bw, MutVolRef<u32> out_idx,
                                  Allocator* alloc = nullptr);

struct BoundariesResult {
    i32 num_labels = 0;
    Array<BoundaryPoint> points;
    Array<usize> offsets;

    BoundariesResult() noexcept = default;
    explicit BoundariesResult(Allocator* alloc) noexcept : points(alloc), offsets(alloc) {}
    BoundariesResult(i32 num_labels_in, Array<BoundaryPoint> points_in,
                     Array<usize> offsets_in) noexcept
        : num_labels(num_labels_in),
          points(keel::move(points_in)),
          offsets(keel::move(offsets_in)) {}
};

// Moore-Neighbor outer boundary tracing for all connected components (CSR offsets).
[[nodiscard]] Result<BoundariesResult> bwboundaries_2d(MatRef<u8> bw, i32 conn,
                                                       MutMatRef<i32> out_labels,
                                                       Allocator* alloc = nullptr);

struct BoundariesHolesResult {
    i32 num_objects = 0;
    i32 num_holes = 0;
    Array<BoundaryPoint> points;
    Array<usize> offsets;
    Array<f64> adj_children_1based;
    Array<f64> adj_parents_1based;

    BoundariesHolesResult() noexcept = default;
    explicit BoundariesHolesResult(Allocator* alloc) noexcept
        : points(alloc), offsets(alloc), adj_children_1based(alloc), adj_parents_1based(alloc) {}
};

// Moore-Neighbor outer + hole boundary tracing and parent-child adjacency list.
[[nodiscard]] Result<BoundariesHolesResult> bwboundaries_holes_2d(
    MatRef<u8> bw, i32 conn, bool include_holes, MutMatRef<i32> out_labels,
    Allocator* alloc = nullptr);

// Vossepoel-Smeulders boundary perimeter for a single labeled region.
[[nodiscard]] Result<f64> region_perimeter_2d(MatRef<i32> labels, i32 label, i32 start_row,
                                              i32 start_col, Allocator* alloc = nullptr);

// Per-region geometric descriptors from a 1..num_labels label image or binary mask.
[[nodiscard]] Result<Array<RegionProps2D>> region_props_2d(
    MatRef<i32> labels, i32 num_labels, RegionPropFlags prop_flags = RegionPropFlags::Basic,
    Allocator* alloc = nullptr);
[[nodiscard]] Result<Array<RegionProps2D>> region_props_bw_2d(
    MatRef<u8> bw, i32 conn = 8, RegionPropFlags prop_flags = RegionPropFlags::Basic,
    Allocator* alloc = nullptr);

struct RegionPropsBwRunsResult {
    Array<RegionProps2D> props;
    Array<BwColumnRun> runs;

    RegionPropsBwRunsResult() noexcept = default;
    explicit RegionPropsBwRunsResult(Allocator* alloc) noexcept : props(alloc), runs(alloc) {}
    RegionPropsBwRunsResult(Array<RegionProps2D> props_in, Array<BwColumnRun> runs_in) noexcept
        : props(keel::move(props_in)), runs(keel::move(runs_in)) {}
};

// Compute RegionProps2D descriptors and return the canonical column runs in a
// single CCL pass (lets callers populate PixelIdxList / PixelList / intensities
// directly from runs without allocating an H*W label matrix).
[[nodiscard]] Result<RegionPropsBwRunsResult> region_props_bw_runs_2d(
    MatRef<u8> bw, i32 conn = 8, RegionPropFlags prop_flags = RegionPropFlags::Basic,
    Allocator* alloc = nullptr);

// Component attribute evaluation (supports all 17 bwpropfilt attributes on CSR pixel lists).
[[nodiscard]] Error region_component_attrs(ArrayRef<i32> pixel_rows, ArrayRef<i32> pixel_cols,
                                           ArrayRef<usize> comp_offsets, usize height, usize width,
                                           i32 conn, RegionAttr attr, MatRef<f64> marker,
                                           MutArrayRef<f64> out_values,
                                           Allocator* alloc = nullptr);

struct ChainCodeResult {
    Array<f64> fcc;
    Array<f64> diff;

    ChainCodeResult() noexcept = default;
    explicit ChainCodeResult(Allocator* alloc) noexcept : fcc(alloc), diff(alloc) {}
    ChainCodeResult(Array<f64> fcc_in, Array<f64> diff_in) noexcept
        : fcc(keel::move(fcc_in)), diff(keel::move(diff_in)) {}
};

// 8-direction Freeman chain code and cyclic mod-8 first difference.
[[nodiscard]] Result<ChainCodeResult> freeman_chain_code(ArrayRef<f64> rows, ArrayRef<f64> cols,
                                                         Allocator* alloc = nullptr);

// ============================================================================
// Gradients, Edge Detection, Corners & Hough Transforms
// ============================================================================

enum class GradientMethod : u8 {
    Sobel = 0,
    Prewitt,
    Central,
    Intermediate,
};

enum class EdgeMethod : u8 {
    Sobel = 0,
    Prewitt,
    Roberts,
    Log,
    ZeroCross,
    Canny,
    ApproxCanny,
};

enum class EdgeDirection : u8 {
    Both = 0,
    Horizontal,
    Vertical,
};

enum class CornerMethod : u8 {
    Harris = 0,
    MinimumEigenvalue,
};

struct HoughLine {
    f64 p1x = 0.0; // 0-based column
    f64 p1y = 0.0; // 0-based row
    f64 p2x = 0.0; // 0-based column
    f64 p2y = 0.0; // 0-based row
    f64 theta = 0.0;
    f64 rho = 0.0;
};

struct HoughResult {
    usize num_rho = 0;
    usize num_theta = 0;
    Array<f64> accumulator; // Column-major `num_rho x num_theta`
    Array<f64> rho;

    HoughResult() noexcept = default;
    explicit HoughResult(Allocator* alloc) noexcept : accumulator(alloc), rho(alloc) {}
    HoughResult(usize nrho_in, usize ntheta_in, Array<f64> acc_in, Array<f64> rho_in) noexcept
        : num_rho(nrho_in),
          num_theta(ntheta_in),
          accumulator(keel::move(acc_in)),
          rho(keel::move(rho_in)) {}

    [[nodiscard]] MatRef<f64> view() const noexcept KEEL_LIFETIMEBOUND {
        return MatRef<f64>(accumulator.as_ref(), num_rho, num_theta);
    }
};

enum class CirclePolarity : u8 {
    Bright = 0,
    Dark,
};

enum class CircleMethod : u8 {
    PhaseCode = 0,
    TwoStage,
};

struct CircleDetection {
    f64 center_x = 0.0; // 0-based column
    f64 center_y = 0.0; // 0-based row
    f64 radius = 0.0;
    f64 metric = 0.0;
};

struct FindCirclesOptions {
    CirclePolarity polarity = CirclePolarity::Bright;
    CircleMethod method = CircleMethod::PhaseCode;
    f64 sensitivity = 0.85;
    f64 edge_threshold = -1.0; // < 0 => automatic Otsu threshold on normalized Sobel
    bool use_single_grad = false;
};

// 2D and 3D image directional gradients (`height x width [x depth]` col-major).
[[nodiscard]] Error imgradientxy_2d(MatRef<f64> img, GradientMethod method, MutMatRef<f64> out_gx,
                                    MutMatRef<f64> out_gy) noexcept;
[[nodiscard]] Error imgradient_roberts_2d(MatRef<f64> img, MutMatRef<f64> out_mag,
                                          MutMatRef<f64> out_dir = {}) noexcept;
[[nodiscard]] Error imgradientxyz_3d(VolRef<f64> vol, GradientMethod method,
                                     MutVolRef<f64> out_gx, MutVolRef<f64> out_gy,
                                     MutVolRef<f64> out_gz) noexcept;

// 2D edge detection (`thresh` NaN => automatic threshold).
struct EdgeOptions {
    EdgeMethod method = EdgeMethod::Sobel;
    f64 thresh_lo = Limits<f64>::quiet_nan();
    f64 thresh_hi = Limits<f64>::quiet_nan();
    bool thresh_specified = false;
    f64 sigma = Limits<f64>::quiet_nan();
    EdgeDirection direction = EdgeDirection::Both;
    bool thinning = true;
};

[[nodiscard]] Error edge_2d_ex(MatRef<f64> img, const EdgeOptions& opts, MutMatRef<u8> out,
                               f64& out_thresh_lo, f64& out_thresh_hi,
                               MutMatRef<f64> out_gv = {}, MutMatRef<f64> out_gh = {},
                               Allocator* alloc = nullptr);
[[nodiscard]] Error edge_2d(MatRef<f64> img, EdgeMethod method, f64 thresh, MutMatRef<u8> out,
                            Allocator* alloc = nullptr);
[[nodiscard]] Error edge_2d(MatRef<u8> img, EdgeMethod method, f64 thresh, MutMatRef<u8> out,
                            Allocator* alloc = nullptr);

// Harris / Shi-Tomasi corner response matrix (`filter_coef` empty => default 5-tap Gaussian).
[[nodiscard]] Error cornermetric_2d(MatRef<f64> unit_img, CornerMethod method,
                                    f64 sensitivity_factor, ArrayRef<f64> filter_coef,
                                    MutMatRef<f64> out, Allocator* alloc = nullptr);

// Extract up to `max_n` (`< 0` for all) 0-based corner peaks from a cornermetric map.
[[nodiscard]] Result<Array<BoundaryPoint>> corner_peaks_2d(MatRef<f64> metric, i32 max_n,
                                                           f64 quality_level,
                                                           Allocator* alloc = nullptr);

// Standard 2D Hough transform, peak extraction, and line segment extraction.
[[nodiscard]] Result<HoughResult> hough_2d(MatRef<u8> bw, f64 rho_res, ArrayRef<f64> theta_deg,
                                           Allocator* alloc = nullptr);
[[nodiscard]] Result<Array<BoundaryPoint>> houghpeaks_2d(MatRef<f64> h_acc, usize num_peaks,
                                                         f64 threshold, usize nhood_rho,
                                                         usize nhood_theta,
                                                         ArrayRef<f64> theta_deg,
                                                         Allocator* alloc = nullptr);
[[nodiscard]] Result<Array<HoughLine>> houghlines_2d(MatRef<u8> bw, ArrayRef<f64> theta_deg,
                                                     ArrayRef<f64> rho,
                                                     ArrayRef<BoundaryPoint> peaks_0based,
                                                     f64 fill_gap, f64 min_length,
                                                     Allocator* alloc = nullptr);

// Circular Hough Transform.
[[nodiscard]] Result<Array<CircleDetection>> imfindcircles_2d(MatRef<f64> gray, f64 rmin, f64 rmax,
                                                              const FindCirclesOptions& opts = {},
                                                              Allocator* alloc = nullptr);

// ============================================================================
// Segmentation, Geodesic Distances, Inpainting & Polyline Simplification
// ============================================================================

enum class GeodesicMetric : u8 {
    Cityblock = 0,
    Chessboard,
    QuasiEuclidean,
};

// Binary and multi-label mask similarity metrics.
[[nodiscard]] Result<f64> dice_coeff(ArrayRef<u8> a, ArrayRef<u8> b) noexcept;
[[nodiscard]] Result<f64> jaccard_index(ArrayRef<u8> a, ArrayRef<u8> b) noexcept;
[[nodiscard]] Result<Array<f64>> dice_multilabel(ArrayRef<f64> a, ArrayRef<f64> b,
                                                 Allocator* alloc = nullptr);
[[nodiscard]] Result<Array<f64>> jaccard_multilabel(ArrayRef<f64> a, ArrayRef<f64> b,
                                                    Allocator* alloc = nullptr);

// Region boundary mask from a 2D label matrix.
[[nodiscard]] Error boundarymask_2d(MatRef<i32> labels, i32 conn, MutMatRef<u8> out) noexcept;

// 8-connected intensity-tolerance region growing from 0-based `(seed_row, seed_col)`.
[[nodiscard]] Error grayconnected_2d(MatRef<f64> img, i32 seed_row, i32 seed_col, f64 tol,
                                     MutMatRef<u8> out, Allocator* alloc = nullptr);

// Fast-marching pixel weights from intensity difference or DoG gradient magnitude.
[[nodiscard]] Error graydiffweight(ArrayRef<f64> img, f64 ref_gray_val, f64 rolloff_factor,
                                   f64 cutoff, MutArrayRef<f64> out_weights) noexcept;
[[nodiscard]] Error gradientweight_2d(MatRef<f64> img, f64 sigma_x, f64 sigma_y, f64 rolloff_factor,
                                      f64 weight_cutoff, MutMatRef<f64> out_weights,
                                      Allocator* alloc = nullptr);
[[nodiscard]] Error gradientweight_3d(VolRef<f64> img, f64 sigma_x, f64 sigma_y, f64 sigma_z,
                                      f64 rolloff_factor, f64 weight_cutoff,
                                      MutVolRef<f64> out_weights, Allocator* alloc = nullptr);

// Harmonic (Laplacian) region inpainting solved by conjugate gradient.
[[nodiscard]] Error regionfill_2d(MatRef<f64> img, MatRef<u8> mask, MutMatRef<f64> out,
                                  Allocator* alloc = nullptr);

// Scanline even-odd polygon-to-mask rasterizer (0-based vertex coordinates: `vx` = col, `vy` = row).
[[nodiscard]] Error poly2mask_2d(ArrayRef<f64> vx, ArrayRef<f64> vy, MutMatRef<u8> out_bw,
                                 Allocator* alloc = nullptr);

// Gray-weighted and binary geodesic distance transforms (Dijkstra).
[[nodiscard]] Error graydist_2d(MatRef<f64> img, ArrayRef<usize> seed_indices_0based,
                                GeodesicMetric metric, MutMatRef<f64> out_dist,
                                Allocator* alloc = nullptr);
[[nodiscard]] Error bwdistgeodesic_2d(MatRef<u8> bw, ArrayRef<usize> seed_indices_0based,
                                      GeodesicMetric metric, MutMatRef<f64> out_dist,
                                      Allocator* alloc = nullptr);

// Ramer-Douglas-Peucker polyline simplification (returns kept 0-based vertex indices).
[[nodiscard]] Result<Array<i32>> reducepoly(ArrayRef<f64> xs, ArrayRef<f64> ys, f64 tolerance,
                                            Allocator* alloc = nullptr);
[[nodiscard]] Result<Array<i32>> reducepoly(ArrayRef<f32> xs, ArrayRef<f32> ys, f64 tolerance,
                                            Allocator* alloc = nullptr);

// 2D Meyer watershed transform (0 = ridge line, 1..num_basins = catchment basins; returns num_basins).
[[nodiscard]] Result<i32> watershed_2d(MatRef<f64> img, i32 conn, MutMatRef<i32> out_labels,
                                       Allocator* alloc = nullptr);

// ============================================================================
// Multi-Scale SSIM, 2D Correlation, Extended Planar Color / Colormaps & Block Rearrangement
// ============================================================================

[[nodiscard]] f64 corr2(ArrayRef<f64> a, ArrayRef<f64> b) noexcept;

struct MultiSsimScaleMap2D {
    usize height = 0;
    usize width = 0;
    Array<f64> data;

    MultiSsimScaleMap2D() noexcept = default;
    explicit MultiSsimScaleMap2D(Allocator* alloc) noexcept : data(alloc) {}
};

struct MultiSsimScaleMap2DF32 {
    usize height = 0;
    usize width = 0;
    Array<f32> data;

    MultiSsimScaleMap2DF32() noexcept = default;
    explicit MultiSsimScaleMap2DF32(Allocator* alloc) noexcept : data(alloc) {}
};

struct MultiSsimScaleMap3D {
    usize height = 0;
    usize width = 0;
    usize depth = 0;
    Array<f64> data;

    MultiSsimScaleMap3D() noexcept = default;
    explicit MultiSsimScaleMap3D(Allocator* alloc) noexcept : data(alloc) {}
};

[[nodiscard]] Result<f64> multissim_2d(MatRef<f64> a, MatRef<f64> b, i32 num_scales,
                                       ArrayRef<f64> scale_weights, f64 sigma, f64 dynamic_range,
                                       Array<MultiSsimScaleMap2D>* out_maps = nullptr,
                                       Allocator* alloc = nullptr);

[[nodiscard]] Result<f32> multissim_2d_f32(MatRef<f32> a, MatRef<f32> b, i32 num_scales,
                                           ArrayRef<f64> scale_weights, f64 sigma,
                                           f64 dynamic_range,
                                           Array<MultiSsimScaleMap2DF32>* out_maps = nullptr,
                                           Allocator* alloc = nullptr);

[[nodiscard]] Result<f64> multissim_3d(VolRef<f64> a, VolRef<f64> b, i32 num_scales,
                                       ArrayRef<f64> scale_weights, f64 sigma, f64 dynamic_range,
                                       Array<MultiSsimScaleMap3D>* out_maps = nullptr,
                                       Allocator* alloc = nullptr);

[[nodiscard]] Error rgb_to_ntsc_planar(ArrayRef<f64> r, ArrayRef<f64> g, ArrayRef<f64> b,
                                       MutArrayRef<f64> y, MutArrayRef<f64> i,
                                       MutArrayRef<f64> q) noexcept;
[[nodiscard]] Error ntsc_to_rgb_planar(ArrayRef<f64> y, ArrayRef<f64> i, ArrayRef<f64> q,
                                       MutArrayRef<f64> r, MutArrayRef<f64> g,
                                       MutArrayRef<f64> b) noexcept;

[[nodiscard]] Error srgb_to_linear_signed(ArrayRef<f64> in, MutArrayRef<f64> out) noexcept;
[[nodiscard]] Error srgb_to_linear_signed(ArrayRef<f32> in, MutArrayRef<f32> out) noexcept;
[[nodiscard]] Error linear_to_srgb_signed(ArrayRef<f64> in, MutArrayRef<f64> out) noexcept;
[[nodiscard]] Error linear_to_srgb_signed(ArrayRef<f32> in, MutArrayRef<f32> out) noexcept;

[[nodiscard]] Error wavelength_to_rgb_planar(ArrayRef<f64> lambda_nm, f64 gamma,
                                             MutArrayRef<f64> out_r, MutArrayRef<f64> out_g,
                                             MutArrayRef<f64> out_b) noexcept;

/// Angular color difference in degrees between row-major RGB triplets (`rgb1.size() == 3*n1`,
/// `rgb2.size() == 3*n2`, broadcasting when `n1 == 1` or `n2 == 1`).
[[nodiscard]] Error colorangle_rgb(ArrayRef<f64> rgb1_row_major, ArrayRef<f64> rgb2_row_major,
                                   MutArrayRef<f64> out_deg) noexcept;

enum class ColormapKind : u8 {
    Gray = 0,
    Hot,
    Cool,
    Spring,
    Summer,
    Autumn,
    Winter,
    Copper,
    Pink,
    Bone,
    Hsv,
    Flag,
    Prism,
    Lines,
    White,
    Jet,
    Parula,
};

[[nodiscard]] Error generate_colormap(ColormapKind kind, MutMatRef<f64> out_nx3,
                                      Allocator* alloc = nullptr);

template <typename T>
inline void im2col_sliding(const T* ad, T* bd, usize h, usize w, usize m, usize n) noexcept {
    if (h < m || w < n || m == 0u || n == 0u) return;
    const usize out_h = m * n;
    const usize hp = h - m + 1u;
    const usize wp = w - n + 1u;
    usize col = 0u;
    for (usize c0 = 0u; c0 < wp; ++c0) {
        for (usize r0 = 0u; r0 < hp; ++r0) {
            usize off = col * out_h;
            for (usize bc = 0u; bc < n; ++bc) {
                const usize a_col = (c0 + bc) * h;
                for (usize br = 0u; br < m; ++br) {
                    bd[off++] = ad[a_col + r0 + br];
                }
            }
            ++col;
        }
    }
}

template <typename T>
inline void im2col_distinct(const T* ad, T* bd, usize h, usize w, usize m, usize n) noexcept {
    if (h == 0u || w == 0u || m == 0u || n == 0u) return;
    const usize out_h = m * n;
    const usize hb = (h + m - 1u) / m;
    const usize wb = (w + n - 1u) / n;
    usize col = 0u;
    for (usize bj = 0u; bj < wb; ++bj) {
        for (usize bi = 0u; bi < hb; ++bi) {
            usize off = col * out_h;
            for (usize bc = 0u; bc < n; ++bc) {
                const usize cc = bj * n + bc;
                if (cc >= w) {
                    off += m;
                    continue;
                }
                const usize a_col = cc * h;
                for (usize br = 0u; br < m; ++br) {
                    const usize rr = bi * m + br;
                    if (rr < h) bd[off] = ad[a_col + rr];
                    ++off;
                }
            }
            ++col;
        }
    }
}

template <typename T>
inline void col2im_distinct(const T* bd, T* ad, usize mm, usize nn, usize m, usize n) noexcept {
    if (mm == 0u || nn == 0u || m == 0u || n == 0u) return;
    const usize hb = (mm + m - 1u) / m;
    const usize wb = (nn + n - 1u) / n;
    const usize out_h = m * n;
    usize col = 0u;
    for (usize bj = 0u; bj < wb; ++bj) {
        for (usize bi = 0u; bi < hb; ++bi) {
            usize off = col * out_h;
            for (usize bc = 0u; bc < n; ++bc) {
                const usize cc = bj * n + bc;
                if (cc >= nn) {
                    off += m;
                    continue;
                }
                const usize a_col = cc * mm;
                for (usize br = 0u; br < m; ++br) {
                    const usize rr = bi * m + br;
                    if (rr < mm) ad[a_col + rr] = bd[off];
                    ++off;
                }
            }
            ++col;
        }
    }
}

// ============================================================================
// Batch image arithmetic, Bayer CFA rearrange, unit-range scaling & guards
// ============================================================================

void raw_to_planar(ArrayRef<u8> cfa, usize m, usize n, MutArrayRef<u8> out) noexcept;
void raw_to_planar(ArrayRef<u16> cfa, usize m, usize n, MutArrayRef<u16> out) noexcept;
void raw_to_planar(ArrayRef<u32> cfa, usize m, usize n, MutArrayRef<u32> out) noexcept;
void raw_to_planar(ArrayRef<u64> cfa, usize m, usize n, MutArrayRef<u64> out) noexcept;

void planar_to_raw(ArrayRef<u8> planar, usize mp, usize np, MutArrayRef<u8> out) noexcept;
void planar_to_raw(ArrayRef<u16> planar, usize mp, usize np, MutArrayRef<u16> out) noexcept;
void planar_to_raw(ArrayRef<u32> planar, usize mp, usize np, MutArrayRef<u32> out) noexcept;
void planar_to_raw(ArrayRef<u64> planar, usize mp, usize np, MutArrayRef<u64> out) noexcept;

enum class ArithOp : u8 {
    Add = 0,
    Subtract,
    Multiply,
    Divide,
    AbsDiff,
};

void imarith_binary(ArithOp op, ArrayRef<f64> x, ArrayRef<f64> y, MutArrayRef<f64> out) noexcept;
void imarith_complement(ArrayRef<f64> x, f64 cmax, MutArrayRef<f64> out) noexcept;
void saturate_logical_u8(ArrayRef<f64> in, MutArrayRef<u8> out) noexcept;
void lincomb_accumulate(ArrayRef<f64> img, f64 coef, MutArrayRef<f64> acc) noexcept;
void add_scalar(MutArrayRef<f64> arr, f64 bias) noexcept;

void imapplymatrix_real(MatRef<f64> m, ArrayRef<f64> x_planar, usize plane,
                        MutArrayRef<f64> out_planar) noexcept;
void imapplymatrix_complex(MatRef<c64> m, ArrayRef<c64> x_planar, usize plane,
                           MutArrayRef<c64> out_planar) noexcept;
void imapplymatrix_add_bias(MutArrayRef<f64> out_planar, usize mrows, usize plane,
                            ArrayRef<f64> bias) noexcept;
void imapplymatrix_add_bias_complex(MutArrayRef<c64> out_planar, usize mrows, usize plane,
                                    ArrayRef<c64> bias) noexcept;

void to_unit_f32(ArrayRef<f64> in, f64 scale, f64 offset, bool clamp_01,
                 MutArrayRef<f32> out) noexcept;
void clamp01(ArrayRef<f32> in, MutArrayRef<f32> out) noexcept;
void clamp01_to_f64(ArrayRef<f32> in, MutArrayRef<f64> out) noexcept;
void scale_clamp_f64(ArrayRef<f64> in, f64 scale, f64 bias, f64 lo, f64 hi,
                     MutArrayRef<f64> out) noexcept;
void scale_clamp_f32_to_f64(ArrayRef<f32> in, f64 scale, f64 bias, f64 lo, f64 hi,
                            MutArrayRef<f64> out) noexcept;

[[nodiscard]] bool validate_positive_integers(ArrayRef<f64> v) noexcept;
[[nodiscard]] i32 validate_scale_weights(ArrayRef<f64> sw, i32 num_scales) noexcept;
[[nodiscard]] bool multissim_dims_ok(usize h, usize w, usize d, i32 num_scales,
                                     bool is_3d) noexcept;
[[nodiscard]] i32 validate_ftrans2_inputs(ArrayRef<f64> b, ArrayRef<f64> t) noexcept;

[[nodiscard]] usize count_nonzero_u8(ArrayRef<u8> mask) noexcept;
void transpose_row_to_col_u8(ArrayRef<u8> src_rowmajor, usize H, usize W,
                             MutArrayRef<u8> dst_colmajor) noexcept;
void cc_append_linear_indices_1based(ArrayRef<f64> idx1, i32 H,
                                     Array<i32>& pixel_rows,
                                     Array<i32>& pixel_cols,
                                     Array<usize>& comp_offsets);
[[nodiscard]] usize filter_component_mask(ArrayRef<f64> vals, f64 p_min, f64 p_max,
                                          usize keep_n, bool keep_largest,
                                          MutArrayRef<u8> keep_out,
                                          Allocator* alloc = nullptr);
void paint_kept_components(ArrayRef<i32> pixel_rows, ArrayRef<i32> pixel_cols,
                           ArrayRef<usize> comp_offsets, ArrayRef<u8> keep,
                           i32 H, MutArrayRef<u8> bw_out) noexcept;
void gradient3_mag_az_elev(ArrayRef<f64> gx, ArrayRef<f64> gy, ArrayRef<f64> gz,
                           MutArrayRef<f64> mag, MutArrayRef<f64> az_deg,
                           MutArrayRef<f64> elev_deg) noexcept;
void gradient2_mag_dir(ArrayRef<f64> gx, ArrayRef<f64> gy,
                       MutArrayRef<f64> mag, MutArrayRef<f64> dir_deg) noexcept;
void unpack_boundary_points_1based(ArrayRef<BoundaryPoint> pts, bool col_first,
                                   MutArrayRef<f64> out_k_by_2) noexcept;
void pack_boundary_points_1based(ArrayRef<f64> peaks_p_by_2, usize n_peaks,
                                 MutArrayRef<BoundaryPoint> out) noexcept;
[[nodiscard]] bool build_or_validate_hough_theta(ArrayRef<f64> theta_in,
                                                 Array<f64>& theta_out);
void unpack_circles_1based(ArrayRef<CircleDetection> circles,
                           MutArrayRef<f64> centers_k_by_2,
                           MutArrayRef<f64> radii,
                           MutArrayRef<f64> metric) noexcept;

void crop_4d(ArrayRef<u8> src, usize H, usize W, usize D, usize T_dim,
             usize y0, usize x0, usize z0, usize outH, usize outW, usize outD,
             MutArrayRef<u8> dst) noexcept;
void crop_4d(ArrayRef<u16> src, usize H, usize W, usize D, usize T_dim,
             usize y0, usize x0, usize z0, usize outH, usize outW, usize outD,
             MutArrayRef<u16> dst) noexcept;
void crop_4d(ArrayRef<u32> src, usize H, usize W, usize D, usize T_dim,
             usize y0, usize x0, usize z0, usize outH, usize outW, usize outD,
             MutArrayRef<u32> dst) noexcept;
void crop_4d(ArrayRef<u64> src, usize H, usize W, usize D, usize T_dim,
             usize y0, usize x0, usize z0, usize outH, usize outW, usize outD,
             MutArrayRef<u64> dst) noexcept;
void crop_4d(ArrayRef<c64> src, usize H, usize W, usize D, usize T_dim,
             usize y0, usize x0, usize z0, usize outH, usize outW, usize outD,
             MutArrayRef<c64> dst) noexcept;

void axes2pix_real(f64 n, f64 e0, f64 e1, ArrayRef<f64> coords,
                   MutArrayRef<f64> out) noexcept;
void axes2pix_complex(f64 n, c64 e0, c64 e1, ArrayRef<c64> coords,
                      MutArrayRef<c64> out) noexcept;
[[nodiscard]] bool all_non_nan(ArrayRef<f64> data) noexcept;
void round_to_i32(ArrayRef<f64> src, MutArrayRef<i32> dst) noexcept;
[[nodiscard]] usize label2idx_csr(ArrayRef<f64> L, Array<f64>& indices_1based,
                                  Array<usize>& offsets,
                                  Allocator* alloc = nullptr);
[[nodiscard]] i32 parse_seed_indices_1based(ArrayRef<f64> seeds, usize max_n,
                                            Array<usize>& out);
void imoverlay_u8(ArrayRef<f64> img, usize H, usize W, bool is_rgb,
                  f64 scale, f64 offset, ArrayRef<u8> bw, ArrayRef<f64> color3,
                  MutArrayRef<u8> out_rgb) noexcept;
void gather_rows_2col(ArrayRef<f64> mat_n_by_2, usize n_rows,
                      ArrayRef<i32> keep_indices,
                      MutArrayRef<f64> out_m_by_2) noexcept;

void u8_to_unit_f32(ArrayRef<u8> src, MutArrayRef<f32> dst) noexcept;
void u16_to_unit_f32(ArrayRef<u16> src, MutArrayRef<f32> dst) noexcept;
void i16_to_unit_f32(ArrayRef<i16> src, MutArrayRef<f32> dst) noexcept;
void unit_f64_to_u8(ArrayRef<f64> src, MutArrayRef<u8> dst) noexcept;
void unit_f64_to_u16(ArrayRef<f64> src, MutArrayRef<u16> dst) noexcept;
void unit_f64_to_i16(ArrayRef<f64> src, MutArrayRef<i16> dst) noexcept;

void u8_to_u16_bitrep(ArrayRef<u8> src, MutArrayRef<u16> dst) noexcept;
void u8_to_i16_bitrep(ArrayRef<u8> src, MutArrayRef<i16> dst) noexcept;
void u16_to_u8_div257(ArrayRef<u16> src, MutArrayRef<u8> dst) noexcept;
void u16_to_i16_bias(ArrayRef<u16> src, MutArrayRef<i16> dst) noexcept;
void i16_to_u16_bias(ArrayRef<i16> src, MutArrayRef<u16> dst) noexcept;
void i16_to_u8_div257(ArrayRef<i16> src, MutArrayRef<u8> dst) noexcept;

void mat2gray_f64(ArrayRef<f64> src, f64 lo, f64 hi, MutArrayRef<f64> dst) noexcept;
[[nodiscard]] bool is_unit_range_nonempty_f64(ArrayRef<f64> v) noexcept;
[[nodiscard]] bool is_positive_integers_nonempty_f64(ArrayRef<f64> v) noexcept;
[[nodiscard]] bool all_zero_or_one_f64(ArrayRef<f64> v) noexcept;
void nonzero_nonnan_to_u8(ArrayRef<f64> src, MutArrayRef<u8> dst) noexcept;

void fill_gray_colormap(MutArrayRef<f64> map_n_by_3, usize n) noexcept;
[[nodiscard]] bool gray2ind_quantize_u8(ArrayRef<f64> src, bool check_unit,
                                        f64 low, f64 scale, i32 n,
                                        MutArrayRef<u8> dst) noexcept;
[[nodiscard]] bool gray2ind_quantize_u16(ArrayRef<f64> src, bool check_unit,
                                         f64 low, f64 scale, i32 n,
                                         MutArrayRef<u16> dst) noexcept;
void colormap_to_gray(ArrayRef<f64> map_m_by_3, usize m, MutArrayRef<f64> gray_m) noexcept;
void ind2gray_float(ArrayRef<f64> idx1, ArrayRef<f64> gray_m, MutArrayRef<f64> dst) noexcept;
void ind2gray_u8(ArrayRef<u8> idx0, ArrayRef<f64> gray_m, MutArrayRef<u8> dst) noexcept;
void ind2gray_u16(ArrayRef<u16> idx0, ArrayRef<f64> gray_m, MutArrayRef<u16> dst) noexcept;
void ind2rgb_planar(ArrayRef<f64> idx, bool is_float_1based,
                    ArrayRef<f64> map_m_by_3, usize m,
                    MutArrayRef<f64> out_planar_3n) noexcept;
void intlut_apply(ArrayRef<f64> a_vals, i64 shift, ArrayRef<f64> lut_vals,
                  MutArrayRef<f64> out_vals) noexcept;

void imhist_unit(ArrayRef<f64> unit, i32 n, f64 lo, f64 hi,
                 MutArrayRef<f64> counts_out, MutArrayRef<f64> bins_out) noexcept;
void threshold_ge_u8(ArrayRef<f64> src, f64 thresh, MutArrayRef<u8> dst) noexcept;
void clamp_round_to_char(ArrayRef<f64> src, f64 lo, f64 hi, MutArrayRef<char> dst) noexcept;
void binarize_scalar_gt(ArrayRef<f64> u, f64 thresh, MutArrayRef<u8> out) noexcept;
void binarize_array_gt(ArrayRef<f64> u, ArrayRef<f64> thresh, MutArrayRef<u8> out) noexcept;
void imquantize_levels(ArrayRef<f64> u, ArrayRef<f64> sorted_levels, MutArrayRef<f64> out) noexcept;
void grayslice_uniform_thresholds(i32 n, bool is_float, f64 scale, f64 bias,
                                  Array<f64>& thresh_out);
void clamp_thresholds_to_image_minmax(ArrayRef<f64> img, MutArrayRef<f64> sorted_thresh) noexcept;
void grayslice_quantize_u8(ArrayRef<f64> img, ArrayRef<f64> sorted_thresh,
                           MutArrayRef<u8> out) noexcept;
void grayslice_quantize_f64(ArrayRef<f64> img, ArrayRef<f64> sorted_thresh,
                            MutArrayRef<f64> out) noexcept;

[[nodiscard]] bool is_nearly_real_c64(ArrayRef<c64> data, f64 rel_tol = 1e-12) noexcept;
[[nodiscard]] bool bestblk_compute(ArrayRef<f64> ims, i64 k_max, MutArrayRef<f64> out) noexcept;
[[nodiscard]] usize ceil_pow2(usize n) noexcept;
void mul_c64(ArrayRef<c64> a, ArrayRef<c64> b, MutArrayRef<c64> out) noexcept;
void deconvwnr_pages(VolRef<f64> img, MatRef<f64> psf, ArrayRef<f64> su,
                     ArrayRef<f64> sx, MutVolRef<f64> out,
                     Allocator* alloc = nullptr);
[[nodiscard]] bool all_zero_f64(ArrayRef<f64> data) noexcept;

void interleaved_to_planar_bytes(ArrayRef<u8> src, usize H, usize W, usize C,
                                 usize elem_bytes, MutArrayRef<u8> dst) noexcept;
void planar_to_interleaved_bytes(ArrayRef<u8> src, usize H, usize W, usize C,
                                 usize elem_bytes, MutArrayRef<u8> dst) noexcept;
void ga_interleaved_to_rgba_planar_u8(ArrayRef<u8> src, usize H, usize W,
                                      MutArrayRef<u8> dst) noexcept;
void ga_interleaved_to_rgba_planar_u16(ArrayRef<u16> src, usize H, usize W,
                                       MutArrayRef<u16> dst) noexcept;
void palette_interleaved_to_colmajor(ArrayRef<u16> pal_rgb, usize K, f64 scale,
                                     MutArrayRef<f64> out_k_by_3) noexcept;
void colmajor_palette_to_interleaved_u16(ArrayRef<f64> cmap_colmajor, usize K, f64 scale,
                                         MutArrayRef<u16> out_pal_rgb) noexcept;
void planar_f64_to_interleaved_u8_clamp(ArrayRef<f64> src_planar, usize H, usize W, usize C,
                                        MutArrayRef<u8> dst_interleaved) noexcept;

// ============================================================================
// Batch 4 helpers (DICOM byte/pixel layout, regionprops/cc, morphology)
// ============================================================================

void dicom_decode_u16(ByteRef bytes, bool big_endian, MutArrayRef<u16> dst) noexcept;
void dicom_decode_i16(ByteRef bytes, bool big_endian, MutArrayRef<i16> dst) noexcept;
void dicom_decode_u32(ByteRef bytes, bool big_endian, MutArrayRef<u32> dst) noexcept;
void dicom_decode_i32(ByteRef bytes, bool big_endian, MutArrayRef<i32> dst) noexcept;
void dicom_decode_u64(ByteRef bytes, bool big_endian, MutArrayRef<u64> dst) noexcept;
void dicom_decode_i64(ByteRef bytes, bool big_endian, MutArrayRef<i64> dst) noexcept;
void dicom_decode_f32(ByteRef bytes, bool big_endian, MutArrayRef<f32> dst) noexcept;
void dicom_decode_f64(ByteRef bytes, bool big_endian, MutArrayRef<f64> dst) noexcept;

[[nodiscard]] String dicom_format_private_tag(u16 group, u16 element, Allocator* alloc = nullptr);
[[nodiscard]] bool dicom_parse_private_tag(StringRef name, u16& group, u16& element) noexcept;
[[nodiscard]] u16 dicom_palette_bits_per_entry(ByteRef desc_bytes, bool big_endian) noexcept;
void dicom_decode_palette_lut(ByteRef r_bytes, bool r_be, ByteRef g_bytes, bool g_be,
                              ByteRef b_bytes, bool b_be, usize n, f64 scale,
                              MutArrayRef<f64> out_n_by_3) noexcept;

void dicom_interleaved_rm_to_planar_cm(ByteRef src, usize rows, usize cols, usize spp,
                                       usize frames, MutArrayRef<u8> dst) noexcept;
void dicom_interleaved_rm_to_planar_cm(ByteRef src, usize rows, usize cols, usize spp,
                                       usize frames, MutArrayRef<i8> dst) noexcept;
void dicom_interleaved_rm_to_planar_cm(ByteRef src, usize rows, usize cols, usize spp,
                                       usize frames, MutArrayRef<u16> dst) noexcept;
void dicom_interleaved_rm_to_planar_cm(ByteRef src, usize rows, usize cols, usize spp,
                                       usize frames, MutArrayRef<i16> dst) noexcept;
void dicom_interleaved_rm_to_planar_cm(ByteRef src, usize rows, usize cols, usize spp,
                                       usize frames, MutArrayRef<u32> dst) noexcept;
void dicom_interleaved_rm_to_planar_cm(ByteRef src, usize rows, usize cols, usize spp,
                                       usize frames, MutArrayRef<i32> dst) noexcept;

void dicom_planar_cm_logical_to_interleaved_rm(ArrayRef<u8> src_logical, usize rows, usize cols,
                                               usize spp, usize frames,
                                               MutArrayRef<u8> dst_bytes) noexcept;
void dicom_planar_cm_to_interleaved_rm(ArrayRef<u8> src, usize rows, usize cols, usize spp,
                                       usize frames, MutArrayRef<u8> dst_bytes) noexcept;
void dicom_planar_cm_to_interleaved_rm(ArrayRef<i8> src, usize rows, usize cols, usize spp,
                                       usize frames, MutArrayRef<u8> dst_bytes) noexcept;
void dicom_planar_cm_to_interleaved_rm(ArrayRef<u16> src, usize rows, usize cols, usize spp,
                                       usize frames, MutArrayRef<u8> dst_bytes) noexcept;
void dicom_planar_cm_to_interleaved_rm(ArrayRef<i16> src, usize rows, usize cols, usize spp,
                                       usize frames, MutArrayRef<u8> dst_bytes) noexcept;
void dicom_planar_cm_to_interleaved_rm(ArrayRef<u32> src, usize rows, usize cols, usize spp,
                                       usize frames, MutArrayRef<u8> dst_bytes) noexcept;
void dicom_planar_cm_to_interleaved_rm(ArrayRef<i32> src, usize rows, usize cols, usize spp,
                                       usize frames, MutArrayRef<u8> dst_bytes) noexcept;
void dicom_planar_cm_unit_f64_to_interleaved_rm_u16(ArrayRef<f64> src_unit, usize rows, usize cols,
                                                    usize spp, usize frames,
                                                    MutArrayRef<u8> dst_bytes) noexcept;

[[nodiscard]] bool has_label_gt_one(ArrayRef<f64> vals) noexcept;
[[nodiscard]] i32 extract_rounded_labels(ArrayRef<f64> src, MutArrayRef<i32> dst) noexcept;
void bw_runs_count_per_label(ArrayRef<BwColumnRun> runs, MutArrayRef<usize> counts) noexcept;
void bw_runs_scatter_linear_1based(ArrayRef<BwColumnRun> runs, usize H,
                                   MutArrayRef<f64*> cursors) noexcept;
void scatter_cc_label_1based(ArrayRef<f64> idx1, usize label, MutArrayRef<u8> out) noexcept;
void scatter_cc_label_1based(ArrayRef<f64> idx1, usize label, MutArrayRef<u16> out) noexcept;
void scatter_cc_label_1based(ArrayRef<f64> idx1, usize label, MutArrayRef<u32> out) noexcept;
void scatter_cc_label_1based(ArrayRef<f64> idx1, usize label, MutArrayRef<f64> out) noexcept;
[[nodiscard]] i32 parse_cc2bw_keep_mask(ArrayRef<f64> vals, bool is_logical, usize K,
                                          MutArrayRef<u8> keep_out) noexcept;
[[nodiscard]] bool is_known_regionprop_name(StringRef name) noexcept;

struct RegionIntensityStats {
    f64 sum_i = 0.0;
    f64 sum_ix = 0.0;
    f64 sum_iy = 0.0;
    f64 max_i = 0.0;
    f64 min_i = 0.0;
};

void regionprops_accumulate_from_runs(ArrayRef<BwColumnRun> runs, usize H,
                                      MutArrayRef<f64*> pix_idx_cur,
                                      MutArrayRef<f64*> pix_col_cur,
                                      MutArrayRef<f64*> pix_row_cur,
                                      ArrayRef<f64> intensity, bool want_wcent,
                                      MutArrayRef<RegionIntensityStats> stats_out,
                                      MutArrayRef<f64*> pix_val_cur) noexcept;
void regionprops_accumulate_from_labels(ArrayRef<i32> labels, usize H, usize W, usize K,
                                        MutArrayRef<f64*> pix_idx_cur,
                                        MutArrayRef<f64*> pix_col_cur,
                                        MutArrayRef<f64*> pix_row_cur,
                                        ArrayRef<f64> intensity, bool want_wcent,
                                        MutArrayRef<RegionIntensityStats> stats_out,
                                        MutArrayRef<f64*> pix_val_cur) noexcept;

void roicolor_range(ArrayRef<f64> a, f64 lo, f64 hi, MutArrayRef<u8> out) noexcept;
void roicolor_values(ArrayRef<f64> a, ArrayRef<f64> vals, MutArrayRef<u8> out) noexcept;
void coords_1based_to_0based_i32(ArrayRef<f64> src_1based, MutArrayRef<i32> dst_0based) noexcept;
void nonzero_indices_1based(ArrayRef<u8> mask, Array<f64>& out_idx1);

void mask_zero_where_false(MutArrayRef<f64> data, ArrayRef<u8> mask) noexcept;
void logical_not_u8(ArrayRef<u8> src, MutArrayRef<u8> dst) noexcept;
void logical_and_u8(ArrayRef<u8> a, ArrayRef<u8> b, MutArrayRef<u8> dst) noexcept;
void logical_and_not_u8(ArrayRef<u8> a, ArrayRef<u8> b, MutArrayRef<u8> dst) noexcept;
void mmgradm_diff_f64(ArrayRef<f64> dil, ArrayRef<f64> ero, MutArrayRef<f64> dst) noexcept;
[[nodiscard]] i32 validate_applylut_length(usize lut_len, usize& n_out) noexcept;
void makelut_fill_neighborhood(usize k, i32 nq, MutArrayRef<u8> nhood_out) noexcept;

// ============================================================================
// Batch 5 helpers (color/lab/colormap/imfuse/tonemap/labeloverlay, complex/imnoise/filter)
// ============================================================================

void transpose_nx3_cm_to_rm_f64(ArrayRef<f64> src_cm, usize n_rows, MutArrayRef<f64> dst_rm) noexcept;
void lab_u8_to_f64_planar(ArrayRef<u8> src_3n, usize npix, MutArrayRef<f64> dst_3n) noexcept;
void lab_u16_to_f64_planar(ArrayRef<u16> src_3n, usize npix, MutArrayRef<f64> dst_3n) noexcept;
void lab_f64_to_u8_planar(ArrayRef<f64> src_3n, usize npix, MutArrayRef<u8> dst_3n) noexcept;
void lab_u16_to_u8(ArrayRef<u16> src, MutArrayRef<u8> dst) noexcept;
void lab_f64_to_u16_planar(ArrayRef<f64> src_3n, usize npix, MutArrayRef<u16> dst_3n) noexcept;
void lab_u8_to_u16(ArrayRef<u8> src, MutArrayRef<u16> dst) noexcept;
void colorgradient_interp(ArrayRef<f64> colors_k_by_3, usize K, ArrayRef<f64> weights,
                          i32 n, MutArrayRef<f64> out_n_by_3, Allocator* alloc = nullptr);
void xyz_u16_to_f64(ArrayRef<u16> src, MutArrayRef<f64> dst) noexcept;
void xyz_f64_to_u16(ArrayRef<f64> src, MutArrayRef<u16> dst) noexcept;
[[nodiscard]] i32 contrast_gray_colormap(ArrayRef<f64> x, i32 m, Array<f64>& out_n_by_3,
                                         usize& out_rows, Allocator* alloc = nullptr);
void brighten_pow(ArrayRef<f64> map, f64 gamma, MutArrayRef<f64> out) noexcept;
void delta_e_cie76_planar(ArrayRef<f64> lab1_3n, ArrayRef<f64> lab2_3n, usize plane,
                          MutArrayRef<f64> out_n) noexcept;
void cmap2gray_nx3(ArrayRef<f64> cmap_n_by_3, usize N, MutArrayRef<f64> out_n_by_3) noexcept;
[[nodiscard]] i32 label2rgb_planar_u8(ArrayRef<f64> L, usize plane, ArrayRef<f64> cmap_n_by_3,
                                      usize N, ArrayRef<f64> bg3, MutArrayRef<u8> out_3n) noexcept;

void cmunique_prep_indices_0based(ArrayRef<f64> x_vals, bool is_zero_based_int,
                                  MutArrayRef<usize> idx_0based) noexcept;
[[nodiscard]] usize max_plus_one_usize(ArrayRef<usize> idx_0based) noexcept;
void replicate_gray_to_3planes(ArrayRef<f64> gray_n, MutArrayRef<f64> out_3n) noexcept;

void pad_zeros_3d(ArrayRef<u8> src, usize H, usize W, usize C, usize outH, usize outW,
                  MutArrayRef<u8> dst) noexcept;
void pad_zeros_3d(ArrayRef<u16> src, usize H, usize W, usize C, usize outH, usize outW,
                  MutArrayRef<u16> dst) noexcept;
void pad_zeros_3d(ArrayRef<u32> src, usize H, usize W, usize C, usize outH, usize outW,
                  MutArrayRef<u32> dst) noexcept;
void pad_zeros_3d(ArrayRef<u64> src, usize H, usize W, usize C, usize outH, usize outW,
                  MutArrayRef<u64> dst) noexcept;
void pad_zeros_3d(ArrayRef<c64> src, usize H, usize W, usize C, usize outH, usize outW,
                  MutArrayRef<c64> dst) noexcept;

void scale_f64_to_unit_f32(ArrayRef<f64> src, MutArrayRef<f32> dst) noexcept;
void scale_two_f64_to_unit_f32(ArrayRef<f64> a, ArrayRef<f64> b, MutArrayRef<f32> out_a,
                               MutArrayRef<f32> out_b) noexcept;
void replicate_plane_3x_u8(ArrayRef<u8> gray_hw, MutArrayRef<u8> rgb_3hw) noexcept;
[[nodiscard]] bool parse_imfuse_channels(ArrayRef<f64> ch_in, MutArrayRef<i32> ch_out3) noexcept;
void imfuse_falsecolor_u8(ArrayRef<u8> a_hw, ArrayRef<u8> b_hw, ArrayRef<i32> ch3,
                          MutArrayRef<u8> out_3hw) noexcept;
void imfuse_blend_u8(ArrayRef<u8> a, ArrayRef<u8> b, MutArrayRef<u8> out) noexcept;
void abs_diff_f64_to_f32(ArrayRef<f64> a, ArrayRef<f64> b, MutArrayRef<f32> out) noexcept;
void fill_checkerboard_16x16_u8(MutArrayRef<u8> out_256) noexcept;
void imfuse_select_mask_u8(ArrayRef<u8> a, ArrayRef<u8> b, ArrayRef<u8> mask_hw, usize plane,
                           usize C, MutArrayRef<u8> out) noexcept;
void imfuse_montage_u8(ArrayRef<u8> a, usize Wa, ArrayRef<u8> b, usize Wb, usize H, usize C,
                       MutArrayRef<u8> out) noexcept;

[[nodiscard]] i32 tonemap_log_normalize(ArrayRef<f64> hdr, MutArrayRef<f64> out) noexcept;
void scale_inplace_f64(MutArrayRef<f64> arr, f64 factor) noexcept;
void tonemap_recombine_lab(ArrayRef<f64> l_adj_01, f64 saturation, usize plane,
                           MutArrayRef<f64> lab_3n) noexcept;
void permute_cmap_by_uniforms(ArrayRef<f64> cmap_n_by_3, usize N, ArrayRef<f64> uniforms_n,
                              MutArrayRef<f64> out_n_by_3, Allocator* alloc = nullptr);
[[nodiscard]] bool extract_nonneg_int_labels(ArrayRef<f64> src, MutArrayRef<i32> dst,
                                             i32& max_label_out) noexcept;
[[nodiscard]] i32 parse_labeloverlay_included(ArrayRef<f64> inc_in, bool is_empty, i32 max_label,
                                              Array<i32>& included_out);
void labeloverlay_blend_u8(ArrayRef<f64> a_unit, usize plane, bool a_is_rgb,
                           ArrayRef<i32> labels, ArrayRef<f64> cmap_n_by_3, usize n_cmap,
                           ArrayRef<i32> included, f64 alpha_val, MutArrayRef<u8> out_rgb_3n,
                           Allocator* alloc = nullptr);

void complex_extract_real(ArrayRef<c64> src, MutArrayRef<f64> dst) noexcept;
void complex_extract_imag(ArrayRef<c64> src, MutArrayRef<f64> dst) noexcept;
void complex_combine_conv(ArrayRef<f64> rr, ArrayRef<f64> ri, ArrayRef<f64> ir, ArrayRef<f64> ii,
                          MutArrayRef<c64> out) noexcept;
void complex_replace_real(ArrayRef<f64> new_re, ArrayRef<c64> orig, MutArrayRef<c64> out) noexcept;
void imnoise_gaussian_unit(ArrayRef<f64> unit_in, f64 mean, ArrayRef<f64> normal_noise,
                           MutArrayRef<f64> unit_out) noexcept;
void imnoise_salt_pepper_unit(ArrayRef<f64> unit_in, f64 density, ArrayRef<f64> uniforms,
                              MutArrayRef<f64> unit_out) noexcept;
void imnoise_salt_pepper_c64(ArrayRef<c64> in, f64 density, ArrayRef<f64> uniforms,
                             MutArrayRef<c64> out) noexcept;
void imnoise_speckle_unit(ArrayRef<f64> unit_in, ArrayRef<f64> normal_noise,
                          MutArrayRef<f64> unit_out) noexcept;
void imnoise_localvar_unit(ArrayRef<f64> unit_in, ArrayRef<f64> local_var,
                           ArrayRef<f64> std_normal, MutArrayRef<f64> unit_out) noexcept;
void imnoise_localvar_interp_unit(ArrayRef<f64> unit_in, ArrayRef<f64> map_intensity,
                                  ArrayRef<f64> map_var, ArrayRef<f64> std_normal,
                                  MutArrayRef<f64> unit_out) noexcept;
struct RadonOutputInfo {
    usize num_bins = 0;
    i32 r_first = 0;
};
[[nodiscard]] RadonOutputInfo radon_output_info(usize rows, usize cols,
                                                usize requested_n = 0u) noexcept;
[[nodiscard]] Error radon_2d(MatRef<f64> img, ArrayRef<f64> theta_deg, usize requested_n,
                             MutMatRef<f64> out_r, MutArrayRef<f64> out_xp) noexcept;
void gaussian_filter_pages(VolRef<f64> src, f64 sigma, i32 ksize, bool zero_pad,
                           MutVolRef<f64> dst, Allocator* alloc = nullptr);
void select_by_mask_c64(ArrayRef<c64> base, ArrayRef<c64> masked, ArrayRef<u8> mask,
                        MutArrayRef<c64> out) noexcept;
void select_by_mask_f64(ArrayRef<f64> base, ArrayRef<f64> masked, ArrayRef<u8> mask,
                        MutArrayRef<f64> out) noexcept;
[[nodiscard]] bool all_positive_finite_f64(ArrayRef<f64> vals) noexcept;

// ============================================================================
// Batch 5 Helpers (3D rotation, chamfer/indexed distance transform, seg/filter)
// ============================================================================

enum class ChamferMetric : u8 {
    Cityblock = 0,
    Chessboard,
    QuasiEuclidean,
};

enum class DistanceMetric : u8 {
    Euclidean = 0,
    Cityblock,
    Chessboard,
    QuasiEuclidean,
};

[[nodiscard]] ImageDims3D imrotate3_output_dims(usize in_h, usize in_w, usize in_d, f64 angle_deg,
                                              f64 ux, f64 uy, f64 uz, bool crop) noexcept;

[[nodiscard]] Error imrotate3_resample(VolRef<f64> in, f64 angle_deg, f64 ux, f64 uy, f64 uz,
                                       RotateInterp interp, f64 fill_value,
                                       MutVolRef<f64> out) noexcept;

[[nodiscard]] Error bwdist_chamfer_2d(MatRef<u8> bw, ChamferMetric metric,
                                      MutMatRef<f64> out_dist) noexcept;

[[nodiscard]] Error bwdist_idx_2d(MatRef<u8> bw, DistanceMetric metric, MutMatRef<u32> out_idx,
                                  Allocator* alloc = nullptr);

[[nodiscard]] f64 masked_mean_f64(ArrayRef<f64> vals, ArrayRef<u8> mask) noexcept;

[[nodiscard]] Error indexed_mean_3d_1based(VolRef<f64> src, ArrayRef<i32> labels_1based,
                                           usize num_labels, MutMatRef<f64> out_means,
                                           Allocator* alloc = nullptr);

[[nodiscard]] Error coords_2d_to_linear_1based(ArrayRef<i32> rows_1based,
                                               ArrayRef<i32> cols_1based, usize height,
                                               MutArrayRef<i32> out_linear_1based) noexcept;

[[nodiscard]] bool coords_2d_to_linear_1based_checked(ArrayRef<f64> cols_1based,
                                                      ArrayRef<f64> rows_1based,
                                                      usize height, usize width,
                                                      MutArrayRef<f64> out_linear_1based) noexcept;

[[nodiscard]] bool coords_3d_mean_1based_checked(VolRef<f64> src, ArrayRef<f64> cols_1based,
                                                 ArrayRef<f64> rows_1based,
                                                 ArrayRef<f64> pages_1based_opt,
                                                 f64& out_mean) noexcept;

[[nodiscard]] Error pad_2d_offset_f64(MatRef<f64> src, usize row_off, usize col_off, f64 fill_value,
                                      MutMatRef<f64> dst) noexcept;

[[nodiscard]] Error extract_2d_window_f64(MatRef<f64> src, usize top_row, usize left_col,
                                          MutMatRef<f64> dst) noexcept;

void indexed_u8_to_float(ArrayRef<u8> in, MutArrayRef<f64> out) noexcept;
void indexed_u16_to_float(ArrayRef<u16> in, MutArrayRef<f64> out) noexcept;
[[nodiscard]] Error indexed_float_to_u8(ArrayRef<f64> in, MutArrayRef<u8> out) noexcept;
[[nodiscard]] Error indexed_float_to_u16(ArrayRef<f64> in, MutArrayRef<u16> out) noexcept;
[[nodiscard]] Error indexed_u16_to_u8(ArrayRef<u16> in, MutArrayRef<u8> out) noexcept;
void indexed_u8_to_u16(ArrayRef<u8> in, MutArrayRef<u16> out) noexcept;

[[nodiscard]] Error crop_or_pad_2d_f64(MatRef<f64> src, MutMatRef<f64> dst) noexcept;
void count_labels_1based(ArrayRef<i32> labels, usize num_labels, MutArrayRef<usize> counts) noexcept;
void scatter_labels_linear_1based(ArrayRef<i32> labels, usize num_labels,
                                  MutArrayRef<f64*> out_ptrs) noexcept;
[[nodiscard]] bool is_constant_f64(ArrayRef<f64> data) noexcept;

} // namespace stem::image
