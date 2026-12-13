#include "stem/image.h"

#include "keel/format.h"
#include "keel/math.h"
#include "keel/ref.h"

namespace {

using namespace keel;
namespace img = stem::image;
namespace im = stem::image;

i32 g_failures = 0;

void check_true(bool cond, const char* expr, i32 line) {
    if (!cond) {
        keel::eprintln("FAIL line %d: %s", line, expr);
        ++g_failures;
    }
}

void check_near(f64 actual, f64 expected, f64 tol, const char* expr, i32 line) {
    if (!(keel::abs(actual - expected) <= tol)) {
        keel::eprintln("FAIL line %d: %s (actual=%.15g, expected=%.15g, tol=%.15g)", line, expr,
                       actual, expected, tol);
        ++g_failures;
    }
}

#define CHECK(cond) check_true((cond), #cond, __LINE__)
#define CHECK_NEAR(a, e, t) check_near((a), (e), (t), #a " ~= " #e, __LINE__)

template <typename T>
MatRef<T> mref(ArrayRef<T> a, usize h, usize w) noexcept {
    return MatRef<T>(a, h, w);
}
template <typename T, usize N>
MatRef<T> mref(const T (&a)[N], usize h, usize w) noexcept {
    return MatRef<T>(ArrayRef<T>(a, N), h, w);
}
template <typename T>
MatRef<T> mref(const Array<T>& a, usize h, usize w) noexcept {
    return MatRef<T>(a.as_ref(), h, w);
}
template <typename T>
MutMatRef<T> mmref(MutArrayRef<T> a, usize h, usize w) noexcept {
    return MutMatRef<T>(a, h, w);
}
template <typename T, usize N>
MutMatRef<T> mmref(T (&a)[N], usize h, usize w) noexcept {
    return MutMatRef<T>(MutArrayRef<T>(a, N), h, w);
}
template <typename T>
MutMatRef<T> mmref(Array<T>& a, usize h, usize w) noexcept {
    return MutMatRef<T>(a.as_mut_ref(), h, w);
}
template <typename T>
VolRef<T> vref(ArrayRef<T> a, usize h, usize w, usize d) noexcept {
    return VolRef<T>(a, h, w, d);
}
template <typename T, usize N>
VolRef<T> vref(const T (&a)[N], usize h, usize w, usize d) noexcept {
    return VolRef<T>(ArrayRef<T>(a, N), h, w, d);
}
template <typename T>
VolRef<T> vref(const Array<T>& a, usize h, usize w, usize d) noexcept {
    return VolRef<T>(a.as_ref(), h, w, d);
}
template <typename T>
MutVolRef<T> mvref(MutArrayRef<T> a, usize h, usize w, usize d) noexcept {
    return MutVolRef<T>(a, h, w, d);
}
template <typename T, usize N>
MutVolRef<T> mvref(T (&a)[N], usize h, usize w, usize d) noexcept {
    return MutVolRef<T>(MutArrayRef<T>(a, N), h, w, d);
}
template <typename T>
MutVolRef<T> mvref(Array<T>& a, usize h, usize w, usize d) noexcept {
    return MutVolRef<T>(a.as_mut_ref(), h, w, d);
}

void test_raster_bridge() {
    // Mock types matching keel::imagefile::ImageView / MutImageView / Image 1-for-1
    enum class MockSampleType : u8 {
        U8 = 0,
        U16 = 1,
        U32 = 2,
        I8 = 3,
        I16 = 4,
        I32 = 5,
        F32 = 6,
        F64 = 7,
    };
    struct MockImageView {
        u32 width = 0;
        u32 height = 0;
        u16 channels = 0;
        MockSampleType sample_type = MockSampleType::U8;
        usize stride = 0;
        ByteRef pixels;
        usize row_stride_bytes() const noexcept { return stride; }
    };
    struct MockImage {
        u32 width = 0;
        u32 height = 0;
        u16 channels = 0;
        MockSampleType sample_type = MockSampleType::U8;
        Array<u8> pixels;
    };

    // 2x3 RGB image with 2 bytes row padding (stride = 3*3 + 2 = 11 bytes)
    // Row 0: (255,0,128), (0,255,64), (10,20,30)
    // Row 1: (50,100,150), (200,210,220), (255,255,255)
    const u8 raw[22] = {
        255, 0,   128, 0,   255, 64,  10,  20,  30,  99, 99,
        50,  100, 150, 200, 210, 220, 255, 255, 255, 77, 77,
    };
    MockImageView view{3, 2, 3, MockSampleType::U8, 11, ByteRef(raw, 22)};
    Array<f64> planar(2 * 3 * 3, 0.0);
    CHECK(im::image_to_planar(view, mvref(planar, 2, 3, 3)).is_ok());
    // Col-major: pixel (r=0, c=0, ch=0) -> 255/255 = 1.0; (r=1, c=0, ch=0) -> 50/255
    CHECK_NEAR(planar[0], 1.0, 1e-12);
    CHECK_NEAR(planar[1], 50.0 / 255.0, 1e-12);
    // (r=0, c=1, ch=1) -> idx = 1*6 + 1*2 + 0 = 8 -> 255/255 = 1.0
    CHECK_NEAR(planar[8], 1.0, 1e-12);

    auto roundtrip_res =
        im::planar_to_image<MockImage>(vref(planar, 2, 3, 3), im::PixelSampleType::U8, true);
    CHECK(roundtrip_res.is_ok());
    const MockImage& rt = roundtrip_res.value();
    CHECK(rt.width == 3 && rt.height == 2 && rt.channels == 3 && rt.pixels.size() == 18);
    CHECK(rt.pixels[0] == 255 && rt.pixels[1] == 0 && rt.pixels[2] == 128);
    CHECK(rt.pixels[9] == 50 && rt.pixels[10] == 100 && rt.pixels[11] == 150);
    CHECK(rt.pixels[17] == 255);

    // f32 planar roundtrip
    Array<f32> planar32(2 * 3 * 3, 0.0f);
    CHECK(im::image_to_planar(view, mvref(planar32, 2, 3, 3)).is_ok());
    Array<u8> raw32_out(18, u8{0});
    CHECK(im::planar_to_interleaved(vref(planar32, 2, 3, 3), 0, im::PixelSampleType::U8, true,
                                    raw32_out.as_mut_ref())
              .is_ok());
    CHECK(raw32_out[0] == 255 && raw32_out[9] == 50 && raw32_out[17] == 255);
    auto rt32_res =
        im::planar_to_image<MockImage>(vref(planar32, 2, 3, 3), im::PixelSampleType::U8, true);
    CHECK(rt32_res.is_ok() && rt32_res.value().pixels[0] == 255 &&
          rt32_res.value().pixels[17] == 255);

    // entropyfilt_2d sanity check (constant 2x2 image -> 0 entropy)
    const u8 const_u8[4] = {42, 42, 42, 42};
    const u8 dom_u8[9] = {1, 1, 1, 1, 1, 1, 1, 1, 1};
    f64 ent_out[4] = {-1.0, -1.0, -1.0, -1.0};
    CHECK(im::entropyfilt_2d(MatRef<u8>(const_u8, 2, 2), 256, MatRef<u8>(dom_u8, 3, 3),
                             MutMatRef<f64>(ent_out, 2, 2))
              .is_ok());
    CHECK_NEAR(ent_out[0], 0.0, 1e-12);
}

void test_color() {
    // RGB <-> HSV roundtrip
    const f64 r[4] = {1.0, 0.2, 0.0, 0.5};
    const f64 g[4] = {0.0, 0.7, 0.5, 0.5};
    const f64 b[4] = {0.0, 0.4, 1.0, 0.5};
    f64 c0[4]{}, c1[4]{}, c2[4]{};
    f64 r2[4]{}, g2[4]{}, b2[4]{};

    CHECK(img::rgb_to_hsv_planar(r, g, b, c0, c1, c2).is_ok());
    CHECK(img::hsv_to_rgb_planar(c0, c1, c2, r2, g2, b2).is_ok());
    for (usize i = 0; i < 4; ++i) {
        CHECK_NEAR(r2[i], r[i], 1e-13);
        CHECK_NEAR(g2[i], g[i], 1e-13);
        CHECK_NEAR(b2[i], b[i], 1e-13);
    }

    // RGB <-> YCbCr roundtrip
    CHECK(img::rgb_to_ycbcr_planar(r, g, b, c0, c1, c2).is_ok());
    CHECK(img::ycbcr_to_rgb_planar(c0, c1, c2, r2, g2, b2).is_ok());
    for (usize i = 0; i < 4; ++i) {
        CHECK_NEAR(r2[i], r[i], 1e-12);
        CHECK_NEAR(g2[i], g[i], 1e-12);
        CHECK_NEAR(b2[i], b[i], 1e-12);
    }

    // RGB <-> Lab roundtrip
    CHECK(img::rgb_to_lab_planar(r, g, b, c0, c1, c2).is_ok());
    CHECK(img::lab_to_rgb_planar(c0, c1, c2, r2, g2, b2).is_ok());
    for (usize i = 0; i < 4; ++i) {
        CHECK_NEAR(r2[i], r[i], 1e-5);
        CHECK_NEAR(g2[i], g[i], 1e-5);
        CHECK_NEAR(b2[i], b[i], 1e-5);
    }

    // White D65 -> Lab (100, 0, 0)
    const img::Color3 white_lab = img::rgb_to_lab(1.0, 1.0, 1.0);
    CHECK_NEAR(white_lab.c0, 100.0, 1e-3);
    CHECK_NEAR(white_lab.c1, 0.0, 1e-2);
    CHECK_NEAR(white_lab.c2, 0.0, 1e-2);

    // Grayscale u8 & f64 (overloaded rgb_to_gray_planar)
    f64 gray[4]{};
    CHECK(img::rgb_to_gray_planar(r, g, b, gray).is_ok());
    CHECK_NEAR(gray[3], 0.5, 1e-14);

    const u8 ru[2] = {255, 100};
    const u8 gu[2] = {255, 100};
    const u8 bu[2] = {255, 100};
    u8 gray_u[2]{};
    CHECK(img::rgb_to_gray_planar(ru, gu, bu, gray_u).is_ok());
    CHECK(gray_u[0] == 255);
    CHECK(gray_u[1] == 100);
}

void test_quality() {
    const f64 a[4] = {0.2, 0.4, 0.6, 0.8};
    const f64 b[4] = {0.2, 0.5, 0.6, 0.7};
    CHECK_NEAR(img::mse(a, a).value(), 0.0, 1e-15);
    CHECK_NEAR(img::mse(a, b).value(), 0.005, 1e-15);
    CHECK(keel::is_inf(img::psnr(a, a, 1.0).value()));
    CHECK_NEAR(img::psnr(a, b, 1.0).value(), 10.0 * keel::log10(1.0 / 0.005), 1e-12);
    CHECK(img::mse(ArrayRef<f64>(a, 3), ArrayRef<f64>(b, 4)).error().code ==
          ErrorCode::InvalidArgument);

    CHECK_NEAR(img::mean2(a), 0.5, 1e-15);
    CHECK_NEAR(img::std2(a), keel::sqrt(0.2 / 3.0), 1e-14);

    // Gaussian kernel normalization & symmetry
    f64 k[25]{};
    CHECK(img::gaussian_kernel_2d(1.0, mmref(k, 5, 5)).is_ok());
    f64 ksum = 0.0;
    for (usize i = 0; i < 25; ++i) ksum += k[i];
    CHECK_NEAR(ksum, 1.0, 1e-14);
    CHECK_NEAR(k[0], k[24], 1e-15);

    // SSIM identical == 1.0, different < 1.0
    constexpr usize H = 16;
    constexpr usize W = 16;
    f64 im1[H * W]{};
    f64 im2[H * W]{};
    for (usize c = 0; c < W; ++c) {
        for (usize r = 0; r < H; ++r) {
            const f64 v = keel::as<f64>(r + c) / keel::as<f64>(H + W - 2);
            im1[c * H + r] = v;
            im2[c * H + r] = keel::clamp(v + 0.1 * ((r & 1u) ? 1.0 : -1.0), 0.0, 1.0);
        }
    }
    const auto s_ident = img::ssim(mref(im1, H, W), mref(im1, H, W), 1.0);
    CHECK(s_ident.is_ok());
    CHECK_NEAR(s_ident.value(), 1.0, 1e-12);
    const auto s = img::ssim(mref(im1, H, W), mref(im2, H, W), 1.0);
    CHECK(s.is_ok());
    CHECK(s.value() > 0.0 && s.value() < 1.0);
}

void test_threshold() {
    // Bimodal distribution: peaks at bin 20 and bin 200 out of 256
    f64 counts[256]{};
    counts[20] = 500.0;
    counts[200] = 500.0;
    const auto o_res = img::otsu_threshold(counts);
    CHECK(o_res.is_ok());
    const img::OtsuResult o = o_res.value();
    // All thresholds t in [20, 199] tie for max sigma_b^2 -> mean is (20 + 199)/2 = 109.5
    CHECK_NEAR(o.bin_level, 109.5, 1e-12);
    CHECK_NEAR(o.threshold, 109.5 / 255.0, 1e-12);
    CHECK_NEAR(o.effectiveness, 1.0, 1e-12);

    // Histogram test
    const f64 vals[4] = {0.0, 0.5, 1.0, 1.0};
    f64 h[3]{};
    CHECK(img::histogram(vals, 0.0, 1.0, h).is_ok());
    CHECK_NEAR(h[0], 1.0, 1e-15);
    CHECK_NEAR(h[1], 1.0, 1e-15);
    CHECK_NEAR(h[2], 2.0, 1e-15);
}

void test_demosaic_and_texture() {
    // Constant Bayer mosaic of value 100 -> constant RGB (100, 100, 100)
    f64 mosaic[6 * 6]{};
    for (usize i = 0; i < 36; ++i) mosaic[i] = 100.0;
    f64 r[36]{}, g[36]{}, b[36]{};
    CHECK(im::demosaic_mhc(mref(mosaic, 6, 6), im::BayerPattern::Rggb, 255.0, mmref(r, 6, 6),
                           mmref(g, 6, 6), mmref(b, 6, 6))
              .is_ok());
    for (usize i = 0; i < 36; ++i) {
        CHECK_NEAR(r[i], 100.0, 1e-12);
        CHECK_NEAR(g[i], 100.0, 1e-12);
        CHECK_NEAR(b[i], 100.0, 1e-12);
    }

    // GLCM & Haralick properties on a 4x4 checkerboard
    f64 chk[16]{};
    for (usize c = 0; c < 4; ++c)
        for (usize r_i = 0; r_i < 4; ++r_i)
            chk[r_i + c * 4] = ((r_i + c) % 2 == 0) ? 0.0 : 1.0;
    f64 glcm[4]{};
    CHECK(im::graycomatrix(mref(chk, 4, 4), 2, 0, 1, 0.0, 1.0, true, mmref(glcm, 2, 2)).is_ok());
    CHECK_NEAR(glcm[0], 0.0, 1e-12);
    CHECK_NEAR(glcm[1], 12.0, 1e-12);
    CHECK_NEAR(glcm[2], 12.0, 1e-12);
    CHECK_NEAR(glcm[3], 0.0, 1e-12);

    const auto props_res = im::graycoprops(mref(glcm, 2, 2));
    CHECK(props_res.is_ok());
    const im::GlcmProps& props = props_res.value();
    CHECK_NEAR(props.contrast, 1.0, 1e-12);
    CHECK_NEAR(props.correlation, -1.0, 1e-12);
    CHECK_NEAR(props.energy, 0.5, 1e-12);
    CHECK_NEAR(props.homogeneity, 0.5, 1e-12);
}

void test_chromadapt_and_filters() {
    // Chromatic adaptation with white illuminant [1,1,1] is identity in sRGB
    const f64 in_r[2] = {0.2, 0.8};
    const f64 in_g[2] = {0.4, 0.6};
    const f64 in_b[2] = {0.7, 0.3};
    f64 out_r[2]{}, out_g[2]{}, out_b[2]{};
    CHECK(im::chromadapt_planar(in_r, in_g, in_b, {1.0, 1.0, 1.0}, im::ChromAdaptMethod::Bradford,
                                im::RgbColorSpace::Srgb, out_r, out_g, out_b)
              .is_ok());
    for (usize i = 0; i < 2; ++i) {
        CHECK_NEAR(out_r[i], in_r[i], 1e-6);
        CHECK_NEAR(out_g[i], in_g[i], 1e-6);
        CHECK_NEAR(out_b[i], in_b[i], 1e-6);
    }

    // 3D filter kernels: Gaussian sums to 1, Laplacian & LoG sum to 0
    f64 g3[27]{}, l3[27]{}, log3[27]{}, s3[27]{};
    CHECK(im::fspecial3_gaussian(1.0, 1.0, 1.0, mvref(g3, 3, 3, 3)).is_ok());
    CHECK(im::fspecial3_laplacian(0.2, 0.1, mvref(l3, 3, 3, 3)).is_ok());
    CHECK(im::fspecial3_log(1.0, 1.0, 1.0, mvref(log3, 3, 3, 3)).is_ok());
    CHECK(im::fspecial3_gradient(true, im::Axis3D::X, mvref(s3, 3, 3, 3)).is_ok());
    f64 sg = 0.0, sl = 0.0, slog = 0.0;
    for (usize i = 0; i < 27; ++i) {
        sg += g3[i];
        sl += l3[i];
        slog += log3[i];
    }
    CHECK_NEAR(sg, 1.0, 1e-12);
    CHECK_NEAR(sl, 0.0, 1e-12);
    CHECK_NEAR(slog, 0.0, 1e-12);

    const auto ell = im::fspecial3_ellipsoid(2.0, 2.0, 2.0);
    CHECK(ell.is_ok());
    CHECK(ell.value().height == 5 && ell.value().width == 5 && ell.value().depth == 5);

    // fwind2 unit DC gain
    f64 hd[9]{}, win[9]{}, h2[9]{};
    for (usize i = 0; i < 9; ++i) {
        hd[i] = 1.0;
        win[i] = 1.0;
    }
    CHECK(im::fwind2(mref(hd, 3, 3), mref(win, 3, 3), mmref(h2, 3, 3)).is_ok());
    f64 sh2 = 0.0;
    for (usize i = 0; i < 9; ++i) sh2 += h2[i];
    CHECK_NEAR(sh2, 1.0, 1e-12);

    // Fibermetric 2D detects a bright vertical line in the middle
    f64 line_img[16 * 16]{};
    for (usize r = 0; r < 16; ++r) line_img[r + 8 * 16] = 1.0;
    const f64 thick[1] = {4.0};
    f64 vessel[16 * 16]{};
    CHECK(im::fibermetric_2d(mref(line_img, 16, 16), thick, 0.01, true, mmref(vessel, 16, 16))
              .is_ok());
    CHECK(vessel[8 + 8 * 16] > 0.5);
    CHECK(vessel[8 + 0 * 16] < 0.05);

    // Local Laplacian filter: detail-preserving on ramp
    f32 ramp[16 * 16]{}, llf_out[16 * 16]{};
    for (usize c = 0; c < 16; ++c)
        for (usize r = 0; r < 16; ++r)
            ramp[r + c * 16] = keel::as<f32>(c) / 15.0f;
    CHECK(im::local_laplacian_gray(mref(ramp, 16, 16), 0.2f, 0.5f, 1.0f, 8,
                                   mmref(llf_out, 16, 16))
              .is_ok());
    CHECK(llf_out[8 + 15 * 16] > llf_out[8 + 0 * 16]);
}

void test_illum_geom_fir2d_dehaze() {
    // 1. illumwhite / illumgray / illumpca / delta_e_94 / delta_e_2000
    const f64 r[4] = {0.2, 0.4, 0.6, 0.8};
    const f64 g[4] = {0.1, 0.2, 0.3, 0.4};
    const f64 b[4] = {0.05, 0.1, 0.15, 0.2};

    const auto iw_res = im::illumwhite_planar(r, g, b, {}, 0.0);
    CHECK(iw_res.is_ok());
    CHECK_NEAR(iw_res.value().c0, 0.8, 1e-12);
    CHECK_NEAR(iw_res.value().c1, 0.4, 1e-12);
    CHECK_NEAR(iw_res.value().c2, 0.2, 1e-12);

    const auto ig_res = im::illumgray_planar(r, g, b, {}, 0.0, 0.0, 1.0);
    CHECK(ig_res.is_ok());
    CHECK_NEAR(ig_res.value().c0, 0.5, 1e-12);
    CHECK_NEAR(ig_res.value().c1, 0.25, 1e-12);
    CHECK_NEAR(ig_res.value().c2, 0.125, 1e-12);

    const auto ip_res = im::illumpca_planar(r, g, b, {}, 50.0);
    CHECK(ip_res.is_ok());
    CHECK_NEAR(ip_res.value().c0 / ip_res.value().c2, 4.0, 1e-6);
    CHECK_NEAR(ip_res.value().c1 / ip_res.value().c2, 2.0, 1e-6);

    const im::Color3 lab1{50.0, 2.6772, -79.7751};
    const im::Color3 lab2{50.0, 0.0, -82.7485};
    CHECK_NEAR(im::delta_e_94(lab1, lab1), 0.0, 1e-12);
    CHECK_NEAR(im::delta_e_2000(lab1, lab1), 0.0, 1e-12);
    CHECK_NEAR(im::delta_e_2000(lab1, lab2), 2.0425, 1e-3);

    // 2. resize_2d / resize_3d / rotate_2d / translate_2d / pyramid_reduce/expand
    f64 img4[4 * 4]{};
    for (usize i = 0; i < 16; ++i) img4[i] = 3.5;
    f64 res8[8 * 8]{};
    CHECK(im::resize_2d(mref(img4, 4, 4),
                        im::Resize2DOptions{2.0, 2.0, im::ResizeKernel::Cubic, true},
                        mmref(res8, 8, 8))
              .is_ok());
    CHECK_NEAR(res8[0], 3.5, 1e-12);
    CHECK_NEAR(res8[63], 3.5, 1e-12);

    f64 vol2[2 * 2 * 2]{1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0};
    f64 vol4[4 * 4 * 4]{};
    CHECK(im::resize_3d(vref(vol2, 2, 2, 2),
                        im::Resize3DOptions{2.0, 2.0, 2.0, im::ResizeKernel::Lanczos2, true},
                        mvref(vol4, 4, 4, 4))
              .is_ok());
    CHECK_NEAR(vol4[0], 1.0, 1e-12);

    const im::ImageDims2D rdims = im::rotate_2d_dims(3, 5, 90.0, false);
    CHECK(rdims.height == 5 && rdims.width == 3);
    f64 rect[3 * 5]{};
    for (usize i = 0; i < 15; ++i) rect[i] = keel::as<f64>(i + 1);
    f64 rot90[5 * 3]{};
    CHECK(im::rotate_2d(mref(rect, 3, 5), 90.0, im::RotateInterp::Bilinear, false,
                        mmref(rot90, rdims.height, rdims.width))
              .is_ok());
    CHECK_NEAR(rot90[0], rect[4 * 3 + 0], 1e-12);

    // rotate_2d Keys bicubic (loose and crop)
    f64 blk[10 * 12]{};
    for (usize col = 3; col <= 8; ++col) {
        for (usize row = 2; row <= 6; ++row) {
            blk[col * 10 + row] = 1.0;
        }
    }
    const im::ImageDims2D bdims = im::rotate_2d_dims(10, 12, 10.0, false);
    CHECK(bdims.height == 12 && bdims.width == 14);
    f64 rot_bc[12 * 14]{};
    CHECK(im::rotate_2d(mref(blk, 10, 12), 10.0, im::RotateInterp::Bicubic, false,
                        mmref(rot_bc, bdims.height, bdims.width))
              .is_ok());
    f64 bc_sum = 0.0;
    for (usize i = 0; i < bdims.height * bdims.width; ++i) bc_sum += rot_bc[i];
    CHECK_NEAR(bc_sum, 30.000512049392, 1e-9);
    CHECK_NEAR(rot_bc[4 * bdims.height + 3], 0.670062299259, 1e-9);
    CHECK_NEAR(rot_bc[5 * bdims.height + 4], 1.021533003648, 1e-9);

    f64 rot_bc_crop[10 * 12]{};
    CHECK(im::rotate_2d(mref(blk, 10, 12), 10.0, im::RotateInterp::Bicubic, true,
                        mmref(rot_bc_crop, 10, 12))
              .is_ok());
    CHECK_NEAR(rot_bc_crop[4 * 10 + 3], 1.021533003648, 1e-9);
    CHECK_NEAR(rot_bc_crop[5 * 10 + 4], 1.0, 1e-12);

    f64 tr_out[4 * 4]{};
    CHECK(im::translate_2d(mref(img4, 4, 4), 0.0, 0.0, mmref(tr_out, 4, 4)).is_ok());
    CHECK_NEAR(tr_out[5], 3.5, 1e-12);

    f64 pyr_r[2 * 2]{}, pyr_e[7 * 7]{};
    CHECK(im::pyramid_reduce_2d(mref(img4, 4, 4), mmref(pyr_r, 2, 2)).is_ok());
    CHECK_NEAR(pyr_r[0], 3.5, 1e-12);
    CHECK(im::pyramid_expand_2d(mref(img4, 4, 4), mmref(pyr_e, 7, 7)).is_ok());
    CHECK(pyr_e[3 * 7 + 3] > 3.0);

    // 3. fsamp2 / ftrans2 / fwind1 / fwind2
    f64 hd5[25]{}, h5[25]{};
    for (usize i = 0; i < 25; ++i) hd5[i] = 1.0;
    CHECK(im::fsamp2(mref(hd5, 5, 5), mmref(h5, 5, 5)).is_ok());
    CHECK_NEAR(h5[2 * 5 + 2], 1.0, 1e-12);
    CHECK_NEAR(h5[0], 0.0, 1e-12);

    const f64 b1d[3] = {0.25, 0.5, 0.25};
    const auto ft_res = im::ftrans2(b1d);
    CHECK(ft_res.is_ok());
    CHECK(ft_res.value().rows == 3 && ft_res.value().cols == 3);
    f64 ft_sum = 0.0;
    for (usize i = 0; i < 9; ++i) ft_sum += ft_res.value().data[i];
    CHECK_NEAR(ft_sum, 1.0, 1e-12);

    const f64 win5[5] = {0.5, 0.8, 1.0, 0.8, 0.5};
    f64 fw1[25]{};
    CHECK(im::fwind1(mref(hd5, 5, 5), win5, {}, mmref(fw1, 5, 5)).is_ok());
    CHECK_NEAR(fw1[2 * 5 + 2], 1.0, 1e-12);

    f64 fw2[25]{};
    CHECK(im::fwind2(mref(hd5, 5, 5), mref(win5, 1, 5), mmref(fw2, 5, 5)).is_ok());
    CHECK_NEAR(fw2[2 * 5 + 2], 1.0, 1e-12);

    // 4. box_filter_2d_replicate / guided_filter_gray / dehaze
    f64 box_in[16]{}, box_out[16]{}, gf_out[16]{};
    for (usize i = 0; i < 16; ++i) box_in[i] = 0.6;
    CHECK(im::box_filter_2d_replicate(mref(box_in, 4, 4), 3, mmref(box_out, 4, 4)).is_ok());
    CHECK_NEAR(box_out[5], 0.6, 1e-12);
    CHECK(im::guided_filter_gray(mref(box_in, 4, 4), {}, 3, 0.01, mmref(gf_out, 4, 4)).is_ok());
    CHECK_NEAR(gf_out[5], 0.6, 1e-12);

    keel::Array<f32> hazy(16 * 16 * 3, 0.0f);
    for (usize c = 0; c < 3; ++c) {
        for (usize i = 0; i < 256; ++i) {
            const f32 scene = 0.1f + 0.5f * keel::as<f32>(i % 16) / 15.0f;
            hazy[c * 256 + i] = 0.5f * scene + 0.5f * 0.9f;
        }
    }
    keel::Array<f32> dehazed(16 * 16 * 3, 0.0f);
    keel::Array<f32> thick(256, 0.0f);
    f32 atm_est[3]{};
    im::DehazeOptionsF32 dopts1{};
    dopts1.amount = 0.9f;
    dopts1.method = im::DehazeMethod::SimpleDcp;
    dopts1.contrast = im::DehazeContrast::None;
    dopts1.boost_amount = 0.0f;
    CHECK(im::dehaze(vref(hazy, 16, 16, 3), dopts1, mvref(dehazed, 16, 16, 3),
                     mmref(thick, 16, 16), atm_est)
              .is_ok());
    CHECK(atm_est[0] > 0.7f && atm_est[0] <= 1.0f);
    CHECK(dehazed[0] < hazy[0]);

    im::DehazeOptionsF32 dopts2 = dopts1;
    dopts2.method = im::DehazeMethod::ApproxDcp;
    dopts2.contrast = im::DehazeContrast::Global;
    CHECK(im::dehaze(vref(hazy, 16, 16, 3), dopts2, mvref(dehazed, 16, 16, 3),
                     mmref(thick, 16, 16), atm_est)
              .is_ok());
    CHECK(atm_est[0] > 0.7f && atm_est[0] <= 1.0f);
}

void test_contrast() {
    // 1. stretchlim_unit / imadjust_unit / histeq_unit / shannon_entropy
    const f64 ramp[10] = {0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0};
    f64 lim[2]{};
    CHECK(im::stretchlim_unit(mref(ramp, 10, 1), 256, 0.01, 0.99, lim).is_ok());
    CHECK(lim[0] < lim[1]);

    f64 adj[10]{};
    CHECK(im::imadjust_unit(ramp, 0.1, 1.0, 0.0, 1.0, 1.0, adj).is_ok());
    CHECK_NEAR(adj[0], 0.0, 1e-12);
    CHECK_NEAR(adj[9], 1.0, 1e-12);

    f64 eq[10]{};
    CHECK(im::histeq_unit(ramp, 64, eq).is_ok());
    CHECK(eq[0] <= eq[9] && eq[9] <= 1.0);

    const f64 h_unif[4] = {10.0, 10.0, 10.0, 10.0};
    CHECK_NEAR(im::shannon_entropy(h_unif), 2.0, 1e-12);

    // 2. clahe_2d
    keel::Array<f64> img(16 * 16, 0.0);
    for (usize c = 0; c < 16; ++c)
        for (usize r = 0; r < 16; ++r)
            img[c * 16 + r] = keel::as<f64>(r + c) / 30.0;
    keel::Array<f64> cl_out(16 * 16, 0.0);
    im::ClaheOptions copts{};
    copts.num_tiles_r = 2;
    copts.num_tiles_c = 2;
    copts.clip_limit = 0.01;
    copts.nbins = 64;
    CHECK(im::clahe_2d(mref(img, 16, 16), copts, mmref(cl_out, 16, 16)).is_ok());
    CHECK(cl_out[0] < cl_out[255]);

    // 3. multithresh_otsu (1, 2, 3 levels)
    keel::Array<f64> bimod(40, 0.0);
    for (usize i = 0; i < 10; ++i) bimod[i] = 10.0;
    for (usize i = 10; i < 20; ++i) bimod[i] = 80.0;
    for (usize i = 20; i < 30; ++i) bimod[i] = 160.0;
    for (usize i = 30; i < 40; ++i) bimod[i] = 240.0;
    f64 t1[1]{}, t2[2]{}, t3[3]{};
    const auto em1 = im::multithresh_otsu(bimod.as_ref(), 1, true, t1);
    CHECK(em1.is_ok());
    CHECK(t1[0] >= 80.0 && t1[0] <= 160.0 && em1.value() > 0.7);
    const auto em2 = im::multithresh_otsu(bimod.as_ref(), 2, true, t2);
    CHECK(em2.is_ok());
    CHECK(t2[0] < t2[1]);
    const auto em3 = im::multithresh_otsu(bimod.as_ref(), 3, true, t3);
    CHECK(em3.is_ok());
    CHECK(t3[0] < t3[1] && t3[1] < t3[2] && em3.value() > 0.95);

    // 4. imhistmatch_unit / adaptthresh_2d / flatfield_2d / wcodemat
    f64 hm_out[10]{}, hg[16]{};
    CHECK(im::imhistmatch_unit(ramp, ramp, 256, 16, hm_out, hg).is_ok());
    CHECK(hm_out[0] <= hm_out[9]);

    keel::Array<f64> thr(16 * 16, 0.0);
    CHECK(im::adaptthresh_2d(mref(img, 16, 16), 0.5, 5, false, mmref(thr, 16, 16)).is_ok());
    CHECK(thr[0] >= 0.0 && thr[255] <= 1.0);
    CHECK(im::adaptthresh_2d(mref(img, 16, 16), 0.5, 5, true, mmref(thr, 16, 16)).is_ok());

    keel::Array<f64> ff_in(16 * 16, 0.5), ff_out(16 * 16, 0.0);
    CHECK(im::flatfield_2d(mref(ff_in, 16, 16), 3.0, {}, mmref(ff_out, 16, 16)).is_ok());
    CHECK_NEAR(ff_out[100], 0.5, 1e-10);

    const f64 w_in[6] = {1.0, 4.0, -2.0, -5.0, 3.0, 6.0};
    f64 w_out[6]{};
    CHECK(im::wcodemat(mref(w_in, 2, 3), 4, im::WcodematMode::Mat, true, mmref(w_out, 2, 3))
              .is_ok());
    CHECK_NEAR(w_out[0], 0.0, 1e-12);
    CHECK_NEAR(w_out[5], 3.0, 1e-12);
}

void test_morph() {
    // 1. Strel shapes
    const auto sq_res = im::strel_square(3);
    CHECK(sq_res.is_ok());
    const im::StrelMask& sq = sq_res.value();
    CHECK(sq.rows == 3 && sq.cols == 3 && sq.mask.size() == 9);

    const auto dia_res = im::strel_diamond(2);
    CHECK(dia_res.is_ok());
    CHECK(dia_res.value().rows == 5 && dia_res.value().cols == 5 && dia_res.value().mask[0] == 0 &&
          dia_res.value().mask[12] == 1);

    const auto dsk_res = im::strel_disk(5.0, 4);
    CHECK(dsk_res.is_ok());
    CHECK(dsk_res.value().rows == 9 && dsk_res.value().cols == 9 &&
          dsk_res.value().mask[4 * 9 + 4] == 1);

    const auto dsk_euc = im::strel_disk(5.0, 0);
    CHECK(dsk_euc.is_ok());
    CHECK(dsk_euc.value().rows == 11 && dsk_euc.value().cols == 11 &&
          dsk_euc.value().mask[5 * 11 + 5] == 1);

    const auto ln_res = im::strel_line(5.0, 0.0);
    CHECK(ln_res.is_ok());
    CHECK(ln_res.value().rows == 1 && ln_res.value().cols == 5);

    // 2. Erode / dilate (overloaded morph_erode / morph_dilate on u8 + f64)
    keel::Array<u8> bw(9 * 9, u8{0});
    bw[4 * 9 + 4] = 1;
    keel::Array<u8> dil(9 * 9, u8{0}), ero(9 * 9, u8{0});
    CHECK(im::morph_dilate(mref(bw, 9, 9), sq.view(), mmref(dil, 9, 9)).is_ok());
    usize dil_sum = 0;
    for (usize i = 0; i < 81; ++i) dil_sum += dil[i];
    CHECK(dil_sum == 9);
    CHECK(im::morph_erode(mref(dil, 9, 9), sq.view(), mmref(ero, 9, 9)).is_ok());
    CHECK(ero[4 * 9 + 4] == 1);

    keel::Array<f64> gf(9 * 9, 0.0), gd(9 * 9, 0.0), ge(9 * 9, 0.0);
    gf[4 * 9 + 4] = 10.0;
    CHECK(im::morph_dilate(mref(gf, 9, 9), sq.view(), mmref(gd, 9, 9)).is_ok());
    CHECK_NEAR(gd[3 * 9 + 3], 10.0, 1e-12);
    CHECK(im::morph_erode(mref(gd, 9, 9), sq.view(), mmref(ge, 9, 9)).is_ok());
    CHECK_NEAR(ge[4 * 9 + 4], 10.0, 1e-12);

    // 3. imfill_holes & imclearborder_binary
    keel::Array<u8> ring(7 * 7, u8{0});
    for (usize c = 1; c <= 5; ++c) {
        for (usize r = 1; r <= 5; ++r) {
            if (r == 1 || r == 5 || c == 1 || c == 5) ring[c * 7 + r] = 1;
        }
    }
    keel::Array<u8> filled(7 * 7, u8{0});
    CHECK(im::imfill_holes(mref(ring, 7, 7), 4, mmref(filled, 7, 7)).is_ok());
    CHECK(filled[3 * 7 + 3] == 1);

    keel::Array<u8> cleared(7 * 7, u8{0});
    ring[0] = 1; // border touch
    CHECK(im::imclearborder_binary(mref(ring, 7, 7), 4, mmref(cleared, 7, 7)).is_ok());
    CHECK(cleared[0] == 0 && cleared[1 * 7 + 1] == 1);

    // 4. bwpack / bwunpack roundtrip
    keel::Array<u32> packed(1 * 7, u32{0});
    keel::Array<u8> unpacked(7 * 7, u8{0});
    CHECK(im::bwpack_2d(mref(filled, 7, 7), mmref(packed, 1, 7)).is_ok());
    CHECK(im::bwunpack_2d(mref(packed, 1, 7), mmref(unpacked, 7, 7)).is_ok());
    for (usize i = 0; i < 49; ++i) CHECK(unpacked[i] == filled[i]);

    // 5. bwmorph & bwmorph3 & bwtraceboundary
    keel::Array<u8> thinned(7 * 7, u8{0});
    CHECK(im::bwmorph_2d(mref(filled, 7, 7), im::BwmorphOp::Thin, -1, mmref(thinned, 7, 7))
              .is_ok());
    CHECK(thinned[3 * 7 + 3] == 1);

    keel::Array<u8> vol(3 * 3 * 3, u8{1}), vol_out(3 * 3 * 3, u8{0});
    CHECK(im::bwmorph3_3d(vref(vol, 3, 3, 3), im::Bwmorph3Op::Remove, mvref(vol_out, 3, 3, 3))
              .is_ok());
    CHECK(vol_out[1 * 9 + 1 * 3 + 1] == 0 && vol_out[0] == 1);

    const auto pts = im::bwtraceboundary_2d(mref(filled, 7, 7), 1, 1, 2, 8, 0, true);
    CHECK(pts.is_ok());
    CHECK(pts.value().size() >= 16 && pts.value()[0].row == 1 && pts.value()[0].col == 1);
}

void test_filter() {
    // 1. fspecial kernels
    auto k = im::fspecial_average(3, 3);
    CHECK(k.is_ok());
    CHECK(k.value().rows == 3 && k.value().cols == 3);
    CHECK_NEAR(k.value().data[0], 1.0 / 9.0, 1e-12);

    k = im::fspecial_gaussian(5, 5, 1.0);
    CHECK(k.is_ok());
    f64 gsum = 0.0;
    for (usize i = 0; i < k.value().data.size(); ++i) gsum += k.value().data[i];
    CHECK_NEAR(gsum, 1.0, 1e-12);

    k = im::fspecial_disk(3.0);
    CHECK(k.is_ok());
    f64 dsum = 0.0;
    for (usize i = 0; i < k.value().data.size(); ++i) dsum += k.value().data[i];
    CHECK_NEAR(dsum, 1.0, 1e-12);

    k = im::fspecial_motion(9.0, 30.0);
    CHECK(k.is_ok());
    f64 msum = 0.0;
    for (usize i = 0; i < k.value().data.size(); ++i) msum += k.value().data[i];
    CHECK_NEAR(msum, 1.0, 1e-10);

    // 2. imfilter_2d, medfilt2, imsharpen, imbilatfilt, stdfilt, wiener2
    keel::Array<f64> img(16 * 16, 10.0);
    img[8 * 16 + 8] = 100.0;
    keel::Array<f64> out(16 * 16, 0.0);
    CHECK(im::medfilt2(mref(img, 16, 16), 3, 3, mmref(out, 16, 16)).is_ok());
    CHECK_NEAR(out[8 * 16 + 8], 10.0, 1e-12);

    keel::Array<u8> u_in(16 * 16, u8{10}), u_out(16 * 16, u8{0});
    u_in[8 * 16 + 8] = 250;
    CHECK(im::medfilt2(mref(u_in, 16, 16), 3, 3, mmref(u_out, 16, 16)).is_ok());
    CHECK(u_out[8 * 16 + 8] == 10);
    CHECK(im::box_filter_2d_replicate(mref(u_in, 16, 16), 3, mmref(u_out, 16, 16)).is_ok());
    CHECK(u_out[8 * 16 + 8] == 37);

    CHECK(im::imsharpen_2d(mref(img, 16, 16), 1.0, 0.8, 0.0, mmref(out, 16, 16)).is_ok());
    CHECK(out[8 * 16 + 8] > 100.0);

    CHECK(im::imbilatfilt_2d(mref(img, 16, 16), 100.0, 1.0, mmref(out, 16, 16)).is_ok());
    CHECK(out[8 * 16 + 8] > 50.0);

    keel::Array<u8> dom(9, u8{1});
    CHECK(im::stdfilt_2d(mref(img, 16, 16), mref(dom, 3, 3), mmref(out, 16, 16)).is_ok());
    CHECK_NEAR(out[2 * 16 + 2], 0.0, 1e-12);
    CHECK(out[8 * 16 + 8] > 20.0);

    // 0-based ordfilt2_2d: nth == 0 (min), nth == 8 (max), nth == 9 (OOB)
    CHECK(im::ordfilt2_2d(mref(img, 16, 16), 0, mref(dom, 3, 3), {}, im::PadMode::Replicate, 0.0,
                          mmref(out, 16, 16))
              .is_ok());
    CHECK_NEAR(out[8 * 16 + 8], 10.0, 1e-12);
    CHECK(im::ordfilt2_2d(mref(img, 16, 16), 8, mref(dom, 3, 3), {}, im::PadMode::Replicate, 0.0,
                          mmref(out, 16, 16))
              .is_ok());
    CHECK_NEAR(out[8 * 16 + 8], 100.0, 1e-12);
    CHECK(im::ordfilt2_2d(mref(img, 16, 16), 9, mref(dom, 3, 3), {}, im::PadMode::Replicate, 0.0,
                          mmref(out, 16, 16))
              .code == ErrorCode::InvalidArgument);

    const auto w_noise =
        im::wiener2_2d(mref(img, 16, 16), 3, 3, keel::Limits<f64>::quiet_nan(), mmref(out, 16, 16));
    CHECK(w_noise.is_ok());
    CHECK(w_noise.value() >= 0.0);

    // 3. imdiffusefilt, imgaborfilt, imnlmfilt
    const f64 kt[3] = {5.0, 5.0, 5.0};
    CHECK(im::imdiffusefilt_2d(mref(img, 16, 16), kt, true, true, mmref(out, 16, 16)).is_ok());
    CHECK(out[8 * 16 + 8] <= 100.0);

    keel::Array<f64> mag(16 * 16, 0.0), ph(16 * 16, 0.0);
    CHECK(im::imgaborfilt_2d(mref(img, 16, 16), 4.0, 0.0, 1.0, 0.5, mmref(mag, 16, 16),
                             mmref(ph, 16, 16))
              .is_ok());
    CHECK(mag[8 * 16 + 8] > 0.0);

    keel::Array<f64> big(24 * 24, 5.0), nlm_out(24 * 24, 0.0);
    const auto est_dos = im::imnlmfilt_2d(mref(big, 24, 24), -1.0, 5, 3, mmref(nlm_out, 24, 24));
    CHECK(est_dos.is_ok());
    CHECK_NEAR(nlm_out[12 * 24 + 12], 5.0, 1e-12);
    CHECK(est_dos.value() > 0.0);
}

void test_transform() {
    // 1. dct_matrix orthogonality + dct_2d/idct_2d round-trip
    keel::Array<f64> d4(16, 0.0);
    CHECK(im::dct_matrix(mmref(d4, 4, 4)).is_ok());
    for (usize r = 0; r < 4; ++r) {
        for (usize c = 0; c < 4; ++c) {
            f64 dot = 0.0;
            for (usize k = 0; k < 4; ++k) {
                dot += d4[k * 4 + r] * d4[k * 4 + c];
            }
            CHECK_NEAR(dot, (r == c) ? 1.0 : 0.0, 1e-12);
        }
    }

    keel::Array<f64> mat(4 * 5, 0.0), fwd(4 * 5, 0.0), inv(4 * 5, 0.0);
    for (usize i = 0; i < 20; ++i) mat[i] = keel::as<f64>(i + 1) * 0.5;
    CHECK(im::dct_2d(mref(mat, 4, 5), mmref(fwd, 4, 5)).is_ok());
    CHECK(im::idct_2d(mref(fwd, 4, 5), mmref(inv, 4, 5)).is_ok());
    for (usize i = 0; i < 20; ++i) {
        CHECK_NEAR(inv[i], mat[i], 1e-12);
    }

    // 2. integral_image_2d & integral_image_3d
    const f64 ones2d[6] = {1, 2, 3, 4, 5, 6}; // 2x3 col-major
    keel::Array<f64> sat2(3 * 4, 0.0);
    CHECK(im::integral_image_2d(mref(ones2d, 2, 3), mmref(sat2, 3, 4)).is_ok());
    CHECK_NEAR(sat2[3 * 3 + 2], 21.0, 1e-12);

    keel::Array<f64> ones3d(2 * 2 * 2, 1.0), sat3(3 * 3 * 3, 0.0);
    CHECK(im::integral_image_3d(vref(ones3d, 2, 2, 2), mvref(sat3, 3, 3, 3)).is_ok());
    CHECK_NEAR(sat3[2 * 9 + 2 * 3 + 2], 8.0, 1e-12);

    // 3. phantom & checkerboard
    keel::Array<f64> ell(60, 0.0);
    CHECK(im::phantom_ellipses(im::PhantomModel::ModifiedSheppLogan, mmref(ell, 10, 6)).is_ok());
    keel::Array<f64> ph(32 * 32, 0.0);
    CHECK(im::phantom_from_ellipses(mref(ell, 10, 6), mmref(ph, 32, 32)).is_ok());
    CHECK(ph[16 * 32 + 16] > 0.0);

    keel::Array<f64> cb(16 * 16, 0.0);
    CHECK(im::checkerboard(2, 4, 4, mmref(cb, 16, 16)).is_ok());
    CHECK_NEAR(cb[0], 0.0, 1e-12);
    CHECK_NEAR(cb[2 * 16 + 0], 1.0, 1e-12);
    CHECK_NEAR(cb[10 * 16 + 0], 0.7, 1e-12);

    // 4. psf_to_otf / otf_to_psf round-trip
    const f64 psf[9] = {0.0, 0.1, 0.0, 0.1, 0.6, 0.1, 0.0, 0.1, 0.0};
    keel::Array<keel::c64> otf(8 * 8, keel::c64{0.0, 0.0});
    CHECK(im::psf_to_otf(mref(psf, 3, 3), mmref(otf, 8, 8)).is_ok());
    keel::Array<keel::c64> psf_back(3 * 3, keel::c64{0.0, 0.0});
    CHECK(im::otf_to_psf(mref(otf, 8, 8), mmref(psf_back, 3, 3)).is_ok());
    for (usize i = 0; i < 9; ++i) {
        CHECK_NEAR(psf_back[i].re, psf[i], 1e-12);
        CHECK_NEAR(psf_back[i].im, 0.0, 1e-12);
    }

    // 5. normxcorr2 exact peak at embedded template location
    keel::Array<f64> tmpl(3 * 3, 0.0);
    for (usize i = 0; i < 9; ++i) tmpl[i] = keel::as<f64>((i * 7 + 3) % 11);
    keel::Array<f64> big(8 * 8, 1.0);
    for (usize c = 0; c < 3; ++c) {
        for (usize r = 0; r < 3; ++r) {
            big[(c + 2) * 8 + (r + 3)] = tmpl[c * 3 + r];
        }
    }
    keel::Array<f64> ncc(10 * 10, 0.0);
    CHECK(im::normxcorr2(mref(tmpl, 3, 3), mref(big, 8, 8), mmref(ncc, 10, 10)).is_ok());
    CHECK_NEAR(ncc[(2 + 2) * 10 + (3 + 2)], 1.0, 1e-11);

    // 6. deconvwnr_2d, edgetaper_2d, deconvreg_2d
    keel::Array<f64> img(16 * 16, 0.0), out(16 * 16, 0.0);
    for (usize c = 0; c < 16; ++c) {
        for (usize r = 0; r < 16; ++r) {
            img[c * 16 + r] = ((r >= 4 && r <= 11 && c >= 4 && c <= 11) ? 1.0 : 0.1);
        }
    }
    const f64 nsr[1] = {0.01};
    const f64 sx1[1] = {1.0};
    CHECK(im::deconvwnr_2d(mref(img, 16, 16), mref(psf, 3, 3), nsr, sx1, mmref(out, 16, 16))
              .is_ok());
    CHECK(out[8 * 16 + 8] > 0.5);

    CHECK(im::edgetaper_2d(mref(img, 16, 16), mref(psf, 3, 3), mmref(out, 16, 16)).is_ok());
    CHECK_NEAR(out[8 * 16 + 8], 1.0, 1e-10);

    const auto lam_out =
        im::deconvreg_2d(mref(img, 16, 16), mref(psf, 3, 3), 0.05, 1e-6, 1.0, {}, mmref(out, 16, 16));
    CHECK(lam_out.is_ok());
    CHECK(lam_out.value() >= 1e-6 && lam_out.value() <= 1.0);
    CHECK(out[8 * 16 + 8] > 0.5);
}

void test_region() {
    // 6x6 image with a 3x3 square (rows 1..3, cols 1..3) and a 1x1 pixel at (5,5)
    keel::Array<u8> bw(36, u8{0});
    for (usize c = 1; c <= 3; ++c) {
        for (usize r = 1; r <= 3; ++r) {
            bw[c * 6 + r] = 1;
        }
    }
    bw[5 * 6 + 5] = 1;

    keel::Array<i32> labels(36, 0);
    const auto num_k_res = im::bwlabel_2d(mref(bw, 6, 6), 8, mmref(labels, 6, 6));
    CHECK(num_k_res.is_ok() && num_k_res.value() == 2);
    const i32 num_k = num_k_res.value();

    keel::Array<u8> opened(36, u8{0});
    CHECK(im::bwareaopen_2d(mref(bw, 6, 6), 2, 8, mmref(opened, 6, 6)).is_ok());
    CHECK(opened[2 * 6 + 2] == 1);
    CHECK(opened[5 * 6 + 5] == 0);

    keel::Array<u8> perim(36, u8{0});
    CHECK(im::bwperim_2d(mref(bw, 6, 6), 4, mmref(perim, 6, 6)).is_ok());
    CHECK(perim[2 * 6 + 2] == 0);
    CHECK(perim[1 * 6 + 1] == 1);

    const auto euler = im::bweuler_2d(mref(bw, 6, 6), 8);
    CHECK(euler.is_ok());
    CHECK_NEAR(euler.value(), 2.0, 1e-12);

    keel::Array<f64> dist(36, 0.0);
    CHECK(im::bwdist_euclidean_2d(mref(bw, 6, 6), mmref(dist, 6, 6)).is_ok());
    CHECK_NEAR(dist[0], keel::sqrt(2.0), 1e-12);
    CHECK_NEAR(dist[1 * 6 + 1], 0.0, 1e-12);

    const auto bnd = im::bwboundaries_2d(mref(bw, 6, 6), 8, mmref(labels, 6, 6));
    CHECK(bnd.is_ok());
    CHECK(bnd.value().num_labels == 2);
    CHECK(bnd.value().offsets.size() == 3);
    CHECK(bnd.value().offsets[1] - bnd.value().offsets[0] == 9);
    CHECK(bnd.value().offsets[2] - bnd.value().offsets[1] == 1);

    const auto props_res = im::region_props_2d(
        mref(labels, 6, 6), num_k,
        im::RegionPropFlags::Ellipse | im::RegionPropFlags::Perimeter);
    CHECK(props_res.is_ok());
    const auto& props = props_res.value();
    CHECK(props.size() == 2);
    CHECK(props[0].area == 9);
    CHECK_NEAR(props[0].centroid_x, 2.0, 1e-12);
    CHECK_NEAR(props[0].centroid_y, 2.0, 1e-12);
    CHECK_NEAR(props[0].extent, 1.0, 1e-12);
    CHECK(props[0].perimeter > 7.0);

    // Component attributes (ConvexArea, Solidity, FilledArea)
    const i32 prs[9] = {1, 2, 3, 1, 2, 3, 1, 2, 3};
    const i32 pcs[9] = {1, 1, 1, 2, 2, 2, 3, 3, 3};
    const usize offs[2] = {0, 9};
    f64 attr_out[1] = {0.0};
    CHECK(im::region_component_attrs(prs, pcs, offs, 6, 6, 8, im::RegionAttr::ConvexArea, {},
                                     attr_out)
              .is_ok());
    CHECK_NEAR(attr_out[0], 9.0, 1e-12);
    CHECK(im::region_component_attrs(prs, pcs, offs, 6, 6, 8, im::RegionAttr::Solidity, {},
                                     attr_out)
              .is_ok());
    CHECK_NEAR(attr_out[0], 1.0, 1e-12);

    // Freeman chain code on a 2x2 closed loop
    const f64 fr[4] = {1.0, 1.0, 2.0, 2.0};
    const f64 fc[4] = {1.0, 2.0, 2.0, 1.0};
    const auto cc_res = im::freeman_chain_code(fr, fc);
    CHECK(cc_res.is_ok());
    CHECK(cc_res.value().fcc.size() == 4);
    CHECK_NEAR(cc_res.value().fcc[0], 0.0, 1e-12);
    CHECK_NEAR(cc_res.value().fcc[1], 6.0, 1e-12);
}

void test_features_and_segment() {
    // 1. 2D gradient + edge (Sobel & Canny) + cornermetric + corner_peaks
    keel::Array<f64> img(16 * 16, 0.0);
    for (usize c = 4; c <= 11; ++c) {
        for (usize r = 4; r <= 11; ++r) {
            img[c * 16 + r] = 1.0;
        }
    }
    keel::Array<f64> gx(16 * 16, 0.0), gy(16 * 16, 0.0);
    CHECK(im::imgradientxy_2d(mref(img, 16, 16), im::GradientMethod::Sobel, mmref(gx, 16, 16),
                              mmref(gy, 16, 16))
              .is_ok());
    CHECK(gx[4 * 16 + 8] > 0.0);
    CHECK(gy[8 * 16 + 4] > 0.0);

    keel::Array<u8> edges(16 * 16, u8{0});
    CHECK(im::edge_2d(mref(img, 16, 16), im::EdgeMethod::Canny, keel::kNaN, mmref(edges, 16, 16))
              .is_ok());
    usize edge_cnt = 0;
    for (usize i = 0; i < edges.size(); ++i) edge_cnt += edges[i];
    CHECK(edge_cnt > 10);

    keel::Array<f64> cm(16 * 16, 0.0);
    CHECK(im::cornermetric_2d(mref(img, 16, 16), im::CornerMethod::Harris, 0.04, {},
                              mmref(cm, 16, 16))
              .is_ok());
    const auto cpeaks = im::corner_peaks_2d(mref(cm, 16, 16), 10, 0.01);
    CHECK(cpeaks.is_ok());
    CHECK(cpeaks.value().size() >= 4);

    // 2. Hough line detection on a horizontal line
    keel::Array<u8> line_bw(20 * 20, u8{0});
    for (usize c = 2; c <= 17; ++c) line_bw[c * 20 + 10] = 1;
    keel::Array<f64> thetas;
    for (i32 t = -90; t <= 89; ++t) thetas.push_back(keel::as<f64>(t));
    const auto h_res = im::hough_2d(mref(line_bw, 20, 20), 1.0, thetas.as_ref());
    CHECK(h_res.is_ok());
    const auto hpeaks = im::houghpeaks_2d(h_res.value().view(), 1, -1.0, 0, 0, thetas.as_ref());
    CHECK(hpeaks.is_ok() && hpeaks.value().size() == 1);
    const auto hlines = im::houghlines_2d(mref(line_bw, 20, 20), thetas.as_ref(),
                                          h_res.value().rho.as_ref(), hpeaks.value().as_ref(), 5.0,
                                          5.0);
    CHECK(hlines.is_ok() && hlines.value().size() == 1);

    // 3. imfindcircles_2d on a Gaussian-smoothed bright disk of radius 15 centered at (29, 24)
    keel::Array<f64> circ_raw(60 * 60, 0.0), circ(60 * 60, 0.0);
    for (usize c = 0; c < 60; ++c) {
        for (usize r = 0; r < 60; ++r) {
            const f64 dx = keel::as<f64>(c) - 29.0;
            const f64 dy = keel::as<f64>(r) - 24.0;
            if (dx * dx + dy * dy <= 225.0) circ_raw[c * 60 + r] = 1.0;
        }
    }
    const auto gk = im::fspecial_gaussian(5, 5, 1.5);
    CHECK(gk.is_ok());
    CHECK(im::imfilter_2d(mref(circ_raw, 60, 60), gk.value().view(),
                          im::ImfilterOptions{.boundary = im::PadMode::Replicate},
                          mmref(circ, 60, 60))
              .is_ok());
    const auto circles_res = im::imfindcircles_2d(mref(circ, 60, 60), 10.0, 20.0);
    CHECK(circles_res.is_ok());
    const auto& circles = circles_res.value();
    CHECK(circles.size() == 1);
    if (!circles.empty()) {
        CHECK_NEAR(circles[0].center_x, 29.0, 0.5);
        CHECK_NEAR(circles[0].center_y, 24.0, 0.5);
        CHECK_NEAR(circles[0].radius, 15.0, 0.5);
    }

    // 4. Segmentation: dice/jaccard, regionfill, 0-based poly2mask, graydist, reducepoly, watershed
    const u8 ma[4] = {1, 1, 0, 0};
    const u8 mb[4] = {1, 0, 1, 0};
    CHECK_NEAR(im::dice_coeff(ma, mb).value(), 0.5, 1e-12);
    CHECK_NEAR(im::jaccard_index(ma, mb).value(), 1.0 / 3.0, 1e-12);
    CHECK(im::dice_coeff(ArrayRef<u8>(ma, 3), ArrayRef<u8>(mb, 4)).error().code ==
          ErrorCode::InvalidArgument);

    keel::Array<f64> hole_img(5 * 5, 10.0), hole_out(5 * 5, 0.0);
    hole_img[2 * 5 + 2] = 0.0;
    keel::Array<u8> hole_mask(5 * 5, u8{0});
    hole_mask[2 * 5 + 2] = 1;
    CHECK(im::regionfill_2d(mref(hole_img, 5, 5), mref(hole_mask, 5, 5), mmref(hole_out, 5, 5))
              .is_ok());
    CHECK_NEAR(hole_out[2 * 5 + 2], 10.0, 1e-10);

    // 0-based polygon vertices [1, 4] x [1, 4] on 6x6 image
    const f64 px[4] = {1.0, 4.0, 4.0, 1.0};
    const f64 py[4] = {1.0, 1.0, 4.0, 4.0};
    keel::Array<u8> pmask(6 * 6, u8{0});
    CHECK(im::poly2mask_2d(px, py, mmref(pmask, 6, 6)).is_ok());
    CHECK(pmask[3 * 6 + 3] == 1);
    CHECK(pmask[1 * 6 + 1] == 0);
    CHECK(pmask[0] == 0);

    keel::Array<f64> gimg(5 * 5, 1.0), gdist(5 * 5, 0.0);
    const usize seeds[1] = {0};
    CHECK(im::graydist_2d(mref(gimg, 5, 5), seeds, im::GeodesicMetric::Cityblock,
                          mmref(gdist, 5, 5))
              .is_ok());
    CHECK_NEAR(gdist[4 * 5 + 4], 8.0, 1e-12);

    const f64 rpx[5] = {0.0, 1.0, 2.0, 3.0, 4.0};
    const f64 rpy[5] = {0.0, 0.01, 0.0, -0.01, 0.0};
    const auto kept = im::reducepoly(rpx, rpy, 0.05);
    CHECK(kept.is_ok() && kept.value().size() == 2);

    keel::Array<f64> ws_in(7 * 7, 10.0);
    ws_in[1 * 7 + 3] = 0.0;
    ws_in[5 * 7 + 3] = 0.0;
    keel::Array<i32> ws_lab(7 * 7, i32{0});
    const auto nbasins = im::watershed_2d(mref(ws_in, 7, 7), 8, mmref(ws_lab, 7, 7));
    CHECK(nbasins.is_ok() && nbasins.value() == 2);
    keel::Array<u8> ws_bnd(7 * 7, u8{0});
    CHECK(im::boundarymask_2d(mref(ws_lab, 7, 7), 8, mmref(ws_bnd, 7, 7)).is_ok());

    // 5. Wide-RGB BT.2020 / BT.2100 + palette helpers
    const u16 wr[2] = {64, 940};
    const u16 wg[2] = {64, 500};
    const u16 wb[2] = {64, 200};
    u16 wy[2] = {}, wcb[2] = {}, wcr[2] = {}, rr[2] = {}, rg[2] = {}, rb[2] = {};
    CHECK(im::rgbwide_to_ycbcr_planar(wr, wg, wb, 10, wy, wcb, wcr).is_ok());
    CHECK(im::ycbcr_to_rgbwide_planar(wy, wcb, wcr, 10, rr, rg, rb).is_ok());
    CHECK(rr[0] == 64 && rg[0] == 64 && rb[0] == 64);
    CHECK(keel::abs(keel::as<i32>(rr[1]) - 940) <= 2);

    const f64 wrd[2] = {64.0, 940.0};
    const f64 wgd[2] = {64.0, 500.0};
    const f64 wbd[2] = {64.0, 200.0};
    f64 wx[2] = {}, wy2[2] = {}, wz[2] = {};
    CHECK(im::rgbwide_to_xyz_planar(wrd, wgd, wbd, 10, im::WideColorSpace::Bt2020, wx, wy2, wz)
              .is_ok());
    CHECK(im::xyz_to_rgbwide_planar(wx, wy2, wz, 10, im::WideColorSpace::Bt2020, rr, rg, rb)
              .is_ok());
    CHECK(rr[0] == 64 && rr[1] == 940 && rg[1] == 500 && rb[1] == 200);

    const f64 cmr[3] = {1.0, 0.0, 1.0};
    const f64 cmg[3] = {0.0, 1.0, 0.0};
    const f64 cmb[3] = {0.0, 0.0, 0.0};
    const usize idx_in[3] = {0, 1, 2};
    usize idx_out[3] = {};
    const auto cmap_u = im::colormap_unique(idx_in, cmr, cmg, cmb, idx_out);
    CHECK(cmap_u.is_ok());
    CHECK(cmap_u.value().r.size() == 2);
    CHECK(idx_out[0] == idx_out[2]);
}

void test_hardening_regressions() {
    const f64 qnan = Limits<f64>::quiet_nan();
    const f64 inf = Limits<f64>::infinity();

    // 1. demosaic_mhc on minimal 2x2 image must not OOB-read in mirror1
    {
        const f64 m2[4] = {10.0, 20.0, 30.0, 40.0};
        f64 r[4]{}, g[4]{}, b[4]{};
        CHECK(im::demosaic_mhc(mref(m2, 2, 2), im::BayerPattern::Rggb, 255.0, mmref(r, 2, 2),
                               mmref(g, 2, 2), mmref(b, 2, 2))
                  .is_ok());
        for (usize i = 0; i < 4; ++i) {
            CHECK(keel::is_finite(r[i]) && keel::is_finite(g[i]) && keel::is_finite(b[i]));
        }
        CHECK(im::demosaic_mhc(mref(m2, 2, 2), im::BayerPattern::Rggb, qnan, mmref(r, 2, 2),
                               mmref(g, 2, 2), mmref(b, 2, 2))
                  .code == ErrorCode::InvalidArgument);
    }

    // 2. imregionalmax_2d / imregionalmin_2d on [0, 1] floating-point image
    {
        const f64 f[9] = {0.2, 0.3, 0.1, 0.5, 0.9, 0.2, 0.8, 0.4, 0.3};
        u8 rmax[9]{};
        u8 rmin[9]{};
        CHECK(im::imregionalmax_2d(mref(f, 3, 3), 8, mmref(rmax, 3, 3)).is_ok());
        usize max_cnt = 0;
        for (usize i = 0; i < 9; ++i) max_cnt += rmax[i];
        CHECK(max_cnt == 1 && rmax[4] == 1);

        CHECK(im::imregionalmin_2d(mref(f, 3, 3), 8, mmref(rmin, 3, 3)).is_ok());
        CHECK(rmin[2] == 1);
        CHECK(rmin[4] == 0);
    }

    // 3. imfilter_2d full corr vs conv and replicate border parity
    {
        const f64 x[9] = {1, 4, 7, 2, 5, 8, 3, 6, 9};
        const f64 k[4] = {1, 3, 2, 4};
        f64 fc[16]{}, fv[16]{}, fr[16]{};
        CHECK(im::imfilter_2d(mref(x, 3, 3), mref(k, 2, 2),
                              im::ImfilterOptions{im::PadMode::Constant, 0.0, true, false},
                              mmref(fc, 4, 4))
                  .is_ok());
        CHECK(im::imfilter_2d(mref(x, 3, 3), mref(k, 2, 2),
                              im::ImfilterOptions{im::PadMode::Constant, 0.0, true, true},
                              mmref(fv, 4, 4))
                  .is_ok());
        CHECK(im::imfilter_2d(mref(x, 3, 3), mref(k, 2, 2),
                              im::ImfilterOptions{im::PadMode::Replicate, 0.0, true, false},
                              mmref(fr, 4, 4))
                  .is_ok());
        CHECK_NEAR(fc[0], 4.0, 1e-12);
        CHECK_NEAR(fv[0], 1.0, 1e-12);
        CHECK_NEAR(fr[0], 10.0, 1e-12);
        CHECK(im::imfilter_2d(mref(x, 3, 3), MatRef<f64>{}, im::ImfilterOptions{}, mmref(fc, 3, 3))
                  .code == ErrorCode::InvalidArgument);
    }

    // 4. fsamp2 complex preserves full complex IFFT cross terms
    {
        const c64 hd[9] = {
            c64(1.0, 1.0), c64(4.0, 0.0),  c64(7.0, 0.0), c64(2.0, 0.0), c64(5.0, -2.0),
            c64(8.0, 0.0), c64(3.0, 0.0),  c64(6.0, 0.0), c64(9.0, 0.0),
        };
        c64 out[9]{};
        CHECK(im::fsamp2(mref(hd, 3, 3), mmref(out, 3, 3)).is_ok());
        CHECK_NEAR(out[4].real(), 5.0, 1e-12);
        CHECK_NEAR(out[4].imag(), -1.0 / 9.0, 1e-12);
        CHECK_NEAR(out[0].real(), -0.0962250448649376, 1e-12);
        CHECK_NEAR(out[0].imag(), -0.277777777777778, 1e-12);
    }

    // 5. imgradientxy_2d central border differences
    {
        const f64 a[12] = {1, 2, 3, 4, 5, 6, 9, 10, 11, 16, 17, 18};
        f64 gx[12]{}, gy[12]{};
        CHECK(im::imgradientxy_2d(mref(a, 3, 4), im::GradientMethod::Central, mmref(gx, 3, 4),
                                  mmref(gy, 3, 4))
                  .is_ok());
        CHECK_NEAR(gx[0], 3.0, 1e-12);
        CHECK_NEAR(gx[3], 4.0, 1e-12);
        CHECK_NEAR(gx[6], 6.0, 1e-12);
        CHECK_NEAR(gx[9], 7.0, 1e-12);
    }

    // 6. gradientweight_2d with anisotropic sigma_x != sigma_y
    {
        keel::Array<f64> g(8 * 8, 0.0);
        for (usize c = 0; c < 8; ++c) {
            for (usize r = 0; r < 8; ++r) {
                g[c * 8 + r] = as<f64>(r) * 0.1 + as<f64>(c) * 0.05;
            }
        }
        keel::Array<f64> w1(8 * 8, 0.0);
        CHECK(im::gradientweight_2d(mref(g, 8, 8), 2.5, 0.5, 1.5, 0.05, mmref(w1, 8, 8)).is_ok());
        for (usize i = 0; i < 64; ++i) {
            CHECK(keel::is_finite(w1[i]) && w1[i] >= 1e-3 && w1[i] <= 1.0);
        }
    }

    // 7. wcodemat multi-page row/col encoding (0-based 0..nb-1)
    {
        f64 x[8] = {1, 2, 3, 4, 10, 20, 30, 40};
        f64 out[8]{};
        CHECK(im::wcodemat(vref(x, 2, 2, 2), 16, im::WcodematMode::Row, false, mvref(out, 2, 2, 2))
                  .is_ok());
        CHECK_NEAR(out[4], 0.0, 1e-12);
        CHECK_NEAR(out[6], 15.0, 1e-12);
        CHECK(im::wcodemat(vref(x, 2, 2, 2), 16, im::WcodematMode::Col, false, mvref(out, 2, 2, 2))
                  .is_ok());
        CHECK_NEAR(out[4], 0.0, 1e-12);
        CHECK_NEAR(out[5], 15.0, 1e-12);
    }

    // 8. clahe_2d with clip_limit == 0.0 must terminate cleanly
    {
        keel::Array<f64> in(16 * 16, 0.5);
        in[0] = 0.0;
        in[1] = 1.0;
        keel::Array<f64> out(16 * 16, 0.0);
        im::ClaheOptions copts{};
        copts.num_tiles_r = 2;
        copts.num_tiles_c = 2;
        copts.clip_limit = 0.0;
        copts.nbins = 64;
        CHECK(im::clahe_2d(mref(in, 16, 16), copts, mmref(out, 16, 16)).is_ok());
        for (usize i = 0; i < 256; ++i) CHECK(keel::is_finite(out[i]));
        copts.clip_limit = 0.01;
        copts.distribution = im::ClaheDistribution::Rayleigh;
        copts.alpha = 0.0;
        CHECK(im::clahe_2d(mref(in, 16, 16), copts, mmref(out, 16, 16)).code ==
              ErrorCode::InvalidArgument);
    }

    // 9. In-place aliasing safety (fibermetric_2d, morph_erode, medfilt2)
    {
        keel::Array<f64> fb(16 * 16, 0.0);
        for (usize c = 0; c < 16; ++c) fb[c * 16 + 8] = 1.0;
        keel::Array<f64> fb_ref(16 * 16, 0.0);
        const f64 thick[1] = {4.0};
        CHECK(im::fibermetric_2d(mref(fb, 16, 16), thick, 0.5, true, mmref(fb_ref, 16, 16))
                  .is_ok());
        CHECK(im::fibermetric_2d(mref(fb, 16, 16), thick, 0.5, true, mmref(fb, 16, 16)).is_ok());
        for (usize i = 0; i < 256; ++i) CHECK_NEAR(fb[i], fb_ref[i], 1e-15);

        u8 mu[9] = {10, 20, 30, 40, 50, 60, 70, 80, 90};
        u8 mu_ref[9]{};
        const u8 se[9] = {1, 1, 1, 1, 1, 1, 1, 1, 1};
        CHECK(im::morph_erode(mref(mu, 3, 3), mref(se, 3, 3), mmref(mu_ref, 3, 3)).is_ok());
        CHECK(im::morph_erode(mref(mu, 3, 3), mref(se, 3, 3), mmref(mu, 3, 3)).is_ok());
        for (usize i = 0; i < 9; ++i) CHECK(mu[i] == mu_ref[i]);

        f64 mf[9] = {1, 9, 2, 8, 3, 7, 4, 6, 5};
        f64 mf_ref[9]{};
        CHECK(im::medfilt2(mref(mf, 3, 3), 3, 3, mmref(mf_ref, 3, 3)).is_ok());
        CHECK(im::medfilt2(mref(mf, 3, 3), 3, 3, mmref(mf, 3, 3)).is_ok());
        for (usize i = 0; i < 9; ++i) CHECK_NEAR(mf[i], mf_ref[i], 1e-15);
    }

    // 10. NaN / negative / degenerate input guards
    {
        const im::Color3 nan_hsv = im::rgb_to_hsv(qnan, 0.5, 0.5);
        CHECK(keel::is_nan(nan_hsv.c0));
        const im::Color3 nan_rgb = im::hsv_to_rgb(inf, 0.5, 0.5);
        CHECK(keel::is_nan(nan_rgb.c0));

        // padarray 1-page constant padding along 3rd dim
        const f64 p1[4] = {1, 2, 3, 4};
        f64 pout[12]{};
        CHECK(im::padarray(vref(p1, 2, 2, 1), 0, 0, 0, 0, 1, 1, im::PadMode::Constant, 7.0,
                           mvref(pout, 2, 2, 3))
                  .is_ok());
        CHECK_NEAR(pout[0], 7.0, 1e-12);
        CHECK_NEAR(pout[4], 1.0, 1e-12);
        CHECK_NEAR(pout[8], 7.0, 1e-12);

        // graydist rejects negative weights
        const f64 neg_img[4] = {1.0, -0.5, 1.0, 1.0};
        f64 gd[4]{};
        const usize s0[1] = {0};
        CHECK(im::graydist_2d(mref(neg_img, 2, 2), s0, im::GeodesicMetric::Cityblock,
                              mmref(gd, 2, 2))
                  .code == ErrorCode::InvalidArgument);

        // grayconnected rejects NaN tol and skips NaN neighbors
        const f64 nan_img[4] = {0.5, qnan, 0.5, 0.5};
        u8 gc[4]{};
        CHECK(im::grayconnected_2d(mref(nan_img, 2, 2), 0, 0, qnan, mmref(gc, 2, 2)).code ==
              ErrorCode::InvalidArgument);
        CHECK(im::grayconnected_2d(mref(nan_img, 2, 2), 0, 0, 0.1, mmref(gc, 2, 2)).is_ok());
        CHECK(gc[0] == 1 && gc[1] == 0 && gc[2] == 1);

        // reducepoly rejects NaN tol & runs iteratively on long polyline
        keel::Array<f64> rx(4096, 0.0), ry(4096, 0.0);
        for (usize i = 0; i < 4096; ++i) {
            rx[i] = as<f64>(i);
            ry[i] = keel::sin(as<f64>(i) * 0.01);
        }
        CHECK(im::reducepoly(rx.as_ref(), ry.as_ref(), qnan).error().code ==
              ErrorCode::InvalidArgument);
        const auto kept = im::reducepoly(rx.as_ref(), ry.as_ref(), 0.01);
        CHECK(kept.is_ok());
        CHECK(kept.value().size() >= 2 && kept.value()[0] == 0 && kept.value().back() == 4095);

        // graycomatrix handles huge/Inf values without UB
        const f64 huge[4] = {-inf, 0.5, 1e200, inf};
        f64 glcm[16]{};
        CHECK(im::graycomatrix(mref(huge, 2, 2), 4, 0, 1, 0.0, 1.0, false, mmref(glcm, 4, 4))
                  .is_ok());

        // morph_erode(f64) preserves NaN when all covered pixels are NaN, ignores single NaN
        const f64 fnan[4] = {qnan, qnan, 2.0, 3.0};
        const u8 se1[1] = {1};
        f64 fe[4]{};
        CHECK(im::morph_erode(mref(fnan, 2, 2), mref(se1, 1, 1), mmref(fe, 2, 2)).is_ok());
        CHECK(keel::is_nan(fe[0]) && fe[2] == 2.0);

        // imnlmfilt_2d rejects dos == 0.0
        keel::Array<f64> nlm_in(21 * 21, 0.5), nlm_out(21 * 21, 0.0);
        CHECK(im::imnlmfilt_2d(mref(nlm_in, 21, 21), 0.0, 7, 3, mmref(nlm_out, 21, 21))
                  .error()
                  .code == ErrorCode::InvalidArgument);

        // region_component_attrs empty component & OOB bounds check
        const i32 pr[1] = {5};
        const i32 pc[1] = {0};
        const usize offs[3] = {0, 0, 1};
        const f64 mk[4] = {1, 2, 3, 4};
        f64 vals[2]{};
        CHECK(im::region_component_attrs(pr, pc, offs, 2, 2, 8, im::RegionAttr::MeanIntensity,
                                         mref(mk, 2, 2), vals)
                  .code == ErrorCode::InvalidArgument);

        // houghlines_2d rejects degenerate rho
        const u8 bw4[4] = {1, 1, 1, 1};
        const f64 th1[1] = {0.0};
        const f64 bad_rho[2] = {1.0, 1.0};
        const im::BoundaryPoint pk[1] = {{0, 0}};
        CHECK(im::houghlines_2d(mref(bw4, 2, 2), th1, bad_rho, pk, 5.0, 1.0).error().code ==
              ErrorCode::InvalidArgument);
    }
}

void test_simd_and_fast_paths() {
    // 1. rgb_to_gray_planar (u8, u16, i16, f32, f64) over SIMD + tail lengths
    {
        constexpr usize kN = 137;
        Array<u8> ru8(kN), gu8(kN), bu8(kN), ou8(kN);
        Array<u16> ru16(kN), gu16(kN), bu16(kN), ou16(kN);
        Array<i16> ri16(kN), gi16(kN), bi16(kN), oi16(kN);
        Array<f32> rf32(kN), gf32(kN), bf32(kN), of32(kN);
        Array<f64> rf64(kN), gf64(kN), bf64(kN), of64(kN);
        for (usize i = 0; i < kN; ++i) {
            ru8[i] = as<u8>((i * 37u + 11u) & 255u);
            gu8[i] = as<u8>((i * 73u + 53u) & 255u);
            bu8[i] = as<u8>((i * 19u + 97u) & 255u);

            ru16[i] = as<u16>((i * 997u + 13u) & 65535u);
            gu16[i] = as<u16>((i * 2011u + 29u) & 65535u);
            bu16[i] = as<u16>((i * 4093u + 41u) & 65535u);

            ri16[i] = as<i16>(as<i32>((i * 1777u) & 65535u) - 32768);
            gi16[i] = as<i16>(as<i32>((i * 3313u) & 65535u) - 32768);
            bi16[i] = as<i16>(as<i32>((i * 5107u) & 65535u) - 32768);

            rf64[i] = as<f64>(ru8[i]) / 255.0;
            gf64[i] = as<f64>(gu8[i]) / 255.0;
            bf64[i] = as<f64>(bu8[i]) / 255.0;
            rf32[i] = as<f32>(rf64[i]);
            gf32[i] = as<f32>(gf64[i]);
            bf32[i] = as<f32>(bf64[i]);
        }
        CHECK(im::rgb_to_gray_planar(ru8.as_ref(), gu8.as_ref(), bu8.as_ref(), ou8.as_mut_ref())
                  .is_ok());
        CHECK(im::rgb_to_gray_planar(ru16.as_ref(), gu16.as_ref(), bu16.as_ref(), ou16.as_mut_ref())
                  .is_ok());
        CHECK(im::rgb_to_gray_planar(ri16.as_ref(), gi16.as_ref(), bi16.as_ref(), oi16.as_mut_ref())
                  .is_ok());
        CHECK(im::rgb_to_gray_planar(rf32.as_ref(), gf32.as_ref(), bf32.as_ref(), of32.as_mut_ref())
                  .is_ok());
        CHECK(im::rgb_to_gray_planar(rf64.as_ref(), gf64.as_ref(), bf64.as_ref(), of64.as_mut_ref())
                  .is_ok());

        for (usize i = 0; i < kN; ++i) {
            const u8 exp_u8 = as<u8>(keel::clamp(
                keel::round(im::rgb_to_gray(as<f64>(ru8[i]), as<f64>(gu8[i]), as<f64>(bu8[i]))),
                0.0, 255.0));
            CHECK(ou8[i] == exp_u8);
            const u16 exp_u16 = as<u16>(keel::clamp(
                keel::round(im::rgb_to_gray(as<f64>(ru16[i]), as<f64>(gu16[i]), as<f64>(bu16[i]))),
                0.0, 65535.0));
            CHECK(keel::abs(as<i32>(ou16[i]) - as<i32>(exp_u16)) <= 1);
            const i16 exp_i16 = as<i16>(keel::clamp(
                keel::round(im::rgb_to_gray(as<f64>(ri16[i]), as<f64>(gi16[i]), as<f64>(bi16[i]))),
                -32768.0, 32767.0));
            CHECK(keel::abs(as<i32>(oi16[i]) - as<i32>(exp_i16)) <= 1);
            const f64 exp_f64 = im::rgb_to_gray(rf64[i], gf64[i], bf64[i]);
            CHECK_NEAR(of64[i], exp_f64, 1e-12);
            CHECK_NEAR(as<f64>(of32[i]), exp_f64, 1e-5);
        }
    }

    // 2. Bit-packed morph_erode_binary / morph_dilate_binary vs morph_erode / morph_dilate
    {
        constexpr usize kH = 73;
        constexpr usize kW = 91;
        Array<u8> bw(kH * kW, u8{0});
        for (usize i = 0; i < kH * kW; ++i) {
            const u32 h = as<u32>((i * 2654435761u) >> 24);
            bw[i] = ((h % 5u) == 0u || (i % 29u) == 0u) ? u8{1} : u8{0};
        }

        const im::StrelMask ses[3] = {
            im::strel_disk(5.0).value(),
            im::strel_square(3).value(),
            im::strel_line(9.0, 35.0).value(),
        };
        for (const im::StrelMask& se : ses) {
            Array<u8> er_ref(kH * kW, u8{0}), er_bin(kH * kW, u8{0});
            Array<u8> di_ref(kH * kW, u8{0}), di_bin(kH * kW, u8{0});
            CHECK(im::morph_erode(mref(bw, kH, kW), se.view(), mmref(er_ref, kH, kW)).is_ok());
            CHECK(im::morph_erode_binary(mref(bw, kH, kW), se.view(), mmref(er_bin, kH, kW))
                      .is_ok());
            CHECK(im::morph_dilate(mref(bw, kH, kW), se.view(), mmref(di_ref, kH, kW)).is_ok());
            CHECK(im::morph_dilate_binary(mref(bw, kH, kW), se.view(), mmref(di_bin, kH, kW))
                      .is_ok());
            for (usize i = 0; i < kH * kW; ++i) {
                CHECK(er_bin[i] == er_ref[i]);
                CHECK(di_bin[i] == di_ref[i]);
            }
        }

        // Hollow SE fallback + in-place safety
        const u8 hollow[9] = {1, 1, 1, 1, 0, 1, 1, 1, 1};
        Array<u8> h_ref(kH * kW, u8{0}), h_bin = bw.clone();
        CHECK(im::morph_dilate(mref(bw, kH, kW), mref(hollow, 3, 3), mmref(h_ref, kH, kW)).is_ok());
        CHECK(im::morph_dilate_binary(mref(h_bin, kH, kW), mref(hollow, 3, 3),
                                      mmref(h_bin, kH, kW))
                  .is_ok());
        for (usize i = 0; i < kH * kW; ++i) {
            CHECK(h_bin[i] == h_ref[i]);
        }
    }

    // 3. imfill_holes(MatRef<u8>) conn 4 / 8, in-place, and nested ring
    {
        const u8 small5[5] = {0, 1, 0, 1, 0};
        u8 small_out[5]{};
        CHECK(im::imfill_holes(mref(small5, 1, 5), 8, mmref(small_out, 1, 5)).is_ok());
        for (usize i = 0; i < 5; ++i) {
            CHECK(small_out[i] == small5[i]);
        }

        constexpr usize kS = 11;
        Array<u8> ring(kS * kS, u8{0});
        for (usize c = 1; c + 1 < kS; ++c) {
            for (usize r = 1; r + 1 < kS; ++r) {
                if (c == 1 || c + 2 == kS || r == 1 || r + 2 == kS) {
                    ring[c * kS + r] = u8{1};
                }
            }
        }
        ring[5 * kS + 5] = u8{1};
        Array<u8> filled = ring.clone();
        CHECK(im::imfill_holes(mref(filled, kS, kS), 4, mmref(filled, kS, kS)).is_ok());
        for (usize c = 1; c + 1 < kS; ++c) {
            for (usize r = 1; r + 1 < kS; ++r) {
                CHECK(filled[c * kS + r] == u8{1});
            }
        }
    }

    // 4. Column-run CCL, bwareaopen, bwperim, bwdist, region_props_bw_2d
    {
        constexpr usize kH = 67;
        constexpr usize kW = 83;
        Array<u8> bw(kH * kW, u8{0});
        for (usize c = 5; c < 20; ++c) {
            for (usize r = 8; r < 30; ++r) {
                if ((c + r) % 7 != 0) bw[c * kH + r] = u8{1};
            }
        }
        for (usize c = 35; c < 60; ++c) {
            for (usize r = 20; r < 55; ++r) {
                if ((c - 47) * (c - 47) + (r - 37) * (r - 37) <= 180) {
                    bw[c * kH + r] = u8{1};
                }
            }
        }
        bw[75 * kH + 2] = u8{1};

        Array<i32> labels(kH * kW, 0);
        const i32 k_cnt =
            im::bwlabel_2d(mref(bw, kH, kW), 8, mmref(labels, kH, kW)).value();
        CHECK(k_cnt >= 2);

        const auto props_lbl =
            im::region_props_2d(mref(labels, kH, kW), k_cnt,
                                im::RegionPropFlags::Basic | im::RegionPropFlags::Ellipse |
                                    im::RegionPropFlags::Perimeter)
                .value();
        const auto props_bw_ell =
            im::region_props_bw_2d(mref(bw, kH, kW), 8,
                                   im::RegionPropFlags::Basic | im::RegionPropFlags::Ellipse)
                .value();
        const auto props_bw_all =
            im::region_props_bw_2d(mref(bw, kH, kW), 8,
                                   im::RegionPropFlags::Basic | im::RegionPropFlags::Ellipse |
                                       im::RegionPropFlags::Perimeter)
                .value();
        const auto runs_res = im::bw_column_runs_2d(mref(bw, kH, kW), 8).value();
        const auto props_runs_res =
            im::region_props_bw_runs_2d(mref(bw, kH, kW), 8,
                                        im::RegionPropFlags::Basic | im::RegionPropFlags::Ellipse |
                                            im::RegionPropFlags::Perimeter)
                .value();
        CHECK(runs_res.num_labels == k_cnt);
        CHECK(props_runs_res.props.size() == props_lbl.size());
        CHECK(props_runs_res.runs.size() == runs_res.runs.size());
        Array<i64> run_areas(as<usize>(k_cnt), i64{0});
        for (const auto& r : props_runs_res.runs) {
            CHECK(r.label >= 1 && r.label <= k_cnt);
            run_areas[as<usize>(r.label - 1)] += as<i64>(r.r1 - r.r0 + 1);
            for (i32 rr = r.r0; rr <= r.r1; ++rr) {
                CHECK(labels[as<usize>(r.c) * kH + as<usize>(rr)] == r.label);
            }
        }
        CHECK(props_bw_ell.size() == props_lbl.size());
        CHECK(props_bw_all.size() == props_lbl.size());
        for (usize k = 0; k < props_lbl.size(); ++k) {
            CHECK(run_areas[k] == props_lbl[k].area);
            CHECK(props_runs_res.props[k].area == props_lbl[k].area);
            CHECK_NEAR(props_runs_res.props[k].perimeter, props_lbl[k].perimeter, 1e-12);
            CHECK(props_bw_ell[k].area == props_lbl[k].area);
            CHECK_NEAR(props_bw_ell[k].centroid_x, props_lbl[k].centroid_x, 1e-12);
            CHECK_NEAR(props_bw_ell[k].centroid_y, props_lbl[k].centroid_y, 1e-12);
            CHECK(props_bw_ell[k].min_col == props_lbl[k].min_col);
            CHECK(props_bw_ell[k].max_col == props_lbl[k].max_col);
            CHECK(props_bw_ell[k].min_row == props_lbl[k].min_row);
            CHECK(props_bw_ell[k].max_row == props_lbl[k].max_row);
            CHECK_NEAR(props_bw_ell[k].major_axis_length, props_lbl[k].major_axis_length, 1e-11);
            CHECK_NEAR(props_bw_ell[k].minor_axis_length, props_lbl[k].minor_axis_length, 1e-11);
            CHECK_NEAR(props_bw_ell[k].eccentricity, props_lbl[k].eccentricity, 1e-12);
            CHECK_NEAR(props_bw_ell[k].orientation_deg, props_lbl[k].orientation_deg, 1e-11);
            CHECK_NEAR(props_bw_all[k].perimeter, props_lbl[k].perimeter, 1e-12);
        }

        Array<u8> ao(kH * kW, u8{0});
        CHECK(im::bwareaopen_2d(mref(bw, kH, kW), 10, 8, mmref(ao, kH, kW)).is_ok());
        CHECK(ao[75 * kH + 2] == u8{0});
        CHECK(ao[47 * kH + 37] == u8{1});

        Array<u8> p4(kH * kW, u8{0}), p8(kH * kW, u8{0});
        CHECK(im::bwperim_2d(mref(bw, kH, kW), 4, mmref(p4, kH, kW)).is_ok());
        CHECK(im::bwperim_2d(mref(bw, kH, kW), 8, mmref(p8, kH, kW)).is_ok());
        CHECK(p4[47 * kH + 37] == u8{0});
        CHECK(p8[75 * kH + 2] == u8{1});

        Array<f64> dist(kH * kW, 0.0);
        CHECK(im::bwdist_euclidean_2d(mref(bw, kH, kW), mmref(dist, kH, kW)).is_ok());
        CHECK_NEAR(dist[75 * kH + 2], 0.0, 1e-12);
        CHECK_NEAR(dist[75 * kH + 5], 3.0, 1e-12);
    }

    // 5. edge_2d(MatRef<u8>) vs edge_2d(MatRef<f64>) for Canny & Sobel
    {
        constexpr usize kH = 83;
        constexpr usize kW = 97;
        Array<u8> img_u8(kH * kW, u8{0});
        Array<f64> img_f64(kH * kW, 0.0);
        for (usize c = 0; c < kW; ++c) {
            for (usize r = 0; r < kH; ++r) {
                const bool in_box = (c >= 20 && c <= 70 && r >= 15 && r <= 65);
                const u8 v = in_box ? u8{210} : u8{30};
                img_u8[c * kH + r] = v;
                img_f64[c * kH + r] = as<f64>(v);
            }
        }
        Array<u8> e_canny_u8(kH * kW, u8{0}), e_canny_f64(kH * kW, u8{0});
        Array<u8> e_sobel_u8(kH * kW, u8{0}), e_sobel_f64(kH * kW, u8{0});
        const f64 qnan = Limits<f64>::quiet_nan();
        CHECK(im::edge_2d(mref(img_u8, kH, kW), im::EdgeMethod::Canny, qnan,
                          mmref(e_canny_u8, kH, kW))
                  .is_ok());
        CHECK(im::edge_2d(mref(img_f64, kH, kW), im::EdgeMethod::Canny, qnan,
                          mmref(e_canny_f64, kH, kW))
                  .is_ok());
        CHECK(im::edge_2d(mref(img_u8, kH, kW), im::EdgeMethod::Sobel, qnan,
                          mmref(e_sobel_u8, kH, kW))
                  .is_ok());
        CHECK(im::edge_2d(mref(img_f64, kH, kW), im::EdgeMethod::Sobel, qnan,
                          mmref(e_sobel_f64, kH, kW))
                  .is_ok());
        usize canny_edges = 0;
        for (usize i = 0; i < kH * kW; ++i) {
            CHECK(e_canny_u8[i] == e_canny_f64[i]);
            CHECK(e_sobel_u8[i] == e_sobel_f64[i]);
            if (e_canny_u8[i] != u8{0}) ++canny_edges;
        }
        CHECK(canny_edges > usize{100});
    }

    // 6. corr2, multissim_2d/3d, generate_colormap, colorangle_rgb, im2col_sliding
    {
        const f64 a[4] = {1.0, 2.0, 3.0, 4.0};
        const f64 b[4] = {2.0, 4.0, 6.0, 8.0};
        CHECK_NEAR(im::corr2(a, b), 1.0, 1e-14);

        Array<f64> img2d(16 * 16, 0.5);
        const auto ms2 = im::multissim_2d(mref(img2d, 16, 16), mref(img2d, 16, 16), 3, {}, 1.5, 1.0);
        CHECK(ms2.is_ok());
        CHECK_NEAR(*ms2, 1.0, 1e-12);

        Array<f64> vol3d(8 * 8 * 8, 0.5);
        const auto ms3 = im::multissim_3d(VolRef<f64>(vol3d.as_ref(), 8u, 8u, 8u),
                                          VolRef<f64>(vol3d.as_ref(), 8u, 8u, 8u), 2, {}, 1.5, 1.0);
        CHECK(ms3.is_ok());
        CHECK_NEAR(*ms3, 1.0, 1e-12);

        f64 cmap[24]{};
        CHECK(im::generate_colormap(im::ColormapKind::Bone, mmref(cmap, 8, 3)).is_ok());
        CHECK_NEAR(cmap[7], 1.0, 1e-12);

        const f64 rgb1[3] = {1.0, 0.0, 0.0};
        const f64 rgb2[3] = {0.0, 1.0, 0.0};
        f64 ang[1]{};
        CHECK(im::colorangle_rgb(rgb1, rgb2, ang).is_ok());
        CHECK_NEAR(ang[0], 90.0, 1e-12);

        const f64 src6[6] = {1, 2, 3, 4, 5, 6}; // 3x2
        f64 cols4[4]{}; // 2x2 sliding -> 4x1? (3-2+1)*(2-2+1) = 2 cols of height 4 => 8
        f64 cols8[8]{};
        im::im2col_sliding(src6, cols8, 3u, 2u, 2u, 2u);
        keel::unused(cols4);
        CHECK_NEAR(cols8[0], 1.0, 1e-15);
        CHECK_NEAR(cols8[7], 6.0, 1e-15);
    }
}

void dump_ref_vec(const char* key, ArrayRef<f64> v) {
    keel::print("%s=", key);
    for (usize i = 0; i < v.size(); ++i) {
        if (i > 0) keel::print(",");
        keel::print("%.15g", v[i]);
    }
    keel::println("");
}

void dump_ref_u8(const char* key, ArrayRef<u8> v) {
    keel::print("%s=", key);
    for (usize i = 0; i < v.size(); ++i) {
        if (i > 0) keel::print(",");
        keel::print("%u", as<u32>(v[i]));
    }
    keel::println("");
}

void dump_reference_outputs() {
    // 1. Color conversions
    {
        const f64 r[3] = {0.2, 0.75, 0.9};
        const f64 g[3] = {0.5, 0.25, 0.1};
        const f64 b[3] = {0.8, 0.6, 0.3};
        f64 gr[3]{}, c0[3]{}, c1[3]{}, c2[3]{};
        keel::discard(im::rgb_to_gray_planar(r, g, b, gr));
        dump_ref_vec("rgb2gray", gr);

        keel::discard(im::rgb_to_hsv_planar(r, g, b, c0, c1, c2));
        f64 hsv_all[9] = {c0[0], c0[1], c0[2], c1[0], c1[1], c1[2], c2[0], c2[1], c2[2]};
        dump_ref_vec("rgb2hsv", hsv_all);

        f64 rr[3]{}, gg[3]{}, bb[3]{};
        keel::discard(im::hsv_to_rgb_planar(c0, c1, c2, rr, gg, bb));
        f64 hsv_rt[9] = {rr[0], rr[1], rr[2], gg[0], gg[1], gg[2], bb[0], bb[1], bb[2]};
        dump_ref_vec("hsv2rgb", hsv_rt);

        const im::Color3 yiq = im::rgb_to_ntsc(0.2, 0.5, 0.8);
        const f64 yiq_v[3] = {yiq.c0, yiq.c1, yiq.c2};
        dump_ref_vec("rgb2ntsc", yiq_v);
        const im::Color3 yiq_rgb = im::ntsc_to_rgb(0.5, 0.2, -0.1);
        const f64 yiq_rgb_v[3] = {yiq_rgb.c0, yiq_rgb.c1, yiq_rgb.c2};
        dump_ref_vec("ntsc2rgb", yiq_rgb_v);

        keel::discard(im::rgb_to_ycbcr_planar(r, g, b, c0, c1, c2));
        f64 ycbcr_all[9] = {c0[0], c0[1], c0[2], c1[0], c1[1], c1[2], c2[0], c2[1], c2[2]};
        dump_ref_vec("rgb2ycbcr", ycbcr_all);
        keel::discard(im::ycbcr_to_rgb_planar(c0, c1, c2, rr, gg, bb));
        f64 ycbcr_rt[9] = {rr[0], rr[1], rr[2], gg[0], gg[1], gg[2], bb[0], bb[1], bb[2]};
        dump_ref_vec("ycbcr2rgb", ycbcr_rt);

        keel::discard(im::rgb_to_xyz_planar(r, g, b, c0, c1, c2));
        f64 xyz_all[9] = {c0[0], c0[1], c0[2], c1[0], c1[1], c1[2], c2[0], c2[1], c2[2]};
        dump_ref_vec("rgb2xyz", xyz_all);

        keel::discard(im::rgb_to_lab_planar(r, g, b, c0, c1, c2));
        f64 lab_all[9] = {c0[0], c0[1], c0[2], c1[0], c1[1], c1[2], c2[0], c2[1], c2[2]};
        dump_ref_vec("rgb2lab", lab_all);
    }

    // 2. Quality metrics: mse, psnr, mean2, std2, ssim
    {
        keel::Array<f64> a(16 * 16, 0.0), b(16 * 16, 0.0);
        for (usize i = 0; i < 256; ++i) {
            a[i] = keel::sin(as<f64>(i + 1)) * 0.5 + 0.5;
            b[i] = a[i] * 0.9 + 0.05;
        }
        const f64 qv[5] = {
            im::mse(a.as_ref(), b.as_ref()).value(),
            im::psnr(a.as_ref(), b.as_ref(), 1.0).value(),
            im::mean2(a.as_ref()),
            im::std2(a.as_ref()),
            im::ssim(mref(a, 16, 16), mref(b, 16, 16), 1.0).value(),
        };
        dump_ref_vec("quality", qv);
    }

    // 3. Otsu threshold
    {
        const f64 hc[8] = {10, 40, 20, 2, 1, 15, 50, 12};
        const im::OtsuResult o = im::otsu_threshold(hc).value();
        const f64 ov[2] = {o.threshold, o.effectiveness};
        dump_ref_vec("otsu", ov);
    }

    // 4. Demosaic 6x6 RGGB
    {
        f64 m[36]{}, r[36]{}, g[36]{}, b[36]{};
        for (usize i = 0; i < 36; ++i) m[i] = as<f64>(i + 1) * 5.0;
        keel::discard(im::demosaic_mhc(mref(m, 6, 6), im::BayerPattern::Rggb, 255.0, mmref(r, 6, 6),
                                       mmref(g, 6, 6), mmref(b, 6, 6)));
        const f64 interior[6] = {r[14], r[21], g[14], g[21], b[14], b[21]};
        dump_ref_vec("demosaic_interior", interior);
    }

    // 5. Texture: graycomatrix + graycoprops
    {
        const f64 ti[16] = {0.0, 0.25, 0.5,  0.75, 0.25, 0.5, 0.75, 1.0,
                            0.5, 0.75, 1.0,  0.0,  0.75, 1.0, 0.0,  0.25};
        f64 glcm[16]{};
        keel::discard(im::graycomatrix(mref(ti, 4, 4), 4, 0, 1, 0.0, 1.0, false, mmref(glcm, 4, 4)));
        dump_ref_vec("glcm", glcm);
        const im::GlcmProps gp = im::graycoprops(mref(glcm, 4, 4)).value();
        const f64 gpv[4] = {gp.contrast, gp.correlation, gp.energy, gp.homogeneity};
        dump_ref_vec("glcm_props", gpv);
    }

    // 6. Chromadapt
    {
        const f64 r[3] = {0.3, 0.6, 0.8};
        const f64 g[3] = {0.4, 0.5, 0.2};
        const f64 b[3] = {0.5, 0.2, 0.7};
        f64 or1[3]{}, og1[3]{}, ob1[3]{};
        keel::discard(im::chromadapt_planar(r, g, b, im::Color3{0.8, 0.7, 0.6},
                                            im::ChromAdaptMethod::Bradford, im::RgbColorSpace::Srgb, or1,
                                            og1, ob1));
        const f64 ca1[9] = {or1[0], or1[1], or1[2], og1[0], og1[1], og1[2], ob1[0], ob1[1], ob1[2]};
        dump_ref_vec("chromadapt_bradford", ca1);
    }

    // 7. Illumination + imcolordiff
    {
        const f64 r[4] = {0.2, 0.6, 0.4, 0.8};
        const f64 g[4] = {0.1, 0.5, 0.3, 0.7};
        const f64 b[4] = {0.3, 0.7, 0.5, 0.9};
        const im::Color3 iw = im::illumwhite_planar(r, g, b, ByteRef{}, 0.0).value();
        const im::Color3 ig1 = im::illumgray_planar(r, g, b, ByteRef{}, 0.0, 0.0, 1.0).value();
        const im::Color3 ig2 = im::illumgray_planar(r, g, b, ByteRef{}, 0.0, 0.0, 2.0).value();
        const f64 ilv[9] = {iw.c0, iw.c1, iw.c2, ig1.c0, ig1.c1, ig1.c2, ig2.c0, ig2.c1, ig2.c2};
        dump_ref_vec("illum", ilv);

        const f64 de[3] = {
            im::delta_e_94(im::Color3{50.0, 20.0, 30.0}, im::Color3{55.0, 25.0, 22.0}),
            im::delta_e_2000(im::Color3{50.0, 20.0, 30.0}, im::Color3{55.0, 25.0, 22.0}),
            im::delta_e_2000(im::Color3{50.0, 20.0, 30.0}, im::Color3{55.0, 25.0, 22.0}, 1.0, 1.0,
                             1.0, 0.048, 0.014),
        };
        dump_ref_vec("colordiff", de);
    }

    // 8. Geometric: resize_2d, rotate_2d, pyramid
    {
        f64 g4[16]{};
        for (usize i = 0; i < 16; ++i) g4[i] = as<f64>(i + 1);
        f64 r_cub[36]{};
        keel::discard(im::resize_2d(mref(g4, 4, 4),
                                    im::Resize2DOptions{1.5, 1.5, im::ResizeKernel::Cubic, true},
                                    mmref(r_cub, 6, 6)));
        dump_ref_vec("resize_cubic", r_cub);

        const im::ImageDims2D dims = im::rotate_2d_dims(4, 4, 30.0, false);
        keel::Array<f64> rot(dims.height * dims.width, 0.0);
        keel::discard(im::rotate_2d(mref(g4, 4, 4), 30.0, im::RotateInterp::Bilinear, false,
                                    mmref(rot, dims.height, dims.width)));
        dump_ref_vec("rotate_30_bilin", rot.as_ref());

        f64 pyr_r[4]{};
        keel::discard(im::pyramid_reduce_2d(mref(g4, 4, 4), mmref(pyr_r, 2, 2)));
        dump_ref_vec("pyr_reduce", pyr_r);
    }

    // 9. 2D FIR: fsamp2 (real & complex), ftrans2
    {
        const f64 hd_r[9] = {0, 0, 0, 0, 1, 0, 0, 0, 0};
        f64 fs_r[9]{};
        keel::discard(im::fsamp2(mref(hd_r, 3, 3), mmref(fs_r, 3, 3)));
        dump_ref_vec("fsamp2_real", fs_r);

        const c64 hd_c[9] = {
            c64(1.0, 1.0), c64(4.0, 0.0),  c64(7.0, 0.0), c64(2.0, 0.0), c64(5.0, -2.0),
            c64(8.0, 0.0), c64(3.0, 0.0),  c64(6.0, 0.0), c64(9.0, 0.0),
        };
        c64 fs_c[9]{};
        keel::discard(im::fsamp2(mref(hd_c, 3, 3), mmref(fs_c, 3, 3)));
        f64 fs_c_flat[18]{};
        for (usize i = 0; i < 9; ++i) {
            fs_c_flat[2 * i] = fs_c[i].real();
            fs_c_flat[2 * i + 1] = fs_c[i].imag();
        }
        dump_ref_vec("fsamp2_complex", fs_c_flat);

        const f64 b1[5] = {0.1, 0.2, 0.4, 0.2, 0.1};
        const auto ft = im::ftrans2(b1).value();
        dump_ref_vec("ftrans2", ft.data.as_ref());
    }

    // 10. Box / guided filter & contrast
    {
        f64 a[25]{};
        for (usize i = 0; i < 25; ++i) a[i] = as<f64>(i + 1) / 25.0;
        f64 bf[25]{}, gf[25]{};
        keel::discard(im::box_filter_2d_replicate(mref(a, 5, 5), 3, mmref(bf, 5, 5)));
        dump_ref_vec("imboxfilt", bf);
        keel::discard(im::guided_filter_gray(mref(a, 5, 5), {}, 3, 0.01, mmref(gf, 5, 5)));
        dump_ref_vec("imguidedfilter", gf);

        f64 sl[2]{};
        keel::discard(im::stretchlim_unit(mref(a, 25, 1), 65536, 0.01, 0.99, sl));
        dump_ref_vec("stretchlim", sl);

        f64 adj[25]{};
        keel::discard(im::imadjust_unit(a, 0.2, 0.8, 0.1, 0.9, 1.5, adj));
        dump_ref_vec("imadjust", adj);

        f64 mt2[2]{};
        const f64 mteff = im::multithresh_otsu(a, 2, false, mt2).value();
        const f64 mt_out[3] = {mt2[0], mt2[1], mteff};
        dump_ref_vec("multithresh2", mt_out);
    }

    // 11. Morphology
    {
        const f64 a[16] = {0.1, 0.4, 0.2, 0.3, 0.5, 0.9, 0.6, 0.2,
                           0.3, 0.7, 0.8, 0.4, 0.2, 0.3, 0.5, 0.1};
        const u8 se[9] = {0, 1, 0, 1, 1, 1, 0, 1, 0};
        f64 er[16]{}, di[16]{}, hm[16]{}, hmin[16]{};
        keel::discard(im::morph_erode(mref(a, 4, 4), mref(se, 3, 3), mmref(er, 4, 4)));
        keel::discard(im::morph_dilate(mref(a, 4, 4), mref(se, 3, 3), mmref(di, 4, 4)));
        dump_ref_vec("imerode_f64", er);
        dump_ref_vec("imdilate_f64", di);

        u8 rmax[16]{}, rmin[16]{};
        keel::discard(im::imregionalmax_2d(mref(a, 4, 4), 8, mmref(rmax, 4, 4)));
        keel::discard(im::imregionalmin_2d(mref(a, 4, 4), 8, mmref(rmin, 4, 4)));
        dump_ref_u8("imregionalmax", rmax);
        dump_ref_u8("imregionalmin", rmin);

        keel::discard(im::imhmax_2d(mref(a, 4, 4), 0.25, 8, mmref(hm, 4, 4)));
        keel::discard(im::imhmin_2d(mref(a, 4, 4), 0.25, 8, mmref(hmin, 4, 4)));
        dump_ref_vec("imhmax", hm);
        dump_ref_vec("imhmin", hmin);

        const u8 hole[25] = {
            0, 0, 0, 0, 0, 0, 1, 1, 1, 0, 0, 1, 0,
            1, 0, 0, 1, 1, 1, 0, 0, 0, 0, 0, 0,
        };
        u8 filled[25]{};
        keel::discard(im::imfill_holes(mref(hole, 5, 5), 4, mmref(filled, 5, 5)));
        dump_ref_u8("imfill_bin", filled);
    }

    // 12. Filters
    {
        const auto kg = im::fspecial_gaussian(5, 5, 1.2).value();
        const auto kl = im::fspecial_log(5, 5, 0.8).value();
        const auto kd = im::fspecial_disk(2.5).value();
        const auto km = im::fspecial_motion(7.0, 35.0).value();
        const auto ku = im::fspecial_unsharp(0.3).value();
        dump_ref_vec("fspecial_gauss", kg.data.as_ref());
        dump_ref_vec("fspecial_log", kl.data.as_ref());
        dump_ref_vec("fspecial_disk", kd.data.as_ref());
        dump_ref_vec("fspecial_motion", km.data.as_ref());
        dump_ref_vec("fspecial_unsharp", ku.data.as_ref());

        const f64 x[9] = {1, 4, 7, 2, 5, 8, 3, 6, 9};
        const f64 k[4] = {1, 3, 2, 4};
        f64 f_fc[16]{}, f_fv[16]{}, f_fr[16]{}, f_sc[9]{}, f_sv[9]{};
        keel::discard(im::imfilter_2d(mref(x, 3, 3), mref(k, 2, 2),
                                      im::ImfilterOptions{im::PadMode::Constant, 0.0, true, false},
                                      mmref(f_fc, 4, 4)));
        keel::discard(im::imfilter_2d(mref(x, 3, 3), mref(k, 2, 2),
                                      im::ImfilterOptions{im::PadMode::Constant, 0.0, true, true},
                                      mmref(f_fv, 4, 4)));
        keel::discard(im::imfilter_2d(mref(x, 3, 3), mref(k, 2, 2),
                                      im::ImfilterOptions{im::PadMode::Replicate, 0.0, true, false},
                                      mmref(f_fr, 4, 4)));
        keel::discard(im::imfilter_2d(mref(x, 3, 3), mref(k, 2, 2),
                                      im::ImfilterOptions{im::PadMode::Constant, 0.0, false, false},
                                      mmref(f_sc, 3, 3)));
        keel::discard(im::imfilter_2d(mref(x, 3, 3), mref(k, 2, 2),
                                      im::ImfilterOptions{im::PadMode::Constant, 0.0, false, true},
                                      mmref(f_sv, 3, 3)));
        dump_ref_vec("imfilter_full_corr", f_fc);
        dump_ref_vec("imfilter_full_conv", f_fv);
        dump_ref_vec("imfilter_full_repl", f_fr);
        dump_ref_vec("imfilter_same_corr", f_sc);
        dump_ref_vec("imfilter_same_conv", f_sv);

        f64 a16[16]{};
        for (usize i = 0; i < 16; ++i) a16[i] = keel::sin(as<f64>(i + 1) * 0.7) * 5.0 + 10.0;
        f64 m2[16]{}, sf[16]{}, rf[16]{}, w2[16]{};
        const u8 dom9[9] = {1, 1, 1, 1, 1, 1, 1, 1, 1};
        keel::discard(im::medfilt2(mref(a16, 4, 4), 3, 3, mmref(m2, 4, 4)));
        keel::discard(im::stdfilt_2d(mref(a16, 4, 4), mref(dom9, 3, 3), mmref(sf, 4, 4)));
        keel::discard(im::rangefilt_2d(mref(a16, 4, 4), mref(dom9, 3, 3), mmref(rf, 4, 4)));
        const f64 wnoise =
            im::wiener2_2d(mref(a16, 4, 4), 3, 3, Limits<f64>::quiet_nan(), mmref(w2, 4, 4))
                .value();
        dump_ref_vec("medfilt2", m2);
        dump_ref_vec("stdfilt", sf);
        dump_ref_vec("rangefilt", rf);
        dump_ref_vec("wiener2", w2);
        const f64 wn[1] = {wnoise};
        dump_ref_vec("wiener2_noise", wn);

        f64 cm2[16 * 9]{};
        keel::discard(im::convmtx2(mref(k, 2, 2), 3, 3, mmref(cm2, 16, 9)));
        dump_ref_vec("convmtx2", ArrayRef<f64>(cm2, 16 * 9));
    }

    // 13. Transforms & deconvolution
    {
        f64 dm[16]{};
        keel::discard(im::dct_matrix(mmref(dm, 4, 4)));
        dump_ref_vec("dctmtx", dm);

        f64 a16[16]{}, d2[16]{}, id2[16]{};
        for (usize i = 0; i < 16; ++i) a16[i] = as<f64>(i + 1) * 0.5;
        keel::discard(im::dct_2d(mref(a16, 4, 4), mmref(d2, 4, 4)));
        keel::discard(im::idct_2d(mref(d2, 4, 4), mmref(id2, 4, 4)));
        dump_ref_vec("dct2", d2);
        dump_ref_vec("idct2", id2);

        f64 sat[25]{};
        keel::discard(im::integral_image_2d(mref(a16, 4, 4), mmref(sat, 5, 5)));
        dump_ref_vec("integral2d", sat);

        const f64 t2[4] = {1, 3, 2, 4};
        f64 b5[25]{};
        for (usize i = 0; i < 25; ++i) b5[i] = 0.3;
        b5[1 * 5 + 1] = 0.1;
        b5[2 * 5 + 1] = 0.2;
        b5[1 * 5 + 2] = 0.3;
        b5[2 * 5 + 2] = 0.4;
        f64 nxc[36]{};
        keel::discard(im::normxcorr2(mref(t2, 2, 2), mref(b5, 5, 5), mmref(nxc, 6, 6)));
        dump_ref_vec("normxcorr2", nxc);

        const auto psf = im::fspecial_gaussian(3, 3, 0.8).value();
        c64 otf[16]{};
        keel::discard(im::psf_to_otf(psf.view(), mmref(otf, 4, 4)));
        f64 otf_flat[32]{};
        for (usize i = 0; i < 16; ++i) {
            otf_flat[2 * i] = otf[i].real();
            otf_flat[2 * i + 1] = otf[i].imag();
        }
        dump_ref_vec("psf2otf", otf_flat);

        keel::Array<f64> et_in(8 * 8, 0.0), et_out(8 * 8, 0.0);
        for (usize i = 0; i < 64; ++i) et_in[i] = keel::cos(as<f64>(i) * 0.3) * 0.5 + 0.5;
        keel::discard(im::edgetaper_2d(mref(et_in, 8, 8), psf.view(), mmref(et_out, 8, 8)));
        dump_ref_vec("edgetaper", et_out.as_ref());

        f64 wnr_out[64]{};
        const f64 ns[1] = {0.01};
        const f64 ic[1] = {1.0};
        keel::discard(im::deconvwnr_2d(mref(et_in, 8, 8), psf.view(), ns, ic, mmref(wnr_out, 8, 8)));
        dump_ref_vec("deconvwnr", wnr_out);
    }

    // 14. Regions
    {
        const u8 bw[25] = {
            1, 1, 0, 0, 0, 1, 1, 0, 1, 1, 0, 0, 0,
            1, 1, 0, 1, 1, 0, 0, 0, 1, 1, 0, 1,
        };
        i32 lab[25]{};
        const i32 nlab = im::bwlabel_2d(mref(bw, 5, 5), 8, mmref(lab, 5, 5)).value();
        f64 lab_f[25]{};
        for (usize i = 0; i < 25; ++i) lab_f[i] = as<f64>(lab[i]);
        dump_ref_vec("bwlabel8", lab_f);

        u8 per[25]{};
        keel::discard(im::bwperim_2d(mref(bw, 5, 5), 4, mmref(per, 5, 5)));
        dump_ref_u8("bwperim4", per);

        const f64 eu8 = im::bweuler_2d(mref(bw, 5, 5), 8).value();
        const f64 eu4 = im::bweuler_2d(mref(bw, 5, 5), 4).value();
        const f64 euv[2] = {eu8, eu4};
        dump_ref_vec("bweuler", euv);

        f64 dist[25]{};
        keel::discard(im::bwdist_euclidean_2d(mref(bw, 5, 5), mmref(dist, 5, 5)));
        dump_ref_vec("bwdist", dist);

        const auto props =
            im::region_props_2d(mref(lab, 5, 5), nlab,
                                im::RegionPropFlags::Ellipse | im::RegionPropFlags::Perimeter)
                .value();
        if (!props.empty()) {
            const auto& p = props[0];
            const f64 pv[8] = {
                as<f64>(p.area),     p.centroid_x + 1.0, p.centroid_y + 1.0, p.major_axis_length,
                p.minor_axis_length, p.eccentricity,     p.orientation_deg,  p.equiv_diameter};
            dump_ref_vec("regionprops0", pv);
        }
    }

    // 15. Features & segmentation
    {
        const f64 a[12] = {1, 2, 3, 4, 5, 6, 9, 10, 11, 16, 17, 18};
        f64 gx[12]{}, gy[12]{};
        keel::discard(im::imgradientxy_2d(mref(a, 3, 4), im::GradientMethod::Sobel, mmref(gx, 3, 4),
                                          mmref(gy, 3, 4)));
        dump_ref_vec("gradxy_sobel_x", gx);
        dump_ref_vec("gradxy_sobel_y", gy);
        keel::discard(im::imgradientxy_2d(mref(a, 3, 4), im::GradientMethod::Central, mmref(gx, 3, 4),
                                          mmref(gy, 3, 4)));
        dump_ref_vec("gradxy_central_x", gx);
        dump_ref_vec("gradxy_central_y", gy);

        keel::Array<f64> sq(8 * 8, 0.0), cm(8 * 8, 0.0);
        for (usize c = 2; c <= 5; ++c) {
            for (usize r = 2; r <= 5; ++r) sq[c * 8 + r] = 1.0;
        }
        keel::discard(im::cornermetric_2d(mref(sq, 8, 8), im::CornerMethod::Harris, 0.04, {},
                                          mmref(cm, 8, 8)));
        dump_ref_vec("corner_harris", cm.as_ref());

        const f64 px[4] = {1.0, 4.0, 4.0, 1.0};
        const f64 py[4] = {1.0, 1.0, 4.0, 4.0};
        u8 pm[36]{};
        keel::discard(im::poly2mask_2d(px, py, mmref(pm, 6, 6)));
        dump_ref_u8("poly2mask", pm);

        f64 gimg[16]{}, gdist[16]{};
        for (usize i = 0; i < 16; ++i) gimg[i] = 1.0 + 0.2 * as<f64>(i);
        const usize s0[1] = {0};
        keel::discard(im::graydist_2d(mref(gimg, 4, 4), s0, im::GeodesicMetric::QuasiEuclidean,
                                      mmref(gdist, 4, 4)));
        dump_ref_vec("graydist_qe", gdist);

        keel::Array<f64> hf(5 * 5, 0.0), ho(5 * 5, 0.0);
        for (usize c = 0; c < 5; ++c) {
            for (usize r = 0; r < 5; ++r) hf[c * 5 + r] = as<f64>(r) + 2.0 * as<f64>(c);
        }
        u8 hm[25]{};
        hm[2 * 5 + 2] = 1;
        hm[2 * 5 + 3] = 1;
        keel::discard(im::regionfill_2d(mref(hf, 5, 5), mref(hm, 5, 5), mmref(ho, 5, 5)));
        dump_ref_vec("regionfill", ho.as_ref());

        keel::Array<f64> gw_in(8 * 8, 0.0), gw_out(8 * 8, 0.0);
        for (usize c = 0; c < 8; ++c) {
            for (usize r = 0; r < 8; ++r) {
                gw_in[c * 8 + r] = keel::sin(as<f64>(r) * 0.5) + keel::cos(as<f64>(c) * 0.3);
            }
        }
        keel::discard(im::gradientweight_2d(mref(gw_in, 8, 8), 1.5, 1.5, 2.0, 0.1, mmref(gw_out, 8, 8)));
        dump_ref_vec("gradientweight", gw_out.as_ref());
    }
}

void test_batch_helpers() {
    // raw_to_planar + planar_to_raw round-trip
    const u16 cfa[16] = {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16};
    u16 planar[16]{};
    u16 back[16]{};
    im::raw_to_planar(keel::ArrayRef<u16>(cfa, 16), 4, 4, keel::MutArrayRef<u16>(planar, 16));
    im::planar_to_raw(keel::ArrayRef<u16>(planar, 16), 2, 2, keel::MutArrayRef<u16>(back, 16));
    for (usize i = 0; i < 16; ++i) CHECK(cfa[i] == back[i]);

    const f64 a[2] = {1.0, 0.0};
    const f64 b[1] = {0.0};
    f64 div_out[2]{};
    im::imarith_binary(im::ArithOp::Divide, keel::ArrayRef<f64>(a, 2), keel::ArrayRef<f64>(b, 1),
                       keel::MutArrayRef<f64>(div_out, 2));
    CHECK(keel::is_inf(div_out[0]) && div_out[0] > 0.0);
    CHECK(keel::is_nan(div_out[1]));

    const f64 bt[3] = {1.0, 2.0, 1.0};
    CHECK(im::validate_ftrans2_inputs(keel::ArrayRef<f64>(bt, 3), {}) == 0);
    CHECK(im::validate_positive_integers(keel::ArrayRef<f64>(bt, 3)));
    CHECK(im::multissim_dims_ok(16, 16, 1, 5, false));

    const u8 rm[6] = {1, 2, 3, 4, 5, 6};
    u8 cm[6]{};
    im::transpose_row_to_col_u8(keel::ArrayRef<u8>(rm, 6), 2, 3, keel::MutArrayRef<u8>(cm, 6));
    CHECK(cm[0] == 1 && cm[1] == 4 && cm[2] == 2 && cm[5] == 6);
    CHECK(im::count_nonzero_u8(keel::ArrayRef<u8>(rm, 6)) == 6);

    const f64 lvals[4] = {2.0, 0.0, 1.0, 2.0};
    keel::Array<f64> lidx;
    keel::Array<usize> loff;
    CHECK(im::label2idx_csr(keel::ArrayRef<f64>(lvals, 4), lidx, loff) == 2);
    CHECK(loff.size() == 3 && loff[0] == 0 && loff[1] == 1 && loff[2] == 3);
    CHECK(lidx[0] == 3.0 && lidx[1] == 1.0 && lidx[2] == 4.0);

    const u16 c4[8] = {1, 2, 3, 4, 5, 6, 7, 8};
    u16 c4o[2]{};
    im::crop_4d(keel::ArrayRef<u16>(c4, 8), 2, 2, 2, 1, 1, 1, 0, 1, 1, 2, keel::MutArrayRef<u16>(c4o, 2));
    CHECK(c4o[0] == 4 && c4o[1] == 8);

    const u8 u8a[2] = {0, 255};
    u16 u16o[2]{};
    im::u8_to_u16_bitrep(keel::ArrayRef<u8>(u8a, 2), keel::MutArrayRef<u16>(u16o, 2));
    CHECK(u16o[0] == 0 && u16o[1] == 65535);

    const f64 mg[3] = {1.0, 2.0, 5.0};
    f64 mgo[3]{};
    im::mat2gray_f64(keel::ArrayRef<f64>(mg, 3), Limits<f64>::quiet_nan(), Limits<f64>::quiet_nan(),
                     keel::MutArrayRef<f64>(mgo, 3));
    CHECK_NEAR(mgo[0], 0.0, 1e-12);
    CHECK_NEAR(mgo[1], 0.25, 1e-12);
    CHECK_NEAR(mgo[2], 1.0, 1e-12);

    const f64 bb_in[2] = {64.0, 17.0};
    f64 bb_out[2]{};
    CHECK(im::bestblk_compute(keel::ArrayRef<f64>(bb_in, 2), 16, keel::MutArrayRef<f64>(bb_out, 2)));
    CHECK(bb_out[0] == 16.0 && bb_out[1] == 9.0);
    CHECK(im::ceil_pow2(9) == 16);

    const u8 u16_be[4] = {0x01u, 0x02u, 0xFFu, 0xFEu};
    u16 u16_dec[2]{};
    im::dicom_decode_u16(keel::ByteRef(u16_be, 4), true, keel::MutArrayRef<u16>(u16_dec, 2));
    CHECK(u16_dec[0] == 0x0102u && u16_dec[1] == 0xFFFEu);
    const keel::String priv = im::dicom_format_private_tag(0x0019u, 0x10A5u);
    u16 pg = 0u, pe = 0u;
    CHECK(priv == "Private_0019_10A5");
    CHECK(im::dicom_parse_private_tag(priv.as_ref(), pg, pe) && pg == 0x0019u && pe == 0x10A5u);

    const f64 lab_in[4] = {0.0, 1.4, 2.6, -1.0};
    i32 lab_out[4]{};
    CHECK(im::extract_rounded_labels(keel::ArrayRef<f64>(lab_in, 4), keel::MutArrayRef<i32>(lab_out, 4)) == 3);
    CHECK(lab_out[0] == 0 && lab_out[1] == 1 && lab_out[2] == 3 && lab_out[3] == 0);
    CHECK(im::is_known_regionprop_name("Centroid") && !im::is_known_regionprop_name("BogusProp"));

    usize lut_n = 0u;
    CHECK(im::validate_applylut_length(512u, lut_n) == 0 && lut_n == 3u);
    CHECK(im::validate_applylut_length(0u, lut_n) == 1);
    u8 nhood[4]{};
    im::makelut_fill_neighborhood(10u, 4, keel::MutArrayRef<u8>(nhood, 4));
    CHECK(nhood[0] == 1u && nhood[1] == 0u && nhood[2] == 1u && nhood[3] == 0u);

    const f64 cg_colors[6] = {0.0, 1.0, 0.0, 0.0, 0.0, 1.0};
    f64 cg_out[9]{};
    im::colorgradient_interp(keel::ArrayRef<f64>(cg_colors, 6), 2u, keel::ArrayRef<f64>{}, 3,
                             keel::MutArrayRef<f64>(cg_out, 9));
    CHECK_NEAR(cg_out[1], 0.5, 1e-12);
    CHECK_NEAR(cg_out[7], 0.5, 1e-12);

    const f64 cvals[4] = {0.0, 0.5, 0.5, 1.0};
    keel::Array<f64> contrast_cm;
    usize cm_rows = 0u;
    CHECK(im::contrast_gray_colormap(keel::ArrayRef<f64>(cvals, 4), 4, contrast_cm, cm_rows) == 0);
    CHECK(cm_rows > 0u && contrast_cm.size() == 3u * cm_rows);

    const f64 hdr_in[2] = {1.0, 4.0};
    f64 hdr_out[2]{};
    CHECK(im::tonemap_log_normalize(keel::ArrayRef<f64>(hdr_in, 2), keel::MutArrayRef<f64>(hdr_out, 2)) == 1);
    CHECK_NEAR(hdr_out[0], 0.0, 1e-12);
    CHECK_NEAR(hdr_out[1], 1.0, 1e-12);

    const f64 base_f[3] = {1.0, 2.0, 3.0};
    const f64 filt_f[3] = {10.0, 20.0, 30.0};
    const u8 mask_f[3] = {1u, 0u, 1u};
    f64 sel_out[3]{};
    im::select_by_mask_f64(keel::ArrayRef<f64>(base_f, 3), keel::ArrayRef<f64>(filt_f, 3),
                            keel::ArrayRef<u8>(mask_f, 3), keel::MutArrayRef<f64>(sel_out, 3));
    CHECK_NEAR(sel_out[0], 10.0, 1e-12);
    CHECK_NEAR(sel_out[1], 2.0, 1e-12);
    CHECK_NEAR(sel_out[2], 30.0, 1e-12);
}

} // namespace

int main(i32 argc, char** argv) {
    for (i32 i = 1; i < argc; ++i) {
        if (keel::StringRef(argv[i]) == keel::StringRef("--dump-ref")) {
            dump_reference_outputs();
            return 0;
        }
    }

    test_raster_bridge();
    test_color();
    test_quality();
    test_threshold();
    test_demosaic_and_texture();
    test_chromadapt_and_filters();
    test_illum_geom_fir2d_dehaze();
    test_contrast();
    test_morph();
    test_filter();
    test_transform();
    test_region();
    test_features_and_segment();
    test_hardening_regressions();
    test_simd_and_fast_paths();
    test_batch_helpers();

    if (g_failures == 0) {
        keel::println("ALL stem::image TESTS PASSED");
        return 0;
    }
    keel::eprintln("TOTAL FAILURES: %d", g_failures);
    return 1;
}
