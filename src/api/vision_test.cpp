#include "vision.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iterator>
#include <limits>
#include <string>
#include <unordered_set>
#include <vector>

namespace {

std::vector<uint8_t> read_bytes(const std::string& path) {
    std::ifstream input(path, std::ios::binary);
    return std::vector<uint8_t>(std::istreambuf_iterator<char>(input), {});
}

std::vector<float> read_npy_f32(const std::string& path) {
    std::vector<uint8_t> bytes = read_bytes(path);
    if (bytes.size() < 12 || std::string(reinterpret_cast<char*>(bytes.data() + 1), 5) != "NUMPY")
        return {};
    const int major = bytes[6];
    size_t header = 0, data = 0;
    if (major == 1) {
        header = static_cast<size_t>(bytes[8]) | (static_cast<size_t>(bytes[9]) << 8);
        data = 10 + header;
    } else {
        header = static_cast<size_t>(bytes[8]) | (static_cast<size_t>(bytes[9]) << 8) |
                 (static_cast<size_t>(bytes[10]) << 16) |
                 (static_cast<size_t>(bytes[11]) << 24);
        data = 12 + header;
    }
    if (data > bytes.size() || (bytes.size() - data) % sizeof(float) != 0) return {};
    std::vector<float> result((bytes.size() - data) / sizeof(float));
    std::memcpy(result.data(), bytes.data() + data, result.size() * sizeof(float));
    return result;
}

std::string base64_encode(const std::vector<uint8_t>& input) {
    static constexpr char alphabet[] =
        "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    std::string output;
    output.reserve((input.size() + 2) / 3 * 4);
    for (size_t i = 0; i < input.size(); i += 3) {
        const uint32_t value = static_cast<uint32_t>(input[i]) << 16 |
                               (i + 1 < input.size()
                                    ? static_cast<uint32_t>(input[i + 1]) << 8
                                    : 0u) |
                               (i + 2 < input.size() ? input[i + 2] : 0u);
        output.push_back(alphabet[(value >> 18) & 63]);
        output.push_back(alphabet[(value >> 12) & 63]);
        output.push_back(i + 1 < input.size() ? alphabet[(value >> 6) & 63] : '=');
        output.push_back(i + 2 < input.size() ? alphabet[value & 63] : '=');
    }
    return output;
}

void check(bool ok, const std::string& name, const std::string& detail = {}) {
    std::printf("%s %s%s%s\n", ok ? "PASS" : "FAIL", name.c_str(),
                detail.empty() ? "" : " ", detail.c_str());
    if (!ok) std::exit(1);
}

// 4×4纹理由 Pillow 12.3.0/libwebp 1.6.0 生成，无需运行时图片依赖。
constexpr char kRgbPng[] =
    "iVBORw0KGgoAAAANSUhEUgAAAAQAAAAECAIAAAAmkwkpAAAAHElEQVR4nGMU1I62ldWHIBZxd2FxWSjC"
    "xXEXBgCy3AY88QbffgAAAABJRU5ErkJggg==";
constexpr char kJpeg[] =
    "/9j/4AAQSkZJRgABAQAAAQABAAD/2wBDAAMCAgMCAgMDAwMEAwMEBQgFBQQEBQoHBwYIDAoMDAsKCwsN"
    "DhIQDQ4RDgsLEBYQERMUFRUVDA8XGBYUGBIUFRT/2wBDAQMEBAUEBQkFBQkUDQsNFBQUFBQUFBQUFBQU"
    "FBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBT/wAARCAAEAAQDASIAAhEBAxEB/8QA"
    "FQABAQAAAAAAAAAAAAAAAAAAAAf/xAAeEAABBAMBAQEAAAAAAAAAAAACAQMEEQAFBjEYIf/EABUBAQEA"
    "AAAAAAAAAAAAAAAAAAUH/8QAHREAAgIDAAMAAAAAAAAAAAAAAQMCBAAFQREhMv/aAAwDAQACEQMRAD8A"
    "lv0L0/Jc9zcPnoul0cI9aDpx4+sbdEnFcNFK3kMroRSkWvzz22MYDuNhcVfatbpCIPoCRA5zzlT1ldJp"
    "JJgPkcGf/9k=";
constexpr char kVp8[] =
    "UklGRlYAAABXRUJQVlA4IEoAAACwAQCdASoEAAQAAUAmJagCdAEO+KbQAP3HBM/f6OT0j9jWC6C/m0SP"
    "N/onDHyNsQoYcUHb5Gsy/mS7LvuHe9nIziE/gc0vKBKAAA==";
constexpr char kVp8RgbPng[] =
    "iVBORw0KGgoAAAANSUhEUgAAAAQAAAAECAIAAAAmkwkpAAAAPElEQVR4nGPkUnW11jJyUNA1UdFhcTK3"
    "15SUtdHV15SWY3HUtTZWkTWVEprQXM2oKx9lrCJjoyh45sA2AO8DCw0u/J5CAAAAAElFTkSuQmCC";
constexpr char kVp8l[] =
    "UklGRmwAAABXRUJQVlA4TF8AAAAvA8AAAH9gkG0kheOYyB/d8zzIZ2xqIkmK7gUc4GBD/GsZIdSFSiJJ"
    "cvjFD3Txi3j/UkbD4fmP/AroDAAA0BmAuZcSJXeMEiX7nq8PBAEQA0qUuJGjRIkCVxH9DzMTegA=";
constexpr char kVp8lAlpha[] =
    "UklGRngAAABXRUJQVlA4TGsAAAAvA8AAEH9gkG0kheOYyB/d8zzIZ2xqIkmK7gUc4GBD/GsZIdSFSiJJ"
    "cvjFD3Txi3j/UkbDYQMBy9BszX7NNBP5NcCdGWAAgM4UYO59pSnljp1SlLrv6esXBAEQA0qUuJGjRIkC"
    "VxH9DzMTegA=";
constexpr char kVp8xAlpha[] =
    "UklGRpIAAABXRUJQVlA4WAoAAAAQAAAAAwAAAwAAQUxQSA8AAAABEAgQ0qQ5txERgd2I3QgAVlA4IFwA"
    "AAAwAgCdASoEAAQAAUAmJbACdEyATaADX/BngAD9xwTP3+jk9I/Y1gugv5tCT/M7fzp/+LUud3cunb4d"
    "o5MVEXy6vxO/Q3wA/8uP3AHuZM/7MNz9ef/TXW8X0MAAAA==";
constexpr char kVp8xAlphaRgbPng[] =
    "iVBORw0KGgoAAAANSUhEUgAAAAQAAAAECAIAAAAmkwkpAAAAPUlEQVR4nGMUVTa21rBykLU1VTZi8TT0"
    "VZeSddZR15IUZfFRCjdUF1SR+7G0JYFl6YRV1zU4bTVfPr99BAAZhQ76D27NDAAAAABJRU5ErkJggg==";

void test_decode_images() {
    struct ImageCase {
        const char* name;
        const char* mime;
        const char* encoded;
        const char* rgb_png;
    };
    // 对照取 WebPDecodeRGBInto 输出；透明像素只丢弃 alpha，不合成背景。
    const ImageCase cases[] = {
        {"PNG", "png", kRgbPng, nullptr},
        {"JPEG", "jpeg", kJpeg, nullptr},
        {"VP8有损", "webp", kVp8, kVp8RgbPng},
        {"VP8L无损", "webp", kVp8l, kRgbPng},
        {"VP8L透明", "webp", kVp8lAlpha, kRgbPng},
        {"VP8X+ALPH透明", "webp", kVp8xAlpha, kVp8xAlphaRgbPng},
    };
    for (const auto& image : cases) {
        const std::string name = image.name;
        std::string error;
        std::vector<uint8_t> bytes;
        check(vision::decode_image_url(std::string("data:image/") + image.mime +
                                           ";base64," + image.encoded,
                                       &bytes, &error) &&
                  base64_encode(bytes) == image.encoded,
              name + " 数据URL", error);
        vision::Frame frame;
        check(vision::preprocess(bytes, &frame, &error), name + " 解码", error);
        check(frame.grid == std::array<int, 3>{1, 16, 16}, name + " grid尺寸");
        check(frame.patches.size() == 256u * 256u * 3u * 2u &&
                  std::all_of(frame.patches.begin(), frame.patches.end(),
                              [](float value) { return std::isfinite(value); }),
              name + " patches尺寸和有限值");
        if (image.rgb_png != nullptr) {
            std::vector<uint8_t> reference_bytes;
            vision::Frame reference;
            check(vision::decode_image_url(image.rgb_png, &reference_bytes, &error) &&
                      vision::preprocess(reference_bytes, &reference, &error),
                  name + " RGB对照PNG", error);
            check(frame.grid == reference.grid &&
                      frame.patches.size() == reference.patches.size(),
                  name + " 对照grid和patches尺寸");
            check(std::memcmp(frame.patches.data(), reference.patches.data(),
                              frame.patches.size() * sizeof(float)) == 0,
                  name + " RGB对照逐位一致");
        }
        if (std::strcmp(image.mime, "webp") != 0) continue;

        const auto reject_and_recover = [&](const std::vector<uint8_t>& bad,
                                           const std::string& reason) {
            vision::Frame recovered;
            error.clear();
            check(!vision::preprocess(bad, &recovered, &error) && !error.empty(),
                  name + " " + reason + "拒绝", error);
            error.clear();
            check(vision::preprocess(bytes, &recovered, &error),
                  name + " " + reason + "后有效图成功", error);
            check(recovered.grid == frame.grid &&
                      recovered.patches.size() == frame.patches.size() &&
                      std::memcmp(recovered.patches.data(), frame.patches.data(),
                                  frame.patches.size() * sizeof(float)) == 0,
                  name + " " + reason + "后输出不变");
        };
        std::vector<uint8_t> bad = bytes;
        bad.resize(bad.size() - 8);
        reject_and_recover(bad, "截断");
        if (image.encoded == kVp8) {
            bad = bytes;
            bad[0] = 'X';
            reject_and_recover(bad, "损坏RIFF");
            bad = bytes;
            bad[8] = 'X';
            reject_and_recover(bad, "损坏WEBP");
            bad = {'R', 'I', 'F', 'F', 4, 0, 0, 0, 'W', 'E', 'B', 'P'};
            reject_and_recover(bad, "空WebP容器");
        }
    }
}

// 错位 PNG（IEND 前少 1 字节）：stb_image 会把错位读到的 chunk 原始字节填进
// 失败原因串。错误串会进入 JSON 错误响应，必须保持可打印 ASCII。
void test_corrupt_png_error_ascii() {
    constexpr char kOnePixelPng[] =
        "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNk+A8AAQUBAScY42YAAAAA"
        "SUVORK5CYII=";
    std::vector<uint8_t> bytes;
    std::string error;
    check(vision::decode_image_url(std::string("data:image/png;base64,") + kOnePixelPng,
                                   &bytes, &error),
          "错位PNG 基准图解码", error);
    bytes.erase(bytes.end() - 13);
    vision::Frame frame;
    error.clear();
    check(!vision::preprocess(bytes, &frame, &error) && !error.empty(),
          "错位PNG 拒绝", error);
    check(std::all_of(error.begin(), error.end(),
                      [](char c) {
                          const unsigned char u = static_cast<unsigned char>(c);
                          return u >= 0x20 && u <= 0x7e;
                      }),
          "错位PNG 错误串可打印ASCII", error);
}

// 最小无压缩 RGB PNG 编码器（stored deflate），用于在无外部文件依赖下构造任意尺寸/像素测试图。
std::vector<uint8_t> make_rgb_png(int w, int h, const std::vector<uint8_t>& rgb) {
    auto push_be32 = [](std::vector<uint8_t>& dst, uint32_t v) {
        dst.push_back(static_cast<uint8_t>((v >> 24) & 0xffu));
        dst.push_back(static_cast<uint8_t>((v >> 16) & 0xffu));
        dst.push_back(static_cast<uint8_t>((v >> 8) & 0xffu));
        dst.push_back(static_cast<uint8_t>(v & 0xffu));
    };
    auto crc32 = [](const uint8_t* p, size_t n) {
        uint32_t c = 0xffffffffu;
        for (size_t i = 0; i < n; ++i) {
            c ^= p[i];
            for (int k = 0; k < 8; ++k) c = (c >> 1) ^ (0xedb88320u & (0u - (c & 1u)));
        }
        return c ^ 0xffffffffu;
    };
    auto push_chunk = [&](std::vector<uint8_t>& out, const char type[4],
                          const std::vector<uint8_t>& data) {
        push_be32(out, static_cast<uint32_t>(data.size()));
        const size_t t0 = out.size();
        out.insert(out.end(), type, type + 4);
        out.insert(out.end(), data.begin(), data.end());
        push_be32(out, crc32(out.data() + t0, 4 + data.size()));
    };

    std::vector<uint8_t> raw;
    raw.reserve(static_cast<size_t>(h) * (static_cast<size_t>(w) * 3u + 1u));
    for (int y = 0; y < h; ++y) {
        raw.push_back(0u);  // filter type None
        const size_t row_off = static_cast<size_t>(y) * static_cast<size_t>(w) * 3u;
        raw.insert(raw.end(), rgb.begin() + static_cast<std::ptrdiff_t>(row_off),
                   rgb.begin() + static_cast<std::ptrdiff_t>(row_off + static_cast<size_t>(w) * 3u));
    }
    uint32_t s1 = 1u, s2 = 0u;
    for (uint8_t b : raw) {
        s1 = (s1 + b) % 65521u;
        s2 = (s2 + s1) % 65521u;
    }
    std::vector<uint8_t> zlib;
    zlib.push_back(0x78u);
    zlib.push_back(0x01u);
    for (size_t off = 0; off < raw.size();) {
        const size_t chunk = std::min<size_t>(65535u, raw.size() - off);
        const bool last = (off + chunk == raw.size());
        zlib.push_back(last ? 0x01u : 0x00u);
        const uint16_t len = static_cast<uint16_t>(chunk);
        const uint16_t nlen = static_cast<uint16_t>(~len);
        zlib.push_back(static_cast<uint8_t>(len & 0xffu));
        zlib.push_back(static_cast<uint8_t>((len >> 8) & 0xffu));
        zlib.push_back(static_cast<uint8_t>(nlen & 0xffu));
        zlib.push_back(static_cast<uint8_t>((nlen >> 8) & 0xffu));
        zlib.insert(zlib.end(), raw.begin() + static_cast<std::ptrdiff_t>(off),
                    raw.begin() + static_cast<std::ptrdiff_t>(off + chunk));
        off += chunk;
    }
    push_be32(zlib, (s2 << 16) | s1);

    std::vector<uint8_t> png = {0x89u, 'P', 'N', 'G', 0x0du, 0x0au, 0x1au, 0x0au};
    std::vector<uint8_t> ihdr;
    push_be32(ihdr, static_cast<uint32_t>(w));
    push_be32(ihdr, static_cast<uint32_t>(h));
    ihdr.insert(ihdr.end(), {8u, 2u, 0u, 0u, 0u});  // 8-bit RGB
    push_chunk(png, "IHDR", ihdr);
    push_chunk(png, "IDAT", zlib);
    push_chunk(png, "IEND", {});
    return png;
}

std::vector<uint8_t> make_solid_png(int w, int h, uint8_t r, uint8_t g, uint8_t b) {
    std::vector<uint8_t> rgb(static_cast<size_t>(w) * static_cast<size_t>(h) * 3u);
    for (size_t i = 0; i < static_cast<size_t>(w) * static_cast<size_t>(h); ++i) {
        rgb[i * 3u + 0u] = r;
        rgb[i * 3u + 1u] = g;
        rgb[i * 3u + 2u] = b;
    }
    return make_rgb_png(w, h, rgb);
}

void test_normalization_profiles() {
    struct Sample {
        const char* name;
        uint8_t rgb[3];
    };
    const Sample samples[] = {
        {"black", {0, 0, 0}},
        {"white", {255, 255, 255}},
        {"midgray128", {128, 128, 128}},
        {"red", {255, 0, 0}},
        {"green", {0, 255, 0}},
        {"blue", {0, 0, 255}},
        {"mixed", {17, 127, 239}},
    };
    const auto q4 = vision::PreprocessConfig::qwen4();
    const auto q38 = vision::PreprocessConfig::qwen38();
    for (const auto& s : samples) {
        const std::vector<uint8_t> png = make_solid_png(256, 256, s.rgb[0], s.rgb[1], s.rgb[2]);
        vision::Frame f4, f38;
        std::string err;
        check(vision::preprocess(png, &f4, &err, q4), std::string("qwen4-") + s.name, err);
        check(vision::preprocess(png, &f38, &err, q38), std::string("qwen38-") + s.name, err);
        check(f4.grid == std::array<int, 3>{1, 16, 16} && f38.grid == f4.grid,
              std::string("norm-grid-") + s.name);
        float max_err4 = 0.0f, max_err38 = 0.0f;
        const size_t n_patches = 16u * 16u;
        for (size_t p = 0; p < n_patches; ++p) {
            for (int c = 0; c < 3; ++c) {
                const float px = static_cast<float>(s.rgb[c]) / 255.0f;
                const float exp4 = (px - 0.5f) / 0.5f;
                const float exp38 = (px - q38.mean[static_cast<size_t>(c)]) /
                                    q38.stdev[static_cast<size_t>(c)];
                for (int t = 0; t < 2; ++t) {
                    const size_t base = p * 1536u + (static_cast<size_t>(c) * 2u + t) * 256u;
                    for (size_t k = 0; k < 256u; ++k) {
                        max_err4 = std::max(max_err4, std::abs(f4.patches[base + k] - exp4));
                        max_err38 = std::max(max_err38, std::abs(f38.patches[base + k] - exp38));
                    }
                }
            }
        }
        check(max_err4 <= 1e-6f, std::string("qwen4-norm-") + s.name,
              "max_err=" + std::to_string(max_err4));
        check(max_err38 <= 1e-6f, std::string("qwen38-norm-") + s.name,
              "max_err=" + std::to_string(max_err38));
    }

    // Invalid configs must be rejected.
    vision::PreprocessConfig bad = q4;
    bad.stdev[1] = 0.0f;
    std::string err;
    vision::Frame out;
    const std::vector<uint8_t> one = make_solid_png(256, 256, 128, 128, 128);
    check(!vision::valid_config(bad, &err) && !vision::preprocess(one, &out, &err, bad),
          "invalid-std-zero-rejected", err);
    bad = q4;
    bad.mean[0] = std::numeric_limits<float>::quiet_NaN();
    check(!vision::valid_config(bad, &err) && !vision::preprocess(one, &out, &err, bad),
          "invalid-mean-nan-rejected", err);
}

void test_merge_block_order_and_temporal() {
    // 256x256 (16x16 patches, 8x8 merge blocks): each 16x16 patch encodes its (row, col)
    // uniquely so any transposition or merge-order bug fails immediately.
    const int W = 256, H = 256;
    std::vector<uint8_t> rgb(static_cast<size_t>(W) * H * 3u);
    for (int y = 0; y < H; ++y) {
        const int pr = y / 16;
        for (int x = 0; x < W; ++x) {
            const int pc = x / 16;
            const size_t idx = (static_cast<size_t>(y) * W + x) * 3u;
            rgb[idx + 0u] = static_cast<uint8_t>(pr * 16 + (y % 16));
            rgb[idx + 1u] = static_cast<uint8_t>(pc * 16 + (x % 16));
            rgb[idx + 2u] = static_cast<uint8_t>((pr * 16 + pc) & 0xff);
        }
    }
    const std::vector<uint8_t> png = make_rgb_png(W, H, rgb);
    vision::Frame frame;
    std::string err;
    check(vision::preprocess(png, &frame, &err, vision::PreprocessConfig::qwen4()),
          "merge-order-preprocess", err);
    check(frame.grid == std::array<int, 3>{1, 16, 16}, "merge-order-grid");
    float max_pixel_err = 0.0f;
    size_t temporal_mismatches = 0;
    for (int bh = 0; bh < 8; ++bh) {
        for (int bw = 0; bw < 8; ++bw) {
            for (int mh = 0; mh < 2; ++mh) {
                for (int mw = 0; mw < 2; ++mw) {
                    const size_t patch =
                        ((static_cast<size_t>(bh) * 8u + bw) * 2u + mh) * 2u + mw;
                    const int pr = bh * 2 + mh;
                    const int pc = bw * 2 + mw;
                    for (int c = 0; c < 3; ++c) {
                        const size_t t0 = patch * 1536u + (static_cast<size_t>(c) * 2u + 0u) * 256u;
                        const size_t t1 = patch * 1536u + (static_cast<size_t>(c) * 2u + 1u) * 256u;
                        if (std::memcmp(&frame.patches[t0], &frame.patches[t1],
                                        256u * sizeof(float)) != 0)
                            ++temporal_mismatches;
                        for (int py = 0; py < 16; ++py) {
                            for (int px = 0; px < 16; ++px) {
                                const uint8_t want =
                                    c == 0 ? static_cast<uint8_t>(pr * 16 + py)
                                           : (c == 1 ? static_cast<uint8_t>(pc * 16 + px)
                                                     : static_cast<uint8_t>((pr * 16 + pc) & 0xff));
                                const float exp = (static_cast<float>(want) / 255.0f - 0.5f) / 0.5f;
                                const float got = frame.patches[t0 + static_cast<size_t>(py) * 16u + px];
                                max_pixel_err = std::max(max_pixel_err, std::abs(got - exp));
                            }
                        }
                    }
                }
            }
        }
    }
    check(temporal_mismatches == 0, "temporal-slices-identical",
          "mismatches=" + std::to_string(temporal_mismatches));
    check(max_pixel_err <= 1e-6f, "merge-order-pixels",
          "max_err=" + std::to_string(max_pixel_err));
}

void test_resize_and_boundaries() {
    auto run_dim = [](int w, int h, std::array<int, 3> expect_grid, const char* label) {
        const std::vector<uint8_t> png = make_solid_png(w, h, 64, 128, 192);
        vision::Frame f;
        std::string err;
        check(vision::preprocess(png, &f, &err, vision::PreprocessConfig::qwen4()),
              std::string("resize-") + label, err);
        check(f.grid == expect_grid, std::string("resize-grid-") + label,
              "got=(" + std::to_string(f.grid[0]) + "," + std::to_string(f.grid[1]) + "," +
                  std::to_string(f.grid[2]) + ")");
        check(f.patches.size() ==
                  static_cast<size_t>(f.grid[1]) * f.grid[2] * 1536u,
              std::string("resize-size-") + label);
    };
    // Tiny image upscaled to kMinPixels (256x256 -> grid 1,16,16)
    run_dim(4, 4, {1, 16, 16}, "tiny-4x4");
    // Non-square exact multiple of 32
    run_dim(640, 320, {1, 20, 40}, "nonsquare-640x320");
    // 32-pixel half-even rounding boundaries (HF Qwen2VLImageProcessorFast round())
    // 272/32 = 8.5 -> 8*32 = 256; 304/32 = 9.5 -> 10*32 = 320; 336/32 = 10.5 -> 10*32 = 320
    run_dim(272, 272, {1, 16, 16}, "round-half-even-272");
    run_dim(304, 304, {1, 20, 20}, "round-half-even-304");
    run_dim(336, 336, {1, 20, 20}, "round-half-even-336");
    // Oversized 4K image downscaled within kMaxPixels = 2560x1440 (3600 merged tokens)
    run_dim(3840, 2160, {1, 90, 160}, "oversized-4k");

    // Extreme aspect ratio (> 200:1): padded with mid-gray 127 instead of rejected
    {
        const std::vector<uint8_t> png = make_solid_png(1200, 4, 200, 100, 50);
        vision::Frame f;
        std::string err;
        check(vision::preprocess(png, &f, &err, vision::PreprocessConfig::qwen4()),
              "extreme-aspect-1200x4", err);
        check(f.grid[0] == 1 && f.grid[1] > 0 && f.grid[2] > 0 &&
                  f.grid[1] % 2 == 0 && f.grid[2] % 2 == 0 &&
                  f.grid[1] * f.grid[2] <= 14400,
              "extreme-aspect-grid-valid");
    }

    // Multi-image prepare_messages ordering and Qwen4 normalization propagation
    {
        const std::string u1 = "data:image/png;base64," +
                               base64_encode(make_solid_png(256, 256, 255, 0, 0));
        const std::string u2 = "data:image/png;base64," +
                               base64_encode(make_solid_png(384, 256, 0, 255, 0));
        vision::json msgs = vision::json::array({vision::json{
            {"role", "user"},
            {"content", vision::json::array(
                            {vision::json{{"type", "image_url"}, {"image_url", {{"url", u1}}}},
                             vision::json{{"type", "text"}, {"text", "and"}},
                             vision::json{{"type", "image_url"}, {"image_url", {{"url", u2}}}}})}}});
        std::vector<vision::Frame> frames;
        std::string err;
        check(vision::prepare_messages(msgs, &frames, &err, vision::PreprocessConfig::qwen4()),
              "multi-image-prepare-qwen4", err);
        check(frames.size() == 2 && frames[0].grid == std::array<int, 3>{1, 16, 16} &&
                  frames[1].grid == std::array<int, 3>{1, 16, 24} &&
                  frames[0].pad_tokens() == 64 && frames[1].pad_tokens() == 96,
              "multi-image-grids-and-pads");
        // Image 0 is red (R=+1, G=-1, B=-1); Image 1 is green (R=-1, G=+1, B=-1).
        check(std::abs(frames[0].patches[0] - 1.0f) <= 1e-6f &&
                  std::abs(frames[0].patches[512] - (-1.0f)) <= 1e-6f &&
                  std::abs(frames[1].patches[0] - (-1.0f)) <= 1e-6f &&
                  std::abs(frames[1].patches[512] - 1.0f) <= 1e-6f,
              "multi-image-qwen4-norm-order");
    }
}

}  // namespace

int main(int argc, char** argv) {
    const bool decode_only = argc == 2 && std::string(argv[1]) == "--decode-only";
    if (!decode_only && argc != 3) {
        std::fprintf(stderr,
                     "usage: vision_test --decode-only\n"
                     "       vision_test <vision-ref-dir> <tokenizer-dir>\n");
        return 2;
    }
    test_decode_images();
    test_corrupt_png_error_ascii();
    test_normalization_profiles();
    test_merge_block_order_and_temporal();
    test_resize_and_boundaries();
    // API preprocess LRU cache: hit/miss, bit-exact replay, config isolation, and distinct images.
    {
        vision::clear_preprocess_cache();
        const std::string red_url =
            "data:image/png;base64," + base64_encode(make_solid_png(64, 64, 220, 20, 20));
        const std::string blue_url =
            "data:image/png;base64," + base64_encode(make_solid_png(64, 64, 20, 20, 220));
        auto make_msg = [](const std::string& url) {
            return vision::json::array({vision::json{
                {"role", "user"},
                {"content", vision::json::array({vision::json{
                                {"type", "image_url"}, {"image_url", {{"url", url}}}}})}}});
        };
        std::vector<vision::Frame> f1, f2, f3, f4;
        std::string err;
        check(vision::prepare_messages(make_msg(red_url), &f1, &err, vision::PreprocessConfig::qwen4()),
              "img-cache-miss-1", err);
        auto st = vision::preprocess_cache_stats();
        check(st.misses == 1 && st.hits == 0 && st.entries == 1, "img-cache-stats-after-miss");
        check(vision::prepare_messages(make_msg(red_url), &f2, &err, vision::PreprocessConfig::qwen4()),
              "img-cache-hit-1", err);
        st = vision::preprocess_cache_stats();
        check(st.misses == 1 && st.hits == 1 && f1.size() == 1 && f2.size() == 1 &&
                  f1[0].grid == f2[0].grid && f1[0].patches == f2[0].patches,
              "img-cache-hit-bit-exact");
        // Same URL with different normalization config must miss and produce different values.
        check(vision::prepare_messages(make_msg(red_url), &f3, &err, vision::PreprocessConfig::qwen38()),
              "img-cache-cfg-isolation", err);
        st = vision::preprocess_cache_stats();
        check(st.misses == 2 && st.entries == 2 && f3[0].patches != f1[0].patches,
              "img-cache-cfg-distinct");
        // Same resolution different image must miss and produce different patches.
        check(vision::prepare_messages(make_msg(blue_url), &f4, &err, vision::PreprocessConfig::qwen4()),
              "img-cache-distinct-img", err);
        st = vision::preprocess_cache_stats();
        check(st.misses == 3 && st.entries == 3 && f4[0].patches != f1[0].patches,
              "img-cache-distinct-img-patches");
        vision::clear_preprocess_cache();
    }
    if (decode_only) {
        std::puts("RESULT PASS");
        return 0;
    }
    const std::string root = argv[1];
    for (const char* name : {"text", "landscape", "table"}) {
        const std::vector<uint8_t> encoded = read_bytes(root + "/" + name + ".png");
        vision::Frame frame;
        std::string error;
        check(vision::preprocess(encoded, &frame, &error), std::string(name) + " preprocess", error);
        const std::vector<float> expected =
            read_npy_f32(root + "/" + name + ".patches.npy");
        check(frame.grid == std::array<int, 3>{1, 68, 120},
              std::string(name) + " grid");
        check(frame.patches.size() == expected.size(), std::string(name) + " shape");
        float max_diff = 0.0f;
        size_t differing = 0;
        for (size_t i = 0; i < expected.size(); ++i) {
            const float diff = std::abs(frame.patches[i] - expected[i]);
            max_diff = std::max(max_diff, diff);
            if (diff != 0.0f) ++differing;
        }
        check(max_diff <= 1e-6f, std::string(name) + " pixels",
              "max_diff=" + std::to_string(max_diff) +
                  " differing=" + std::to_string(differing));
    }

    const std::vector<uint8_t> png = read_bytes(root + "/text.png");
    const std::string encoded = base64_encode(png);
    std::vector<uint8_t> decoded;
    std::string error;
    check(vision::decode_image_url(encoded, &decoded, &error) && decoded == png,
          "bare-base64", error);
    check(vision::decode_image_url("data:image/png;base64," + encoded, &decoded, &error) &&
              decoded == png,
          "data-url", error);
    check(!vision::decode_image_url("https://example.invalid/image.png", &decoded, &error) &&
              error.find("no outbound requests") != std::string::npos,
          "http-url-rejected", error);
    check(!vision::decode_image_url("not base64", &decoded, &error),
          "bad-base64-rejected", error);

    using json = vision::json;
    const std::string data_url = "data:image/png;base64," + encoded;
    json messages = json::array(
        {json{{"role", "user"},
              {"content", json::array({json{{"type", "image_url"},
                                             {"image_url", {{"url", data_url}}}},
                                        json{{"type", "text"}, {"text", "describe"}}})}}});
    std::vector<vision::Frame> frames;
    check(vision::prepare_messages(messages, &frames, &error) && frames.size() == 1,
          "prepare-chat-image", error);

    json too_many = json::array({json{{"role", "user"}, {"content", json::array()}}});
    for (int i = 0; i < 9; ++i)
        too_many[0]["content"].push_back(
            json{{"type", "input_image"}, {"image_url", data_url}});
    check(!vision::prepare_messages(too_many, &frames, &error) &&
              error.find("at most 8") != std::string::npos,
          "image-count-rejected", error);
    json video = json::array(
        {json{{"role", "user"},
              {"content", json::array(
                              {json{{"type", "input_video"}, {"video_url", data_url}}})}}});
    check(!vision::prepare_messages(video, &frames, &error) &&
              error.find("video input") != std::string::npos,
          "video-rejected", error);
    json file_id = json::array(
        {json{{"role", "user"},
              {"content", json::array(
                              {json{{"type", "input_image"}, {"file_id", "file_123"}}})}}});
    check(!vision::prepare_messages(file_id, &frames, &error) &&
              error.find("file_id") != std::string::npos,
          "file-id-rejected", error);

    qwenox::Tokenizer tokenizer;
    error.clear();
    check(tokenizer.load(argv[2], &error), "tokenizer-load", error);
    vision::Frame placeholder;
    placeholder.grid = {1, 4, 4};
    frames = {placeholder};
    std::vector<int> ids;
    const std::string prompt =
        "before<|vision_start|><|image_pad|><|vision_end|>after";
    error.clear();
    check(vision::encode_prompt(prompt, tokenizer, frames, &ids, &error),
          "placeholder-expand", error);
    check(std::count(ids.begin(), ids.end(), 248056) == placeholder.pad_tokens(),
          "placeholder-token-count");
    frames.push_back(placeholder);
    check(!vision::encode_prompt(prompt, tokenizer, frames, &ids, &error) &&
              error.find("placeholder count") != std::string::npos,
          "placeholder-mismatch-rejected", error);

    // A user-typed pad literal outside the template span is plain text, not
    // a placeholder: it must not survive as id 248056/248057.
    frames = {placeholder};
    const std::string stray =
        "the token <|image_pad|> discussed. "
        "before<|vision_start|><|image_pad|><|vision_end|>after";
    error.clear();
    check(vision::encode_prompt(stray, tokenizer, frames, &ids, &error),
          "stray-pad-accepted", error);
    check(std::count(ids.begin(), ids.end(), 248056) == placeholder.pad_tokens(),
          "stray-pad-token-count");
    // Same exclusion at the tokenizer level (text-only requests use it).
    const std::unordered_set<int> no_pads = {248056, 248057};
    const std::vector<int> text_ids =
        tokenizer.encode("the token <|image_pad|> is text", false, &no_pads);
    check(std::count(text_ids.begin(), text_ids.end(), 248056) == 0,
          "text-encode-excludes-pad");
    const std::vector<int> default_text_ids =
        tokenizer.encode("the token <|image_pad|> is text");
    check(!default_text_ids.empty() &&
              std::count(default_text_ids.begin(), default_text_ids.end(), 248056) == 1,
          "default-encode-keeps-pad");

    // Multi-image placeholder expansion and M-RoPE position schedule verification.
    {
        vision::Frame f0, f1;
        f0.grid = {1, 16, 16};  // 8x8 = 64 tokens, max_hw/2 = 8
        f1.grid = {1, 16, 24};  // 8x12 = 96 tokens, max_hw/2 = 12
        const std::vector<vision::Frame> two = {f0, f1};
        const std::string p2 =
            "A<|vision_start|><|image_pad|><|vision_end|>B"
            "<|vision_start|><|image_pad|><|vision_end|>C";
        std::vector<int> ids2;
        error.clear();
        check(vision::encode_prompt(p2, tokenizer, two, &ids2, &error),
              "multi-image-encode-prompt", error);
        // Extract contiguous runs of 248056 and verify lengths & M-RoPE advance.
        std::vector<int> run_lens;
        for (size_t i = 0; i < ids2.size();) {
            if (ids2[i] != 248056) { ++i; continue; }
            size_t j = i;
            while (j < ids2.size() && ids2[j] == 248056) ++j;
            run_lens.push_back(static_cast<int>(j - i));
            i = j;
        }
        check(run_lens.size() == 2 && run_lens[0] == 64 && run_lens[1] == 96,
              "multi-image-pad-runs");
        // Replicate engine set_mrope position walk to ensure grid order & delta are consistent.
        int cur = 0;
        size_t gi = 0;
        for (size_t i = 0; i < ids2.size();) {
            if (ids2[i] != 248056) { ++cur; ++i; continue; }
            size_t j = i;
            while (j < ids2.size() && ids2[j] == 248056) ++j;
            const auto& g = two[gi++].grid;
            const int h = g[1] / 2, w = g[2] / 2;
            check(static_cast<int>(j - i) == g[0] * h * w, "multi-image-mrope-run-match");
            cur += std::max(h, w);
            i = j;
        }
        const int text_tokens = static_cast<int>(ids2.size()) - (64 + 96);
        check(gi == 2 && cur == text_tokens + 8 + 12, "multi-image-mrope-pos-advance");
    }

    std::puts("RESULT PASS");
    return 0;
}
