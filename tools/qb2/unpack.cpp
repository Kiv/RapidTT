// Read the converted BF16, FP32, BFP and MXFP4 tiles for the independent CPU reference.
// For MXFP4 a tile is transposed on disk. Decode it into an output-major BLAS matrix.
// This only handles whole 32x32 tiles. The Python caller crops any padding.
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstring>
#if defined(__AVX512F__) && defined(__AVX512BW__)
#include <immintrin.h>
#endif

namespace {
constexpr float mx[] = {0, .25f, .5f, .75f, 1, -.125f, 1.5f, .375f, 0, -.25f, -.5f, -.75f, -1, .125f, -1.5f, -.375f};

inline void expand(const uint8_t* p, float* dest, int format, int exponent) {
    const float scale = exponent == 0 ? 0x1p-127f : std::bit_cast<float>(uint32_t(exponent) << 23);
    if (format == -4) {
#if defined(__AVX512F__) && defined(__AVX512BW__)
        auto v = _mm_loadl_epi64((const __m128i*)p);
        auto bytes = _mm_unpacklo_epi8(v, _mm_srli_epi16(v, 4));
        auto f = _mm512_permutexvar_ps(_mm512_cvtepu8_epi32(bytes), _mm512_loadu_ps(mx));
        _mm512_storeu_ps(dest, _mm512_mul_ps(f, _mm512_set1_ps(scale)));
#else
        for (int k = 0; k < 16; k++) {
            dest[k] = mx[(p[k / 2] >> (4 * (k % 2))) & 15] * scale;
        }
#endif
    } else if (format == 4) {
        for (int k = 0; k < 16; k++) {
            int code = (p[k / 2] >> (4 * (k % 2))) & 15;
            dest[k] = (code & 7) * (code & 8 ? -.25f : .25f) * scale;
        }
    } else if (format == 8) {
        for (int k = 0; k < 16; k++) {
            dest[k] = (p[k] & 127) * (p[k] & 128 ? -1.f / 64 : 1.f / 64) * scale;
        }
    } else if (format == 16) {
        for (int k = 0; k < 16; k++) {
            uint16_t word;
            std::memcpy(&word, p + 2 * k, 2);
            dest[k] = std::bit_cast<float>(uint32_t(word) << 16);
        }
    } else {
        std::memcpy(dest, p, 64);
    }
}
}

extern "C" void qb2_unpack(const uint8_t* data, int rows, int cols, int format, float* out) {
    int across = format < 0 ? rows : cols;
    int width = std::abs(format) * 2;
    int head = width < 32 ? 64 : 0;
    for (int y = 0; y < rows; y++) {
        for (int x = 0; x < cols; x++, data += head + 64 * width) {
            int r = format < 0 ? x : y;
            int c = format < 0 ? y : x;
            float* tile = out + (int64_t)r * 1024 * across + c * 32;
            for (int i = 0; i < 64; i++) {
                int row = 16 * (i / 32) + (i % 16);
                int col = (i & 16);
                expand(data + head + i * width, tile + row * (32 * across) + col, format, data[i]);
            }
        }
    }
}
