// Native C++20 / pybind11 SIMD packed binary low-rank GEMV/GEMM kernels for AirBit.
//
// Computes the two-step factorized LittleBitLinear forward pass directly from uint8 bit-packed
// U, V matrices without ever materializing dense (out_features x in_features) weights or
// unpacking full FP16/BF16 matrices in RAM:
//
//   Step 1: H[m, r] = (sum_k (X[m, k] * s_v_row[k]) * Bin(V)[k, r]) * s_lat[r]
//   Step 2: Y[m, o] = (sum_r H[m, r] * Bin(U)[o, r]) * s_u_row[o] + bias[o]
//
// Supported SIMD backends (runtime CPUID dispatched on x86_64, compile-time on ARM64):
//   - AVX-512F (16 binary weights / iteration via __mmask16)
//   - AVX2 + FMA (32 binary weights / iteration, 4x unrolled sign-bit XOR + FADD)
//   - AVX-VNNI (optional INT8-activation vpdpbusd path: 32 MACs / instruction)
//   - ARM NEON (AArch64 / Apple Silicon)
//   - Portable C++20 scalar fallback

#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

#if defined(_OPENMP)
#include <omp.h>
#endif

#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
#define AIRBIT_ARCH_X86_64 1
#else
#define AIRBIT_ARCH_X86_64 0
#endif

#if defined(__ARM_NEON) || defined(__aarch64__)
#include <arm_neon.h>
#define AIRBIT_ARCH_ARM_NEON 1
#else
#define AIRBIT_ARCH_ARM_NEON 0
#endif

#if AIRBIT_ARCH_X86_64 && (defined(__GNUC__) || defined(__clang__))
#define AIRBIT_HAS_TARGET_MV 1
#else
#define AIRBIT_HAS_TARGET_MV 0
#endif

namespace py = pybind11;

namespace airbit {

// L1d-resident lookup tables (8 KB for FP32 sign masks, 2 KB for INT8 signs).
// Convention matches airbit/quant/packer.py:
//   bit == 1 -> +1 (sign XOR mask = 0x00000000, int8 = +1)
//   bit == 0 -> -1 (sign XOR mask = 0x80000000, int8 = -1)
struct LookupTables {
    alignas(64) uint32_t sign_mask[256][8];
    alignas(64) int8_t i8_sign[256][8];

    constexpr LookupTables() : sign_mask{}, i8_sign{} {
        for (int byte_val = 0; byte_val < 256; ++byte_val) {
            for (int bit = 0; bit < 8; ++bit) {
                const bool is_pos = ((byte_val >> bit) & 1) != 0;
                sign_mask[byte_val][bit] = is_pos ? 0x00000000u : 0x80000000u;
                i8_sign[byte_val][bit] = is_pos ? static_cast<int8_t>(1) : static_cast<int8_t>(-1);
            }
        }
    }
};

static constexpr LookupTables kLUT{};

struct RuntimeISA {
    bool has_avx2 = false;
    bool has_avx_vnni = false;
    bool has_avx512f = false;
    bool has_neon = false;
};

static RuntimeISA detect_runtime_isa() {
    RuntimeISA isa{};
#if AIRBIT_HAS_TARGET_MV
    __builtin_cpu_init();
    isa.has_avx2 = __builtin_cpu_supports("avx2") != 0;
    isa.has_avx512f = __builtin_cpu_supports("avx512f") != 0;
#if defined(__GNUC__) && !defined(__clang__)
    isa.has_avx_vnni = __builtin_cpu_supports("avxvnni") != 0;
#elif defined(__clang__) && __clang_major__ >= 14
    isa.has_avx_vnni = __builtin_cpu_supports("avxvnni") != 0;
#endif
#elif AIRBIT_ARCH_X86_64
#if defined(__AVX2__)
    isa.has_avx2 = true;
#endif
#if defined(__AVXVNNI__)
    isa.has_avx_vnni = true;
#endif
#if defined(__AVX512F__)
    isa.has_avx512f = true;
#endif
#endif
#if AIRBIT_ARCH_ARM_NEON
    isa.has_neon = true;
#endif
    return isa;
}

static inline int64_t popcount_row_bits(const uint8_t* row, int64_t rank) {
    const int64_t full_bytes = rank >> 3;
    int64_t ones = 0;
    int64_t b = 0;
    for (; b + 8 <= full_bytes; b += 8) {
        uint64_t chunk = 0;
        std::memcpy(&chunk, row + b, sizeof(uint64_t));
        ones += std::popcount(chunk);
    }
    for (; b < full_bytes; ++b) {
        ones += std::popcount(row[b]);
    }
    const int tail_bits = static_cast<int>(rank & 7);
    if (tail_bits > 0) {
        const uint8_t mask = static_cast<uint8_t>((1u << tail_bits) - 1u);
        ones += std::popcount(static_cast<uint8_t>(row[full_bytes] & mask));
    }
    return ones;
}

// ---------------------------------------------------------------------------
// Portable C++20 Scalar Reference Kernel
// ---------------------------------------------------------------------------

static void step1_scalar(
    const float* x,
    const uint8_t* v_packed,
    const float* s_v_row,
    const float* s_lat,
    float* h_buf,
    int64_t M,
    int64_t in_features,
    int64_t rank,
    int64_t nbytes,
    int64_t padded_rank
) {
    for (int64_t m = 0; m < M; ++m) {
        float* h_m = h_buf + m * padded_rank;
        std::fill_n(h_m, padded_rank, 0.0f);
        const float* x_m = x + m * in_features;

        for (int64_t k = 0; k < in_features; ++k) {
            const float xs = x_m[k] * s_v_row[k];
            if (xs == 0.0f) continue;
            const uint8_t* vp = v_packed + k * nbytes;
            for (int64_t b = 0; b < nbytes; ++b) {
                const int8_t* signs = kLUT.i8_sign[vp[b]];
                float* dst = h_m + (b << 3);
                for (int bit = 0; bit < 8; ++bit) {
                    dst[bit] += xs * static_cast<float>(signs[bit]);
                }
            }
        }
        for (int64_t r = 0; r < rank; ++r) {
            h_m[r] *= s_lat[r];
        }
        for (int64_t r = rank; r < padded_rank; ++r) {
            h_m[r] = 0.0f;
        }
    }
}

static void step2_scalar(
    const float* h_buf,
    const uint8_t* u_packed,
    const float* s_u_row,
    const float* bias,
    float* out,
    int64_t M,
    int64_t out_features,
    int64_t nbytes,
    int64_t padded_rank
) {
#if defined(_OPENMP)
#pragma omp parallel for schedule(static) if (M * out_features * nbytes >= 524288)
#endif
    for (int64_t o = 0; o < out_features; ++o) {
        const uint8_t* up = u_packed + o * nbytes;
        const float su = s_u_row[o];
        const float b_val = bias ? bias[o] : 0.0f;
        for (int64_t m = 0; m < M; ++m) {
            const float* h_m = h_buf + m * padded_rank;
            float acc = 0.0f;
            for (int64_t b = 0; b < nbytes; ++b) {
                const int8_t* signs = kLUT.i8_sign[up[b]];
                const float* h_ptr = h_m + (b << 3);
                for (int bit = 0; bit < 8; ++bit) {
                    acc += h_ptr[bit] * static_cast<float>(signs[bit]);
                }
            }
            out[m * out_features + o] = acc * su + b_val;
        }
    }
}

// ---------------------------------------------------------------------------
// AVX2 + FMA Exact Sign-Bit XOR Kernels (x86_64)
// ---------------------------------------------------------------------------

#if AIRBIT_HAS_TARGET_MV || (AIRBIT_ARCH_X86_64 && defined(__AVX2__))

#if AIRBIT_HAS_TARGET_MV
__attribute__((target("avx2,fma")))
#endif
static inline float hsum256_ps(__m256 v) {
    __m128 lo = _mm256_castps256_ps128(v);
    __m128 hi = _mm256_extractf128_ps(v, 1);
    __m128 s = _mm_add_ps(lo, hi);
    __m128 shuf = _mm_movehdup_ps(s);
    __m128 sums = _mm_add_ps(s, shuf);
    shuf = _mm_movehl_ps(shuf, sums);
    sums = _mm_add_ss(sums, shuf);
    return _mm_cvtss_f32(sums);
}

#if AIRBIT_HAS_TARGET_MV
__attribute__((target("avx2,fma")))
#endif
static void step1_avx2(
    const float* x,
    const uint8_t* v_packed,
    const float* s_v_row,
    const float* s_lat,
    float* h_buf,
    int64_t M,
    int64_t in_features,
    int64_t rank,
    int64_t nbytes,
    int64_t padded_rank
) {
#if defined(_OPENMP)
#pragma omp parallel for schedule(static) if (M >= 4 && M * in_features * nbytes >= 524288)
#endif
    for (int64_t m = 0; m < M; ++m) {
        float* h_m = h_buf + m * padded_rank;
        std::fill_n(h_m, padded_rank, 0.0f);
        const float* x_m = x + m * in_features;

        for (int64_t k = 0; k < in_features; ++k) {
            const float xs = x_m[k] * s_v_row[k];
            if (xs == 0.0f) continue;
            const __m256 xs_v = _mm256_set1_ps(xs);
            const uint8_t* vp = v_packed + k * nbytes;
            int64_t b = 0;
            for (; b + 4 <= nbytes; b += 4) {
                __m256 m0 = _mm256_castsi256_ps(
                    _mm256_load_si256(reinterpret_cast<const __m256i*>(kLUT.sign_mask[vp[b]])));
                __m256 m1 = _mm256_castsi256_ps(
                    _mm256_load_si256(reinterpret_cast<const __m256i*>(kLUT.sign_mask[vp[b + 1]])));
                __m256 m2 = _mm256_castsi256_ps(
                    _mm256_load_si256(reinterpret_cast<const __m256i*>(kLUT.sign_mask[vp[b + 2]])));
                __m256 m3 = _mm256_castsi256_ps(
                    _mm256_load_si256(reinterpret_cast<const __m256i*>(kLUT.sign_mask[vp[b + 3]])));

                float* d = h_m + (b << 3);
                _mm256_storeu_ps(d, _mm256_add_ps(_mm256_loadu_ps(d), _mm256_xor_ps(xs_v, m0)));
                _mm256_storeu_ps(d + 8, _mm256_add_ps(_mm256_loadu_ps(d + 8), _mm256_xor_ps(xs_v, m1)));
                _mm256_storeu_ps(d + 16, _mm256_add_ps(_mm256_loadu_ps(d + 16), _mm256_xor_ps(xs_v, m2)));
                _mm256_storeu_ps(d + 24, _mm256_add_ps(_mm256_loadu_ps(d + 24), _mm256_xor_ps(xs_v, m3)));
            }
            for (; b < nbytes; ++b) {
                __m256 mask = _mm256_castsi256_ps(
                    _mm256_load_si256(reinterpret_cast<const __m256i*>(kLUT.sign_mask[vp[b]])));
                float* d = h_m + (b << 3);
                _mm256_storeu_ps(d, _mm256_add_ps(_mm256_loadu_ps(d), _mm256_xor_ps(xs_v, mask)));
            }
        }

        // Apply s_lat and zero tail padding so Step 2 is branchless
        for (int64_t r = 0; r < rank; ++r) {
            h_m[r] *= s_lat[r];
        }
        for (int64_t r = rank; r < padded_rank; ++r) {
            h_m[r] = 0.0f;
        }
    }
}

#if AIRBIT_HAS_TARGET_MV
__attribute__((target("avx2,fma")))
#endif
static void step2_avx2(
    const float* h_buf,
    const uint8_t* u_packed,
    const float* s_u_row,
    const float* bias,
    float* out,
    int64_t M,
    int64_t out_features,
    int64_t nbytes,
    int64_t padded_rank
) {
#if defined(_OPENMP)
#pragma omp parallel for schedule(static) if (M * out_features * nbytes >= 524288)
#endif
    for (int64_t o = 0; o < out_features; ++o) {
        const uint8_t* up = u_packed + o * nbytes;
        const float su = s_u_row[o];
        const float b_val = bias ? bias[o] : 0.0f;

        int64_t m = 0;
        // 4-token tiling: amortizes packed weight + LUT loads 4x during prefill
        for (; m + 4 <= M; m += 4) {
            const float* h0 = h_buf + m * padded_rank;
            const float* h1 = h_buf + (m + 1) * padded_rank;
            const float* h2 = h_buf + (m + 2) * padded_rank;
            const float* h3 = h_buf + (m + 3) * padded_rank;

            __m256 a0 = _mm256_setzero_ps();
            __m256 a1 = _mm256_setzero_ps();
            __m256 a2 = _mm256_setzero_ps();
            __m256 a3 = _mm256_setzero_ps();

            for (int64_t b = 0; b < nbytes; ++b) {
                __m256 mask = _mm256_castsi256_ps(
                    _mm256_load_si256(reinterpret_cast<const __m256i*>(kLUT.sign_mask[up[b]])));
                const int64_t off = b << 3;
                a0 = _mm256_add_ps(a0, _mm256_xor_ps(_mm256_loadu_ps(h0 + off), mask));
                a1 = _mm256_add_ps(a1, _mm256_xor_ps(_mm256_loadu_ps(h1 + off), mask));
                a2 = _mm256_add_ps(a2, _mm256_xor_ps(_mm256_loadu_ps(h2 + off), mask));
                a3 = _mm256_add_ps(a3, _mm256_xor_ps(_mm256_loadu_ps(h3 + off), mask));
            }
            out[m * out_features + o] = hsum256_ps(a0) * su + b_val;
            out[(m + 1) * out_features + o] = hsum256_ps(a1) * su + b_val;
            out[(m + 2) * out_features + o] = hsum256_ps(a2) * su + b_val;
            out[(m + 3) * out_features + o] = hsum256_ps(a3) * su + b_val;
        }

        // Remaining tokens (including M == 1 decode GEMV fast path, 4x byte-unrolled)
        for (; m < M; ++m) {
            const float* h_m = h_buf + m * padded_rank;
            __m256 acc0 = _mm256_setzero_ps();
            __m256 acc1 = _mm256_setzero_ps();
            __m256 acc2 = _mm256_setzero_ps();
            __m256 acc3 = _mm256_setzero_ps();

            int64_t b = 0;
            for (; b + 4 <= nbytes; b += 4) {
                const int64_t off = b << 3;
                __m256 m0 = _mm256_castsi256_ps(
                    _mm256_load_si256(reinterpret_cast<const __m256i*>(kLUT.sign_mask[up[b]])));
                __m256 m1 = _mm256_castsi256_ps(
                    _mm256_load_si256(reinterpret_cast<const __m256i*>(kLUT.sign_mask[up[b + 1]])));
                __m256 m2 = _mm256_castsi256_ps(
                    _mm256_load_si256(reinterpret_cast<const __m256i*>(kLUT.sign_mask[up[b + 2]])));
                __m256 m3 = _mm256_castsi256_ps(
                    _mm256_load_si256(reinterpret_cast<const __m256i*>(kLUT.sign_mask[up[b + 3]])));

                acc0 = _mm256_add_ps(acc0, _mm256_xor_ps(_mm256_loadu_ps(h_m + off), m0));
                acc1 = _mm256_add_ps(acc1, _mm256_xor_ps(_mm256_loadu_ps(h_m + off + 8), m1));
                acc2 = _mm256_add_ps(acc2, _mm256_xor_ps(_mm256_loadu_ps(h_m + off + 16), m2));
                acc3 = _mm256_add_ps(acc3, _mm256_xor_ps(_mm256_loadu_ps(h_m + off + 24), m3));
            }
            __m256 acc = _mm256_add_ps(_mm256_add_ps(acc0, acc1), _mm256_add_ps(acc2, acc3));
            for (; b < nbytes; ++b) {
                __m256 mask = _mm256_castsi256_ps(
                    _mm256_load_si256(reinterpret_cast<const __m256i*>(kLUT.sign_mask[up[b]])));
                acc = _mm256_add_ps(acc, _mm256_xor_ps(_mm256_loadu_ps(h_m + (b << 3)), mask));
            }
            out[m * out_features + o] = hsum256_ps(acc) * su + b_val;
        }
    }
}

#endif  // AVX2

// ---------------------------------------------------------------------------
// AVX-512F Exact Mask-Register Kernels (16 binary weights / step, zero LUT!)
// ---------------------------------------------------------------------------

#if AIRBIT_HAS_TARGET_MV || (AIRBIT_ARCH_X86_64 && defined(__AVX512F__))

#if AIRBIT_HAS_TARGET_MV
__attribute__((target("avx512f")))
#endif
static void step1_avx512f(
    const float* x,
    const uint8_t* v_packed,
    const float* s_v_row,
    const float* s_lat,
    float* h_buf,
    int64_t M,
    int64_t in_features,
    int64_t rank,
    int64_t nbytes,
    int64_t padded_rank
) {
    for (int64_t m = 0; m < M; ++m) {
        float* h_m = h_buf + m * padded_rank;
        std::fill_n(h_m, padded_rank, 0.0f);
        const float* x_m = x + m * in_features;

        for (int64_t k = 0; k < in_features; ++k) {
            const float xs = x_m[k] * s_v_row[k];
            if (xs == 0.0f) continue;
            const __m512 pos = _mm512_set1_ps(xs);
            const __m512 neg = _mm512_set1_ps(-xs);
            const uint8_t* vp = v_packed + k * nbytes;

            int64_t b = 0;
            for (; b + 2 <= nbytes; b += 2) {
                uint16_t raw = static_cast<uint16_t>(vp[b]) | (static_cast<uint16_t>(vp[b + 1]) << 8);
                __mmask16 mask = static_cast<__mmask16>(raw);
                __m512 delta = _mm512_mask_mov_ps(neg, mask, pos);
                float* d = h_m + (b << 3);
                _mm512_storeu_ps(d, _mm512_add_ps(_mm512_loadu_ps(d), delta));
            }
            if (b < nbytes) {
                const int8_t* signs = kLUT.i8_sign[vp[b]];
                float* d = h_m + (b << 3);
                for (int bit = 0; bit < 8; ++bit) {
                    d[bit] += xs * static_cast<float>(signs[bit]);
                }
            }
        }
        for (int64_t r = 0; r < rank; ++r) {
            h_m[r] *= s_lat[r];
        }
        for (int64_t r = rank; r < padded_rank; ++r) {
            h_m[r] = 0.0f;
        }
    }
}

#if AIRBIT_HAS_TARGET_MV
__attribute__((target("avx512f")))
#endif
static void step2_avx512f(
    const float* h_buf,
    const uint8_t* u_packed,
    const float* s_u_row,
    const float* bias,
    float* out,
    int64_t M,
    int64_t out_features,
    int64_t nbytes,
    int64_t padded_rank
) {
    const __m512i sign_bit_i = _mm512_set1_epi32(static_cast<int>(0x80000000u));
#if defined(_OPENMP)
#pragma omp parallel for schedule(static) if (M * out_features * nbytes >= 524288)
#endif
    for (int64_t o = 0; o < out_features; ++o) {
        const uint8_t* up = u_packed + o * nbytes;
        const float su = s_u_row[o];
        const float b_val = bias ? bias[o] : 0.0f;

        for (int64_t m = 0; m < M; ++m) {
            const float* h_m = h_buf + m * padded_rank;
            __m512 acc0 = _mm512_setzero_ps();
            __m512 acc1 = _mm512_setzero_ps();

            int64_t b = 0;
            for (; b + 4 <= nbytes; b += 4) {
                const int64_t off = b << 3;
                uint16_t raw0 = static_cast<uint16_t>(up[b]) | (static_cast<uint16_t>(up[b + 1]) << 8);
                uint16_t raw1 = static_cast<uint16_t>(up[b + 2]) | (static_cast<uint16_t>(up[b + 3]) << 8);
                __m512 hv0 = _mm512_loadu_ps(h_m + off);
                __m512 hv1 = _mm512_loadu_ps(h_m + off + 16);
                __m512 neg0 = _mm512_castsi512_ps(_mm512_xor_si512(_mm512_castps_si512(hv0), sign_bit_i));
                __m512 neg1 = _mm512_castsi512_ps(_mm512_xor_si512(_mm512_castps_si512(hv1), sign_bit_i));
                acc0 = _mm512_add_ps(acc0, _mm512_mask_mov_ps(neg0, static_cast<__mmask16>(raw0), hv0));
                acc1 = _mm512_add_ps(acc1, _mm512_mask_mov_ps(neg1, static_cast<__mmask16>(raw1), hv1));
            }
            __m512 acc = _mm512_add_ps(acc0, acc1);
            for (; b + 2 <= nbytes; b += 2) {
                uint16_t raw = static_cast<uint16_t>(up[b]) | (static_cast<uint16_t>(up[b + 1]) << 8);
                __m512 hv = _mm512_loadu_ps(h_m + (b << 3));
                __m512 neg = _mm512_castsi512_ps(_mm512_xor_si512(_mm512_castps_si512(hv), sign_bit_i));
                acc = _mm512_add_ps(acc, _mm512_mask_mov_ps(neg, static_cast<__mmask16>(raw), hv));
            }
            float sum = _mm512_reduce_add_ps(acc);
            if (b < nbytes) {
                const int8_t* signs = kLUT.i8_sign[up[b]];
                const float* h_ptr = h_m + (b << 3);
                for (int bit = 0; bit < 8; ++bit) {
                    sum += h_ptr[bit] * static_cast<float>(signs[bit]);
                }
            }
            out[m * out_features + o] = sum * su + b_val;
        }
    }
}

#endif  // AVX512F

// ---------------------------------------------------------------------------
// AVX-VNNI INT8-Activation Fast Kernel for Step 2 (32 MACs / vpdpbusd)
// ---------------------------------------------------------------------------

#if AIRBIT_HAS_TARGET_MV || (AIRBIT_ARCH_X86_64 && defined(__AVXVNNI__))

#if AIRBIT_HAS_TARGET_MV
__attribute__((target("avx2,avxvnni")))
#endif
static inline int32_t hsum256_epi32(__m256i v) {
    __m128i lo = _mm256_castsi256_si128(v);
    __m128i hi = _mm256_extracti128_si256(v, 1);
    __m128i s = _mm_add_epi32(lo, hi);
    s = _mm_hadd_epi32(s, s);
    s = _mm_hadd_epi32(s, s);
    return _mm_cvtsi128_si32(s);
}

#if AIRBIT_HAS_TARGET_MV
__attribute__((target("avx2,avxvnni")))
#endif
static void step2_avx_vnni(
    const float* h_buf,
    const uint8_t* u_packed,
    const float* s_u_row,
    const float* bias,
    float* out,
    int64_t M,
    int64_t out_features,
    int64_t rank,
    int64_t nbytes,
    int64_t padded_rank
) {
    // Pad quantized activations to multiple of 32 bytes for 256-bit vpdpbusd.
    // Padding positions [rank .. padded32-1] are set to 0u so they contribute 0 to dot products.
    const int64_t padded32 = ((rank + 31) / 32) * 32;
    std::vector<uint8_t> q_h(static_cast<size_t>(M * padded32), 0u);
    std::vector<float> h_scales(static_cast<size_t>(M), 0.0f);

    for (int64_t m = 0; m < M; ++m) {
        const float* h_m = h_buf + m * padded_rank;
        float max_abs = 0.0f;
        for (int64_t r = 0; r < rank; ++r) {
            max_abs = std::max(max_abs, std::fabs(h_m[r]));
        }
        if (max_abs < 1e-12f) {
            h_scales[static_cast<size_t>(m)] = 0.0f;
            continue;
        }
        const float scale = max_abs / 127.0f;
        const float inv_scale = 127.0f / max_abs;
        h_scales[static_cast<size_t>(m)] = scale;
        uint8_t* dst = q_h.data() + m * padded32;
        for (int64_t r = 0; r < rank; ++r) {
            int q = static_cast<int>(std::lrintf(h_m[r] * inv_scale));
            q = std::clamp(q, -127, 127);
            dst[r] = static_cast<uint8_t>(q + 128);
        }
    }

    auto load_i8_word = [](uint8_t byte_val) -> int64_t {
        int64_t word = 0;
        std::memcpy(&word, kLUT.i8_sign[byte_val], sizeof(int64_t));
        return word;
    };

#if defined(_OPENMP)
#pragma omp parallel for schedule(static) if (M * out_features * nbytes >= 524288)
#endif
    for (int64_t o = 0; o < out_features; ++o) {
        const uint8_t* up = u_packed + o * nbytes;
        const float su = s_u_row[o];
        const float b_val = bias ? bias[o] : 0.0f;

        // Zero-point offset: sum_{r<rank} (q_u8[r] - 128) * b_r = dot - 128 * (2*popcnt - rank)
        const int64_t ones = popcount_row_bits(up, rank);
        const int32_t zp_bias = static_cast<int32_t>(128 * (2 * ones - rank));

        int64_t m = 0;
        // 4-token tiling for AVX-VNNI prefill: reuse unpacked int8 weight vector across 4 tokens
        for (; m + 4 <= M; m += 4) {
            const uint8_t* q0 = q_h.data() + m * padded32;
            const uint8_t* q1 = q_h.data() + (m + 1) * padded32;
            const uint8_t* q2 = q_h.data() + (m + 2) * padded32;
            const uint8_t* q3 = q_h.data() + (m + 3) * padded32;

            __m256i a0 = _mm256_setzero_si256();
            __m256i a1 = _mm256_setzero_si256();
            __m256i a2 = _mm256_setzero_si256();
            __m256i a3 = _mm256_setzero_si256();

            int64_t b = 0;
            for (; b + 4 <= nbytes; b += 4) {
                __m256i b_i8 = _mm256_set_epi64x(
                    load_i8_word(up[b + 3]),
                    load_i8_word(up[b + 2]),
                    load_i8_word(up[b + 1]),
                    load_i8_word(up[b])
                );
                const int64_t off = b << 3;
                a0 = _mm256_dpbusd_avx_epi32(a0, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(q0 + off)), b_i8);
                a1 = _mm256_dpbusd_avx_epi32(a1, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(q1 + off)), b_i8);
                a2 = _mm256_dpbusd_avx_epi32(a2, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(q2 + off)), b_i8);
                a3 = _mm256_dpbusd_avx_epi32(a3, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(q3 + off)), b_i8);
            }
            if (b < nbytes) {
                const int64_t w0 = load_i8_word(up[b]);
                const int64_t w1 = (b + 1 < nbytes) ? load_i8_word(up[b + 1]) : 0;
                const int64_t w2 = (b + 2 < nbytes) ? load_i8_word(up[b + 2]) : 0;
                __m256i b_i8 = _mm256_set_epi64x(0, w2, w1, w0);
                const int64_t off = b << 3;
                a0 = _mm256_dpbusd_avx_epi32(a0, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(q0 + off)), b_i8);
                a1 = _mm256_dpbusd_avx_epi32(a1, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(q1 + off)), b_i8);
                a2 = _mm256_dpbusd_avx_epi32(a2, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(q2 + off)), b_i8);
                a3 = _mm256_dpbusd_avx_epi32(a3, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(q3 + off)), b_i8);
            }

            const float s0 = h_scales[static_cast<size_t>(m)];
            const float s1 = h_scales[static_cast<size_t>(m + 1)];
            const float s2 = h_scales[static_cast<size_t>(m + 2)];
            const float s3 = h_scales[static_cast<size_t>(m + 3)];
            out[m * out_features + o] = s0 == 0.0f ? b_val : (static_cast<float>(hsum256_epi32(a0) - zp_bias) * s0) * su + b_val;
            out[(m + 1) * out_features + o] = s1 == 0.0f ? b_val : (static_cast<float>(hsum256_epi32(a1) - zp_bias) * s1) * su + b_val;
            out[(m + 2) * out_features + o] = s2 == 0.0f ? b_val : (static_cast<float>(hsum256_epi32(a2) - zp_bias) * s2) * su + b_val;
            out[(m + 3) * out_features + o] = s3 == 0.0f ? b_val : (static_cast<float>(hsum256_epi32(a3) - zp_bias) * s3) * su + b_val;
        }

        for (; m < M; ++m) {
            const float scale = h_scales[static_cast<size_t>(m)];
            if (scale == 0.0f) {
                out[m * out_features + o] = b_val;
                continue;
            }
            const uint8_t* q_m = q_h.data() + m * padded32;
            __m256i acc = _mm256_setzero_si256();

            int64_t b = 0;
            for (; b + 4 <= nbytes; b += 4) {
                __m256i b_i8 = _mm256_set_epi64x(
                    load_i8_word(up[b + 3]),
                    load_i8_word(up[b + 2]),
                    load_i8_word(up[b + 1]),
                    load_i8_word(up[b])
                );
                __m256i q_u8 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(q_m + (b << 3)));
                acc = _mm256_dpbusd_avx_epi32(acc, q_u8, b_i8);
            }
            if (b < nbytes) {
                const int64_t w0 = load_i8_word(up[b]);
                const int64_t w1 = (b + 1 < nbytes) ? load_i8_word(up[b + 1]) : 0;
                const int64_t w2 = (b + 2 < nbytes) ? load_i8_word(up[b + 2]) : 0;
                __m256i b_i8 = _mm256_set_epi64x(0, w2, w1, w0);
                __m256i q_u8 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(q_m + (b << 3)));
                acc = _mm256_dpbusd_avx_epi32(acc, q_u8, b_i8);
            }

            const int32_t dot_i32 = hsum256_epi32(acc) - zp_bias;
            out[m * out_features + o] = (static_cast<float>(dot_i32) * scale) * su + b_val;
        }
    }
}

#endif  // AVX-VNNI

// ---------------------------------------------------------------------------
// ARM NEON Exact Sign-Bit XOR Kernels (AArch64 / Apple Silicon / Edge ARM)
// ---------------------------------------------------------------------------

#if AIRBIT_ARCH_ARM_NEON

static void step1_neon(
    const float* x,
    const uint8_t* v_packed,
    const float* s_v_row,
    const float* s_lat,
    float* h_buf,
    int64_t M,
    int64_t in_features,
    int64_t rank,
    int64_t nbytes,
    int64_t padded_rank
) {
    for (int64_t m = 0; m < M; ++m) {
        float* h_m = h_buf + m * padded_rank;
        std::fill_n(h_m, padded_rank, 0.0f);
        const float* x_m = x + m * in_features;

        for (int64_t k = 0; k < in_features; ++k) {
            const float xs = x_m[k] * s_v_row[k];
            if (xs == 0.0f) continue;
            const uint32x4_t xs_u = vreinterpretq_u32_f32(vdupq_n_f32(xs));
            const uint8_t* vp = v_packed + k * nbytes;
            for (int64_t b = 0; b < nbytes; ++b) {
                const uint32_t* m_ptr = kLUT.sign_mask[vp[b]];
                float* d = h_m + (b << 3);
                float32x4_t d0 = vreinterpretq_f32_u32(veorq_u32(xs_u, vld1q_u32(m_ptr)));
                float32x4_t d1 = vreinterpretq_f32_u32(veorq_u32(xs_u, vld1q_u32(m_ptr + 4)));
                vst1q_f32(d, vaddq_f32(vld1q_f32(d), d0));
                vst1q_f32(d + 4, vaddq_f32(vld1q_f32(d + 4), d1));
            }
        }
        for (int64_t r = 0; r < rank; ++r) {
            h_m[r] *= s_lat[r];
        }
        for (int64_t r = rank; r < padded_rank; ++r) {
            h_m[r] = 0.0f;
        }
    }
}

static void step2_neon(
    const float* h_buf,
    const uint8_t* u_packed,
    const float* s_u_row,
    const float* bias,
    float* out,
    int64_t M,
    int64_t out_features,
    int64_t nbytes,
    int64_t padded_rank
) {
#if defined(_OPENMP)
#pragma omp parallel for schedule(static) if (M * out_features * nbytes >= 16384)
#endif
    for (int64_t o = 0; o < out_features; ++o) {
        const uint8_t* up = u_packed + o * nbytes;
        const float su = s_u_row[o];
        const float b_val = bias ? bias[o] : 0.0f;
        for (int64_t m = 0; m < M; ++m) {
            const float* h_m = h_buf + m * padded_rank;
            float32x4_t acc0 = vdupq_n_f32(0.0f);
            float32x4_t acc1 = vdupq_n_f32(0.0f);
            for (int64_t b = 0; b < nbytes; ++b) {
                const uint32_t* m_ptr = kLUT.sign_mask[up[b]];
                const float* h_ptr = h_m + (b << 3);
                uint32x4_t h0 = vreinterpretq_u32_f32(vld1q_f32(h_ptr));
                uint32x4_t h1 = vreinterpretq_u32_f32(vld1q_f32(h_ptr + 4));
                acc0 = vaddq_f32(acc0, vreinterpretq_f32_u32(veorq_u32(h0, vld1q_u32(m_ptr))));
                acc1 = vaddq_f32(acc1, vreinterpretq_f32_u32(veorq_u32(h1, vld1q_u32(m_ptr + 4))));
            }
            float sum = vaddvq_f32(vaddq_f32(acc0, acc1));
            out[m * out_features + o] = sum * su + b_val;
        }
    }
}

#endif  // ARM NEON

// ---------------------------------------------------------------------------
// Unified Dispatch
// ---------------------------------------------------------------------------

static void dispatch_forward(
    const float* x,
    const uint8_t* v_packed,
    const uint8_t* u_packed,
    const float* s_v_row,
    const float* s_lat,
    const float* s_u_row,
    const float* bias,
    float* out,
    int64_t M,
    int64_t in_features,
    int64_t out_features,
    int64_t rank,
    bool use_vnni_int8,
    const std::string& isa_override
) {
    if (M <= 0 || in_features <= 0 || out_features <= 0 || rank <= 0) {
        return;
    }

    const int64_t nbytes = (rank + 7) / 8;
    // Pad hidden scratch buffer to multiple of 16 floats (64 bytes) so AVX-512 & AVX2 stay aligned
    const int64_t padded_rank = ((nbytes * 8 + 15) / 16) * 16;
    std::vector<float> h_buf(static_cast<size_t>(M * padded_rank), 0.0f);

    static const RuntimeISA kISA = detect_runtime_isa();

    std::string chosen = isa_override;
    if (chosen.empty() || chosen == "auto") {
        if (kISA.has_avx512f) {
            chosen = "avx512f";
        } else if (kISA.has_avx2) {
            chosen = "avx2";
        } else if (kISA.has_neon) {
            chosen = "neon";
        } else {
            chosen = "scalar";
        }
    }

    // Step 1: exact FP32 low-rank projection H = (X * s_v_row) @ Bin(V) * s_lat
    if (chosen == "avx512f") {
#if AIRBIT_HAS_TARGET_MV || (AIRBIT_ARCH_X86_64 && defined(__AVX512F__))
        if (!kISA.has_avx512f) {
            throw std::runtime_error("AVX-512F requested but not supported by this CPU.");
        }
        step1_avx512f(x, v_packed, s_v_row, s_lat, h_buf.data(), M, in_features, rank, nbytes, padded_rank);
#else
        throw std::runtime_error("AVX-512F was not compiled into this binary.");
#endif
    } else if (chosen == "avx2" || chosen == "avx_vnni") {
#if AIRBIT_HAS_TARGET_MV || (AIRBIT_ARCH_X86_64 && defined(__AVX2__))
        if (!kISA.has_avx2) {
            throw std::runtime_error("AVX2 requested but not supported by this CPU.");
        }
        step1_avx2(x, v_packed, s_v_row, s_lat, h_buf.data(), M, in_features, rank, nbytes, padded_rank);
#else
        throw std::runtime_error("AVX2 was not compiled into this binary.");
#endif
    } else if (chosen == "neon") {
#if AIRBIT_ARCH_ARM_NEON
        step1_neon(x, v_packed, s_v_row, s_lat, h_buf.data(), M, in_features, rank, nbytes, padded_rank);
#else
        throw std::runtime_error("ARM NEON was not compiled into this binary.");
#endif
    } else if (chosen == "scalar") {
        step1_scalar(x, v_packed, s_v_row, s_lat, h_buf.data(), M, in_features, rank, nbytes, padded_rank);
    } else {
        throw std::invalid_argument("Unknown ISA override: " + chosen);
    }

    // Step 2: Y = (H @ Bin(U)^T) * s_u_row + bias
    if (use_vnni_int8 || chosen == "avx_vnni") {
#if AIRBIT_HAS_TARGET_MV || (AIRBIT_ARCH_X86_64 && defined(__AVXVNNI__))
        if (kISA.has_avx_vnni) {
            step2_avx_vnni(h_buf.data(), u_packed, s_u_row, bias, out, M, out_features, rank, nbytes, padded_rank);
            return;
        }
#endif
        if (chosen == "avx_vnni") {
            throw std::runtime_error("AVX-VNNI requested but not supported by this CPU.");
        }
    }

    if (chosen == "avx512f") {
#if AIRBIT_HAS_TARGET_MV || (AIRBIT_ARCH_X86_64 && defined(__AVX512F__))
        step2_avx512f(h_buf.data(), u_packed, s_u_row, bias, out, M, out_features, nbytes, padded_rank);
#endif
    } else if (chosen == "avx2") {
#if AIRBIT_HAS_TARGET_MV || (AIRBIT_ARCH_X86_64 && defined(__AVX2__))
        step2_avx2(h_buf.data(), u_packed, s_u_row, bias, out, M, out_features, nbytes, padded_rank);
#endif
    } else if (chosen == "neon") {
#if AIRBIT_ARCH_ARM_NEON
        step2_neon(h_buf.data(), u_packed, s_u_row, bias, out, M, out_features, nbytes, padded_rank);
#endif
    } else {
        step2_scalar(h_buf.data(), u_packed, s_u_row, bias, out, M, out_features, nbytes, padded_rank);
    }
}

static void packed_littlebit_forward_ptr(
    std::uintptr_t x_ptr,
    std::uintptr_t v_packed_ptr,
    std::uintptr_t u_packed_ptr,
    std::uintptr_t s_v_row_ptr,
    std::uintptr_t s_lat_ptr,
    std::uintptr_t s_u_row_ptr,
    std::uintptr_t bias_ptr,
    std::uintptr_t out_ptr,
    int64_t M,
    int64_t in_features,
    int64_t out_features,
    int64_t rank,
    bool use_vnni_int8,
    const std::string& isa_override
) {
    py::gil_scoped_release release;
    dispatch_forward(
        reinterpret_cast<const float*>(x_ptr),
        reinterpret_cast<const uint8_t*>(v_packed_ptr),
        reinterpret_cast<const uint8_t*>(u_packed_ptr),
        reinterpret_cast<const float*>(s_v_row_ptr),
        reinterpret_cast<const float*>(s_lat_ptr),
        reinterpret_cast<const float*>(s_u_row_ptr),
        bias_ptr ? reinterpret_cast<const float*>(bias_ptr) : nullptr,
        reinterpret_cast<float*>(out_ptr),
        M,
        in_features,
        out_features,
        rank,
        use_vnni_int8,
        isa_override
    );
}

static py::dict get_simd_info() {
    const RuntimeISA isa = detect_runtime_isa();
    py::list compiled;
    compiled.append("scalar");
#if AIRBIT_HAS_TARGET_MV || (AIRBIT_ARCH_X86_64 && defined(__AVX2__))
    compiled.append("avx2");
#endif
#if AIRBIT_HAS_TARGET_MV || (AIRBIT_ARCH_X86_64 && defined(__AVXVNNI__))
    compiled.append("avx_vnni");
#endif
#if AIRBIT_HAS_TARGET_MV || (AIRBIT_ARCH_X86_64 && defined(__AVX512F__))
    compiled.append("avx512f");
#endif
#if AIRBIT_ARCH_ARM_NEON
    compiled.append("neon");
#endif

    std::string active_exact = "scalar";
    if (isa.has_avx512f) {
        active_exact = "avx512f";
    } else if (isa.has_avx2) {
        active_exact = "avx2";
    } else if (isa.has_neon) {
        active_exact = "neon";
    }

    std::string active_vnni = isa.has_avx_vnni ? "avx_vnni" : "none";

    py::dict info;
    info["compiled_isa"] = compiled;
    info["active_exact_isa"] = active_exact;
    info["active_vnni_isa"] = active_vnni;
    info["has_avx2"] = isa.has_avx2;
    info["has_avx_vnni"] = isa.has_avx_vnni;
    info["has_avx512f"] = isa.has_avx512f;
    info["has_neon"] = isa.has_neon;
#if defined(_OPENMP)
    info["openmp_enabled"] = true;
    info["openmp_max_threads"] = omp_get_max_threads();
#else
    info["openmp_enabled"] = false;
    info["openmp_max_threads"] = 1;
#endif
    return info;
}

}  // namespace airbit

PYBIND11_MODULE(_airbit_cpu_simd, m) {
    m.doc() = "AirBit native C++20 SIMD packed binary GEMV/GEMM kernels (AVX-512 / AVX2 / AVX-VNNI / NEON)";
    m.def(
        "packed_littlebit_forward_ptr",
        &airbit::packed_littlebit_forward_ptr,
        py::arg("x_ptr"),
        py::arg("v_packed_ptr"),
        py::arg("u_packed_ptr"),
        py::arg("s_v_row_ptr"),
        py::arg("s_lat_ptr"),
        py::arg("s_u_row_ptr"),
        py::arg("bias_ptr"),
        py::arg("out_ptr"),
        py::arg("M"),
        py::arg("in_features"),
        py::arg("out_features"),
        py::arg("rank"),
        py::arg("use_vnni_int8") = false,
        py::arg("isa_override") = "auto",
        "Execute fused two-step packed binary LittleBitLinear forward pass on CPU pointers."
    );
    m.def(
        "get_simd_info",
        &airbit::get_simd_info,
        "Return compiled and runtime-detected SIMD ISA and OpenMP capabilities."
    );
}
