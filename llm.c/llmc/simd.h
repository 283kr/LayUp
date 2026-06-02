#ifndef SIMD_H
#define SIMD_H

#include <arm_neon.h>
#include <stdbool.h>  // include bool type
#include <stddef.h>   // include size_t type

#define TILE (128 * 1024 * 1024)

#define ROUND_DOWN(size, step) ((size) & ~((step)-1))

#define SIMD_STORE(a, d) vst1q_f32(a, d)
#define SIMD_LOAD(x) vld1q_f32(x)
#define SIMD_SET(x) vdupq_n_f32(x)
#define SIMD_ADD(x, y) vaddq_f32(x, y)
#define SIMD_MUL(x, y) vmulq_f32(x, y)
#define SIMD_FMA(x, y, c) vfmaq_f32(c, x, y)
#define SIMD_SQRT(x) vsqrtq_f32(x)
#define SIMD_DIV(x, y) vdivq_f32(x, y)
#define SIMD_AND(x, y) vandq_f32(x, y)
#define SIMD_ANDNOT(x, y) vbicq_f32(x, y)
#define SIMD_OR(x, y) vorrq_f32(x, y)
#define SIMD_XOR(x, y) veorq_f32(x, y)
#define SIMD_SUB(x, y) vsubq_f32(x, y)  // add SIMD_SUB function
#define SIMD_ACCUM(x) vaddvq_f32(x)  // add SIMD_ACCUM function
#define SIMD_WIDTH 4


#define SQ5_BIT_NOISE1 0xd2a80a3f
#define SQ5_BIT_NOISE2 0xa884f197
#define SQ5_BIT_NOISE3 0x6C736F4B
#define SQ5_BIT_NOISE4 0xB79F3ABB
#define SQ5_BIT_NOISE5 0x1b56c4f5

// // bfloat16 type definition
// typedef struct {
//     uint16_t data;
// } bfloat16;

// function to convert a bfloat16 vector to an fp32 vector
float32x4_t convert_bf16_to_fp32(uint16x4_t bf16_vec) {
    // keep the upper 16 bits and zero-extend the lower 16 bits
    uint32x4_t temp = vmovl_u16(bf16_vec);
    temp = vshlq_n_u32(temp, 16); // shift left by 16 bits to keep the upper 16 bits and set the lower 16 bits to 0

    // cast the uint32 vector to an fp32 vector
    return vreinterpretq_f32_u32(temp);
}

// function to load a bfloat16 array into a float32x4_t vector
inline void bf16_simd_load(float32x4_t* dst, const uint16_t* src) {
#pragma unroll
    for (size_t i = 0; i < 8; ++i) {
        uint16x4_t bf16_vec = vld1_u16((const uint16_t*)(src + SIMD_WIDTH * i));
        dst[i] = convert_bf16_to_fp32(bf16_vec);
    }
}

// function to convert a float32x4_t vector to bfloat16 and store it
inline void bf16_simd_store(uint16_t* dst, float32x4_t* src) {
#pragma unroll
    for (size_t i = 0; i < 8; ++i) {
        // extract the upper 16 bits of float32x4_t and convert to bfloat16
        uint16x4_t bf16_vec = vshrn_n_u32(vreinterpretq_u32_f32(src[i]), 16);
        
        // store the converted value to memory
        vst1_u16(dst + SIMD_WIDTH * i, bf16_vec);
    }
}

// function to convert a float32x4_t vector to bfloat16 and store it (with rounding)
inline void bf16_simd_store_with_rounding(uint16_t* dst, float32x4_t* src) {
#pragma unroll
    for (size_t i = 0; i < 8; ++i) {
        // convert float32x4_t to uint32x4_t
        uint32x4_t float_bits = vreinterpretq_u32_f32(src[i]);
        
        // use the upper bit of the lower 16 bits for rounding
        uint32x4_t rounding_bias = vdupq_n_u32(0x00008000); // 2^15
        uint32x4_t rounded_bits = vaddq_u32(float_bits, rounding_bias);
        
        // after rounding, extract the upper 16 bits and convert to bfloat16
        uint16x4_t bf16_vec = vshrn_n_u32(rounded_bits, 16);
        
        // store the converted value to memory
        vst1_u16(dst + SIMD_WIDTH * i, bf16_vec);
    }
}

// SquirrelNoise5 implementation (float32x4_t version)
inline uint32x4_t simd_squirrel_noise(uint32x4_t position, uint32_t seed) {
    // #define SQ5_BIT_NOISE1 0xd2a80a3f
    // #define SQ5_BIT_NOISE2 0xa884f197
    // #define SQ5_BIT_NOISE3 0x6C736F4B
    // #define SQ5_BIT_NOISE4 0xB79F3ABB
    // #define SQ5_BIT_NOISE5 0x1b56c4f5

    position = vmulq_u32(position, vdupq_n_u32(SQ5_BIT_NOISE1));
    position = vaddq_u32(position, vdupq_n_u32(seed));
    position = veorq_u32(position, vshrq_n_u32(position, 9));
    position = vaddq_u32(position, vdupq_n_u32(SQ5_BIT_NOISE2));
    position = veorq_u32(position, vshrq_n_u32(position, 11));
    position = vmulq_u32(position, vdupq_n_u32(SQ5_BIT_NOISE3));
    position = veorq_u32(position, vshrq_n_u32(position, 13));
    position = vaddq_u32(position, vdupq_n_u32(SQ5_BIT_NOISE4));
    position = veorq_u32(position, vshrq_n_u32(position, 15));
    position = vmulq_u32(position, vdupq_n_u32(SQ5_BIT_NOISE5));
    position = veorq_u32(position, vshrq_n_u32(position, 17));

    return position;
}

inline void simd_stochastic_rounding(float32x4_t* param, uint16_t* grad, float32x4_t seed) {
#pragma unroll
    for (size_t i = 0; i < 8; ++i) {
        // convert the seed value to uint32x4_t (float -> uint32)
        uint32x4_t seed_bits = vreinterpretq_u32_f32(seed);

        // truncate the lower 16 bits of float32x4_t for rounding
        uint32x4_t float_bits = vreinterpretq_u32_f32(param[i]);

        // add only the lower 16 bits of seed to param
        uint32x4_t rounding_bias = vandq_u32(seed_bits, vdupq_n_u32(0x0000FFFF)); // extract the lower 16 bits of seed
        uint32x4_t rounded_bits = vaddq_u32(float_bits, rounding_bias); // add the lower 16 bits of seed for a rounding effect

        // extract the upper 16 bits and convert to bfloat16
        uint16x4_t bf16_vec = vshrn_n_u32(rounded_bits, 16); // keep the upper 16 bits and convert to bfloat16

        // store the converted value into grad
        vst1_u16(grad + SIMD_WIDTH * i, bf16_vec);
    }
}

// // Stochastic rounding SIMD implementation (float32x4_t -> bfloat16)
// inline void simd_stochastic_rounding(float32x4_t* param, uint16_t* grad, float32x4_t* position, uint32_t seed) {
// #pragma unroll
//     for (size_t i = 0; i < 8; ++i) {
//         uint32x4_t random = simd_squirrel_noise(vreinterpretq_u32_f32(position[i]), seed);
//         uint32x4_t threshold = vandq_u32(random, vdupq_n_u32(0xFFFF));

//         uint32x4_t float_bits = vreinterpretq_u32_f32(param[i]);
//         uint32x4_t rounded_bits = vandq_u32(float_bits, vdupq_n_u32(0x0000FFFF));

//         uint32x4_t rounded = vorrq_u32(vbicq_u32(float_bits, vdupq_n_u32(0x0000FFFF)), 
//                                         vbslq_u32(vcgtq_u32(rounded_bits, threshold), 
//                                                   vdupq_n_u32(0xFFFF0000), vdupq_n_u32(0)));

//         // convert to bfloat16 and store into grad
//         uint16x4_t bf16_vec = vshrn_n_u32(rounded, 16);  // keep the upper 16 bits and convert to bfloat16
//         vst1_u16(grad + SIMD_WIDTH * i, bf16_vec);
//     }
// }

// // Stochastic rounding SIMD implementation (float32x4_t version)
// inline void simd_stochastic_rounding(float32x4_t* param, float32x4_t* grad, float32x4_t* position, uint32_t seed) {
// #pragma unroll
//     for (size_t i = 0; i < 8; ++i) {
//         uint32x4_t random = simd_squirrel_noise(vreinterpretq_u32_f32(position[i]), seed);
//         uint32x4_t threshold = vandq_u32(random, vdupq_n_u32(0xFFFF));

//         uint32x4_t float_bits = vreinterpretq_u32_f32(param[i]);
//         uint32x4_t rounded_bits = vandq_u32(float_bits, vdupq_n_u32(0x0000FFFF));

//         uint32x4_t rounded = vorrq_u32(vbicq_u32(float_bits, vdupq_n_u32(0x0000FFFF)), vbslq_u32(vcgtq_u32(rounded_bits, threshold), vdupq_n_u32(0xFFFF0000), vdupq_n_u32(0)));

//         grad[i] = vshrn_n_u32(rounded, 16); // convert to 16 bits and store into grad
//     }
// }

// existing functions below

inline void simd_store(float* dst, float32x4_t* src)
{
#pragma unroll
    for (size_t i = 0; i < 8; ++i) { // iterate the loop 8 times to process 32 registers
        SIMD_STORE(dst + SIMD_WIDTH * i, src[i]);
    }
}

inline void simd_load(float32x4_t* dst, const float* src)
{
#pragma unroll
    for (size_t i = 0; i < 8; ++i) { // iterate the loop 8 times to process 32 registers
        dst[i] = SIMD_LOAD(src + SIMD_WIDTH * i);
    }
}

inline void simd_fma(float32x4_t* dst, float32x4_t* src_m_l, float32x4_t src_m_r, float32x4_t* src_a)
{
#pragma unroll
    for (size_t i = 0; i < 8; ++i) { // iterate the loop 8 times to process 32 registers
        dst[i] = SIMD_FMA(src_m_l[i], src_m_r, src_a[i]);
    }
}

inline void simd_fma_scalar(float32x4_t* dst, float32x4_t* src_m_l, float32x4_t src_m_r, float32x4_t src_a)
{
#pragma unroll
    for (size_t i = 0; i < 8; ++i) { // iterate the loop 8 times to process 32 registers
        dst[i] = SIMD_FMA(src_m_l[i], src_m_r, src_a);
    }
}

inline void simd_mul(float32x4_t* dst, float32x4_t* src_a_l, float32x4_t src_a_r)
{
#pragma unroll
    for (size_t i = 0; i < 8; ++i) { // iterate the loop 8 times to process 32 registers
        dst[i] = SIMD_MUL(src_a_l[i], src_a_r);
    }
}

inline void simd_mul_ptr(float32x4_t* dst, float32x4_t* src_a_l, float32x4_t* src_a_r)
{
#pragma unroll
    for (size_t i = 0; i < 8; ++i) { // iterate the loop 8 times to process 32 registers
        dst[i] = SIMD_MUL(src_a_l[i], src_a_r[i]);
    }
}

inline void simd_sqrt(float32x4_t* dst, float32x4_t* src)
{
#pragma unroll
    for (size_t i = 0; i < 8; ++i) { // iterate the loop 8 times to process 32 registers
        dst[i] = SIMD_SQRT(src[i]);
    }
}

inline void simd_div(float32x4_t* dst, float32x4_t* src_a_l, float32x4_t* src_a_r)
{
#pragma unroll
    for (size_t i = 0; i < 8; ++i) { // iterate the loop 8 times to process 32 registers
        dst[i] = SIMD_DIV(src_a_l[i], src_a_r[i]);
    }
}

// added for SIMD FWD/BWD ----------------------------------------------
inline void simd_add(float32x4_t* dst, float32x4_t* src_a, float32x4_t* src_b) {
#pragma unroll
    for (size_t i = 0; i < 8; ++i) { // iterate the loop 8 times to process 32 registers
        dst[i] = SIMD_ADD(src_a[i], src_b[i]);
    }
}

inline void simd_add_scalar(float32x4_t* dst, float32x4_t* src_a, float32x4_t src_b) {
#pragma unroll
    for (size_t i = 0; i < 8; ++i) { // iterate the loop 8 times to process 32 registers
        dst[i] = SIMD_ADD(src_a[i], src_b);
    }
}

inline void simd_sub(float32x4_t* dst, float32x4_t* src_a, float32x4_t* src_b) {
#pragma unroll
    for (size_t i = 0; i < 8; ++i) {
        dst[i] = SIMD_SUB(src_a[i], src_b[i]);
    }
}

inline void simd_sub_scalar(float32x4_t* dst, float32x4_t* src_a, float32x4_t src_b) {
#pragma unroll
    for (size_t i = 0; i < 8; ++i) {
        dst[i] = SIMD_SUB(src_a[i], src_b);
    }
}

// added FMA function
inline void simd_fma_ptr(float32x4_t* dst, float32x4_t* src_a, float32x4_t* src_b, float32x4_t* src_c) {
#pragma unroll
    for (size_t i = 0; i < 8; ++i) {
        dst[i] = SIMD_FMA(src_a[i], src_b[i], src_c[i]);
    }
}

// add ACCUM function
inline float simd_accum(float32x4_t* src) {
#pragma unroll
    float sum = 0.0f;
    for (size_t i = 0; i < 8; ++i) {
        sum += SIMD_ACCUM(src[i]);
    }
    return sum;
}

inline void simd_div_scalar(float32x4_t* dst, float32x4_t src_a_l, float32x4_t* src_a_r)
{
#pragma unroll
    for (size_t i = 0; i < 8; ++i) { // iterate the loop 8 times to process 32 registers
        dst[i] = SIMD_DIV(src_a_l, src_a_r[i]);
    }
}

#endif // end of SIMD_H
