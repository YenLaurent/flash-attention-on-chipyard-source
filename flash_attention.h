#ifndef FLASH_ATTENTION_H
#define FLASH_ATTENTION_H

#include <stdint.h>
#include <stdio.h>
#include <math.h>
#include <bareMetalC/flash_attn_on_riscv_npu/random_data.h>
#include <riscv_vector.h>

#ifndef __STDC_WANT_IEC_60559_TYPES_EXT__
#define __STDC_WANT_IEC_60559_TYPES_EXT__ 1
#endif

#ifndef BATCH_SIZE
#define BATCH_SIZE 1
#endif

#ifndef NUM_HEADS
#define NUM_HEADS 1
#endif

#ifndef SEQ_LEN
#define SEQ_LEN 256
#endif

#ifndef HEAD_DIM
#define HEAD_DIM 64
#endif

#ifndef BR
#define BR 128
#endif

#ifndef BC
#define BC 256
#endif

#ifndef QK_SCALE
#define QK_SCALE (1.0f/sqrtf((float)HEAD_DIM))
#endif

#ifndef USE_FP16
#define USE_FP16 false
#endif

#ifndef FLT16_MAX
    #ifdef __FLT16_MAX__
        #define FLT16_MAX __FLT16_MAX__
    #else
        #define FLT16_MAX 3.40282346638528859811704183484516925e+38F
    #endif
#endif

// Baremetal initialization function
#ifdef BAREMETAL
    int errno;
    int *__errno(void) { return &errno; }
    /**
     * @brief Baremetal initialization function
     * 
     * 确保初始化过程不用向量指令
     * 
     * 必须在每一个主函数内手动引用
     */
    static inline void __attribute__((optimize("O0"), always_inline)) vectors_setup() {
        unsigned long mstatus;
        asm volatile("csrr %0, mstatus" : "=r"(mstatus));
        mstatus |= (1UL << 13); // FS = Initial
        mstatus |= (1UL << 9);  // VS = Initial
        asm volatile("csrw mstatus, %0" : : "r"(mstatus));
    }
#else
    static inline void vectors_setup() {}
#endif

/** 
 * @brief 正态分布随机矩阵生成函数（fp32）
 * @param state: 随机数生成器状态
 * @return: 随机数
 */
static inline uint32_t xorshift32(uint32_t *state) {
    uint32_t x = *state;
    x ^= x << 13;
    x ^= x >> 17;
    x ^= x << 5;
    *state = x;
    return x;
}

/**
 * @brief 生成一个 [0, 1) 区间的均匀分布随机数
 * @param state: 随机数生成器状态
 * @return: 均匀分布随机数
 */
static inline float rand_uniform01(uint32_t *state) {
    // 取高 24 bit 映射到 [0,1)
    uint32_t r = xorshift32(state);
    r >>= 8; // 24-bit
    return (float)r * (1.0f / 16777216.0f); // 2^24
}

/** 
 * @brief 生成两个独立的标准正态分布随机数（Marsaglia polar方法）
 * 
 * @param z0: 指向第一个随机数的指针
 * @param z1: 指向第二个随机数的指针
 * @param state: 随机数生成器状态
 */
static inline void rand_normal2(float *z0, float *z1, uint32_t *state) {
    float u, v, s;
    do {
        // u,v ~ Uniform(-1,1)
        u = 2.0f * rand_uniform01(state) - 1.0f;
        v = 2.0f * rand_uniform01(state) - 1.0f;
        s = u*u + v*v;
    } while (s >= 1.0f || s == 0.0f);

    float factor = sqrtf(-2.0f * logf(s) / s);
    *z0 = u * factor;
    *z1 = v * factor;
}

/** 
 * @brief 初始化 S[BR][BC] ~ N(mu, sigma^2)
 * 
 * @param S: 指向输出矩阵的指针
 * @param seed: 随机种子
 * @param mu: 正态分布均值
 * @param sigma: 正态分布标准差
 */
static void init_S_normal_fp32(float S[BR][BC], uint32_t seed, float mu, float sigma) {
    uint32_t st = (seed == 0) ? 1u : seed;

    const int total = BR * BC;
    int idx = 0;
    while (idx < total) {
        float z0, z1;
        rand_normal2(&z0, &z1, &st);

        // 写第一个
        int r0 = idx / BC;
        int c0 = idx % BC;
        S[r0][c0] = mu + sigma * z0;
        idx++;

        // 写第二个（若没越界）
        if (idx < total) {
            int r1 = idx / BC;
            int c1 = idx % BC;
            S[r1][c1] = mu + sigma * z1;
            idx++;
        }
    }
}

/** 
 * @brief 初始化任意形状的矩阵（FP32）
 * 
 * @param data: 指向输出矩阵的指针
 * @param len: 矩阵元素数量
 * @param seed: 随机种子
 * @param mu: 正态分布均值
 * @param sigma: 正态分布标准差
 */
static void init_matrix_normal_fp32(float *data, int len, uint32_t seed, float mu, float sigma) {
    uint32_t st = (seed == 0) ? 1u : seed;

    int idx = 0;
    while (idx < len) {
        float z0, z1;
        rand_normal2(&z0, &z1, &st);

        // 写第一个
        data[idx] = mu + sigma * z0;
        idx++;

        // 写第二个（若没越界）
        if (idx < len) {
            data[idx] = mu + sigma * z1;
            idx++;
        }
    }
}

/** 
 * @brief 初始化任意形状的矩阵到INT8正态分布
 * 
 * 先生成正态分布的浮点数，然后直接类型转换到 INT8 范围 [-128, 127]
 * sigma 建议设为 40-50 左右，这样大部分值落在 [-127, 127] 范围内
 * 
 * @param data: 指向输出矩阵的指针
 * @param len: 矩阵元素数量
 * @param seed: 随机种子
 * @param mu: 正态分布均值
 * @param sigma: 正态分布标准差
 */
static void init_matrix_normal_int8(elem_t *data, int len, uint32_t seed, float mu, float sigma) {
    uint32_t st = (seed == 0) ? 1u : seed;

    int idx = 0;
    while (idx < len) {
        float z0, z1;
        rand_normal2(&z0, &z1, &st);

        // 生成正态分布值并裁剪到 INT8 范围
        float val0 = mu + sigma * z0;
        if (val0 > 127.0f)  val0 = 127.0f;
        if (val0 < -128.0f) val0 = -128.0f;
        data[idx] = (elem_t)(val0 + (val0 >= 0 ? 0.5f : -0.5f));  // 四舍五入
        idx++;

        // 写第二个（若没越界）
        if (idx < len) {
            float val1 = mu + sigma * z1;
            if (val1 > 127.0f)  val1 = 127.0f;
            if (val1 < -128.0f) val1 = -128.0f;
            data[idx] = (elem_t)(val1 + (val1 >= 0 ? 0.5f : -0.5f));
            idx++;
        }
    }
}

/** 
 * @brief 简单的Tensor Level量化函数（fp32 -> int8）
 * 
 * @param input: 指向输入浮点数组的指针
 * @param n: 元素数量
 * @param scale: 量化缩放因子，标量，均为乘法缩放
 * @param output: 指向输出量化后int8数组的指针
 */
static void quantize_fp32_to_int8(float *input, elem_t *output, int len, float scale) {
    for (int i=0; i<len; i++) {
        float scaled = input[i] * scale;
        if (scaled > 127.0f)    scaled = 127.0f;
        if (scaled < -128.0f)   scaled = -128.0f;
        output[i] = (elem_t)scaled;
    }
}

/** 
 * @brief RVV Tensor Level量化函数（fp32 -> int8）
 * 
 * @param input: 指向输入量化后int32数组的指针
 * @param n: 元素数量
 * @param scale: 反量化缩放因子，标量，均为乘法缩放
 * @param output: 指向输出浮点数组的指针
 */
static inline void rvv_quantize_fp32_int8(const float *input, int8_t *output, size_t n, const float scale) {
    size_t vl;

    for (; n>0; n-=vl, input+=vl, output+=vl) {
        vl = __riscv_vsetvl_e32m8(n);
        vfloat32m8_t v_data = __riscv_vle32_v_f32m8(input, vl);
        if (scale != 1.0f)  v_data = __riscv_vfmul_vf_f32m8(v_data, scale, vl);
        vint32m8_t v_data_int32 = __riscv_vfcvt_x_f_v_i32m8(v_data, vl);
        vint16m4_t v_data_int16 = __riscv_vnclip_wx_i16m4(v_data_int32, 0, __RISCV_VXRM_RNE, vl);
        vint8m2_t v_data_int8 = __riscv_vnclip_wx_i8m2(v_data_int16, 0, __RISCV_VXRM_RNE, vl);
        __riscv_vse8_v_i8m2(output, v_data_int8, vl);
    }
}

/** 
 * @brief RVV Tensor Level反量化函数（int32 -> float32）
 * 
 * @param input: 指向输入量化后int32数组的指针
 * @param n: 元素数量
 * @param scale: 反量化缩放因子，标量，均为乘法缩放
 * @param output: 指向输出浮点数组的指针
 */
static inline void rvv_dequantize_int32_fp32(const int32_t *input, float *output, size_t n, const float scale) {
    size_t vl;

    for (; n>0; n-=vl, input+=vl, output+=vl) {
        vl = __riscv_vsetvl_e32m8(n);
        vint32m8_t v_data_int32 = __riscv_vle32_v_i32m8(input, vl);
        vfloat32m8_t v_data_fp32 = __riscv_vfcvt_f_x_v_f32m8(v_data_int32, vl);
        if (scale != 1.0f)  v_data_fp32 = __riscv_vfmul_vf_f32m8(v_data_fp32, scale, vl);
        __riscv_vse32_v_f32m8(output, v_data_fp32, vl);
    }
}

/** 
 * @brief 6位小数浮点数打印函数
 * 
 * @param x: 待打印的数值
 */
static inline void print_float32_6dp(float x) {
    if (x != x) {
        printf("NaN");
        return; 
    }
    
    int neg = (x < 0.0f);
    double abs_x = neg ? (double)-x : (double)x;

    double scaled = abs_x * 1000000.0;
    uint64_t int_scaled = (uint64_t)scaled;
    double frac = scaled - (double)int_scaled;

    // Round to nearest, ties to even
    if (frac > 0.5 || (frac == 0.5 && (int_scaled % 2 != 0))) {
        int_scaled++;
    }

    uint64_t int_part = int_scaled / 1000000ULL;
    uint64_t frac_part = int_scaled % 1000000ULL;

    printf("%s%llu.%06llu", neg ? "-" : "", int_part, frac_part);
}

#endif