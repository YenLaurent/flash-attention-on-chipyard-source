#ifndef FLASH_ATTN_ON_RISCV_NPU_H
#define FLASH_ATTN_ON_RISCV_NPU_H

#include <stdint.h>
#include <stdio.h>
#include <bareMetalC/flash_attn_on_riscv_npu/random_data.h>

// 后备默认值：仅在Python生成代码未定义时生效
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
#define BC 128
#endif

#ifndef QK_SCALE
#define QK_SCALE (1.0f/sqrtf((float)HEAD_DIM))
#endif

//* ----------------------------
//* 裸机初始化函数
//* ----------------------------
#ifdef BAREMETAL
// 1. 标准化 errno (Keep it simple)
int errno;
int *__errno(void) { return &errno; }

// 2. 硬件初始化函数
// 使用 static inline 放在头文件里，防止多重定义错误
// 加上强制属性，确保初始化过程不用向量指令
//! 必须在每一个主函数内手动引用！
static inline void __attribute__((optimize("O0"), always_inline)) vectors_setup() {
    unsigned long mstatus;
    asm volatile("csrr %0, mstatus" : "=r"(mstatus));
    mstatus |= (1UL << 13); // FS = Initial
    mstatus |= (1UL << 9);  // VS = Initial
    asm volatile("csrw mstatus, %0" : : "r"(mstatus));
}

#else

// 如果不是 Baremetal (比如 Linux)，这个函数为空
static inline void vectors_setup() {}

#endif // BAREMETAL

//* ----------------------------
//* 正态分布随机矩阵生成函数（fp32）
//* ----------------------------
// 轻量 xorshift32：适合 baremetal；统计性能时建议固定 seed 以可复现
static inline uint32_t xorshift32(uint32_t *state) {
    uint32_t x = *state;
    x ^= x << 13;
    x ^= x >> 17;
    x ^= x << 5;
    *state = x;
    return x;
}

// 生成 [0, 1) 的 float（24-bit mantissa 精度足够做采样）
static inline float rand_uniform01(uint32_t *state) {
    // 取高 24 bit 映射到 [0,1)
    uint32_t r = xorshift32(state);
    r >>= 8; // 24-bit
    return (float)r * (1.0f / 16777216.0f); // 2^24
}

// Marsaglia polar：一次生成两个标准正态 N(0,1)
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

//* 初始化 S[BR][BC] ~ N(mu, sigma^2)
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

//* 初始化任意形状的矩阵（FP32）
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

//* 初始化任意形状的矩阵到INT8正态分布
// 先生成正态分布的浮点数，然后直接类型转换到 INT8 范围 [-128, 127]
// sigma 建议设为 40-50 左右，这样大部分值落在 [-127, 127] 范围内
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

//* ----------------------------
//* 简单的Tensor Level量化函数（fp32 -> int8）
//* ----------------------------
static void quantize_fp32_to_int8(float *input, elem_t *output, int len, float scale) {
    for (int i=0; i<len; i++) {
        float scaled = input[i] * scale;
        if (scaled > 127.0f)    scaled = 127.0f;
        if (scaled < -128.0f)   scaled = -128.0f;
        output[i] = (elem_t)scaled;
    }
}

//* -------------------------------------
//* 实现32位浮点数的打印：两位小数，无换行
//* 支持大数值（科学计数法）和常规打印
//* -------------------------------------
static inline void print_float32_4dp(float x) {
    // 处理特殊值
    if (x != x) {           // NaN
        printf("NaN");
        return;
    }
    
    // 处理负数
    int neg = 0;
    if (x < 0) {
        neg = 1;
        x = -x;
    }
    
    // 处理无穷大
    if (x > 3.4e38f) {
        printf("%sInf", neg ? "-" : "");
        return;
    }
    
    // 处理零
    if (x == 0.0f) {
        printf("0.00");
        return;
    }
    
    // 大数值使用科学计数法 (>= 1e7)
    if (x >= 1e7f) {
        int exp = 0;
        while (x >= 10.0f) { x /= 10.0f; exp++; }
        int int_part = (int)x;
        int frac_part = (int)((x - int_part) * 100.0f + 0.5f);
        if (frac_part >= 100) { int_part++; frac_part = 0; }
        printf("%s%d.%02de%d", neg ? "-" : "", int_part, frac_part, exp);
        return;
    }
    
    // 小数值使用科学计数法 (< 1e-4 且 > 0)
    if (x < 1e-4f) {
        int exp = 0;
        while (x < 1.0f) { x *= 10.0f; exp--; }
        int int_part = (int)x;
        int frac_part = (int)((x - int_part) * 100.0f + 0.5f);
        if (frac_part >= 100) { int_part++; frac_part = 0; }
        printf("%s%d.%02de%d", neg ? "-" : "", int_part, frac_part, exp);
        return;
    }
    
    // 常规范围 [1e-4, 1e7)：安全转换
    unsigned long long scaled = (unsigned long long)(x * 10000.0f + 0.5f);
    unsigned long long int_part = scaled / 10000;
    unsigned long long frac_part = scaled % 10000;
    printf("%s%llu.%04llu", neg ? "-" : "", int_part, frac_part);
}
#endif