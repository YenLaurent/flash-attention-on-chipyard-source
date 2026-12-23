#include <stdio.h>
#include <stdint.h>
#include <stdlib.h>
#include <riscv_vector.h>
#include <float.h>

#include "include/gemmini_testutils.h"
#include "include/gemmini.h"
#include "include/gemmini_params.h"
#include "bareMetalC/flash_attn_on_riscv_npu/flash_attention.h"

// 找到尺寸为n的float向量最大值，返回float标量结果到output指针处
// 参数m_old是之前计算得到的最大值，用于和当前计算的最大值比较，适用于Flash Attention
void rvv_max_fp32(const float *input, float *output, const float m_old, size_t n) {
    size_t vl;

    // 初始化存放最大值的向量寄存器，将负无穷的浮点数转为向量
    vfloat32m8_t max_vector = __riscv_vfmv_v_f_f32m8(-FLT_MAX, __riscv_vsetvlmax_e32m8());  // 初始化所有元素
    vfloat32m1_t max_scalar = __riscv_vfmv_v_f_f32m1(m_old, __riscv_vsetvl_e32m1(1)); // 只初始化第一个元素

    for (; n>0; n-=vl, input+=vl) {
        // 配置Chunk大小
        vl = __riscv_vsetvl_e32m8(n);
        // 加载数据
        vfloat32m8_t v_data = __riscv_vle32_v_f32m8(input, vl);
        // 计算当前Chunk的最大值（不规约）
        max_vector = __riscv_vfmax_vv_f32m8_tu(max_vector, max_vector, v_data, vl);
    }
    // 将最大值向量规约为标量
    max_scalar = __riscv_vfredmax_vs_f32m8_f32m1(max_vector, max_scalar, __riscv_vsetvlmax_e32m8());
    *output = __riscv_vfmv_f_s_f32m1_f32(max_scalar);
}

void rvv_sum_fp32(const float *input, float *output, const float sum_old, size_t n) {
    size_t vl;
    // 初始化和存放寄存器
    vfloat32m1_t sum_scalar = __riscv_vfmv_v_f_f32m1(sum_old, __riscv_vsetvl_e32m1(1)); // 只初始化第一个元素即可
    vfloat32m8_t sum_vector = __riscv_vfmv_v_f_f32m8(0.0f, __riscv_vsetvlmax_e32m8()); // 初始化全部元素

    // 计算向量和
    for (; n>0; n-=vl, input+=vl) {
        vl = __riscv_vsetvl_e32m8(n);
        vfloat32m8_t v_data = __riscv_vle32_v_f32m8(input, vl);
        sum_vector = __riscv_vfadd_vv_f32m8_tu(sum_vector, sum_vector, v_data, vl);
    }
    // 规约
    sum_scalar = __riscv_vfredusum_vs_f32m8_f32m1(sum_vector, sum_scalar, __riscv_vsetvlmax_e32m8());
    *output = __riscv_vfmv_f_s_f32m1_f32(sum_scalar);
}

// 基于Schraudolph方法计算指数，input和output应当具有相同长度
void rvv_expp_fp32(const float *input, float *output, size_t n) {
    size_t vl;
    // 常量
    const float ln2_inv = 1.442695040889634f;
    const float alpha = 0.21875f;
    const float beta = 0.4375f;
    const float gamma_1 = 3.296875f;
    const float gamma_2 = 2.171875f;

    for (; n>0; n-=vl, input+=vl, output+=vl) {
        // 为了尽可能减少寄存器使用数量，增大LMUL，以下代码重复利用了大部分变量
        vl = __riscv_vsetvl_e32m4(n);
        vfloat32m4_t v1 = __riscv_vle32_v_f32m4(input, vl);
        //* 5. 采用Schraudolph方法计算指数近似值
        // 准备数据
        v1 = __riscv_vfmul_vf_f32m4(v1, ln2_inv, vl);   // v1 = v1 * ln2_inv
        vint32m4_t x_int = __riscv_vfcvt_rtz_x_f_v_i32m4(v1, vl);// x_int = x_int
        vfloat32m4_t v2 = __riscv_vfcvt_f_x_v_f32m4(x_int, vl); // v2 = x_int as float
        v1 = __riscv_vfsub_vv_f32m4(v1, v2, vl);    // v1 = x_frac
        // 如果x_frac < 0，说明RTZ并没有向下取整（如-1.5变成-1而非-2）
        // 此时需要x_int减1, x_frac加1.0
        // 1. 生成负数掩码
        vbool8_t mask_neg = __riscv_vmflt_vf_f32m4_b8(v1, 0.0f, vl);
        // 2. 修正x_int (在mask为true时减1)
        x_int = __riscv_vsub_vx_i32m4_mu(mask_neg, x_int, x_int, 1, vl);// x_int = x_int
        // 3. 修正x_frac (在mask为true时加1.0)
        v1 = __riscv_vfadd_vf_f32m4_mu(mask_neg, v1, v1, 1.0f, vl);// v1 = x_frac
        // 修正多项式
        // p_high
        v2 = __riscv_vfrsub_vf_f32m4(v1, 1.0f, vl);                     // v2 = 1 - x_frac
        v2 = __riscv_vfmul_vf_f32m4(v2, beta, vl);                      // v2 = (1 - x_frac) * beta
        vfloat32m4_t v3 = __riscv_vfadd_vf_f32m4(v1, gamma_2, vl);      // v3 = x_frac + gamma_2
        v2 = __riscv_vfmul_vv_f32m4(v2, v3, vl);                        // v2 = beta * (1-x_frac) * (x_frac+gamma_2)
        v3 = __riscv_vfrsub_vf_f32m4(v2, 1.0f, vl);                     //* v3 = p_high = 1 - v2
        // p_low
        v2 = __riscv_vfadd_vf_f32m4(v1, gamma_1, vl);   // v2 = x_frac + gamma_1
        v2 = __riscv_vfmul_vf_f32m4(v2, alpha, vl);     // v2 = alpha * (x_frac + gamma_1)
        v2 = __riscv_vfmul_vv_f32m4(v2, v1, vl);        //* v2 = p_low = v2 * x_frac
        // 利用掩码合并高低部分
        vbool8_t mask = __riscv_vmfge_vf_f32m4_b8(v1, 0.5f, vl);
        v2 = __riscv_vmerge_vvm_f32m4(v2, v3, mask, vl);   //* v2 = p
        // 最终结果
        x_int = __riscv_vadd_vx_i32m4(x_int, 127, vl);          // x_int = x_int + 127
        x_int = __riscv_vmax_vx_i32m4(x_int, 0, vl);            // max(x_int, 0) - 处理极小值
        x_int = __riscv_vmin_vx_i32m4(x_int, 255, vl);          // min(x_int, 255) - 处理极大值
        x_int = __riscv_vsll_vx_i32m4(x_int, 23, vl);           // x_int = (x_int + 127) << 23
        v1 = __riscv_vreinterpret_v_i32m4_f32m4(x_int);         //* v1 = 2^x_int，解释为浮点数
        v1 = __riscv_vfmacc_vv_f32m4(v1, v1, v2, vl);           //* v1 = v1 * (1+v2)
        //* 6. 指数值当场乘以缩放因子127
        v1 = __riscv_vfmul_vf_f32m4(v1, 127.0f, vl);            // v1 = v1 * 127.0f
        // 存回输出矩阵
        __riscv_vse32_v_f32m4(output, v1, vl);
    }
}

// 基于Schraudolph方法计算指数，input和output应当具有相同长度
// 该版本在计算过程中使用了max值进行数值稳定化处理：output = exp(input - max)
void rvv_safe_expp_fp32(const float *input, const float max, float *output, size_t n) {
    size_t vl;
    // 常量
    const float ln2_inv = 1.442695040889634f;
    const float alpha = 0.21875f;
    const float beta = 0.4375f;
    const float gamma_1 = 3.296875f;
    const float gamma_2 = 2.171875f;

    for (; n>0; n-=vl, input+=vl, output+=vl) {
        // 为了尽可能减少寄存器使用数量，增大LMUL，以下代码重复利用了大部分变量
        vl = __riscv_vsetvl_e32m4(n);
        vfloat32m4_t v1 = __riscv_vle32_v_f32m4(input, vl);
        //* 5. 采用Schraudolph方法计算指数近似值
        v1 = __riscv_vfsub_vf_f32m4(v1, max, vl);       // v1 = v1 - max
        // 准备数据
        v1 = __riscv_vfmul_vf_f32m4(v1, ln2_inv, vl);   // v1 = v1 * ln2_inv
        vint32m4_t x_int = __riscv_vfcvt_rtz_x_f_v_i32m4(v1, vl);// x_int = x_int
        vfloat32m4_t v2 = __riscv_vfcvt_f_x_v_f32m4(x_int, vl); // v2 = x_int as float
        v1 = __riscv_vfsub_vv_f32m4(v1, v2, vl);    // v1 = x_frac
        // 如果x_frac < 0，说明RTZ并没有向下取整（如-1.5变成-1而非-2）
        // 此时需要x_int减1, x_frac加1.0
        // 1. 生成负数掩码
        vbool8_t mask_neg = __riscv_vmflt_vf_f32m4_b8(v1, 0.0f, vl);
        // 2. 修正x_int (在mask为true时减1)
        x_int = __riscv_vsub_vx_i32m4_mu(mask_neg, x_int, x_int, 1, vl);// x_int = x_int
        // 3. 修正x_frac (在mask为true时加1.0)
        v1 = __riscv_vfadd_vf_f32m4_mu(mask_neg, v1, v1, 1.0f, vl);// v1 = x_frac
        // 修正多项式
        // p_high
        v2 = __riscv_vfrsub_vf_f32m4(v1, 1.0f, vl);                     // v2 = 1 - x_frac
        v2 = __riscv_vfmul_vf_f32m4(v2, beta, vl);                      // v2 = (1 - x_frac) * beta
        vfloat32m4_t v3 = __riscv_vfadd_vf_f32m4(v1, gamma_2, vl);      // v3 = x_frac + gamma_2
        v2 = __riscv_vfmul_vv_f32m4(v2, v3, vl);                        // v2 = beta * (1-x_frac) * (x_frac+gamma_2)
        v3 = __riscv_vfrsub_vf_f32m4(v2, 1.0f, vl);                     //* v3 = p_high = 1 - v2
        // p_low
        v2 = __riscv_vfadd_vf_f32m4(v1, gamma_1, vl);   // v2 = x_frac + gamma_1
        v2 = __riscv_vfmul_vf_f32m4(v2, alpha, vl);     // v2 = alpha * (x_frac + gamma_1)
        v2 = __riscv_vfmul_vv_f32m4(v2, v1, vl);        //* v2 = p_low = v2 * x_frac
        // 利用掩码合并高低部分
        vbool8_t mask = __riscv_vmfge_vf_f32m4_b8(v1, 0.5f, vl);
        v2 = __riscv_vmerge_vvm_f32m4(v2, v3, mask, vl);   //* v2 = p
        // 最终结果
        x_int = __riscv_vadd_vx_i32m4(x_int, 127, vl);          // x_int = x_int + 127
        x_int = __riscv_vmax_vx_i32m4(x_int, 0, vl);            // max(x_int, 0) - 处理极小值
        x_int = __riscv_vmin_vx_i32m4(x_int, 255, vl);          // min(x_int, 255) - 处理极大值
        x_int = __riscv_vsll_vx_i32m4(x_int, 23, vl);           // x_int = (x_int + 127) << 23
        v1 = __riscv_vreinterpret_v_i32m4_f32m4(x_int);         //* v1 = 2^x_int，解释为浮点数
        v1 = __riscv_vfmacc_vv_f32m4(v1, v1, v2, vl);           //* v1 = v1 * (1+v2)
        //* 6. 指数值当场乘以缩放因子127
        v1 = __riscv_vfmul_vf_f32m4(v1, 127.0f, vl);            // v1 = v1 * 127.0f
        // 存回输出矩阵
        __riscv_vse32_v_f32m4(output, v1, vl);
    }
}

// 实现归一化：output = input / sum
void rvv_norm_fp32(const float *input, const float sum, float *output, size_t n) {
    size_t vl;
    const float sum_inv = 1.0f / sum;

    for (; n>0; n-=vl, input+=vl, output += vl) {
        vl = __riscv_vsetvl_e32m8(n);
        vfloat32m8_t v_data = __riscv_vle32_v_f32m8(input, vl);
        vfloat32m8_t norm = __riscv_vfmul_vf_f32m8(v_data, sum_inv, vl);
        __riscv_vse32_v_f32m8(output, norm, vl);
    }
}

// 单元素的Schraudolph指数计算，FP32版本，与RVV的实现完全一致
static inline float schraudolph_expp_fp32_scalar(float x) {
    // 指数计算需要的常量
    const float ln2_inv = 1.442695040889634f;
    const float alpha = 0.21875f;
    const float beta = 0.4375f;
    const float gamma_1 = 3.296875f;
    const float gamma_2 = 2.171875f;

    x = x * ln2_inv;
    int32_t x_int = (int32_t)x; // RTZ
    float x_frac = x - (float)x_int;

    // 修正负小数
    if (x_frac < 0.0f) {
        x_int -= 1;
        x_frac += 1.0f;
    }

    // 多项式近似
    float p;
    if (x_frac >= 0.5f) {
        p = 1.0f - beta * (1.0f - x_frac) * (x_frac + gamma_2);
    }
    else {
        p = alpha * x_frac * (x_frac + gamma_1);
    }

    // 构造2^x_int
    int exp_bits = x_int + 127;
    if (exp_bits < 0) exp_bits = 0;
    if (exp_bits > 255) exp_bits = 255;
    
    union {float f; int i;} u;
    // union是一种用户自定义数据类型，类似结构体，但是所有成员都共享同一块内存空间
    // 改变其中一个变量，另一个变量的值也会随之改变
    // 用union.member的方式访问成员
    u.i = exp_bits << 23;
    
    return u.f * (1.0f + p);
}

/*
 *  严格按照Int Flash Attention伪代码第10-12行流程实现Online Safe Softmax
 *  max与exp的计算均在FP32精度下进行，exp结果得出后，当场将其乘上INT8缩放因子（127），但暂不量化
 *  因此，得到的rowsum l严格意义上来说为l*127（便于Flash Attention后续进行反量化）
 *  不进行归一化操作，得到的P也为未归一化的P
 *  同时，为了尽可能减少变量所用寄存器数目，对大部分中间变量进行了复用，以支持更高的LMUL
 *  输入:
    S: 指向输入矩阵的指针，形状为(Br, Bc)
    m_old: 上一分块得到的行最大值标量
    l_old: 此前分块得到的行和标量
    n: 矩阵行长度，即Bc
 *  输出:
    P_unnorm: 指向未归一化输出矩阵的指针，形状为(Br, Bc)
    l: 当前分块及此前分块的行和标量
*/
void rvv_softmax_fp32(const float *S, const float m_old, float l_old, float *P_unnorm, float *l, size_t n) {
    size_t vl;

    //! --------------------LOOP 1: 计算行最大值 ---------------------
    // 初始化存放最大值的向量寄存器，将负无穷的浮点数转为向量
    vfloat32m8_t max_vector = __riscv_vfmv_v_f_f32m8(-FLT_MAX, __riscv_vsetvlmax_e32m8());  // 初始化所有元素
    vfloat32m1_t max_scalar = __riscv_vfmv_v_f_f32m1(m_old, __riscv_vsetvl_e32m1(1));       // 只初始化第一个元素

    for (size_t offset=0, num=n; num>0; num-=vl, offset+=vl) {
        //* 1. 设置处理元素步长
        vl = __riscv_vsetvl_e32m8(num);
        //* 2. 加载数据
        vfloat32m8_t v_data = __riscv_vle32_v_f32m8(S+offset, vl);
        //* 3. 计算最大值（不归约）
        max_vector = __riscv_vfmax_vv_f32m8_tu(max_vector, max_vector, v_data, vl);
    }
    //* 4. 归约最大值
    max_scalar = __riscv_vfredmax_vs_f32m8_f32m1(max_vector, max_scalar, __riscv_vsetvlmax_e32m8());
    float max = __riscv_vfmv_f_s_f32m1_f32(max_scalar);

    //! --------------------LOOP 2: 计算指数与指数和 ---------------------
    // 指数计算需要的常量
    const float ln2_inv = 1.442695040889634f;
    const float alpha = 0.21875f;
    const float beta = 0.4375f;
    const float gamma_1 = 3.296875f;
    const float gamma_2 = 2.171875f;

    // 初始化和存放寄存器
    l_old = l_old * schraudolph_expp_fp32_scalar(m_old - max);
    vfloat32m4_t sum_vector = __riscv_vfmv_v_f_f32m4(0.0f, __riscv_vsetvlmax_e32m4());      // 初始化全部元素
    vfloat32m1_t sum_scalar = __riscv_vfmv_v_f_f32m1(l_old, __riscv_vsetvl_e32m1(1));       // 只初始化第一个元素即可

    for (size_t offset=0, num=n; num>0; num-=vl, offset+=vl) {
        // 为了尽可能减少寄存器使用数量，增大LMUL，以下代码重复利用了大部分变量
        vl = __riscv_vsetvl_e32m4(num);
        vfloat32m4_t v1 = __riscv_vle32_v_f32m4(S+offset, vl);
        //* 5. 采用Schraudolph方法计算指数近似值
        v1 = __riscv_vfsub_vf_f32m4(v1, max, vl);       // v1 = v1 - max
        // 准备数据
        v1 = __riscv_vfmul_vf_f32m4(v1, ln2_inv, vl);   // v1 = v1 * ln2_inv
        vint32m4_t x_int = __riscv_vfcvt_rtz_x_f_v_i32m4(v1, vl);// x_int = x_int
        vfloat32m4_t v2 = __riscv_vfcvt_f_x_v_f32m4(x_int, vl); // v2 = x_int as float
        v1 = __riscv_vfsub_vv_f32m4(v1, v2, vl);    // v1 = x_frac
        // 如果x_frac < 0，说明RTZ并没有向下取整（如-1.5变成-1而非-2）
        // 此时需要x_int减1, x_frac加1.0
        // 1. 生成负数掩码
        vbool8_t mask_neg = __riscv_vmflt_vf_f32m4_b8(v1, 0.0f, vl);
        // 2. 修正x_int (在mask为true时减1)
        x_int = __riscv_vsub_vx_i32m4_mu(mask_neg, x_int, x_int, 1, vl);// x_int = x_int
        // 3. 修正x_frac (在mask为true时加1.0)
        v1 = __riscv_vfadd_vf_f32m4_mu(mask_neg, v1, v1, 1.0f, vl);// v1 = x_frac
        // 修正多项式
        // p_high
        v2 = __riscv_vfrsub_vf_f32m4(v1, 1.0f, vl);                     // v2 = 1 - x_frac
        v2 = __riscv_vfmul_vf_f32m4(v2, beta, vl);                      // v2 = (1 - x_frac) * beta
        vfloat32m4_t v3 = __riscv_vfadd_vf_f32m4(v1, gamma_2, vl);      // v3 = x_frac + gamma_2
        v2 = __riscv_vfmul_vv_f32m4(v2, v3, vl);                        // v2 = beta * (1-x_frac) * (x_frac+gamma_2)
        v3 = __riscv_vfrsub_vf_f32m4(v2, 1.0f, vl);                     //* v3 = p_high = 1 - v2
        // p_low
        v2 = __riscv_vfadd_vf_f32m4(v1, gamma_1, vl);   // v2 = x_frac + gamma_1
        v2 = __riscv_vfmul_vf_f32m4(v2, alpha, vl);     // v2 = alpha * (x_frac + gamma_1)
        v2 = __riscv_vfmul_vv_f32m4(v2, v1, vl);        //* v2 = p_low = v2 * x_frac
        // 利用掩码合并高低部分
        vbool8_t mask = __riscv_vmfge_vf_f32m4_b8(v1, 0.5f, vl);
        v2 = __riscv_vmerge_vvm_f32m4(v2, v3, mask, vl);   //* v2 = p
        // 最终结果
        x_int = __riscv_vadd_vx_i32m4(x_int, 127, vl);          // x_int = x_int + 127
        x_int = __riscv_vmax_vx_i32m4(x_int, 0, vl);            // max(x_int, 0) - 处理极小值
        x_int = __riscv_vmin_vx_i32m4(x_int, 255, vl);          // min(x_int, 255) - 处理极大值
        x_int = __riscv_vsll_vx_i32m4(x_int, 23, vl);           // x_int = (x_int + 127) << 23
        v1 = __riscv_vreinterpret_v_i32m4_f32m4(x_int);         //* v1 = 2^x_int，解释为浮点数
        v1 = __riscv_vfmacc_vv_f32m4(v1, v1, v2, vl);           //* v1 = v1 * (1+v2)
        //* 6. 指数值当场乘以缩放因子127
        v1 = __riscv_vfmul_vf_f32m4(v1, 127.0f, vl);            // v1 = v1 * 127.0f
        // 存回输出矩阵
        __riscv_vse32_v_f32m4(P_unnorm+offset, v1, vl);
        //* 7. 累加指数和作为归一化分母
        sum_vector = __riscv_vfadd_vv_f32m4_tu(sum_vector, sum_vector, v1, vl);
    }
    //* 8. 归约指数和
    sum_scalar = __riscv_vfredusum_vs_f32m4_f32m1(sum_vector, sum_scalar, __riscv_vsetvlmax_e32m4());
    *l = __riscv_vfmv_f_s_f32m1_f32(sum_scalar);
}

int main() {
    vectors_setup();

    printf("Starting Softmax RVV Cycle Count Measurement...\n");

    //! 1. 随机初始化S
    static float S[BR][BC];

    init_S_normal_fp32(S, 42, 0.0f, 1.0f);

    printf("    Initialized S matrix of shape %dx%d with N(0, 1) distribution.\n    The first 5 elements of S are: ", BR, BC);
    print_float32_6dp(S[0][0]);
    printf(", ");
    print_float32_6dp(S[0][1]);
    printf(", ");
    print_float32_6dp(S[0][2]);
    printf(", ");
    print_float32_6dp(S[0][3]);
    printf(", ");
    print_float32_6dp(S[0][4]);
    printf("\n");

    //! 2. 计算 m = max(m_old, rowmax(S))
    static float m[BR];

    uint32_t t0 = read_cycles();
    for (uint16_t r=0; r<BR; r++) {
        rvv_max_fp32((float *)S[r], &m[r], -FLT_MAX, BC);
    }
    uint32_t t1 = read_cycles();

    printf("Step 1: Row Max Calculation Finished, Cycles: %d cycles\n", t1 - t0);
    printf("    The max value of the first row is: ");
    print_float32_6dp(m[0]);
    printf("\n");

    //! 3. 计算 P = exp(S - m)
    static float P_unnorm[BR][BC];

    t0 = read_cycles();
    for (uint16_t r=0; r<BR; r++) {
        rvv_safe_expp_fp32((float *)S[r], m[r], (float *)P_unnorm[r], BC);
    }
    t1 = read_cycles();

    printf("Step 2: Exponentiation Calculation Finished, Cycles: %d cycles\n", t1 - t0);
    printf("    The first 5 elements of P (unnormalized) are: ");
    print_float32_6dp(P_unnorm[0][0]);
    printf(", ");
    print_float32_6dp(P_unnorm[0][1]);
    printf(", ");
    print_float32_6dp(P_unnorm[0][2]);
    printf(", ");
    print_float32_6dp(P_unnorm[0][3]);
    printf(", ");
    print_float32_6dp(P_unnorm[0][4]);
    printf("\n");

    //! 4. 计算 l = exp(m_old - m) * l_old + rowsum(P)
    static float sum[BR];

    t0 = read_cycles();
    for (uint16_t r=0; r<BR; r++) {
        //* 简单起见，设exp(m_old - m) * l_old为0
        rvv_sum_fp32((float *)P_unnorm[r], &sum[r], 0.0f, BC);
    }
    t1 = read_cycles();
    printf("Step 3: Row Sum Calculation Finished, Cycles: %d cycles\n", t1 - t0);
    printf("    The row sum value of the first row is: ");
    print_float32_6dp(sum[0]);
    printf("\n");

    //! 5. 计算 P = P_unnorm / l
    static float P[BR][BC];

    t0 = read_cycles();
    for (uint16_t r=0; r<BR; r++) {
        rvv_norm_fp32((float *)P_unnorm[r], sum[r], (float *)P, BC);
    }
    t1 = read_cycles();

    printf("Step 4: Normalization Calculation Finished, Cycles: %d cycles\n", t1 - t0);
    printf("    The first 5 elements of P (normalized) are: ");
    print_float32_6dp(P[0][0]);
    printf(", ");
    print_float32_6dp(P[0][1]);
    printf(", ");
    print_float32_6dp(P[0][2]);
    printf(", ");
    print_float32_6dp(P[0][3]);
    printf(", ");
    print_float32_6dp(P[0][4]);
    printf("\n");
    printf("Softmax RVV Cycle Count Measurement Finished.\n");
    
    return 0;
}