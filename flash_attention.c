//////////////////////////////////////////////////////
//* 毕业设计的主程序：基于RVV与NPU的Flash Attention加速实现
// - 指数算法采用Schraudolph方法的多项式近似
// - Softmax实现采用Online Safe Softmax算法
// - 矩阵乘法部分采用Gemmini NPU加速，调用其顶层封装函数tiled_matmul_auto实现
// - 量化部分采用Int Flash Attention论文中的量化方案
// TODO: （如果有必要）使用sp_tiled_matmul中层封装函数实现Gemmini NPU的矩阵乘法部分，手动管理Scratchpad，实现Q_i的驻留优化
// TODO: Baseline实现后，探索如何优化调度
// （目前Softmax耗时比GEMM耗时高出一个数量级，可能的优化方向为：改变数据类型（FP16算Softmax）、优化系统级流水线、加入硬件Softmax单元）
//////////////////////////////////////////////////////

#include <stdio.h>
#include <stdint.h>
#include <stdlib.h>
#include <riscv_vector.h>
#include <float.h>
#include <string.h>

#include "include/gemmini_testutils.h"
#include "include/gemmini.h"
#include "include/gemmini_params.h"
#include "bareMetalC/flash_attn_on_riscv_npu/flash_attention.h"

// Cycle Counter
static size_t t_gemm1;      // QK^T
static size_t t_softmax;    // QK Scale & Dequantize & Masking & Softmax
static size_t t_gemm2;      // P * V
static size_t t_accum;      // Dequantize & Output Accumulate
static size_t t_norm;       // Normalization
static size_t t_single_head;// 单头总时间（包含上述所有步骤）
static size_t t_total;      // Total time

/** 
 * @brief 单元素的Schraudolph指数计算，FP32版本，与RVV的实现完全一致
 * 
 * @param x: 输入FP32浮点数
 * 
 * @return 指数结果
 */
static inline float schraudolph_expp_fp32_scalar(float x) {
    if (x < -87.0f) {
        return 0.0f;
    }
    const float ln2_inv = 1.442695040889634f;
    const float alpha = 0.21875f;
    const float beta = 0.4375f;
    const float gamma_1 = 3.296875f;
    const float gamma_2 = 2.171875f;

    x = x * ln2_inv;
    int32_t x_int = (int32_t)x;
    float x_frac = x - (float)x_int;

    if (x_frac < 0.0f) {
        x_int -= 1;
        x_frac += 1.0f;
    }

    float p;
    if (x_frac >= 0.5f) {
        p = 1.0f - beta * (1.0f - x_frac) * (x_frac + gamma_2);
    }
    else {
        p = alpha * x_frac * (x_frac + gamma_1);
    }

    int exp_bits = x_int + 127;
    if (exp_bits < 0) exp_bits = 0;
    if (exp_bits > 255) exp_bits = 255;
    
    union {float f; int i;} u;
    u.i = exp_bits << 23;
    
    return u.f * (1.0f + p);
}

/** 
 * @brief 单元素的Schraudolph指数计算，FP16版本，与RVV的实现完全一致
 * 
 * @param x: 输入FP16浮点数
 * 
 * @return 指数结果
 */
static inline _Float16 schraudolph_expp_fp16_scalar(_Float16 x) {
    if (x < (_Float16)-9.7) {
        return (_Float16)0.0;
    }
    const _Float16 ln2_inv = (_Float16)1.442695040889634;
    const _Float16 alpha = (_Float16)0.21875;
    const _Float16 beta = (_Float16)0.4375;
    const _Float16 gamma_1 = (_Float16)3.296875;
    const _Float16 gamma_2 = (_Float16)2.171875;

    x = x * ln2_inv;
    int32_t x_int = (int32_t)x;
    _Float16 x_frac = x - (_Float16)x_int;

    if (x_frac < (_Float16)0.0) {
        x_int -= 1;
        x_frac += (_Float16)1.0;
    }

    _Float16 p;
    if (x_frac >= (_Float16)0.5) {
        p = (_Float16)1.0 - beta * ((_Float16)1.0 - x_frac) * (x_frac + gamma_2);
    }
    else {
        p = alpha * x_frac * (x_frac + gamma_1);
    }

    int exp_bits = x_int + 15;                  // FP16的指数偏移为15
    if (exp_bits < 0) exp_bits = 0;
    if (exp_bits > 31) exp_bits = 31;
    
    union {_Float16 f; uint16_t i;} u;
    u.i = exp_bits << 10;
    
    return u.f * ((_Float16)1.0 + p);
}


/**
 * @brief 严格按照Int Flash Attention伪代码第10-12行流程实现Online Safe Softmax
 * 
 * max与exp的计算均在**FP32**精度下进行，exp结果得出后，当场将其乘上INT8缩放因子（127），并量化为INT8输出
 * 
 * 因此，得到的rowsum `l`严格意义上来说为`l*127`（便于Flash Attention后续进行反量化）
 * 
 * 不进行归一化操作，得到的P也为未归一化的、乘了127的P(int8)
 * 
 * 同时，为了尽可能减少变量所用寄存器数目，对大部分中间变量进行了复用，以支持更高的LMUL
 * 
 * @note 2026/2/8 更新：融合了Causal Mask的处理逻辑
 * 
 * @param S: float32, shape: (Br, Bc)，指向输入矩阵的指针
 * @param m_old: float32, shape: (Br, )，上一分块得到的行最大值标量
 * @param l_old: float32, shape: (Br, )，此前分块得到的行和标量
 * @param n: 矩阵行长度，即Bc
 * @param is_causal: 是否启用Causal Mask
 * @param global_row: 当前分块当前向量的全局行起始索引（用于Causal Mask）
 * @param global_col: 当前分块的全局列起始索引（用于Causal Mask）
 * @param P_unnorm: int8, shape: (Br, Bc)，指向未归一化输出矩阵的指针
 * @param l: float32, shape: (Br, )，当前分块及此前分块的行和标量
 * @param m: float32, shape: (Br, )，当前分块及此前分块的行最大值标量
 */
void rvv_softmax_fp32(
    const float *S,
    const float m_old,
    float l_old,
    elem_t *P_unnorm,
    float *l,
    float *m,
    size_t n,
    bool is_causal,
    const int global_row,
    const int global_col
) {
    size_t vl;

    //* --------------------LOOP 1: 计算行最大值 ---------------------
    vfloat32m8_t max_vector = __riscv_vfmv_v_f_f32m8(-FLT_MAX, __riscv_vsetvlmax_e32m8());  // 初始化所有元素
    vfloat32m1_t max_scalar = __riscv_vfmv_v_f_f32m1(m_old, __riscv_vsetvl_e32m1(1));       // 只初始化第一个元素

    for (size_t offset=0, num=n; num>0; num-=vl, offset+=vl) {
        int curr_col_start = global_col + offset;
        if (is_causal && (curr_col_start > global_row)) break;
        
        //* 1. 设置处理元素步长
        if (is_causal) {
            size_t valid_count = (size_t)(global_row - curr_col_start + 1);
            if (valid_count < num)
                vl = __riscv_vsetvl_e32m8(valid_count);
            else
                vl = __riscv_vsetvl_e32m8(num);
        } 
        else
            vl = __riscv_vsetvl_e32m8(num);

        //* 2. 加载数据
        vfloat32m8_t v_data = __riscv_vle32_v_f32m8(S+offset, vl);

        //* 3. 计算最大值（不归约）
        max_vector = __riscv_vfmax_vv_f32m8(max_vector, v_data, vl);
    }
    //* 4. 归约最大值
    max_scalar = __riscv_vfredmax_vs_f32m8_f32m1(max_vector, max_scalar, __riscv_vsetvlmax_e32m8());
    *m = __riscv_vfmv_f_s_f32m1_f32(max_scalar);

    //* --------------------LOOP 2: 计算指数与指数和 ---------------------
    static const float ln2_inv = 1.442695040889634f;
    static const float alpha = 0.21875f;
    static const float beta = 0.4375f;
    static const float gamma_1 = 3.296875f;
    static const float gamma_2 = 2.171875f;

    l_old = l_old * schraudolph_expp_fp32_scalar(m_old - *m);
    vfloat32m4_t sum_vector = __riscv_vfmv_v_f_f32m4(0.0f, __riscv_vsetvlmax_e32m4());      // 初始化全部元素
    vfloat32m1_t sum_scalar = __riscv_vfmv_v_f_f32m1(l_old, __riscv_vsetvl_e32m1(1));       // 只初始化第一个元素即可

    for (size_t offset=0, num=n; num>0; num-=vl, offset+=vl) {
        // 为了尽可能减少寄存器使用数量，增大LMUL，以下代码重复利用了大部分变量
        vl = __riscv_vsetvl_e32m4(num);

        // Causal Mask
        int curr_col_start = global_col + offset;
        if (is_causal && (curr_col_start > global_row)) {
            size_t remaining = n - offset;
            memset(P_unnorm + offset, 0, remaining * sizeof(elem_t)); 
            break;
        }

        vfloat32m4_t v1 = __riscv_vle32_v_f32m4(S+offset, vl);

        if (is_causal && ((size_t)curr_col_start + vl - 1 > global_row)) {
            vuint32m4_t v_idx = __riscv_vid_v_u32m4(vl);
            v_idx = __riscv_vadd_vx_u32m4(v_idx, curr_col_start, vl);
            vint32m4_t v_idx_i32 = __riscv_vreinterpret_v_u32m4_i32m4(v_idx);
            vbool8_t mask_causal_invalid = __riscv_vmsgt_vx_i32m4_b8(v_idx_i32, global_row, vl);
            v1 = __riscv_vfmerge_vfm_f32m4(v1, -FLT_MAX, mask_causal_invalid, vl);
        }

        //* 5. 采用Schraudolph方法计算指数近似值
        v1 = __riscv_vfsub_vf_f32m4(v1, *m, vl);                            // v1 = v1 - max

        // 下溢保护，截断极小值
        vbool8_t mask_under = __riscv_vmflt_vf_f32m4_b8(v1, -87.0f, vl);    // v1 < -87.0f时mask_under为true
        v1 = __riscv_vfmax_vf_f32m4(v1, -87.0f, vl);

        v1 = __riscv_vfmul_vf_f32m4(v1, ln2_inv, vl);                       // v1 = v1 * ln2_inv
        vint32m4_t x_int = __riscv_vfcvt_rtz_x_f_v_i32m4(v1, vl);           // x_int = x_int
        vfloat32m4_t v2 = __riscv_vfcvt_f_x_v_f32m4(x_int, vl);             // v2 = x_int as float
        v1 = __riscv_vfsub_vv_f32m4(v1, v2, vl);                            // v1 = x_frac

        // 如果x_frac < 0，说明RTZ并没有向下取整，此时需要x_int减1, x_frac加1.0
        vbool8_t mask_neg = __riscv_vmflt_vf_f32m4_b8(v1, 0.0f, vl);
        x_int = __riscv_vsub_vx_i32m4_m(mask_neg, x_int, 1, vl);            // x_int = x_int
        v1 = __riscv_vfadd_vf_f32m4_m(mask_neg, v1, 1.0f, vl);              // v1 = x_frac

        // 修正多项式
        // p_high
        v2 = __riscv_vfrsub_vf_f32m4(v1, 1.0f, vl);                         // v2 = 1 - x_frac
        v2 = __riscv_vfmul_vf_f32m4(v2, beta, vl);                          // v2 = (1 - x_frac) * beta
        vfloat32m4_t v3 = __riscv_vfadd_vf_f32m4(v1, gamma_2, vl);          // v3 = x_frac + gamma_2
        v2 = __riscv_vfmul_vv_f32m4(v2, v3, vl);                            // v2 = beta * (1-x_frac) * (x_frac+gamma_2)
        v3 = __riscv_vfrsub_vf_f32m4(v2, 1.0f, vl);                         //* v3 = p_high = 1 - v2
        // p_low
        v2 = __riscv_vfadd_vf_f32m4(v1, gamma_1, vl);                       // v2 = x_frac + gamma_1
        v2 = __riscv_vfmul_vf_f32m4(v2, alpha, vl);                         // v2 = alpha * (x_frac + gamma_1)
        v2 = __riscv_vfmul_vv_f32m4(v2, v1, vl);                            //* v2 = p_low = v2 * x_frac
        // 利用掩码合并
        vbool8_t mask = __riscv_vmfge_vf_f32m4_b8(v1, 0.5f, vl);
        v2 = __riscv_vmerge_vvm_f32m4(v2, v3, mask, vl);                    //* v2 = p

        // 最终结果
        x_int = __riscv_vadd_vx_i32m4(x_int, 127, vl);                      // x_int = x_int + 127
        x_int = __riscv_vmax_vx_i32m4(x_int, 0, vl);                        // max(x_int, 0) - 处理极小值
        x_int = __riscv_vmin_vx_i32m4(x_int, 255, vl);                      // min(x_int, 255) - 处理极大值
        x_int = __riscv_vsll_vx_i32m4(x_int, 23, vl);                       // x_int = (x_int + 127) << 23
        v1 = __riscv_vreinterpret_v_i32m4_f32m4(x_int);                     //* v1 = 2^x_int，解释为浮点数
        v1 = __riscv_vfmacc_vv_f32m4(v1, v1, v2, vl);                       //* v1 = v1 * (1+v2)
        v1 = __riscv_vmerge_vvm_f32m4(v1, __riscv_vfmv_v_f_f32m4(0.0f, vl), mask_under, vl);    // 对下溢元素强制置0

        //* 6. 指数值当场乘以缩放因子127
        v1 = __riscv_vfmul_vf_f32m4(v1, 127.0f, vl);                        // P_unnorm = v1 = v1 * 127.0f

        //* 7. 累加指数和作为归一化分母
        sum_vector = __riscv_vfadd_vv_f32m4(sum_vector, v1, vl);

        //* 8. 将P_unnrom量化为INT8
        x_int = __riscv_vfcvt_x_f_v_i32m4(v1, vl);                          // 复用x_int变量，float32->int32
        vint16m2_t v_data_int16 = __riscv_vnclip_wx_i16m2(x_int, 0, __RISCV_VXRM_RNE, vl);
        vint8m1_t v_data_int8 = __riscv_vnclip_wx_i8m1(v_data_int16, 0, __RISCV_VXRM_RNE, vl);

        __riscv_vse8_v_i8m1(P_unnorm+offset, v_data_int8, vl);
    }
    //* 9. 归约指数和
    sum_scalar = __riscv_vfredusum_vs_f32m4_f32m1(sum_vector, sum_scalar, __riscv_vsetvlmax_e32m4());
    *l = __riscv_vfmv_f_s_f32m1_f32(sum_scalar);
}

/**
 * @brief 严格按照Int Flash Attention伪代码第10-12行流程实现Online Safe Softmax
 * 
 * max与exp的计算均在**FP16**精度下进行，exp结果得出后，当场将其乘上INT8缩放因子（127），并量化为INT8输出
 * 
 * 因此，得到的rowsum `l`严格意义上来说为`l*127`（便于Flash Attention后续进行反量化）
 * 
 * 不进行归一化操作，得到的P也为未归一化的、乘了127的P(int8)
 * 
 * 同时，为了尽可能减少变量所用寄存器数目，对大部分中间变量进行了复用，以支持更高的LMUL
 * 
 * @note 该函数与FP32版本的算法流程一致，中间变量m, l仍采用FP32精度存储，以保证数值稳定性；仅在计算max和exp的部分使用FP16精度进行计算
 * 
 * @param S: float16, shape: (Br, Bc)，指向输入矩阵的指针
 * @param m_old: float32, shape: (Br, )，上一分块得到的行最大值标量
 * @param l_old: float32, shape: (Br, )，此前分块得到的行和标量
 * @param n: 矩阵行长度，即Bc
 * @param is_causal: 是否启用Causal Mask
 * @param global_row: 当前分块当前向量的全局行起始索引（用于Causal Mask）
 * @param global_col: 当前分块的全局列起始索引（用于Causal Mask）
 * @param P_unnorm: int8, shape: (Br, Bc)，指向未归一化输出矩阵的指针
 * @param l: float32, shape: (Br, )，当前分块及此前分块的行和标量
 * @param m: float32, shape: (Br, )，当前分块及此前分块的行最大值标量
 */
void rvv_softmax_fp16(
    const _Float16 *S,
    const float m_old,
    float l_old,
    elem_t *P_unnorm,
    float *l,
    float *m,
    size_t n,
    bool is_causal,
    const int global_row,
    const int global_col
) {
    size_t vl;

    //* --------------------LOOP 1: 计算行最大值 ---------------------
    vfloat16m8_t max_vector = __riscv_vfmv_v_f_f16m8(-FLT16_MAX, __riscv_vsetvlmax_e16m8());                  // 初始化所有元素
    vfloat16m1_t max_scalar_f16 = __riscv_vfmv_v_f_f16m1(-FLT16_MAX, __riscv_vsetvl_e16m1(1));           // 只初始化第一个元素

    for (size_t offset=0, num=n; num>0; num-=vl, offset+=vl) {
        int curr_col_start = global_col + offset;
        if (is_causal && (curr_col_start > global_row)) break;
        
        //* 1. 设置处理元素步长
        if (is_causal) {
            size_t valid_count = (size_t)(global_row - curr_col_start + 1);
            if (valid_count < num)
                vl = __riscv_vsetvl_e16m8(valid_count);
            else
                vl = __riscv_vsetvl_e16m8(num);
        } 
        else
            vl = __riscv_vsetvl_e16m8(num);

        //* 2. 加载数据
        vfloat16m8_t v_data = __riscv_vle16_v_f16m8(S+offset, vl);

        //* 3. 计算最大值（不归约）
        max_vector = __riscv_vfmax_vv_f16m8(max_vector, v_data, vl);
    }
    //* 4. 归约最大值
    max_scalar_f16 = __riscv_vfredmax_vs_f16m8_f16m1(max_vector, max_scalar_f16, __riscv_vsetvlmax_e16m8());
    float local_max = (float)__riscv_vfmv_f_s_f16m1_f16(max_scalar_f16);
    *m = (m_old > local_max) ? m_old : local_max;

    //* --------------------LOOP 2: 计算指数与指数和 ---------------------
    static const _Float16 ln2_inv = (_Float16)1.442695040889634;
    static const _Float16 alpha = (_Float16)0.21875;
    static const _Float16 beta = (_Float16)0.4375;
    static const _Float16 gamma_1 = (_Float16)3.296875;
    static const _Float16 gamma_2 = (_Float16)2.171875;

    l_old = l_old * (float)schraudolph_expp_fp16_scalar((_Float16)(m_old - *m));
    vfloat32m8_t sum_vector = __riscv_vfmv_v_f_f32m8(0.0f, __riscv_vsetvlmax_e32m8());      // 初始化全部元素
    vfloat32m1_t sum_scalar = __riscv_vfmv_v_f_f32m1(l_old, __riscv_vsetvl_e32m1(1));                // 只初始化第一个元素即可

    for (size_t offset=0, num=n; num>0; num-=vl, offset+=vl) {
        // 为了尽可能减少寄存器使用数量，增大LMUL，以下代码重复利用了大部分变量
        vl = __riscv_vsetvl_e16m4(num);

        // Causal Mask
        int curr_col_start = global_col + offset;
        if (is_causal && (curr_col_start > global_row)) {
            size_t remaining = n - offset;
            memset(P_unnorm + offset, 0, remaining * sizeof(elem_t)); 
            break;
        }

        vfloat16m4_t v1 = __riscv_vle16_v_f16m4(S+offset, vl);

        if (is_causal && ((size_t)curr_col_start + vl - 1 > global_row)) {
            vuint16m4_t v_idx = __riscv_vid_v_u16m4(vl);
            v_idx = __riscv_vadd_vx_u16m4(v_idx, curr_col_start, vl);
            vint16m4_t v_idx_i16 = __riscv_vreinterpret_v_u16m4_i16m4(v_idx);
            vbool4_t mask_causal_invalid = __riscv_vmsgt_vx_i16m4_b4(v_idx_i16, global_row, vl);
            v1 = __riscv_vfmerge_vfm_f16m4(v1, -FLT16_MAX, mask_causal_invalid, vl);
        }

        //* 5. 采用Schraudolph方法计算指数近似值
        v1 = __riscv_vfsub_vf_f16m4(v1, *m, vl);                            // v1 = v1 - max

        // 下溢保护，截断极小值
        vbool4_t mask_under = __riscv_vmflt_vf_f16m4_b4(v1, (_Float16)-9.7, vl);
        v1 = __riscv_vfmax_vf_f16m4(v1, (_Float16)-9.7, vl);

        v1 = __riscv_vfmul_vf_f16m4(v1, ln2_inv, vl);                       // v1 = v1 * ln2_inv
        vint16m4_t x_int = __riscv_vfcvt_rtz_x_f_v_i16m4(v1, vl);           // x_int = x_int
        vfloat16m4_t v2 = __riscv_vfcvt_f_x_v_f16m4(x_int, vl);             // v2 = x_int as float
        v1 = __riscv_vfsub_vv_f16m4(v1, v2, vl);                            // v1 = x_frac

        // 如果x_frac < 0，说明RTZ并没有向下取整，此时需要x_int减1, x_frac加1.0
        vbool4_t mask_neg = __riscv_vmflt_vf_f16m4_b4(v1, (_Float16)0.0, vl);
        x_int = __riscv_vsub_vx_i16m4_m(mask_neg, x_int, 1, vl);            // x_int = x_int
        v1 = __riscv_vfadd_vf_f16m4_m(mask_neg, v1, (_Float16)1.0, vl);     // v1 = x_frac

        // 修正多项式
        // p_high
        v2 = __riscv_vfrsub_vf_f16m4(v1, (_Float16)1.0, vl);                // v2 = 1 - x_frac
        v2 = __riscv_vfmul_vf_f16m4(v2, beta, vl);                          // v2 = (1 - x_frac) * beta
        vfloat16m4_t v3 = __riscv_vfadd_vf_f16m4(v1, gamma_2, vl);          // v3 = x_frac + gamma_2
        v2 = __riscv_vfmul_vv_f16m4(v2, v3, vl);                            // v2 = beta * (1-x_frac) * (x_frac+gamma_2)
        v3 = __riscv_vfrsub_vf_f16m4(v2, (_Float16)1.0, vl);                //* v3 = p_high = 1 - v2
        // p_low
        v2 = __riscv_vfadd_vf_f16m4(v1, gamma_1, vl);                       // v2 = x_frac + gamma_1
        v2 = __riscv_vfmul_vf_f16m4(v2, alpha, vl);                         // v2 = alpha * (x_frac + gamma_1)
        v2 = __riscv_vfmul_vv_f16m4(v2, v1, vl);                            //* v2 = p_low = v2 * x_frac
        // 利用掩码合并
        vbool4_t mask = __riscv_vmfge_vf_f16m4_b4(v1, (_Float16)0.5, vl);
        v2 = __riscv_vmerge_vvm_f16m4(v2, v3, mask, vl);                    //* v2 = p

        // 最终结果
        x_int = __riscv_vadd_vx_i16m4(x_int, 15, vl);                       // x_int = x_int + 15
        x_int = __riscv_vmax_vx_i16m4(x_int, 0, vl);                        // max(x_int, 0) - 处理极小值
        x_int = __riscv_vmin_vx_i16m4(x_int, 31, vl);                       // min(x_int, 31) - 处理极大值
        x_int = __riscv_vsll_vx_i16m4(x_int, 10, vl);                       // x_int = (x_int + 15) << 10
        v1 = __riscv_vreinterpret_v_i16m4_f16m4(x_int);                     //* v1 = 2^x_int，解释为浮点数
        v1 = __riscv_vfmacc_vv_f16m4(v1, v1, v2, vl);                       //* v1 = v1 * (1+v2)
        v1 = __riscv_vmerge_vvm_f16m4(v1, __riscv_vfmv_v_f_f16m4((_Float16)0.0, vl), mask_under, vl);    // 对下溢元素强制置0

        //* 6. 指数值当场乘以缩放因子127
        v1 = __riscv_vfmul_vf_f16m4(v1, (_Float16)127.0, vl);               // P_unnorm = v1 = v1 * 127.0

        //* 7. 累加指数和作为归一化分母
        vfloat32m8_t v1_f32 = __riscv_vfwcvt_f_f_v_f32m8(v1, vl);
        sum_vector = __riscv_vfadd_vv_f32m8(sum_vector, v1_f32, vl);

        //* 8. 将P_unnrom量化为INT8
        x_int = __riscv_vfcvt_x_f_v_i16m4(v1, vl);                          // 复用x_int变量，float16->int16
        vint8m2_t v_data_int8 = __riscv_vnclip_wx_i8m2(x_int, 0, __RISCV_VXRM_RNE, vl);

        __riscv_vse8_v_i8m2(P_unnorm+offset, v_data_int8, vl);
    }
    // //* 9. 归约指数和
    // vfloat32m8_t sum_vector_f32 = __riscv_vfwcvt_f_f_v_f32m8(sum_vector, __riscv_vsetvlmax_e32m8());
    sum_scalar = __riscv_vfredusum_vs_f32m8_f32m1(sum_vector, sum_scalar, __riscv_vsetvlmax_e32m8());
    *l = __riscv_vfmv_f_s_f32m1_f32(sum_scalar);
}

/** 
 * RVV实现的Tensor Level量化函数（fp32 -> int8）
 * 
 * @param input: 指向输入量化后int32数组的指针
 * @param n: 元素数量
 * @param scale: 反量化缩放因子，标量，均为乘法缩放
 * @param output: 指向输出浮点数组的指针
 */
void rvv_quantize_fp32_int8(const float *input, int8_t *output, size_t n, const float scale) {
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
 * RVV实现的Tensor Level反量化函数（int32 -> float32）
 * 
 * @param input: 指向输入量化后int32数组的指针
 * @param n: 元素数量
 * @param scale: 反量化缩放因子，标量，均为乘法缩放
 * @param output: 指向输出浮点数组的指针
 */
void rvv_dequantize_int32_fp32(const int32_t *input, float *output, size_t n, const float scale) {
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
 * @brief Flash Attention伪代码第9行Token Level反量化操作的函数
 * 
 * 同时会对QK^T进行缩放
 * 
 * @param input: int32_t, shape: (Bc, )，指向输入量化后int32数组的指针
 * @param n: 元素数量
 * @param s_q: float，Q矩阵的反量化缩放因子，标量
 * @param s_k: float, shape:(Bc, )，K矩阵的Token Level缩放因子，向量指针
 * @param output: 指向输出浮点数组的指针
 */
void rvv_qk_dequantize_int32_fp32(const int32_t *input, float *output, size_t n, const float s_q, const float *s_k) {
    size_t vl;

    for (; n>0; n-=vl, input+=vl, output+=vl, s_k+=vl) {
        vl = __riscv_vsetvl_e32m8(n);
        vint32m8_t v_data_int32 = __riscv_vle32_v_i32m8(input, vl);
        vfloat32m8_t v_data_fp32 = __riscv_vfcvt_f_x_v_f32m8(v_data_int32, vl);
        // QK^T / sqrt(d)
        v_data_fp32 = __riscv_vfmul_vf_f32m8(v_data_fp32, QK_SCALE, vl);
        // s_q * QK^T
        v_data_fp32 = __riscv_vfmul_vf_f32m8(v_data_fp32, s_q, vl);
        // s_q * QK^T * s_k
        vfloat32m8_t v_s_k = __riscv_vle32_v_f32m8(s_k, vl);
        v_data_fp32 = __riscv_vfmul_vv_f32m8(v_data_fp32, v_s_k, vl);
        __riscv_vse32_v_f32m8(output, v_data_fp32, vl);
    }
}

/**
 * @brief Flash Attention伪代码第9行Token Level反量化操作的函数
 * 
 * 同时会对QK^T进行缩放
 * 
 * @param input: int32_t, shape: (Bc, )，指向输入量化后int32数组的指针
 * @param n: 元素数量
 * @param s_q: float，Q矩阵的反量化缩放因子，标量
 * @param s_k: float, shape:(Bc, )，K矩阵的Token Level缩放因子，向量指针
 * @param output: 指向输出浮点数组的指针，FP16
 */
void rvv_qk_dequantize_int32_fp16(const int32_t *input, _Float16 *output, size_t n, const float s_q, const float *s_k) {
    size_t vl;

    for (; n>0; n-=vl, input+=vl, output+=vl, s_k+=vl) {
        vl = __riscv_vsetvl_e32m8(n);
        vint32m8_t v_data_int32 = __riscv_vle32_v_i32m8(input, vl);
        vfloat32m8_t v_data_fp32 = __riscv_vfcvt_f_x_v_f32m8(v_data_int32, vl);
        // QK^T / sqrt(d)
        v_data_fp32 = __riscv_vfmul_vf_f32m8(v_data_fp32, QK_SCALE, vl);
        // s_q * QK^T
        v_data_fp32 = __riscv_vfmul_vf_f32m8(v_data_fp32, s_q, vl);
        // s_q * QK^T * s_k
        vfloat32m8_t v_s_k = __riscv_vle32_v_f32m8(s_k, vl);
        v_data_fp32 = __riscv_vfmul_vv_f32m8(v_data_fp32, v_s_k, vl);
        // Turn FP32 into FP16
        vfloat16m4_t v_data_fp16 = __riscv_vfncvt_f_f_w_f16m4(v_data_fp32, vl);
        __riscv_vse16_v_f16m4(output, v_data_fp16, vl);
    }
}

/**
 * @brief 专用于实现Int Flash Attention伪代码第13行的反量化-累加-更新操作的函数
 * 
 * 反量化时暂时不乘缩放因子，在外循环一起乘
 * 
 * @param input: 指向量化后int32向量的指针
 * @param o_old: 前一分块的输出结果（FP32）向量指针
 * @param m: 当前分块及此前分块的行最大值标量
 * @param m_old: 上一分块得到的行最大值标量
 * @param n: 元素数量
 *
 * @param output: 指向输出浮点数组的指针
 */
void rvv_accum_dequantize_int32_fp32(const int32_t *input, const float *o_old, const float m_old, const float m, float *output, size_t n) {
    size_t vl;
    float correction = schraudolph_expp_fp32_scalar(m_old - m);

    for (; n>0; n-=vl, input+=vl, output+=vl, o_old+=vl) {
        vl = __riscv_vsetvl_e32m8(n);
        vint32m8_t v_data_int32 = __riscv_vle32_v_i32m8(input, vl);
        vfloat32m8_t v_data_fp32 = __riscv_vfcvt_f_x_v_f32m8(v_data_int32, vl);
        vfloat32m8_t v_o_old = __riscv_vle32_v_f32m8(o_old, vl);
        v_o_old = __riscv_vfmul_vf_f32m8(v_o_old, correction, vl);
        v_data_fp32 = __riscv_vfadd_vv_f32m8(v_data_fp32, v_o_old, vl);
        __riscv_vse32_v_f32m8(output, v_data_fp32, vl);
    }
}

/**
 * @brief Flash Attention 2 前向计算的内层计算函数
 *
 * 实现 Flash Attention 的内层计算逻辑（不包括外层控制逻辑与分块逻辑）。
 * 
 * 包括以下步骤（同时会处理量化问题）：
 * 
 * 1. 在 Gemmini 上计算 MatMul(Q, K^T)
 * 
 * 2. 在 Saturn RVV 上计算 Online Safe Softmax
 * 
 * 3. 在 Gemmini 上计算 MatMul(S, V)，统计周期数
 * 
 *
 * @note 在迭代调用时应当将前一次的输出 `l` `max` `output` 作为下一次的
 *       `l_old` `m_old` `o_old` 输入
 * @note 所有二维数组在输入时必须经过强制类型转换为连续内存指针，
 *       不能是单纯的二维数组名（那是一个指针数组）
 * @note 所有输入矩阵应当为行主序连续存储
 *
 * @param Q_block_int8 分块且量化后的 Q 矩阵，int8，shape: (Br, d)
 * @param K_block_int8 分块且量化后的 K 矩阵，int8，shape: (Bc, d)
 * @param V_block_int8 分块且量化后的 V 矩阵，int8，shape: (Bc, d)
 * @param s_q          Q 的缩放因子，float，shape: (Br,)，Token Level
 * @param s_k          K 的缩放因子，float，shape: (Bc,)，Token Level
 * @param m_old        前面分块的行最大值向量，float，shape: (Br,)
 * @param l_old        前面分块的行和向量，float，shape: (Br,)
 * @param o_old        前面分块的输出矩阵，float，shape: (Br, d)
 * @param r_glob       全局行索引偏移量（用于 Causal Mask）
 * @param c_glob       全局列索引偏移量（用于 Causal Mask）
 * @param is_causal    是否启用 Causal Mask
 * @param seq_len      序列长度（用于 Padding Mask）
 * @param use_fp16     是否在 Softmax 计算中使用 FP16 精度（否则使用 FP32）
 *
 * @param l            最新行和向量，float，shape: (Br,)
 * @param output       最新输出矩阵，float，shape: (Br, d)
 * @param max          最新行最大值向量，float，shape: (Br,)
 */
void flash_attention_forward_inner(
    const elem_t * restrict Q_block_int8,
    const elem_t * restrict K_block_int8,
    const elem_t * restrict V_block_int8,
    const float * restrict s_q,
    const float * restrict s_k,
    float * l_old, 
    float * l,                                   
    float * m_old, 
    float * max,                              
    const float * o_old, 
    float * output,
    int r_glob,
    int c_glob,
    int seq_len,
    bool is_causal,
    bool use_fp16
) {
    //* Step 1: 在Gemmini上计算 S = MatMul(Q, K^T)
    static acc_t S_int32[BR][BC] __attribute__((aligned(64)));

    size_t t0 = read_cycles();
    tiled_matmul_auto(/*dim_I=*/            BR,                     // 外部维度，结果的行
                      /*dim_J=*/            BC,                     // 外部维度，结果的列
                      /*dim_K=*/            HEAD_DIM,               // 中间维度，即(I, K) * (K, J) = (I, J)
                      /*A=*/                Q_block_int8,
                      /*B=*/                K_block_int8, 
                      /*D=*/                NULL,                   // 偏置
                      /*C=*/                (acc_t *)S_int32,       // C = A*B + D
                      /*stride_A=*/         HEAD_DIM,               // 步长为矩阵的列宽，表示矩阵中逻辑上的下一行与当前行在物理内存中的距离
                      /*stride_B=*/         HEAD_DIM,               // 在行主序存储下为列宽，不管转置
                      /*stride_D=*/         0,
                      /*stride_C=*/         BC,
                      /*A_scale_factor=*/   MVIN_SCALE_IDENTITY,    // 输入数据的缩放因子，该参数为不缩放
                      /*B_scale_factor=*/   MVIN_SCALE_IDENTITY,
                      /*D_scale_factor=*/   MVIN_SCALE_IDENTITY,
                      /*act=*/              NO_ACTIVATION,          // 不使用激活函数
                      /*scale=*/            ACC_SCALE_IDENTITY,     // 输出缩放因子
                      /*bert_scale=*/       0,                      // 不使用BERT相关操作的缩放
                      /*repeating_bias=*/   false,
                      /*transpose_A=*/      false,
                      /*transpose_B=*/      true,                   // 转置K矩阵
                      /*full_C=*/           true,                   // C矩阵输出为32位
                      /*low_D=*/            false,                  // 是否为低精度偏置（y-8bit, n-32bit）
                      /*weightA=*/          0,                      // 稀疏性相关参数
                      /*tiled_matmul_type=*/WS                      // 使用Weight Stationary (Recommended)
                      );
    size_t t1 = read_cycles();
    t_gemm1 += t1 - t0;

    //* Step 2: 在Saturn RVV上计算Online Safe Softmax
    static elem_t P_unnorm_int8[BR][BC] __attribute__((aligned(64)));

    if (use_fp16) {
        static _Float16 S_fp16_row[BC];

        t0 = read_cycles();
        for (size_t r=0; r<BR; r++) {
            // token level缩放
            rvv_qk_dequantize_int32_fp16(S_int32[r], S_fp16_row, BC, s_q[r], s_k);

            // Padding mask (row level)
            if (r_glob + r >= seq_len) {
                memset(P_unnorm_int8[r], 0, BC * sizeof(elem_t));
                l[r] = 0.0f;
                max[r] = -FLT16_MAX;
                continue;
            }

            // Softmax
            rvv_softmax_fp16(S_fp16_row, m_old[r], l_old[r], P_unnorm_int8[r], &l[r], &max[r], BC, is_causal, r_glob + r, c_glob);
        }
        t1 = read_cycles();
        t_softmax += t1 - t0;
    }
    else {
        static float S_fp32_row[BC];

        t0 = read_cycles();
        for (size_t r=0; r<BR; r++) {
            // token level缩放
            rvv_qk_dequantize_int32_fp32(S_int32[r], S_fp32_row, BC, s_q[r], s_k);

            // Padding mask (row level)
            if (r_glob + r >= seq_len) {
                memset(P_unnorm_int8[r], 0, BC * sizeof(elem_t));
                l[r] = 0.0f;
                max[r] = -FLT_MAX;
                continue;
            }

            // Softmax
            rvv_softmax_fp32(S_fp32_row, m_old[r], l_old[r], P_unnorm_int8[r], &l[r], &max[r], BC, is_causal, r_glob + r, c_glob);
        }
        t1 = read_cycles();
        t_softmax += t1 - t0;
    }

    //* Step 3: 在Gemmini上计算 MatMul(P, V)
    static acc_t O_int32[BR][HEAD_DIM] __attribute__((aligned(64)));
    
    t0 = read_cycles();
    tiled_matmul_auto(/*dim_I=*/            BR,                 // 外部维度，结果的行
                      /*dim_J=*/            HEAD_DIM,           // 外部维度，结果的列
                      /*dim_K=*/            BC,                 // 中间维度，即(I, K) * (K, J) = (I, J)
                      /*A=*/                (const elem_t *)P_unnorm_int8,
                      /*B=*/                V_block_int8, 
                      /*D=*/                NULL,               // 偏置
                      /*C=*/                (acc_t *)O_int32,   // C = A*B + D
                      /*stride_A=*/         BC,                 // 步长为矩阵的列宽，表示矩阵中逻辑上的下一行与当前行在物理内存中的距离
                      /*stride_B=*/         HEAD_DIM,           // 在行主序存储下为列宽
                      /*stride_D=*/         0,
                      /*stride_C=*/         HEAD_DIM,
                      /*A_scale_factor=*/   MVIN_SCALE_IDENTITY,// 输入数据的缩放因子，该参数为不缩放
                      /*B_scale_factor=*/   MVIN_SCALE_IDENTITY,
                      /*D_scale_factor=*/   MVIN_SCALE_IDENTITY,
                      /*act=*/              NO_ACTIVATION,      // 不使用激活函数
                      /*scale=*/            ACC_SCALE_IDENTITY, // 输出缩放因子
                      /*bert_scale=*/       0,                  // 不使用BERT相关操作的缩放
                      /*repeating_bias=*/   false,
                      /*transpose_A=*/      false,
                      /*transpose_B=*/      false,              // 不转置
                      /*full_C=*/           true,               // C矩阵输出为32位
                      /*low_D=*/            false,              // 是否为低精度偏置（y-8bit, n-32bit）
                      /*weightA=*/          0,                  // 稀疏性相关参数
                      /*tiled_matmul_type=*/WS                  // 使用Weight Stationary (Recommended)
                      );
    t1 = read_cycles();
    t_gemm2 += t1 - t0;

    //* Step 4: 将输出反量化并手动进行累加
    t0 = read_cycles();
    for (size_t r=0; r<BR; r++) {
        if (r_glob + r >= seq_len) {
            // memset(output+r*HEAD_DIM, 0, HEAD_DIM * sizeof(float)); 
            continue;
        }
        rvv_accum_dequantize_int32_fp32(O_int32[r], o_old+r*HEAD_DIM, m_old[r], max[r], output+r*HEAD_DIM, HEAD_DIM);
    }
    t1 = read_cycles();
    t_accum += t1 - t0;
}

/**
 * @brief Int Flash Attention 2前向传播的单头、单序列计算函数
 * 
 * 假定内存布局为(BATCH_SIZE, NUM_HEADS, SEQ_LEN, HEAD_DIM)，为行主序连续存储
 * 
 * 所有指针指向的数据应该是Flatten后的一维数组
 * 
 * HEAD_DIM, BR, BC, QK_SCALE均为编译时常量宏定义，无需额外传入参数，若需修改，请在编译前修改宏定义
 * 
 * @param Q     Input Q matrix, INT8, Shape: (seq_len, head_dim)
 * @param K     Input K matrix, INT8, Shape: (seq_len, head_dim)
 * @param V     Input V matrix, INT8, Shape: (seq_len, head_dim)
 * @param s_q   Q matrix token-level scalers, FP32, Shape: (seq_len, )
 * @param s_k   K matrix token-level scalers, FP32, Shape: (seq_len, )
 * @param s_v   V matrix tensor-level scaler, FP32, Scalar
 * @param O     Output matrix, FP32, Shape: (seq_len, head_dim)
 * @param seq_len   Sequence length
 * @param is_causal Whether to apply causal masking
 * @param use_fp16  Whether to use FP16 precision in Softmax computation (otherwise use FP32)
 * 
 * @return 0 on success, non-zero on failure
 */
int flash_attention_forward_single_head(
    const elem_t * Q,
    const elem_t * K,
    const elem_t * V,
    const float * s_q,
    const float * s_k,
    const float s_v,
    float * O,
    int seq_len,
    bool is_causal,
    bool use_fp16
) {     
    // 计算分块数量（向上取整）
    int TR = (seq_len + BR - 1) / BR;
    int TC = (seq_len + BC - 1) / BC;
    // 分块内部状态变量
    static float m_prev[BR];
    static float m_curr[BR];
    static float l_prev[BR];
    static float l_curr[BR];
    static float o_prev[BR][HEAD_DIM];
    static float o_curr[BR][HEAD_DIM];
    // Padding缓冲区
    static elem_t Q_block_padded[BR][HEAD_DIM];
    static elem_t K_block_padded[BC][HEAD_DIM];
    static elem_t V_block_padded[BC][HEAD_DIM];
    static float s_q_block_padded[BR];
    static float s_k_block_padded[BC];

    //* Step 1: Outer Loop Over Q
    for (int i=0; i<TR; i++) {
        int r_start = i * BR;                                               // （当前分块）Q块的起始行绝对坐标
        int r_end = ((r_start + BR) > seq_len) ? seq_len : (r_start + BR);  // Q块的结束行
        int r_len = r_end - r_start;                                        // Q块的实际行数

        //* 对Q进行分块，同时处理其边界Padding问题
        const elem_t *Q_block;
        const float *s_q_block;

        if (r_len == BR) {      // 未到边界
            Q_block = Q + r_start * HEAD_DIM;
            s_q_block = s_q + r_start;
        }
        else if (r_len < BR) {  // 到达边界
            memcpy(Q_block_padded, Q + r_start * HEAD_DIM, r_len * HEAD_DIM * sizeof(elem_t));
            memset(&Q_block_padded[r_len][0], 0, (BR - r_len) * HEAD_DIM * sizeof(elem_t));
            Q_block = (const elem_t *)Q_block_padded;

            memcpy(s_q_block_padded, s_q + r_start, r_len * sizeof(float));
            for (int r=r_len; r<BR; r++) s_q_block_padded[r] = 1.0f;
            s_q_block = (const float *)s_q_block_padded;
        }

        //* 初始化状态变量
        for (int r=0; r<BR; r++) {
            m_prev[r] = -FLT_MAX;
            l_prev[r] = 0.0f;
            for (int c=0; c<HEAD_DIM; c++) o_prev[r][c] = 0.0f;
        }

        //* Block Level Masking: 确定内层循环范围（因果掩码时只遍历到当前Q块）
        int TC_causal = is_causal ? ((r_end + BC - 1) / BC) : TC;

        //* Step 2: Inner Loop Over K, V
        for (int j=0; j<TC_causal; j++) {
            int c_start = j * BC;                                               // （当前分块）K, V块的起始行绝对坐标
            int c_end = ((c_start + BC) > seq_len) ? seq_len : (c_start + BC);  // K, V块的结束行
            int c_len = c_end - c_start;                                        // K, V块的实际行数

            //* 对K, V进行分块，同时处理Padding
            const elem_t *K_block;
            const elem_t *V_block;
            const float *s_k_block;

            if (c_len == BC) {
                K_block = K + c_start * HEAD_DIM;
                V_block = V + c_start * HEAD_DIM;
                s_k_block = s_k + c_start;
            }
            else if (c_len < BC) {
                // 理论上不能直接Padding 0，会影响Softmax，但是自注意力下使用Causal Mask会把这部分自动掩盖了（因为这里填充的部分肯定是最后一个K块了）
                memcpy(K_block_padded, K + c_start * HEAD_DIM, c_len * HEAD_DIM * sizeof(elem_t));
                memset(&K_block_padded[c_len][0], 0, (BC - c_len) * HEAD_DIM * sizeof(elem_t));
                K_block = (const elem_t *)K_block_padded;

                memcpy(V_block_padded, V + c_start * HEAD_DIM, c_len * HEAD_DIM * sizeof(elem_t));
                memset(&V_block_padded[c_len][0], 0, (BC - c_len) * HEAD_DIM * sizeof(elem_t));
                V_block = (const elem_t *)V_block_padded;

                memcpy(s_k_block_padded, s_k + c_start, c_len * sizeof(float));
                for (int c=c_len; c<BC; c++) s_k_block_padded[c] = 1.0f;
                s_k_block = (const float *)s_k_block_padded;
            }

            //* 调用内层计算函数
            flash_attention_forward_inner(
                /*Q_block_int8=*/       Q_block,
                /*K_block_int8=*/       K_block,
                /*V_block_int8=*/       V_block,
                /*s_q=*/                s_q_block,
                /*s_k=*/                s_k_block,
                /*l_old=*/              l_prev,
                /*l=*/                  l_curr,
                /*m_old=*/              m_prev,
                /*max=*/                m_curr,
                /*o_old=*/              (const float *)o_prev,
                /*output=*/             (float *)o_curr,
                /*r_glob=*/             r_start,
                /*c_glob=*/             c_start,
                /*seq_len=*/            seq_len,
                /*is_causal=*/          is_causal,
                /*use_fp16=*/           use_fp16
            );

            //* 更新状态变量
            memcpy(m_prev, m_curr, BR * sizeof(float));
            memcpy(l_prev, l_curr, BR * sizeof(float));
            memcpy(o_prev, o_curr, BR * HEAD_DIM * sizeof(float));
        }

        //* Step 3: Normalization
        size_t t0 = read_cycles();
        for (int r=0; r<r_len; r++) {
            size_t vl;
            float l_inv = (l_curr[r] > 0.0f) ? (1.0f / l_curr[r]) : 0.0f;
            float *o_row = o_curr[r];                               // 当前分块输出矩阵的行地址
            float *o_out = O + (r_start + r) * HEAD_DIM;            // 大输出矩阵的绝对行地址
            
            for (size_t n=HEAD_DIM; n>0; n-=vl, o_row+=vl, o_out+=vl) {
                vl = __riscv_vsetvl_e32m8(n);
                vfloat32m8_t v_data = __riscv_vle32_v_f32m8(o_row, vl);
                v_data = __riscv_vfmul_vf_f32m8(v_data, l_inv, vl);
                v_data = __riscv_vfmul_vf_f32m8(v_data, s_v, vl);
                __riscv_vse32_v_f32m8(o_out, v_data, vl);
            }
        }
        size_t t1 = read_cycles();
        t_norm += t1 - t0;
    }

    return 0;
}

/**
 * @brief Int Flash Attention 2前向传播函数
 * 
 * 假定内存布局为(BATCH_SIZE, NUM_HEADS, SEQ_LEN, HEAD_DIM)，为行主序连续存储
 * 
 * 所有指针指向的数据应该是Flatten后的一维数组
 * 
 * @param query Input Q matrix, INT8, Shape: (batch_size, num_heads, seq_len, head_dim)
 * @param key   Input K matrix, INT8, Shape: (batch_size, num_heads, seq_len, head_dim)
 * @param value Input V matrix, INT8, Shape: (batch_size, num_heads, seq_len, head_dim)
 * @param s_q   Q matrix token-level scalers, FP32, Shape: (batch_size, num_heads, seq_len)
 * @param s_k   K matrix token-level scalers, FP32, Shape: (batch_size, num_heads, seq_len)
 * @param s_v   V matrix tensor-level scaler, FP32, Shape: (batch_size, num_heads)
 * @param attention_output Output matrix, FP32, Shape: (batch_size, num_heads, seq_len, head_dim)
 * @param batch_size   Batch size
 * @param num_heads    Number of attention heads
 * @param seq_len      Sequence length
 * @param head_dim     Head dimension
 * @param is_causal    Whether to apply causal masking
 * @param use_fp16     Whether to use FP16 precision in Softmax computation (otherwise use FP32)
 * 
 * @return 0 on success, non-zero on failure
 */
int flash_attention_forward(
    const elem_t * query,
    const elem_t * key,
    const elem_t * value,
    const float * s_q,
    const float * s_k,
    const float * s_v,
    float * attention_output,
    int batch_size,
    int num_heads,
    int seq_len,
    int head_dim,
    bool is_causal,
    bool use_fp16
) {
    size_t qkv_head_stride = seq_len * head_dim;
    size_t scaler_head_stride = seq_len;

    for (int b=0; b<batch_size; b++) {
        for (int h=0; h<num_heads; h++) {
            size_t head_idx = b * num_heads + h;

            const elem_t * Q_single_head = query + head_idx * qkv_head_stride;
            const elem_t * K_single_head = key + head_idx * qkv_head_stride;
            const elem_t * V_single_head = value + head_idx * qkv_head_stride;
            const float * s_q_single_head = s_q + head_idx * scaler_head_stride;
            const float * s_k_single_head = s_k + head_idx * scaler_head_stride;
            const float s_v_single_head = s_v[head_idx];
            float * O_single_head = attention_output + head_idx * qkv_head_stride;
            
            size_t t0 = read_cycles();
            flash_attention_forward_single_head(
                /*Q=*/              Q_single_head,
                /*K=*/              K_single_head,
                /*V=*/              V_single_head,
                /*s_q=*/            s_q_single_head,
                /*s_k=*/            s_k_single_head,
                /*s_v=*/            s_v_single_head,
                /*O=*/              (float *)O_single_head,
                /*seq_len=*/        SEQ_LEN,
                /*is_causal=*/      true,
                /*use_fp16=*/       use_fp16
            );
            size_t t1 = read_cycles();
            t_single_head += t1 - t0;
        }
    }

    return 0;
}

/**
 * @brief 测试Flash Attention单头前向计算函数
 * 
 * 保存耗时、输出结果以供验证
 */
void testing_flash_single(const elem_t *query_gen, const elem_t *key_gen, const elem_t *value_gen,
                          const float *s_q_gen, const float *s_k_gen, const float s_v_gen, bool use_fp16) {
    static float O[SEQ_LEN][HEAD_DIM];
    
    printf("Testing flash_attention_forward_single_head function...\n");
    printf("Parameters: SEQ_LEN=%d, HEAD_DIM=%d, BR=%d, BC=%d\n", SEQ_LEN, HEAD_DIM, BR, BC);
    printf("Using %s precision in Softmax computation\n", use_fp16 ? "FP16" : "FP32");


    size_t t_glob_start = read_cycles();
    int result = flash_attention_forward_single_head(
        /*Q=*/              query_gen,
        /*K=*/              key_gen,
        /*V=*/              value_gen,
        /*s_q=*/            s_q_gen,
        /*s_k=*/            s_k_gen,
        /*s_v=*/            s_v_gen,
        /*O=*/              (float *)O,
        /*seq_len=*/        SEQ_LEN,
        /*is_causal=*/      true,
        /*use_fp16=*/       use_fp16
    );
    size_t t_glob_end = read_cycles();
    t_total = t_glob_end - t_glob_start;

    // 输出验证结果
    printf("Flash Attention Single Head Test %s\n", result == 0 ? "PASSED" : "FAILED");
    printf("Performance Breakdown (SeqLen=%d, HeadDim=%d, BR=%d, BC=%d):\n", SEQ_LEN, HEAD_DIM, BR, BC);
    printf("    Total Cycles: %llu\n", t_total);
    printf("    GEMM1 QK^T Cycles: %llu\n", t_gemm1);
    printf("    Online Safe Softmax Cycles (including mask, dequant): %llu\n", t_softmax);
    printf("    GEMM2 PV Cycles: %llu\n", t_gemm2);
    printf("    Output Accum & Dequant Cycles: %llu\n", t_accum);
    printf("    Normalization Cycles: %llu\n", t_norm);
    printf("    Initialization & Other Overheads: %llu\n", t_total - t_gemm1 - t_softmax - t_gemm2 - t_accum - t_norm);
    printf("The outputs of shape (%d, %d) are:\n", SEQ_LEN, HEAD_DIM);
    for (int i=0; i<SEQ_LEN*HEAD_DIM; i++) {
        print_float32_6dp(((float *)O)[i]);
        printf(" ");
    }
    printf("\n");
}

/**
 * @brief 测试Flash Attention前向计算函数
 * 
 * 保存输出结果以供验证
 */
void testing_flash_forward(const elem_t *query_gen, const elem_t *key_gen, const elem_t *value_gen,
                           const float *s_q_gen, const float *s_k_gen, const float *s_v_gen, bool use_fp16) {
    static float attention_output[BATCH_SIZE][NUM_HEADS][SEQ_LEN][HEAD_DIM];

    printf("Testing flash_attention_forward function...\n");
    printf("Parameters: BATCH_SIZE=%d, NUM_HEADS=%d, SEQ_LEN=%d, HEAD_DIM=%d, BR=%d, BC=%d\n", BATCH_SIZE, NUM_HEADS, SEQ_LEN, HEAD_DIM, BR, BC);
    printf("Using %s precision in Softmax computation\n", use_fp16 ? "FP16" : "FP32");
    
    size_t t_glob_start = read_cycles();
    int result = flash_attention_forward(
        /*query=*/              query_gen,
        /*key=*/                key_gen,
        /*value=*/              value_gen,
        /*s_q=*/                s_q_gen,
        /*s_k=*/                s_k_gen,
        /*s_v=*/                s_v_gen,
        /*attention_output=*/   (float *)attention_output,
        /*batch_size=*/         BATCH_SIZE,
        /*num_heads=*/          NUM_HEADS,
        /*seq_len=*/            SEQ_LEN,
        /*head_dim=*/           HEAD_DIM,
        /*is_causal=*/          true,
        /*use_fp16=*/           use_fp16
    );
    size_t t_glob_end = read_cycles();
    t_total = t_glob_end - t_glob_start;

    printf("Flash Attention Forward Test %s in %llu cycles\n", result == 0 ? "PASSED" : "FAILED", t_total);
    printf("Single head function cycles: %llu\n", t_single_head);
    printf("The outputs of shape (%d, %d, %d, %d) are:\n", BATCH_SIZE, NUM_HEADS, SEQ_LEN, HEAD_DIM);
    for (int i=0; i<SEQ_LEN*HEAD_DIM*BATCH_SIZE*NUM_HEADS; i++) {
        print_float32_6dp(((float *)attention_output)[i]);
        printf(" ");
    }
    printf("\n");
}

int main() {
    vectors_setup();

    testing_flash_single(Q_int8_gen,
                          K_int8_gen,
                          V_int8_gen,
                          S_q_gen,
                          S_k_gen,
                          S_v_gen,
                          USE_FP16);

    return 0;
}
