////////////////////////////////////
// 统计Gemmini矩阵乘法周期数，分为：
// 1. 不同分块大小
// 2. 不同编程模型层级（Low Level / Medium Level）
// 3. 是否转置
// 按照INT8默认数据类型进行统计
////////////////////////////////////

#include <stdio.h>
#include <stdint.h>
#include <stdlib.h>

// include的默认位置在gemmini-rocc-tests目录下
#include "include/gemmini_testutils.h"
#include "include/gemmini.h"
#include "include/gemmini_params.h"
#include "bareMetalC/flash_attn_on_riscv_npu/flash_attn_on_riscv_npu.h"

void quantize_int32_to_int8(int32_t *input, int8_t *output, int len, float scale) {
    for (int i=0; i<len; i++) {
        float scaled = input[i] * scale;
        if (scaled > 127.0f)    scaled = 127.0f;
        if (scaled < -128.0f)   scaled = -128.0f;
        output[i] = (int8_t)scaled;
    }
}

// 找到S(int 32)的Tensor Level最大值，便于后续量化
int32_t int32_matrix_max(int32_t *input, int len) {
    int32_t max_val = input[0];
    for (int i=1; i<len; i++) {
        if (input[i] > max_val)         // 非常简陋的算法
            max_val = input[i];
    }
    return max_val;
}

int main() {
    vectors_setup();
    //! 1. 初始化Q, K, V矩阵
    printf("Step 1: Starting MatMul Cycle Count Measurement on Gemmini.\n");
    static float Q[BR][HEAD_DIM];
    static float K[BC][HEAD_DIM];
    static float V[BC][HEAD_DIM];

    init_matrix_normal_fp32((float *)Q, BR * HEAD_DIM, 42, 0.0f, 1.0f);
    init_matrix_normal_fp32((float *)K, BC * HEAD_DIM, 42, 0.0f, 1.0f);
    init_matrix_normal_fp32((float *)V, BC * HEAD_DIM, 42, 0.0f, 1.0f);

    printf("    Initialized Q, K, V matrices of shape (%d, %d), (%d, %d), (%d, %d) with N(0, 1) distribution.\n", BR, HEAD_DIM, BC, HEAD_DIM, BC, HEAD_DIM);
    printf("    The first 5 elements of Q are: ");
    print_float32_4dp(Q[0][0]);
    printf(", ");
    print_float32_4dp(Q[0][1]);
    printf(", ");
    print_float32_4dp(Q[0][2]);
    printf(", ");
    print_float32_4dp(Q[0][3]);
    printf(", ");
    print_float32_4dp(Q[0][4]);
    printf("\n");

    //! 2. 将Q, K, V矩阵量化为INT8
    printf("Step 2: Turn Q, K, V into INT 8.\n");
    // 只是统计，简单地设量化因子为3/128，即认为QKV的数值范围在[-3, 3]
    static elem_t Q_int8[BR][HEAD_DIM];
    static elem_t K_int8[BC][HEAD_DIM];
    static elem_t V_int8[BC][HEAD_DIM];

    quantize_fp32_to_int8((float *)Q, (elem_t *)Q_int8, BR * HEAD_DIM, 128.0f / 3.0f);
    quantize_fp32_to_int8((float *)K, (elem_t *)K_int8, BC * HEAD_DIM, 128.0f / 3.0f);
    quantize_fp32_to_int8((float *)V, (elem_t *)V_int8, BC * HEAD_DIM, 128.0f / 3.0f);

    printf("    The first 5 elements of quantized Q are: %d, %d, %d, %d, %d\n", Q_int8[0][0], Q_int8[0][1], Q_int8[0][2], Q_int8[0][3], Q_int8[0][4]);

    //! 3. 在Gemmini上计算 MatMul(Q, K^T)，统计周期数
    printf("Step 3: Start MatMul(Q, K^T) on Gemmini, measuring cycle counts.\n");

    static int32_t S_int32[BR][BC];    // 以INT32累加器存储结果

    uint32_t t0 = read_cycles();
    tiled_matmul_auto(/*dim_I=*/            BR,                 // 外部维度，结果的行
                      /*dim_J=*/            BC,                 // 外部维度，结果的列
                      /*dim_K=*/            HEAD_DIM,           // 中间维度，即(I, K) * (K, J) = (I, J)
                      /*A=*/                (elem_t *)Q_int8,
                      /*B=*/                (elem_t *)K_int8, 
                      /*D=*/                NULL,               // 偏置
                      /*C=*/                (int32_t *)S_int32, // C = A*B + D
                      /*stride_A=*/         HEAD_DIM,           // 步长为矩阵的列宽，表示矩阵中逻辑上的下一行与当前行在物理内存中的距离
                      /*stride_B=*/         HEAD_DIM,           // 在行主序存储下为列宽，不管转置
                      /*stride_D=*/         0,
                      /*stride_C=*/         BC,
                      /*A_scale_factor=*/   MVIN_SCALE_IDENTITY,// 输入数据的缩放因子，该参数为不缩放
                      /*B_scale_factor=*/   MVIN_SCALE_IDENTITY,
                      /*D_scale_factor=*/   MVIN_SCALE_IDENTITY,
                      /*act=*/              NO_ACTIVATION,      // 不使用激活函数
                      /*scale=*/            ACC_SCALE_IDENTITY, // 输出缩放因子
                      /*bert_scale=*/       0,                  // 不使用BERT相关操作的缩放
                      /*repeating_bias=*/   false,
                      /*transpose_A=*/      false,
                      /*transpose_B=*/      true,               // 转置K矩阵
                      /*full_C=*/           true,               // C矩阵输出为32位
                      /*low_D=*/            false,              // 是否为低精度偏置（y-8bit, n-32bit）
                      /*weightA=*/          0,                  // 稀疏性相关参数
                      /*tiled_matmul_type=*/WS                  // 使用Weight Stationary(Recommended)
                      );
    gemmini_fence();
    uint32_t t1 = read_cycles();
    
    printf("    MatMul(Q, K^T) completed in WS. Cycle counts: %d cycles.\n", t1 - t0);
    printf("    The first 5 elements of S_int32 are: %d, %d, %d, %d, %d\n", S_int32[0][0], S_int32[0][1], S_int32[0][2], S_int32[0][3], S_int32[0][4]);
    
    //! 4. 在Gemmini上计算 MatMul(P, V)，统计周期数
    printf("Step 4: Start MatMul(S, V) on Gemmini, measuring cycle counts.\n");

    static acc_t O_int32[BR][HEAD_DIM];
    static elem_t S_int8[BR][BC];                   // 将S矩阵量化为INT8，简单地在Tensor Level下进行量化

    int32_t S_max = int32_matrix_max((int32_t *)S_int32, BR * BC);

    printf("    The max value of S_int32 is: %d\n", S_max);

    float S_scale = 127.0f / (float)S_max;   // 量化因子
    quantize_int32_to_int8((int32_t *)S_int32, (int8_t *)S_int8, BR * BC, S_scale);
    
    printf("    The first 5 elements of quantized S are: %d, %d, %d, %d, %d\n", S_int8[0][0], S_int8[0][1], S_int8[0][2], S_int8[0][3], S_int8[0][4]);

    t0 = read_cycles();
    tiled_matmul_auto(/*dim_I=*/            BR,                 // 外部维度，结果的行
                      /*dim_J=*/            HEAD_DIM,           // 外部维度，结果的列
                      /*dim_K=*/            BC,                 // 中间维度，即(I, K) * (K, J) = (I, J)
                      /*A=*/                (elem_t *)S_int8,
                      /*B=*/                (elem_t *)V_int8, 
                      /*D=*/                NULL,               // 偏置
                      /*C=*/                (int32_t *)O_int32, // C = A*B + D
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
    gemmini_fence();
    t1 = read_cycles();

    printf("    MatMul(S, V) completed in WS. Cycle counts: %d cycles.\n", t1 - t0);
    printf("    The first 5 elements of O_int32 are: %d, %d, %d, %d, %d\n", O_int32[0][0], O_int32[0][1], O_int32[0][2], O_int32[0][3], O_int32[0][4]);
    
    printf("MatMul Cycle Count Measurement on Gemmini Completed.\n");

    return 0;
}