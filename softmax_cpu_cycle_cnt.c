//////////////////////////////////////////////
// 统计在Rocket上进行Softmax操作所需的周期数
// 分如下子算子统计：
// 1. m = max(m_old, rowmax(S))
// 2. P = exp(S - m)
// 3. l = exp(m_old - m) * l_old + rowsum(P)
// 4. Softmax(S) = P / l
// 其中，设置分块大小为BC=500，BR=128
// 设置m_old初始值为0，l_old初始值为1（仅供模拟计算使用）
//////////////////////////////////////////////
#include <stdio.h>
#include <stdint.h>
#include <stdlib.h>
#include <math.h>

#include "include/gemmini_testutils.h"
#include "include/gemmini.h"
#include "include/gemmini_params.h"
#include "bareMetalC/flash_attn_on_riscv_npu/flash_attn_on_riscv_npu.h"

int main() {
    vectors_setup();

    printf("Starting Softmax CPU Cycle Count Measurement...\n");

    //! 1. 随机初始化S
    static float S[BR][BC];

    init_S_normal_fp32(S, 42, 0.0f, 1.0f);

    // 简单线性初始化至0-10，便于观察
    // for (uint32_t i=0; i<BR; i++) {
    //     for (uint32_t j=0; j<BC; j++) {
    //         S[i][j] = ((float)((i * BC + j) % 100)) / 10.0f;
    //     }
    // }

    printf("    Initialized S matrix of shape %dx%d with N(0, 1) distribution.\n    The first 5 elements of S are: ", BR, BC);
    print_float32_4dp(S[0][0]);
    printf(", ");
    print_float32_4dp(S[0][1]);
    printf(", ");
    print_float32_4dp(S[0][2]);
    printf(", ");
    print_float32_4dp(S[0][3]);
    printf(", ");
    print_float32_4dp(S[0][4]);
    printf("\n");
    
    //! 2. 计算 m = max(m_old, rowmax(S))
    static float m[BR];
    static float sum[BR];

    uint32_t t0 = read_cycles();
    for (uint16_t r=0; r<BR; r++) {             // 遍历分块的每一行/没有RVV只能这样写
        m[r] = 0;   // 设置每一行的m_old均为0
        for (uint16_t c=0; c<BC; c++) {         // 遍历分块的每一列
            m[r] = fmaxf(m[r], S[r][c]);
        }
    }
    uint32_t t1 = read_cycles();

    printf("Step 1: Row Max Calculation Finished, Cycles: %d cycles\n", t1 - t0);
    printf("    The max value of the first row is: ");
    print_float32_4dp(m[0]);
    printf("\n");

    //! 3. 计算 P = exp(S - m)
    static float P_unnorm[BR][BC];

    t0 = read_cycles();
    for (uint16_t r=0; r<BR; r++) {             // 遍历分块的每一行
        for (uint16_t c=0; c<BC; c++) {         // 遍历分块的每一列
            P_unnorm[r][c] = expf(S[r][c] - m[r]);
        }
    }
    t1 = read_cycles();

    printf("Step 2: Exponentiation Calculation Finished, Cycles: %d cycles\n", t1 - t0);
    printf("    The first 5 elements of P (unnormalized) are: ");
    print_float32_4dp(P_unnorm[0][0]);
    printf(", ");
    print_float32_4dp(P_unnorm[0][1]);
    printf(", ");
    print_float32_4dp(P_unnorm[0][2]);
    printf(", ");
    print_float32_4dp(P_unnorm[0][3]);
    printf(", ");
    print_float32_4dp(P_unnorm[0][4]);
    printf("\n");

    //! 4. 计算 l = exp(m_old - m) * l_old + rowsum(P)
    static float l[BR];

    t0 = read_cycles();
    for (uint16_t r=0; r<BR; r++) {             // 遍历分块的每一行
        float rowsum = 0.0f;
        l[r] = 1.0f;                            // 设置每一行的l_old均为1
        for (uint16_t c=0; c<BC; c++) {         // 遍历分块的每一列
            rowsum += P_unnorm[r][c];
        }
        l[r] = l[r] * expf(0.0f - m[r]) + rowsum;
    }
    t1 = read_cycles();

    printf("Step 3: Row Sum Calculation Finished, Cycles: %d cycles\n", t1 - t0);
    printf("    The row sum value of the first row is: ");
    print_float32_4dp(l[0]);
    printf("\n");

    //! 5. 计算 Softmax(S) = P / l
    static float P[BR][BC];

    t0 = read_cycles();
    for (uint16_t r=0; r<BR; r++) {
        float inv_l = 1.0f / l[r];
        for (uint16_t c=0; c<BC; c++) {
            P[r][c] = P_unnorm[r][c] * inv_l;
        }
    }
    t1 = read_cycles();

    printf("Step 4: Normalization Calculation Finished, Cycles: %d cycles\n", t1 - t0);
    printf("    The first 5 elements of Softmax(S) are: ");
    print_float32_4dp(P[0][0]);
    printf(", ");
    print_float32_4dp(P[0][1]);
    printf(", ");
    print_float32_4dp(P[0][2]);
    printf(", ");
    print_float32_4dp(P[0][3]);
    printf(", ");
    print_float32_4dp(P[0][4]);
    printf("\n");

    printf("Softmax CPU Cycle Count Measurement Finished.\n");

    return 0;
}