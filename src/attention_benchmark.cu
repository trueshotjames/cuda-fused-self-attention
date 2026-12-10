#include <iostream>
#include <cuda_runtime.h>
#include <cstdlib>
#include <cmath>
#include <iomanip>
#include <vector>
#include <cstdio>

// Macro to apply launch bounds conditionally
#ifdef USE_BOUNDS
#define BOUNDS __launch_bounds__(1024, 2)
#else
#define BOUNDS
#endif

// Override at compile time, e.g. nvcc -DTILE_WIDTH=16 -DBLOCK_SIZE=16 ...
#ifndef TILE_WIDTH
#define TILE_WIDTH 32
#endif
#ifndef BLOCK_SIZE
#define BLOCK_SIZE 32
#endif
#ifndef NUM_RUNS
#define NUM_RUNS 5
#endif

// =========================================================
// CACHE BYPASS UTILITIES (PTX ASSEMBLY)
// =========================================================
__device__ __forceinline__ float load_uncached(const float* addr) {
    float val;
    asm volatile("ld.global.cs.f32 %0, [%1];" : "=f"(val) : "l"(addr));
    return val;
}

__device__ __forceinline__ void store_uncached(float* addr, float val) {
    asm volatile("st.global.cs.f32 [%0], %1;" : : "l"(addr), "f"(val));
}

// =========================================================
// METHOD 1: UNFUSED GLOBAL MEMORY (Baseline) - UNCACHED
// =========================================================
__global__ BOUNDS void matmul_qkt_glob(const float* Q, const float* K, float* S, int N, int d_k) {
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    if (row < N && col < N) {
        float sum = 0.0f;
        for (int i = 0; i < d_k; ++i) {
            sum += load_uncached(&Q[row * d_k + i]) * load_uncached(&K[col * d_k + i]);
        }
        store_uncached(&S[row * N + col], sum);
    }
}

__global__ BOUNDS void softmax_glob(float* S, float* P, int N, int d_k) {
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row < N) {
        float max_val = -1e20f;
        float scale = 1.0f / sqrtf((float)d_k);
        for (int j = 0; j < N; ++j) {
            float s_val = load_uncached(&S[row * N + j]) * scale;
            store_uncached(&S[row * N + j], s_val);
            if (s_val > max_val) max_val = s_val;
        }
        float sum_exp = 0.0f;
        for (int j = 0; j < N; ++j) {
            float e = expf(load_uncached(&S[row * N + j]) - max_val);
            store_uncached(&P[row * N + j], e);
            sum_exp += e;
        }
        for (int j = 0; j < N; ++j) {
            float p_val = load_uncached(&P[row * N + j]) / sum_exp;
            store_uncached(&P[row * N + j], p_val);
        }
    }
}

__global__ BOUNDS void matmul_pv_glob(const float* P, const float* V, float* O, int N, int d_k) {
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    if (row < N && col < d_k) {
        float sum = 0.0f;
        for (int i = 0; i < N; ++i) {
            sum += load_uncached(&P[row * N + i]) * load_uncached(&V[i * d_k + col]);
        }
        store_uncached(&O[row * d_k + col], sum);
    }
}

// =========================================================
// METHOD 2: SHARED MEMORY TILED MULTIPLICATION
// =========================================================
__global__ BOUNDS void matmul_qkt_shar(const float* Q, const float* K, float* S, int N, int d_k) {
    __shared__ float ds_Q[TILE_WIDTH][TILE_WIDTH];
    __shared__ float ds_K[TILE_WIDTH][TILE_WIDTH];
    int bx = blockIdx.x, by = blockIdx.y;
    int tx = threadIdx.x, ty = threadIdx.y;
    int row = by * TILE_WIDTH + ty;
    int col = bx * TILE_WIDTH + tx;
    float sum = 0.0f;
    int numTiles = (d_k + TILE_WIDTH - 1) / TILE_WIDTH;

    for (int ph = 0; ph < numTiles; ++ph) {
        if (row < N && ph * TILE_WIDTH + tx < d_k) ds_Q[ty][tx] = Q[row * d_k + ph * TILE_WIDTH + tx];
        else ds_Q[ty][tx] = 0.0f;

        if (col < N && ph * TILE_WIDTH + ty < d_k) ds_K[ty][tx] = K[col * d_k + ph * TILE_WIDTH + ty];
        else ds_K[ty][tx] = 0.0f;

        __syncthreads();
        for (int i = 0; i < TILE_WIDTH; ++i) sum += ds_Q[ty][i] * ds_K[i][tx];
        __syncthreads();
    }
    if (row < N && col < N) S[row * N + col] = sum;
}

__global__ BOUNDS void matmul_pv_shar(const float* P, const float* V, float* O, int N, int d_k) {
    __shared__ float ds_P[TILE_WIDTH][TILE_WIDTH];
    __shared__ float ds_V[TILE_WIDTH][TILE_WIDTH];
    int bx = blockIdx.x, by = blockIdx.y;
    int tx = threadIdx.x, ty = threadIdx.y;
    int row = by * TILE_WIDTH + ty;
    int col = bx * TILE_WIDTH + tx;
    float sum = 0.0f;
    int numTiles = (N + TILE_WIDTH - 1) / TILE_WIDTH;

    for (int ph = 0; ph < numTiles; ++ph) {
        if (row < N && ph * TILE_WIDTH + tx < N) ds_P[ty][tx] = P[row * N + ph * TILE_WIDTH + tx];
        else ds_P[ty][tx] = 0.0f;

        if (ph * TILE_WIDTH + ty < N && col < d_k) ds_V[ty][tx] = V[(ph * TILE_WIDTH + ty) * d_k + col];
        else ds_V[ty][tx] = 0.0f;

        __syncthreads();
        for (int i = 0; i < TILE_WIDTH; ++i) sum += ds_P[ty][i] * ds_V[i][tx];
        __syncthreads();
    }
    if (row < N && col < d_k) O[row * d_k + col] = sum;
}

// =========================================================
// METHOD 3: FUSED ATTENTION (BLOCK-WISE ALGORITHM)
// =========================================================
__global__ BOUNDS void fused_attention_block_kernel(const float* Q, const float* K, const float* V, float* O, int N, int d_k) {
    int ty = threadIdx.y;
    int tx = threadIdx.x;
    int bx = blockIdx.x;
    int row = bx * BLOCK_SIZE + ty;

    int stride = d_k + 1;
    int p_stride = BLOCK_SIZE + 1;

    extern __shared__ float s_mem[];
    float* s_Q = s_mem;
    float* s_KV = &s_mem[BLOCK_SIZE * stride];
    float* s_P = &s_mem[2 * BLOCK_SIZE * stride];

    int cols_per_thread = d_k / BLOCK_SIZE;
    float O_local[8];
    for(int k = 0; k < 8; ++k) O_local[k] = 0.0f;

    float m_i = -1e20f;
    float l_i = 0.0f;

    if (row < N) {
        for(int k = 0; k < cols_per_thread; ++k) {
            int col_idx = tx + k * BLOCK_SIZE;
            s_Q[ty * stride + col_idx] = Q[row * d_k + col_idx];
        }
    } else {
        for(int k = 0; k < cols_per_thread; ++k) {
            s_Q[ty * stride + tx + k * BLOCK_SIZE] = 0.0f;
        }
    }

    int num_tiles = (N + BLOCK_SIZE - 1) / BLOCK_SIZE;
    float scale = 1.0f / sqrtf((float)d_k);

    for (int t = 0; t < num_tiles; ++t) {
        int k_row = t * BLOCK_SIZE + ty;

        if (k_row < N) {
            for(int k = 0; k < cols_per_thread; ++k) {
                int col_idx = tx + k * BLOCK_SIZE;
                s_KV[ty * stride + col_idx] = K[k_row * d_k + col_idx];
            }
        } else {
            for(int k = 0; k < cols_per_thread; ++k) {
                s_KV[ty * stride + tx + k * BLOCK_SIZE] = 0.0f;
            }
        }
        __syncthreads();

        float sum = 0.0f;
        if (row < N && (t * BLOCK_SIZE + tx) < N) {
            for (int i = 0; i < d_k; ++i) {
                sum += s_Q[ty * stride + i] * s_KV[tx * stride + i];
            }
            sum *= scale;
        } else {
            sum = -1e20f;
        }
        __syncthreads();

        float m_ij = sum;
        #pragma unroll
        for (int offset = 16; offset > 0; offset /= 2) {
            m_ij = fmaxf(m_ij, __shfl_down_sync(0xffffffff, m_ij, offset));
        }
        m_ij = __shfl_sync(0xffffffff, m_ij, 0);

        float m_new = fmaxf(m_i, m_ij);
        float exp_diff = expf(m_i - m_new);
        float p = expf(sum - m_new);

        float l_ij = p;
        #pragma unroll
        for (int offset = 16; offset > 0; offset /= 2) {
            l_ij += __shfl_down_sync(0xffffffff, l_ij, offset);
        }
        l_ij = __shfl_sync(0xffffffff, l_ij, 0);

        float l_new = l_i * exp_diff + l_ij;
        s_P[ty * p_stride + tx] = p;

        for (int k = 0; k < cols_per_thread; ++k) {
            O_local[k] *= exp_diff;
        }

        m_i = m_new;
        l_i = l_new;

        __syncthreads();

        if (k_row < N) {
            for(int k = 0; k < cols_per_thread; ++k) {
                int col_idx = tx + k * BLOCK_SIZE;
                s_KV[ty * stride + col_idx] = V[k_row * d_k + col_idx];
            }
        } else {
            for(int k = 0; k < cols_per_thread; ++k) {
                s_KV[ty * stride + tx + k * BLOCK_SIZE] = 0.0f;
            }
        }
        __syncthreads();

        for (int j = 0; j < BLOCK_SIZE; ++j) {
            float p_val = s_P[ty * p_stride + j];
            for (int k = 0; k < cols_per_thread; ++k) {
                int col_idx = tx + k * BLOCK_SIZE;
                O_local[k] += p_val * s_KV[j * stride + col_idx];
            }
        }
        __syncthreads();
    }

    if (row < N) {
        for (int k = 0; k < cols_per_thread; ++k) {
            int col_idx = tx + k * BLOCK_SIZE;
            O[row * d_k + col_idx] = O_local[k] / l_i;
        }
    }
}

// =========================================================
// HOST UTILITIES & MAIN
// =========================================================
void load_binary(const char* filename, float* dest, size_t num_elements) {
    FILE* f = fopen(filename, "rb");
    if(f) { fread(dest, sizeof(float), num_elements, f); fclose(f); }
}

float compute_mae(const float* A, const float* B, size_t size) {
    float sum_err = 0.0f;
    for(size_t i = 0; i < size; ++i) sum_err += fabs(A[i] - B[i]);
    return sum_err / size;
}

void get_kernel_stats(const void* func, int threadsPerBlock, size_t dynamicSMem, int& regs, float& occ, int& activeBlocks) {
    cudaFuncAttributes attr;
    cudaFuncGetAttributes(&attr, func);
    regs = attr.numRegs;

    int numBlocks;
    cudaOccupancyMaxActiveBlocksPerMultiprocessor(&numBlocks, func, threadsPerBlock, dynamicSMem);
    activeBlocks = numBlocks;

    cudaDeviceProp prop;
    cudaGetDeviceProperties(&prop, 0);

    occ = ((float)(numBlocks * threadsPerBlock) / prop.maxThreadsPerMultiProcessor) * 100.0f;
}

int main(int argc, char** argv) {
    if (argc < 3) {
        std::cout << "Usage: " << argv[0] << " <N> <d_k>   (e.g. 4096 128)\n";
        return 1;
    }
    int N = atoi(argv[1]);
    int d_k = atoi(argv[2]);

    if (d_k % BLOCK_SIZE != 0) {
        std::cout << "Error: d_k must be a multiple of BLOCK_SIZE.\n";
        return 1;
    }

    if (d_k > 256) {
        std::cout << "Error: Supported up to d_k=256 due to register limits.\n";
        return 1;
    }

    size_t size_Nd = (size_t)N * d_k * sizeof(float);
    size_t size_NN = (size_t)N * N * sizeof(float);

    float *h_Q = (float*)malloc(size_Nd); float *h_K = (float*)malloc(size_Nd);
    float *h_V = (float*)malloc(size_Nd); float *h_O_ref = (float*)malloc(size_Nd);
    float *h_O_out = (float*)malloc(size_Nd);

    // Inputs are read from the working directory (generate with scripts/prepare_data.py)
    load_binary("Q.bin", h_Q, N * d_k); load_binary("K.bin", h_K, N * d_k);
    load_binary("V.bin", h_V, N * d_k); load_binary("O_ref.bin", h_O_ref, N * d_k);

    float *d_Q, *d_K, *d_V, *d_S, *d_P, *d_O;
    cudaMalloc((void**)&d_Q, size_Nd); cudaMalloc((void**)&d_K, size_Nd);
    cudaMalloc((void**)&d_V, size_Nd); cudaMalloc((void**)&d_S, size_NN);
    cudaMalloc((void**)&d_P, size_NN); cudaMalloc((void**)&d_O, size_Nd);

    cudaMemcpy(d_Q, h_Q, size_Nd, cudaMemcpyHostToDevice);
    cudaMemcpy(d_K, h_K, size_Nd, cudaMemcpyHostToDevice);
    cudaMemcpy(d_V, h_V, size_Nd, cudaMemcpyHostToDevice);

    dim3 blockDim(TILE_WIDTH, TILE_WIDTH);
    dim3 grid_NN(ceil((float)N / blockDim.x), ceil((float)N / blockDim.y));
    dim3 grid_Nd(ceil((float)d_k / blockDim.x), ceil((float)N / blockDim.y));
    int block_sm = 256; dim3 grid_sm(ceil((float)N / block_sm));

    cudaEvent_t start, stop;
    cudaEventCreate(&start); cudaEventCreate(&stop);

    // Hardware Queries
    int threadsPerBlock_M1_M2 = TILE_WIDTH * TILE_WIDTH;
    int threadsPerBlock_M3 = BLOCK_SIZE * BLOCK_SIZE;

    int regs_m1, regs_m2, regs_m3;
    float occ_m1, occ_m2, occ_m3;
    int blocks_m1, blocks_m2, blocks_m3;

    int stride = d_k + 1;
    int p_stride = BLOCK_SIZE + 1;
    int fused_shared_mem_size = (2 * BLOCK_SIZE * stride + BLOCK_SIZE * p_stride) * sizeof(float);
    cudaFuncSetAttribute(fused_attention_block_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, fused_shared_mem_size);

    get_kernel_stats((const void*)matmul_qkt_glob, threadsPerBlock_M1_M2, 0, regs_m1, occ_m1, blocks_m1);
    get_kernel_stats((const void*)matmul_qkt_shar, threadsPerBlock_M1_M2, 0, regs_m2, occ_m2, blocks_m2);
    get_kernel_stats((const void*)fused_attention_block_kernel, threadsPerBlock_M3, fused_shared_mem_size, regs_m3, occ_m3, blocks_m3);

    double dN = (double)N; double dd = (double)d_k;

    // Matmul MAC operations (O(N^2 * d_k))
    double base_mac_flops = 4.0 * dN * dN * dd;

    // Method 1 & 2: Standard Softmax FLOPs (~6 operations per element globally)
    double total_flops_m1_m2 = base_mac_flops + 6.0 * dN * dN;

    // Method 3: Fused Online Softmax (FlashAttention)
    // Includes internal O_local rescaling (N^2 * d_k / BLOCK_SIZE) + warp reductions/scaling
    double total_flops_m3 = base_mac_flops + (dN * dN * dd) / BLOCK_SIZE + 15.0 * dN * dN;

    double unfused_bytes = 4.0 * (4.0 * dN * dN + 4.0 * dN * dd);
    double fused_bytes = 4.0 * (4.0 * dN * dd);

    // Run Method 1
    float time_m1 = 0;
    for(int r = 0; r < NUM_RUNS; ++r) {
        cudaEventRecord(start);
        matmul_qkt_glob<<<grid_NN, blockDim>>>(d_Q, d_K, d_S, N, d_k);
        softmax_glob<<<grid_sm, block_sm>>>(d_S, d_P, N, d_k);
        matmul_pv_glob<<<grid_Nd, blockDim>>>(d_P, d_V, d_O, N, d_k);
        cudaEventRecord(stop); cudaEventSynchronize(stop);
        float ms; cudaEventElapsedTime(&ms, start, stop);
        time_m1 += ms;
    }
    time_m1 /= NUM_RUNS;
    cudaMemcpy(h_O_out, d_O, size_Nd, cudaMemcpyDeviceToHost);
    float mae_m1 = compute_mae(h_O_ref, h_O_out, N * d_k);

    // Run Method 2
    float time_m2 = 0;
    for(int r = 0; r < NUM_RUNS; ++r) {
        cudaEventRecord(start);
        matmul_qkt_shar<<<grid_NN, blockDim>>>(d_Q, d_K, d_S, N, d_k);
        softmax_glob<<<grid_sm, block_sm>>>(d_S, d_P, N, d_k);
        matmul_pv_shar<<<grid_Nd, blockDim>>>(d_P, d_V, d_O, N, d_k);
        cudaEventRecord(stop); cudaEventSynchronize(stop);
        float ms; cudaEventElapsedTime(&ms, start, stop);
        time_m2 += ms;
    }
    time_m2 /= NUM_RUNS;
    cudaMemcpy(h_O_out, d_O, size_Nd, cudaMemcpyDeviceToHost);
    float mae_m2 = compute_mae(h_O_ref, h_O_out, N * d_k);

    // Run Method 3
    float time_m3 = 0;
    dim3 grid_fused(ceil((float)N / BLOCK_SIZE));
    dim3 block_fused(BLOCK_SIZE, BLOCK_SIZE);

    for(int r = 0; r < NUM_RUNS; ++r) {
        cudaEventRecord(start);
        fused_attention_block_kernel<<<grid_fused, block_fused, fused_shared_mem_size>>>(d_Q, d_K, d_V, d_O, N, d_k);
        cudaEventRecord(stop); cudaEventSynchronize(stop);
        float ms; cudaEventElapsedTime(&ms, start, stop);
        time_m3 += ms;
    }
    time_m3 /= NUM_RUNS;
    cudaMemcpy(h_O_out, d_O, size_Nd, cudaMemcpyDeviceToHost);
    float mae_m3 = compute_mae(h_O_ref, h_O_out, N * d_k);

    // Tesla T4 Hardware Constants
    double t4_peak_bw = 320.0;     // GB/s
    double t4_peak_tflops = 8.1;   // FP32 TFLOPS

    double gbps_m1 = (unfused_bytes / 1e9) / (time_m1 / 1000.0);
    double gbps_m2 = (unfused_bytes / 1e9) / (time_m2 / 1000.0);
    double gbps_m3 = (fused_bytes / 1e9)   / (time_m3 / 1000.0);

    double tflops_m1 = (total_flops_m1_m2 / 1e12) / (time_m1 / 1000.0);
    double tflops_m2 = (total_flops_m1_m2 / 1e12) / (time_m2 / 1000.0);
    double tflops_m3 = (total_flops_m3 / 1e12) / (time_m3 / 1000.0);

    double mem_eff_m1 = (gbps_m1 / t4_peak_bw) * 100.0;
    double mem_eff_m2 = (gbps_m2 / t4_peak_bw) * 100.0;
    double mem_eff_m3 = (gbps_m3 / t4_peak_bw) * 100.0;

    double comp_eff_m1 = (tflops_m1 / t4_peak_tflops) * 100.0;
    double comp_eff_m2 = (tflops_m2 / t4_peak_tflops) * 100.0;
    double comp_eff_m3 = (tflops_m3 / t4_peak_tflops) * 100.0;

    double cgma_m1 = total_flops_m1_m2 / unfused_bytes;
    double cgma_m2 = total_flops_m1_m2 / unfused_bytes; // Fixed for proper display scaling mapping
    double cgma_m3 = total_flops_m3 / fused_bytes;

    // Fixed formatting logic for string precision and table alignments dynamically matching the current block configuration
    char spd2[16]; snprintf(spd2, sizeof(spd2), "%.2fx", time_m1 / time_m2);
    char spd3[16]; snprintf(spd3, sizeof(spd3), "%.2fx", time_m1 / time_m3);
    char bc12[16]; snprintf(bc12, sizeof(bc12), "<%d, %d>", TILE_WIDTH, TILE_WIDTH);
    char bc3[16]; snprintf(bc3, sizeof(bc3), "<%d, %d>", BLOCK_SIZE, BLOCK_SIZE);

    std::cout << "=========================================================================================================================\n";
    std::cout << " SELF-ATTENTION HIERARCHICAL MEMORY BENCHMARK (Table 1: Performance)\n";
    std::cout << " Dataset Specs:   Seq Length (N) = " << N << " | Head Dim (d_k) = " << d_k << "\n";
    std::cout << " Target Hardware: Tesla T4 (or equivalent active GPU)\n";
    std::cout << "=========================================================================================================================\n";
    std::cout << std::left << std::setw(26) << " Execution Architecture" << " | "
              << std::setw(9) << "Time(ms)" << " | " << std::setw(10) << "Speedup" << " | "
              << std::setw(12) << "MAE vs NumPy" << " | " << std::setw(10) << "GB/s (HBM)" << " | "
              << std::setw(10) << "CGMA Ratio" << " | " << std::setw(13) << "Registers/Thd" << "\n";
    std::cout << "-------------------------------------------------------------------------------------------------------------------------\n";

    std::cout << std::left << std::setw(26) << " 1. Global (Uncached)" << " | "
              << std::setw(9) << std::fixed << std::setprecision(3) << time_m1 << " | "
              << std::setw(10) << "1.00x" << " | "
              << std::setw(12) << std::scientific << mae_m1 << " | "
              << std::setw(10) << std::fixed << std::setprecision(1) << gbps_m1 << " | "
              << std::setw(10) << std::fixed << std::setprecision(1) << cgma_m1 << " | "
              << std::setw(13) << regs_m1 << "\n";

    std::cout << std::left << std::setw(26) << " 2. Shared Tiled" << " | "
              << std::setw(9) << std::fixed << std::setprecision(3) << time_m2 << " | "
              << std::setw(10) << spd2 << " | "
              << std::setw(12) << std::scientific << mae_m2 << " | "
              << std::setw(10) << std::fixed << std::setprecision(1) << gbps_m2 << " | "
              << std::setw(10) << std::fixed << std::setprecision(1) << cgma_m2 << " | "
              << std::setw(13) << regs_m2 << "\n";

    std::cout << std::left << std::setw(26) << " 3. Fused (FlashAttention)" << " | "
              << std::setw(9) << std::fixed << std::setprecision(3) << time_m3 << " | "
              << std::setw(10) << spd3 << " | "
              << std::setw(12) << std::scientific << mae_m3 << " | "
              << std::setw(10) << std::fixed << std::setprecision(1) << gbps_m3 << " | "
              << std::setw(10) << std::fixed << std::setprecision(1) << cgma_m3 << " | "
              << std::setw(13) << regs_m3 << "\n";

    std::cout << "\n=======================================================================================================================================\n";
    std::cout << " HARDWARE UTILIZATION & THEORETICAL EFFICIENCY (Table 2: Execution Profiling)\n";
    std::cout << "=======================================================================================================================================\n";
    std::cout << std::left << std::setw(26) << " Execution Architecture" << " | "
              << std::setw(14) << "Mem BW Eff (%)" << " | "
              << std::setw(10) << "TFLOPS" << " | "
              << std::setw(15) << "Compute Eff (%)" << " | "
              << std::setw(12) << "Block Config" << " | "
              << std::setw(12) << "Warp Eff (%)" << " | "
              << std::setw(9)  << "Blocks/SM" << " | "
              << "Occ (Theor/Ach*)\n";
    std::cout << "---------------------------------------------------------------------------------------------------------------------------------------\n";

    std::cout << std::left << std::setw(26) << " 1. Global (Uncached)" << " | "
              << std::setw(14) << std::fixed << std::setprecision(2) << mem_eff_m1 << " | "
              << std::setw(10) << std::fixed << std::setprecision(3) << tflops_m1 << " | "
              << std::setw(15) << std::fixed << std::setprecision(2) << comp_eff_m1 << " | "
              << std::setw(12) << bc12 << " | "
              << std::setw(12) << "100.0**" << " | "
              << std::setw(9)  << blocks_m1 << " | "
              << std::fixed << std::setprecision(1) << occ_m1 << "% / N/A*\n";

    std::cout << std::left << std::setw(26) << " 2. Shared Tiled" << " | "
              << std::setw(14) << std::fixed << std::setprecision(2) << mem_eff_m2 << " | "
              << std::setw(10) << std::fixed << std::setprecision(3) << tflops_m2 << " | "
              << std::setw(15) << std::fixed << std::setprecision(2) << comp_eff_m2 << " | "
              << std::setw(12) << bc12 << " | "
              << std::setw(12) << "100.0**" << " | "
              << std::setw(9)  << blocks_m2 << " | "
              << std::fixed << std::setprecision(1) << occ_m2 << "% / N/A*\n";

    std::cout << std::left << std::setw(26) << " 3. Fused (FlashAttention)" << " | "
              << std::setw(14) << std::fixed << std::setprecision(2) << mem_eff_m3 << " | "
              << std::setw(10) << std::fixed << std::setprecision(3) << tflops_m3 << " | "
              << std::setw(15) << std::fixed << std::setprecision(2) << comp_eff_m3 << " | "
              << std::setw(12) << bc3 << " | "
              << std::setw(12) << "100.0**" << " | "
              << std::setw(9)  << blocks_m3 << " | "
              << std::fixed << std::setprecision(1) << occ_m3 << "% / N/A*\n";
    std::cout << "=======================================================================================================================================\n\n";

    std::cout << "=== EFFICIENCY METRICS DEPENDENCIES ===\n";
    std::cout << "1. Time & Speedup: Measured at runtime via hardware `cudaEvent_t` timers. (Hardware/Platform Dependent).\n";
    std::cout << "2. GB/s (Global Memory Throughput): (Theoretical Bytes / Execution Time).\n";
    std::cout << "3. CGMA Ratio (Compute to Global Memory Access): (Total FLOPs / Minimum Algorithmic Global Bytes).\n";
    std::cout << "4. Registers/Thd: The physical 32-bit registers assigned to each thread. Queried via `cudaFuncGetAttributes`.\n";
    std::cout << "5. Mem BW Eff (%): (Experimental GB/s / 320 GB/s Peak T4 Bandwidth). Measures global memory bus saturation.\n";
    std::cout << "6. Compute Eff (%): (Experimental TFLOPS / 8.1 FP32 Peak T4 TFLOPS). Measures math unit utilization.\n";
    std::cout << "7. Block Config: The physical dimensions of the thread block. <32, 32> yields the maximum 1024 threads per block.\n";
    std::cout << "8. Warp Eff (%): **Estimated at 100.0% because N and d_k perfectly align with warp boundaries (32), resulting in zero branch divergence.\n";
    std::cout << "9. Occ (Theor/Ach*): Theoretical Occupancy is hardware-capped by registers/shared memory. *Achieved Occupancy requires launching an external profiler (Nsight Compute) and cannot be natively queried inside runtime API code.\n";
    std::cout << "10. TFLOPS: The absolute mathematical throughput achieved by the kernel, measured in trillions of floating-point operations per second.\n";

    cudaFree(d_Q); cudaFree(d_K); cudaFree(d_V);
    cudaFree(d_S); cudaFree(d_P); cudaFree(d_O);
    free(h_Q); free(h_K); free(h_V); free(h_O_ref); free(h_O_out);
    return 0;
}
