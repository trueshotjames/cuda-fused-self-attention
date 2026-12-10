# Fused Self-Attention in CUDA: Breaking the Memory Wall

Three CUDA implementations of single-head scaled dot-product attention, from a naive global-memory baseline to a fused, FlashAttention-style kernel, benchmarked on an NVIDIA Tesla T4.

**Result:** the fused kernel runs **7.77× faster** than the baseline (114.3 ms → 14.7 ms at N = 4096, d_k = 128) with slightly lower error versus a NumPy reference.

> Mini-project for **CS 239: Parallel Computing**, University of the Philippines Diliman.
> Author: **King James B. Villasin** · Professor: **Francis Cabarle**
> Full write-up: [`report/report.pdf`](report/report.pdf)

## The problem

Attention computes

```
O = softmax(Q Kᵀ / √d_k) · V        Q, K, V ∈ ℝ^(N × d_k)
```

A straightforward implementation materializes the N × N score matrix in global memory (HBM), reads it back for the softmax, writes it again, and reads it once more for the multiply with V. At N = 4096 that is a 64 MB matrix moved several times for each head. The GPU spends its time waiting on memory rather than computing: the "memory wall".

## Approach

All three methods compute the same result from the same `Q.bin`, `K.bin` and `V.bin` inputs and are checked against a NumPy "golden" output (`O_ref.bin`).

| # | Method | Kernels | What it does |
|---|--------|---------|--------------|
| 1 | **Global memory (baseline)** | `matmul_qkt_glob` → `softmax_glob` → `matmul_pv_glob` | Three unfused kernels. Every load/store uses PTX `ld/st.global.cs` to bypass cache, so this is a pure HBM-bound baseline. |
| 2 | **Shared-memory tiled** | `matmul_qkt_shar` → `softmax_glob` → `matmul_pv_shar` | Classic 32 × 32 tiled matrix multiplies in shared memory. The N × N matrices still go through HBM. |
| 3 | **Fused (FlashAttention-style)** | `fused_attention_block_kernel` | One kernel. Each block holds a tile of Q in shared memory, streams K/V tiles through it, and keeps a running max and sum (**online softmax**) via warp shuffles (`__shfl_down_sync`). Output accumulators live in registers. The N × N matrix is never written to HBM. |

Shared-memory rows are padded (`stride = d_k + 1`) to avoid bank conflicts.

## Results (Tesla T4, N = 4096, d_k = 128, mean of 5 runs)

| Method | Time (ms) | Speed-up | MAE vs NumPy | HBM GB/s | CGMA ratio | TFLOPS | Regs/thread |
|---|---:|---:|---:|---:|---:|---:|---:|
| 1. Global (uncached) | 114.303 | 1.00× | 2.128e-05 | 2.4 | 31.4 | 0.076 | 64 |
| 2. Shared tiled | 19.991 | 5.72× | 2.128e-05 | 13.8 | 31.4 | 0.435 | 45 |
| 3. **Fused** | **14.717** | **7.77×** | **1.991e-05** | 0.6 | **1062.0** | **0.605** | 64 |

The fused kernel uses about 34× more compute per byte of global memory traffic (CGMA 1062 vs 31.4). It also does slightly *more* arithmetic, because it rescales accumulators on the fly, and it still finishes first. Raw outputs: [`results/`](results/).

### Stress tests (tile / block size)

| Config | Method 2 speed-up | Method 3 speed-up | Method 3 MAE |
|---|---:|---:|---:|
| Tile 32, Block 32 (baseline) | 5.10× | 6.78× | 1.99e-05 |
| Tile 32, Block 16 (compute-constrained) | 5.06× | 7.13× | 3.79e-01 ⚠️ |
| Tile 16, Block 16 (memory-constrained) | 3.54× | 5.23× | 3.79e-01 ⚠️ |
| Tile 8, Block 8 | 2.85× | 4.89× | 6.67e-01 ⚠️ |
| Tile 8, Block 8 + `__launch_bounds__` | 2.40× | 4.02× | 6.67e-01 ⚠️ |

⚠️ **Known limitation:** the fused kernel's warp-shuffle reductions assume `BLOCK_SIZE = 32`, so one warp covers exactly one row. With smaller blocks a warp spans several rows, the row max and sum mix across rows, and the output is wrong. Use `BLOCK_SIZE = 32` (the default) for correct results. The kernel also needs `d_k` to be a multiple of `BLOCK_SIZE` and `d_k / BLOCK_SIZE ≤ 8`.

## Build & run

**Requirements:** an NVIDIA GPU with CUDA Toolkit (`nvcc`), and Python 3 with `numpy` and `tensorflow` (only for data preparation). Google Colab with a T4 runtime works out of the box.

```bash
# 1. Generate inputs: downloads the English–Spanish Anki pairs and writes
#    Q.bin, K.bin, V.bin, O_ref.bin (float32, 4096 × 128) to the current directory
python scripts/prepare_data.py          # needs ~3 GB RAM

# 2. Build (default -arch=sm_75 for the T4; override with ARCH=sm_86 etc.)
make

# 3. Run: ./attention_benchmark <N> <d_k>
./attention_benchmark 4096 128

# Optional: query the GPU, or sweep tile/block sizes
./device_query
python scripts/sweep_configs.py
```

Without `make`:

```bash
nvcc -O3 -arch=sm_75 src/attention_benchmark.cu -o attention_benchmark
nvcc -O3 -arch=sm_75 -DTILE_WIDTH=16 -DBLOCK_SIZE=16 src/attention_benchmark.cu -o attention_benchmark   # custom tiles
```

Or open [`notebooks/self_attention_benchmark.ipynb`](notebooks/self_attention_benchmark.ipynb) in Colab and run all cells.

## Repository layout

```
src/attention_benchmark.cu   all three methods, timing, MAE and hardware metrics
src/device_query.cu          prints GPU properties and picks a tile width
scripts/prepare_data.py      dataset → Q/K/V + NumPy reference output
scripts/sweep_configs.py     rebuild and run across tile/block configurations
notebooks/                   original Colab notebook, with outputs
results/                     raw benchmark output from the T4 runs
report/                      LaTeX source and PDF of the full report
```

## Scope & notes

- Single batch, single attention head, forward pass only, FP32. Q/K/V come from real tokenized text, but the embedding and projection weights are random (seeded), so the attention values themselves carry no meaning.
- Timing uses `cudaEvent_t`. Achieved occupancy needs Nsight Compute; the table reports theoretical occupancy only.
- The report's dataset section mentions N = 8,192; the benchmarks in this repo were run at N = 4096.

## References

- Vaswani et al., *Attention Is All You Need*, NeurIPS 2017.
- Dao et al., *FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness*, NeurIPS 2022.
- Kirk & Hwu, *Programming Massively Parallel Processors*.
- Chollet, *Deep Learning with Python*, 2nd ed. (data preprocessing pipeline).
- Dataset: English–Spanish sentence pairs from [manythings.org/anki](https://www.manythings.org/anki/) (Tatoeba).
