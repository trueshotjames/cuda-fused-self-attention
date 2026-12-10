"""Rebuild and run the benchmark across tile/block configurations (stress tests).

Run from the directory that holds Q.bin, K.bin, V.bin and O_ref.bin:
    python scripts/sweep_configs.py [path/to/attention_benchmark.cu]
"""
import subprocess
import sys
from pathlib import Path

SRC = Path(sys.argv[1] if len(sys.argv) > 1 else Path(__file__).resolve().parent.parent / "src" / "attention_benchmark.cu")
N, D_K = "4096", "128"

CONFIGS = [
    {"name": "BASELINE (Tile=32, Block=32)", "tile": 32, "block": 32, "flags": []},
    {"name": "STRESS TEST (Tile=8, Block=8)", "tile": 8, "block": 8, "flags": []},
    {"name": "Memory Constrained (Tile=16, Block=16)", "tile": 16, "block": 16, "flags": []},
    {"name": "Compute Constrained (Tile=32, Block=16)", "tile": 32, "block": 16, "flags": []},
    {"name": "REGISTER PRESSURE (Tile=8, Block=8, __launch_bounds__)", "tile": 8, "block": 8, "flags": ["-DUSE_BOUNDS"]},
]

for cfg in CONFIGS:
    print(f"\n{'=' * 80}\n>>> Running: {cfg['name']}\n{'=' * 80}", flush=True)
    cmd = ["nvcc", "-O3", "-arch=sm_75", "-Wno-deprecated-gpu-targets",
           f"-DTILE_WIDTH={cfg['tile']}", f"-DBLOCK_SIZE={cfg['block']}", *cfg["flags"],
           str(SRC), "-o", "attention_benchmark_sweep"]
    build = subprocess.run(cmd, capture_output=True, text=True)
    if build.returncode != 0:
        print("Compilation failed:\n", build.stderr)
        continue
    run = subprocess.run(["./attention_benchmark_sweep", N, D_K], capture_output=True, text=True)
    print(run.stdout)

Path("attention_benchmark_sweep").unlink(missing_ok=True)
