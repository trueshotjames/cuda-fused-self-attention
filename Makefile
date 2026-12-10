NVCC  ?= nvcc
# Tesla T4 (Turing) = sm_75. Use sm_80 for A100, sm_86 for RTX 30xx, etc.
ARCH  ?= sm_75
FLAGS ?= -O3 -arch=$(ARCH) -Wno-deprecated-gpu-targets

all: attention_benchmark device_query

attention_benchmark: src/attention_benchmark.cu
	$(NVCC) $(FLAGS) $< -o $@

device_query: src/device_query.cu
	$(NVCC) $(FLAGS) $< -o $@

data:
	python scripts/prepare_data.py

run: attention_benchmark
	./attention_benchmark 4096 128

sweep:
	python scripts/sweep_configs.py

clean:
	rm -f attention_benchmark device_query attention_benchmark_sweep

.PHONY: all data run sweep clean
