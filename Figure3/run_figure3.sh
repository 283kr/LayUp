#!/bin/bash
# =============================================================================
# Figure 3: Latency breakdown by memory-allocation combination (GPT-2 Small)
#   ex0 (baseline) with pe (memory-placement) sweep:
#     pe 0 = device memory (all tensors)      -> Baseline
#     pe 1 = pinned host (A, W, G, OS)
#     pe 2 = pinned host (W, G, OS)
#     pe 3 = pinned host (G, OS)
#   B=1, T=512. Latency only (compute shape independent of LR/steps), so -x 20.
# Output: figure3_data.csv  ->  plot with: python3 plot_figure3.py
# =============================================================================
set -u
HERE="$(cd "$(dirname "$0")" && pwd)"
ENGINE="$(cd "$HERE/../llm.c" && pwd)"
OUT="$HERE/figure3_data.csv"
cd "$ENGINE"

# --- build ---
gcc -Ofast -Wno-unused-result -march=armv8-a+simd -fopenmp -c bf16_gpt2_update_cpu.c -o bf16_gpt2_update_cpu.o || exit 1
/usr/local/cuda-12.6/bin/nvcc -O3 -t=0 --use_fast_math -std=c++17 -DENABLE_BF16 -c train_gpt2.cu -o train_gpt2.o -lcublas -lcublasLt -lnvidia-ml || exit 1
/usr/local/cuda-12.6/bin/nvcc -o train_gpt2cu train_gpt2.o bf16_gpt2_update_cpu.o -L/usr/local/cuda/lib64 -L/usr/lib/aarch64-linux-gnu -lcublas -lcublasLt -lnvidia-ml -lm -lgomp -lcudart || exit 1

echo "pe,FWD,BWD,gradnorm,Pupdate,Train_step,VRAM,cal_mem" > "$OUT"
for pe in 0 1 2 3; do
    log=$(mktemp)
    # Clear cache between experiment conditions (real-experiment protocol)
    sudo sh -c "sync; echo 3 > /proc/sys/vm/drop_caches"
    ./train_gpt2cu -b 1 -t 512 -x 20 -ex 0 -pe $pe -e gpt2_124M_bf16.bin > "$log" 2>&1
    g(){ grep "^$1:" "$log" | tail -1 | sed -E 's/.*:([0-9.]+):.*/\1/'; }
    echo "$pe,$(g 'FWD Time'),$(g 'BWD Time'),$(g 'gradnorm Time'),$(g 'Param_update Time'),$(g 'Train_step Time'),$(g VRAM),$(g cal_mem)" >> "$OUT"
    rm -f "$log"
done
echo "Data -> $OUT"

# --- plot ---
cd "$HERE"
MPLBACKEND=Agg python3 plot_figure3.py
echo "Figure -> $HERE/figure3.png"
