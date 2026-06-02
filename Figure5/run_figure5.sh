#!/bin/bash
# =============================================================================
# Figure 5: Per-step training latency & memory for GPT-2 Small/Medium/Large
#   LayUp configurations (B=1, T=512):
#     ex 0 = GPU-only (Baseline)
#     ex 3 = LayUp (LP)
#     ex 2 = LayUp (LP+PP)
#     ex 1 = LayUp (LP+PP+GB)
#   Latency only -> -x 20. cal_mem = computed model memory (memory marker).
# Output: figure5_data.csv  ->  plot with: python3 plot_figure5.py
# =============================================================================
set -u
HERE="$(cd "$(dirname "$0")" && pwd)"
ENGINE="$(cd "$HERE/../llm.c" && pwd)"
OUT="$HERE/figure5_data.csv"
cd "$ENGINE"

gcc -Ofast -Wno-unused-result -march=armv8-a+simd -fopenmp -c bf16_gpt2_update_cpu.c -o bf16_gpt2_update_cpu.o || exit 1
/usr/local/cuda-12.6/bin/nvcc -O3 -t=0 --use_fast_math -std=c++17 -DENABLE_BF16 -c train_gpt2.cu -o train_gpt2.o -lcublas -lcublasLt -lnvidia-ml || exit 1
/usr/local/cuda-12.6/bin/nvcc -o train_gpt2cu train_gpt2.o bf16_gpt2_update_cpu.o -L/usr/local/cuda/lib64 -L/usr/lib/aarch64-linux-gnu -lcublas -lcublasLt -lnvidia-ml -lm -lgomp -lcudart || exit 1

declare -A MB=( [small]=gpt2_124M_bf16.bin [medium]=gpt2_355M_bf16.bin [large]=gpt2_774M_bf16.bin )
declare -A CFG=( [0]=GPU-only [3]=LP [2]=LP+PP [1]=LP+PP+GB )

echo "model,exp_type,config,FWD,BWD,gradnorm,Pupdate,Train_step,VRAM,cal_mem" > "$OUT"
for m in small medium large; do
    for ex in 0 3 2 1; do
        log=$(mktemp)
        # Clear cache between experiment conditions (real-experiment protocol)
        sudo sh -c "sync; echo 3 > /proc/sys/vm/drop_caches"
        ./train_gpt2cu -b 1 -t 512 -x 20 -ex $ex -e "${MB[$m]}" > "$log" 2>&1
        g(){ grep "^$1:" "$log" | tail -1 | sed -E 's/.*:([0-9.]+):.*/\1/'; }
        echo "$m,$ex,${CFG[$ex]},$(g 'FWD Time'),$(g 'BWD Time'),$(g 'gradnorm Time'),$(g 'Param_update Time'),$(g 'Train_step Time'),$(g VRAM),$(g cal_mem)" >> "$OUT"
        rm -f "$log"
    done
done
echo "Data -> $OUT"

# --- plot ---
cd "$HERE"
MPLBACKEND=Agg python3 plot_figure5.py
echo "Figure -> $HERE/figure5.png"
