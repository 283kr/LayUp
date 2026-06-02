#!/bin/bash
# =============================================================================
# Figure 7: Training-loss comparison Baseline vs LayUp, GPT-2 S/M/L.
#   Baseline = ex0 (global grad clip); LayUp = ex1 (CWGNC per-layer clip).
#   LR=0.0006, warmup=700, cosine decay to 0 (-q 0.0), B=1, T=512.
#   Dataset: tinyshakespeare.
#
# STEPS controls training length (default = full paper run, ~30 epochs of
# tinyshakespeare). For a quick check:  STEPS=2000 bash run_figure7.sh
#
# Output: figure7_data.csv (dataset,model_size,method,step,loss,loss_smoothed)
#         figure7.png        (one sh = data + graph)
# WARNING: the default full run trains 6 models to convergence -> many hours.
# =============================================================================
set -u
HERE="$(cd "$(dirname "$0")" && pwd)"
ENGINE="$(cd "$HERE/../llm.c" && pwd)"
STEPS="${STEPS:-17880}"          # ~30 epochs tinyshakespeare; override for quick runs
LR=0.0006; WARMUP=700; QFINAL=0.0; B=1; T=512
OUT="$HERE/figure7_data.csv"
LOGDIR="$HERE/logs"; mkdir -p "$LOGDIR"
cd "$ENGINE"

# --- build ---
gcc -Ofast -Wno-unused-result -march=armv8-a+simd -fopenmp -c bf16_gpt2_update_cpu.c -o bf16_gpt2_update_cpu.o || exit 1
/usr/local/cuda-12.6/bin/nvcc -O3 -t=0 --use_fast_math -std=c++17 -DENABLE_BF16 -c train_gpt2.cu -o train_gpt2.o -lcublas -lcublasLt -lnvidia-ml || exit 1
/usr/local/cuda-12.6/bin/nvcc -o train_gpt2cu train_gpt2.o bf16_gpt2_update_cpu.o -L/usr/local/cuda/lib64 -L/usr/lib/aarch64-linux-gnu -lcublas -lcublasLt -lnvidia-ml -lm -lgomp -lcudart || exit 1

declare -A MB=( [124M]="" [355M]="-e gpt2_355M_bf16.bin" [774M]="-e gpt2_774M_bf16.bin" )

run_one() {  # model ex steps
    local model=$1 ex=$2 steps=$3
    local method=$([ "$ex" = 0 ] && echo baseline || echo LayUp)
    local log="$LOGDIR/tinyshakespeare_${model}_${method}.log"
    echo ">>> train: tinyshakespeare $model $method ($steps steps)"
    # Clear cache between experiment conditions (real-experiment protocol)
    sudo sh -c "sync; echo 3 > /proc/sys/vm/drop_caches"
    ./train_gpt2cu -b $B -t $T -x $steps -ex $ex -r 0 -l $LR -q $QFINAL -u $WARMUP ${MB[$model]} > "$log" 2>&1
    echo "tinyshakespeare|$model|$method|$log" >> "$MANIFEST"
}

MANIFEST="$LOGDIR/manifest.txt"; : > "$MANIFEST"
for model in 124M 355M 774M; do
    run_one $model 0 $STEPS
    run_one $model 1 $STEPS
done

# --- parse logs -> figure7_data.csv ---
python3 - "$MANIFEST" "$OUT" <<'PY'
import sys, re, csv
manifest, out = sys.argv[1], sys.argv[2]
rows = []
for line in open(manifest):
    line = line.strip()
    if not line or "|" not in line: continue
    ds, model, method, log = line.split("|")
    losses = []
    for L in open(log, errors="ignore"):
        m = re.match(r'step\s+(\d+)/\d+\s*\|\s*loss\s+([\d.]+)', L)
        if m: losses.append((int(m.group(1)), float(m.group(2))))
    win, buf, sm = 100, [], []
    for _, l in losses:
        buf.append(l); buf = buf[-win:]; sm.append(sum(buf)/len(buf))
    for (step, loss), s in zip(losses, sm):
        rows.append([ds, model, method, step, loss, s])
with open(out, "w", newline="") as f:
    w = csv.writer(f); w.writerow(["dataset","model_size","method","step","loss","loss_smoothed"]); w.writerows(rows)
print("wrote", out, len(rows), "rows")
PY
echo "Data -> $OUT"

# --- plot ---
cd "$HERE"
MPLBACKEND=Agg python3 plot_figure7.py
echo "Figure -> $HERE/figure7.png"
