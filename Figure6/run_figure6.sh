#!/bin/bash
# =============================================================================
# Figure 6: Energy (measured) + per-step latency for GPT-2 S/M/L,
#   B in {1,4,16}, T in {64,128,256,512,1024}, methods Baseline/Offloading/LayUp.
#   exp_type: 0=Baseline, 5=Offloading, 1=LayUp.
#   Energy is MEASURED by sampling the Jetson INA3221 VDD_IN rail during each run;
#   latency (Train_step) is taken from the same run. One sh = data + graph.
#
# Output: figure6_data.csv  (batch,model,method,seq_len,energy_J,avg_power_W,latency_ms)
#         figure6.png
# NOTE: full sweep is long (~hours); OOM configs are skipped automatically.
# =============================================================================
set -u
HERE="$(cd "$(dirname "$0")" && pwd)"
ENGINE="$(cd "$HERE/../llm.c" && pwd)"
HWMON="/sys/bus/i2c/drivers/ina3221/1-0040/hwmon/hwmon1"   # VDD_IN = channel 1
INTERVAL_S=0.1
STEPS=200
OUT="$HERE/figure6_data.csv"
cd "$ENGINE"

# --- build ---
gcc -Ofast -Wno-unused-result -march=armv8-a+simd -fopenmp -c bf16_gpt2_update_cpu.c -o bf16_gpt2_update_cpu.o || exit 1
/usr/local/cuda-12.6/bin/nvcc -O3 -t=0 --use_fast_math -std=c++17 -DENABLE_BF16 -c train_gpt2.cu -o train_gpt2.o -lcublas -lcublasLt -lnvidia-ml || exit 1
/usr/local/cuda-12.6/bin/nvcc -o train_gpt2cu train_gpt2.o bf16_gpt2_update_cpu.o -L/usr/local/cuda/lib64 -L/usr/lib/aarch64-linux-gnu -lcublas -lcublasLt -lnvidia-ml -lm -lgomp -lcudart || exit 1

declare -A MB=( [small]="" [medium]="-e gpt2_355M_bf16.bin" [large]="-e gpt2_774M_bf16.bin" )
declare -A EX=( [Baseline]=0 [Offloading]=5 [LayUp]=1 )

monitor() {  # $1=power csv ; samples VDD_IN power (mW) until killed
    : > "$1"
    while true; do
        v=$(cat "$HWMON/in1_input" 2>/dev/null || echo 0)
        c=$(cat "$HWMON/curr1_input" 2>/dev/null || echo 0)
        echo "$(date +%s%3N),$(( v * c / 1000 ))" >> "$1"
        sleep "$INTERVAL_S"
    done
}

# sweep can be subset for a quick test, e.g.:
#   FIG6_B="1" FIG6_M="small medium" FIG6_T="64 128 256" bash run_figure6.sh
B_LIST="${FIG6_B:-1 4 16}"
M_LIST="${FIG6_M:-small medium large}"
T_LIST="${FIG6_T:-64 128 256 512 1024}"

echo "batch,model,method,seq_len,energy_J,avg_power_W,latency_ms" > "$OUT"
for B in $B_LIST; do
  for m in $M_LIST; do
    for T in $T_LIST; do
      for method in Baseline Offloading LayUp; do
        pcsv=$(mktemp); olog=$(mktemp)
        # Clear cache between experiment conditions (real-experiment protocol)
        sudo sh -c "sync; echo 3 > /proc/sys/vm/drop_caches"
        monitor "$pcsv" & MON=$!; sleep 0.3
        ./train_gpt2cu -b $B -t $T -ex ${EX[$method]} -x $STEPS -v 0 -s 0 ${MB[$m]} > "$olog" 2>&1
        rc=$?; kill $MON 2>/dev/null; wait $MON 2>/dev/null
        if [ $rc -ne 0 ]; then
          echo "skip $m $method B$B T$T (rc=$rc, OOM)"; rm -f "$pcsv" "$olog"; continue
        fi
        lat=$(grep "^Train_step Time:" "$olog" | tail -1 | sed -E 's/.*:([0-9.]+):.*/\1/')
        read e p <<< "$(awk -F, 'NF==2{n++; sp+=$2/1000.0; if(n==1)t0=$1; t1=$1}
                        END{if(n<2){print "0 0"; exit} d=(t1-t0)/1000.0; ap=sp/n; printf "%.4f %.4f", ap*d, ap}' "$pcsv")"
        echo "$B,$m,$method,$T,$e,$p,$lat" >> "$OUT"
        echo "ok $m $method B$B T$T : ${e}J ${lat}ms"
        rm -f "$pcsv" "$olog"
      done
    done
  done
done
echo "Data -> $OUT"

# --- plot ---
cd "$HERE"
MPLBACKEND=Agg python3 plot_figure6.py
echo "Figure -> $HERE/figure6.png"
