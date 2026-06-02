# LayUp

Layer-wise Parallelization for Energy-Efficient Edge LLM Training, built on a
modified fork of [llm.c](https://github.com/karpathy/llm.c) (base commit
[`7ecd890`](https://github.com/karpathy/llm.c/commit/7ecd8906afe6ed7a2b2cdb731c042f26d525b820)).

## Experiment Environment

The experiments are run on the following edge platform:

| Component | Specification |
|-----------|---------------|
| Platform  | NVIDIA Jetson Orin NX |
| CPU       | 8-core Arm Cortex-A78AE |
| GPU       | 1024-core NVIDIA Ampere |
| Memory    | 16 GB LPDDR5 (unified), 102.4 GB/s |
| Power mode | 25W (`nvpmodel` ID 3) |
| Software  | JetPack 6.1, CUDA 12.6 |
| Models    | GPT-2 124M / 355M / 774M (BF16) |

Set the power mode before running (required to match the energy/latency results):

```bash
sudo nvpmodel -m 3   # 25W
sudo jetson_clocks    # (optional) lock clocks to max for the selected mode
```

## Installation

On Jetson, CUDA comes pre-installed with JetPack (CUDA 12.6 here) and `nvcc` is
already on `PATH` — no separate CUDA install or `PATH` setup is needed. Verify:

```bash
nvcc --version          # expect: Cuda compilation tools, release 12.6

# Python deps for plotting
pip install pandas matplotlib numpy
```

## Downloading Model Weights & Dataset

```bash
cd llm.c
chmod u+x ./dev/download_starter_pack.sh
./dev/download_starter_pack.sh   # GPT-2 124M (bf16), tokenizer, tinyshakespeare
```

Figures 5/6/7 also use GPT-2 **Medium (355M)** and **Large (774M)**, which the
starter pack does **not** include. Generate their BF16 weights from the
HuggingFace checkpoints (requires `pip install torch transformers`):

```bash
python train_gpt2.py --model gpt2-medium   # -> gpt2_355M_bf16.bin
python train_gpt2.py --model gpt2-large    # -> gpt2_774M_bf16.bin
cd ..
```

> The `.bin` files are written into `llm.c/` (the figure scripts load them from
> there). Figure 3 needs only the 124M weights.

## Build

```bash
cd llm.c
gcc -Ofast -Wno-unused-result -march=armv8-a+simd -fopenmp -c bf16_gpt2_update_cpu.c -o bf16_gpt2_update_cpu.o
/usr/local/cuda-12.6/bin/nvcc -O3 -t=0 --use_fast_math -std=c++17 -DENABLE_BF16 -c train_gpt2.cu -o train_gpt2.o -lcublas -lcublasLt -lnvidia-ml
/usr/local/cuda-12.6/bin/nvcc -o train_gpt2cu train_gpt2.o bf16_gpt2_update_cpu.o -L/usr/local/cuda/lib64 -L/usr/lib/aarch64-linux-gnu -lcublas -lcublasLt -lnvidia-ml -lm -lgomp -lcudart
cd ..
```

## Running Experiments

Engine options: `-b` batch, `-t` seq length, `-x` steps, `-e` model (.bin),
`-ex` strategy, `-pe` tensor memory placement, `-gc` gradient clip.

`-ex`: `0` baseline (GPU-only), `1` LayUp (LP+PP+GB), `2` LayUp (LP+PP),
`3` LayUp (LP), `5` offloading.

```bash
cd llm.c
# baseline vs LayUp (GPT-2 124M, B=1, T=512)
./train_gpt2cu -b 1 -t 512 -x 200 -ex 0          # baseline
./train_gpt2cu -b 1 -t 512 -x 200 -ex 1          # LayUp (LP+PP+GB)
./train_gpt2cu -b 1 -t 512 -x 200 -ex 5 -gc 0.05 # offloading
# larger models
./train_gpt2cu -b 1 -t 512 -x 200 -ex 1 -e gpt2_355M_bf16.bin
./train_gpt2cu -b 1 -t 512 -x 200 -ex 1 -e gpt2_774M_bf16.bin
```

### Reproducing the paper figures

Each script runs end-to-end: **build → measure/train → `figureX_data.csv` → `figureX.png`**.

```bash
cd Figure3 && bash run_figure3.sh   # latency breakdown by memory allocation (Fig. 3)
cd ../Figure5 && bash run_figure5.sh # per-step latency & memory by LayUp config (Fig. 5)
cd ../Figure6 && bash run_figure6.sh # energy + latency sweep, B x T x method (Fig. 6)
cd ../Figure7 && bash run_figure7.sh # training-loss convergence (Fig. 7)
```

Notes:
- Fig. 6 measures energy via the Jetson INA3221 power rail; the full sweep is long.
  Subset for a quick test: `FIG6_B="1" FIG6_M="small medium" FIG6_T="64 128 256" bash run_figure6.sh`.
- Fig. 7 full training is long; quick test: `STEPS=2000 bash run_figure7.sh`.
- Out-of-memory (OOM) configurations are skipped automatically.

## Citation

```bibtex
@inproceedings{lee2026layup,
  author    = {Lee, Bang-San and Gong, Young-Ho},
  title     = {LayUp: Layer-wise Parallelization for Energy-Efficient Edge LLM
               Training Exploiting Unified Memory Characteristics},
  booktitle = {Proceedings of the ACM/IEEE International Symposium on Low Power
               Electronics and Design (ISLPED '26)},
  year      = {2026},
  publisher = {ACM},
  address   = {New York, NY, USA},
  doi       = {10.1145/3816440.3818526},
  note      = {To appear}
}
```

## License

The source code is licensed under the **MIT License** (see [`LICENSE`](LICENSE)),
inherited from the original [llm.c](https://github.com/karpathy/llm.c) by Andrej
Karpathy. The MIT license applies to the source code only; the accompanying paper
is © 2026 the authors, with publication rights licensed to ACM.
