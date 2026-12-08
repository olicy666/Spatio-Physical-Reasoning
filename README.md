# PhysBelief: Epistemic Visual Gating and One Bidirectional 3D Contact World Model for Physically Ambiguous Manipulation

[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776ab?logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.2%2B-ee4c2c?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![MuJoCo](https://img.shields.io/badge/MuJoCo-3.2%2B%20%2F%204.x-0f766e)](https://mujoco.org/)
[![HuggingFace Dataset](https://img.shields.io/badge/HuggingFace-Dataset%20%26%20Checkpoints-ffd21e?logo=huggingface&logoColor=000)](https://huggingface.co/datasets/ShowRison/Spatio-Physical-Reasoning)
[![License: MIT](https://img.shields.io/badge/License-MIT-1e3a5f.svg)](LICENSE)

> Official implementation, simulation environments, benchmarks, and verified JSON logs for **PhysBelief** (*Spatio-Physical Reasoning for Physically Ambiguous Manipulation*).

<p align="center">
  <a href="https://huggingface.co/datasets/ShowRison/Spatio-Physical-Reasoning"><strong>🤗 Dataset &amp; Checkpoints (HuggingFace)</strong></a>
  &nbsp;·&nbsp;
  <a href="#key-verified-paper-results"><strong>Paper Benchmarks</strong></a>
  &nbsp;·&nbsp;
  <a href="#quick-start"><strong>Quick Start</strong></a>
  &nbsp;·&nbsp;
  <a href="#google-colab-notebooks-notebooks"><strong>Colab Notebooks</strong></a>
</p>

<p align="center">
  <img src="assets/physbelief_teaser.png" alt="PhysBelief Overview Teaser" width="100%">
</p>

---

## Overview

Everyday robotic manipulation confronts partial observability whenever surface appearance conceals internal mass, center of mass, sliding friction, wall fragility, or mechanical interlocks. Scaling passive vision-language models (VLMs) from `2B` to `8B` improves visual semantics (`92.7% → 95.8%`) yet leaves active probing at `0%` and identical-twin accuracy pinned to the `50%` Fano bound, whereas unconditional probing (*Always-Probe*) spills adjacent open liquids (`17.1%`), wastes `4–5×` redundant probes across repeated grasps, and stalls on concealed latches.

**PhysBelief** resolves both failure modes on a torque-controlled 7-DoF Franka Emika Panda arm with four tightly integrated components:

1. **Zero-RGB Bidirectional 3D Contact World Model (`1.98M`)** (`src/paper_scale/world_model_v2.py`, `src/phys_layer/bidirectional_layer.py`):
   - Operates strictly on 512-point camera-backprojected depth clouds (zero RGB channels) and unified 500 Hz task-space wrist wrenches (`s_ee = r_lev q`, `F_ee = τ / r_lev`).
   - Couples forward trajectory / expected-onset-force prediction (`f_fwd`), calibrated failure-risk & probe Value-of-Information (`f_risk`), and heteroscedastic $\beta$-NLL inverse belief updating (`f_inv`) in one backbone.
2. **Training-Free Counterfactual Identifiability Gate (`CIG`) & VoI Probe Arbitration** (`src/phys_layer/counterfactual_gate.py`, `scripts/run_cig_epistemic_eval.py`):
   - Queries any frozen VLM (`Qwen3-VL-4B/8B`, `Qwen2.5-VL-7B`) with an object-agnostic counterfactual invariance test (`0` weight edits, `ΔSem = 0.0 pp`, `97.1%–98.9%` identifiability F1), paired with world-model VoI gating (`VoI > 0.06`) to suppress redundant clear-vessel and hazardous probes.
3. **Compliant-Onset Physical Memory (`PhysMem`) & Tactile-Verified `Wakeup-LoRA` Recovery** (`src/phys_layer/compliant_controller.py`, `scripts/run_ood_10x_benchmark.py`):
   - Caches inverse world-model posteriors across rounds while monitoring 500 Hz vertical onset wrenches under a `7.3 N` compliant grip cap to detect and recover from silent mid-episode mass flips in flight.
   - When an articulated pull stalls (`>5.8 N`), tactile-verified Top-2 recovery pairs a non-destructive `0.68` verification pull (`<0.72` snap limit) with lightweight `Wakeup-LoRA` stop diagnosis (`0/800` latch snaps) and 500 Hz PD home-pose transit between multi-step stations.
4. **16-Anchor Multi-Domain Sim-to-Real Adaptation** (`src/calibration/`, `scripts/run_franka_s4_sim2real.py`):
   - Freezes the `1.67M` zero-RGB 3D encoder and adapts only the `309k` physical heads via median bias refill, `2.6`-MAD outlier rejection, and nominal risk replay across shifted robot dynamics.

---

## Key Verified Paper Results

All numbers reported in the paper are persisted verbatim in [`results/franka_7dof/`](results/franka_7dof/) and reproducible via `scripts/`.

### 1. Multi-Scale VLM Scaling Diagnosis & Zero-Training `CIG` Calibration

| Setting / Backbone | Scope | Verified Headline Metrics | Source JSON |
|---|---|---|---|
| **Passive VLM Scaling** (`Qwen3-VL-2B/4B/8B`, `Qwen2.5-VL-3B/7B`) | `360` clean 3-tier studio scenes (`T1 Congruent`, `T2 Counter-Intuitive`, `T3 Identical Twins`) | Semantics `92.7% → 95.8%`, `T1` `50.8% → 85.0%`, yet `T2` drops `45.8% → 18.3% → 33.3%`, `T3 = 50.0%` (Fano bound), **Active Probes = `0.0%`**, ECE `0.389–0.481` | [`vlm_scaling_diagnosis_360.json`](results/franka_7dof/vlm_scaling_diagnosis_360.json) |
| **+ `CIG` (0-Train)** (`Qwen3-4B`, `Qwen3-8B`, `Qwen2.5-7B`) | Same `360` scenes + `120` non-cup articulated mechanisms (zero weight edits, `ΔSem = 0.0 pp`) | Identifiability F1 **`98.9%` / `97.1%` / `98.6%`**, `T2/T3` ECE **`0.052`** (`−87%` to `−89%`), `σ_op/σ_vis = 2.64×–3.71×`, **`100%`** T1-Clear / T2–T3 interactive / non-cup hidden-resistance recall | [`cig_epistemic_eval_3vlm.json`](results/franka_7dof/cig_epistemic_eval_3vlm.json) |

### 2. 10× Multi-Horizon Closed-Loop 7-DoF Franka OOD Suite (`6,700` Steps/Method · 5 Seeds)

100% live 500 Hz MuJoCo 4.1.0 torque-controlled OSC with frictional two-finger parallel grasping (zero weld constraints), real EGL depth-camera backprojection, and zero simulator-oracle shortcuts ([`ood_suite_10x_5seed.json`](results/franka_7dof/ood_suite_10x_5seed.json)):

| Benchmark | Horizon / Scale | Open-Loop VLM | Always-Probe + Bi-WM | **PhysBelief (Ours)** | Key Gain |
|---|---|---|---|---|---|
| **OOD-1 Unseen Rigid** | Short (`1,200` trials) | `50.0%` (`0.00` prb) | `99.2%` (`1.00` prb, `13.0s`) | **`98.5 ± 1.1%`** (`0.63` prb, `10.2s`) | **`−42%`** clear-vessel probes (`0.46 → 0.27`) |
| **OOD-2 Hazard Probe** | Short (`800` trials) | `50.0%` (`50.0%` spill) | `82.4%` (`17.1%` spill, `13.0s`) | **`90.4 ± 2.1%`** (**`9.6%`** spill, **`9.5s`**) | **`+8.0 pp`** success, **`−44%`** spills, **`−27%`** time |
| **OOD-3 Articulated** | Short (`800` trials) | `38.8%` (`184` snaps) | `19.1%` (`647` stalls, w/o VLM) | **`92.8 ± 1.1%`** (**`0/800`** snaps) | Eliminates all latch snaps via `Wakeup-LoRA` |
| **OOD-4A 5-Round** | Long (`1,500` grasps) | `50.0%` (`27.5s`) | `99.7%` (`5.00` prb, `65.0s`) | **`97.7 ± 1.9%`** (**`0.75`** prb, **`33.1s`**) | **`−85%`** probes, **`−49.1%`** robot time |
| **OOD-4B 3-Step Chain** | Long (`1,200` steps) | `0.0%` (`43.0%` irrev.) | `11.2%` (`9.0%` irrev.) | **`76.2 ± 2.0%`** (**`7.5%`** irrev.) | **`6.8×`** vs. Always-Probe, `−80.7%` Step 2+3 fails |
| **OOD-5 R3 Mass Flip** | Long (`1,200` grasps) | — | `99.3/99.7%` (`4.00` prb, `52.0s`) | **`99.3/99.0%`** (`1.52` prb, **`31.0s`**) | vs. `0.7%` Static / `57.0%` Post-Fail (`−40.4%` time) |

### 3. Bidirectional 3D World Model, RGB Decoupling, & 16-Anchor Sim-to-Real

| Study | Scope | Verified Headline Metrics | Source JSON |
|---|---|---|---|
| **3D World Model Generalization** | **20,880 rollouts** across 12 families (8 seen / 4 unseen OOD + 480 EGL depth scans), `1.98M` zero-RGB | Unseen OOD: **Lift MAE = `0.020 kg` (`R² = 0.995`)**, **Fwd `R² = 0.848`**, **Risk AUC = `0.948`**; EGL Depth: **Mass `R² = 0.992`**, **Damp `R² = 0.901`** | [`s1_franka_metrics.json`](results/franka_7dof/s1_franka_metrics.json) |
| **Counterfactual Finish-Swap Decoupling** | `5` seeds × `40` = **`200` paired live Franka scenes/method** (`600` rollouts, identical clean-wrench training) | **Zero-RGB (Ours): `91.5 ± 6.4%` Succ. / `1.0%` Irrev.** vs. Entangled RGB+Force (`2.0%` / `26.5%`) and Entangled + Color DR (`70.5%` / `13.5%`) | [`s5_decoupling_metrics.json`](results/franka_7dof/s5_decoupling_metrics.json) |
| **16-Anchor Sim-to-Real Adaptation** | `3` shifted 7-DoF Franka domains (`D1 Soft`, `D2 Stiff`, `D3 Severe OOD`) × `{0,2,4,8,16,32}` anchors × `3` seeds | Mean Mass MAE **`0.163 → 0.053 kg` (`−67.7%`)** at `16` anchors (`0.047 kg` at `32`), Lift Success **`32.1% → 96.0%`** (`98.2%` at `32`), Risk AUC **`0.945`** | [`s4_franka_sim2real_metrics.json`](results/franka_7dof/s4_franka_sim2real_metrics.json) |

*(Earlier exploratory memory stress suites `H2` / `v2` / `v3` and Colab PoC tracks `Phase 0–4` / `Stage S1–S4` are also archived under [`results/`](results/) and [`notebooks/`](notebooks/).)*

---

## Repository Structure

```text
Spatio-Physical-Reasoning/
├── assets/
│   ├── physbelief_teaser.png                # Paper Figure 1 Teaser overview
│   ├── teaser_franka_showcase.png           # 7-DoF Franka MuJoCo scene gallery
│   ├── benchmark_overview.png               # Extended benchmark overview
│   └── eval_scenes/                         # Counterfactual evaluation scenes
├── src/
│   ├── phys_layer/                          # Core PhysBelief control stack:
│   │   ├── counterfactual_gate.py           #   - Training-free Counterfactual Identifiability Gate (CIG)
│   │   ├── bidirectional_layer.py           #   - Bidirectional 3D World Model wrapper, VoI gate & PhysMem
│   │   └── compliant_controller.py          #   - 7.3 N compliant-onset lift, safe articulated recovery & PD home
│   ├── franka/                              # 7-DoF Franka Panda 500 Hz OSC + parallel-gripper MuJoCo env
│   ├── paper_scale/                         # 12-family 3D objects, 1.98M EdgeConv+Set-Transformer WM, Wakeup-LoRA data
│   ├── belief/                              # General spatial-physical memory & Sinkhorn/exact association engine
│   ├── calibration/                         # Anchor-guided Sim-to-Real calibration, MAD gate & BayesSim refill
│   ├── sim/ · vlm/ · benchmark/ · real/     # Auxiliary MuJoCo envs, QLoRA utils, stress suites & real-robot hooks
├── scripts/
│   ├── download_franka_assets.sh            # Sparse-clones official MuJoCo Menagerie franka_emika_panda
│   ├── run_vlm_scaling_diagnosis.py         # 360-scene 5-VLM three-tier scaling diagnosis (Table 2, Fig. 3a)
│   ├── run_cig_epistemic_eval.py            # 3-VLM zero-training CIG calibration + 120 articulated test (Table 2, Fig. 3b)
│   ├── run_ood_10x_benchmark.py             # 10x 5-seed 6,700-step closed-loop OOD suite (Table 3, Fig. 4)
│   ├── run_franka_s1_world_model.py         # 20,880-rollout zero-RGB 3D world model training & OOD eval (Table 5, Fig. 5)
│   ├── run_franka_s2_qwen3vl_lora.py        # Counterfactual Wakeup-LoRA adapter training on Qwen3-VL-4B
│   ├── run_franka_s4_sim2real.py            # 3-domain 16-anchor Sim-to-Real scaling (Table 6, Fig. 6)
│   ├── run_franka_s5_decoupling_ablation.py # Counterfactual finish-swap RGB decoupling ablation (Table 4, Table A.5)
│   ├── build_paper_figures.py               # Reproduces all publication vector PDF plots (Figs. 3–6, A.1)
│   └── record_*.py                          # MuJoCo qualitative comparison video renderers
├── results/franka_7dof/                     # Verbatim verified JSON metrics backing every paper table & plot
├── tests/                                   # Unit tests (`unittest`) for CIG, PhysMem, XML builders & JSON integrity
├── notebooks/                               # Executable Google Colab notebooks (01–09)
├── requirements.txt
├── pyproject.toml
└── LICENSE
```

---

## Quick Start

### 1. Environment Installation

```bash
git clone https://github.com/olicy666/Spatio-Physical-Reasoning.git
cd Spatio-Physical-Reasoning

python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# Optional: install VLM inference & LoRA dependencies (Qwen2.5-VL / Qwen3-VL)
pip install -e ".[vlm,video]"
```

### 2. Download Datasets & Pretrained Checkpoints (HuggingFace)

All 20,880 7-DoF Franka physical rollouts (`rollouts_s1/`), 1,300 counterfactual RGB calibration scenes (`vlm_calibration_s2/`), pretrained zero-RGB world-model & `Wakeup-LoRA` (`Qwen3-VL-4B`) checkpoints (`checkpoints/`), and demo rollout videos (`videos/`) are hosted on HuggingFace at [`ShowRison/Spatio-Physical-Reasoning`](https://huggingface.co/datasets/ShowRison/Spatio-Physical-Reasoning):

```bash
pip install -q huggingface_hub
huggingface-cli download ShowRison/Spatio-Physical-Reasoning \
  --repo-type dataset \
  --include "rollouts_s1/*" "vlm_calibration_s2/*" "checkpoints/*" \
  --local-dir ./hf_bundle

mkdir -p data checkpoints
cp hf_bundle/rollouts_s1/*.npz data/
cp -r hf_bundle/vlm_calibration_s2 data/s2_franka_rgb_phys
cp -r hf_bundle/checkpoints/* checkpoints/
```

### 3. Fetch Official 7-DoF Franka Panda Assets (MuJoCo Menagerie)

```bash
bash scripts/download_franka_assets.sh
```

### 4. Run Unit Tests & Regenerate Paper Vector Figures (CPU)

```bash
# Run all 82 unit tests (CIG epistemic gate, PhysMem, XML scene builders, JSON integrity)
PYTHONPATH=. python -m unittest discover -s tests -v

# Regenerate all empirical publication vector PDF plots from verified JSONs into ./figures_out/
PYTHONPATH=. python scripts/build_paper_figures.py
```

### 5. Reproduce the Full PhysBelief 7-DoF Franka GPU Suite

All scripts default to paths relative to the repository root (override via `SPR_WORK_DIR=/path/to/workdir` and optional local model paths `QWEN3_4B_LOCAL_DIR`, `QWEN3_8B_LOCAL_DIR`, `QWEN25_7B_LOCAL_DIR`):

```bash
export MUJOCO_GL=egl
export PYTHONPATH=.

# 1. Zero-RGB Bidirectional 3D Contact World Model (20,880 rollouts, 12 families)
python scripts/run_franka_s1_world_model.py

# 2. Multi-scale Passive VLM Scaling Diagnosis (N=360, 5 frozen VLMs)
python scripts/run_vlm_scaling_diagnosis.py

# 3. Training-Free Counterfactual Identifiability Gate (CIG) across 3 Frozen VLMs + 120 Articulated
python scripts/run_cig_epistemic_eval.py

# 4. Counterfactual Wakeup-LoRA Adapter Training (Qwen3-VL-4B bf16, r=32)
python scripts/run_franka_s2_qwen3vl_lora.py

# 5. 10x Multi-Horizon Closed-Loop OOD Benchmark Suite (6,700 live steps/method, 5 seeds; use --scale 1 for fast pilot)
python scripts/run_ood_10x_benchmark.py --scale 10

# 6. Counterfactual Finish-Swap RGB-Contact Decoupling Ablation (600 live Franka rollouts)
python scripts/run_franka_s5_decoupling_ablation.py

# 7. Multi-Domain 16-Anchor Sim-to-Real Adaptation (3 shifted Franka domains)
python scripts/run_franka_s4_sim2real.py
```

---

## Google Colab Notebooks (`notebooks/`)

Self-contained exploratory notebooks covering Phases 0–4 and 12-family paper-scale stages:

| Notebook | Stage | Recommended Runtime | Launch |
|---|---|---|---|
| `01_phase0_identifiability.ipynb` | Counterfactual Identifiability & Gate 0 Probes | T4 / CPU | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/olicy666/Spatio-Physical-Reasoning/blob/main/notebooks/01_phase0_identifiability.ipynb) |
| `02_phase1_world_model.ipynb` | Appearance-Agnostic 3-Head World Model & Risk Gate | T4 GPU | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/olicy666/Spatio-Physical-Reasoning/blob/main/notebooks/02_phase1_world_model.ipynb) |
| `03_phase2_vlm_and_case.ipynb` | Qwen2.5-VL-7B QLoRA Calibration, Belief Bus & Kitchen Loop | L4 / A100 | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/olicy666/Spatio-Physical-Reasoning/blob/main/notebooks/03_phase2_vlm_and_case.ipynb) |
| `04_phase3_benchmark.ipynb` | Four-Quadrant Benchmark, Ablations & Color-Swap Stress | T4 / L4 | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/olicy666/Spatio-Physical-Reasoning/blob/main/notebooks/04_phase3_benchmark.ipynb) |
| `05_phase4_sim2real.ipynb` | Anchor-Guided Sim-to-Real Calibration & Rollback Guard | T4 / L4 | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/olicy666/Spatio-Physical-Reasoning/blob/main/notebooks/05_phase4_sim2real.ipynb) |
| `06_s1_paper_world_model.ipynb` | 12-Family Zero-RGB World Model (31,080 Rollouts) | T4 / A100 | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/olicy666/Spatio-Physical-Reasoning/blob/main/notebooks/06_s1_paper_world_model.ipynb) |
| `07_s2_paper_vlm_qlora.ipynb` | Qwen2.5-VL-7B 4-bit QLoRA (1,300 OOD Scenes) | T4 / L4 | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/olicy666/Spatio-Physical-Reasoning/blob/main/notebooks/07_s2_paper_vlm_qlora.ipynb) |
| `08_s3_paper_benchmark.ipynb` | 2,000-Task Unseen-OOD Closed-Loop Suite | GPU / CPU | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/olicy666/Spatio-Physical-Reasoning/blob/main/notebooks/08_s3_paper_benchmark.ipynb) |
| `09_s4_paper_sim2real.ipynb` | 3-Domain Sim-to-Real Anchor Scaling | GPU / CPU | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/olicy666/Spatio-Physical-Reasoning/blob/main/notebooks/09_s4_paper_sim2real.ipynb) |

---

## Acknowledgments & License

- Built on [MuJoCo](https://mujoco.org/), [MuJoCo Menagerie](https://github.com/google-deepmind/mujoco_menagerie) (`franka_emika_panda`, Apache-2.0), [PyTorch](https://pytorch.org/), and the [Qwen-VL](https://github.com/QwenLM/Qwen2.5-VL) model family.
- Released under the [MIT License](LICENSE).
