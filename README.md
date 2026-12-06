# Spatio-Physical Reasoning for Open-World Embodied Manipulation

[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776ab?logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.2%2B-ee4c2c?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![MuJoCo](https://img.shields.io/badge/MuJoCo-3.2%2B%20%2F%204.x-0f766e)](https://mujoco.org/)
[![HuggingFace Dataset](https://img.shields.io/badge/HuggingFace-Dataset%20%26%20Checkpoints-ffd21e?logo=huggingface&logoColor=000)](https://huggingface.co/datasets/ShowRison/Spatio-Physical-Reasoning)
[![License: MIT](https://img.shields.io/badge/License-MIT-1e3a5f.svg)](LICENSE)

> **From Passive Observation to Active Physical Interaction**: An end-to-end simulation, modeling, and benchmarking codebase for open-world embodied manipulation under visually ambiguous, cross-appearance, and non-stationary hidden physics.

<p align="center">
  <a href="https://huggingface.co/datasets/ShowRison/Spatio-Physical-Reasoning"><strong>🤗 Dataset &amp; Checkpoints (HuggingFace)</strong></a>
  &nbsp;·&nbsp;
  <a href="#key-verified-results"><strong>Benchmarks</strong></a>
  &nbsp;·&nbsp;
  <a href="#quick-start"><strong>Quick Start</strong></a>
  &nbsp;·&nbsp;
  <a href="#google-colab-notebooks-notebooks"><strong>Colab Notebooks</strong></a>
</p>

<p align="center">
  <img src="assets/teaser_franka_showcase.png" alt="7-DoF Franka Emika Panda MuJoCo Showcase" width="100%">
</p>

---

## Overview

Visually identical or appearance-swapped objects can hide radically different physical properties—such as mass, center of mass, surface friction, wall fragility, hidden child-safety latches, or viscous joint damping. Passive visual policies systematically fail in these regimes, while always-probing strategies waste interaction budget on transparent or previously measured objects.

This repository provides a complete, reproducible implementation spanning four tightly coupled research pillars:

1. **Zero-RGB Cross-Appearance 3D Physical World Model** (`src/world_model/`, `src/paper_scale/`):
   - Takes only local 3D point clouds (zero RGB channels) and parameterized manipulation actions to jointly predict forward motion responses, heteroscedastic physical posteriors, and irreversible failure risk (`1.98M` Multi-Scale EdgeConv + Set-Transformer architecture).
   - Decouples physical dynamics from surface appearance so counterfactual paint/material swaps cause zero inference degradation.
2. **Uncertainty-Calibrated VLM Prior & Anomaly Wakeup** (`src/vlm/`, `scripts/run_franka_s2_qwen3vl_lora.py`, `scripts/run_s2_paper_vlm_qlora.py`):
   - Fine-tunes vision-language backbones (`Qwen3-VL-4B-Instruct` bf16 LoRA and `Qwen2.5-VL-7B-Instruct` 4-bit NF4 QLoRA) on counterfactual scenes to emit calibrated uncertainty ($\sigma$) rather than overconfident guesses, and to diagnose mid-stroke physical stalls (`clear_rail`, `child_latch`, `obstacle_block`, `friction_jam`).
3. **Risk-Aware Evidence Escalation & Persistent Spatial-Physical Memory** (`src/belief/`):
   - Routes low-risk tasks directly to execution and gates high-risk / high-uncertainty tasks through safe active probing before commitment.
   - Maintains object-level persistent physical beliefs across tracked and occluded swaps via exact / Sinkhorn doubly-stochastic association, mutual-exclusion constraint propagation, causal precondition caching, and Mahalanobis conflict veto on secret refills or state changes.
4. **Anchor-Guided Multi-Domain Sim-to-Real Calibration** (`src/calibration/`, `src/real/`):
   - Freezes the `1.65M` zero-RGB 3D geometry encoder and adapts only the lightweight physical heads (`~309k` parameters) using a handful of physical anchor rollouts, outlier admission filtering, nominal risk replay, and rollback guards across shifted robot dynamics.

<p align="center">
  <img src="assets/benchmark_overview.png" alt="Verified Benchmark Overview" width="100%">
</p>

---

## Key Verified Results

All numbers below are persisted verbatim in [`results/`](results/) and reproducible from the included scripts and Colab notebooks.

### 1. Full 7-DoF Franka Emika Panda MuJoCo Suite (`results/franka_7dof/`)

Torque-controlled 500 Hz Operational Space Impedance Control (OSC) with frictional two-finger parallel grasping (zero weld constraints), Jacobian-projected wrist wrench estimation, real `mj_contactForce` crush sensing, real MuJoCo EGL depth backprojection, and physical mechanical interlocks.

| Stage | Benchmark Scope | Verified Headline Metrics | Source JSON |
|---|---|---|---|
| **Franka S1** | **20,880 rollouts** across 12 families (strict 8-seen / 4-unseen OOD + 480 EGL depth scans), `1.98M` Zero-RGB 3D World Model | Unseen OOD: **Lift Mass MAE = `0.0198 kg` (`R² = 0.995`)**, **Risk AUC = `0.948`**; Real EGL Depth: **Mass MAE = `0.0221 kg` (`R² = 0.992`)**, **Art. Damp `R² = 0.901`** | [`s1_franka_metrics.json`](results/franka_7dof/s1_franka_metrics.json) |
| **Franka S2** | **`Qwen3-VL-4B-Instruct` bf16 LoRA (`r=32`)** on 1,000 train + 300 strictly unseen OOD scenes (shapes, countertops, rotary valve) | Opaque Overconf **`9.3% → 0.0%`**, Clear Mass MAE **`0.521 → 0.066 kg`**, `σ` Ratio **`1.43× → 6.00×`**, ECE **`0.260 → 0.060`**, 4-Class Stop Acc **`16.7% → 58.3%`** (`Macro-F1 0.091 → 0.576`) | [`s2_franka_qwen3vl_metrics.json`](results/franka_7dof/s2_franka_qwen3vl_metrics.json) |
| **Franka S3** | **100% Physical Closed-Loop Four-Quadrant Benchmark**: 5 seeds × 80 = **400 OOD tasks/method** (**2,400 episodes** + 1,200 live VLM calls, unbroken Q4 chains) | **Ours Full: `78.8 ± 1.9%` Success** (`p = 1.18e-4` vs Always-Probe ASID `57.0%`; vs Open-Loop VLM `27.3%`), **`15.0 ± 2.5%` Irrev. Fail** (`p = 1.49e-3` vs VLM `39.0%`), `Q1 = 100%`, `Q3 = 84%` | [`s3_franka_live_metrics.json`](results/franka_7dof/s3_franka_live_metrics.json) |
| **Franka S4** | **Multi-Domain Sim-to-Real Calibration**: 3 shifted robot domains × `{0, 2, 4, 8, 16, 32}` anchors × 3 seeds (D3 strictly on unseen shapes) | Mean Mass MAE **`0.1627 → 0.0526 kg`** at 16 anchors (**`0.0467 kg`** at 32 anchors), Target Task Success **`32.1% → 96.0%`** (16a) / **`98.2%`** (32a), Risk AUC **`0.945`** | [`s4_franka_sim2real_metrics.json`](results/franka_7dof/s4_franka_sim2real_metrics.json) |
| **Franka S5** | **Cross-Appearance Counterfactual Paint-Swap Ablation** (5 seeds × 40 = **200 closed-loop Franka episodes/method** on bit-identical XML) | **Decoupled Zero-RGB: `91.5%` Success / `1.0%` Irrev. Fail** vs. Entangled RGB+Force (`2.0%` / `26.5%`) and Entangled + Color DR (`70.5%` / `13.5%`) | [`s5_decoupling_metrics.json`](results/franka_7dof/s5_decoupling_metrics.json) |

### 2. Persistent Spatial-Physical Memory Benchmarks (`H2` & 24-Scenario OOD Suite)

| Benchmark | Scope | Verified Headline Metrics | Source JSON |
|---|---|---|---|
| **Franka MuJoCo H2 (5 Seeds)** | Tracked Swap (`A1`), Occluded Swap (`A2`), Secret Refill (`A3`), Multi-Session Drawer (`B`) | **Full Memory: `100.0%` Success & `0.0%` Irrev. Fail across all 4 scenarios**, reducing probes by **50–100%** vs. Always-Probe (`0.0` probes on `A1`; `1.0` vs `2.0` on `A2`/`A3`; `1.0` vs `3.0` on `B`) while avoiding Hard-ID (`40%` fail on `A2`) and No-Veto (`100%` fail on `A3`) collapse | [`h2_physmem_mujoco_5seed.json`](results/franka_7dof/h2_physmem_mujoco_5seed.json) |
| **Stress Suite (v2)** | Bimodal hazards, large-$K$ Sinkhorn scaling ($K \in \{2,4,6,8\}$), compound detachment, noisy VLM | Exact mixture risk eliminates moment-matching false alarms (**`14.0% → 0.0%`**) and skewed-hazard failures (**`6.1% → 0.0%`**); **`100%` success** with **42–50% probe reduction** up to $K=8$ | [`physmem_v2_stress_benchmark.json`](results/physmem_v2_stress_benchmark.json) |
| **24-Scenario OOD Suite (v3)** | **6 distinct domains × 4 scenarios × 100 episodes = 2,400 episodes** (Soft Produce, Mechanisms, 5–25 kg Warehouse, Thermal/Fluid Lab, 8 g Micro-Assembly, Unnamed Neural Latent) | **Spatial-Physical Memory: `99.96%` Success (`0.04%` Irrev. Fail)** vs. Reactive No-Memory (`23.3%` Success / `76.7%` Fail), with **50.0% fewer probes** than Always-Probe (`1.81` vs `3.63`) | [`physmem_v3_ood_24scenarios.json`](results/physmem_v3_ood_24scenarios.json) |

### 3. Colab Multi-Stage Suite (Phases 0–4 & Paper-Scale Stages S1–S4)

| Track | Scope | Verified Results & Archived Tables |
|---|---|---|
| **Phases 0–4 (PoC)** | Identifiability probes (Gate 0), `0.219M` 3-head world model, `Qwen2.5-VL-7B` 4-bit QLoRA calibration & kitchen loop, 480-task Four-Quadrant benchmark, reality-gap calibration | [`phase3_main_table.tex`](results/phase3_main_table.tex), [`phase3_ablation_table.tex`](results/phase3_ablation_table.tex), [`phase4_sim2real_table.tex`](results/phase4_sim2real_table.tex) |
| **Stages S1–S4 (12-Family Scale)** | 31,080 MuJoCo rollouts + `Qwen2.5-VL-7B` QLoRA (1,300 scenes) + 2,000 OOD tasks/method (`75.4 ± 4.0%` succ, `0` latch snaps vs `531`) + 3-domain anchor scaling (`-59.6%` MAE at 16a) | [`s1_ood_table.tex`](results/s1_ood_table.tex), [`s2_vlm_ood_table.tex`](results/s2_vlm_ood_table.tex), [`s3_main_table.tex`](results/s3_main_table.tex), [`s4_sim2real_scaling_table.tex`](results/s4_sim2real_scaling_table.tex) |

---

## Repository Structure

```text
Spatio-Physical-Reasoning/
├── assets/
│   ├── teaser_franka_showcase.png           # 7-DoF Franka MuJoCo scene gallery
│   ├── benchmark_overview.png               # Verified quantitative benchmark summary
│   └── eval_scenes/                         # Synthetic kitchen OOD scenes for Stage S2
├── src/
│   ├── sim/                                 # MuJoCo counterfactual kitchen & tabletop envs (Phase 0-4)
│   ├── franka/                              # 7-DoF Franka Panda OSC + parallel-gripper closed-loop env
│   ├── world_model/                         # Pure-PyTorch appearance-agnostic 3-head world model
│   ├── paper_scale/                         # 12-family 3D objects, 1.98M EdgeConv+SetTransformer WM, S2 dataset
│   ├── vlm/                                 # Qwen2.5-VL 4-bit NF4 QLoRA calibration utilities
│   ├── belief/                              # Spatial-physical memory, exact/Sinkhorn association, risk planner
│   ├── benchmark/                           # Four-quadrant evaluation & stress-test engines
│   ├── calibration/                         # Anchor-guided Sim-to-Real calibration & BayesSim refill
│   └── real/                                # Detached hardware deployment skeleton & admission/rollback bank
├── scripts/
│   ├── download_franka_assets.sh            # Sparse-clones official MuJoCo Menagerie franka_emika_panda
│   ├── run_phase0_probe.py ... run_phase4_sim2real.py
│   ├── run_s1_paper_world_model.py ... run_s4_paper_sim2real_scaling.py
│   ├── run_franka_s1_world_model.py ... run_franka_s5_decoupling_ablation.py
│   ├── run_franka_h2_physmem_benchmark.py
│   ├── run_physmem_v2_stress_benchmark.py
│   ├── run_physmem_v3_ood_benchmark.py
│   ├── verify_franka_closed_loop_physics.py
│   └── record_*.py                          # MuJoCo comparison video & demo renderers
├── notebooks/                               # Clean, executable Google Colab notebooks (01-09)
├── results/                                 # Verified JSON metrics & publication LaTeX tables
├── tests/                                   # Unit tests (`unittest`) for memory, XML, and benchmark logic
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

# Optional: install VLM fine-tuning dependencies (Qwen2.5-VL / Qwen3-VL)
pip install -e ".[vlm,video]"
```

### 2. Download Datasets & Pretrained Checkpoints (HuggingFace)

All 20,880 7-DoF Franka physical rollouts (`rollouts_s1/`), 1,300 counterfactual RGB calibration scenes (`vlm_calibration_s2/`), pretrained world-model & `Qwen3-VL-4B` LoRA checkpoints (`checkpoints/`), and demo rollout videos (`videos/`) are hosted on HuggingFace at [`ShowRison/Spatio-Physical-Reasoning`](https://huggingface.co/datasets/ShowRison/Spatio-Physical-Reasoning):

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

The 7-DoF Franka suite uses the official Apache-2.0 `franka_emika_panda` MJCF model from [google-deepmind/mujoco_menagerie](https://github.com/google-deepmind/mujoco_menagerie). Fetch it into `assets/franka_emika_panda/` with one command (or point `FRANKA_PANDA_DIR` to an existing local copy):

```bash
bash scripts/download_franka_assets.sh
```

### 4. Run Unit Tests & CPU Memory Benchmarks

Verify the belief engine, Sinkhorn/exact association math, conflict veto logic, and MuJoCo XML scene builders locally (no GPU required):

```bash
PYTHONPATH=. python -m unittest discover -s tests -v

# Run the v2 multimodal / large-K stress suite & v3 24-scenario OOD benchmark
PYTHONPATH=. python scripts/run_physmem_v2_stress_benchmark.py
PYTHONPATH=. python scripts/run_physmem_v3_ood_benchmark.py

# Run analytic H2 benchmark (no MuJoCo GPU checkpoint required)
PYTHONPATH=. python scripts/run_franka_h2_physmem_benchmark.py --backend analytic
```

### 5. Reproduce the 7-DoF Franka GPU Suite (`S1`–`S5` & `H2`)

All 7-DoF scripts default to saving data, checkpoints, and results relative to the repository root (override via `SPR_WORK_DIR=/path/to/workdir` and `QWEN3_VL_MODEL_ID=Qwen/Qwen3-VL-4B-Instruct`):

```bash
export MUJOCO_GL=egl
export PYTHONPATH=.

# Stage S1: Collect 20,880 7-DoF rollouts & train the 1.98M Zero-RGB 3D World Model
python scripts/run_franka_s1_world_model.py

# Stage S2: Render 1,300 Franka counterfactual scenes & fine-tune Qwen3-VL-4B LoRA
python scripts/run_franka_s2_qwen3vl_lora.py

# Stage S3: Run 100% physical 7-DoF closed-loop Four-Quadrant benchmark (2,400 episodes)
python scripts/run_franka_s3_physical_closed_loop.py

# Stage S4: Multi-domain Sim-to-Real anchor scaling across 3 shifted Franka domains
python scripts/run_franka_s4_sim2real.py

# Stage S5: Cross-appearance counterfactual paint-swap decoupling ablation
python scripts/run_franka_s5_decoupling_ablation.py

# H2 Persistent Physical Memory 5-seed MuJoCo benchmark
python scripts/run_franka_h2_physmem_benchmark.py --backend mujoco
```

---

## Google Colab Notebooks (`notebooks/`)

Every proof-of-concept phase (`Phase 0–4`) and large-scale 12-family benchmark (`Stage S1–S4`) is packaged as a clean, self-contained Colab notebook that clones this repository directly:

| Notebook | Stage | Recommended Runtime | Launch |
|---|---|---|---|
| `01_phase0_identifiability.ipynb` | Counterfactual Identifiability & Gate 0 Probes | T4 / CPU | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/olicy666/Spatio-Physical-Reasoning/blob/main/notebooks/01_phase0_identifiability.ipynb) |
| `02_phase1_world_model.ipynb` | Appearance-Agnostic 3-Head World Model & Risk Gate | T4 GPU | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/olicy666/Spatio-Physical-Reasoning/blob/main/notebooks/02_phase1_world_model.ipynb) |
| `03_phase2_vlm_and_case.ipynb` | Qwen2.5-VL-7B QLoRA Calibration, Belief Bus & Kitchen Loop | L4 / A100 | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/olicy666/Spatio-Physical-Reasoning/blob/main/notebooks/03_phase2_vlm_and_case.ipynb) |
| `04_phase3_benchmark.ipynb` | Four-Quadrant Benchmark, Ablations & Color-Swap Stress | T4 / L4 | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/olicy666/Spatio-Physical-Reasoning/blob/main/notebooks/04_phase3_benchmark.ipynb) |
| `05_phase4_sim2real.ipynb` | Anchor-Guided Sim-to-Real Calibration & Rollback Guard | T4 / L4 | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/olicy666/Spatio-Physical-Reasoning/blob/main/notebooks/05_phase4_sim2real.ipynb) |
| `06_s1_paper_world_model.ipynb` | Stage S1: 31,080 Rollouts & 1.98M 12-Family World Model | T4 / A100 | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/olicy666/Spatio-Physical-Reasoning/blob/main/notebooks/06_s1_paper_world_model.ipynb) |
| `07_s2_paper_vlm_qlora.ipynb` | Stage S2: Qwen2.5-VL-7B 4-bit QLoRA (1,300 OOD Scenes) | T4 / L4 | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/olicy666/Spatio-Physical-Reasoning/blob/main/notebooks/07_s2_paper_vlm_qlora.ipynb) |
| `08_s3_paper_benchmark.ipynb` | Stage S3: 2,000-Task Unseen-OOD Four-Quadrant Suite | GPU / CPU | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/olicy666/Spatio-Physical-Reasoning/blob/main/notebooks/08_s3_paper_benchmark.ipynb) |
| `09_s4_paper_sim2real.ipynb` | Stage S4: 3-Domain Sim-to-Real Anchor Scaling | GPU / CPU | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/olicy666/Spatio-Physical-Reasoning/blob/main/notebooks/09_s4_paper_sim2real.ipynb) |

---

## Acknowledgments & License

- Built on [MuJoCo](https://mujoco.org/), [MuJoCo Menagerie](https://github.com/google-deepmind/mujoco_menagerie) (`franka_emika_panda`, Apache-2.0), [PyTorch](https://pytorch.org/), and the [Qwen-VL](https://github.com/QwenLM/Qwen2.5-VL) model family.
- Released under the [MIT License](LICENSE).
