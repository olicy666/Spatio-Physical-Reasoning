# BiContact: Resolving Physical Ambiguity with One Bidirectional World Model

[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776ab?logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.2%2B-ee4c2c?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![MuJoCo](https://img.shields.io/badge/MuJoCo-3.2%2B%20%2F%204.x-0f766e)](https://mujoco.org/)
[![HuggingFace Dataset](https://img.shields.io/badge/HuggingFace-Dataset%20%26%20Checkpoints-ffd21e?logo=huggingface&logoColor=000)](https://huggingface.co/datasets/ShowRison/Spatio-Physical-Reasoning)
[![License: MIT](https://img.shields.io/badge/License-MIT-1e3a5f.svg)](LICENSE)

> Official implementation, open-world cluttered 7-DoF Franka MuJoCo environments, scaling & decoupling scripts, and verified JSON logs for **BiContact** (*Resolving Physical Ambiguity with One Bidirectional World Model*).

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
  <img src="assets/bicontact_teaser.png" alt="BiContact Overview Teaser" width="100%">
</p>

---

## Overview

Everyday robotic manipulation confronts hidden physics whenever surface appearance conceals internal mass, center of mass, sliding friction, wall fragility, clutter clearance, or mechanical interlocks. Scaling passive vision-language models (VLMs) from `2B` to `8B` improves visual semantics (`92.7% → 95.8%`) yet leaves active probing at `0%` and identical twins at the `50%` chance bound, while feeding RGB pixels directly into contact world models induces appearance shortcuts that flip closed-loop actions under texture swaps (`29.0%–46.3%`) and suppress probing under fixed-texture physics changes.

**BiContact** structurally decouples visual appearance from 3D contact dynamics through **one zero-RGB bidirectional 3D contact world model** evaluated across two cleanly scoped instantiations in 500 Hz MuJoCo 7-DoF Franka simulation:

1. **Open-World Cluttered Dual-Stream World Model (`BiContact-10x`, `5.17M`)** (`src/openworld/`, `scripts/collect_openworld_250k.py`, `scripts/train_openworld_scaling_and_ablations.py`, `scripts/run_openworld_clutter_closed_loop.py`):
   - Compiled library of **`188` verified 3D objects** (`136` real laser-scanned meshes from YCB [`68/68` 100% held-out OOD], GSO [`39`], and LIBERO [`29`], plus `52` irregular rigid/articulated mechanisms; `74` seen / `114` held-out OOD, `manifest_sha256: 142cbc149cfc3d59`) and **`258,400` cluttered trajectories** (`210k` seen train, `0–6` split-disjoint freejoint distractors).
   - Metric-preserving target (`512→64` exact permutation-invariant FPS) + masked clutter (`192→32`) shared EdgeConv, Set-Transformer, gated target-to-clutter cross-attention, 16-D metric clearance skip, Huber-safe $\beta$-NLL inverse head, and 5-mode Platt-calibrated risk & 3-head bidirectional VoI.
   - Evaluated live across **`13,700` closed-loop episodes** (5 seeds: Suites A, B1, B2, C) + **16-anchor target-asset-disjoint MuJoCo domain-shift adaptation** (Suite D) + 500-scene fragility-weight sensitivity audit.
2. **Multi-Horizon VLM-Gated Control Stack (`BiContact-1x`, `1.98M`)** (`src/phys_layer/`, `src/paper_scale/`, `scripts/run_ood_10x_benchmark.py`):
   - Training-free counterfactual visual gating on frozen VLMs (`Qwen3-VL-4B/8B`, `Qwen2.5-VL-7B`; `0` weight edits, `97.1%–98.9%` F1), `7.3 N` compliant-onset surprise-adaptive memory, tactile-verified stop-wakeup LoRA (`0/800` latch snaps), and 16-anchor 3-domain shift head adaptation across **`6,700` live steps/method** (5 seeds).

---

## Key Verified Paper Results

All paper metrics are stored verbatim in [`results/`](results/) and [`results/franka_7dof/`](results/franka_7dof/).

### 1. Open-World 10× Scaling, 3D Geometry Ablations & Visual–Physical Decoupling (`BiContact-10x`, `258,400` Trajectories)

From [`results/openworld_10x_scaling_and_ablations.json`](results/openworld_10x_scaling_and_ablations.json) and [`results/openworld_10x_paired_stats.json`](results/openworld_10x_paired_stats.json):

| Model / Training Regime | Params | YCB AUC (68 OOD) | YCB mMAE | EGL AUC (114 OOD) | RealPost AUC (Δ, ECE) | PhysSwap All / Mass / Cmp | TexSwap Flip / Drift |
|---|---:|---:|---:|---:|---:|---:|---:|
| Legacy `1×` (`12`-Fam, `16k`) | `1.98M` | `0.6962` | `0.3575 kg` | `0.6570` | `0.5102` (—, `0.345`) | — | — |
| Scale `16k` (`1×`, `1.1k` steps) | `5.17M` | `0.7999` | `0.2146 kg` | `0.8041` | `0.7527` (`+0.018`, `0.096`) | `89.0 / 91.9 / 86.1%` | **`0.00%` / `0.0000`** |
| Scale `16k` Iso-Step (`5.8k` steps) | `5.17M` | `0.8075` | `0.2170 kg` | `0.8152` | `0.7747` (`+0.017`, `0.085`) | `89.8 / 92.3 / 87.3%` | **`0.00%` / `0.0000`** |
| **`BiContact-210k` (Ours, 3-seed)** | **`5.17M`** | **`0.8335 ± 0.003`** | **`0.2020 ± 0.001 kg`** | **`0.8412 ± 0.005`** | **`0.7827 ± 0.003`** (`+0.023`, `0.088`) | **`91.9 / 93.5 / 90.3%`** | **`0.00%` / `0.0000`** |
| `Target-Only` (No Clutter) | `4.28M` | `0.8212` | `0.2016 kg` | `0.8252` | `0.7788` (`+0.031`, `0.060`) | `90.3 / 90.7 / 89.9%` | `0.00%` / `0.0000` (`−12.8 pp` neighbor!) |
| `Unit-Sphere` (No Metric Scale) | `5.17M` | `0.8130` | `0.2019 kg` | `0.8248` | `0.7573` (`+0.026`, `0.104`) | `91.1 / 93.1 / 89.1%` | `0.00%` / `0.0000` (`+15.2%` fwd MAE!) |
| Entangled `Native RGB` (unaltered) | `5.52M` | `0.8358` | `0.2035 kg` | `0.8480` | `0.7954` (`+0.027`, `0.096`) | `89.6 / 92.3 / 86.9%` | `6.44%` / `0.0623` |
| Entangled `Native RGB + Color DR` | `5.52M` | `0.8339` | `0.1995 kg` | `0.8399` | `0.7800` (`+0.021`, `0.112`) | `91.5 / 92.5 / 90.5%` | `0.39%` / `0.0039` |
| Entangled `Corr. RGB` (`r = −0.456`) | `5.52M` | `0.8167` | **`0.2501 kg`** (`+24.6%`) | `0.8391` | `0.7720` (`+0.025`, `0.152`) | `87.4 / 90.3 / 84.5%` | **`10.18%` / `0.0934`** (`0.213 kg` drift!) |
| Entangled `Corr. RGB + Color DR` | `5.52M` | `0.8349` | `0.2046 kg` | `0.8431` | `0.7874` (`+0.028`, `0.100`) | `92.0 / 93.1 / 90.9%` | `1.09%` / `0.0107` (`0.073 kg` drift!) |

### 2. Live 500 Hz Cluttered Open-World Closed-Loop & Asset-Disjoint Domain Shift (`BiContact-10x`, `13,700` Episodes)

From [`results/openworld_clutter_closed_loop.json`](results/openworld_clutter_closed_loop.json) and [`results/openworld_suiteA_sensitivity.json`](results/openworld_suiteA_sensitivity.json):

| Suite | Scope | Key Verified Findings |
|---|---|---|
| **Suite A: Cluttered Unseen Rigid** | `5` seeds × `100` = `500` scenes (`2–6` obstacles) | **`BiContact-10x`**: `41.8%` succ (`+7.4 pp` vs Legacy `1×` `34.4%`, `−62%` probes & `4.6×` fewer probe fails `3.6%` vs `16.4%` Always-Probe), cuts wall crushing `13.6%` vs `18.0%` fixed `0.58` (`95% CI [−7.8, −1.2] pp`); on `500` fresh sensitivity scenes (`w_crush=0.40` vs `0.00`), `w_crush=0.40` achieves lowest total failure (`50.4%` vs `51.2%` vs `54.0%` open-loop) and highest utility (`−0.128`). |
| **Suite B1: Real-Donor Texture Swap** | `5` seeds × `60` = `300` scenes × `3` variants | **`BiContact-10x`**: exact **`0/300 (0.0%)`** action/probe flips vs. `29.0% / 10.7%` (`Native RGB`), `2.0%` (`Native+DR`), **`46.3%`** (`Corr. RGB`), and **`17.3%`** (`Corr.+DR`). |
| **Suite B2: Fixed-Texture Physics Swap** | `5` seeds × `30` = `150` bit-for-bit identical twins | **`BiContact-10x`**: `46.3%` succ, `35.3%` both-twins, **`20/75 (26.7%)`** Compound twins vs. **`1/75 (1.3%)`** for `Corr. RGB` (whose visual overconfidence shuts off probing to `4.0%`). |
| **Suite C: Cluttered Articulated** | `5` seeds × `40` = `200` unseen mechanisms | **`BiContact-10x`**: `48.0%` succ, **`30.4%`** damage-free execution on latched mechanisms (vs `0.0%` open-loop, `6.2%` Legacy `1×`), `+0.053` utility (`+0.133` over open-loop). |
| **Suite D: 16-Anchor Domain Shift** | `32` anchor ∩ `33` test disjoint OOD target assets (shared clutter pool) × `5` draws × `180` test | Mass-only calibration (`16` weighed reference probes, fixed shrinkage `k/(k+4)`) cuts mass MAE **`−37.0%`** on Gain+Bias (`0.278 → 0.175 kg`) and **`−35.9%`** on Compound (`0.251 → 0.161 kg`), while full-anchor calibration lowers Brier `−2.5%` (Slip+Pad) and `−8.6%` (Fragile+Depth). |

### 2b. Real-Image Visual–Physical Decoupling (`DINOv2 ViT-L/14` & `ResNet-50`, `26,500` Zero-Teleport Home-to-Tray Episodes)

From [`results/real_image_48k_decoupling.json`](results/real_image_48k_decoupling.json) and [`results/real_image_48k_home_to_tray.json`](results/real_image_48k_home_to_tray.json) (`68k` synchronized UV-mapped RGB-D dataset over `136` scanned meshes + `12` seamless triplanar materials; continuous 500 Hz `PANDA_HOME_Q → Tray` with `0.50 s` physical `tray_pad` contact verification; `1,600` seen VoI calibration + `24,900` OOD rollouts):

| Policy (`48k` Real-Image) | Suite A Succ. (360) | Force-Lim Exc. | Suite A Util | B1 Swap Flips (D–L / N–L) | B2 Alw. Both (300 pr) | B2 Uniform mMAE |
|---|---:|---:|---:|---:|---:|---:|
| Fixed Effort `0.22` / `0.58` | `44.7%` / `35.3%` | `1.7%` / `49.2%` | `+0.432` / `+0.053` | — | `0.3%` / `0.0%` | — |
| `DINOv2` Native / Native + Pixel-DR | `52.5%` / `53.3%` | `18.6%` / `17.8%` | `+0.348` / `+0.346` | `32.3%` / `17.3%` (`16.7%`) | `—` / **`48.3%`** | `0.0921 kg` |
| `DINOv2` Corr. / Corr. + Pixel-DR | `53.9%` / `52.5%` | `15.6%` / `15.3%` | `+0.385` / `+0.352` | `42.7%` / `25.7%` (`22.3%`) | `45.7%` / `44.7%` | `0.0823 / 0.0844 kg` |
| `DINOv2` Shuffled-RGB / Fixed-Donor | `54.2%` / — | `15.6%` / — | `+0.379` / — | `11.3%` / **`0.0%`** | — | — |
| `ResNet-50` Native + Pixel-DR | `54.7%` | `11.7%` | `+0.395` | `10.0%` (`14.7%`) | `46.7%` | `0.0950 kg` |
| `ResNet-50` Corr. / Corr. + Pixel-DR | `47.8%` / **`55.3%`** | `23.6%` / `15.3%` | `+0.279` / `+0.391` | `37.3%` / `24.0%` (`18.3%`) | `—` / `44.7%` | `0.0872 kg` |
| **`BiContact Zero-RGB (VoI, Ours)`** | **`55.3%`** | **`10.0%`** | **`+0.414`** | **`0.0% / 0.0%`** (`59.3%` succ.) | `43.0%` (`40.7%` VoI) | `0.0852 kg` |

### 2c. Causally-Coupled 240 mm Drawer-Extract-Place Chain with Real Visible Damage (`720` Episodes)

From [`results/causal_drawer_chain_eval.json`](results/causal_drawer_chain_eval.json) (`90` parameterized unseen trials × `8` policies, real EGL vessel depth clouds, shear-pin red child latch, permanently collapsible elasto-plastic cup walls, rigid-sphere droplet cup proxy, `0.50 s` coaster-contact checks):

| Policy (Shared Motion Controller) | S1 Safe Open | S2 Intact | Full 3-Stage | Latch Sheared | Post-S1 Wall Crush | Max Collapse | Probe mMAE |
|---|---:|---:|---:|---:|---:|---:|---:|
| Blind Open-Loop (`0.18` / `0.84`) | `35.6%` / `35.6%` | `22.2%` / `13.3%` | `4.4%` / `1.1%` | `64.4%` / `64.4%` | `0.0%` / `34.4%` (`96.7%` unterm.) | `0.77` / `14.55 mm` | — |
| Shared-S1 + Prior-Only Effort | `98.9%` | `31.1%` | `4.4%` | `0.0%` | `93.3%` | `14.38 mm` | — |
| Shared-S1 + Analytical `Fz/g` Rule | `98.9%` | **`95.6%`** | `51.1%` | `0.0%` | `33.3%` | `6.87 mm` | `0.207 kg` |
| Shared-S1 + `BiContact` w/ Mass Clamp | `98.9%` | `85.6%` | `65.6%` | `0.0%` | `10.0%` | `3.54 mm` | **`0.120 kg`** |
| **Shared-S1 + `BiContact` Pure Argmax (Zero-Shot)** | **`98.9%`** | `82.2%` | **`66.7%`** | **`0.0%`** | **`5.6%`** | **`3.22 mm`** | **`0.120 kg`** |

### 3. VLM Scaling Diagnosis, Counterfactual Gating & Multi-Horizon Kitchen Suite (`BiContact-1x`, `6,700` Steps/Method)

| Benchmark | Scope | Open-Loop VLM | Always-Probe + Bi-WM | **BiContact-1x (Ours)** | Source JSON |
|---|---|---|---|---|---|
| **Passive VLM Scaling + CF Gate** | `360` 3-tier scenes (`2B–8B`) + `120` articulated | `0.0%` probes, `T3=50.0%`, ECE `0.389–0.481` | — | **`97.1%–98.9%` F1** (`0` edits), ECE **`0.052`**, `100%` art. recall | [`cig_epistemic_eval_3vlm.json`](results/franka_7dof/cig_epistemic_eval_3vlm.json) |
| **OOD-1 Unseen Rigid** | `1,200` live trials (5 seeds) | `50.0%` (`0.00` prb) | `99.2%` (`1.00` prb, `13.0s`) | **`98.5 ± 1.1%`** (`0.63` prb, `−42%` clear probes) | [`ood_suite_10x_5seed.json`](results/franka_7dof/ood_suite_10x_5seed.json) |
| **OOD-2 Hazard Probe** | `800` trials near open liquids | `50.0%` (`50.0%` spill) | `82.4%` (`17.1%` spill) | **`90.4 ± 2.1%`** (**`9.6%`** spill, `−44%` spills) | [`ood_suite_10x_5seed.json`](results/franka_7dof/ood_suite_10x_5seed.json) |
| **OOD-3 Articulated** | `800` obstructed mechanisms | `38.8%` (`184` snaps) | `19.1%` (`647` stalls) | **`92.8 ± 1.1%`** (**`0/800`** snaps, +LoRA) | [`ood_suite_10x_5seed.json`](results/franka_7dof/ood_suite_10x_5seed.json) |
| **OOD-4A/B Multi-Horizon** | `1,500` 5-round + `1,200` 3-step chain | `50.0%` / `0.0%` | `99.7%` (`5.0` prb) / `11.2%` | **`97.7%` (`0.75` prb) / `76.2%`** (`6.8×`) | [`ood_suite_10x_5seed.json`](results/franka_7dof/ood_suite_10x_5seed.json) |
| **OOD-5 R3 Mass Flip** | `1,200` grasps (silent flip) | — | `99.3/99.7%` (`52.0s`) | **`99.3/99.0%`** (**`31.0s`**, `−40.4%` time) | [`ood_suite_10x_5seed.json`](results/franka_7dof/ood_suite_10x_5seed.json) |

---

## Repository Structure

```text
Spatio-Physical-Reasoning/
├── src/
│   ├── openworld/                           # Open-World 10x Cluttered & Textured BiContact Stack (5.17M):
│   │   ├── asset_library.py                 #   - 188 verified 3D assets (YCB/GSO/LIBERO + 52 proc/art)
│   │   ├── clutter_franka_env.py            #   - 500 Hz multi-object cluttered 7-DoF Franka MuJoCo env
│   │   ├── bicontact_openworld_model.py     #   - 5.17M Dual-Stream Metric Zero-RGB World Model + ablations
│   │   ├── textured_pick_and_place.py       #   - UV-textured zero-teleport Home-to-Tray PnP env (0.50 s check)
│   │   ├── vision_backbones.py              #   - Frozen DINOv2 ViT-L/14-reg4, ResNet-50 & pre-encoder Pixel-DR
│   │   └── causal_drawer_chain_env.py       #   - 240 mm drawer chain w/ shearing latch, collapsible walls & droplets
│   ├── phys_layer/                          # Multi-Horizon BiContact-1x control stack (CF gate, memory, recovery)
│   ├── franka/                              # 7-DoF Franka Panda 500 Hz OSC + parallel-gripper MuJoCo env
│   ├── paper_scale/                         # 12-family objects, 1.98M EdgeConv+Set-Transformer WM, Wakeup-LoRA
│   ├── belief/ · calibration/ · sim/ · vlm/ # Spatial memory, anchor shift calibration & VLM utilities
├── scripts/
│   ├── collect_openworld_250k.py            # Collect 258,400 cluttered 7-DoF Franka trajectories (24 workers)
│   ├── train_openworld_scaling_and_ablations.py # Train & audit all 16 scaling, geometry & RGB decoupling models
│   ├── audit_openworld_paired_stats.py      # Paired asset-clustered 95% bootstrap CIs, coverage & CPU latency
│   ├── run_openworld_clutter_closed_loop.py # 13,700-ep live closed-loop (Suites A/B1/B2/C) + Suite D shift
│   ├── run_suiteA_risk_weight_sensitivity.py# Fresh 500-scene fragility-weight sensitivity audit
│   ├── build_textured_visual_assets.py      # Build aligned UV meshes + 12 seamless triplanar materials
│   ├── collect_real_image_48k.py · train_real_image_decoupling.py # 68k real-image RGB-D + 12 DINOv2/ResNet50 models
│   ├── eval_home_to_tray_real_image.py      # 26,500-exec zero-teleport Home-to-Tray benchmark (Suites A/B1/B2)
│   ├── eval_causal_drawer_chain.py · verify_gate3_causal_chain.py # 720-ep drawer chain attribution + dual-dt Gate 3
│   ├── record_optionA_flagship_videos.py    # Bit-for-bit log-reconciled flagship comparison videos
│   ├── build_openworld_figures.py · build_optionA_figures.py # Reproduces all Open-World & Option A vector PDFs
│   ├── build_paper_figures.py               # Reproduces VLM scaling, 6,700-step OOD & 1x shift PDFs
│   └── run_ood_10x_benchmark.py · run_vlm_scaling_diagnosis.py · run_cig_epistemic_eval.py · run_franka_s*.py
├── results/                                 # Verbatim verified JSON metrics & hero studio renders
├── tests/                                   # Unit tests (including tests/test_openworld_bicontact.py)
└── notebooks/                               # Executable Google Colab notebooks (01–09)
```

---

## Quick Start

### 1. Environment Installation

```bash
git clone https://github.com/olicy666/Spatio-Physical-Reasoning.git
cd Spatio-Physical-Reasoning

python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
bash scripts/download_franka_assets.sh
```

### 2. Run Unit Tests & Regenerate All Publication Vector Figures (CPU)

```bash
# Run unit tests (open-world FPS/Zero-RGB invariance/ablation isolation + CIG/PhysMem/JSON integrity)
PYTHONPATH=. python -m unittest discover -s tests -v

# Regenerate all publication vector PDF figures from verified JSONs into ./figures_out/
PYTHONPATH=. python scripts/build_openworld_figures.py
PYTHONPATH=. python scripts/build_paper_figures.py
```

### 3. Reproduce the Open-World 10× Cluttered Suite (`BiContact-10x`)

```bash
export MUJOCO_GL=egl
export PYTHONPATH=.
export SPR_WORK_DIR=/path/to/openworld_workdir   # holds assets/, data/, checkpoints/, results/

# Optional mesh dependency for compiling YCB / GSO / LIBERO assets:
pip install trimesh

# 0. Compile external YCB/GSO/LIBERO meshes + 52 procedural/articulated assets into openworld_manifest.json
python -m src.openworld.asset_library --work-dir "$SPR_WORK_DIR"

# 1. Collect 258,400 clean & cluttered 7-DoF Franka trajectories (24 workers)
python scripts/collect_openworld_250k.py --work-dir "$SPR_WORK_DIR" --workers 24

# 2. Train & evaluate all 16 scaling, geometry & visual-physical decoupling models (1x RTX 4090)
python scripts/train_openworld_scaling_and_ablations.py --work-dir "$SPR_WORK_DIR"

# 3. Run paired asset-clustered bootstrap CIs, uncertainty coverage & CPU latency audit
python scripts/audit_openworld_paired_stats.py --work-dir "$SPR_WORK_DIR"

# 4. Run 13,700-episode live cluttered closed-loop + 16-anchor asset-disjoint domain shift (24 CPU workers)
CUDA_VISIBLE_DEVICES='' python scripts/run_openworld_clutter_closed_loop.py --work-dir "$SPR_WORK_DIR" --workers 24

# 5. Run fresh 500-scene Suite A fragility-weight sensitivity audit
CUDA_VISIBLE_DEVICES='' python scripts/run_suiteA_risk_weight_sensitivity.py --work-dir "$SPR_WORK_DIR"
```

### 4. Reproduce the Multi-Horizon VLM-Gated Suite (`BiContact-1x`)

Datasets (`rollouts_s1/`, `vlm_calibration_s2/`), pretrained checkpoints, and demo videos are hosted on HuggingFace at [`ShowRison/Spatio-Physical-Reasoning`](https://huggingface.co/datasets/ShowRison/Spatio-Physical-Reasoning):

```bash
python scripts/run_franka_s1_world_model.py
python scripts/run_vlm_scaling_diagnosis.py
python scripts/run_cig_epistemic_eval.py
python scripts/run_franka_s2_qwen3vl_lora.py
python scripts/run_ood_10x_benchmark.py --scale 10
python scripts/run_franka_s5_decoupling_ablation.py
python scripts/run_franka_s4_sim2real.py
```

---

## Google Colab Notebooks (`notebooks/`)

Self-contained exploratory notebooks covering Phases 0–4 and 12-family stages:

| Notebook | Stage | Recommended Runtime | Launch |
|---|---|---|---|
| `01_phase0_identifiability.ipynb` | Counterfactual Identifiability & Gate 0 Probes | T4 / CPU | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/olicy666/Spatio-Physical-Reasoning/blob/main/notebooks/01_phase0_identifiability.ipynb) |
| `02_phase1_world_model.ipynb` | Appearance-Agnostic 3-Head World Model & Risk Gate | T4 GPU | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/olicy666/Spatio-Physical-Reasoning/blob/main/notebooks/02_phase1_world_model.ipynb) |
| `03_phase2_vlm_and_case.ipynb` | Qwen2.5-VL-7B QLoRA Calibration, Belief Bus & Kitchen Loop | L4 / A100 | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/olicy666/Spatio-Physical-Reasoning/blob/main/notebooks/03_phase2_vlm_and_case.ipynb) |
| `04_phase3_benchmark.ipynb` | Four-Quadrant Benchmark, Ablations & Color-Swap Stress | T4 / L4 | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/olicy666/Spatio-Physical-Reasoning/blob/main/notebooks/04_phase3_benchmark.ipynb) |
| `05_phase4_sim2real.ipynb` | Anchor-Guided Domain-Shift Calibration & Rollback Guard | T4 / L4 | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/olicy666/Spatio-Physical-Reasoning/blob/main/notebooks/05_phase4_sim2real.ipynb) |
| `06_s1_paper_world_model.ipynb` | 12-Family Zero-RGB World Model | T4 / A100 | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/olicy666/Spatio-Physical-Reasoning/blob/main/notebooks/06_s1_paper_world_model.ipynb) |
| `07_s2_paper_vlm_qlora.ipynb` | Qwen2.5-VL-7B 4-bit QLoRA Calibration | T4 / L4 | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/olicy666/Spatio-Physical-Reasoning/blob/main/notebooks/07_s2_paper_vlm_qlora.ipynb) |
| `08_s3_paper_benchmark.ipynb` | 2,000-Task Unseen-OOD Closed-Loop Suite | GPU / CPU | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/olicy666/Spatio-Physical-Reasoning/blob/main/notebooks/08_s3_paper_benchmark.ipynb) |
| `09_s4_paper_sim2real.ipynb` | 3-Domain Anchor Scaling | GPU / CPU | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/olicy666/Spatio-Physical-Reasoning/blob/main/notebooks/09_s4_paper_sim2real.ipynb) |

---

## Acknowledgments & License

- Built on [MuJoCo](https://mujoco.org/), [MuJoCo Menagerie](https://github.com/google-deepmind/mujoco_menagerie) (`franka_emika_panda`, Apache-2.0), [YCB](https://www.ycbbenchmarks.com/), [GSO](https://app.gazebosim.org/), [LIBERO](https://libero-project.github.io/), [PyTorch](https://pytorch.org/), and the [Qwen-VL](https://github.com/QwenLM/Qwen2.5-VL) model family.
- Released under the [MIT License](LICENSE).
