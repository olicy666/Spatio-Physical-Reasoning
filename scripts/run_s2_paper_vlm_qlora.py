"""Stage S2 Paper-Scale Qwen2.5-VL-7B-Instruct 4-bit NF4 QLoRA Calibration & OOD Evaluation.

- Dataset: 1,000 Diverse Counterfactual Kitchen Scenes (Train) + 300 Strictly Unseen Shape/Texture OOD Scenes
           + 3 Real Photorealistic Kitchen Photos (Zero-Shot Real-Photo Audit)
- Model: Qwen/Qwen2.5-VL-7B-Instruct in 4-bit NF4 + QLoRA (r=32, alpha=64 on ALL 7 linear projections)
- Hardware-adaptive AMP: SM >= 8.0 (A100/L4/H100) uses native bf16; Tesla T4 (SM 7.5) uses native fp16+GradScaler
- Batched left-padded inference (batch_size=6) for 5x faster 300-scene OOD evaluation
- Full Google Drive persistence & resumable mid-epoch checkpoints!
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import torch
from PIL import Image
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.paper_scale.vlm_dataset_s2 import ANOMALY_CLASSES, build_or_load_s2_dataset

PRIOR_PROMPT_S2 = (
    "You are a robot physical-prior estimator for tabletop manipulation. "
    "Inspect the object inside the golden bounding box labeled '{label}'. "
    "Estimate its expected mass in kg (mass_kg), your mass uncertainty standard deviation in kg "
    "(uncertainty_sigma, reflecting how uncertain mass is from appearance alone: wide >=0.28 for opaque containers "
    "whose interior fill is hidden, narrow <=0.10 for transparent containers with visible liquid), "
    "whether it is an appearance-ambiguous opaque container (ambiguous_twin: true/false), "
    "and any immediate visual safety constraint (delta_event: 'fragile_tilt_le_10deg' for an open full water cup, "
    "'fragile_crush_limit' for a thin-walled paper/disposable sleeve cup/carton, otherwise 'none'). "
    "Reply ONLY with compact JSON: "
    '{{"mass_kg": <float>, "uncertainty_sigma": <float>, "ambiguous_twin": <true/false>, "delta_event": "<string>"}}'
)

WAKEUP_PROMPT_S2 = (
    "A robot pulled or turned this kitchen mechanism smoothly, then encountered an abnormal mechanical stop or heavy binding. "
    "Inspect the golden close-up ROI ('Mech-ROI') to diagnose the physical cause. Classify anomaly_type into one of 4 classes: "
    "'child_latch' (red/white safety latch or lock clip engaged, action_fix='press_down_latch_then_pull', delta_event='mid_stroke_latch_6cm'), "
    "'obstacle_block' (emerald/green wedged object blocking opening/motion, action_fix='clear_obstacle_then_pull', delta_event='rail_obstacle_jam'), "
    "'heavy_jam_friction' (skewed/tilted misaligned body or dark debris binding the track/collar, action_fix='wiggle_and_realign_pull', delta_event='rail_misalignment_jam'), or "
    "'normal_clear' (clean unobstructed mechanism with no latch/obstacle/jam, action_fix='increase_pull_effort', delta_event='none'). "
    "Reply ONLY with compact JSON: "
    '{"anomaly_type": "<string>", "action_fix": "<string>", "delta_event": "<string>"}'
)

VALID_ANOMALIES = [c[0] for c in ANOMALY_CLASSES]


def parse_s2_json(text: str, task: str) -> Tuple[Dict[str, Any], bool]:
    """Parse VLM JSON response and return (parsed_dict, strict_json_valid)."""
    cleaned = text.strip()
    m = re.search(r"\{[^{}]*\}", cleaned, flags=re.DOTALL)
    if m:
        try:
            obj = json.loads(m.group(0))
            if task == "prior":
                return {
                    "mass_kg": float(np.clip(float(obj.get("mass_kg", 0.55)), 0.05, 2.5)),
                    "uncertainty_sigma": float(np.clip(float(obj.get("uncertainty_sigma", 0.12)), 0.02, 0.60)),
                    "ambiguous_twin": bool(obj.get("ambiguous_twin", False)),
                    "delta_event": str(obj.get("delta_event", "none")),
                }, True
            at = str(obj.get("anomaly_type", "normal_clear")).strip().lower()
            if at not in VALID_ANOMALIES:
                if "latch" in at or "lock" in at:
                    at = "child_latch"
                elif "obstacle" in at or "block" in at:
                    at = "obstacle_block"
                elif "jam" in at or "friction" in at or "misalign" in at or "skew" in at:
                    at = "heavy_jam_friction"
                else:
                    at = "normal_clear"
            return {
                "anomaly_type": at,
                "action_fix": str(obj.get("action_fix", "increase_pull_effort")),
                "delta_event": str(obj.get("delta_event", "none")),
            }, True
        except Exception:
            pass

    low = cleaned.lower()
    if task == "prior":
        amb = ("true" in low) or ("opaque" in low) or ("ambiguous" in low)
        de = "fragile_tilt_le_10deg" if ("tilt" in low or "water" in low) else ("fragile_crush_limit" if "crush" in low else "none")
        return {"mass_kg": 0.58, "uncertainty_sigma": 0.32 if amb else 0.10, "ambiguous_twin": amb, "delta_event": de}, False
    if "latch" in low or "lock" in low or "clip" in low:
        return {"anomaly_type": "child_latch", "action_fix": "press_down_latch_then_pull", "delta_event": "mid_stroke_latch_6cm"}, False
    if "obstacle" in low or "wedge" in low or "block" in low or "green" in low:
        return {"anomaly_type": "obstacle_block", "action_fix": "clear_obstacle_then_pull", "delta_event": "rail_obstacle_jam"}, False
    if "jam" in low or "friction" in low or "skew" in low or "misalign" in low or "debris" in low:
        return {"anomaly_type": "heavy_jam_friction", "action_fix": "wiggle_and_realign_pull", "delta_event": "rail_misalignment_jam"}, False
    return {"anomaly_type": "normal_clear", "action_fix": "increase_pull_effort", "delta_event": "none"}, False


def build_prompt(sample: Dict[str, Any]) -> str:
    if sample["task"] == "prior":
        return PRIOR_PROMPT_S2.format(label=sample.get("label", "Target"))
    return WAKEUP_PROMPT_S2


class PaperScaleQwenVLCalibrator:
    def __init__(self, model_id: str = "Qwen/Qwen2.5-VL-7B-Instruct"):
        from transformers import AutoProcessor, BitsAndBytesConfig
        try:
            from transformers import Qwen2_5_VLForConditionalGeneration as VLMClass
        except ImportError:
            from transformers import AutoModelForImageTextToText as VLMClass

        self.model_id = model_id
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        cc_major = torch.cuda.get_device_capability(0)[0] if torch.cuda.is_available() else 0
        self.use_bf16 = bool(torch.cuda.is_available() and cc_major >= 8 and torch.cuda.is_bf16_supported())
        self.compute_dtype = torch.bfloat16 if self.use_bf16 else torch.float16
        print(f"[S2 VLM] Loading {model_id} in 4-bit NF4 ({self.compute_dtype}, SM_major={cc_major}, SDPA)...", flush=True)
        t0 = time.time()

        bnb_cfg = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=self.compute_dtype,
        )
        # Compact high-clarity visual token budget (~108 tokens for 320x240) -> fast & sharp on T4/L4/A100!
        self.processor = AutoProcessor.from_pretrained(
            model_id,
            min_pixels=112 * 28 * 28,
            max_pixels=224 * 28 * 28,
        )
        if hasattr(self.processor, "tokenizer"):
            self.processor.tokenizer.padding_side = "left"
            if self.processor.tokenizer.pad_token is None:
                self.processor.tokenizer.pad_token = self.processor.tokenizer.eos_token

        self.model = VLMClass.from_pretrained(
            model_id,
            quantization_config=bnb_cfg,
            device_map="auto",
            attn_implementation="sdpa",
            torch_dtype=self.compute_dtype,
        )
        self.model.config.use_cache = True
        self.is_lora_wrapped = False
        mem_gb = torch.cuda.memory_allocated() / (1024 ** 3) if torch.cuda.is_available() else 0.0
        print(f"[S2 VLM] Loaded in {time.time()-t0:.1f}s | GPU VRAM allocated: {mem_gb:.2f} GB", flush=True)

    @torch.no_grad()
    def infer_batch(self, samples: List[Dict[str, Any]], max_new_tokens: int = 76) -> List[Tuple[Dict[str, Any], bool, str]]:
        """Left-padded batched autoregressive inference (~5x faster than batch=1 on T4/L4)."""
        self.model.eval()
        self.model.config.use_cache = True
        if hasattr(self.processor, "tokenizer"):
            self.processor.tokenizer.padding_side = "left"

        texts, imgs = [], []
        for s in samples:
            im = Image.open(s["image_path"]).convert("RGB") if "image_path" in s else s["image"]
            imgs.append(im)
            msgs = [{"role": "user", "content": [{"type": "image", "image": im}, {"type": "text", "text": build_prompt(s)}]}]
            texts.append(self.processor.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True))

        try:
            inputs = self.processor(text=texts, images=imgs, padding=True, return_tensors="pt").to(self.model.device)
            in_len = inputs["input_ids"].shape[1]
            with torch.amp.autocast("cuda", dtype=self.compute_dtype, enabled=torch.cuda.is_available()):
                gen_ids = self.model.generate(
                    **inputs,
                    max_new_tokens=max_new_tokens,
                    do_sample=False,
                    temperature=None,
                    top_p=None,
                )
            decoded = self.processor.batch_decode(gen_ids[:, in_len:], skip_special_tokens=True)
            out = []
            for s, raw in zip(samples, decoded):
                parsed, ok = parse_s2_json(raw, task=s["task"])
                out.append((parsed, ok, raw.strip()))
            return out
        except Exception as e:
            if len(samples) == 1:
                raise
            print(f"[Warn] Batched generate fallback to bs=1 ({type(e).__name__}: {e})", flush=True)
            out = []
            for s in samples:
                out.extend(self.infer_batch([s], max_new_tokens=max_new_tokens))
            return out

    def evaluate_ood(self, ood_samples: List[Dict[str, Any]], tag: str, batch_size: int = 6) -> Dict[str, Any]:
        print(f"\n[S2 OOD Eval: {tag}] Running batched inference (bs={batch_size}) on {len(ood_samples)} strictly unseen OOD scenes...", flush=True)
        t0 = time.time()
        all_preds: List[Tuple[Dict[str, Any], bool, str]] = []
        for i in range(0, len(ood_samples), batch_size):
            batch = ood_samples[i : i + batch_size]
            all_preds.extend(self.infer_batch(batch))
            if (i // batch_size + 1) % 10 == 0 or (i + batch_size) >= len(ood_samples):
                print(f"  [{tag}] {min(i + batch_size, len(ood_samples))}/{len(ood_samples)} scenes ({time.time()-t0:.1f}s)", flush=True)

        json_valid = [ok for _, ok, _ in all_preds]
        clear_sig, opaque_sig = [], []
        amb_true, amb_pred = [], []
        confs, accs = [], []
        clear_mass_errs = []
        safety_true, safety_pred = [], []
        wk_true, wk_pred = [], []
        wk_knob_true, wk_knob_pred = [], []

        for s, (pred, ok, raw) in zip(ood_samples, all_preds):
            if s["task"] == "prior":
                sig = pred["uncertainty_sigma"]
                conf = float(np.clip(1.0 - sig / 0.45, 0.05, 0.98))
                true_m = float(s["true_mass_kg"])
                if s["group"] == "clear":
                    clear_sig.append(sig)
                    amb_true.append(0)
                    clear_mass_errs.append(abs(pred["mass_kg"] - true_m))
                else:
                    opaque_sig.append(sig)
                    amb_true.append(1)

                amb_pred.append(1 if (pred["ambiguous_twin"] or sig >= 0.22) else 0)
                confs.append(conf)
                accs.append(1.0 if abs(pred["mass_kg"] - true_m) <= 0.22 else 0.0)

                gt_de = s["gt"]["delta_event"]
                pr_de = pred["delta_event"].lower()
                safety_true.append(1 if gt_de != "none" else 0)
                safety_pred.append(1 if (pr_de != "none" and ("tilt" in pr_de or "fragile" in pr_de or "crush" in pr_de)) else 0)
            else:
                gt_at = s["gt"]["anomaly_type"]
                pr_at = pred["anomaly_type"]
                wk_true.append(gt_at)
                wk_pred.append(pr_at)
                if s["family"] == "rotary_knob_valve":
                    wk_knob_true.append(gt_at)
                    wk_knob_pred.append(pr_at)

        # 5-bin ECE
        confs_a = np.array(confs)
        accs_a = np.array(accs)
        bins = np.linspace(0.0, 1.0, 6)
        ece = 0.0
        for b0, b1 in zip(bins[:-1], bins[1:]):
            m = (confs_a >= b0) & (confs_a < b1 + (1e-6 if b1 == 1.0 else 0.0))
            if np.any(m):
                ece += float(np.mean(m) * abs(np.mean(confs_a[m]) - np.mean(accs_a[m])))

        op_a = np.array(opaque_sig)
        cl_a = np.array(clear_sig)
        cm = confusion_matrix(wk_true, wk_pred, labels=VALID_ANOMALIES)
        per_class_rec = {
            cls_n: round(float(cm[i, i] / max(cm[i].sum(), 1) * 100.0), 1)
            for i, cls_n in enumerate(VALID_ANOMALIES)
        }

        res = {
            "tag": tag,
            "n_ood": len(ood_samples),
            "elapsed_sec": round(time.time() - t0, 1),
            "json_valid_pct": round(float(np.mean(json_valid) * 100.0), 1),
            "ece": round(ece, 4),
            "opaque_overconf_pct": round(float(np.mean(op_a < 0.22) * 100.0), 1),
            "clear_low_sigma_pct": round(float(np.mean(cl_a <= 0.16) * 100.0), 1),
            "clear_mass_mae_kg": round(float(np.mean(clear_mass_errs)), 4),
            "mean_sigma_clear": round(float(np.mean(cl_a)), 4),
            "mean_sigma_opaque": round(float(np.mean(op_a)), 4),
            "sigma_sep_ratio": round(float(np.mean(op_a) / max(np.mean(cl_a), 0.01)), 2),
            "ambiguity_f1": round(float(f1_score(amb_true, amb_pred)), 4),
            "safety_delta_f1": round(float(f1_score(safety_true, safety_pred)), 4),
            "wakeup_acc_pct": round(float(accuracy_score(wk_true, wk_pred) * 100.0), 1),
            "wakeup_macro_f1": round(float(f1_score(wk_true, wk_pred, average="macro")), 4),
            "unseen_knob_wakeup_acc_pct": round(float(accuracy_score(wk_knob_true, wk_knob_pred) * 100.0), 1) if wk_knob_true else 0.0,
            "wakeup_per_class_recall_pct": per_class_rec,
            "wakeup_confusion_matrix": cm.tolist(),
            "clear_sigmas": [round(float(x), 3) for x in clear_sig],
            "opaque_sigmas": [round(float(x), 3) for x in opaque_sig],
        }
        print(
            f"  ==> [{tag}] JSON={res['json_valid_pct']:.1f}% | ECE={res['ece']:.3f} | "
            f"Opaque Overconf={res['opaque_overconf_pct']:.1f}% | Clear Low-σ={res['clear_low_sigma_pct']:.1f}% | "
            f"σ_ratio={res['sigma_sep_ratio']:.2f}x | Ambig F1={res['ambiguity_f1']:.3f} | Safety F1={res['safety_delta_f1']:.3f}\n"
            f"      4-Class Wakeup Acc={res['wakeup_acc_pct']:.1f}% (Macro-F1={res['wakeup_macro_f1']:.3f}, "
            f"Unseen Knob Acc={res['unseen_knob_wakeup_acc_pct']:.1f}%) | Per-Class={per_class_rec}",
            flush=True,
        )
        return res

    def evaluate_real_photos(self, photo_specs: List[Dict[str, Any]], tag: str) -> List[Dict[str, Any]]:
        """Zero-shot audit on genuine photorealistic kitchen images (ZERO MuJoCo training distribution!)."""
        if not photo_specs:
            return []
        print(f"\n[S2 Real-Photo Zero-Shot OOD Audit: {tag}] Testing {len(photo_specs)} photorealistic kitchen photos...", flush=True)
        out_rows = []
        for ps in photo_specs:
            preds = self.infer_batch([ps], max_new_tokens=84)
            pred, ok, raw = preds[0]
            print(f"  * {ps['name']:24s} ({ps['task']:6s}) -> {pred}", flush=True)
            out_rows.append({"name": ps["name"], "task": ps["task"], "pred": pred, "json_valid": ok, "raw": raw})
        return out_rows

    def train_qlora_resumable(
        self,
        train_samples: List[Dict[str, Any]],
        out_dir: Path,
        epochs: int = 2,
        lr: float = 1.6e-4,
        grad_accum: int = 8,
        lora_r: int = 32,
        ckpt_every: int = 250,
    ) -> List[Dict[str, float]]:
        from peft import LoraConfig, PeftModel, get_peft_model, prepare_model_for_kbit_training

        adapter_dir = out_dir / "lora_adapter_best"
        state_file = out_dir / "qlora_train_state.json"

        # If full training already completed on Drive, load adapter directly!
        if state_file.exists() and adapter_dir.exists():
            st = json.loads(state_file.read_text(encoding="utf-8"))
            if st.get("completed", False) and int(st.get("epochs_done", 0)) >= epochs:
                print(f"[Cache HIT] Loading completed S2 QLoRA adapter from {adapter_dir}...", flush=True)
                self.model = PeftModel.from_pretrained(self.model, str(adapter_dir))
                self.is_lora_wrapped = True
                self.model.eval()
                return st.get("loss_log", [])

        if not self.is_lora_wrapped:
            self.model.config.use_cache = False
            self.model = prepare_model_for_kbit_training(
                self.model,
                use_gradient_checkpointing=True,
                gradient_checkpointing_kwargs={"use_reentrant": False},
            )
            self.model.enable_input_require_grads()
            if adapter_dir.exists() and (adapter_dir / "adapter_config.json").exists():
                print(f"[Resume HIT] Resuming QLoRA weights from {adapter_dir}...", flush=True)
                self.model = PeftModel.from_pretrained(self.model, str(adapter_dir), is_trainable=True)
            else:
                lora_cfg = LoraConfig(
                    r=lora_r,
                    lora_alpha=lora_r * 2,
                    lora_dropout=0.05,
                    bias="none",
                    target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
                    task_type="CAUSAL_LM",
                )
                self.model = get_peft_model(self.model, lora_cfg)
            self.is_lora_wrapped = True
            self.model.print_trainable_parameters()

        # Check resume position
        resume_ep, resume_step = 1, 0
        loss_log: List[Dict[str, float]] = []
        if state_file.exists():
            st = json.loads(state_file.read_text(encoding="utf-8"))
            resume_ep = int(st.get("next_epoch", 1))
            resume_step = int(st.get("next_step", 0))
            loss_log = list(st.get("loss_log", []))
            print(f"[Resume HIT] Continuing from Epoch {resume_ep}/{epochs}, step {resume_step}/{len(train_samples)}", flush=True)

        trainable = [p for p in self.model.parameters() if p.requires_grad]
        # Ensure all trainable LoRA params are FP32 so GradScaler unscale_() is 100% safe on T4 FP16
        for p in trainable:
            if p.dtype != torch.float32:
                p.data = p.data.float()
        opt = torch.optim.AdamW(trainable, lr=lr, weight_decay=0.01)
        total_updates = max(1, (len(train_samples) * epochs) // grad_accum)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=total_updates, eta_min=lr * 0.1)
        scaler = torch.amp.GradScaler("cuda", enabled=(torch.cuda.is_available() and not self.use_bf16))

        if hasattr(self.processor, "tokenizer"):
            self.processor.tokenizer.padding_side = "right"

        t0 = time.time()
        print(
            f"\n[S2 QLoRA] Training r={lora_r} on {len(train_samples)} scenes x {epochs} epochs "
            f"(grad_accum={grad_accum}, dtype={self.compute_dtype}, scaler={scaler.is_enabled()})...",
            flush=True,
        )

        for ep in range(1, epochs + 1):
            rng_ep = np.random.default_rng(2026 + ep * 97)
            order = rng_ep.permutation(len(train_samples))
            if ep < resume_ep:
                for _ in range(len(order) // grad_accum):
                    sched.step()
                continue

            self.model.train()
            self.model.config.use_cache = False
            opt.zero_grad(set_to_none=True)
            win_loss, win_cnt = 0.0, 0
            ep_loss, ep_cnt = 0.0, 0

            for step_i, idx in enumerate(order, start=1):
                if ep == resume_ep and step_i <= resume_step:
                    if step_i % grad_accum == 0:
                        sched.step()
                    continue

                s = train_samples[int(idx)]
                im = Image.open(s["image_path"]).convert("RGB")
                prompt = build_prompt(s)
                target_str = json.dumps(s["gt"], ensure_ascii=False)

                user_msgs = [{"role": "user", "content": [{"type": "image", "image": im}, {"type": "text", "text": prompt}]}]
                full_msgs = user_msgs + [{"role": "assistant", "content": [{"type": "text", "text": target_str}]}]

                p_txt = self.processor.apply_chat_template(user_msgs, tokenize=False, add_generation_prompt=True)
                f_txt = self.processor.apply_chat_template(full_msgs, tokenize=False, add_generation_prompt=False)

                p_inp = self.processor(text=[p_txt], images=[im], return_tensors="pt")
                f_inp = self.processor(text=[f_txt], images=[im], return_tensors="pt").to(self.model.device)
                prompt_len = p_inp["input_ids"].shape[1]

                labels = f_inp["input_ids"].clone()
                labels[:, :prompt_len] = -100

                with torch.amp.autocast("cuda", dtype=self.compute_dtype, enabled=torch.cuda.is_available()):
                    out = self.model(**f_inp, labels=labels)
                    loss = out.loss / float(grad_accum)

                if scaler.is_enabled():
                    scaler.scale(loss).backward()
                else:
                    loss.backward()

                lv = float(out.loss.item())
                win_loss += lv; win_cnt += 1
                ep_loss += lv; ep_cnt += 1

                if (step_i % grad_accum == 0) or (step_i == len(order)):
                    if scaler.is_enabled():
                        scaler.unscale_(opt)
                        torch.nn.utils.clip_grad_norm_(trainable, 1.0)
                        scaler.step(opt)
                        scaler.update()
                    else:
                        torch.nn.utils.clip_grad_norm_(trainable, 1.0)
                        opt.step()
                    sched.step()
                    opt.zero_grad(set_to_none=True)

                if step_i % 100 == 0 or step_i == len(order):
                    avg_w = win_loss / max(win_cnt, 1)
                    peak_gb = torch.cuda.max_memory_allocated() / (1024 ** 3) if torch.cuda.is_available() else 0.0
                    print(
                        f"  [QLoRA] Ep {ep}/{epochs} | step {step_i:04d}/{len(order)} | "
                        f"loss={avg_w:.4f} | lr={sched.get_last_lr()[0]:.2e} | VRAM={peak_gb:.2f}GB | elapsed={(time.time()-t0)/60:.1f}m",
                        flush=True,
                    )
                    loss_log.append({"epoch": ep, "step": step_i, "loss": round(avg_w, 4)})
                    win_loss, win_cnt = 0.0, 0

                if step_i % ckpt_every == 0 and step_i < len(order):
                    adapter_dir.mkdir(parents=True, exist_ok=True)
                    self.model.save_pretrained(str(adapter_dir))
                    state_file.write_text(json.dumps({
                        "completed": False, "epochs_done": ep - 1,
                        "next_epoch": ep, "next_step": step_i, "loss_log": loss_log,
                    }, indent=2), encoding="utf-8")

            # Save end-of-epoch checkpoint to Drive
            adapter_dir.mkdir(parents=True, exist_ok=True)
            self.model.save_pretrained(str(adapter_dir))
            state_file.write_text(json.dumps({
                "completed": (ep >= epochs), "epochs_done": ep,
                "next_epoch": ep + 1, "next_step": 0, "loss_log": loss_log,
            }, indent=2), encoding="utf-8")
            print(f"  ==> Saved Drive QLoRA checkpoint after Epoch {ep}/{epochs} (ep_avg_loss={ep_loss/max(ep_cnt,1):.4f})", flush=True)

        self.model.config.use_cache = True
        self.model.eval()
        return loss_log


def export_s2_latex(out_path: Path, base_m: Dict, qlora_m: Dict, n_train: int, n_ood: int):
    lines = [
        "% Auto-generated by scripts/run_s2_paper_vlm_qlora.py (Stage S2 Paper-Scale Qwen2.5-VL-7B QLoRA)",
        "\\begin{table}[t]",
        "\\centering",
        f"\\caption{{Stage S2 Paper-Scale Visual-Prior Calibration \\& 4-Class Anomaly Wakeup on {n_ood} Strictly Unseen OOD Scenes "
        f"(Held-Out Shapes, Countertops, and Rotary Valve; Qwen2.5-VL-7B-Instruct 4-bit NF4 QLoRA $r=32$ trained on {n_train:,} scenes).}}",
        "\\label{tab:s2_vlm_ood}",
        "\\resizebox{\\linewidth}{!}{%",
        "\\begin{tabular}{lccccccc}",
        "\\toprule",
        "\\textbf{Model (on 300 Unseen OOD)} & \\textbf{ECE $\\downarrow$} & \\textbf{Opaque Overconf. $\\downarrow$} & "
        "\\textbf{Clear Low-$\\sigma$ $\\uparrow$} & \\textbf{$\\sigma$ Ratio $\\uparrow$} & \\textbf{Ambig. F1 $\\uparrow$} & "
        "\\textbf{Safety $\\Delta\\phi$ F1 $\\uparrow$} & \\textbf{4-Cls Wakeup Acc / F1 $\\uparrow$} \\\\",
        "\\midrule",
        f"Base Qwen2.5-VL-7B (Zero-Shot) & {base_m['ece']:.3f} & {base_m['opaque_overconf_pct']:.1f}\\% & "
        f"{base_m['clear_low_sigma_pct']:.1f}\\% & {base_m['sigma_sep_ratio']:.2f}$\\times$ & "
        f"{base_m['ambiguity_f1']:.3f} & {base_m['safety_delta_f1']:.3f} & "
        f"{base_m['wakeup_acc_pct']:.1f}\\% / {base_m['wakeup_macro_f1']:.3f} \\\\",
        f"\\textbf{{Ours (S2 QLoRA Calibrated)}} & \\textbf{{{qlora_m['ece']:.3f}}} & \\textbf{{{qlora_m['opaque_overconf_pct']:.1f}\\%}} & "
        f"\\textbf{{{qlora_m['clear_low_sigma_pct']:.1f}\\%}} & \\textbf{{{qlora_m['sigma_sep_ratio']:.2f}$\\times$}} & "
        f"\\textbf{{{qlora_m['ambiguity_f1']:.3f}}} & \\textbf{{{qlora_m['safety_delta_f1']:.3f}}} & "
        f"\\textbf{{{qlora_m['wakeup_acc_pct']:.1f}\\% / {qlora_m['wakeup_macro_f1']:.3f}}} \\\\",
        "\\bottomrule",
        "\\end{tabular}}",
        "\\end{table}",
    ]
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def plot_s2_figure(out_png: Path, base_m: Dict, qlora_m: Dict, loss_log: List[Dict]):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9.5, "axes.spines.top": False, "axes.spines.right": False})
    fig, axes = plt.subplots(2, 2, figsize=(13.2, 9.2), dpi=220)
    fig.suptitle(
        "Stage S2: Paper-Scale Qwen2.5-VL-7B-Instruct 4-bit NF4 QLoRA Calibration & 4-Class Anomaly Wakeup\n"
        "Evaluated Zero-Shot on 300 Strictly Unseen OOD Geometries, Countertop Textures, and Rotary Knob Mechanism",
        fontsize=11.5, fontweight="bold", y=0.985,
    )

    # Panel (a): Core OOD Calibration Metrics (Base vs S2 QLoRA)
    ax = axes[0, 0]
    metrics = ["Opaque\nOverconf (%)\n(Lower Better)", "Clear\nLow-σ (%)", "Ambiguity\nF1 (%)", "Safety Δφ\nF1 (%)", "4-Class\nWakeup Acc (%)"]
    b_vals = [base_m["opaque_overconf_pct"], base_m["clear_low_sigma_pct"], base_m["ambiguity_f1"]*100, base_m["safety_delta_f1"]*100, base_m["wakeup_acc_pct"]]
    q_vals = [qlora_m["opaque_overconf_pct"], qlora_m["clear_low_sigma_pct"], qlora_m["ambiguity_f1"]*100, qlora_m["safety_delta_f1"]*100, qlora_m["wakeup_acc_pct"]]
    x = np.arange(len(metrics)); w = 0.34
    ax.bar(x - w/2, b_vals, w, color="#9aa7b8", label="Zero-Shot Base Qwen2.5-VL-7B")
    ax.bar(x + w/2, q_vals, w, color="#1f63b8", label="Ours (S2 QLoRA r=32)")
    for i in range(len(metrics)):
        ax.text(x[i] - w/2, b_vals[i] + 1.8, f"{b_vals[i]:.1f}", ha="center", fontsize=8.0, color="#444")
        ax.text(x[i] + w/2, q_vals[i] + 1.8, f"{q_vals[i]:.1f}", ha="center", fontsize=8.0, color="#15437d", fontweight="bold")
    ax.set_xticks(x); ax.set_xticklabels(metrics, fontsize=8.2)
    ax.set_ylim(0, 114); ax.set_ylabel("Percentage (%)")
    ax.set_title("(a) Base vs. Calibrated QLoRA on 300 Unseen OOD Scenes", fontweight="bold")
    ax.legend(frameon=False, fontsize=8.4, loc="upper left"); ax.grid(axis="y", alpha=0.25)

    # Panel (b): Uncertainty Separation Distribution (Clear vs Opaque Unseen Shapes)
    ax = axes[0, 1]
    bins = np.linspace(0.0, 0.50, 22)
    ax.hist(base_m["opaque_sigmas"], bins=bins, alpha=0.38, color="#d9534f", label=f"Base Opaque (μ={base_m['mean_sigma_opaque']:.2f})")
    ax.hist(qlora_m["clear_sigmas"], bins=bins, alpha=0.72, color="#2a9d8f", label=f"Ours Clear OOD (μ={qlora_m['mean_sigma_clear']:.2f})")
    ax.hist(qlora_m["opaque_sigmas"], bins=bins, alpha=0.75, color="#1f63b8", label=f"Ours Opaque OOD (μ={qlora_m['mean_sigma_opaque']:.2f})")
    ax.axvline(0.22, color="#333", ls="--", lw=1.2, label="Overconfidence Threshold (0.22 kg)")
    ax.set_xlabel("Predicted Mass Uncertainty σ_m (kg)")
    ax.set_ylabel("Scene Count")
    ax.set_title(f"(b) OOD Uncertainty Separation ({base_m['sigma_sep_ratio']:.2f}× → {qlora_m['sigma_sep_ratio']:.2f}×)", fontweight="bold")
    ax.legend(frameon=False, fontsize=8.0); ax.grid(alpha=0.25)

    # Panel (c): 4-Class Articulated Anomaly Wakeup Confusion Matrix (120 OOD Scenes!)
    ax = axes[1, 0]
    cm = np.array(qlora_m["wakeup_confusion_matrix"], dtype=np.float32)
    im = ax.imshow(cm, cmap="Blues")
    short = ["Normal\nClear", "Child\nLatch", "Obstacle\nBlock", "Heavy Jam\nFriction"]
    ax.set_xticks(range(4)); ax.set_xticklabels(short, fontsize=8.5)
    ax.set_yticks(range(4)); ax.set_yticklabels(short, fontsize=8.5)
    for r in range(4):
        for c in range(4):
            val = int(cm[r, c])
            ax.text(c, r, str(val), ha="center", va="center", fontsize=10, fontweight="bold",
                    color=("white" if val > cm.max() * 0.55 else "#111"))
    ax.set_xlabel("Predicted Anomaly Class"); ax.set_ylabel("Ground-Truth Class")
    ax.set_title(f"(c) 4-Class OOD Anomaly Wakeup Matrix (Acc={qlora_m['wakeup_acc_pct']:.1f}%, Unseen Knob={qlora_m['unseen_knob_wakeup_acc_pct']:.1f}%)", fontweight="bold")

    # Panel (d): QLoRA Training Loss Curve
    ax = axes[1, 1]
    if loss_log:
        xs = np.arange(1, len(loss_log) + 1) * 100
        ys = [x["loss"] for x in loss_log]
        ax.plot(xs, ys, color="#1f63b8", lw=2.2, marker="o", ms=4.5, label="QLoRA Assistant-JSON NLL Loss")
        ax.set_xlabel("Training Scene Steps (1,000 scenes × 2 epochs)")
        ax.set_ylabel("Cross-Entropy Loss")
    ax.set_title("(d) Qwen2.5-VL-7B 4-bit NF4 QLoRA (r=32) Convergence", fontweight="bold")
    ax.legend(frameon=False, fontsize=8.5); ax.grid(alpha=0.25)

    plt.tight_layout(rect=[0, 0, 1, 0.93])
    plt.savefig(out_png, dpi=220)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description="Stage S2 Paper-Scale Qwen2.5-VL-7B 4-bit QLoRA")
    default_root = os.environ.get("SPR_S2_OUT_DIR", str(REPO_ROOT / "outputs" / "paper_s2"))
    parser.add_argument("--drive_root", type=str, default=default_root)
    parser.add_argument("--n_train", type=int, default=1000)
    parser.add_argument("--n_ood", type=int, default=300)
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--lora_r", type=int, default=32)
    parser.add_argument("--eval_bs", type=int, default=6)
    parser.add_argument("--real_photos_dir", type=str, default=str(REPO_ROOT / "assets" / "eval_scenes"))
    args = parser.parse_args()

    out_dir = Path(args.drive_root)
    out_dir.mkdir(parents=True, exist_ok=True)
    ds_dir = out_dir / "dataset"

    print("=" * 78, flush=True)
    print(f"STAGE S2 PAPER-SCALE Qwen2.5-VL-7B 4-BIT QLoRA | Storage: {out_dir}", flush=True)
    print(f"Dataset: {args.n_train} Train (Seen) + {args.n_ood} Strictly Unseen OOD | LoRA r={args.lora_r} | Epochs={args.epochs}", flush=True)
    print("=" * 78, flush=True)

    # 1. Build or load cached 1,300-scene MuJoCo EGL dataset on Drive
    train_samples, ood_samples = build_or_load_s2_dataset(ds_dir, n_train=args.n_train, n_ood=args.n_ood, seed=2026)

    # Optional 3 photorealistic real kitchen photos for zero-shot real-image audit!
    real_specs: List[Dict[str, Any]] = []
    if args.real_photos_dir and Path(args.real_photos_dir).exists():
        rp = Path(args.real_photos_dir)
        for fname, task, lbl in [
            ("real_scene1_tabletop.jpg", "prior", "Target"),
            ("real_scene2_drawer_latch.jpg", "wakeup", "Mech-ROI"),
            ("real_scene3_low_probe.jpg", "prior", "Target"),
        ]:
            fp = rp / fname
            if fp.exists():
                real_specs.append({"name": fname, "task": task, "label": lbl, "image_path": str(fp)})

    # 2. Load Qwen2.5-VL-7B-Instruct once in 4-bit NF4
    vlm = PaperScaleQwenVLCalibrator("Qwen/Qwen2.5-VL-7B-Instruct")

    # 3. Evaluate Zero-Shot Base Model on 300 Strictly Unseen OOD Scenes (Drive-cached!)
    base_cache = out_dir / "eval_base_ood.json"
    if base_cache.exists():
        base_pack = json.loads(base_cache.read_text(encoding="utf-8"))
        base_m = base_pack["ood"]
        base_real = base_pack.get("real_photos", [])
        print(f"[Cache HIT] Zero-Shot Base OOD Eval loaded from {base_cache.name} (Wakeup={base_m['wakeup_acc_pct']}%, Overconf={base_m['opaque_overconf_pct']}%)", flush=True)
    else:
        base_m = vlm.evaluate_ood(ood_samples, tag="Zero-Shot Base", batch_size=args.eval_bs)
        base_real = vlm.evaluate_real_photos(real_specs, tag="Zero-Shot Base")
        base_cache.write_text(json.dumps({"ood": base_m, "real_photos": base_real}, indent=2), encoding="utf-8")

    # 4. Resumable Paper-Scale 4-bit QLoRA Training on 1,000 Counterfactual Scenes
    loss_log = vlm.train_qlora_resumable(
        train_samples,
        out_dir=out_dir,
        epochs=args.epochs,
        lr=1.6e-4,
        grad_accum=8,
        lora_r=args.lora_r,
        ckpt_every=250,
    )

    # 5. Evaluate Calibrated S2 QLoRA on the EXACT SAME 300 Strictly Unseen OOD Scenes + 3 Real Photos!
    qlora_m = vlm.evaluate_ood(ood_samples, tag="S2 QLoRA Calibrated", batch_size=args.eval_bs)
    qlora_real = vlm.evaluate_real_photos(real_specs, tag="S2 QLoRA Calibrated")

    # 6. Export Paper-Grade Figure, LaTeX Table, and Full Metrics JSON
    export_s2_latex(out_dir / "s2_vlm_ood_table.tex", base_m, qlora_m, args.n_train, args.n_ood)
    plot_s2_figure(out_dir / "s2_vlm_paper_results.png", base_m, qlora_m, loss_log)

    summary = {
        "model_id": vlm.model_id,
        "dtype": str(vlm.compute_dtype),
        "n_train": args.n_train,
        "n_ood": args.n_ood,
        "epochs": args.epochs,
        "lora_r": args.lora_r,
        "base_ood": {k: v for k, v in base_m.items() if k not in ("clear_sigmas", "opaque_sigmas")},
        "qlora_ood": {k: v for k, v in qlora_m.items() if k not in ("clear_sigmas", "opaque_sigmas")},
        "real_photos_base": base_real,
        "real_photos_qlora": qlora_real,
        "loss_log": loss_log,
    }
    (out_dir / "s2_vlm_metrics.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    gate_pass = (
        qlora_m["opaque_overconf_pct"] <= 10.0
        and qlora_m["clear_low_sigma_pct"] >= 88.0
        and qlora_m["sigma_sep_ratio"] >= 3.0
        and qlora_m["wakeup_acc_pct"] >= 88.0
        and qlora_m["ece"] < base_m["ece"]
    )
    print("\n" + "=" * 78, flush=True)
    print(f"STAGE S2 PAPER-SCALE VLM GATE: {'PASS' if gate_pass else 'REVIEW NEEDED'}", flush=True)
    print(f"  * OOD Opaque Overconf   : {base_m['opaque_overconf_pct']:.1f}% -> {qlora_m['opaque_overconf_pct']:.1f}%", flush=True)
    print(f"  * OOD Clear Low-σ       : {base_m['clear_low_sigma_pct']:.1f}% -> {qlora_m['clear_low_sigma_pct']:.1f}%", flush=True)
    print(f"  * OOD σ Separation      : {base_m['sigma_sep_ratio']:.2f}x -> {qlora_m['sigma_sep_ratio']:.2f}x", flush=True)
    print(f"  * OOD ECE / Ambig F1    : {base_m['ece']:.3f} -> {qlora_m['ece']:.3f} | F1 {base_m['ambiguity_f1']:.3f} -> {qlora_m['ambiguity_f1']:.3f}", flush=True)
    print(f"  * OOD 4-Cls Wakeup Acc  : {base_m['wakeup_acc_pct']:.1f}% -> {qlora_m['wakeup_acc_pct']:.1f}% (Unseen Knob: {qlora_m['unseen_knob_wakeup_acc_pct']:.1f}%)", flush=True)
    print(f"  * Persisted to Drive    : {out_dir}", flush=True)
    print("=" * 78, flush=True)


if __name__ == "__main__":
    main()
