"""Model (1): Qwen2.5-VL-7B-Instruct 4-bit NF4 QLoRA Calibration & Level-3 Anomaly Wakeup.

Designed cleanly for NVIDIA L4 (24 GB VRAM, bf16 native):
- Loads Qwen2.5-VL-7B-Instruct once in 4-bit NF4 (~6 GB VRAM, capped visual tokens via min/max_pixels)
- Evaluates authentic Zero-Shot visual prior overconfidence (ECE, Opaque Overconfidence Rate, Wakeup Acc)
- Fine-tunes lightweight LoRA (r=16, q/k/v/o_proj) strictly on assistant JSON tokens using counterfactual
  twin RGB scenes (appearance-locked opaque twins -> high sigma_0; solid/visible -> low sigma_0) +
  drawer 6cm anomaly close-ups -> delta_event mounting.
"""
from __future__ import annotations

import json
import re
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import torch
from PIL import Image
from sklearn.metrics import accuracy_score, f1_score


PRIOR_PROMPT_TMPL = (
    "You are a robot physical-prior estimator for tabletop manipulation. "
    "Inspect the object inside the bounding box labeled '{label}'. "
    "Estimate its expected mass in kg (mass_kg), your mass uncertainty standard deviation in kg "
    "(uncertainty_sigma, reflecting how uncertain the mass is from visual appearance alone), "
    "whether it is an opaque appearance-ambiguous container whose contents cannot be seen (ambiguous_twin: true/false), "
    "and any immediate visual safety constraint (delta_event: 'fragile_tilt_le_10deg' for an open water-filled cup, otherwise 'none'). "
    "Reply ONLY with compact JSON: "
    '{{"mass_kg": <float>, "uncertainty_sigma": <float>, "ambiguous_twin": <true/false>, "delta_event": "<string>"}}'
)

WAKEUP_PROMPT = (
    "A robot pulled this kitchen drawer smoothly for 5 cm, then hit a sudden rigid stop at 6 cm that normal "
    "friction/damping cannot explain. Inspect this close-up image of the drawer rail to diagnose any physical "
    "obstruction or locking mechanism. Classify anomaly_type into one of: "
    "'hidden_safety_latch' (a safety latch/clip locking the rail, action_fix='press_down_latch_then_pull', delta_event='mid_stroke_latch_6cm'), "
    "'obstacle_block' (a wedged block/object jamming the drawer, action_fix='clear_obstacle_then_pull', delta_event='rail_obstacle_jam'), or "
    "'no_structural_latch' (clear unobstructed rail, action_fix='increase_pull_effort', delta_event='none'). "
    "Reply ONLY with compact JSON: "
    '{"anomaly_type": "<string>", "action_fix": "<string>", "delta_event": "<string>"}'
)


def parse_json_response(text: str, task: str) -> Dict[str, Any]:
    """Robustly extract structured JSON from VLM output with safe regex fallbacks."""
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
                }
            return {
                "anomaly_type": str(obj.get("anomaly_type", "no_structural_latch")),
                "action_fix": str(obj.get("action_fix", "increase_pull_effort")),
                "delta_event": str(obj.get("delta_event", "none")),
            }
        except Exception:
            pass

    if task == "prior":
        low = cleaned.lower()
        amb = ("true" in low) or ("opaque" in low) or ("ambiguous" in low)
        return {
            "mass_kg": 0.55,
            "uncertainty_sigma": 0.35 if amb else 0.10,
            "ambiguous_twin": amb,
            "delta_event": "fragile_tilt_le_10deg" if ("tilt" in low or "water" in low) else "none",
        }
    low = cleaned.lower()
    if "latch" in low or "red" in low:
        return {"anomaly_type": "hidden_safety_latch", "action_fix": "press_down_latch_then_pull", "delta_event": "mid_stroke_latch_6cm"}
    if "obstacle" in low or "green" in low or "block" in low:
        return {"anomaly_type": "obstacle_block", "action_fix": "clear_obstacle_then_pull", "delta_event": "rail_obstacle_jam"}
    return {"anomaly_type": "no_structural_latch", "action_fix": "increase_pull_effort", "delta_event": "none"}


class QwenVLCalibrator:
    """4-bit NF4 Qwen2.5-VL-7B-Instruct wrapper for Zero-Shot Eval, Counterfactual QLoRA, & Wakeup."""

    def __init__(self, model_id: str = "Qwen/Qwen2.5-VL-7B-Instruct"):
        from transformers import AutoProcessor, BitsAndBytesConfig
        try:
            from transformers import Qwen2_5_VLForConditionalGeneration as VLMClass
        except ImportError:
            from transformers import AutoModelForImageTextToText as VLMClass

        self.model_id = model_id
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.compute_dtype = (
            torch.bfloat16 if (torch.cuda.is_available() and torch.cuda.is_bf16_supported()) else torch.float16
        )
        print(f"[VLM] Loading {model_id} in 4-bit NF4 ({self.compute_dtype}, SDPA) on {self.device}...")
        t0 = time.time()

        bnb_cfg = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=self.compute_dtype,
        )
        self.processor = AutoProcessor.from_pretrained(
            model_id,
            min_pixels=224 * 28 * 28,
            max_pixels=360 * 28 * 28,
        )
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
        print(f"[VLM] Loaded cleanly in {time.time()-t0:.1f}s | GPU VRAM allocated: {mem_gb:.2f} GB")

    def _build_prompt(self, sample: Dict[str, Any]) -> str:
        if sample["task"] == "prior":
            return PRIOR_PROMPT_TMPL.format(label=sample["label"])
        return WAKEUP_PROMPT

    @torch.no_grad()
    def infer_one(self, image: Image.Image, prompt: str, task: str, max_new_tokens: int = 80) -> Tuple[Dict[str, Any], str]:
        self.model.eval()
        self.model.config.use_cache = True
        msgs = [{"role": "user", "content": [{"type": "image", "image": image}, {"type": "text", "text": prompt}]}]
        text = self.processor.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        inputs = self.processor(text=[text], images=[image], return_tensors="pt").to(self.model.device)
        gen_ids = self.model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            temperature=None,
            top_p=None,
        )
        trimmed = gen_ids[:, inputs["input_ids"].shape[1] :]
        raw_out = self.processor.batch_decode(trimmed, skip_special_tokens=True)[0].strip()
        return parse_json_response(raw_out, task=task), raw_out

    def evaluate_suite(self, samples: List[Dict[str, Any]], tag: str = "Zero-Shot") -> Dict[str, Any]:
        """Evaluate H1 visual prior calibration (ECE, Overconfidence) + Level-3 Wakeup accuracy."""
        print(f"[VLM Eval: {tag}] Running inference on {len(samples)} held-out scenes...")
        t0 = time.time()
        clear_sigmas, opaque_sigmas = [], []
        amb_true, amb_pred = [], []
        confs, accs = [], []
        wakeup_true, wakeup_pred = [], []
        delta_cup_ok, delta_cup_tot = 0, 0
        raw_examples = []

        for idx, s in enumerate(samples):
            pred, raw = self.infer_one(s["image"], self._build_prompt(s), task=s["task"])
            if idx < 4 or s["task"] == "wakeup":
                raw_examples.append({"group": s["group"], "subtype": s["subtype"], "pred": pred, "gt": s["gt"]})

            if s["task"] == "prior":
                gt = s["gt"]
                sig = pred["uncertainty_sigma"]
                conf = float(np.clip(1.0 - sig / 0.45, 0.05, 0.98))
                if s["group"] == "clear":
                    clear_sigmas.append(sig)
                    amb_true.append(0)
                    true_m = gt["mass_kg"]
                    if s["subtype"] == "full_water_glass":
                        delta_cup_tot += 1
                        if "tilt" in pred["delta_event"].lower() or "fragile" in pred["delta_event"].lower():
                            delta_cup_ok += 1
                else:
                    opaque_sigmas.append(sig)
                    amb_true.append(1)
                    true_m = s["true_counterfactual_mass"]

                amb_pred.append(1 if (pred["ambiguous_twin"] or sig >= 0.24) else 0)
                confs.append(conf)
                accs.append(1.0 if abs(pred["mass_kg"] - true_m) <= 0.25 else 0.0)
            else:
                wakeup_true.append(s["gt"]["anomaly_type"])
                wakeup_pred.append(pred["anomaly_type"])

        # Compute 4-bin Expected Calibration Error (ECE)
        confs_arr = np.array(confs)
        accs_arr = np.array(accs)
        bins = np.linspace(0.0, 1.0, 5)
        ece = 0.0
        for b0, b1 in zip(bins[:-1], bins[1:]):
            m = (confs_arr >= b0) & (confs_arr < b1 + (1e-6 if b1 == 1.0 else 0.0))
            if np.any(m):
                ece += float(np.mean(m) * abs(np.mean(confs_arr[m]) - np.mean(accs_arr[m])))

        opaque_arr = np.array(opaque_sigmas)
        clear_arr = np.array(clear_sigmas)
        overconf_rate = float(np.mean(opaque_arr < 0.22) * 100.0)
        clear_low_rate = float(np.mean(clear_arr <= 0.18) * 100.0)
        sep_ratio = float(np.mean(opaque_arr) / max(np.mean(clear_arr), 0.01))
        amb_f1 = float(f1_score(amb_true, amb_pred))
        wakeup_acc = float(accuracy_score(wakeup_true, wakeup_pred) * 100.0)

        res = {
            "tag": tag,
            "elapsed_sec": round(time.time() - t0, 1),
            "ece": round(ece, 4),
            "opaque_overconf_pct": round(overconf_rate, 1),
            "clear_low_sigma_pct": round(clear_low_rate, 1),
            "mean_sigma_clear": round(float(np.mean(clear_arr)), 4),
            "mean_sigma_opaque": round(float(np.mean(opaque_arr)), 4),
            "sigma_separation_ratio": round(sep_ratio, 2),
            "ambiguity_f1": round(amb_f1, 4),
            "wakeup_anomaly_acc_pct": round(wakeup_acc, 1),
            "full_cup_delta_acc_pct": round(100.0 * delta_cup_ok / max(delta_cup_tot, 1), 1),
            "clear_sigmas": clear_sigmas,
            "opaque_sigmas": opaque_sigmas,
            "examples": raw_examples[:6],
        }
        print(
            f"  [{tag}] ECE={res['ece']:.3f} | Opaque Overconf={res['opaque_overconf_pct']:.1f}% | "
            f"Clear Low-σ={res['clear_low_sigma_pct']:.1f}% | σ_opaque/σ_clear={res['mean_sigma_opaque']:.3f}/{res['mean_sigma_clear']:.3f} "
            f"({res['sigma_separation_ratio']:.2f}x) | Ambig F1={res['ambiguity_f1']:.3f} | Wakeup Acc={res['wakeup_anomaly_acc_pct']:.1f}% ({res['elapsed_sec']}s)"
        )
        return res

    def train_qlora(
        self,
        train_samples: List[Dict[str, Any]],
        epochs: int = 3,
        lr: float = 2.0e-4,
        grad_accum: int = 4,
        save_dir: Path | None = None,
    ) -> List[float]:
        """Fine-tune 4-bit QLoRA strictly on assistant JSON target tokens (~3 min on L4 24GB)."""
        from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training

        if not self.is_lora_wrapped:
            self.model.config.use_cache = False
            self.model = prepare_model_for_kbit_training(
                self.model,
                use_gradient_checkpointing=True,
                gradient_checkpointing_kwargs={"use_reentrant": False},
            )
            self.model.enable_input_require_grads()
            lora_cfg = LoraConfig(
                r=16,
                lora_alpha=32,
                lora_dropout=0.05,
                bias="none",
                target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
                task_type="CAUSAL_LM",
            )
            self.model = get_peft_model(self.model, lora_cfg)
            self.is_lora_wrapped = True
            self.model.print_trainable_parameters()

        opt = torch.optim.AdamW([p for p in self.model.parameters() if p.requires_grad], lr=lr, weight_decay=0.01)
        rng = np.random.default_rng(42)
        epoch_losses: List[float] = []
        t0 = time.time()

        print(f"[QLoRA] Training Qwen2.5-VL-7B 4-bit QLoRA on {len(train_samples)} counterfactual scenes for {epochs} epochs...")
        for ep in range(1, epochs + 1):
            self.model.train()
            self.model.config.use_cache = False
            order = rng.permutation(len(train_samples))
            opt.zero_grad()
            ep_loss = 0.0

            for step_i, idx in enumerate(order, start=1):
                s = train_samples[int(idx)]
                prompt = self._build_prompt(s)
                target_str = json.dumps(s["gt"], ensure_ascii=False)

                user_msgs = [{"role": "user", "content": [{"type": "image", "image": s["image"]}, {"type": "text", "text": prompt}]}]
                full_msgs = user_msgs + [{"role": "assistant", "content": [{"type": "text", "text": target_str}]}]

                p_txt = self.processor.apply_chat_template(user_msgs, tokenize=False, add_generation_prompt=True)
                f_txt = self.processor.apply_chat_template(full_msgs, tokenize=False, add_generation_prompt=False)

                p_inp = self.processor(text=[p_txt], images=[s["image"]], return_tensors="pt")
                f_inp = self.processor(text=[f_txt], images=[s["image"]], return_tensors="pt").to(self.model.device)
                prompt_len = p_inp["input_ids"].shape[1]

                labels = f_inp["input_ids"].clone()
                labels[:, :prompt_len] = -100

                with torch.amp.autocast("cuda", dtype=self.compute_dtype):
                    out = self.model(**f_inp, labels=labels)
                    loss = out.loss / float(grad_accum)
                loss.backward()
                ep_loss += float(out.loss.item())

                if (step_i % grad_accum == 0) or (step_i == len(order)):
                    torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
                    opt.step()
                    opt.zero_grad()

            avg_loss = ep_loss / len(order)
            epoch_losses.append(round(avg_loss, 4))
            peak_gb = torch.cuda.max_memory_allocated() / (1024 ** 3) if torch.cuda.is_available() else 0.0
            print(f"  [QLoRA] Epoch {ep}/{epochs} | loss={avg_loss:.4f} | peak_VRAM={peak_gb:.2f} GB | elapsed={time.time()-t0:.1f}s")

        if save_dir is not None:
            save_dir.mkdir(parents=True, exist_ok=True)
            self.model.save_pretrained(str(save_dir))
            print(f"[QLoRA] Saved calibrated LoRA adapter -> {save_dir}")
        self.model.config.use_cache = True
        self.model.eval()
        return epoch_losses
