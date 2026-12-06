"""ReST-RPO Sleep Trainer: Base-Anchored Expert Iteration (RFT) + Length-Normalized DPO."""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import time
from pathlib import Path
from typing import Any

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

import torch
import torch.nn.functional as F
from peft import LoraConfig, PeftModel, get_peft_model
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModelForCausalLM, AutoTokenizer, get_cosine_schedule_with_warmup


def resolve_local_hf_snapshot(model_id_or_path: str) -> str:
    """Resolve HF repo id like `Qwen/Qwen3-4B` to local HF hub snapshot directory when cached."""
    p = Path(model_id_or_path)
    if p.exists():
        return str(p.resolve())
    cache_dir = Path.home() / ".cache" / "huggingface" / "hub" / f"models--{model_id_or_path.replace('/', '--')}" / "snapshots"
    if cache_dir.is_dir():
        snaps = sorted(d for d in cache_dir.iterdir() if d.is_dir())
        if snaps:
            return str(snaps[-1].resolve())
    return model_id_or_path


def _encode_pair_seq(
    tokenizer: Any,
    prompt_ids: list[int],
    completion_text: str,
    max_length: int,
) -> tuple[list[int], list[int]]:
    eos_id = tokenizer.eos_token_id
    comp_ids: list[int] = tokenizer.encode(completion_text, add_special_tokens=False)
    if eos_id is not None:
        comp_ids = [*comp_ids, int(eos_id)]
    p_ids = prompt_ids
    if len(p_ids) + len(comp_ids) > max_length:
        keep_p = max(128, max_length - len(comp_ids))
        p_ids = p_ids[-keep_p:]
        comp_ids = comp_ids[: max_length - len(p_ids)]
    inp = p_ids + comp_ids
    lbl = ([-100] * len(p_ids)) + comp_ids
    return inp, lbl


class SleepPairDataset(Dataset):  # type: ignore[type-arg]
    """Dataset of `(chosen, optional rejected)` tokenized completion pairs."""

    def __init__(
        self,
        raw_pairs: list[dict[str, Any]],
        tokenizer: Any,
        *,
        max_length: int = 1664,
    ) -> None:
        self.items: list[dict[str, Any]] = []
        for idx, rec in enumerate(raw_pairs):
            msgs = [
                {"role": "system", "content": str(rec["system"])},
                {"role": "user", "content": str(rec["prompt"])},
            ]
            prompt_txt = tokenizer.apply_chat_template(
                msgs,
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=False,
            )
            p_ids: list[int] = tokenizer.encode(prompt_txt, add_special_tokens=False)
            c_inp, c_lbl = _encode_pair_seq(tokenizer, p_ids, str(rec["chosen"]), max_length)

            rej_str = str(rec.get("rejected") or "").strip()
            has_rej = bool(rej_str)
            if has_rej:
                r_inp, r_lbl = _encode_pair_seq(tokenizer, p_ids, rej_str, max_length)
            else:
                r_inp, r_lbl = [], []

            self.items.append(
                {
                    "idx": idx,
                    "weight": float(rec.get("weight", 1.0)),
                    "has_rej": has_rej,
                    "c_inp": c_inp,
                    "c_lbl": c_lbl,
                    "r_inp": r_inp,
                    "r_lbl": r_lbl,
                }
            )

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, i: int) -> dict[str, Any]:
        return self.items[i]


def _pad_seqs(seqs: list[list[int]], labels: list[list[int]], pad_id: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    bsz = len(seqs)
    max_len = max(len(s) for s in seqs)
    inp = torch.full((bsz, max_len), pad_id, dtype=torch.long)
    att = torch.zeros((bsz, max_len), dtype=torch.long)
    lbl = torch.full((bsz, max_len), -100, dtype=torch.long)
    for i, (s, l) in enumerate(zip(seqs, labels, strict=True)):
        n = len(s)
        inp[i, :n] = torch.tensor(s, dtype=torch.long)
        att[i, :n] = 1
        lbl[i, :n] = torch.tensor(l, dtype=torch.long)
    return inp, att, lbl


def _seq_mean_logprobs(
    model: Any,
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor,
    labels: torch.Tensor,
) -> torch.Tensor:
    """Memory-efficient per-sequence mean token log-probability via fused `F.cross_entropy`."""
    outputs = model(input_ids=input_ids, attention_mask=attention_mask)
    shift_logits = outputs.logits[:, :-1, :].contiguous()
    shift_labels = labels[:, 1:].contiguous()
    bsz, seq_len, vocab = shift_logits.shape
    tok_nll = F.cross_entropy(
        shift_logits.view(bsz * seq_len, vocab),
        shift_labels.view(bsz * seq_len),
        ignore_index=-100,
        reduction="none",
    ).view(bsz, seq_len)
    valid = (shift_labels != -100).float()
    counts = valid.sum(dim=-1).clamp(min=1.0)
    mean_lp = -(tok_nll * valid).sum(dim=-1) / counts
    return mean_lp


@torch.no_grad()
def _precompute_ref_margins(
    model: Any,
    ds: SleepPairDataset,
    pad_id: int,
    device: torch.device,
    batch_size: int = 4,
) -> tuple[dict[int, float], dict[int, float]]:
    model.eval()
    ref_c: dict[int, float] = {}
    ref_r: dict[int, float] = {}

    for start in range(0, len(ds), batch_size):
        chunk = [ds[i] for i in range(start, min(len(ds), start + batch_size))]
        c_inp, c_att, c_lbl = _pad_seqs([x["c_inp"] for x in chunk], [x["c_lbl"] for x in chunk], pad_id)
        with model.disable_adapter():
            c_lp = _seq_mean_logprobs(model, c_inp.to(device), c_att.to(device), c_lbl.to(device))
        for row_i, x in enumerate(chunk):
            ref_c[int(x["idx"])] = float(c_lp[row_i].detach().cpu().item())

        rej_chunk = [x for x in chunk if x["has_rej"]]
        if rej_chunk:
            r_inp, r_att, r_lbl = _pad_seqs([x["r_inp"] for x in rej_chunk], [x["r_lbl"] for x in rej_chunk], pad_id)
            with model.disable_adapter():
                r_lp = _seq_mean_logprobs(model, r_inp.to(device), r_att.to(device), r_lbl.to(device))
            for row_i, x in enumerate(rej_chunk):
                ref_r[int(x["idx"])] = float(r_lp[row_i].detach().cpu().item())

    return ref_c, ref_r


def run_rpo_sleep_training(
    *,
    base_model: str,
    pairs_jsonl: Path,
    output_dir: Path,
    init_adapter: Path | None = None,
    lora_r: int = 32,
    lora_alpha: int = 64,
    lr: float = 1.0e-4,
    beta_dpo: float = 2.5,
    sft_weight: float = 0.45,
    epochs: int = 3,
    batch_size: int = 2,
    grad_accum: int = 2,
    max_opt_steps: int = 110,
    seed: int = 42,
) -> dict[str, Any]:
    """Train LoRA via ReST-RPO (`sft_weight * NLL(y_win) + (1 - sft_weight) * SimDPO(y_win, y_lose; pi_base)`)."""
    t0 = time.perf_counter()
    random.seed(seed)
    torch.manual_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    raw_pairs = [
        json.loads(line)
        for line in pairs_jsonl.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if not raw_pairs:
        raise RuntimeError(f"No training pairs in {pairs_jsonl}")

    resolved_model = resolve_local_hf_snapshot(base_model)
    tokenizer = AutoTokenizer.from_pretrained(resolved_model, local_files_only=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id
    pad_id = int(tokenizer.pad_token_id)

    ds = SleepPairDataset(raw_pairs, tokenizer)
    backbone = AutoModelForCausalLM.from_pretrained(
        resolved_model,
        torch_dtype=torch.bfloat16,
        device_map={"": 0} if torch.cuda.is_available() else None,
        attn_implementation="sdpa",
        local_files_only=True,
    )
    backbone.gradient_checkpointing_enable()
    backbone.enable_input_require_grads()

    resumed_from: str | None = None
    if init_adapter is not None and (init_adapter / "adapter_model.safetensors").exists():
        model = PeftModel.from_pretrained(backbone, str(init_adapter), is_trainable=True)
        resumed_from = str(init_adapter)
    else:
        lora_cfg = LoraConfig(
            r=lora_r,
            lora_alpha=lora_alpha,
            lora_dropout=0.05,
            bias="none",
            task_type="CAUSAL_LM",
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        )
        model = get_peft_model(backbone, lora_cfg)

    ref_c, ref_r = _precompute_ref_margins(model, ds, pad_id, device, batch_size=4)

    loader = DataLoader(ds, batch_size=batch_size, shuffle=True, collate_fn=lambda b: b)
    steps_per_ep = max(1, math.ceil(len(loader) / grad_accum))
    total_opt_steps = min(max_opt_steps, steps_per_ep * epochs)
    warmup_steps = max(3, int(0.10 * total_opt_steps))

    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=lr,
        weight_decay=0.01,
    )
    scheduler = get_cosine_schedule_with_warmup(
        optimizer,
        num_warmup_steps=warmup_steps,
        num_training_steps=total_opt_steps,
    )

    model.train()
    opt_step = 0
    nll_hist: list[float] = []
    dpo_hist: list[float] = []
    margin_acc_hist: list[float] = []

    for _ep in range(epochs):
        optimizer.zero_grad(set_to_none=True)
        for step_idx, chunk in enumerate(loader):
            c_inp, c_att, c_lbl = _pad_seqs([x["c_inp"] for x in chunk], [x["c_lbl"] for x in chunk], pad_id)
            c_lp = _seq_mean_logprobs(model, c_inp.to(device), c_att.to(device), c_lbl.to(device))

            rej_positions = [pos for pos, x in enumerate(chunk) if x["has_rej"]]
            r_lp_map: dict[int, torch.Tensor] = {}
            if rej_positions:
                rej_items = [chunk[pos] for pos in rej_positions]
                r_inp, r_att, r_lbl = _pad_seqs([x["r_inp"] for x in rej_items], [x["r_lbl"] for x in rej_items], pad_id)
                r_lp_vec = _seq_mean_logprobs(model, r_inp.to(device), r_att.to(device), r_lbl.to(device))
                for k_i, pos in enumerate(rej_positions):
                    r_lp_map[pos] = r_lp_vec[k_i]

            item_losses: list[torch.Tensor] = []
            for pos, x in enumerate(chunk):
                idx = int(x["idx"])
                w = float(x["weight"])
                nll_win = -c_lp[pos]
                nll_hist.append(float(nll_win.detach().cpu().item()))

                if pos in r_lp_map:
                    delta_win = c_lp[pos] - float(ref_c[idx])
                    delta_lose = r_lp_map[pos] - float(ref_r[idx])
                    logit = beta_dpo * (delta_win - delta_lose)
                    dpo_loss = -F.logsigmoid(logit)
                    loss_i = w * (sft_weight * nll_win + (1.0 - sft_weight) * dpo_loss)
                    dpo_hist.append(float(dpo_loss.detach().cpu().item()))
                    margin_acc_hist.append(1.0 if float(logit.detach().cpu().item()) > 0.0 else 0.0)
                else:
                    kl_pen = 0.5 * ((c_lp[pos] - float(ref_c[idx])) ** 2)
                    loss_i = w * (0.65 * nll_win + 0.25 * kl_pen)

                item_losses.append(loss_i)

            batch_loss = torch.stack(item_losses).mean() / grad_accum
            batch_loss.backward()

            if (step_idx + 1) % grad_accum == 0 or (step_idx + 1) == len(loader):
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                opt_step += 1
                if opt_step >= total_opt_steps:
                    break
        if opt_step >= total_opt_steps:
            break

    output_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(output_dir))
    tokenizer.save_pretrained(str(output_dir))

    peak_gb = round(torch.cuda.max_memory_allocated() / (1024**3), 2) if torch.cuda.is_available() else 0.0
    metrics = {
        "base_model": base_model,
        "resumed_from": resumed_from,
        "output_dir": str(output_dir),
        "training_items": len(ds),
        "opt_steps": opt_step,
        "initial_nll": round(sum(nll_hist[:8]) / max(1, len(nll_hist[:8])), 4),
        "final_nll": round(sum(nll_hist[-16:]) / max(1, len(nll_hist[-16:])), 4),
        "final_dpo_loss": round(sum(dpo_hist[-16:]) / max(1, len(dpo_hist[-16:])), 4) if dpo_hist else 0.0,
        "final_preference_acc": round(sum(margin_acc_hist[-24:]) / max(1, len(margin_acc_hist[-24:])), 4) if margin_acc_hist else 0.0,
        "peak_vram_gb": peak_gb,
        "wall_clock_s": round(time.perf_counter() - t0, 2),
    }
    (output_dir / "sleep_metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser(description="ARES Self-Improve ReST-RPO Sleep Trainer")
    parser.add_argument("--base-model", default="Qwen/Qwen3-4B")
    parser.add_argument("--pairs-jsonl", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--init-adapter", default=None, type=Path)
    parser.add_argument("--lr", default=1.0e-4, type=float)
    parser.add_argument("--epochs", default=3, type=int)
    parser.add_argument("--max-opt-steps", default=110, type=int)
    parser.add_argument("--seed", default=42, type=int)
    args = parser.parse_args()

    res = run_rpo_sleep_training(
        base_model=args.base_model,
        pairs_jsonl=args.pairs_jsonl,
        output_dir=args.output_dir,
        init_adapter=args.init_adapter,
        lr=args.lr,
        epochs=args.epochs,
        max_opt_steps=args.max_opt_steps,
        seed=args.seed,
    )
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
