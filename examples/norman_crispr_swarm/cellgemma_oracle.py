"""Disk-Cached Google CellGemma-E4B (decoders/norman) Virtual CRISPRa Oracle.

Runtime separation:
- Reading cached JSONL predictions runs in pure Python (works in `.venv` and `.ares/venv-gpu`).
- `--precompute` runs inside `/home/szaman5/ARES/.ares/venv-cellgemma/bin/python` using
  `google/cellgemma-e4b` (`transformers==5.25.1`, `use_kernels=False`, `local_files_only=True`).
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import subprocess
import time
from pathlib import Path
from typing import Any

from examples.norman_crispr_swarm.dataset import DEFAULT_MODEL_INFO_DIR, DEFAULT_STORY_B_DIR, NormanDataset
from examples.norman_crispr_swarm.tasks import TASK_DEFINITIONS, CombinatorialTask

DEFAULT_CELLGEMMA_CACHE = DEFAULT_STORY_B_DIR / "cellgemma_norman_cache.jsonl"


class CellGemmaNormanOracle:
    """In-silico CellGemma-E4B predictor backed by a compact persistent JSONL cache."""

    def __init__(self, records: dict[str, dict[str, Any]] | None = None) -> None:
        self._records: dict[str, dict[str, Any]] = dict(records or {})

    @classmethod
    def from_jsonl(cls, cache_path: Path = DEFAULT_CELLGEMMA_CACHE) -> CellGemmaNormanOracle:
        records: dict[str, dict[str, Any]] = {}
        if cache_path.exists():
            for line in cache_path.read_text(encoding="utf-8").splitlines():
                line = line.strip()
                if not line:
                    continue
                obj = json.loads(line)
                pert = str(obj.get("pert", "")).upper()
                if pert:
                    records[pert] = obj
        return cls(records)

    @property
    def cached_perts(self) -> set[str]:
        return set(self._records.keys())

    def has_singles_coverage(self, singles: list[str]) -> bool:
        return bool(singles) and all(s.upper() in self._records for s in singles)

    def predict(self, pert_canonical: str, marker_genes: list[str], *, threshold: float = 0.25) -> dict[str, Any]:
        """Predict perturbation response in-silico (direct CellGemma cache or additive pair composite)."""
        pert_u = pert_canonical.upper()
        if pert_u in self._records:
            rec = self._records[pert_u]
            deltas = {g.upper(): round(float(rec.get("deltas", {}).get(g.upper(), 0.0)), 3) for g in marker_genes}
            top_up = list(rec.get("top_up", []))[:8]
            return {
                "available": True,
                "perturbation": pert_u,
                "source": rec.get("source", "cellgemma_e4b"),
                "marker_deltas": deltas,
                "predicted_hits": sum(1 for v in deltas.values() if v >= threshold),
                "top_up_genes": top_up,
                "note": "In-silico CellGemma-E4B prediction (mean Pearson r~0.63 on Norman Perturb-seq).",
            }

        if "_" in pert_u:
            parts = pert_u.split("_")
            if len(parts) == 2 and parts[0] in self._records and parts[1] in self._records:
                ra = self._records[parts[0]]
                rb = self._records[parts[1]]
                da = ra.get("deltas", {})
                db = rb.get("deltas", {})
                deltas = {
                    g.upper(): round(float(da.get(g.upper(), 0.0)) + float(db.get(g.upper(), 0.0)), 3)
                    for g in marker_genes
                }
                merged_top: dict[str, float] = {}
                for g_sym, val in [*ra.get("top_up", []), *rb.get("top_up", [])]:
                    gs = str(g_sym).upper()
                    merged_top[gs] = max(merged_top.get(gs, 0.0), float(val))
                top_up = [[g, round(v, 3)] for v, g in sorted(((v, g) for g, v in merged_top.items()), reverse=True)[:8]]
                return {
                    "available": True,
                    "perturbation": pert_u,
                    "source": "cellgemma_e4b_additive_composite",
                    "marker_deltas": deltas,
                    "predicted_hits": sum(1 for v in deltas.values() if v >= threshold),
                    "top_up_genes": top_up,
                    "note": (
                        "Additive CellGemma-E4B single-gene composite (pred(A)+pred(B)). "
                        "True non-additive genetic epistasis requires run_wetlab_assay."
                    ),
                }

        return {
            "available": False,
            "perturbation": pert_u,
            "error": "Perturbation not found in CellGemma cache.",
        }

    def rank_pairs_for_task(
        self,
        dataset: NormanDataset,
        task: CombinatorialTask,
        *,
        top_k: int = 10,
    ) -> list[str]:
        """Rank all valid pairs strictly from in-silico CellGemma predictions (zero wet-lab data)."""
        scored: list[tuple[float, str]] = []
        for pair in dataset.pairs:
            pred = self.predict(pair, [*task.p1_genes, *task.p2_genes], threshold=task.threshold)
            if not pred.get("available"):
                continue
            md = pred["marker_deltas"]
            p1_h = sum(1 for g in task.p1_genes if md.get(g, 0.0) >= task.threshold)
            p2_h = sum(1 for g in task.p2_genes if md.get(g, 0.0) >= task.threshold)
            p1_m = sum(md.get(g, 0.0) for g in task.p1_genes) / max(1, len(task.p1_genes))
            p2_m = sum(md.get(g, 0.0) for g in task.p2_genes) / max(1, len(task.p2_genes))
            # Reward balanced activation across both programs
            bal = min(p1_h / max(1, task.p1_min_hits), p2_h / max(1, task.p2_min_hits))
            sc = 2.0 * bal + (p1_h + p2_h) * 0.25 + (p1_m + p2_m) * 0.5
            scored.append((sc, pair))
        scored.sort(reverse=True)
        return [p for _, p in scored[:top_k]]


def create_mock_cellgemma_oracle(dataset: NormanDataset) -> CellGemmaNormanOracle:
    """Create a realistic offline virtual oracle for CI unit tests (captures singles, misses non-additive epistasis)."""
    records: dict[str, dict[str, Any]] = {}
    for s in dataset.singles:
        deltas = {g: round(dataset.get_delta(s, g) * 0.85, 3) for g in dataset.genes}
        top_up = [[g, v] for g, v in dataset.top_up_genes(s, k=6)]
        records[s] = {
            "pert": s,
            "source": "mock_cellgemma_e4b_single",
            "deltas": deltas,
            "top_up": top_up,
        }
    return CellGemmaNormanOracle(records)


def _query_gpu_used_mib() -> int:
    proc = subprocess.run(
        ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
        capture_output=True,
        text=True,
        check=False,
    )
    try:
        return int(proc.stdout.strip().splitlines()[0].strip())
    except (IndexError, ValueError):
        return 0


def precompute_norman_cellgemma_cache(
    *,
    output_path: Path = DEFAULT_CELLGEMMA_CACHE,
    story_b_dir: Path = DEFAULT_STORY_B_DIR,
    model_info_dir: Path = DEFAULT_MODEL_INFO_DIR,
    cells_per_pert: int = 2,
    batch_size: int = 4,
    max_new_tokens: int = 512,
    include_singles: bool = True,
    include_pairs: bool = False,
) -> Path:
    """Run offline `google/cellgemma-e4b` batched inference inside `.ares/venv-cellgemma` and write JSONL cache."""
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"

    import numpy as np
    import safetensors.torch
    import torch
    from torch import nn
    from transformers import AutoModelForCausalLM, AutoTokenizer

    class _ExpressionDecoder(nn.Module):
        def __init__(self, input_dim: int, hidden_dims: list[int], max_exp_arg: float = 88.0) -> None:
            super().__init__()
            self.input_dim = input_dim
            self.max_exp_arg = max_exp_arg
            self.bn0 = nn.BatchNorm1d(input_dim + 1)
            layers: list[nn.Module] = [self.bn0]
            d = input_dim + 1
            for h in hidden_dims:
                layers += [nn.Linear(d, h), nn.ReLU()]
                d = h
            self.mlp = nn.Sequential(*layers, nn.Linear(d, 1))

        def forward(self, features: torch.Tensor, control_expression: torch.Tensor) -> torch.Tensor:
            eps, ctrl = 1e-6, control_expression.view(-1, 1)
            x = self.mlp(torch.cat([features, ctrl], dim=1))
            ctrl_safe = ctrl - torch.where(x >= 0, eps, -eps)
            exp_term = (x / ctrl_safe).clamp(max=self.max_exp_arg)
            neg_delta = ctrl_safe * (torch.exp(exp_term) - 1.0)
            return torch.where(x > 0, x, neg_delta) + eps

    preamble = (
        "Examine how the single-cell sample, captured in 'Source:', responds "
        "transcriptionally to the perturbation under the stated experimental "
        "conditions. You are given the dataset-wide average prediction in 'Mean "
        "Global prediction:' and you need to predict the residual from that mean "
        "to the true final expression."
    )
    prefix = "Gene activation: "

    meta = json.loads((story_b_dir / "norman_meta.json").read_text(encoding="utf-8"))
    npz = np.load(story_b_dir / "norman_pseudobulk.npz", allow_pickle=False)
    genes = [str(g).upper() for g in npz["genes"]]
    gene_to_idx = {g: i for i, g in enumerate(genes)}
    dmat = npz["delta_log1p"]

    # Genes to persist per cached perturbation: union of all 8 task markers + top 400 variable genes
    tracked_genes_set: set[str] = set()
    for t in TASK_DEFINITIONS:
        tracked_genes_set.update(t.all_markers)
    top_var_idx = np.argsort(np.max(np.abs(dmat), axis=0))[::-1][:400]
    for i in top_var_idx:
        tracked_genes_set.add(genes[int(i)])
    tracked_indices = [(g, gene_to_idx[g]) for g in sorted(tracked_genes_set) if g in gene_to_idx]

    dec_dir = story_b_dir / "decoder_norman" / "decoders" / "norman"
    dec_cfg = json.loads((dec_dir / "config.json").read_text(encoding="utf-8"))
    decoder = _ExpressionDecoder(dec_cfg["input_dim"], dec_cfg["hidden_dims"])
    decoder.load_state_dict(safetensors.torch.load_file(str(dec_dir / "model.safetensors")))
    decoder.eval()

    md_raw = json.loads((dec_dir / "mean_delta_global.json").read_text(encoding="utf-8"))
    md_map = {k.upper(): float(v) for k, v in md_raw.items()}
    mean_vec = np.array([md_map[g] for g in genes], dtype=np.float32)

    ctrl_data = json.loads((story_b_dir / "norman_controls_10.json").read_text(encoding="utf-8"))
    cell_exprs = [np.array(ctrl_data["cells"][i], dtype=np.float32) for i in range(cells_per_pert)]
    baselines = [np.maximum(0.0, ce + mean_vec) for ce in cell_exprs]

    kg_raw = json.loads((model_info_dir / "kg_sentences.json").read_text(encoding="utf-8"))
    kg_u = {str(k).upper(): str(v) for k, v in kg_raw.items()}
    kg_resolved = {str(k).upper(): str(v).upper() for k, v in meta.get("kg_resolved", {}).items()}

    existing_cache = CellGemmaNormanOracle.from_jsonl(output_path)
    already_cached = existing_cache.cached_perts

    targets: list[str] = []
    if include_singles:
        targets.extend(str(s).upper() for s in meta["singles"])
    if include_pairs:
        targets.extend(str(p).upper() for p in meta["pairs"])
    todo = [p for p in targets if p not in already_cached]

    print(
        f"[CellGemma Cache] Target perts={len(targets)}, already_cached={len(already_cached)}, "
        f"todo={len(todo)}, cells_per_pert={cells_per_pert}, batch_size={batch_size}",
        flush=True,
    )
    if not todo:
        return output_path

    def top_genes_str(v: np.ndarray, k: int = 1000) -> str:
        ranked = [genes[i] for i in np.argsort(v)[::-1] if v[i] > 0]
        return " ".join(ranked[:k])

    ctrl_top_strs = [top_genes_str(ce) for ce in cell_exprs]
    bl_top_strs = [top_genes_str(bl) for bl in baselines]

    def format_wrapped_prompts(pert_name: str) -> list[str]:
        lines = []
        for g in pert_name.split("_"):
            kg_key = kg_resolved.get(g, g.upper())
            sent = kg_u.get(kg_key, g).strip()
            lines.append(f"{prefix}{sent}")
        pert_text = "\n".join(lines)
        prompts = []
        for c_str, b_str in zip(ctrl_top_strs, bl_top_strs, strict=True):
            body = (
                f"{preamble}\n\n{pert_text}\n\n"
                f"Source: {c_str}\n\n"
                f"Mean Global prediction: {b_str}\n"
                "Target: "
            )
            prompts.append(f"<bos><|turn>user\n{body}<turn|>\n<|turn>model\n")
        return prompts

    def reconstruct_delta(text: str, ctrl_expr: np.ndarray, baseline: np.ndarray) -> np.ndarray:
        tokens = text.split()
        up = [t[1:].upper() for t in tokens if t.startswith("+") and t[1:].upper() in gene_to_idx]
        down = [t[1:].upper() for t in tokens if t.startswith("-") and t[1:].upper() in gene_to_idx]
        residual_vec = np.zeros_like(baseline)
        if up or down:
            task_oh = [0.0] * 7 + [1.0]
            feats, ctrl_vals, idxs = [], [], []
            for is_up, g_list in ((1.0, up), (0.0, down)):
                for rank, g in enumerate(g_list):
                    idx = gene_to_idx[g]
                    feats.append([is_up, float(rank), float(len(up)), float(len(down))] + task_oh)
                    ctrl_vals.append(baseline[idx])
                    idxs.append(idx)
            with torch.no_grad():
                deltas = decoder(
                    torch.tensor(feats, dtype=torch.float32),
                    torch.tensor(ctrl_vals, dtype=torch.float32),
                )
            residual_vec[idxs] = deltas.cpu().numpy().flatten()
        return (baseline + residual_vec) - ctrl_expr

    model_id = "google/cellgemma-e4b"
    tokenizer = AutoTokenizer.from_pretrained(model_id, local_files_only=True)
    tokenizer.padding_side = "left"
    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        device_map={"": 0},
        dtype=torch.bfloat16,
        local_files_only=True,
        use_kernels=False,
    ).eval()
    eot_id = tokenizer.convert_tokens_to_ids("<turn|>")
    eos_ids = [x for x in [tokenizer.eos_token_id, eot_id] if x is not None]

    output_path.parent.mkdir(parents=True, exist_ok=True)
    perts_per_batch = max(1, batch_size // cells_per_pert)
    t_start = time.perf_counter()

    try:
        with output_path.open("a", encoding="utf-8") as handle:
            for start_idx in range(0, len(todo), perts_per_batch):
                chunk = todo[start_idx : start_idx + perts_per_batch]
                batch_prompts: list[str] = []
                batch_meta: list[tuple[str, int]] = []
                for p in chunk:
                    for ci, wp in enumerate(format_wrapped_prompts(p)):
                        batch_prompts.append(wp)
                        batch_meta.append((p, ci))

                inp = tokenizer(
                    batch_prompts,
                    return_tensors="pt",
                    padding=True,
                    add_special_tokens=False,
                ).to(model.device)
                pin = int(inp["input_ids"].shape[1])
                t0 = time.perf_counter()
                with torch.no_grad():
                    out = model.generate(
                        **inp,
                        max_new_tokens=max_new_tokens,
                        do_sample=True,
                        temperature=0.7,
                        pad_token_id=tokenizer.pad_token_id,
                        eos_token_id=eos_ids,
                    )
                torch.cuda.synchronize()
                dt = time.perf_counter() - t0

                preds_by_pert: dict[str, list[np.ndarray]] = {p: [] for p in chunk}
                for row_i, (p, ci) in enumerate(batch_meta):
                    txt = tokenizer.decode(out[row_i, pin:], skip_special_tokens=True).strip()
                    preds_by_pert[p].append(reconstruct_delta(txt, cell_exprs[ci], baselines[ci]))

                for p in chunk:
                    avg_delta = np.mean(preds_by_pert[p], axis=0).astype(np.float32)
                    deltas_dict = {g: round(float(avg_delta[idx]), 4) for g, idx in tracked_indices}
                    top_idx = np.argsort(avg_delta)[::-1][:20]
                    top_up = [[genes[int(i)], round(float(avg_delta[int(i)]), 3)] for i in top_idx if avg_delta[int(i)] > 0]
                    rec = {
                        "pert": p,
                        "source": "cellgemma_e4b_pair" if "_" in p else "cellgemma_e4b_single",
                        "deltas": deltas_dict,
                        "top_up": top_up,
                    }
                    handle.write(json.dumps(rec, ensure_ascii=False) + "\n")
                handle.flush()

                done_n = min(len(todo), start_idx + len(chunk))
                elapsed_s = time.perf_counter() - t_start
                rate = done_n / max(0.1, elapsed_s)
                eta_s = (len(todo) - done_n) / max(1e-6, rate)
                print(
                    f"[CellGemma Cache] {done_n:3d}/{len(todo)} done ({chunk}) | "
                    f"batch={dt:.1f}s | elapsed={elapsed_s/60:.1f}m | eta={eta_s/60:.1f}m",
                    flush=True,
                )
    finally:
        del model
        del tokenizer
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        print(f"[CellGemma Cache] Cleaned up GPU memory; nvidia-smi used={_query_gpu_used_mib()} MiB", flush=True)

    return output_path


def main() -> int:
    parser = argparse.ArgumentParser(description="Precompute or inspect CellGemma-E4B Norman cache.")
    parser.add_argument("--precompute", action="store_true", help="Run CellGemma-E4B to populate JSONL cache.")
    parser.add_argument("--output", type=Path, default=DEFAULT_CELLGEMMA_CACHE)
    parser.add_argument("--cells-per-pert", type=int, default=2)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--max-new-tokens", type=int, default=512)
    parser.add_argument("--include-pairs", action="store_true")
    args = parser.parse_args()

    if args.precompute:
        precompute_norman_cellgemma_cache(
            output_path=args.output,
            cells_per_pert=args.cells_per_pert,
            batch_size=args.batch_size,
            max_new_tokens=args.max_new_tokens,
            include_singles=True,
            include_pairs=args.include_pairs,
        )
    oracle = CellGemmaNormanOracle.from_jsonl(args.output)
    print(f"Cached perturbations in {args.output}: {len(oracle.cached_perts)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
