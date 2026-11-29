# Future Architecture: Two-Tier Frontier Planner + Local Small-Model Swarm + Replan

## Empirical Motivation

During live local-model benchmarking on `qwen3.5:4b` (MacBook Air Ollama, `--reasoning-effort none`):

1. **Regime A (`bcl11a_erythroid`):** All 3 static branches (`activate_target`, `disrupt_offtarget`, `balanced_switch`) fixated on inactive `dist=2` motif slots (`GATA1@5`, `SPLICE_ACCEPTOR@6`) across all 5 rounds instead of targeting active `dist=0` motifs (`GATA1@30`, `KLF1@72`). Without a planner inspecting the stall and redirecting the swarm, `ares_pda_dag` exhausted all branches (`status="failed"`, though `dedup_key` prevented wasting oracle calls).
2. **Regime C (`paper_01_apoa1_promoter`):** `qwen3.5:4b` achieved `1.000` Extraction F1 and `11/12` Verdict Accuracy, missing only one borderline case where both tissue (*Liver* vs *Heart*) and direction (`increase` vs `-0.82`) flipped (`mechanism_mismatch` vs `tissue_mismatch`).

---

## Two-Tier Asymmetric PDA Architecture

ARES's Pushdown Automaton (`Spawn` + `then` continuation + per-task `Usage`) supports a clean **asymmetric planner + worker swarm** without any changes to core `ares/`:

```text
plan_wave (planner_llm — 1 call, strong/frontier model)
  │  Analyzes locus/corpus and emits N diverse, non-overlapping branch briefs
  └── Spawn (parallel swarm of cheap local qwen3.5:4b workers in O(1) bounded frames)
        └── worker_loop (2-3 rounds per wave, deterministic verification + dedup_key)
              └── then: wave_review (deterministic stall / confidence detector)
                    ├── Certified / high-confidence -> Done
                    └── Stalled / repeated dedup / low-confidence ->
                          tail-call replan_wave (planner_llm — 1 call!)
                            │  Reads compact post-mortem of Wave 1
                            │  ("workers fixated on dist=2; ban slots {5,7}, focus Wave 2 on {0,1}")
                            └── Spawn Wave 2 of local workers
```

### How It Helps Both Regimes

- **Regime A (`alphagenome_reg_design`):** 1 planner call creates genuinely diverse biological strategies; if Wave 1 stalls or hits duplicate `dedup_key` hashes, `wave_review` tail-calls `replan_wave` to ban dead slots and launch Wave 2.
- **Regime C (`alphagenome_lit_audit`):** Local `qwen3.5:4b` handles high-volume passage extraction and unambiguous verdicts at `$0`, while only low-confidence or multi-signal conflict frames escalate to `planner_llm` for adjudication.

---

## Target Evaluation & Extension Path

- **CLI flags to add later:** `--planner-base-url`, `--planner-model`, `--planner-api-key-env`, `--max-waves`.
- **Pareto Benchmark:** Compare *Small-only (`qwen3.5:4b`)* vs. *Frontier-only* vs. *ARES Asymmetric Swarm* on accuracy, wall clock, frontier token spend, and local worker token spend (tracked directly via ARES `Usage` and visualized in `ares.ext.viz`).
- **Optional reusable helper:** Once validated across both regimes, extract the `plan_wave -> Spawn(workers) -> wave_review -> replan_wave` pattern into an optional extension under `ares/ext/` (keeping core `ares/` free of LLM dependencies).
