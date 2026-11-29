# Literature-vs-AlphaGenome Auditing & Dynamic PDA Forensic Recovery

Auditing scientific claims with small local models (`qwen3.5:4b`) often breaks in two ways:

1. **Multi-turn chat accumulation (`native_rolling_chat`) or mega-batch prompts (`native_batch_all`):** Appending passages and tool outputs into one chat hits `6,155` tokens (past a 4K context window) and burns `71,122` tokens; stuffing all papers into one prompt drops extraction recall (`0.700`) and verdict accuracy (`66.7%`).
2. **Fixed single-paper pipelines (`for paper in papers:`):** Resetting context per paper solves prompt bloat completely, **but** a rigid linear pipeline still stops at its final step. When a published paper has a typo in its abstract (`PMC13213313` prints `rs12740347` once in the abstract, `20.61 Mb` away from `SORT1`, vs. `rs12740374` five times in the body), a fixed loop mislabels it as `model_limitation`.

**ARES adds dynamic pushdown execution (`Spawn` + `then` continuations) plus runtime state management:** every state still sees only a bounded `O(1)` prompt frame via out-of-line `ArtifactStore` handles, and an anomaly gate dynamically spawns a forensic recovery sub-graph only when needed.

---

## Minimal Example Quickstart (152 Lines, Offline)

[`examples/alphagenome_typo_recovery.py`](../alphagenome_typo_recovery.py) is a self-contained 4-state ARES example reproducing the `PMC13213313` recovery with zero external API keys:

```text
extract ──Spawn──> score_variant(rs12740347) ──then──> inspect_or_recover
                                                             │
                              [dist > 1 Mb & flat signal] ───┴───Spawn──> score_variant(rs12740374) ──then──> certify
```

Run deterministically offline or with a local OpenAI-compatible server (e.g., Ollama):

```bash
# Deterministic offline demo (zero API keys)
uv run python examples/alphagenome_typo_recovery.py

# With local Ollama qwen3.5:4b
uv run python examples/alphagenome_typo_recovery.py \
  --base-url http://localhost:11434/v1 \
  --model qwen3.5:4b
```

---

## Live Case Study: Catching a Published Abstract Typo (`PMC13213313`)

Tested live against `PMC13213313` open-access JATS XML, local `qwen3.5:4b` (`reasoning_effort=none`), and live AlphaGenome 1MB `score_variant` calls cached via `DiskCacheAuditor`:

| Stage | Variant Grounded | Distance to `PSRC1-CELSR2-SORT1` | Claimed Liver RNA (`log2FC`) | Claimed Liver DNase (`log2FC`) | Top Discovery Gene (Tissue) | Outcome / Verdict |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Wave 1 (Abstract Typo)** | `rs12740347` (`chr1:88632341:T>C`) | `20,612,659 bp` (`20.61 Mb`) | `+0.0069` | `+0.0248` | `Y_RNA` (`IgD-negative memory B cell`, `+0.0107`) | Anomaly gate triggers `forensic_recover_xml` |
| **Wave 2 (Dynamic Recovery)** | `rs12740374` (`chr1:109274968:G>T`) | `0 bp` | `+0.7223` | `+0.7896` | `PSRC1` (`left lobe of liver`, `+0.8070`) | **`abstract_typo_recovered`** |

Inspect the recovered variant on [AlphaGenome Atlas (`chr1:109274968:G>T`, Liver)](https://deepmind.google.com/science/alphagenome/atlas?q=chr1:109274968:G%3ET&m=variant&lItems=avi,section:RNA_SEQ,section:DNASE,section:SPLICE_SITES&f=BIOSAMPLE_NAME:Liver).

### Single-Paper `PMC13213313` Comparison: Fixed Loop vs. ReAct Agent vs. ARES Dynamic PDA

To test whether a standard multi-turn ReAct agent can also recover `rs12740374` when given the exact same tools (`ground_and_score_variant` including genomic distance + `scan_full_xml_rsids`), all four single-paper arms were run on `PMC13213313` using local `qwen3.5:4b` and cached AlphaGenome scorecards (`0` live API calls):

| Arm (`qwen3.5:4b`) | Variants Scored | Final Verdict | LLM Calls / Turns | Peak Prompt Tokens | Total Tokens | Wall Time |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: |
| `fixed_single_paper_with_tools` (`reasoning=none`) | `chr1:88632341:T>C` only | `model_limitation` *(false)* | `2` | `453` | `1,261` | `17.3s` |
| `react_single_paper_none` *(ReAct + same tools)* | `chr1:88632341:T>C` -> `chr1:109274968:G>T` | `abstract_typo_recovered` | `4` turns | `3,146` | `9,029` | `72.7s` |
| `react_single_paper_low` *(ReAct + `reasoning=low`)* | `chr1:88632341:T>C` -> `chr1:109274968:G>T` | `abstract_typo_recovered` | `4` turns | `2,674` | `9,206` | `121.8s` |
| **`ares_dynamic_pda`** (`reasoning=none`) | `chr1:88632341:T>C` -> `chr1:109274968:G>T` | **`abstract_typo_recovered`** | **`2`** | **`1,021`** | **`1,776`** | **`20.5s`** |

**Honest takeaway:** Given explicit instructions and the exact same distance + XML-scan tools, a multi-turn ReAct agent **can** recover `rs12740374` in 4 turns — whereas the fixed single-paper loop fails (`model_limitation`). However, because ReAct drags all prior tool payloads through its conversation history and pays an LLM round-trip on every control transition, ARES still runs **3.5x–5.9x faster (`20.5s` vs. `72.7s` / `121.8s`)**, uses **~5.1x fewer total tokens (`1,776` vs. `9,029`)**, and keeps peak prompt size **~3.1x smaller (`1,021` vs. `3,146`)**.

---

## 12-Paper Benchmark (`qwen3.5:4b`, `reasoning_effort=none`)

Comparing four native baselines (including isolated per-paper invocation with tools) against ARES on the 12-paper Regime C benchmark ([`compare.py`](compare.py)):

| Method | Extraction F1 | Verdict Accuracy | Peak Prompt Tokens | Total Tokens | Wall Time | Auditor Calls |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `native_zero_tool` | `1.000` | `50.0%` (`6/12`) | `319` | `8,816` | `134.7s` | `0` |
| `native_single_paper_with_tools` | `1.000` | `91.7%` (`11/12`) | `375` | `9,744` | `139.8s` | `10` |
| `native_batch_all` | `0.824` | `66.7%` (`8/12`) | `2,274` | `6,445` | `147.7s` | `7` |
| `native_rolling_chat` | `0.947` | `91.7%` (`11/12`) | `6,155` *(4K overflow)* | `71,122` | `284.3s` | `9` |
| `ares_pda_dag` | `1.000` | `91.7%` (`11/12`) | `375` | `9,742` | `149.8s` | `9` *(1 deduped)* |

---

## When Do You Need ARES vs. a `for`-Loop or ReAct Loop?

You do **not** need to feed all papers into one prompt. When every item follows a **fixed, uniform per-paper path**, an isolated single-paper loop (`native_single_paper_with_tools`) achieves the same **`91.7% (11/12)` accuracy** and **`375` peak prompt tokens** as ARES. And on a single dynamic case, an ad-hoc ReAct loop given the same tools can reach the same verdict (`abstract_typo_recovered`), at higher token cost and latency.

ARES matters when you want deterministic structure plus dynamic recovery at corpus scale:

1. **Deterministic control flow + dynamic branching (`Spawn` + `then`):** Unlike a fixed loop (which dead-ends at `model_limitation` on `PMC13213313`), ARES can push a forensic XML scan (`forensic_recover_xml`), dynamically spawn a second `audit_variant` check, and unwind through `certify_forensic_recovery` — while keeping routing gates in Python rather than burning LLM turns and prompt history like ReAct (`20.5s` / `1,776` tokens vs. `72.7s` / `9,029` tokens).
2. **Cross-task deduplication & resumable runtime:** `dedup_key` eliminates duplicate `SORT1` API audits (`9` vs. `10` calls here) across papers without global shared state, while checkpointing (`ares resume`), bounded concurrency, and `ArtifactStore` / `TracedLLMClient` keep every prompt, response, and artifact inspectable after crashes.

---

## Running Tests & Comparisons

```bash
# Offline unit & dynamic recovery tests
uv run pytest -v \
  tests/test_example_alphagenome_typo_recovery.py \
  tests/test_example_alphagenome_lit_audit.py

# 5-method benchmark (offline mock mode, or pass --no-mock --base-url http://localhost:11434/v1 --model qwen3.5:4b --reasoning-effort none)
uv run python -m examples.alphagenome_lit_audit.compare --mock

# Rate-limited live Europe PMC + AlphaGenome run (requires ALPHAGENOME_API_KEY in ~/.env)
uv run python -m examples.alphagenome_lit_audit.run \
  --mode live_search \
  --query "SORT1 rs12740374" \
  --max-papers 3 \
  --live-alphagenome \
  --max-live-calls 2 \
  --cache-dir .ares/ag_lit_audit_cache \
  --base-url http://localhost:11434/v1 \
  --model qwen3.5:4b \
  --reasoning-effort none
```

---

## Data & Model Terms

- **AlphaGenome:** Predictions are provided for non-commercial research use only — see [AlphaGenome Terms](https://deepmind.google.com/science/alphagenome/).
- **Europe PMC:** Open-access full-text XML articles originate from [Europe PMC](https://europepmc.org/).
