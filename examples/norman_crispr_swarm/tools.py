"""ARES L2 Tools, Thread-Safe Wet-Lab Assay Budget Ledger, Verifier & ProblemSpec Builder."""

from __future__ import annotations

import json
import threading
from dataclasses import dataclass
from typing import Any

from ares.ext.solver import (
    CallableVerifier,
    DataSource,
    ProblemSpec,
    VerificationResult,
    VerifyContext,
)
from ares.ext.tools.base import Tool, ToolContext, ToolResult
from examples.norman_crispr_swarm.cellgemma_oracle import CellGemmaNormanOracle
from examples.norman_crispr_swarm.dataset import NormanDataset
from examples.norman_crispr_swarm.tasks import (
    TASK_BY_ID,
    CombinatorialTask,
    evaluate_perturbation,
)


class AssayLedger:
    """Thread-safe shared wet-lab assay budget & telemetry ledger for one task run."""

    def __init__(
        self,
        dataset: NormanDataset,
        task: CombinatorialTask,
        *,
        budget: int = 10,
    ) -> None:
        self.dataset = dataset
        self.task = task
        self.budget = budget
        self._lock = threading.Lock()
        self.assayed_order: list[str] = []
        self.assayed_results: dict[str, dict[str, Any]] = {}
        self.invalid_queries: list[str] = []
        self.win_pert: str | None = None
        self.assays_to_win: int | None = None
        self.cellgemma_calls = 0
        self.kg_calls = 0
        self.search_calls = 0

    def record_search_call(self) -> None:
        with self._lock:
            self.search_calls += 1

    def record_kg_call(self) -> None:
        with self._lock:
            self.kg_calls += 1

    def record_cellgemma_call(self) -> None:
        with self._lock:
            self.cellgemma_calls += 1

    def run_assay(self, pert_raw: Any) -> dict[str, Any]:
        canonical = self.dataset.canonicalize_pert(pert_raw)
        if canonical is None:
            hint = self._invalid_hint(pert_raw)
            with self._lock:
                self.invalid_queries.append(str(pert_raw))
            return {
                "ok": False,
                "error": f"Invalid perturbation {pert_raw!r}. {hint}",
            }

        with self._lock:
            if canonical in self.assayed_results:
                cached = dict(self.assayed_results[canonical])
                cached["from_cache"] = True
                cached["assays_used"] = len(self.assayed_order)
                cached["assays_remaining"] = max(0, self.budget - len(self.assayed_order))
                return cached

            if len(self.assayed_order) >= self.budget:
                return {
                    "ok": False,
                    "error": (
                        f"Wet-lab assay budget exhausted ({len(self.assayed_order)}/{self.budget} used). "
                        f"Already assayed: {self.assayed_order}"
                    ),
                }

            ev = evaluate_perturbation(self.dataset, self.task, canonical)
            self.assayed_order.append(canonical)
            if ev["passed"] and self.win_pert is None:
                self.win_pert = canonical
                self.assays_to_win = len(self.assayed_order)
            ev["ok"] = True
            ev["from_cache"] = False
            ev["assays_used"] = len(self.assayed_order)
            ev["assays_remaining"] = max(0, self.budget - len(self.assayed_order))
            if "_" not in canonical:
                ev["valid_measurable_partners"] = self.dataset.valid_partners.get(canonical, [])
            self.assayed_results[canonical] = dict(ev)
            return ev

    def _invalid_hint(self, pert_raw: Any) -> str:
        text = str(pert_raw).upper()
        tokens = [t.strip() for t in text.replace("+", "_").replace("/", "_").split("_") if t.strip()]
        if len(tokens) == 2:
            a, b = tokens
            va = a in self.dataset.valid_partners
            vb = b in self.dataset.valid_partners
            if va and not vb:
                return f"{b} is not in Norman library; valid partners for {a}: {self.dataset.valid_partners[a][:12]}"
            if vb and not va:
                return f"{a} is not in Norman library; valid partners for {b}: {self.dataset.valid_partners[b][:12]}"
            if va and vb:
                return (
                    f"Pair {a}_{b} was NOT measured in Norman 2019. "
                    f"Valid partners for {a}: {self.dataset.valid_partners[a]}; "
                    f"valid partners for {b}: {self.dataset.valid_partners[b]}"
                )
        return "Use search_library or inspect_gene_kg to find valid single genes and exact measurable pairs."

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            return {
                "assays_used": len(self.assayed_order),
                "assay_budget": self.budget,
                "assayed_order": list(self.assayed_order),
                "win_pert": self.win_pert,
                "assays_to_win": self.assays_to_win,
                "invalid_pair_hallucinations": len(self.invalid_queries),
                "cellgemma_calls": self.cellgemma_calls,
                "kg_calls": self.kg_calls,
                "search_calls": self.search_calls,
            }


class SearchLibraryTool(Tool):
    """Search Norman 2019 library via CellGemma-E4B marker predictions and KG gene-symbol links (free)."""

    name = "search_library"
    description = (
        "Free in-silico search over Norman 2019 CRISPRa single genes using CellGemma-E4B predictions and KG gene "
        "symbols (KG stores HGNC symbols, NOT English pathway words). Pass `markers` (e.g. ['HBG1','HBG2','ALAS2'] "
        "or ['ISG15','STAT1']) to rank library genes activating those target markers, or pass HGNC symbols in `query`."
    )
    parameters_schema: dict[str, Any] = {
        "type": "object",
        "properties": {
            "markers": {
                "type": "array",
                "items": {"type": "string"},
                "description": "Target marker HGNC gene symbols to rank by CellGemma-E4B predicted activation + KG links.",
            },
            "query": {"type": "string", "description": "Optional HGNC gene symbols (empty browses top hub genes)."},
            "only_with_pairs": {"type": "boolean", "description": "If true (default), return genes with valid 2-gene pairs."},
            "limit": {"type": "integer", "description": "Max genes to return (default 10, max 16)."},
        },
        "required": [],
    }

    def __init__(
        self,
        dataset: NormanDataset,
        task: CombinatorialTask,
        oracle: CellGemmaNormanOracle,
        ledger: AssayLedger,
    ) -> None:
        self._dataset = dataset
        self._task = task
        self._oracle = oracle
        self._ledger = ledger

    def execute(self, args: dict[str, Any], ctx: ToolContext) -> ToolResult:
        _ = ctx
        self._ledger.record_search_call()
        query = str(args.get("query") or "").strip().upper()
        raw_markers = args.get("markers") or []
        markers = [str(m).strip().upper() for m in raw_markers if str(m).strip()] if isinstance(raw_markers, list) else []
        only_pairs = bool(args.get("only_with_pairs", True))
        limit = max(1, min(16, int(args.get("limit") or 10)))

        # If caller passed HGNC symbols inside `query`, also check them against marker/KG sets
        terms = [t for t in query.replace(",", " ").split() if t]
        known_gene_set = set(self._dataset.genes) | set(self._dataset.singles)
        query_genes = [t for t in terms if t in known_gene_set]
        effective_markers = markers or query_genes

        pool = [
            g
            for g in self._dataset.singles
            if (not only_pairs or bool(self._dataset.valid_partners.get(g)))
        ]
        all_paired_genes = [g for g in self._dataset.singles if self._dataset.valid_partners.get(g)]

        scored: list[tuple[float, str, dict[str, Any]]] = []
        used_fallback = False

        if effective_markers:
            for g in pool:
                partners = self._dataset.valid_partners.get(g, [])
                kg = self._dataset.kg_text.get(g, "").upper()
                kg_hits = sum(1 for m in effective_markers if m in kg or m == g)
                cg_pred = self._oracle.predict(g, effective_markers, threshold=self._task.threshold)
                if cg_pred.get("available"):
                    md = cg_pred["marker_deltas"]
                    cg_hits = int(cg_pred["predicted_hits"])
                    cg_mean = sum(float(md.get(m, 0.0)) for m in effective_markers) / max(1, len(effective_markers))
                else:
                    cg_hits = 0
                    cg_mean = 0.0
                score = (cg_hits * 3.0) + (cg_mean * 4.0) + (kg_hits * 0.75) + (min(len(partners), 6) * 0.05)
                entry = {
                    "gene": g,
                    "cellgemma_pred_hits": cg_hits,
                    "cellgemma_mean_delta": round(cg_mean, 3),
                    "kg_marker_links": kg_hits,
                    "valid_partners_count": len(partners),
                    "valid_partners_preview": partners[:8],
                }
                scored.append((score, g, entry))
        else:
            for g in pool:
                partners = self._dataset.valid_partners.get(g, [])
                kg = self._dataset.kg_text.get(g, "").upper()
                hay = f"{g}\n{kg}"
                if not terms:
                    score = float(len(partners))
                else:
                    hits = sum(2 if t == g else (1 if t in hay else 0) for t in terms)
                    if hits == 0:
                        continue
                    score = float(hits * 10 + min(len(partners), 5))
                snippet = " | ".join(line.strip() for line in kg.splitlines()[:4])[:120]
                scored.append(
                    (
                        score,
                        g,
                        {
                            "gene": g,
                            "valid_partners_count": len(partners),
                            "valid_partners_preview": partners[:8],
                            "kg_snippet": snippet,
                        },
                    )
                )

            if not scored:
                # Caller likely searched English pathway words absent from HGNC KG tuples; return top hubs + hint
                used_fallback = True
                for g in pool:
                    partners = self._dataset.valid_partners.get(g, [])
                    kg = self._dataset.kg_text.get(g, "")
                    snippet = " | ".join(line.strip() for line in kg.splitlines()[:3])[:100]
                    scored.append(
                        (
                            float(len(partners)),
                            g,
                            {
                                "gene": g,
                                "valid_partners_count": len(partners),
                                "valid_partners_preview": partners[:8],
                                "kg_snippet": snippet,
                            },
                        )
                    )

        scored.sort(key=lambda x: (-x[0], x[1]))
        out: dict[str, Any] = {
            "total_library_singles": len(self._dataset.singles),
            "total_library_pairs": len(self._dataset.pairs),
            "query": query,
            "markers_evaluated": effective_markers,
            "matches": [entry for _, _, entry in scored[:limit]],
        }
        if used_fallback:
            out["hint"] = (
                "No direct HGNC symbol match for query (kg_sentences stores gene symbols, not English pathway words). "
                "Call search_library(markers=[...]) with marker HGNC symbols from the task objective to rank candidates "
                "via CellGemma-E4B, or pick from library_genes_with_pairs."
            )
            out["library_genes_with_pairs"] = all_paired_genes
        return ToolResult(ok=True, output=out)


class InspectGeneKGTool(Tool):
    """Look up KG functional neighbors AND exact valid measurable 2-gene partners for gene(s) (free)."""

    name = "inspect_gene_kg"
    description = (
        "Free lookup returning functional KG summary, KG neighbors in the Norman library, AND the exact list of "
        "valid_measurable_partners (B such that A_B exists in Norman 2019). ALWAYS check this before calling "
        "run_wetlab_assay on a 2-gene pair to avoid invalid-pair errors."
    )
    parameters_schema: dict[str, Any] = {
        "type": "object",
        "properties": {
            "gene": {"type": "string", "description": "Single gene symbol (e.g. 'KLF1', 'MAPK1', 'FEV')."},
            "genes": {"type": "array", "items": {"type": "string"}, "description": "Optional list of up to 4 gene symbols."},
        },
        "required": [],
    }

    def __init__(self, dataset: NormanDataset, ledger: AssayLedger) -> None:
        self._dataset = dataset
        self._ledger = ledger

    def execute(self, args: dict[str, Any], ctx: ToolContext) -> ToolResult:
        _ = ctx
        self._ledger.record_kg_call()
        requested: list[str] = []
        if args.get("gene"):
            requested.append(str(args["gene"]).strip().upper())
        if isinstance(args.get("genes"), list):
            for g in args["genes"][:4]:
                gu = str(g).strip().upper()
                if gu and gu not in requested:
                    requested.append(gu)
        if not requested:
            return ToolResult(ok=False, error="Provide 'gene' or 'genes'.")

        details: dict[str, Any] = {}
        for g in requested[:4]:
            if g not in self._dataset.valid_partners and g not in self._dataset.singles:
                details[g] = {"in_norman_library": False, "error": f"{g} is not one of the 105 Norman target genes."}
                continue
            partners = self._dataset.valid_partners.get(g, [])
            kg_txt = self._dataset.kg_text.get(g, "")
            kg_lines = " | ".join(line.strip() for line in kg_txt.splitlines()[:6])[:240]
            details[g] = {
                "in_norman_library": True,
                "kg_neighbors": self._dataset.kg_neighbors.get(g, []),
                "valid_measurable_partners": partners,
                "valid_pairs": [f"{g}_{p}" for p in partners],
                "kg_summary": kg_lines,
            }
        return ToolResult(ok=True, output={"genes": details})


class ScreenCellGemmaTool(Tool):
    """Unlimited free virtual CRISPRa prediction via Google CellGemma-E4B (single or batch up to 8)."""

    name = "screen_cellgemma"
    description = (
        "Free unlimited in-silico CRISPRa prediction from CellGemma-E4B (`decoders/norman`). "
        "Pass `perturbation` (e.g. 'MAPK1_IKZF3') OR `perturbations` (list of up to 8 valid singles/pairs) "
        "to screen promising candidates before spending scarce run_wetlab_assay budget."
    )
    parameters_schema: dict[str, Any] = {
        "type": "object",
        "properties": {
            "perturbation": {"type": "string", "description": "Single gene ('KLF1') or pair ('MAPK1_IKZF3')."},
            "perturbations": {
                "type": "array",
                "items": {"type": "string"},
                "description": "Optional list of up to 8 singles or pairs to screen together in-silico.",
            },
        },
        "required": [],
    }

    def __init__(
        self,
        dataset: NormanDataset,
        task: CombinatorialTask,
        oracle: CellGemmaNormanOracle,
        ledger: AssayLedger,
    ) -> None:
        self._dataset = dataset
        self._task = task
        self._oracle = oracle
        self._ledger = ledger

    def _screen_one(self, raw: str) -> dict[str, Any]:
        canonical = self._dataset.canonicalize_pert(raw)
        if canonical is None:
            return {
                "ok": False,
                "input": raw,
                "error": f"Not a valid single gene or measured pair in Norman 2019: {raw!r}. Check inspect_gene_kg.",
            }
        p1_pred = self._oracle.predict(canonical, self._task.p1_genes, threshold=self._task.threshold)
        p2_pred = self._oracle.predict(canonical, self._task.p2_genes, threshold=self._task.threshold)
        if not p1_pred.get("available"):
            return {"ok": False, "perturbation": canonical, "error": str(p1_pred.get("error") or "Cache missing")}
        return {
            "ok": True,
            "perturbation": canonical,
            "source": p1_pred["source"],
            self._task.p1_name: f"{p1_pred['predicted_hits']}/{len(self._task.p1_genes)} (need {self._task.p1_min_hits})",
            self._task.p2_name: f"{p2_pred['predicted_hits']}/{len(self._task.p2_genes)} (need {self._task.p2_min_hits})",
            "p1_deltas": p1_pred["marker_deltas"],
            "p2_deltas": p2_pred["marker_deltas"],
            "top_up_genes": p1_pred["top_up_genes"][:5],
        }

    def execute(self, args: dict[str, Any], ctx: ToolContext) -> ToolResult:
        _ = ctx
        self._ledger.record_cellgemma_call()
        items: list[str] = []
        if isinstance(args.get("perturbations"), list):
            items.extend(str(x).strip() for x in args["perturbations"][:8] if str(x).strip())
        raw_single = args.get("perturbation") or args.get("gene")
        if raw_single and str(raw_single).strip() not in items:
            items.append(str(raw_single).strip())

        if not items:
            return ToolResult(ok=False, error="Provide 'perturbation' or 'perturbations' list.")

        if len(items) == 1:
            res = self._screen_one(items[0])
            if not res.get("ok"):
                return ToolResult(ok=False, error=str(res.get("error")))
            res["note"] = "In-silico CellGemma-E4B estimate; confirm top leads and epistasis via run_wetlab_assay."
            return ToolResult(ok=True, output=res)

        results = [self._screen_one(x) for x in items[:8]]
        return ToolResult(
            ok=True,
            output={
                "results": results,
                "note": "In-silico CellGemma-E4B estimates; confirm top leads and epistasis via run_wetlab_assay.",
            },
        )


class RunWetlabAssayTool(Tool):
    """Budgeted blind wet-lab Perturb-seq assay against Norman 2019 ground truth (spills full profile to ArtifactStore)."""

    name = "run_wetlab_assay"
    description = (
        "Run ONE wet-lab Norman 2019 Perturb-seq assay against the strict shared assay budget (costs 1 assay for a "
        "new perturbation; re-querying an already-assayed perturbation or an invalid pair costs 0). "
        "Returns exact marker hits/deltas, valid_measurable_partners (if single gene), and spills full top-120 DEGs "
        "into ArtifactStore."
    )
    parameters_schema: dict[str, Any] = {
        "type": "object",
        "properties": {
            "perturbation": {"type": "string", "description": "Valid Norman single ('KLF1') or pair ('MAPK1_IKZF3')."},
        },
        "required": ["perturbation"],
    }

    def __init__(self, dataset: NormanDataset, ledger: AssayLedger) -> None:
        self._dataset = dataset
        self._ledger = ledger

    def execute(self, args: dict[str, Any], ctx: ToolContext) -> ToolResult:
        raw = args.get("perturbation") or args.get("pert") or ""
        res = self._ledger.run_assay(raw)
        if not res.get("ok"):
            return ToolResult(ok=False, error=str(res.get("error") or "Assay failed"))

        canonical = str(res["perturbation"])
        artifacts = []
        if ctx.store is not None:
            full_payload = self._dataset.top_degs_payload(canonical, k=120)
            ref = ctx.store.put_text(
                json.dumps(full_payload, ensure_ascii=False, indent=2),
                mime_type="application/json",
                name=f"assay_{canonical}.json",
            )
            artifacts.append(ref)
            res = dict(res)
            res["artifact_ref_id"] = ref.ref_id
        return ToolResult(ok=True, output=res, artifacts=artifacts)


def _extract_candidate_pert(candidate: Any) -> Any:
    if isinstance(candidate, dict):
        for key in ("perturbation", "pert", "pair", "candidate"):
            if key in candidate and candidate[key] is not None:
                return candidate[key]
        if "genes" in candidate:
            return candidate["genes"]
    return candidate


def make_norman_verifier(
    dataset: NormanDataset,
    task: CombinatorialTask,
    ledger: AssayLedger,
) -> CallableVerifier:
    """Create a deterministic L2 CallableVerifier sharing ``ledger`` with ``RunWetlabAssayTool``."""

    def _verify(candidate: Any, ctx: VerifyContext) -> VerificationResult:
        _ = ctx
        pert_raw = _extract_candidate_pert(candidate)
        res = ledger.run_assay(pert_raw)
        if not res.get("ok"):
            return VerificationResult(
                passed=False,
                score=0.0,
                diagnostics=str(res.get("error") or f"Invalid or over-budget candidate {candidate!r}"),
            )
        return VerificationResult(
            passed=bool(res["passed"]),
            score=float(res["score"]),
            diagnostics=str(res["diagnostics"]),
        )

    return CallableVerifier(_verify)


@dataclass
class NormanTaskBundle:
    """Self-contained bundle consumable by all 5 ARES / Rolling-ReAct arms."""

    task: CombinatorialTask
    task_id: str
    regime: str
    spec: ProblemSpec
    tools: list[Tool]
    ledger: AssayLedger
    verifier: CallableVerifier
    oracle: CellGemmaNormanOracle
    dataset: NormanDataset


def build_task_bundle(
    task_id: str,
    dataset: NormanDataset,
    oracle: CellGemmaNormanOracle,
    *,
    assay_budget: int = 10,
) -> NormanTaskBundle:
    """Build ProblemSpec, shared AssayLedger, 4 tools, and CallableVerifier for ``task_id``."""
    if task_id not in TASK_BY_ID:
        raise KeyError(f"Unknown Norman task_id={task_id!r}. Available: {sorted(TASK_BY_ID.keys())}")
    task = TASK_BY_ID[task_id]
    ledger = AssayLedger(dataset, task, budget=assay_budget)

    tools: list[Tool] = [
        SearchLibraryTool(dataset, task, oracle, ledger),
        InspectGeneKGTool(dataset, ledger),
        ScreenCellGemmaTool(dataset, task, oracle, ledger),
        RunWetlabAssayTool(dataset, ledger),
    ]
    verifier = make_norman_verifier(dataset, task, ledger)

    spec = ProblemSpec(
        goal=(
            f"[{task.task_id}] {task.title}\n"
            f"Objective: {task.objective}\n"
            f"Exact Pass Rule: {task.rule_summary}\n\n"
            "Discovery Protocol:\n"
            "1. No single gene alone can pass both programs; a valid 2-gene CRISPRa pair (GENE1_GENE2) is required. "
            "KG uses HGNC gene symbols ONLY (NOT English pathway words).\n"
            f"2. Step 1 (free): Call `search_library(markers={task.p1_genes}, only_with_pairs=True)` for {task.p1_name} "
            f"and `search_library(markers={task.p2_genes}, only_with_pairs=True)` for {task.p2_name} to rank the 105 "
            "Norman single genes using CellGemma-E4B + KG links.\n"
            "3. Step 2 (free): Call `inspect_gene_kg(genes=[...])` on top leads to get `valid_measurable_partners`, "
            "then call `screen_cellgemma(perturbations=[...])` on up to 8 valid 2-gene pairs.\n"
            f"4. Step 3 (budget={assay_budget} assays): Call `run_wetlab_assay` on top pairs or complementary singles, "
            "publish concise findings (hits + valid_measurable_partners), and propose {\"perturbation\": \"GENE1_GENE2\"}."
        ),
        constraints=[
            f"Maximum unique wet-lab assays allowed (including verification): {assay_budget}",
            f"Pass condition: {task.rule_summary}",
            "Candidate format must be {\"perturbation\": \"GENE1_GENE2\"} where the pair is measured in Norman 2019.",
            "Pass target HGNC marker gene lists (`markers=[...]`) to search_library rather than English words like 'erythroid' or 'interferon'.",
            "Always call inspect_gene_kg before run_wetlab_assay on a 2-gene pair to confirm it exists in valid_measurable_partners.",
        ],
        data_sources=[
            DataSource(
                name="norman_2019_crispra",
                kind="custom",
                uri="norman://K562_CRISPRa_105singles_131pairs",
                description="Blind Norman 2019 Perturb-seq oracle queried via run_wetlab_assay tool (strictly budgeted).",
            ),
            DataSource(
                name="cellgemma_e4b_virtual_screen",
                kind="custom",
                uri="cellgemma://google/cellgemma-e4b/decoders/norman",
                description="Free in-silico CellGemma-E4B perturbation oracle + functional gene KG queried via screen_cellgemma / inspect_gene_kg.",
            ),
        ],
        metadata={"task_id": task.task_id, "assay_budget": assay_budget},
    )

    return NormanTaskBundle(
        task=task,
        task_id=task.task_id,
        regime="norman_crispr_synergy",
        spec=spec,
        tools=tools,
        ledger=ledger,
        verifier=verifier,
        oracle=oracle,
        dataset=dataset,
    )
