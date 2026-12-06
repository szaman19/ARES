"""Norman 2019 Combinatorial CRISPRa Multi-Agent ARES Showcase."""

from examples.norman_crispr_swarm.arms import ARM_NAMES, NormanArmMetrics, run_single_arm_on_task
from examples.norman_crispr_swarm.cellgemma_oracle import (
    DEFAULT_CELLGEMMA_CACHE,
    CellGemmaNormanOracle,
    create_mock_cellgemma_oracle,
)
from examples.norman_crispr_swarm.dataset import (
    NormanDataset,
    create_mock_norman_dataset,
    load_real_norman_dataset,
)
from examples.norman_crispr_swarm.tasks import (
    TASK_BY_ID,
    TASK_DEFINITIONS,
    CombinatorialTask,
    compute_analytical_baselines,
    evaluate_perturbation,
)
from examples.norman_crispr_swarm.tools import (
    AssayLedger,
    InspectGeneKGTool,
    NormanTaskBundle,
    RunWetlabAssayTool,
    ScreenCellGemmaTool,
    SearchLibraryTool,
    build_task_bundle,
    make_norman_verifier,
)

__all__ = [
    "ARM_NAMES",
    "AssayLedger",
    "CellGemmaNormanOracle",
    "CombinatorialTask",
    "DEFAULT_CELLGEMMA_CACHE",
    "InspectGeneKGTool",
    "NormanArmMetrics",
    "NormanDataset",
    "NormanTaskBundle",
    "RunWetlabAssayTool",
    "ScreenCellGemmaTool",
    "SearchLibraryTool",
    "TASK_BY_ID",
    "TASK_DEFINITIONS",
    "build_task_bundle",
    "compute_analytical_baselines",
    "create_mock_cellgemma_oracle",
    "create_mock_norman_dataset",
    "evaluate_perturbation",
    "load_real_norman_dataset",
    "make_norman_verifier",
    "run_single_arm_on_task",
]
