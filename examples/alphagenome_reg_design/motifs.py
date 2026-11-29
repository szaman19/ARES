"""Curated TF consensus motif library and deterministic macro-action primitives."""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from typing import Any, Literal

from pydantic import BaseModel, Field

DNA_ALPHABET: tuple[str, ...] = ("A", "C", "G", "T")
_TRANSVERSION_MAP: dict[str, tuple[str, ...]] = {
    "A": ("C", "T", "G"),
    "C": ("A", "G", "T"),
    "G": ("T", "A", "C"),
    "T": ("G", "C", "A"),
}


class LockedOffsetError(ValueError):
    """Raised when a macro-action attempts to modify a locked nucleotide offset."""


class EditBudgetExceededError(ValueError):
    """Raised when a macro-action would exceed the allowed edit budget."""


class MotifSpec(BaseModel, frozen=True):
    """Definition of a regulatory transcription factor or splice motif."""

    name: str
    consensus: str
    alt_consensuses: tuple[str, ...] = ()
    role: Literal[
        "liver_activator",
        "heart_activator",
        "erythroid_activator",
        "brain_repressor",
        "splice_trap",
    ]
    description: str = ""

    @property
    def all_consensuses(self) -> tuple[str, ...]:
        """Return primary consensus followed by any valid alternate consensuses."""
        return (self.consensus, *self.alt_consensuses)


DEFAULT_MOTIFS: dict[str, MotifSpec] = {
    "HNF4A": MotifSpec(
        name="HNF4A",
        consensus="AGGTCAAAGGTCA",
        role="liver_activator",
        description="Hepatocyte nuclear factor 4 alpha DR1 activator",
    ),
    "FOXA1": MotifSpec(
        name="FOXA1",
        consensus="TGTTTAC",
        role="liver_activator",
        description="Pioneer forkhead factor liver activator",
    ),
    "CEBPA": MotifSpec(
        name="CEBPA",
        consensus="TTGCGCAA",
        role="liver_activator",
        description="CCAAT/enhancer-binding protein alpha liver activator",
    ),
    "GATA4": MotifSpec(
        name="GATA4",
        consensus="AGATAA",
        role="heart_activator",
        description="Cardiac GATA4 activator",
    ),
    "MEF2": MotifSpec(
        name="MEF2",
        consensus="CTAAAAATAG",
        role="heart_activator",
        description="Myocyte enhancer factor 2",
    ),
    "NKX2_5": MotifSpec(
        name="NKX2_5",
        consensus="TGAAGTG",
        role="heart_activator",
        description="Cardiac homeobox NKX2-5 activator",
    ),
    "GATA1": MotifSpec(
        name="GATA1",
        consensus="TGATAA",
        alt_consensuses=("AGATAA",),
        role="erythroid_activator",
        description="Erythroid master regulator GATA1",
    ),
    "KLF1": MotifSpec(
        name="KLF1",
        consensus="CCACACCCT",
        role="erythroid_activator",
        description="Erythroid Kruppel-like factor EKLF/KLF1",
    ),
    "REST": MotifSpec(
        name="REST",
        consensus="TTCAGCACCATGGACAGCGCC",
        role="brain_repressor",
        description="NRSF/REST neuronal repressor element",
    ),
    "SPLICE_DONOR": MotifSpec(
        name="SPLICE_DONOR",
        consensus="GTAAGT",
        role="splice_trap",
        description="Canonical 5' splice donor consensus (GT-AAGT)",
    ),
    "SPLICE_ACCEPTOR": MotifSpec(
        name="SPLICE_ACCEPTOR",
        consensus="TTTCAG",
        alt_consensuses=("TCTCAG", "CTCCAG"),
        role="splice_trap",
        description="Canonical 3' splice acceptor polypyrimidine-CAG context",
    ),
}


class MotifSlot(BaseModel):
    """Candidate genomic slot within an editable window for regulatory macro-actions."""

    slot_id: int
    offset: int
    motif_name: str
    current_seq: str
    target_seq: str
    hamming_dist: int
    role: str


class MacroActionResult(BaseModel):
    """Deterministic outcome of applying a regulatory macro-action."""

    seq: str
    action_type: Literal["complete_motif", "disrupt_motif", "revert_edit"]
    slot_id: int
    offset: int
    motif_name: str
    changed_offsets: list[int] = Field(default_factory=list)
    total_edits: int
    applied: bool = True
    description: str = ""


def hamming_distance(a: str, b: str) -> int:
    """Compute Hamming distance between two equal-length DNA strings."""
    if len(a) != len(b):
        raise ValueError(f"Sequence lengths must match ({len(a)} != {len(b)})")
    return sum(1 for x, y in zip(a.upper(), b.upper(), strict=True) if x != y)


def count_edits(seq: str, base_seq: str) -> int:
    """Count total nucleotide substitutions between ``seq`` and ``base_seq``."""
    return hamming_distance(seq, base_seq)


def find_splice_trap_offsets(seq: str) -> list[tuple[int, str]]:
    """Detect cryptic canonical donor (GTAAGT / GGT-GT) and acceptor (CAG) splice contexts."""
    upper = seq.upper()
    hits: list[tuple[int, str]] = []
    for idx in range(len(upper) - 5):
        k6 = upper[idx : idx + 6]
        if k6 == "GTAAGT":
            hits.append((idx, "GTAAGT_donor"))
        elif k6 in ("TTTCAG", "TCTCAG", "CTCCAG", "TTTTAG", "CAGGTA"):
            hits.append((idx, f"{k6}_splice_context"))
    for idx in range(1, len(upper) - 3):
        if upper[idx : idx + 3] == "CAG" and upper[idx - 1] in ("C", "T") and upper[idx + 3 : idx + 4] in ("G", "A"):
            hits.append((idx, "CAG_acceptor_context"))
    for idx in range(len(upper) - 3):
        if upper[idx : idx + 4] in ("AGGT", "CGGT") and upper[idx + 4 : idx + 5] in ("A", "G"):
            hits.append((idx, "GT_donor_context"))
    return hits


def _normalize_motifs(
    motifs: Mapping[str, str | MotifSpec] | Sequence[MotifSpec] | None,
) -> list[MotifSpec]:
    if motifs is None:
        return list(DEFAULT_MOTIFS.values())
    if isinstance(motifs, Mapping):
        specs: list[MotifSpec] = []
        for name, val in motifs.items():
            if isinstance(val, MotifSpec):
                specs.append(val)
            else:
                specs.append(
                    MotifSpec(
                        name=name,
                        consensus=str(val).upper(),
                        role="liver_activator",
                    )
                )
        return specs
    return list(motifs)


def scan_motif_slots(
    window_seq: str,
    motifs: Mapping[str, str | MotifSpec] | Sequence[MotifSpec] | None = None,
    max_hamming: int = 3,
) -> list[MotifSlot]:
    """Scan ``window_seq`` for candidate motif slots within ``max_hamming`` mismatches."""
    upper = window_seq.upper()
    specs = _normalize_motifs(motifs)
    raw_slots: list[MotifSlot] = []

    for spec in specs:
        consensuses = spec.all_consensuses
        motif_len = len(spec.consensus)
        if motif_len > len(upper):
            continue
        for offset in range(len(upper) - motif_len + 1):
            sub = upper[offset : offset + motif_len]
            best_target = spec.consensus
            best_dist = motif_len + 1
            for cand_target in consensuses:
                if len(cand_target) != motif_len:
                    continue
                dist = hamming_distance(sub, cand_target)
                if dist < best_dist:
                    best_dist = dist
                    best_target = cand_target
            if best_dist <= max_hamming:
                raw_slots.append(
                    MotifSlot(
                        slot_id=0,
                        offset=offset,
                        motif_name=spec.name,
                        current_seq=sub,
                        target_seq=best_target,
                        hamming_dist=best_dist,
                        role=spec.role,
                    )
                )

    raw_slots.sort(key=lambda s: (s.hamming_dist, s.offset, s.motif_name))
    return [
        slot.model_copy(update={"slot_id": idx})
        for idx, slot in enumerate(raw_slots)
    ]


def _creates_splice_trap(seq: str, offset: int, length: int) -> bool:
    """Check if editing ``[offset, offset + length)`` introduces a splice trap nearby."""
    start = max(0, offset - 6)
    end = min(len(seq), offset + length + 6)
    local_hits = find_splice_trap_offsets(seq[start:end])
    return len(local_hits) > 0


def _choose_disrupted_subseq(
    window_seq: str,
    slot: MotifSlot,
    locked_set: set[int],
) -> str:
    """Construct a deterministic 3-bp disrupted sequence avoiding locked offsets and splice traps."""
    length = len(slot.target_seq)
    mutable_local = [
        i for i in range(length) if (slot.offset + i) not in locked_set
    ]
    if not mutable_local:
        raise LockedOffsetError(
            f"All positions of slot {slot.slot_id} ({slot.motif_name}@{slot.offset}) are locked"
        )

    # Prefer central positions to maximally abolish TF binding with at most 3 edits.
    center = length / 2.0
    ordered_local = sorted(mutable_local, key=lambda idx: (abs(idx - center), idx))
    target_flips = min(3, len(ordered_local))
    chosen_indices = ordered_local[:target_flips]

    chars = list(window_seq.upper())
    base_slice = list(slot.current_seq.upper())

    def _search_replacement(pos_idx: int, cur_slice: list[str]) -> list[str] | None:
        if pos_idx >= len(chosen_indices):
            trial_seq = "".join(
                chars[: slot.offset] + cur_slice + chars[slot.offset + length :]
            )
            if hamming_distance("".join(cur_slice), slot.target_seq) >= min(3, target_flips):
                if not _creates_splice_trap(trial_seq, slot.offset, length):
                    return cur_slice
            return None

        local_i = chosen_indices[pos_idx]
        orig_base = base_slice[local_i]
        for alt in _TRANSVERSION_MAP.get(orig_base, DNA_ALPHABET):
            if alt == slot.target_seq[local_i]:
                continue
            cur_slice[local_i] = alt
            found = _search_replacement(pos_idx + 1, cur_slice)
            if found is not None:
                return found
        cur_slice[local_i] = orig_base
        return None

    replaced = _search_replacement(0, list(base_slice))
    if replaced is not None:
        return "".join(replaced)

    # Fallback: flip mutable bases without splice-trap filter if unavoidable.
    fallback = list(base_slice)
    for local_i in chosen_indices:
        orig_base = fallback[local_i]
        for alt in _TRANSVERSION_MAP.get(orig_base, DNA_ALPHABET):
            if alt != slot.target_seq[local_i]:
                fallback[local_i] = alt
                break
    return "".join(fallback)


def _resolve_action_fields(action: Any) -> tuple[str, int]:
    if isinstance(action, Mapping):
        action_type = str(action["action_type"])
        slot_id = int(action["slot_id"])
    else:
        action_type = str(getattr(action, "action_type"))
        slot_id = int(getattr(action, "slot_id"))
    if action_type not in ("complete_motif", "disrupt_motif", "revert_edit"):
        raise ValueError(f"Unsupported action_type {action_type!r}")
    return action_type, slot_id


def apply_macro_action(
    window_seq: str,
    base_seq: str,
    action: Any,
    edit_budget: int,
    locked_offsets: Iterable[int] = (),
    slots: Sequence[MotifSlot] | None = None,
) -> MacroActionResult:
    """Deterministically apply a motif macro-action while enforcing locked offsets & edit budget."""
    upper_win = window_seq.upper()
    upper_base = base_seq.upper()
    if len(upper_win) != len(upper_base):
        raise ValueError("window_seq and base_seq must have identical length")

    action_type, slot_id = _resolve_action_fields(action)
    resolved_slots = list(slots) if slots is not None else scan_motif_slots(upper_win)
    slot_map = {s.slot_id: s for s in resolved_slots}
    if slot_id not in slot_map:
        raise ValueError(f"Unknown motif slot_id {slot_id}; available={sorted(slot_map)}")
    slot = slot_map[slot_id]

    locked_set = {int(i) for i in locked_offsets}
    motif_len = len(slot.target_seq)
    if slot.offset < 0 or slot.offset + motif_len > len(upper_win):
        raise ValueError(f"Slot {slot_id} offset {slot.offset} out of bounds")

    current_sub = upper_win[slot.offset : slot.offset + motif_len]
    slot_live = slot.model_copy(
        update={
            "current_seq": current_sub,
            "hamming_dist": hamming_distance(current_sub, slot.target_seq),
        }
    )

    if action_type == "complete_motif":
        new_sub = slot_live.target_seq.upper()
    elif action_type == "disrupt_motif":
        new_sub = _choose_disrupted_subseq(upper_win, slot_live, locked_set)
    else:  # revert_edit
        new_sub = upper_base[slot_live.offset : slot_live.offset + motif_len]

    changed_offsets: list[int] = []
    win_chars = list(upper_win)
    for local_i, new_base in enumerate(new_sub):
        global_offset = slot_live.offset + local_i
        if win_chars[global_offset] != new_base:
            if global_offset in locked_set:
                raise LockedOffsetError(
                    f"Edit forbidden at locked offset {global_offset} "
                    f"(attempted by {action_type} on {slot_live.motif_name}@{slot_live.offset})"
                )
            win_chars[global_offset] = new_base
            changed_offsets.append(global_offset)

    candidate_seq = "".join(win_chars)
    total_edits = count_edits(candidate_seq, upper_base)
    if total_edits > edit_budget:
        raise EditBudgetExceededError(
            f"Macro-action {action_type} on {slot_live.motif_name}@{slot_live.offset} "
            f"requires {total_edits} total edits, exceeding edit_budget={edit_budget}"
        )

    return MacroActionResult(
        seq=candidate_seq,
        action_type=action_type,  # type: ignore[arg-type]
        slot_id=slot_live.slot_id,
        offset=slot_live.offset,
        motif_name=slot_live.motif_name,
        changed_offsets=changed_offsets,
        total_edits=total_edits,
        applied=True,
        description=(
            f"{action_type}({slot_live.motif_name}@{slot_live.offset}): "
            f"{current_sub}->{new_sub} ({len(changed_offsets)} bp changed, total_edits={total_edits})"
        ),
    )
