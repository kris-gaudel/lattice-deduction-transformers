"""Forensic K=1 replay for minesweeper LDT evaluation.

Runs a single-chain solve with per-step instrumentation to attribute failed
puzzles to unsound deductions vs. wrong branches, localize unsound eliminations
by clue context, and break down conflict detection by local (empty-cell) vs.
global (GT-infeasible without empty cell) contradictions.

Usage (Modal):
    uv run modal run --detach experiments/minesweeper/forensics.py \\
        --checkpoint /checkpoints/minesweeper/<ckpt>.pt \\
        --n-eval 1000

Usage (local import):
    from experiments.minesweeper.forensics import run_batch_forensics, aggregate_forensics
"""

from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass, field

import modal
import numpy as np
import torch
from torch import nn

from lattice_diffusion.models.looped_transformer import LoopedTransformerConfig, PowersetModel
from lattice_diffusion.modal.image import (
    CHECKPOINT_MOUNT,
    DATA_MOUNT,
    checkpoint_volume,
    data_volume,
    hf_secret,
    image,
)
from lattice_diffusion.training.utils.checkpoint import load_checkpoint

from experiments.minesweeper.data import MinesweeperConfig, MinesweeperDataset, N_CHANNELS
from experiments.sudoku.dpll import StepConfig, dpll_step
from experiments.sudoku.ema import swap_in_ema_if_present


# ---------------------------------------------------------------------------
# Constraint context for unsound eliminations
# ---------------------------------------------------------------------------

CellStatus = tuple[str, ...]


def _cell_status(state_row: torch.Tensor) -> CellStatus:
    """Return pinned/unknown status for one cell's state row [C]."""
    alive = (state_row > 0.5).nonzero(as_tuple=False).squeeze(-1)
    if alive.numel() == 0:
        return ("empty",)
    if alive.numel() == 1:
        ch = int(alive.item())
        if ch == 0:
            return ("mine",)
        return ("safe", ch - 1)
    return ("unknown",)


def _clue_hidden_neighbors(
    state: torch.Tensor,
    rows: int,
    cols: int,
    clue_s: int,
) -> tuple[int, list[int]]:
    """Return (remaining_mines, hidden_neighbor_indices) for a revealed clue."""
    cr, cc = clue_s // cols, clue_s % cols
    status = _cell_status(state[clue_s])
    if status[0] != "safe":
        return 0, []
    count = status[1]
    pinned_mines = 0
    hidden: list[int] = []
    for dr in (-1, 0, 1):
        for dc in (-1, 0, 1):
            if dr == 0 and dc == 0:
                continue
            nr, nc = cr + dr, cc + dc
            if not (0 <= nr < rows and 0 <= nc < cols):
                continue
            ns = nr * cols + nc
            nst = _cell_status(state[ns])
            if nst[0] == "mine":
                pinned_mines += 1
            elif nst[0] == "unknown":
                hidden.append(ns)
    return count - pinned_mines, hidden


def classify_elimination_context(
    state: torch.Tensor,
    rows: int,
    cols: int,
    eliminated_s: int,
) -> str:
    """Classify where an unsound elimination occurred.

    Returns one of:
      ``disjunctive`` — cell sits in a cardinality (one-of-N) clue neighborhood
      ``forced``      — local counting already forces all hidden neighbors
      ``other``       — not adjacent to a qualifying clue context
    """
    er, ec = eliminated_s // cols, eliminated_s % cols
    tags: list[str] = []
    for dr in (-1, 0, 1):
        for dc in (-1, 0, 1):
            if dr == 0 and dc == 0:
                continue
            nr, nc = er + dr, ec + dc
            if not (0 <= nr < rows and 0 <= nc < cols):
                continue
            clue_s = nr * cols + nc
            remaining, hidden = _clue_hidden_neighbors(state, rows, cols, clue_s)
            if eliminated_s not in hidden:
                continue
            h = len(hidden)
            if h == 0:
                continue
            if remaining <= 0:
                tags.append("forced")
            elif remaining >= h:
                tags.append("forced")
            elif 0 < remaining < h:
                tags.append("disjunctive")
            else:
                tags.append("other")
    if "disjunctive" in tags:
        return "disjunctive"
    if "forced" in tags:
        return "forced"
    return "other"


# ---------------------------------------------------------------------------
# Per-puzzle forensic replay
# ---------------------------------------------------------------------------

@dataclass
class ForensicResult:
    puzzle_idx: int
    puzzle_id: int | None = None
    outcome: str = "timeout"          # correct | wrong | timeout
    round_solved: int = -1
    n_resets: int = 0
    n_rounds: int = 0
    model_calls: int = 0

    # First event that removed GT from the lattice.
    first_kill_round: int | None = None
    first_kill_mechanism: str | None = None   # deduction | branch
    conflict_at_first_kill: bool | None = None

    # Wrong-puzzle attribution (None for correct/timeouts with no GT kill).
    failure_cause: str | None = None          # deduction | branch | mixed | timeout

    had_unsound_deduction: bool = False
    had_wrong_branch: bool = False
    n_unsound_deductions: int = 0
    n_wrong_branches: int = 0
    unsound_by_context: dict[str, int] = field(default_factory=dict)

    # Conflict detection breakdown (per chain-round with GT conflict label).
    gt_conflict_steps: int = 0
    gt_conflict_caught: int = 0
    gt_conflict_missed: int = 0
    gt_conflict_missed_global: int = 0
    gt_conflict_missed_local: int = 0
    conflict_tp_via_empty: int = 0
    conflict_tp_via_cls: int = 0

    def to_dict(self) -> dict:
        return asdict(self)


def _gt_conflict_row(
    state: torch.Tensor,
    deduce_mask: torch.Tensor,
    gt_bool: torch.Tensor,
) -> bool:
    """True when some in-puzzle cell lost its GT bit this deduce step."""
    gt_alive_post = (state > 0.5) & gt_bool & ~deduce_mask
    return not gt_alive_post.all().item()


def _empty_cell_row(state_post_deduce: torch.Tensor, vd: int) -> bool:
    n_alive = state_post_deduce[..., :vd].sum(dim=-1)
    return bool((n_alive == 0).any().item())


def run_single_puzzle_forensics(
    model,
    x: torch.Tensor,
    y: torch.Tensor,
    given_mask: torch.Tensor,
    step_cfg: StepConfig,
    *,
    max_rounds: int,
    rows: int,
    cols: int,
    puzzle_idx: int = 0,
    puzzle_id: int | None = None,
) -> ForensicResult:
    """K=1 solve with per-step forensic bookkeeping."""
    vd = step_cfg.vocab_dim if step_cfg.vocab_dim is not None else N_CHANNELS
    state = x.unsqueeze(0).clone()
    original = x.unsqueeze(0).clone()
    gm = given_mask.unsqueeze(0)
    gt_bool = (y > 0.5).unsqueeze(0)  # [1, S, C] bool one-hot

    res = ForensicResult(
        puzzle_idx=puzzle_idx,
        puzzle_id=puzzle_id,
        unsound_by_context={"disjunctive": 0, "forced": 0, "other": 0},
    )

    first_kill_set = False

    for round_idx in range(max_rounds):
        res.n_rounds = round_idx + 1
        res.model_calls += 1
        pre_state = state.clone()

        with torch.no_grad():
            new_state, conflict, just_solved, _, info = dpll_step(
                model, state, gm, step_cfg, want_stats=True,
            )

        deduce_mask = info["deduce_mask"]  # [1, S, C] canonical
        state_post_deduce = pre_state.masked_fill(deduce_mask, 0.0)

        # --- unsound deductions ---
        bit_was_gt_alive = (pre_state > 0.5) & gt_bool
        unsound = deduce_mask & bit_was_gt_alive
        n_unsound = int(unsound.sum().item())
        if n_unsound > 0:
            res.had_unsound_deduction = True
            res.n_unsound_deductions += n_unsound
            unsound_cells = unsound[0].any(dim=-1).nonzero(as_tuple=False).squeeze(-1)
            if unsound_cells.dim() == 0:
                unsound_cells = unsound_cells.unsqueeze(0)
            for s in unsound_cells.tolist():
                ctx = classify_elimination_context(pre_state[0], rows, cols, int(s))
                res.unsound_by_context[ctx] = res.unsound_by_context.get(ctx, 0) + 1
            if not first_kill_set:
                res.first_kill_round = round_idx
                res.first_kill_mechanism = "deduction"
                res.conflict_at_first_kill = bool(conflict[0].item())
                first_kill_set = True

        # --- wrong branches ---
        pre_multi = pre_state[0, :, :vd].sum(dim=-1) > 1
        post_deduce_multi = state_post_deduce[0, :, :vd].sum(dim=-1) > 1
        post_single = new_state[0, :, :vd].sum(dim=-1) == 1
        branch_cells = pre_multi & post_single & post_deduce_multi
        if branch_cells.any():
            branch_idx = branch_cells.nonzero(as_tuple=False).squeeze(-1)
            if branch_idx.dim() == 0:
                branch_idx = branch_idx.unsqueeze(0)
            for s in branch_idx.tolist():
                s = int(s)
                pinned = int(new_state[0, s, :vd].argmax().item())
                gt_ch = int(gt_bool[0, s, :vd].float().argmax().item())
                if pinned != gt_ch:
                    res.had_wrong_branch = True
                    res.n_wrong_branches += 1
                    if not first_kill_set:
                        res.first_kill_round = round_idx
                        res.first_kill_mechanism = "branch"
                        res.conflict_at_first_kill = bool(conflict[0].item())
                        first_kill_set = True

        # --- conflict breakdown ---
        gt_conf = _gt_conflict_row(pre_state[0], deduce_mask[0], gt_bool[0])
        empty_cell = _empty_cell_row(state_post_deduce[0], vd)
        cls_fires = info["n_conflict_cls"] > 0
        detected = bool(conflict[0].item())

        if gt_conf:
            res.gt_conflict_steps += 1
            if detected:
                res.gt_conflict_caught += 1
                if empty_cell:
                    res.conflict_tp_via_empty += 1
                if cls_fires:
                    res.conflict_tp_via_cls += 1
            else:
                res.gt_conflict_missed += 1
                if empty_cell:
                    res.gt_conflict_missed_local += 1
                else:
                    res.gt_conflict_missed_global += 1

        # --- advance / reset ---
        if conflict[0]:
            res.n_resets += 1
            state = original.clone()
        else:
            state = new_state

        if just_solved[0]:
            res.round_solved = round_idx
            pred_idx = new_state[0].argmax(dim=-1)
            gt_idx = y.argmax(dim=-1)
            is_correct = bool((pred_idx == gt_idx).all().item())
            res.outcome = "correct" if is_correct else "wrong"
            break
    else:
        res.outcome = "timeout"

    if res.outcome == "wrong":
        if res.had_unsound_deduction and res.had_wrong_branch:
            res.failure_cause = "mixed"
        elif res.first_kill_mechanism == "deduction":
            res.failure_cause = "deduction"
        elif res.first_kill_mechanism == "branch":
            res.failure_cause = "branch"
        else:
            res.failure_cause = "unknown"
    elif res.outcome == "timeout":
        res.failure_cause = "timeout"

    return res


def run_batch_forensics(
    model,
    x: torch.Tensor,
    y: torch.Tensor,
    given_mask: torch.Tensor,
    step_cfg: StepConfig,
    *,
    max_rounds: int,
    rows: int,
    cols: int,
    puzzle_ids: list[int] | None = None,
    verbose: bool = True,
) -> list[ForensicResult]:
    """Run forensic replay on a batch of puzzles (sequential K=1)."""
    n = x.shape[0]
    if puzzle_ids is None:
        puzzle_ids = list(range(n))
    results: list[ForensicResult] = []
    for i in range(n):
        fr = run_single_puzzle_forensics(
            model, x[i], y[i], given_mask[i], step_cfg,
            max_rounds=max_rounds, rows=rows, cols=cols,
            puzzle_idx=i, puzzle_id=puzzle_ids[i],
        )
        results.append(fr)
        if verbose and (i + 1) % 50 == 0:
            print(f"  forensics {i + 1}/{n} …", flush=True)
    return results


def aggregate_forensics(results: list[ForensicResult]) -> dict:
    """Summarize a list of ForensicResult records."""
    n = len(results)
    by_outcome = {"correct": 0, "wrong": 0, "timeout": 0}
    failure_causes: dict[str, int] = {}
    unsound_ctx: dict[str, int] = {"disjunctive": 0, "forced": 0, "other": 0}
    totals = {
        "gt_conflict_steps": 0,
        "gt_conflict_caught": 0,
        "gt_conflict_missed": 0,
        "gt_conflict_missed_global": 0,
        "gt_conflict_missed_local": 0,
        "conflict_tp_via_empty": 0,
        "conflict_tp_via_cls": 0,
        "n_unsound_deductions": 0,
        "n_wrong_branches": 0,
    }
    for r in results:
        by_outcome[r.outcome] = by_outcome.get(r.outcome, 0) + 1
        if r.failure_cause:
            failure_causes[r.failure_cause] = failure_causes.get(r.failure_cause, 0) + 1
        for k, v in r.unsound_by_context.items():
            unsound_ctx[k] = unsound_ctx.get(k, 0) + v
        for k in totals:
            if k in ("n_unsound_deductions", "n_wrong_branches"):
                totals[k] += getattr(r, k)
            else:
                totals[k] += getattr(r, k)

    wrong = [r for r in results if r.outcome == "wrong"]
    missed_branch = sum(
        1 for r in wrong
        if r.failure_cause in ("branch", "mixed")
        and r.conflict_at_first_kill is False
    )

    return {
        "n_puzzles": n,
        "outcome": by_outcome,
        "failure_causes_wrong_only": {
            k: v for k, v in failure_causes.items()
            if k in ("deduction", "branch", "mixed", "unknown")
        },
        "wrong_with_missed_conflict_at_first_kill": missed_branch,
        "unsound_eliminations_by_context": unsound_ctx,
        "conflict_breakdown": totals,
        "conflict_recall_on_gt_steps": (
            totals["gt_conflict_caught"] / max(totals["gt_conflict_steps"], 1)
        ),
        "global_miss_rate": (
            totals["gt_conflict_missed_global"] / max(totals["gt_conflict_missed"], 1)
        ),
    }


def load_eval_record_ids(path: str, n_puzzles: int | None, seed: int) -> list[int]:
    """Return dataset record ``id`` fields aligned with MinesweeperDataset sampling."""
    records: list[dict] = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    indices = list(range(len(records)))
    if n_puzzles is not None and n_puzzles < len(records):
        rng = np.random.default_rng(seed)
        indices = sorted(rng.choice(len(records), size=n_puzzles, replace=False).tolist())
    return [records[i].get("id", i) for i in indices]


# ---------------------------------------------------------------------------
# Modal entrypoint
# ---------------------------------------------------------------------------

app = modal.App("minesweeper-forensics")


@app.function(
    image=image,
    gpu="B200",
    timeout=7200,
    secrets=[hf_secret],
    volumes={DATA_MOUNT: data_volume, CHECKPOINT_MOUNT: checkpoint_volume},
)
def run(
    checkpoint: str,
    n_eval: int = 1000,
    threshold: float = 0.10,
    temp_decide: float = 1.5,
    cls_threshold: float = 0.6,
    max_rounds: int = 1000,
    augment: bool = True,
    dropout_p: float = 0.05,
    out_suffix: str = ".forensics.json",
    seed: int = 200,
):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.set_float32_matmul_precision("high")
    print(f"Loading: {checkpoint}", flush=True)
    ckpt = load_checkpoint(checkpoint)
    cfg = LoopedTransformerConfig(**ckpt["model_cfg"])
    model = PowersetModel(cfg)
    model.load_state_dict(ckpt["model_state_dict"])
    model.to(device).eval()
    swap_in_ema_if_present(model, ckpt)

    if dropout_p > 0.0:
        for m in model.modules():
            if isinstance(m, nn.Dropout):
                m.p = dropout_p
            elif isinstance(m, nn.MultiheadAttention):
                m.dropout = dropout_p
        model.train()

    test_path = f"{DATA_MOUNT}/minesweeper/test.jsonl"
    eval_ds = MinesweeperDataset(MinesweeperConfig(
        train_path=f"{DATA_MOUNT}/minesweeper/train.jsonl",
        test_path=test_path,
        split="test",
        n_puzzles=n_eval,
        batch_size=n_eval,
        seed=seed,
        augment_dihedral=False,
    ))
    side = eval_ds._side  # noqa: SLF001
    x_all, sols_all, sat = eval_ds.next_batch()
    eval_ds.close()
    y_all = sols_all[:, 0]
    sat_mask = sat.bool()
    x = x_all[sat_mask].to(device).float()
    y = y_all[sat_mask].to(device).float()
    given_mask = (x.sum(dim=-1) == 1)
    n = x.shape[0]
    rows = cols = side
    puzzle_ids = load_eval_record_ids(test_path, n_eval, seed)

    step_cfg = StepConfig(
        threshold=threshold,
        temp_decide=temp_decide,
        cls_threshold=cls_threshold,
        augment=augment,
        augment_dihedral=True,
        permute_digits=False,
    )
    print(
        f"Forensics K=1 on {n} puzzles | cls_threshold={cls_threshold} "
        f"max_rounds={max_rounds}",
        flush=True,
    )

    t0 = time.time()
    results = run_batch_forensics(
        model, x, y, given_mask, step_cfg,
        max_rounds=max_rounds, rows=rows, cols=cols,
        puzzle_ids=puzzle_ids[:n],
    )
    elapsed = time.time() - t0
    summary = aggregate_forensics(results)

    print(f"\n{'='*60}\nFORENSICS SUMMARY ({n} puzzles, K=1)\n{'='*60}", flush=True)
    print(f"  outcomes: {summary['outcome']}", flush=True)
    print(f"  wrong failure causes: {summary['failure_causes_wrong_only']}", flush=True)
    print(f"  unsound by context: {summary['unsound_eliminations_by_context']}", flush=True)
    cb = summary["conflict_breakdown"]
    print(
        f"  GT-conflict recall: {summary['conflict_recall_on_gt_steps']:.3f}  "
        f"(caught={cb['gt_conflict_caught']}/{cb['gt_conflict_steps']})",
        flush=True,
    )
    print(
        f"  missed global: {cb['gt_conflict_missed_global']}  "
        f"missed local: {cb['gt_conflict_missed_local']}  "
        f"TP via empty: {cb['conflict_tp_via_empty']}  "
        f"TP via cls: {cb['conflict_tp_via_cls']}",
        flush=True,
    )
    print(f"  wall: {elapsed:.0f}s", flush=True)

    out = {
        "checkpoint": checkpoint,
        "n_eval": n,
        "solver_config": {
            "threshold": threshold,
            "temp_decide": temp_decide,
            "cls_threshold": cls_threshold,
            "max_rounds": max_rounds,
            "augment": augment,
            "n_chains": 1,
        },
        "summary": summary,
        "wall_seconds": elapsed,
    }
    eval_path = checkpoint.replace(".pt", out_suffix)
    with open(eval_path, "w") as f:
        json.dump(out, f, indent=2)

    jsonl_path = checkpoint.replace(".pt", out_suffix.replace(".json", ".jsonl"))
    with open(jsonl_path, "w") as fh:
        fh.write(json.dumps({"kind": "header", **out}) + "\n")
        for r in results:
            fh.write(json.dumps({"kind": "puzzle", **r.to_dict()}) + "\n")
    checkpoint_volume.commit()
    print(f"Wrote {eval_path}", flush=True)
    return out


@app.local_entrypoint()
def entrypoint(
    checkpoint: str,
    n_eval: int = 1000,
    threshold: float = 0.10,
    temp_decide: float = 1.5,
    cls_threshold: float = 0.6,
    max_rounds: int = 1000,
    augment: bool = True,
    dropout_p: float = 0.05,
    out_suffix: str = ".forensics.json",
    seed: int = 200,
):
    result = run.remote(
        checkpoint=checkpoint,
        n_eval=n_eval,
        threshold=threshold,
        temp_decide=temp_decide,
        cls_threshold=cls_threshold,
        max_rounds=max_rounds,
        augment=augment,
        dropout_p=dropout_p,
        out_suffix=out_suffix,
        seed=seed,
    )
    print(f"\nFinal: {result}", flush=True)
