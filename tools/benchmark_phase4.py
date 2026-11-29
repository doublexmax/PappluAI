from __future__ import annotations

import argparse
import cProfile
from itertools import islice
import json
from pathlib import Path
from pstats import SortKey, Stats
import resource
from statistics import median
from time import perf_counter
from uuid import UUID

import torch

from src.evaluation.arena import CheckpointPolicy, Deal, run_matches
from src.model.encoding import SCHEMA
from src.model.network import load_checkpoint
from src.training.train import Learner, TrainConfig, Trajectories, TrajectoryBatch, _BatchIndex, vtrace


def prepare(checkpoint: Path, output: Path) -> None:
    policy = CheckpointPolicy(checkpoint, sample=True, precision="bf16", record=True)
    matches = run_matches((Deal(seed, (0,)) for seed in range(720_000, 720_160)), (policy,), policy.game, tables=32)
    results = list(islice((result for result in matches if result.action_count == 120), 48))
    assert len(results) == 48
    Trajectories.from_results(results, 0, str(UUID(int=1))).save(output)


def batch_from(rollouts: Path) -> tuple[TrajectoryBatch, TrajectoryBatch]:
    batch = Trajectories.load(rollouts)
    seats = next(iter(_BatchIndex.from_batch(batch).buckets.values()))
    assert len(seats) == 48 and all(seat.action.numel() == 120 for seat in seats)
    return TrajectoryBatch.pack(tuple(seats[24:])), TrajectoryBatch.pack(tuple(seats[:24]))


def update(args: argparse.Namespace) -> dict:
    config = {"precision": "bf16", "batch_size": 24, "torch_threads": 6, "c_bar": 0.85}
    if "unroll_steps" in TrainConfig.__dataclass_fields__:
        config["unroll_steps"] = args.steps
    learner = Learner(load_checkpoint(args.checkpoint, SCHEMA).network, TrainConfig(**config))
    batch, warmup = batch_from(args.rollouts)
    learner.update(warmup)
    profiler = cProfile.Profile() if args.profile else None
    start = perf_counter()
    if profiler:
        profiler.enable()
    stats = learner.update(batch)
    if profiler:
        profiler.disable()
    elapsed = perf_counter() - start
    if profiler:
        with args.profile.open("w", encoding="utf-8") as stream:
            Stats(profiler, stream=stream).sort_stats(SortKey.CUMULATIVE).print_stats(30)
    assert learner.version == 2 and stats.grad_norm > 0
    assert {int(state["step"]) for state in learner.optimizer.state.values()} == {2}
    ran = getattr(stats, "trained_steps", 24 * 120)
    assert ran == 24 * min(args.steps, 120)
    target_us = None
    if hasattr(batch, "behavior_value"):
        value = batch.behavior_value
        inputs = (torch.zeros_like(value), batch.reward, batch.discount, value, torch.zeros(value.size(0)))
        timings = []
        for _ in range(128):
            tick = perf_counter()
            vtrace(*inputs, rho_bar=1.0, c_bar=0.85)
            timings.append(1e6 * (perf_counter() - tick))
        target_us = median(timings)
    return {
        "seconds": elapsed, "updates": 1, "trajectories": 24, "available_steps": 24 * 120, "trained_steps": ran,
        "loss": stats.loss, "grad_norm": stats.grad_norm, "max_rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        "target_median_us": target_us, "errors": 0,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=("prepare", "update"))
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--rollouts", type=Path)
    parser.add_argument("--steps", type=int, default=12)
    parser.add_argument("--profile", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(6)
    if args.mode == "prepare":
        prepare(args.checkpoint, args.rollouts)
    else:
        print(json.dumps(update(args), allow_nan=False))


if __name__ == "__main__":
    main()
