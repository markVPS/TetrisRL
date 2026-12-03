"""Deterministic, seed-matched evaluation for Tetris policy checkpoints."""

from __future__ import annotations

import argparse
import json
import random
import statistics
from pathlib import Path
from typing import Iterable

import torch
import torch.nn as nn

from env import TetrisEnv, legal_action_indices
from models import AgentState, TetrisMLP
from train import get_best_action


def _summary(values: list[float | int]) -> dict[str, float | int]:
    return {
        "mean": statistics.mean(values),
        "median": statistics.median(values),
        "min": min(values),
        "max": max(values),
    }


def evaluate_model(
    model: nn.Module,
    seeds: Iterable[int],
    *,
    max_steps_per_game: int = 5_000,
) -> dict[str, object]:
    """Evaluate a greedy policy on reproducible piece sequences."""
    if max_steps_per_game < 1:
        raise ValueError("max_steps_per_game must be positive")
    seed_list = list(seeds)
    if not seed_list:
        raise ValueError("at least one evaluation seed is required")

    random_state = random.getstate()
    was_training = model.training
    model.eval()
    games: list[dict[str, float | int]] = []
    try:
        for seed in seed_list:
            random.seed(seed)
            env = TetrisEnv()
            board = env.reset()
            env.current_piece = env._get_random_piece()
            env.next_piece = env._get_random_piece()
            total_reward = 0.0
            lines = 0
            pieces = 0
            done = False

            while not done and pieces < max_steps_per_game:
                state: AgentState = (
                    [row[:] for row in board],
                    env.current_piece.model_copy(deep=True),
                    env.next_piece.model_copy(deep=True),
                )
                if not legal_action_indices(state[0], state[1]):
                    break
                action, rotation, column = get_best_action(state, model)
                result = env.step(action, rotation, column, pieces)
                board = result.board
                done = result.done
                total_reward += result.reward
                lines += result.info["lines_cleared"]
                pieces += 1

            games.append(
                {
                    "seed": seed,
                    "pieces": pieces,
                    "lines": lines,
                    "reward": total_reward,
                }
            )
    finally:
        random.setstate(random_state)
        model.train(was_training)

    return {
        "game_count": len(games),
        "max_steps_per_game": max_steps_per_game,
        "pieces": _summary([game["pieces"] for game in games]),
        "lines": _summary([game["lines"] for game in games]),
        "reward": _summary([game["reward"] for game in games]),
        "games": games,
    }


def evaluate_checkpoint(
    checkpoint_path: Path,
    seeds: Iterable[int],
    *,
    max_steps_per_game: int = 5_000,
    device: torch.device | None = None,
) -> dict[str, object]:
    """Load one compatible checkpoint and return its evaluation report."""
    selected_device = device or torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )
    model = TetrisMLP().to(selected_device)
    model.load_state_dict(
        torch.load(checkpoint_path, map_location=selected_device, weights_only=True)
    )
    result = evaluate_model(model, seeds, max_steps_per_game=max_steps_per_game)
    result["checkpoint"] = str(checkpoint_path.resolve())
    result["device"] = str(selected_device)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Compare Tetris checkpoints on identical seeded games"
    )
    parser.add_argument("checkpoints", nargs="+", type=Path)
    parser.add_argument("--games", type=int, default=20)
    parser.add_argument("--seed-start", type=int, default=0)
    parser.add_argument("--max-steps", type=int, default=5_000)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.games < 1:
        parser.error("--games must be positive")

    seeds = range(args.seed_start, args.seed_start + args.games)
    report = {
        "seeds": list(seeds),
        "results": {
            path.stem: evaluate_checkpoint(
                path, seeds, max_steps_per_game=args.max_steps
            )
            for path in args.checkpoints
        },
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    print(f"Saved evaluation report to {args.output}")


if __name__ == "__main__":
    main()
