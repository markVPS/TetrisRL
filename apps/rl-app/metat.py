"""Reconstruct verified placement demonstrations from Meta-T episode logs.

This intentionally does *not* impute board cells.  It begins each recorded game
with an empty 20x10 board, tries the project's legal final placements, and keeps
only a placement whose resulting board agrees with the independently logged
Meta-T board summary.  Ambiguous or incompatible rows are reported and omitted.
"""

from __future__ import annotations

import argparse
import csv
import json
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

from env import TETROMINOES, _rotate_shape
from schemas import CurrentPiece

META_T_HEIGHT = 20
BOARD_WIDTH = 10
OUTPUT_HEIGHT = 24


@dataclass(frozen=True)
class Candidate:
    board: list[list[int]]
    rotation: int
    column: int
    lines_cleared: int


def _integer(value: str | None) -> int | None:
    if value is None or value.strip() in {"", "NA", "NIL"}:
        return None
    try:
        return int(float(value))
    except ValueError:
        return None


def _number(value: str | None) -> float | None:
    if value is None or value.strip() in {"", "NA", "NIL"}:
        return None
    try:
        return float(value)
    except ValueError:
        return None


def read_episode_rows(path: Path) -> list[dict[str, str]]:
    """Read a Meta-T TSV, tolerating a leading spreadsheet index column."""
    with path.open("r", encoding="utf-8-sig", newline="") as source:
        rows = list(csv.reader(source, delimiter="\t"))
    if not rows:
        raise ValueError("Meta-T TSV is empty")
    header = [name.strip() for name in rows[0]]
    output: list[dict[str, str]] = []
    for row in rows[1:]:
        if not row:
            continue
        # Some spreadsheet exports retain an unlabeled row number before ts.
        if len(row) == len(header) + 1 and _integer(row[0]) is not None:
            row = row[1:]
        if len(row) != len(header):
            continue
        record = dict(zip(header, row))
        if record.get("event_type") == "EP_SUMM":
            output.append(record)
    return output


def _piece(piece_type: str) -> CurrentPiece:
    if piece_type not in TETROMINOES:
        raise ValueError(f"unknown Meta-T zoid: {piece_type!r}")
    shape = TETROMINOES[piece_type]["shape"]
    return CurrentPiece(
        type=piece_type,
        shape=[row[:] for row in shape],
        x=(BOARD_WIDTH - len(shape[0])) // 2,
        y=0,
    )


def _column_heights(board: list[list[int]]) -> list[int]:
    heights = []
    for column in range(BOARD_WIDTH):
        height = 0
        for row, cells in enumerate(board):
            if cells[column] != 0:
                height = len(board) - row
                break
        heights.append(height)
    return heights


def _holes(board: list[list[int]]) -> int:
    holes = 0
    for column in range(BOARD_WIDTH):
        has_block = False
        for row in range(len(board)):
            if board[row][column] != 0:
                has_block = True
            elif has_block:
                holes += 1
    return holes


def board_features(board: list[list[int]]) -> dict[str, float]:
    """Features with unambiguous Meta-T definitions used for validation."""
    heights = _column_heights(board)
    return {
        "all_ht": float(sum(heights)),
        "max_ht": float(max(heights)),
        "min_ht": float(min(heights)),
        "mean_ht": float(sum(heights)) / len(heights),
        # Meta-T's ``all_diffs`` is a signed, implementation-specific measure,
        # rather than the common absolute surface-bumpiness statistic.  Do not
        # reinterpret it: the remaining fields below have direct, independent
        # board definitions and are sufficient to verify a placement.
        "full_cells": float(sum(cell != 0 for row in board for cell in row)),
        "pits": float(_holes(board)),
    }


def _matches_observed(candidate: Candidate, row: dict[str, str]) -> bool:
    expected_lines = _integer(row.get("cleared"))
    if expected_lines is not None and candidate.lines_cleared != expected_lines:
        return False
    observed = board_features(candidate.board)
    comparisons = 0
    for key, actual in observed.items():
        expected = _number(row.get(key))
        if expected is None:
            continue
        comparisons += 1
        if abs(actual - expected) > 1e-6:
            return False
    return comparisons > 0


def _all_candidates(board: list[list[int]], piece: CurrentPiece) -> list[Candidate]:
    candidates: list[Candidate] = []
    for rotation in range(4):
        for column in range(BOARD_WIDTH):
            result = _simulate_meta_t_placement(board, piece, rotation, column)
            if result is None:
                continue
            candidates.append(
                Candidate(result[0], rotation, column, result[1])
            )
    return candidates


def _collides(board: list[list[int]], shape: list[list[int]], column: int, row: int) -> bool:
    for row_offset, shape_row in enumerate(shape):
        for column_offset, cell in enumerate(shape_row):
            if cell == 0:
                continue
            target_x = column + column_offset
            target_y = row + row_offset
            if target_x < 0 or target_x >= BOARD_WIDTH or target_y >= len(board):
                return True
            if target_y >= 0 and board[target_y][target_x] != 0:
                return True
    return False


def _simulate_meta_t_placement(
    board: list[list[int]], piece: CurrentPiece, rotation: int, column: int
) -> tuple[list[list[int]], int] | None:
    """Apply a final vertical-drop placement on Meta-T's 20-row playfield."""
    shape = _rotate_shape(piece.shape, rotation)
    if _collides(board, shape, column, 0):
        return None
    landing_row = 0
    while not _collides(board, shape, column, landing_row + 1):
        landing_row += 1
    return _lock_meta_t_placement(board, shape, column, landing_row)


def _lock_meta_t_placement(
    board: list[list[int]], shape: list[list[int]], column: int, row: int
) -> tuple[list[list[int]], int] | None:
    """Lock a piece at a recorded final position and clear completed lines."""
    if row < 0 or _collides(board, shape, column, row):
        return None
    placed = [row[:] for row in board]
    for row_offset, shape_row in enumerate(shape):
        for column_offset, cell in enumerate(shape_row):
            if cell:
                placed[row + row_offset][column + column_offset] = cell
    remaining = [row for row in placed if any(cell == 0 for cell in row)]
    cleared = len(placed) - len(remaining)
    return [[0] * BOARD_WIDTH for _ in range(cleared)] + remaining, cleared


def _recorded_candidate(
    board: list[list[int]], piece: CurrentPiece, row: dict[str, str]
) -> Candidate | None:
    """Use Meta-T's final rotation/column when its convention agrees with ours.

    The recorded values are labels, not inferred values.  We still require the
    resulting board to pass every available independent feature check.
    """
    rotation = _integer(row.get("zoid_rot"))
    column = _integer(row.get("zoid_col"))
    if rotation is None or column is None:
        return None
    result = _simulate_meta_t_placement(board, piece, rotation, column)
    if result is None:
        return None
    candidate = Candidate(result[0], rotation, column, result[1])
    return candidate if _matches_observed(candidate, row) else None


def _recorded_locked_candidate(
    board: list[list[int]], piece: CurrentPiece, row: dict[str, str]
) -> Candidate | None:
    """Replay a logged final position that this vertical-drop agent cannot reach.

    Meta-T's ``zoid_row`` maps to the top row as ``20 - zoid_row``. Such a
    placement may be a slide or tuck, so it preserves the known board chain but
    is not emitted as a demonstration for the agent's smaller action space.
    """
    rotation = _integer(row.get("zoid_rot"))
    column = _integer(row.get("zoid_col"))
    recorded_row = _integer(row.get("zoid_row"))
    if rotation is None or column is None or recorded_row is None:
        return None
    shape = _rotate_shape(piece.shape, rotation)
    result = _lock_meta_t_placement(
        board, shape, column, META_T_HEIGHT - recorded_row
    )
    if result is None:
        return None
    candidate = Candidate(result[0], rotation, column, result[1])
    return candidate if _matches_observed(candidate, row) else None


def _game_key(row: dict[str, str]) -> tuple[str, ...]:
    return tuple(
        row.get(field, "")
        for field in ("SID", "session", "game_type", "game_number")
    )


def _episode_key(row: dict[str, str]) -> int:
    return _integer(row.get("episode_number")) or 0


def _pad_board(board: list[list[int]]) -> list[list[int]]:
    if len(board) > OUTPUT_HEIGHT:
        raise ValueError("Meta-T board is taller than this agent's state encoding")
    return [[0] * BOARD_WIDTH for _ in range(OUTPUT_HEIGHT - len(board))] + [
        row[:] for row in board
    ]


def reconstruct_demonstrations(rows: Iterable[dict[str, str]]) -> tuple[list[dict[str, Any]], Counter[str]]:
    games: dict[tuple[str, ...], list[dict[str, str]]] = defaultdict(list)
    for row in rows:
        games[_game_key(row)].append(row)

    samples: list[dict[str, Any]] = []
    stats: Counter[str] = Counter()
    for game_rows in games.values():
        board = [[0] * BOARD_WIDTH for _ in range(META_T_HEIGHT)]
        for row in sorted(game_rows, key=_episode_key):
            stats["rows_seen"] += 1
            current = row.get("curr_zoid", "").strip()
            upcoming = row.get("next_zoid", "").strip()
            if current not in TETROMINOES or upcoming not in TETROMINOES:
                stats["missing_piece"] += 1
                continue
            piece = _piece(current)
            recorded = _recorded_candidate(board, piece, row)
            if recorded is not None:
                candidates = [recorded]
            else:
                candidates = [
                    candidate
                    for candidate in _all_candidates(board, piece)
                    if _matches_observed(candidate, row)
                ]
            if len(candidates) != 1:
                bridge = _recorded_locked_candidate(board, piece, row)
                if bridge is not None:
                    stats["bridged_incompatible_action"] += 1
                    board = bridge.board
                    continue
                stats["ambiguous" if candidates else "no_exact_match"] += 1
                # We cannot safely recover a later board after this point.
                break
            candidate = candidates[0]
            samples.append(
                {
                    "grid": _pad_board(board),
                    "currentPiece": {"type": current},
                    "nextPiece": {"type": upcoming},
                    "rotation": candidate.rotation,
                    "column": candidate.column,
                }
            )
            stats["accepted"] += 1
            board = candidate.board
    return samples, stats


def convert_meta_t(
    input_path: Path,
    output_path: Path,
    *,
    minimum_criterion_score: float | None = None,
) -> dict[str, int]:
    rows = read_episode_rows(input_path)
    source_rows = len(rows)
    if minimum_criterion_score is not None:
        rows = [
            row
            for row in rows
            if (_number(row.get("criterion")) or 0.0) >= minimum_criterion_score
        ]
    samples, stats = reconstruct_demonstrations(rows)
    payload = {
        "version": 1,
        "source": "Meta-T episode summary log",
        "verification": "exact match against recorded board summary features",
        "minimum_criterion_score": minimum_criterion_score,
        "samples": samples,
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(payload), encoding="utf-8")
    stats["source_episode_rows"] = source_rows
    stats["episode_rows"] = len(rows)
    stats["players"] = len({row.get("SID", "") for row in rows})
    stats["samples_written"] = len(samples)
    return dict(stats)


def main() -> None:
    parser = argparse.ArgumentParser(description="Convert verified Meta-T placements")
    parser.add_argument("input", type=Path, help="Path to eps_15.tsv")
    parser.add_argument("output", type=Path, help="Destination demonstration JSON")
    parser.add_argument(
        "--minimum-sixth-root-criterion",
        type=float,
        help="Keep players at or above this sixth-root criterion score",
    )
    args = parser.parse_args()
    minimum_criterion_score = (
        args.minimum_sixth_root_criterion**6
        if args.minimum_sixth_root_criterion is not None
        else None
    )
    print(
        json.dumps(
            convert_meta_t(
                args.input,
                args.output,
                minimum_criterion_score=minimum_criterion_score,
            ),
            indent=2,
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
