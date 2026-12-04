import csv

from metat import convert_meta_t, reconstruct_demonstrations


def row(episode: int, current: str, next_piece: str, **values: str) -> dict[str, str]:
    result = {
        "event_type": "EP_SUMM",
        "SID": "1",
        "session": "demo",
        "game_type": "standard",
        "game_number": "1",
        "episode_number": str(episode),
        "curr_zoid": current,
        "next_zoid": next_piece,
    }
    result.update(values)
    return result


def test_reconstructs_exactly_validated_placements():
    # An O piece at either column 0 or 8 has distinctive height/difference features.
    rows = [
        row(
            1,
            "O",
            "T",
            cleared="0",
            all_ht="4",
            max_ht="2",
            min_ht="0",
            mean_ht="0.4",
            all_diffs="2",
            full_cells="4",
            pits="0",
        )
    ]

    samples, stats = reconstruct_demonstrations(rows)

    assert stats["accepted"] == 0
    assert stats["ambiguous"] == 1
    assert samples == []


def test_converter_accepts_a_single_unique_placement(tmp_path):
    # Meta-T's recorded final rotation/column make this a labeled, independently
    # verified placement rather than an inferred choice among symmetrical moves.
    rows = [
        row(1, "I", "O", zoid_rot="0", zoid_col="0", cleared="0", all_ht="4", max_ht="1", min_ht="0", mean_ht="0.4", all_diffs="1", full_cells="4", pits="0"),
        row(2, "O", "T", zoid_rot="0", zoid_col="0", cleared="0", all_ht="8", max_ht="3", min_ht="0", mean_ht="0.8", all_diffs="3", full_cells="8", pits="0"),
    ]
    input_path = tmp_path / "eps.tsv"
    output_path = tmp_path / "demonstrations.json"
    with input_path.open("w", newline="", encoding="utf-8") as destination:
        writer = csv.DictWriter(destination, fieldnames=list(rows[0]), delimiter="\t")
        writer.writeheader()
        writer.writerows(rows)

    stats = convert_meta_t(input_path, output_path)

    assert stats["episode_rows"] == 2
    assert stats["samples_written"] == 2
    assert output_path.exists()


def test_converter_can_filter_by_player_criterion(tmp_path):
    rows = [
        row(1, "I", "O", zoid_rot="0", zoid_col="0", criterion="40000", cleared="0", all_ht="4", max_ht="1", min_ht="0", mean_ht="0.4", full_cells="4", pits="0"),
        {**row(1, "I", "O", zoid_rot="0", zoid_col="0", criterion="1000", cleared="0", all_ht="4", max_ht="1", min_ht="0", mean_ht="0.4", full_cells="4", pits="0"), "SID": "2"},
    ]
    input_path = tmp_path / "eps.tsv"
    output_path = tmp_path / "demonstrations.json"
    with input_path.open("w", newline="", encoding="utf-8") as destination:
        writer = csv.DictWriter(destination, fieldnames=list(rows[0]), delimiter="\t")
        writer.writeheader()
        writer.writerows(rows)

    stats = convert_meta_t(
        input_path, output_path, minimum_criterion_score=35_000
    )

    assert stats["source_episode_rows"] == 2
    assert stats["episode_rows"] == 1
    assert stats["players"] == 1
    assert stats["samples_written"] == 1


def test_bridges_unreachable_recorded_lock_then_keeps_compatible_move():
    rows = [
        row(1, "O", "I", zoid_rot="0", zoid_col="0", zoid_row="3", cleared="0", all_ht="6", max_ht="3", min_ht="0", mean_ht="0.6", full_cells="4", pits="2"),
        row(2, "I", "T", zoid_rot="0", zoid_col="2", zoid_row="1", cleared="0", all_ht="10", max_ht="3", min_ht="0", mean_ht="1.0", full_cells="8", pits="2"),
    ]

    samples, stats = reconstruct_demonstrations(rows)

    assert stats["bridged_incompatible_action"] == 1
    assert stats["accepted"] == 1
    assert len(samples) == 1
