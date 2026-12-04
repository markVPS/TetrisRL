# Player-data training experiment

Player mode records one demonstration whenever a piece locks. A sample is the
board before the move, current and next piece types, and the player's final
rotation/column. Recording at lock time matches the AI's 40 grouped actions
(`4 rotations * 10 columns`); raw left/right/down frames do not.

## Run it

1. Start the app and play in **User Mode**. Samples persist in browser local
   storage between games (up to 10,000 placements) until **Clear** is used.
2. Click **Download data** in the controls panel.
3. Train by behavior cloning:

   ```powershell
   cd apps/rl-app
   python demonstrations.py path/to/tetris-demonstrations.json --epochs 20
   ```

   The default output is `models/tetris_checkpoint.pth`, which the RL service
   loads at startup. Use `--checkpoint another/path.pth` to preserve a model.
4. Optionally use that checkpoint to initialize RL fine-tuning:

   ```python
   from pathlib import Path
   from train import train_tetris_agent

   train_tetris_agent(
       initial_checkpoint_path=Path("models/tetris_checkpoint.pth"),
       checkpoint_path=Path("models/tetris_finetuned.pth"),
   )
   ```

The loader rejects malformed boards, unknown pieces, and placements that are
illegal in the Python simulator, catching coordinate/rule mismatches early.

## Findings from the referenced approaches

The Stanford CS221 paper tested depth-limited search, DQN, and MCTS. Random DQN
experience produced almost no line-clear rewards, and its action values
collapsed. Seeding it with a greedy policy helped training, but their reported
DQN still cleared zero rows. Human demonstrations provide the same warm start
here, using a direct cross-entropy objective before Bellman updates.

The strongest immediate baseline is still heuristic search. Yiyuan Lee's four
features—aggregate height, completed lines, holes, and bumpiness—already exist
in `apps/rl-app/heuristics.py`. In the CS221 results, depth-1 search averaged 134
lines, depth-2 averaged 1,103, and MCTS reached 3,548 at 3,200 iterations. The
next fair experiment is to compare cloned DQN, RL-fine-tuned DQN, one-ply
heuristic, and two-ply heuristic on identical pre-generated piece sequences.

Competitive match data is not plug-and-play here. Modern players use hold,
wall kicks, T-spins, and movement paths that this final-placement action space
cannot represent. Filter such data to reachable final placements, or implement
those mechanics before training on it.

## Meta-T reconstruction

The Meta-T `eps_15.tsv` episode log can be converted without inventing board
cells. The converter starts each recorded game from an empty 20x10 playfield,
uses the logged `curr_zoid`, `zoid_rot`, and `zoid_col`, then checks the
simulated result against the recorded line-clear, height, hole, and
occupied-cell features. It writes only exact matches; ambiguous or incompatible
episodes are counted and excluded.

### Measured baseline (December 2, 2026)

| Stage | Result |
| --- | --- |
| Meta-T episode summaries read | 271,865 |
| Initially verified placements | 2,169 |
| Incompatible actions replayed only to preserve later board state | 97 |
| Additional compatible placements recovered after those bridges | 107 |
| Final usable placements | 2,276 |
| Games stopped at an ambiguous row | 1,867 |
| Games stopped at an incompatible row | 277 |
| Original behavior-cloning split | 1,736 train / 433 validation |
| Ten-epoch held-out exact-placement accuracy | 39.5% |

The retained placements are emulator-replayed and feature-verified—not filled
in with predicted board cells. When a logged final position is verifiable but
cannot be reached by this agent's vertical-drop action space, the converter now
uses it only to preserve the board for later rows. It never teaches that
unavailable action. This raised usable placements from 2,169 to 2,276.

### Matched 500-game comparison (December 3, 2026)

Both policies were trained for 500 simulated games with the same seed and then
evaluated greedily on the same 100 unseen piece sequences (seeds 1000–1099).

| Policy | Mean pieces | Median pieces | Mean lines | Maximum lines |
| --- | ---: | ---: | ---: | ---: |
| 500 simulated games only | 15.68 | 15 | 0.01 | 1 |
| 2,169 human placements, then 500 simulated games | 12.51 | 12 | 0.00 | 0 |

The human-initialized policy survived longer on 12 sequences, tied on 11, and
survived for fewer pieces on 77. Both models are effectively failing to clear
lines. Because ordinary steps accumulate negative heuristic reward, shorter
games can produce a numerically less-negative total reward; the fine-tuning run
therefore drifted toward earlier failure. Fix and validate the reward objective
before scaling demonstration training.

### High-skill player filter (December 3, 2026)

The source analysis defines its strongest group as the 27 players with a
sixth-root criterion score of at least 5.725, a cutoff associated with reaching
level 9 at least once. Applying that published cutoff left 45,618 raw placement
rows and produced 218 verified placements compatible with this action space.

Before reinforcement learning, the high-skill behavior clone survived for 25.80
pieces on average, compared with 24.49 for the all-player behavior clone. It won
the paired survival comparison 53–42 with 5 ties, but cleared fewer lines (0.01
versus 0.05 per game).

After the same 500-game fine-tuning run, all three policies were evaluated on
the same 100 unseen sequences:

| Policy | Mean pieces | Median pieces | Mean lines | Maximum lines |
| --- | ---: | ---: | ---: | ---: |
| 500 simulated games only | 15.68 | 15 | 0.01 | 1 |
| All-player human placements, then 500 games | 12.51 | 12 | 0.00 | 0 |
| Top-27-player placements, then 500 games | 15.36 | 15 | 0.00 | 0 |

The top-player policy beat the all-player policy on 75 sequences, tied on 9,
and lost on 16. Against simulation-only training it was effectively even: 44
wins, 11 ties, and 45 losses. Filtering removes harmful low-skill examples, but
the small 218-placement subset and the misaligned reinforcement objective still
limit performance.

```powershell
cd apps/rl-app
python metat.py path/to/eps_15.tsv data/metat_verified.json
python metat.py path/to/eps_15.tsv data/metat_high_skill.json `
  --minimum-sixth-root-criterion 5.725
python demonstrations.py data/metat_verified.json --epochs 20
```

The replay conversion is CPU-bound. PyTorch training will use CUDA automatically
when a compatible GPU installation is available.

## Reproducible evaluation

Training can now write per-episode metrics and evaluate the policy on the same
seeded piece sequences at fixed intervals:

```python
from pathlib import Path
from train import train_tetris_agent

train_tetris_agent(
    episodes=500,
    initial_checkpoint_path=Path("models/tetris_checkpoint.pth"),
    checkpoint_path=Path("models/tetris_finetuned.pth"),
    evaluation_interval=25,
    evaluation_episodes=20,
    report_path=Path("reports/metat_finetuned.json"),
    seed=0,
)
```

Existing checkpoints can be compared independently on identical games:

```powershell
python evaluate.py models/original.pth models/tetris_finetuned.pth `
  --games 20 --max-steps 5000 --output reports/comparison.json
```

Reports include every game's seed, pieces survived, lines cleared, and reward,
plus mean, median, minimum, and maximum summaries.

On the tested Windows/Python 3.14 system, the RTX 4070 is enabled with the
official CUDA 13.0 wheel:

```powershell
python -m pip install --upgrade torch==2.14.1 `
  --index-url https://download.pytorch.org/whl/cu130
python -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0))"
```
