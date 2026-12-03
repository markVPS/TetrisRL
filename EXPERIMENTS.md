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
| Replayed placements verified and retained | 2,169 |
| Ambiguous placements excluded | 1,826 |
| Incompatible placements excluded | 320 |
| Behavior-cloning split | 1,736 train / 433 validation |
| Ten-epoch held-out exact-placement accuracy | 39.5% |

The retained placements are emulator-replayed and feature-verified—not filled
in with predicted board cells. This is a small first baseline, so its accuracy
is useful as a comparison point, not yet a measure of game-playing strength.

```powershell
cd apps/rl-app
python metat.py path/to/eps_15.tsv data/metat_verified.json
python demonstrations.py data/metat_verified.json --epochs 20
```

The replay conversion is CPU-bound. PyTorch training will use CUDA automatically
when a compatible GPU installation is available.
