import torch
import torch.nn as nn

from evaluate import evaluate_model


class FixedPolicy(nn.Module):
    def __init__(self):
        super().__init__()
        self.value = nn.Parameter(torch.tensor(0.0))

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        return self.value.expand(inputs.size(0), 40)


def test_evaluation_is_seeded_and_repeatable():
    model = FixedPolicy()

    first = evaluate_model(model, [3, 4], max_steps_per_game=10)
    second = evaluate_model(model, [3, 4], max_steps_per_game=10)

    assert first == second
    assert first["game_count"] == 2
    assert [game["seed"] for game in first["games"]] == [3, 4]
    assert first["pieces"]["max"] <= 10
