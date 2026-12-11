from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

from mini_physical_ai.models.language import WordTokenizer


@dataclass(frozen=True)
class RolloutCase:
    seed: int
    command: str
    layout_id: str


def channels_first(images: np.ndarray) -> torch.Tensor:
    return torch.from_numpy(images).permute(0, 3, 1, 2).contiguous()


class ExpertTransitions(Dataset):
    def __init__(self, archive: Path, tokenizer: WordTokenizer):
        with np.load(archive, allow_pickle=False) as data:
            self.images = channels_first(data["image"])
            self.tokens = tokenizer.batch_encode(data["command"])
            self.actions = torch.from_numpy(data["action"]).long()

    def __len__(self) -> int:
        return len(self.actions)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        return self.images[index], self.tokens[index], self.actions[index]


def load_rollout_cases(archive: Path) -> list[RolloutCase]:
    with np.load(archive, allow_pickle=False) as data:
        starts = data["step_idx"] == 0
        commands = data["command"][starts]
        seeds = data["seed"][starts]
        layouts = data["layout_id"][starts]
    return [
        RolloutCase(int(seed), str(command), str(layout))
        for seed, command, layout in zip(seeds, commands, layouts)
    ]
