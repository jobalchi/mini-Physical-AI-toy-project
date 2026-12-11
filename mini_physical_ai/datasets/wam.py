from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

from mini_physical_ai.datasets.expert import channels_first
from mini_physical_ai.models.language import WordTokenizer
from mini_physical_ai.datasets.wm import scenes_from_labels
from mini_physical_ai.models.wm_state import apply_effect


class ExpertChunks(Dataset):
    """Build future action and state targets within each expert episode."""

    def __init__(self, expert_path: Path, state_path: Path, tokenizer: WordTokenizer, horizon: int):
        if horizon < 1:
            raise ValueError("The forecast horizon must be positive.")
        with np.load(expert_path, allow_pickle=False) as expert, np.load(state_path, allow_pickle=False) as state:
            images = expert["image"]
            if not np.array_equal(images, state["image"]):
                raise ValueError(f"Observation rows do not match between {expert_path} and {state_path}.")
            self.images = channels_first(images)
            self.tokens = tokenizer.batch_encode(expert["command"])
            actions = expert["action"]
            episode_id = torch.from_numpy(expert["episode_id"])
            step_idx = torch.from_numpy(expert["step_idx"])
            scenes = scenes_from_labels(state)
            effects = state["effects"][np.arange(len(actions)), actions]

        next_scenes = [apply_effect(scene, tuple(effect.tolist())) for scene, effect in zip(scenes, effects)]
        continues = (episode_id[1:] == episode_id[:-1]).tolist()
        if any(linked and after != following for linked, after, following in zip(continues, next_scenes, scenes[1:])):
            raise ValueError(f"Future state labels do not follow the expert trajectory in {expert_path}.")

        self.targets = {
            "actions": torch.from_numpy(actions).long(),
            "tiles": torch.tensor([scene.tiles for scene in next_scenes]),
            "position": torch.tensor([scene.position for scene in next_scenes]),
            "heading": torch.tensor([scene.heading for scene in next_scenes]),
            "carrying": torch.tensor([scene.carrying for scene in next_scenes]),
        }
        self.current_tiles = torch.tensor([scene.tiles for scene in scenes])
        offsets = torch.arange(horizon)
        indices = torch.arange(len(actions))[:, None] + offsets
        self.indices = indices.clamp(max=len(actions) - 1)
        self.mask = (
            (indices < len(actions))
            & (episode_id[self.indices] == episode_id[:, None])
            & (step_idx[self.indices] == step_idx[:, None] + offsets)
        )

    def __len__(self) -> int:
        return len(self.images)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor, dict[str, torch.Tensor]]:
        selected = self.indices[index]
        targets = {name: values[selected] for name, values in self.targets.items()}
        targets["mask"] = self.mask[index]
        targets["current_tiles"] = self.current_tiles[index]
        return self.images[index], self.tokens[index], targets
