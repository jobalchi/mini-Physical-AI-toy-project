from pathlib import Path

import numpy as np
import torch

from mini_physical_ai.datasets.expert import channels_first
from mini_physical_ai.models.wm_state import BOARD_CELLS, NO_AGENT, Scene
from mini_physical_ai.models.world_model import image_tiles


def load_supervision(path: Path, device: torch.device) -> tuple[torch.Tensor, ...]:
    """Deduplicate local examples while preserving their simulator labels."""
    with np.load(path, allow_pickle=False) as data:
        images = channels_first(data["image"])
        examples = image_tiles(images).flatten(2).numpy()
        count, tiles, pixels = examples.shape

        labels = np.zeros((count, tiles, 3), dtype=np.uint8)
        labels[:, :BOARD_CELLS, 0] = data["tiles"]
        labels[:, -1, 0] = data["carrying"]
        labels[:, :, 1] = NO_AGENT
        labels[np.arange(count), data["position"], 1] = data["heading"]
        labels[np.arange(count), data["destination"], 2] = 1
        packed = np.concatenate((examples, labels), axis=2).reshape(-1, pixels + 3)
        unique_indices = np.unique(packed.view(np.dtype((np.void, pixels + 3))), return_index=True)[1]
        unique = packed[unique_indices]

        dynamics = np.concatenate((data["dynamics_inputs"], data["effects"]), axis=2).reshape(-1, 6)
        dynamics = np.unique(dynamics, axis=0)

    tile_shape = image_tiles(images[:1]).shape[-3:]
    tile_images = torch.from_numpy(unique[:, :pixels].copy()).reshape(-1, *tile_shape)
    return (tile_images.to(device), torch.from_numpy(unique[:, pixels:].copy()).long().to(device),
            torch.from_numpy(dynamics[:, :3]).long().to(device),
            torch.from_numpy(dynamics[:, 3:]).long().to(device))


def scenes_from_labels(data: np.lib.npyio.NpzFile) -> list[Scene]:
    return [
        Scene(tuple(tiles.tolist()), int(position), int(heading), int(carrying), int(destination))
        for tiles, position, heading, carrying, destination in zip(
            data["tiles"], data["position"], data["heading"], data["carrying"], data["destination"],
        )
    ]
