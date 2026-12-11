from itertools import product

import torch
from torch import nn
from torch.nn.functional import one_hot

from mini_physical_ai.envs.grid_world import NUM_ACTIONS, TILE_SIZE
from mini_physical_ai.models.wm_state import BOARD_CELLS, NO_AGENT, TILE_CLASSES, Scene


def image_tiles(images: torch.Tensor) -> torch.Tensor:
    tiles = images.unfold(2, TILE_SIZE, TILE_SIZE).unfold(3, TILE_SIZE, TILE_SIZE)
    return tiles.permute(0, 2, 3, 1, 4, 5).flatten(1, 2)[:, :BOARD_CELLS + 1]


class TilePerception(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Conv2d(3, 16, 3, padding=1), nn.ReLU(),
            nn.Conv2d(16, 24, 3, stride=2, padding=1), nn.ReLU(),
            nn.Flatten(), nn.Linear(24 * (TILE_SIZE // 2)**2, 48), nn.ReLU(),
        )
        self.tile_head = nn.Linear(48, TILE_CLASSES)
        self.heading_head = nn.Linear(48, NO_AGENT + 1)
        self.destination_head = nn.Linear(48, 2)

    def forward(self, tiles: torch.Tensor) -> tuple[torch.Tensor, ...]:
        features = self.encoder(tiles.float() / 255.0)
        return self.tile_head(features), self.heading_head(features), self.destination_head(features)

    def decode(self, images: torch.Tensor) -> list[Scene]:
        tiles = image_tiles(images)
        batch, count = tiles.shape[:2]
        tile_scores, heading_scores, destination_scores = self(tiles.flatten(0, 1))
        tile_ids = tile_scores.argmax(dim=1).reshape(batch, count).tolist()
        heading = heading_scores.log_softmax(dim=1).reshape(batch, count, NO_AGENT + 1)
        pose = heading[:, :BOARD_CELLS, :NO_AGENT].reshape(batch, -1).argmax(dim=1).tolist()
        destination = destination_scores.log_softmax(dim=1)[:, 1].reshape(batch, count)
        destinations = destination[:, :BOARD_CELLS].argmax(dim=1).tolist()
        return [
            Scene(tuple(ids[:BOARD_CELLS]), agent // NO_AGENT, agent % NO_AGENT, ids[-1], zone)
            for ids, agent, zone in zip(tile_ids, pose, destinations)
        ]


class LocalDynamics(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = nn.Sequential(nn.Linear(NUM_ACTIONS + 3 + 2, 48), nn.ReLU(),
                                     nn.Linear(48, 48), nn.ReLU())
        self.turn_head = nn.Linear(48, 3)
        self.motion_head = nn.Linear(48, 2)
        self.transfer_head = nn.Linear(48, 3)

    def forward(self, inputs: torch.Tensor) -> tuple[torch.Tensor, ...]:
        features = torch.cat((one_hot(inputs[:, 0], NUM_ACTIONS), one_hot(inputs[:, 1], 3),
                              one_hot(inputs[:, 2], 2)), dim=1).float()
        encoded = self.encoder(features)
        return self.turn_head(encoded), self.motion_head(encoded), self.transfer_head(encoded)

    def prediction_table(self, device: torch.device) -> dict:
        inputs = list(product(range(NUM_ACTIONS), range(3), range(2)))
        scores = self(torch.tensor(inputs, device=device))
        predictions = torch.stack([head.argmax(dim=1) for head in scores], dim=1).tolist()
        return {features: tuple(effect) for features, effect in zip(inputs, predictions)}


class WorldModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.perception = TilePerception()
        self.dynamics = LocalDynamics()
