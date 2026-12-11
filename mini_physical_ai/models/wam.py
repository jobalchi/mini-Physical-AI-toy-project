from typing import NamedTuple

import torch
from torch import nn

from mini_physical_ai.envs.grid_world import NUM_ACTIONS
from mini_physical_ai.models.vision_language import FEATURE_CHANNELS, FEATURE_SIZE, VisionLanguageEncoder
from mini_physical_ai.models.wm_state import BOARD_CELLS, NO_AGENT, TILE_CLASSES

DEFAULT_HORIZON = 3
STATE_FIELDS = ("tiles", "position", "heading", "carrying")


class Forecast(NamedTuple):
    actions: torch.Tensor
    tiles: torch.Tensor
    position: torch.Tensor
    heading: torch.Tensor
    carrying: torch.Tensor


class WAM(VisionLanguageEncoder):
    """Generate a sequence of coupled future state and action predictions."""

    def __init__(self, vocab_size: int, horizon: int = DEFAULT_HORIZON):
        super().__init__(vocab_size)
        if horizon < 1:
            raise ValueError("The forecast horizon must be positive.")
        self.horizon = horizon
        hidden_size, future_size = 128, 64
        self.context = nn.Sequential(nn.Flatten(), nn.Linear(FEATURE_SIZE, hidden_size), nn.ReLU())
        self.forecast_context = nn.Linear(hidden_size, FEATURE_CHANNELS)
        self.spatial_head = nn.Sequential(
            nn.Linear(FEATURE_CHANNELS, FEATURE_CHANNELS), nn.ReLU(),
            nn.Linear(FEATURE_CHANNELS, TILE_CLASSES + 1),
        )
        self.heading_head = nn.Linear(hidden_size, NO_AGENT)
        self.carrying_head = nn.Linear(hidden_size, TILE_CLASSES)
        future_classes = BOARD_CELLS * (TILE_CLASSES + 1) + NO_AGENT + TILE_CLASSES
        self.future_encoder = nn.Sequential(nn.Linear(future_classes, future_size), nn.ReLU())
        self.action_head = nn.Sequential(
            nn.Linear(hidden_size + future_size, hidden_size), nn.ReLU(), nn.Linear(hidden_size, NUM_ACTIONS),
        )
        self.recurrence = nn.GRUCell(future_size + NUM_ACTIONS, hidden_size)

    def predict_chunk(self, images: torch.Tensor, tokens: torch.Tensor) -> Forecast:
        features = self.encode(images, tokens)
        board = features.flatten(2).transpose(1, 2)[:, :BOARD_CELLS]
        hidden = self.context(features)
        steps = []

        for step in range(self.horizon):
            spatial = self.spatial_head(board + self.forecast_context(hidden)[:, None, :])
            tiles, position = spatial[..., :TILE_CLASSES], spatial[..., -1]
            heading, carrying = self.heading_head(hidden), self.carrying_head(hidden)
            future = self.future_encoder(torch.cat((
                tiles.softmax(dim=-1).flatten(1), position.softmax(dim=-1),
                heading.softmax(dim=-1), carrying.softmax(dim=-1),
            ), dim=1))
            actions = self.action_head(torch.cat((hidden, future), dim=1))
            steps.append((actions, tiles, position, heading, carrying))
            if step + 1 < self.horizon:
                recurrent_input = torch.cat((future, actions.softmax(dim=-1)), dim=1)
                hidden = self.recurrence(recurrent_input, hidden)

        return Forecast(*(torch.stack(sequence, dim=1) for sequence in zip(*steps)))

    def forward(self, images: torch.Tensor, tokens: torch.Tensor) -> torch.Tensor:
        return self.predict_chunk(images, tokens).actions[:, 0]
