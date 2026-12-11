import torch
from torch import nn

from mini_physical_ai.envs.grid_world import NUM_ACTIONS
from mini_physical_ai.models.vision_language import FEATURE_SIZE, VisionLanguageEncoder


class VLA(VisionLanguageEncoder):
    """Predict one action from a top-down RGB image and a tokenized command."""

    def __init__(self, vocab_size: int):
        super().__init__(vocab_size)
        self.action_head = nn.Sequential(
            nn.Flatten(),
            nn.Linear(FEATURE_SIZE, 128),
            nn.ReLU(),
            nn.Linear(128, NUM_ACTIONS),
        )

    def forward(self, images: torch.Tensor, tokens: torch.Tensor) -> torch.Tensor:
        return self.action_head(self.encode(images, tokens))
