import torch
from torch import nn

from mini_physical_ai.envs.grid_world import GRID_SIZE
from mini_physical_ai.models.language import PAD_ID

FEATURE_CHANNELS = 32
FEATURE_SIZE = FEATURE_CHANNELS * (GRID_SIZE + 1) * GRID_SIZE


class VisionLanguageEncoder(nn.Module):
    """Produce spatial image features conditioned on the command."""

    def __init__(self, vocab_size: int):
        super().__init__()
        self.vision_encoder = nn.Sequential(
            nn.Conv2d(3, 16, kernel_size=3, stride=2, padding=1),
            nn.ReLU(),
            nn.Conv2d(16, 24, kernel_size=3, stride=2, padding=1),
            nn.ReLU(),
            nn.Conv2d(24, FEATURE_CHANNELS, kernel_size=3, stride=2, padding=1),
            nn.ReLU(),
        )
        self.word_embedding = nn.Embedding(vocab_size, FEATURE_CHANNELS, padding_idx=PAD_ID)
        self.text_encoder = nn.GRU(FEATURE_CHANNELS, FEATURE_CHANNELS, batch_first=True)
        self.film = nn.Linear(FEATURE_CHANNELS, 2 * FEATURE_CHANNELS)

    def encode(self, images: torch.Tensor, tokens: torch.Tensor) -> torch.Tensor:
        visual = self.vision_encoder(images.float() / 255.0)
        text_states, _ = self.text_encoder(self.word_embedding(tokens))
        last_token = tokens.ne(PAD_ID).sum(dim=1) - 1
        batch = torch.arange(tokens.size(0), device=tokens.device)
        scale, bias = self.film(text_states[batch, last_token]).chunk(2, dim=1)
        return visual * (1 + scale[:, :, None, None]) + bias[:, :, None, None]
