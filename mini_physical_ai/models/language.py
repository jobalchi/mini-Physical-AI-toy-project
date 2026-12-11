import re
from collections.abc import Iterable

import torch
from torch.nn.utils.rnn import pad_sequence

PAD_ID = 0
UNKNOWN_ID = 1
WORD_PATTERN = re.compile(r"[a-z]+")


class WordTokenizer:
    def __init__(self, words: Iterable[str]):
        self.words = tuple(words)
        self.word_ids = {word: index for index, word in enumerate(self.words, start=2)}

    @classmethod
    def from_commands(cls, commands: Iterable[str]):
        words = {word for command in commands for word in WORD_PATTERN.findall(command.lower())}
        return cls(sorted(words))

    def __len__(self) -> int:
        return len(self.words) + 2

    def batch_encode(self, commands: Iterable[str]) -> torch.Tensor:
        sequences = []
        for command in commands:
            words = WORD_PATTERN.findall(command.lower())
            ids = [self.word_ids.get(word, UNKNOWN_ID) for word in words]
            sequences.append(torch.tensor(ids or [UNKNOWN_ID], dtype=torch.long))
        return pad_sequence(sequences, batch_first=True, padding_value=PAD_ID)
