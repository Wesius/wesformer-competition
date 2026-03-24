import json
from pathlib import Path

import torch

def _encode_text(text: str, tokenizer: "CharTokenizer") -> tuple[torch.Tensor, torch.Tensor]:
    data = torch.tensor(tokenizer.encode(text), dtype=torch.long)
    byte_lengths = torch.tensor([len(ch.encode("utf-8")) for ch in text], dtype=torch.long)
    return data, byte_lengths


def load_data_from_path(
    path: str,
    tokenizer_path: str,
    val_split: float = 0.1,
) -> tuple["CharTokenizer", torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    text = Path(path).read_text()
    tokenizer = load_tokenizer(text, tokenizer_path)
    data, byte_lengths = _encode_text(text, tokenizer)
    split = int(len(data) * (1 - val_split))
    return tokenizer, data[:split], data[split:], byte_lengths[:split], byte_lengths[split:]


class CharTokenizer:
    def __init__(self, chars: list[str]):
        self.itos = chars
        self.stoi = {ch: i for i, ch in enumerate(chars)}

    def encode(self, text: str) -> list[int]:
        return [self.stoi[ch] for ch in text]

    def decode(self, ids: list[int]) -> str:
        return "".join(self.itos[i] for i in ids)

    def get_vocab_size(self) -> int:
        return len(self.itos)

    def save(self, path: str) -> None:
        Path(path).write_text(json.dumps(self.itos))

    @classmethod
    def from_file(cls, path: str) -> "CharTokenizer":
        return cls(json.loads(Path(path).read_text()))


def load_tokenizer(text: str, tokenizer_path: str) -> CharTokenizer:
    p = Path(tokenizer_path)
    if p.exists():
        return CharTokenizer.from_file(str(p))
    p.parent.mkdir(parents=True, exist_ok=True)
    tokenizer = CharTokenizer(sorted(set(text)))
    tokenizer.save(str(p))
    return tokenizer


class Dataloader:
    def __init__(
        self,
        data: torch.Tensor,
        byte_lengths: torch.Tensor,
        context_length: int,
        batch_size: int,
        device: str,
    ):
        self.data = data
        self.byte_lengths = byte_lengths
        self.context_length = context_length
        self.batch_size = batch_size
        self.device = device
        self.pos = 0
        self.starts = torch.arange(0, len(data) - context_length, context_length)
        self.offsets = torch.arange(context_length + 1)

    def __iter__(self) -> "Dataloader":
        self.pos = 0
        return self

    def __next__(self) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if self.pos >= len(self.starts):
            raise StopIteration
        starts = self.starts[self.pos : self.pos + self.batch_size]
        chunk = self.data[starts[:, None] + self.offsets]
        byte_chunk = self.byte_lengths[starts[:, None] + self.offsets]
        self.pos += len(starts)
        return chunk[:, :-1].to(self.device), chunk[:, 1:].to(self.device), byte_chunk[:, 1:].to(self.device)
