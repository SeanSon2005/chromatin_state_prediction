from __future__ import annotations

from pathlib import Path
from typing import Any, List, Sequence

import torch
from torch.utils.data import Dataset

from src.models.components.dna_transfomer import DNABertBPETokenizer
from src.models.components.bpe_tokenizer import reverse_complement


class DNASeqDataset(Dataset):
    """Unlabeled DNA sequence dataset for MLM pretraining."""

    def __init__(
        self,
        data_dir: str | Path,
        tokenizer: DNABertBPETokenizer,
        sequence_files: Sequence[str] = ("trainsequences.csv", "testsequences.csv"),
        include_reverse_complement: bool = True,
    ) -> None:
        super().__init__()
        self.data_dir = Path(data_dir)
        self.sequence_files = [self.data_dir / fname for fname in sequence_files]
        self.tokenizer = tokenizer
        self.include_reverse_complement = include_reverse_complement

        sequences: List[str] = []
        for path in self.sequence_files:
            sequences.extend(self._load_sequences(path))

        if include_reverse_complement:
            sequences.extend([reverse_complement(seq) for seq in sequences])

        if not sequences:
            raise ValueError("No sequences found for MLM dataset.")

        self.sequences = sequences

    def _load_sequences(self, path: Path) -> List[str]:
        if not path.exists():
            raise FileNotFoundError(f"Sequence file not found at {path}")
        with path.open("r", encoding="utf-8") as f:
            sequences = [line.strip() for line in f if line.strip()]
        if not sequences:
            raise ValueError(f"No sequences found in {path}")
        return sequences

    def __len__(self) -> int:
        return len(self.sequences)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        sequence = self.sequences[idx]
        encoding = self.tokenizer.encode(sequence, add_special_tokens=True)
        input_ids = torch.tensor(encoding.ids, dtype=torch.long)
        attention_mask = torch.tensor(encoding.attention_mask, dtype=torch.long)
        return {
            "input_ids": input_ids,
            "attention_mask": attention_mask,  # 1 for real tokens, 0 for pad
        }
