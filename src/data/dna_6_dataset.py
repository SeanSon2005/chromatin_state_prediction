from pathlib import Path
from typing import Callable, List, Optional, Tuple

import torch
import torch.nn.functional as F
from torch.utils.data import Dataset


class DNA_Dataset(Dataset):
    """PyTorch dataset for loading fixed-length DNA sequences and class labels."""

    nucleotide_to_index = {"A": 0, "C": 1, "G": 2, "T": 3}
    complement = {"A": "T", "C": "G", "G": "C", "T": "A"}

    def __init__(
        self,
        sequences_file: str | Path,
        labels_file: str | Path,
        sequence_length: Optional[int] = 200,
        one_hot: bool = True,
        include_reverse_complement: bool = True,
        transform: Optional[Callable[[torch.Tensor], torch.Tensor]] = None,
        target_transform: Optional[Callable[[torch.Tensor], torch.Tensor]] = None,
    ) -> None:
        """Create a dataset from sequence and label CSV files.

        :param sequences_file: Path to the CSV file containing one sequence per line.
        :param labels_file: Path to the CSV file containing one label per line.
        :param sequence_length: Expected sequence length; set to None to infer from data.
        :param one_hot: Whether to return one-hot encoded sequences (channels x length).
        :param include_reverse_complement: Whether to append reverse complements as extra samples.
        :param transform: Optional transform applied to the encoded sequence tensor.
        :param target_transform: Optional transform applied to the label tensor.
        """
        super().__init__()
        self.sequences_path = Path(sequences_file)
        self.labels_path = Path(labels_file)
        self.sequence_length = sequence_length
        self.one_hot = one_hot
        self.transform = transform
        self.target_transform = target_transform

        self.sequences = self._load_sequences(self.sequences_path)
        self.labels = self._load_labels(self.labels_path)

        if len(self.sequences) != len(self.labels):
            raise ValueError(
                f"Found {len(self.sequences)} sequences but {len(self.labels)} labels. "
                "Ensure both files align line-for-line."
            )

        # Determine or validate sequence length.
        inferred_length = len(self.sequences[0]) if self.sequences else 0
        if self.sequence_length is None:
            self.sequence_length = inferred_length
        if any(len(seq) != self.sequence_length for seq in self.sequences):
            raise ValueError(
                f"All sequences must be of length {self.sequence_length}. "
                "Check the input files for malformed rows."
            )

        if include_reverse_complement:
            self._append_reverse_complements()

    def __len__(self) -> int:
        return len(self.sequences)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        sequence = self.sequences[idx]
        label = self.labels[idx]

        encoded_sequence = self._encode_sequence(sequence)
        label_tensor = torch.tensor(label, dtype=torch.long)

        if self.transform:
            encoded_sequence = self.transform(encoded_sequence)
        if self.target_transform:
            label_tensor = self.target_transform(label_tensor)

        return encoded_sequence, label_tensor

    def _load_sequences(self, path: Path) -> List[str]:
        if not path.exists():
            raise FileNotFoundError(f"Sequence file not found at {path}")
        with path.open("r", encoding="utf-8") as f:
            sequences = [line.strip() for line in f if line.strip()]
        if not sequences:
            raise ValueError(f"No sequences found in {path}")
        return sequences

    def _load_labels(self, path: Path) -> List[int]:
        if not path.exists():
            raise FileNotFoundError(f"Label file not found at {path}")
        mapping = {
            1: 0, 2: 0, 3: 0, 4: 0,                 # Promoter/TSS
            5: 1, 6: 1,                             # Transcribed
            7: 2, 8: 2, 9: 2, 10: 2, 11: 2,         # Enhancer
            14: 3, 15: 3,                           # Bivalent
            16: 4, 17: 4,                           # Polycomb
            12: 5, 13: 5, 18: 5,                    # Silent/Het/Repeats
        }
        with path.open("r", encoding="utf-8") as f:
            raw = [line.strip() for line in f if line.strip()]
        grouped: List[int] = []
        for s in raw:
            grouped.append(mapping[int(s)])
        return grouped

    def _reverse_complement(self, sequence: str) -> str:
        """Return the reverse complement of a DNA sequence."""
        try:
            return "".join(self.complement[base] for base in reversed(sequence))
        except KeyError as err:
            raise ValueError(f"Invalid nucleotide '{err.args[0]}' in sequence.") from err

    def _append_reverse_complements(self) -> None:
        """Augment dataset with reverse complements for every sequence."""
        rc_sequences = [self._reverse_complement(seq) for seq in self.sequences]
        original_labels = list(self.labels)
        self.sequences.extend(rc_sequences)
        self.labels.extend(original_labels)

    def _encode_sequence(self, sequence: str) -> torch.Tensor:
        """Convert a DNA sequence into indices or one-hot encoded tensor."""
        try:
            indices = torch.tensor(
                [self.nucleotide_to_index[base] for base in sequence],
                dtype=torch.long,
            )
        except KeyError as err:
            raise ValueError(f"Invalid nucleotide '{err.args[0]}' in sequence.") from err

        if not self.one_hot:
            return indices

        one_hot_encoded = F.one_hot(indices, num_classes=len(self.nucleotide_to_index)).permute(1, 0)
        return one_hot_encoded.to(dtype=torch.float32)
