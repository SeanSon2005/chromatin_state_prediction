from __future__ import annotations

import argparse
from pathlib import Path
from typing import List

import pandas as pd
import rootutils
import torch
import torch.nn.functional as F
from tqdm import tqdm
from torch.utils.data import DataLoader, Dataset

rootutils.setup_root(__file__, indicator=".project-root", pythonpath=True)

from src.models.components.conv_biLSTM_net import ConvBiLSTMNet
from src.models.dna_module import DNALitModule

NUCLEOTIDE_TO_INDEX = {"A": 0, "C": 1, "G": 2, "T": 3}

def load_sequences(path: Path, expected_length: int | None = None) -> List[str]:
    if not path.exists():
        raise FileNotFoundError(f"Sequence file not found at {path}")
    sequences = [line.strip() for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    if expected_length is not None:
        mismatched = [seq for seq in sequences if len(seq) != expected_length]
        if mismatched:
            raise ValueError(
                f"Expected all sequences to be length {expected_length}, but found {len(mismatched)} mismatches."
            )
    return sequences

def encode_sequence(sequence: str) -> torch.Tensor:
    try:
        indices = torch.tensor([NUCLEOTIDE_TO_INDEX[base] for base in sequence], dtype=torch.long)
    except KeyError as err:
        raise ValueError(f"Invalid nucleotide '{err.args[0]}' in sequence.") from err
    return F.one_hot(indices, num_classes=len(NUCLEOTIDE_TO_INDEX)).permute(1, 0).float()

class InferenceDataset(Dataset):
    def __init__(self, sequences: List[str]) -> None:
        self.sequences = sequences

    def __len__(self) -> int:
        return len(self.sequences)

    def __getitem__(self, idx: int) -> torch.Tensor:
        return encode_sequence(self.sequences[idx])

def run_inference(
    checkpoint_path: Path,
    sequences_path: Path,
    output_path: Path,
    batch_size: int = 256,
    sequence_length: int | None = 200,
    device: torch.device | None = None,
) -> Path:
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    sequences = load_sequences(sequences_path, expected_length=sequence_length)
    dataloader = DataLoader(InferenceDataset(sequences), batch_size=batch_size, shuffle=False)

    # For trusted local checkpoints, load full state (not weights_only) to avoid restrictive unpickling.
    model: DNALitModule = DNALitModule.load_from_checkpoint(
        checkpoint_path=str(checkpoint_path), map_location=device, weights_only=False
    )
    model.eval()
    model.to(device)

    predictions: List[int] = []
    with torch.no_grad():
        for batch in tqdm(dataloader, desc="Predicting", unit="batch"):
            batch = batch.to(device)
            logits = model(batch)
            preds = torch.argmax(logits, dim=1) + 1  # back to 1-indexed labels
            predictions.extend(preds.cpu().tolist())

    output_path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"label": predictions}).to_csv(output_path, index=False, sep="\t", header=False)
    return output_path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run inference on test sequences and save predictions.")
    parser.add_argument(
        "--checkpoint",
        type=Path,
        required=True,
        help="Path to the model checkpoint (.ckpt).",
    )
    parser.add_argument(
        "--sequences",
        type=Path,
        default=Path("data/testsequences.csv"),
        help="Path to CSV file with one DNA sequence per line.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("predictions/predictions.csv"),
        help="Where to save predictions CSV (one 1-indexed label per line).",
    )
    parser.add_argument("--batch-size", type=int, default=256, help="Batch size for inference.")
    parser.add_argument(
        "--sequence-length",
        type=int,
        default=200,
        help="Expected sequence length; set to -1 to skip length check.",
    )
    parser.add_argument(
        "--device",
        type=str,
        default=None,
        help="Device to run on, e.g., 'cuda', 'cpu', or 'cuda:0'. Defaults to auto-detect.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    device = torch.device(args.device) if args.device else None
    sequence_length = None if args.sequence_length == -1 else args.sequence_length

    output_path = run_inference(
        checkpoint_path=args.checkpoint,
        sequences_path=args.sequences,
        output_path=args.output,
        batch_size=args.batch_size,
        sequence_length=sequence_length,
        device=device,
    )
    print(f"Saved predictions to {output_path}")


if __name__ == "__main__":
    main()
