from __future__ import annotations
import argparse
from pathlib import Path
from typing import Iterable, List
from tokenizers import Tokenizer, models, pre_tokenizers, trainers
from tqdm.auto import tqdm

# Reverse Complement helper
def reverse_complement(seq: str) -> str:
    complement = {"A": "T", "C": "G", "G": "C", "T": "A", "N": "N"}
    try:
        return "".join(complement[base] for base in reversed(seq))
    except KeyError as err:
        raise ValueError(f"Invalid nucleotide '{err.args[0]}' in sequence.") from err

def load_sequences(
    data_dir: str | Path = "data",
    train_file: str = "trainsequences.csv",
    test_file: str = "testsequences.csv",
    include_reverse_complement: bool = True,
) -> List[str]:
    
    # Load sequences from train and test files
    def _read(path: Path) -> List[str]:
        seqs: List[str] = []
        with path.open("r", encoding="utf-8") as f:
            for line in f:
                seq = line.strip()
                if seq:
                    seqs.append(seq)
        return seqs
    data_dir = Path(data_dir)
    sequences = _read(data_dir / train_file)
    sequences.extend(_read(data_dir / test_file))

    # Add reverse-complement sequences 
    if include_reverse_complement:
        original_sequences = list(sequences)
        sequences.extend(
            tqdm(
                (reverse_complement(seq) for seq in original_sequences),
                desc="Adding reverse complement",
                unit="seq",
                total=len(original_sequences)
            )
        )
    return sequences

def train_bpe_tokenizer(
    sequences: Iterable[str],
    vocab_size: int = 4096,
    min_frequency: int = 2,
    show_progress: bool = True,
) -> Tokenizer:
    # Initialize tokenizer
    SPECIAL_TOKENS = ["[UNK]", "[CLS]", "[SEP]", "[PAD]", "[MASK]"] # unkown, class, separator, padding, mask
    tokenizer = Tokenizer(models.BPE(unk_token="[UNK]"))
    tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    trainer = trainers.BpeTrainer(
        vocab_size=vocab_size,
        min_frequency=min_frequency,
        special_tokens=SPECIAL_TOKENS,
    )
    # Train tokenizer
    iterator: Iterable[str] = sequences
    total = None
    if show_progress:
        if isinstance(sequences, list):
            total = len(sequences)
        iterator = tqdm(sequences, total=total, desc="Training BPE")
    tokenizer.train_from_iterator(iterator, trainer=trainer, length=total)
    return tokenizer

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train a local DNABPE tokenizer.")
    parser.add_argument("--vocab-size", type=int, default=1024, help="Vocabulary size.")
    parser.add_argument("--min-frequency", type=int, default=10, help="Min frequency for merges.")
    args = parser.parse_args()

    # Get sequences for training
    sequences = load_sequences()

    # Train tokenizer
    tokenizer = train_bpe_tokenizer(
        sequences=sequences,
        vocab_size=args.vocab_size,
        min_frequency=args.min_frequency,
        show_progress=True,
    )

    # Save tokenizer
    output_path = Path("data/dnabpe_tokenizer.json")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(tokenizer.to_str(), encoding="utf-8")
    print(f"Saved tokenizer with vocab size {args.vocab_size} to {output_path}")
