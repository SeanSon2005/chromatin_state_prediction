from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Dict, Optional, Sequence, Tuple

import torch
from lightning import LightningDataModule
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import DataLoader, Dataset, random_split

from src.data.dna_seq_dataset import DNASeqDataset
from src.models.components.dna_transfomer import DNABertBPETokenizer, mask_mlm_inputs


class MLMCollator:
    """Apply dynamic MLM masking during batching."""

    def __init__(self, tokenizer: DNABertBPETokenizer, mask_probability: float = 0.2) -> None:
        self.tokenizer = tokenizer
        self.mask_probability = mask_probability

    def __call__(self, batch: Sequence[Dict[str, torch.Tensor]]) -> Dict[str, torch.Tensor]:
        input_ids = [item["input_ids"] for item in batch]
        attention_mask = [item["attention_mask"] for item in batch]

        padded_input_ids = pad_sequence(
            input_ids,
            batch_first=True,
            padding_value=self.tokenizer.pad_token_id,
        )
        padded_attention_mask = pad_sequence(
            attention_mask,
            batch_first=True,
            padding_value=0,
        )
        masked_input_ids, labels = mask_mlm_inputs(
            input_ids=padded_input_ids,
            attention_mask=padded_attention_mask,
            tokenizer=self.tokenizer,
            mask_probability=self.mask_probability,
        )
        return {
            "input_ids": masked_input_ids,
            "attention_mask": padded_attention_mask,
            "labels": labels,
        }


class DNASeqDataModule(LightningDataModule):
    """LightningDataModule for DNA sequence MLM pretraining."""

    def __init__(
        self,
        data_dir: str = "data/",
        train_sequences_file: str = "trainsequences.csv",
        test_sequences_file: str = "testsequences.csv",
        train_val_test_split: Sequence[float | int] = (0.95, 0.05, 0.0),
        batch_size: int = 64,
        num_workers: int = 0,
        pin_memory: bool = False,
        include_reverse_complement: bool = True,
        mask_probability: float = 0.2,
        tokenizer: Any | None = None,
    ) -> None:
        super().__init__()
        self.save_hyperparameters(logger=False, ignore=["tokenizer"])
        if tokenizer is None:
            raise ValueError(
                "A tokenizer instance must be provided (pass a DNABertBPETokenizer with tokenizer_json path)."
            )
        self.tokenizer = tokenizer
        self.collate_fn = MLMCollator(
            tokenizer=self.tokenizer, mask_probability=mask_probability
        )

        self.data_train: Optional[Dataset] = None
        self.data_val: Optional[Dataset] = None
        self.data_test: Optional[Dataset] = None
        self.batch_size_per_device = batch_size

    @property
    def _sequence_files(self) -> Tuple[str, str]:
        return (self.hparams.train_sequences_file, self.hparams.test_sequences_file)

    def prepare_data(self) -> None:
        for fname in self._sequence_files:
            path = Path(self.hparams.data_dir) / fname
            if not path.exists():
                raise FileNotFoundError(f"Sequence file not found at {path}")

    def setup(self, stage: Optional[str] = None) -> None:
        if self.trainer is not None:
            if self.hparams.batch_size % self.trainer.world_size != 0:
                raise RuntimeError(
                    f"Batch size ({self.hparams.batch_size}) is not divisible by the number of devices ({self.trainer.world_size})."
                )
            self.batch_size_per_device = self.hparams.batch_size // self.trainer.world_size

        if not self.data_train and not self.data_val and not self.data_test:
            dataset = DNASeqDataset(
                data_dir=self.hparams.data_dir,
                sequence_files=self._sequence_files,
                tokenizer=self.tokenizer,
                include_reverse_complement=self.hparams.include_reverse_complement,
            )
            split_lengths = self._compute_split_lengths(len(dataset))
            self.data_train, self.data_val, self.data_test = random_split(
                dataset=dataset,
                lengths=split_lengths,
                generator=torch.Generator().manual_seed(42),
            )

    def train_dataloader(self) -> DataLoader[Any]:
        return DataLoader(
            dataset=self.data_train,
            batch_size=self.batch_size_per_device,
            num_workers=self.hparams.num_workers,
            pin_memory=self.hparams.pin_memory,
            shuffle=True,
            collate_fn=self.collate_fn,
        )

    def val_dataloader(self) -> DataLoader[Any]:
        return DataLoader(
            dataset=self.data_val,
            batch_size=self.batch_size_per_device,
            num_workers=self.hparams.num_workers,
            pin_memory=self.hparams.pin_memory,
            shuffle=False,
            collate_fn=self.collate_fn,
        )

    def test_dataloader(self) -> DataLoader[Any]:
        if self.data_test is None or len(self.data_test) == 0:
            return self.val_dataloader()
        return DataLoader(
            dataset=self.data_test,
            batch_size=self.batch_size_per_device,
            num_workers=self.hparams.num_workers,
            pin_memory=self.hparams.pin_memory,
            shuffle=False,
            collate_fn=self.collate_fn,
        )

    def _compute_split_lengths(self, dataset_size: int) -> Tuple[int, int, int]:
        split = self.hparams.train_val_test_split
        if len(split) != 3:
            raise ValueError("train_val_test_split must have exactly 3 elements.")

        if any(isinstance(x, float) for x in split):
            total = float(sum(split))
            if not math.isclose(total, 1.0, rel_tol=1e-5):
                raise ValueError("Fractional splits must sum to 1.0.")
            lengths = [int(dataset_size * float(frac)) for frac in split]
            lengths[-1] = dataset_size - sum(lengths[:-1])
        else:
            lengths = list(split)
            if sum(lengths) != dataset_size:
                raise ValueError(
                    f"Provided split lengths {lengths} do not match dataset size {dataset_size}."
                )

        return tuple(lengths)

    def teardown(self, stage: Optional[str] = None) -> None:
        pass

    def state_dict(self) -> Dict[Any, Any]:
        return {}

    def load_state_dict(self, state_dict: Dict[str, Any]) -> None:
        pass
