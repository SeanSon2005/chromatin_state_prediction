import math
from pathlib import Path
from typing import Any, Dict, Optional, Sequence, Tuple

import torch
from lightning import LightningDataModule
from torch.utils.data import DataLoader, Dataset, random_split

from src.data.dna_dataset import DNA_Dataset


class DNADataModule(LightningDataModule):
    """LightningDataModule for fixed-length DNA sequence classification."""

    def __init__(
        self,
        data_dir: str = "data/",
        sequences_file: str = "trainsequences.csv",
        labels_file: str = "trainlabels.csv",
        train_val_test_split: Sequence[float | int] = (0.8, 0.1, 0.1),
        batch_size: int = 64,
        num_workers: int = 0,
        pin_memory: bool = False,
        one_hot: bool = True,
        include_reverse_complement: bool = True,
    ) -> None:
        """Initialize the DNADataModule.

        :param data_dir: Base directory containing the CSV files.
        :param sequences_file: Filename for DNA sequences.
        :param labels_file: Filename for class labels.
        :param train_val_test_split: Fractions (summing to 1.0) or absolute counts for the splits.
        :param batch_size: Batch size across all devices.
        :param num_workers: Number of workers for the dataloaders.
        :param pin_memory: Whether dataloaders should use pinned memory.
        :param one_hot: Whether to one-hot encode sequences.
        :param include_reverse_complement: Whether to append reverse complements as extra samples.
        """
        super().__init__()
        self.save_hyperparameters(logger=False)

        self.data_train: Optional[Dataset] = None
        self.data_val: Optional[Dataset] = None
        self.data_test: Optional[Dataset] = None

        self.batch_size_per_device = batch_size

    @property
    def num_classes(self) -> int:
        return 18

    @property
    def _sequence_path(self) -> Path:
        return Path(self.hparams.data_dir) / self.hparams.sequences_file

    @property
    def _labels_path(self) -> Path:
        return Path(self.hparams.data_dir) / self.hparams.labels_file

    def prepare_data(self) -> None:
        """Verify that required data files exist."""
        if not self._sequence_path.exists():
            raise FileNotFoundError(f"Sequence file not found at {self._sequence_path}")
        if not self._labels_path.exists():
            raise FileNotFoundError(f"Label file not found at {self._labels_path}")

    def setup(self, stage: Optional[str] = None) -> None:
        if self.trainer is not None:
            if self.hparams.batch_size % self.trainer.world_size != 0:
                raise RuntimeError(
                    f"Batch size ({self.hparams.batch_size}) is not divisible by the number of devices ({self.trainer.world_size})."
                )
            self.batch_size_per_device = self.hparams.batch_size // self.trainer.world_size

        if not self.data_train and not self.data_val and not self.data_test:
            dataset = DNA_Dataset(
                sequences_file=self._sequence_path,
                labels_file=self._labels_path,
                one_hot=self.hparams.one_hot,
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
        )

    def val_dataloader(self) -> DataLoader[Any]:
        return DataLoader(
            dataset=self.data_val,
            batch_size=self.batch_size_per_device,
            num_workers=self.hparams.num_workers,
            pin_memory=self.hparams.pin_memory,
            shuffle=False,
        )

    def test_dataloader(self) -> DataLoader[Any]:
        return DataLoader(
            dataset=self.data_test,
            batch_size=self.batch_size_per_device,
            num_workers=self.hparams.num_workers,
            pin_memory=self.hparams.pin_memory,
            shuffle=False,
        )

    def teardown(self, stage: Optional[str] = None) -> None:
        pass

    def state_dict(self) -> Dict[Any, Any]:
        return {}

    def load_state_dict(self, state_dict: Dict[str, Any]) -> None:
        pass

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


if __name__ == "__main__":
    data_module = DNADataModule()
    data_module.prepare_data()
    data_module.setup()
    train_loader = data_module.train_dataloader()
    for i, batch in enumerate(train_loader):
        sequences, labels = batch
        print(i, sequences.shape, labels.shape)
