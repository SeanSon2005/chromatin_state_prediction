from typing import Any, Dict, Tuple

import hydra
import torch
from lightning import LightningModule
from torchmetrics import MaxMetric, MeanMetric
from torchmetrics.classification.accuracy import Accuracy


class DNALitModule(LightningModule):
    """LightningModule for DNA sequence classification."""

    def __init__(
        self,
        net: torch.nn.Module,
        optimizer: torch.optim.Optimizer,
        scheduler: Dict[str, Any] | None,
        compile: bool,
    ) -> None:
        super().__init__()
        self.save_hyperparameters(logger=False)

        self.net = net
        self.criterion = torch.nn.CrossEntropyLoss()

        num_classes = 18
        self.train_acc = Accuracy(task="multiclass", num_classes=num_classes)
        self.val_acc = Accuracy(task="multiclass", num_classes=num_classes)
        self.test_acc = Accuracy(task="multiclass", num_classes=num_classes)

        self.train_loss = MeanMetric()
        self.val_loss = MeanMetric()
        self.test_loss = MeanMetric()

        self.val_acc_best = MaxMetric()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)

    def on_train_start(self) -> None:
        self.val_loss.reset()
        self.val_acc.reset()
        self.val_acc_best.reset()

    def model_step(
        self, batch: Tuple[torch.Tensor, torch.Tensor]
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        x, y = batch
        logits = self.forward(x)
        loss = self.criterion(logits, y)
        preds = torch.argmax(logits, dim=1)
        return loss, preds, y

    def training_step(self, batch: Tuple[torch.Tensor, torch.Tensor], batch_idx: int) -> torch.Tensor:
        loss, preds, targets = self.model_step(batch)
        self.train_loss(loss)
        self.train_acc(preds, targets)
        self.log("train/loss", self.train_loss, on_step=False, on_epoch=True, prog_bar=True)
        self.log("train/acc", self.train_acc, on_step=False, on_epoch=True, prog_bar=True)
        return loss

    def validation_step(
        self, batch: Tuple[torch.Tensor, torch.Tensor], batch_idx: int
    ) -> None:
        loss, preds, targets = self.model_step(batch)
        self.val_loss(loss)
        self.val_acc(preds, targets)
        self.log("val/loss", self.val_loss, on_step=False, on_epoch=True, prog_bar=True)
        self.log("val/acc", self.val_acc, on_step=False, on_epoch=True, prog_bar=True)

    def on_validation_epoch_end(self) -> None:
        acc = self.val_acc.compute()
        self.val_acc_best(acc)
        self.log("val/acc_best", self.val_acc_best.compute(), sync_dist=True, prog_bar=True)

    def test_step(self, batch: Tuple[torch.Tensor, torch.Tensor], batch_idx: int) -> None:
        loss, preds, targets = self.model_step(batch)
        self.test_loss(loss)
        self.test_acc(preds, targets)
        self.log("test/loss", self.test_loss, on_step=False, on_epoch=True, prog_bar=True)
        self.log("test/acc", self.test_acc, on_step=False, on_epoch=True, prog_bar=True)

    def setup(self, stage: str) -> None:
        if self.hparams.compile and stage == "fit":
            self.net = torch.compile(self.net)

    def configure_optimizers(self) -> Dict[str, Any]:
        optimizer = self.hparams.optimizer(params=self.parameters())

        scheduler_cfg = self.hparams.scheduler
        if scheduler_cfg is None:
            return {"optimizer": optimizer}

        scheduler = None
        interval = scheduler_cfg.get("interval", "epoch")
        frequency = scheduler_cfg.get("frequency", 1)
        monitor = scheduler_cfg.get("monitor")

        if scheduler_cfg.get("target_class"):
            target_class = scheduler_cfg["target_class"]
            sched_params = {
                k: v
                for k, v in scheduler_cfg.items()
                if k
                not in {
                    "target_class",
                    "interval",
                    "frequency",
                    "monitor",
                    "requires_total_steps",
                }
            }
            if scheduler_cfg.get("requires_total_steps", False):
                total_steps = int(getattr(self.trainer, "estimated_stepping_batches", 0))
                if total_steps <= 0:
                    raise ValueError(
                        "Unable to infer total steps for scheduler. "
                        "Set max_steps or disable `requires_total_steps`."
                    )
                sched_params["total_steps"] = total_steps
            scheduler = hydra.utils.instantiate(
                {"_target_": target_class, **sched_params}, optimizer=optimizer
            )
        else:
            scheduler = self.hparams.scheduler(optimizer=optimizer)

        lr_dict = {
            "scheduler": scheduler,
            "interval": interval,
            "frequency": frequency,
            "monitor": monitor,
        }
        return {"optimizer": optimizer, "lr_scheduler": lr_dict}


if __name__ == "__main__":
    _ = DNALitModule(None, None, None, None)
