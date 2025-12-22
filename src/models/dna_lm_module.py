from __future__ import annotations

from typing import Any, Dict, Optional

import hydra
import torch
from lightning import LightningModule
from torchmetrics import MeanMetric


class DNALMLitModule(LightningModule):
    """LightningModule for reverse-complement equivariant DNA MLM."""

    def __init__(
        self,
        net: torch.nn.Module,
        optimizer: torch.optim.Optimizer,
        scheduler: Dict[str, Any] | None = None,
        compile: bool = False,
    ) -> None:
        super().__init__()
        self.save_hyperparameters(logger=False)
        self.net = net

        self.train_loss = MeanMetric()
        self.val_loss = MeanMetric()

    def forward(self, input_ids: torch.Tensor, attention_mask: Optional[torch.Tensor] = None) -> Any:
        return self.net(input_ids=input_ids, attention_mask=attention_mask)

    def on_train_start(self) -> None:
        self.train_loss.reset()
        self.val_loss.reset()

    def training_step(self, batch: Dict[str, torch.Tensor], batch_idx: int) -> torch.Tensor:
        outputs = self.net(
            input_ids=batch["input_ids"],
            attention_mask=batch["attention_mask"],
            labels=batch.get("labels"),
        )
        loss = outputs["loss"]
        self.train_loss(loss)
        self.log("train/loss", self.train_loss, on_step=False, on_epoch=True, prog_bar=True)
        return loss

    def validation_step(self, batch: Dict[str, torch.Tensor], batch_idx: int) -> None:
        outputs = self.net(
            input_ids=batch["input_ids"],
            attention_mask=batch["attention_mask"],
            labels=batch.get("labels"),
        )
        loss = outputs["loss"]
        self.val_loss(loss)
        self.log("val/loss", self.val_loss, on_step=False, on_epoch=True, prog_bar=True)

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
    _ = DNALMLitModule(None, None, None, None)
