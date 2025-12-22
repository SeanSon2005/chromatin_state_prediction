from __future__ import annotations

import os
from pathlib import Path
from typing import List, Optional

import torch
import torch.nn.functional as F
from torch import nn

from src.models.components.dna_transfomer import DNABert2LanguageModel, DNABertBPETokenizer

# Disable tokenizers parallelism warnings in forked dataloader workers.
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")


class DNALMHeadClassifier(nn.Module):
    """Classifier using a frozen DNA LM CLS embedding and an MLP head."""

    def __init__(
        self,
        tokenizer_json: str,
        lm_checkpoint_path: str,
        d_model: int = 768,
        n_layers: int = 12,
        n_heads: int = 12,
        intermediate_size: int = 3072,
        dropout: float = 0.1,
        attn_dropout: float = 0.0,
        max_position_embeddings: int = 512,
        tie_word_embeddings: bool = True,
        mlp_hidden_size: int = 256,
        mlp_dropout: float = 0.2,
        num_classes: int = 18,
        unfreeze_last_n_layers: int = 0,
    ) -> None:
        super().__init__()
        self.tokenizer = DNABertBPETokenizer(tokenizer_json=tokenizer_json)
        self.lm = DNABert2LanguageModel(
            tokenizer=self.tokenizer,
            d_model=d_model,
            n_layers=n_layers,
            n_heads=n_heads,
            intermediate_size=intermediate_size,
            dropout=dropout,
            attn_dropout=attn_dropout,
            max_position_embeddings=max_position_embeddings,
            tie_word_embeddings=tie_word_embeddings,
        )
        self._load_lm_weights(lm_checkpoint_path)
        self._freeze_lm(unfreeze_last_n_layers)

        self.classifier = nn.Sequential(
            nn.Dropout(mlp_dropout),
            nn.Linear(2 * d_model, mlp_hidden_size),
            nn.GELU(),
            nn.Dropout(mlp_dropout),
            nn.Linear(mlp_hidden_size, num_classes),
        )

    def _load_lm_weights(self, ckpt_path: str) -> None:
        path = Path(ckpt_path)
        if not path.exists():
            raise FileNotFoundError(f"LM checkpoint not found at {path}")
        state = torch.load(path, map_location="cpu", weights_only=False)
        state_dict = state.get("state_dict", state)
        stripped = {}
        for k, v in state_dict.items():
            if k.startswith("net."):
                stripped[k[len("net.") :]] = v
        missing, unexpected = self.lm.load_state_dict(stripped, strict=False)
        if missing:
            print(f"[DNALMHeadClassifier] Warning: missing LM keys: {missing}")
        if unexpected:
            print(f"[DNALMHeadClassifier] Warning: unexpected LM keys: {unexpected}")

    def _freeze_lm(self, unfreeze_last_n_layers: int) -> None:
        # Freeze everything
        for param in self.lm.parameters():
            param.requires_grad = False
        self.lm.eval()

        # Unfreeze the last N encoder layers and final norm
        if unfreeze_last_n_layers > 0:
            n = len(self.lm.layers)
            start = max(0, n - unfreeze_last_n_layers)
            for i, layer in enumerate(self.lm.layers):
                if i >= start:
                    layer.train()
                    for param in layer.parameters():
                        param.requires_grad = True
                else:
                    layer.eval()
            self.lm.final_norm.train()
            for param in self.lm.final_norm.parameters():
                param.requires_grad = True

    def _decode_one_hot(self, x: torch.Tensor) -> List[str]:
        idx = x.argmax(dim=1)  # (B, L)
        return self._indices_to_strings(idx)

    def _indices_to_strings(self, idx: torch.Tensor) -> List[str]:
        bases = ["A", "C", "G", "T"]
        return ["".join(bases[i] for i in seq.tolist()) for seq in idx]

    def _tokenize_batch(self, sequences: List[str], device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
        encs = self.tokenizer.encode_batch(sequences, add_special_tokens=True)
        max_len = max(len(enc.ids) for enc in encs)
        pad_id = self.tokenizer.pad_token_id
        ids = torch.full((len(encs), max_len), pad_id, dtype=torch.long, device=device)
        attn = torch.zeros((len(encs), max_len), dtype=torch.long, device=device)
        for i, enc in enumerate(encs):
            seq_len = len(enc.ids)
            ids[i, :seq_len] = torch.tensor(enc.ids, device=device, dtype=torch.long)
            attn[i, :seq_len] = 1
        return ids, attn

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Accepts one-hot (B,4,L) or index (B,L) inputs.
        if x.dim() == 3:
            sequences = self._decode_one_hot(x)
        elif x.dim() == 2:
            sequences = self._indices_to_strings(x)
        else:
            raise ValueError(f"Unsupported input shape {x.shape}; expected (B,4,L) or (B,L).")

        device = x.device
        input_ids, attention_mask = self._tokenize_batch(sequences, device=device)

        with torch.no_grad():
            lm_out = self.lm(
                input_ids=input_ids, attention_mask=attention_mask, return_hidden_states=True
            )
            hidden_states = lm_out["hidden_states"]  # (B, T, d_model) — not MLM logits

        cls_hidden = hidden_states[:, 0, :]  # CLS token
        mask = attention_mask.unsqueeze(-1).type_as(hidden_states)
        masked_sum = (hidden_states * mask).sum(dim=1)
        lengths = mask.sum(dim=1).clamp(min=1.0)
        mean_hidden = masked_sum / lengths

        pooled = torch.cat([cls_hidden, mean_hidden], dim=-1)
        logits = self.classifier(pooled)
        return logits
