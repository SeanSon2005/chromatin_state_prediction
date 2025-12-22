from __future__ import annotations

import os
from pathlib import Path
from typing import List, Optional

import torch
import torch.nn.functional as F
from torch import nn

from src.models.components.dna_transfomer import DNABert2LanguageModel, DNABertBPETokenizer

# Avoid tokenizers parallelism warnings in forked dataloader contexts.
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")


class DNALMBiLSTM(nn.Module):
    """Classifier that freezes a pretrained DNA LM and adds a BiLSTM head."""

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
        lstm_hidden_size: int = 256,
        lstm_num_layers: int = 2,
        lstm_dropout: float = 0.3,
        classifier_dropout: float = 0.2,
        num_classes: int = 18,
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
        self._freeze_lm()

        self.lstm = nn.LSTM(
            input_size=d_model,
            hidden_size=lstm_hidden_size,
            num_layers=lstm_num_layers,
            dropout=lstm_dropout if lstm_num_layers > 1 else 0.0,
            batch_first=True,
            bidirectional=True,
        )
        self.classifier = nn.Sequential(
            nn.Dropout(classifier_dropout),
            nn.Linear(2 * lstm_hidden_size, num_classes),
        )

        self.register_buffer(
            "idx_to_base",
            torch.tensor([ord("A"), ord("C"), ord("G"), ord("T")], dtype=torch.uint8),
            persistent=False,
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
            print(f"[DNALMBiLSTM] Warning: missing LM keys: {missing}")
        if unexpected:
            print(f"[DNALMBiLSTM] Warning: unexpected LM keys: {unexpected}")
        self.lm.eval()

    def _freeze_lm(self) -> None:
        for param in self.lm.parameters():
            param.requires_grad = False

    def _decode_one_hot(self, x: torch.Tensor) -> List[str]:
        # x: (B, C, L) where C=4
        idx = x.argmax(dim=1)  # (B, L)
        return self._indices_to_strings(idx)

    def _indices_to_strings(self, idx: torch.Tensor) -> List[str]:
        # idx: (B, L) integers 0-3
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
            lm_out = self.lm(input_ids=input_ids, attention_mask=attention_mask, return_hidden_states=True)
            hidden_states = lm_out["hidden_states"]  # (B, T, d_model)

        lstm_out, _ = self.lstm(hidden_states)
        mask = attention_mask.unsqueeze(-1).type_as(lstm_out)
        masked_sum = (lstm_out * mask).sum(dim=1)
        lengths = mask.sum(dim=1).clamp(min=1.0)
        pooled = masked_sum / lengths
        logits = self.classifier(pooled)
        return logits
