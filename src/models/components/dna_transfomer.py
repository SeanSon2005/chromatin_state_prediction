from __future__ import annotations
from dataclasses import dataclass
import math
from typing import Any, Dict, List, Optional, Sequence, Tuple
import torch
import torch.nn.functional as F
from torch import nn
from tokenizers import Tokenizer

IGNORE_INDEX = -100

@dataclass
class TokenizerOutput:
    ids: List[int]
    attention_mask: List[int]

class DNABertBPETokenizer:
    def __init__(self, tokenizer_json: str = "data/dnabpe_tokenizer.json") -> None:
        self._tok = Tokenizer.from_file(tokenizer_json)
        self._pad = self._id("[PAD]")
        self._unk = self._id("[UNK]")
        self._cls = self._id("[CLS]")
        self._sep = self._id("[SEP]")
        self._mask = self._id("[MASK]")
        self._special_ids = [self._unk, self._cls, self._sep, self._pad, self._mask]

    def _id(self, token: str) -> int:
        tid = self._tok.token_to_id(token)
        if tid is None:
            raise ValueError(f"Token {token} not found in tokenizer vocab.")
        return int(tid)

    @property
    def vocab_size(self) -> int:
        return int(self._tok.get_vocab_size())
    @property
    def pad_token_id(self) -> int:
        return self._pad
    @property
    def unk_token_id(self) -> int:
        return self._unk
    @property
    def cls_token_id(self) -> int:
        return self._cls
    @property
    def sep_token_id(self) -> int:
        return self._sep
    @property
    def mask_token_id(self) -> int:
        return self._mask
    @property
    def special_token_ids(self) -> Sequence[int]:
        return self._special_ids
    @property
    def non_special_token_ids(self) -> Sequence[int]:
        return [i for i in range(self.vocab_size) if i not in self._special_ids]

    def encode(
        self,
        seq: str,
        add_special_tokens: bool = True,
        max_length: Optional[int] = None,
        pad_to_max_length: bool = False,
    ) -> TokenizerOutput:
        """
        Returns ids + attention_mask (1 for real tokens, 0 for padding)
        """
        enc = self._tok.encode(seq.upper(), add_special_tokens=add_special_tokens)
        ids = list(enc.ids)

        if max_length is not None:
            if len(ids) > max_length:
                ids = ids[:max_length]

            if pad_to_max_length and len(ids) < max_length:
                pad_n = max_length - len(ids)
                ids = ids + [self.pad_token_id] * pad_n

        attention_mask = [0 if i == self.pad_token_id else 1 for i in ids]
        return TokenizerOutput(ids=ids, attention_mask=attention_mask)

    def encode_batch(
        self,
        seqs: List[str],
        add_special_tokens: bool = True,
        max_length: Optional[int] = None,
        pad_to_max_length: bool = False,
    ) -> List[TokenizerOutput]:
        seqs = [s.upper() for s in seqs]
        encs = self._tok.encode_batch(seqs, add_special_tokens=add_special_tokens)

        outs: List[TokenizerOutput] = []
        for enc in encs:
            ids = list(enc.ids)

            if max_length is not None:
                if len(ids) > max_length:
                    ids = ids[:max_length]
                if pad_to_max_length and len(ids) < max_length:
                    ids = ids + [self.pad_token_id] * (max_length - len(ids))

            attention_mask = [0 if i == self.pad_token_id else 1 for i in ids]
            outs.append(TokenizerOutput(ids=ids, attention_mask=attention_mask))
        return outs

class AlibiPositionBias(nn.Module):
    """ALiBi-style linear position bias used by DNABERT-2."""

    def __init__(self, num_heads: int, max_position_embeddings: int = 512) -> None:
        super().__init__()
        self.num_heads = num_heads
        self.max_position_embeddings = max_position_embeddings
        bias = self._build_bias(max_position_embeddings)
        self.register_buffer("bias", bias, persistent=False)

    def _get_slopes(self, n_heads: int) -> List[float]:
        def get_slopes_power_of_2(n: int) -> List[float]:
            start = 2 ** (-2 ** -(math.log2(n) - 3))
            ratio = start
            return [start * ratio**i for i in range(n)]

        if math.log2(n_heads).is_integer():
            return get_slopes_power_of_2(n_heads)
        closest_power_of_2 = 2 ** math.floor(math.log2(n_heads))
        slopes_a = get_slopes_power_of_2(closest_power_of_2)
        slopes_b = self._get_slopes(2 * closest_power_of_2)
        slopes_b = slopes_b[0::2][: n_heads - closest_power_of_2]
        return slopes_a + slopes_b

    def _build_bias(
        self,
        size: int,
        device: Optional[torch.device] = None,
        dtype: Optional[torch.dtype] = None,
    ) -> torch.Tensor:
        context_position = torch.arange(size, device=device)
        memory_position = torch.arange(size, device=device)
        relative_position = (memory_position[None, :] - context_position[:, None]).abs()
        slopes = torch.tensor(self._get_slopes(self.num_heads), device=device, dtype=dtype)
        bias = slopes[:, None, None] * -relative_position[None, :, :]
        return bias

    def forward(self, seq_len: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
        if seq_len > self.bias.size(-1):
            self.bias = self._build_bias(seq_len, device=device, dtype=dtype)
        return self.bias[..., :seq_len, :seq_len]


class DNABert2Attention(nn.Module):
    """Multi-head attention with ALiBi bias."""

    def __init__(self, d_model: int, num_heads: int, attn_dropout: float = 0.0, dropout: float = 0.1) -> None:
        super().__init__()
        if d_model % num_heads != 0:
            raise ValueError("d_model must be divisible by num_heads.")
        self.num_heads = num_heads
        self.head_dim = d_model // num_heads
        self.qkv = nn.Linear(d_model, 3 * d_model)
        self.out_proj = nn.Linear(d_model, d_model)
        self.attn_dropout = attn_dropout
        self.dropout = nn.Dropout(dropout)

    def forward(
        self, x: torch.Tensor, attention_mask: torch.Tensor, position_bias: torch.Tensor
    ) -> torch.Tensor:
        bsz, seq_len, _ = x.shape
        qkv = self.qkv(x).view(bsz, seq_len, 3, self.num_heads, self.head_dim)
        q, k, v = qkv.unbind(dim=2)
        q = q.transpose(1, 2)
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)

        attn_scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.head_dim)
        attn_scores = attn_scores + position_bias.unsqueeze(0).to(dtype=attn_scores.dtype)

        if attention_mask is not None:
            mask = attention_mask[:, None, None, :].to(dtype=attn_scores.dtype)
            attn_scores = attn_scores.masked_fill(mask == 0, torch.finfo(attn_scores.dtype).min)

        attn_weights = F.softmax(attn_scores, dim=-1)
        attn_weights = F.dropout(attn_weights, p=self.attn_dropout, training=self.training)

        context = torch.matmul(attn_weights, v)
        context = context.transpose(1, 2).contiguous().view(bsz, seq_len, -1)
        out = self.out_proj(context)
        return self.dropout(out)


class DNABert2FeedForward(nn.Module):
    """Gated Linear Unit FFN used by DNABERT-2."""

    def __init__(self, d_model: int, intermediate_size: int, dropout: float) -> None:
        super().__init__()
        self.fc1 = nn.Linear(d_model, intermediate_size * 2)
        self.fc2 = nn.Linear(intermediate_size, d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        gate, value = self.fc1(x).chunk(2, dim=-1)
        x = F.gelu(gate) * value
        x = self.dropout(x)
        x = self.fc2(x)
        return self.dropout(x)


class DNABert2EncoderLayer(nn.Module):
    def __init__(
        self,
        d_model: int,
        num_heads: int,
        intermediate_size: int,
        dropout: float,
        attn_dropout: float,
    ) -> None:
        super().__init__()
        self.attn_norm = nn.LayerNorm(d_model)
        self.ff_norm = nn.LayerNorm(d_model)
        self.attn = DNABert2Attention(
            d_model=d_model,
            num_heads=num_heads,
            attn_dropout=attn_dropout,
            dropout=dropout,
        )
        self.ff = DNABert2FeedForward(
            d_model=d_model,
            intermediate_size=intermediate_size,
            dropout=dropout,
        )

    def forward(self, hidden_states: torch.Tensor, attention_mask: torch.Tensor, position_bias: torch.Tensor) -> torch.Tensor:
        attn_out = self.attn(self.attn_norm(hidden_states), attention_mask, position_bias)
        hidden_states = hidden_states + attn_out
        ff_out = self.ff(self.ff_norm(hidden_states))
        hidden_states = hidden_states + ff_out
        return hidden_states


class DNABert2LanguageModel(nn.Module):
    """DNABERT-2 style BERT encoder with BPE tokenizer and ALiBi bias."""

    def __init__(
        self,
        tokenizer: DNABertBPETokenizer,
        d_model: int = 768,
        n_layers: int = 12,
        n_heads: int = 12,
        intermediate_size: int = 3072,
        dropout: float = 0.1,
        attn_dropout: float = 0.0,
        max_position_embeddings: int = 512,
        tie_word_embeddings: bool = True,
    ) -> None:
        super().__init__()
        self.tokenizer = tokenizer
        self.d_model = d_model
        self.tie_word_embeddings = tie_word_embeddings

        self.word_embeddings = nn.Embedding(
            tokenizer.vocab_size, d_model, padding_idx=tokenizer.pad_token_id
        )
        self.token_type_embeddings = nn.Embedding(2, d_model)
        self.embeddings_norm = nn.LayerNorm(d_model)
        self.embeddings_dropout = nn.Dropout(dropout)

        self.position_bias = AlibiPositionBias(
            num_heads=n_heads, max_position_embeddings=max_position_embeddings
        )
        self.layers = nn.ModuleList(
            [
                DNABert2EncoderLayer(
                    d_model=d_model,
                    num_heads=n_heads,
                    intermediate_size=intermediate_size,
                    dropout=dropout,
                    attn_dropout=attn_dropout,
                )
                for _ in range(n_layers)
            ]
        )
        self.final_norm = nn.LayerNorm(d_model)
        self.mlm_transform = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.GELU(),
            nn.LayerNorm(d_model),
        )
        self.mlm_head = nn.Linear(d_model, tokenizer.vocab_size, bias=True)
        if self.tie_word_embeddings:
            self.mlm_head.weight = self.word_embeddings.weight

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        labels: Optional[torch.Tensor] = None,
        return_hidden_states: bool = False,
    ) -> Dict[str, torch.Tensor]:
        if attention_mask is None:
            attention_mask = (input_ids != self.tokenizer.pad_token_id).long()

        token_type_ids = torch.zeros_like(input_ids)
        x = self.word_embeddings(input_ids) + self.token_type_embeddings(token_type_ids)
        x = self.embeddings_norm(x)
        x = self.embeddings_dropout(x)

        pos_bias = self.position_bias(
            seq_len=input_ids.size(1),
            device=input_ids.device,
            dtype=x.dtype,
        )

        for layer in self.layers:
            x = layer(x, attention_mask, pos_bias)

        hidden_states = self.final_norm(x)
        logits = self.mlm_head(self.mlm_transform(hidden_states))

        loss = None
        if labels is not None:
            loss = F.cross_entropy(
                logits.view(-1, logits.size(-1)),
                labels.view(-1),
                ignore_index=IGNORE_INDEX,
            )

        output: Dict[str, torch.Tensor] = {"logits": logits}
        if loss is not None:
            output["loss"] = loss
        if return_hidden_states:
            output["hidden_states"] = hidden_states
        return output


def mask_mlm_inputs(
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor,
    tokenizer: Any,
    mask_probability: float = 0.2,
) -> Tuple[torch.Tensor, torch.Tensor]:
    device = input_ids.device
    labels = input_ids.clone()

    special_ids = torch.tensor(tokenizer.special_token_ids, device=device)
    is_special = (input_ids[..., None] == special_ids).any(dim=-1)
    candidate_mask = attention_mask.bool() & (~is_special)

    rand = torch.rand_like(input_ids, dtype=torch.float)
    mask_targets = candidate_mask & (rand < mask_probability)

    labels = labels.masked_fill(~mask_targets, IGNORE_INDEX)

    masked_input_ids = input_ids.clone()
    replace_prob = torch.rand_like(input_ids, dtype=torch.float)

    mask_mask = mask_targets & (replace_prob < 0.8)
    random_mask = mask_targets & (replace_prob >= 0.8) & (replace_prob < 0.9)

    masked_input_ids[mask_mask] = tokenizer.mask_token_id

    if random_mask.any():
        candidate_ids = torch.tensor(
            tokenizer.non_special_token_ids, device=device, dtype=masked_input_ids.dtype
        )
        if candidate_ids.numel() == 0:
            raise ValueError("Tokenizer must provide at least one non-special token id.")
        random_indices = torch.randint(
            low=0, high=candidate_ids.numel(), size=(random_mask.sum(),), device=device
        )
        masked_input_ids[random_mask] = candidate_ids[random_indices]

    return masked_input_ids, labels
