"""Unified Vision-Language model wrappers (Hugging Face ViLT + offline CrossModalVLM)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .datasets import (
    SYNTH_ANSWER_TO_ID,
    SYNTH_ANSWERS,
    SYNTH_VOCAB,
    VQASample,
    encode_synthetic_question,
)


@dataclass
class BatchPrediction:
    """Predictions and calibrated confidence probabilities for a batch of VQA samples."""

    answers: List[str]
    confidences: List[float]
    logits: np.ndarray


class CrossModalBlock(nn.Module):
    """Compact Transformer block with self-attention and gated MLP."""

    def __init__(self, dim: int = 128, n_heads: int = 4, mlp_ratio: float = 2.0) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.qkv = nn.Linear(dim, dim * 3)
        self.proj = nn.Linear(dim, dim)
        self.n_heads = n_heads
        self.head_dim = dim // n_heads
        hidden = int(dim * mlp_ratio)
        self.norm2 = nn.LayerNorm(dim)
        self.fc1 = nn.Linear(dim, hidden)
        self.fc2 = nn.Linear(hidden, dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, n, d = x.shape
        qkv = self.qkv(self.norm1(x)).reshape(b, n, 3, self.n_heads, self.head_dim)
        q, k, v = qkv.permute(2, 0, 3, 1, 4).unbind(0)
        attn = F.scaled_dot_product_attention(q, k, v)
        x = x + self.proj(attn.transpose(1, 2).reshape(b, n, d))
        x = x + self.fc2(F.gelu(self.fc1(self.norm2(x))))
        return x


class CrossModalVLM(nn.Module):
    """Lightweight multimodal Transformer for deterministic offline PTQ benchmarks and CI."""

    def __init__(
        self,
        dim: int = 128,
        depth: int = 4,
        vocab_size: int = len(SYNTH_VOCAB),
        num_answers: int = len(SYNTH_ANSWERS),
    ) -> None:
        super().__init__()
        self.patch_stem = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=8, stride=8),
            nn.GELU(),
            nn.Conv2d(32, dim, kernel_size=2, stride=2),
            nn.GELU(),
        )
        self.vis_pos = nn.Parameter(torch.randn(1, 16, dim) * 0.02)
        self.tok_emb = nn.Embedding(vocab_size, dim)
        self.txt_pos = nn.Parameter(torch.randn(1, 8, dim) * 0.02)
        self.blocks = nn.ModuleList([CrossModalBlock(dim=dim) for _ in range(depth)])
        self.norm = nn.LayerNorm(dim)
        self.head_proj = nn.Linear(dim * 2, dim)
        self.classifier = nn.Linear(dim, num_answers)

    def forward(self, images: torch.Tensor, tokens: torch.Tensor) -> torch.Tensor:
        vis = self.patch_stem(images).flatten(2).transpose(1, 2) + self.vis_pos
        txt = self.tok_emb(tokens) + self.txt_pos[:, : tokens.size(1)]
        x = torch.cat([vis, txt], dim=1)
        for blk in self.blocks:
            x = blk(x)
        x = self.norm(x)
        pooled = torch.cat([x[:, :16].mean(dim=1), x[:, 16:].mean(dim=1)], dim=-1)
        return self.classifier(F.gelu(self.head_proj(pooled)))


def _samples_to_synthetic_tensors(
    samples: Sequence[VQASample],
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    imgs = []
    toks = []
    labels = []
    for s in samples:
        arr = np.asarray(s.image.resize((64, 64)), dtype=np.float32) / 255.0
        imgs.append(arr.transpose(2, 0, 1))
        toks.append(encode_synthetic_question(s.question))
        labels.append(SYNTH_ANSWER_TO_ID.get(s.answers[0], 0))
    return (
        torch.from_numpy(np.stack(imgs, axis=0)),
        torch.from_numpy(np.stack(toks, axis=0)),
        torch.tensor(labels, dtype=torch.long),
    )


def train_synthetic_vlm(
    train_samples: Sequence[VQASample],
    epochs: int = 8,
    batch_size: int = 64,
    lr: float = 2e-3,
    seed: int = 42,
) -> CrossModalVLM:
    """Train a compact CrossModalVLM on CPU for fast deterministic CI benchmarking."""
    torch.manual_seed(seed)
    model = CrossModalVLM()
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-2)
    imgs, toks, labels = _samples_to_synthetic_tensors(train_samples)
    n = imgs.size(0)
    rng = np.random.default_rng(seed)

    model.train()
    for _ in range(epochs):
        perm = rng.permutation(n)
        for start in range(0, n, batch_size):
            idx = perm[start : start + batch_size]
            logits = model(imgs[idx], toks[idx])
            loss = F.cross_entropy(logits, labels[idx])
            opt.zero_grad()
            loss.backward()
            opt.step()
    model.eval()
    return model


class SyntheticVLMWrapper:
    """Uniform wrapper around CrossModalVLM matching HFViLTWrapper."""

    def __init__(self, model: CrossModalVLM) -> None:
        self.model = model
        self.model_name = "CrossModalVLM (offline synthetic)"
        self.device = torch.device("cpu")

    def forward_samples(self, model: nn.Module, samples: Sequence[VQASample]) -> torch.Tensor:
        imgs, toks, _ = _samples_to_synthetic_tensors(samples)
        return model(imgs.to(self.device), toks.to(self.device))

    @torch.no_grad()
    def predict_batch(self, model: nn.Module, samples: Sequence[VQASample]) -> BatchPrediction:
        logits = self.forward_samples(model, samples).float()
        probs = F.softmax(logits, dim=-1)
        conf, idx = probs.max(dim=-1)
        answers = [SYNTH_ANSWERS[int(i)] for i in idx.cpu().tolist()]
        return BatchPrediction(
            answers=answers,
            confidences=[float(c) for c in conf.cpu().tolist()],
            logits=logits.cpu().numpy(),
        )

    def clone_model(self) -> nn.Module:
        import copy

        return copy.deepcopy(self.model).eval()


class HFViLTWrapper:
    """Wrapper around pretrained Hugging Face ViLT VQA model (`dandelin/vilt-b32-finetuned-vqa`)."""

    def __init__(self, model_id: str = "dandelin/vilt-b32-finetuned-vqa") -> None:
        from transformers import ViltForQuestionAnswering, ViltProcessor  # optional dep

        self.model_name = model_id
        self.device = torch.device("cpu")
        self.processor = ViltProcessor.from_pretrained(model_id)
        self.model = ViltForQuestionAnswering.from_pretrained(model_id).to(self.device)
        self.model.eval()
        self.id2label: Dict[int, str] = {
            int(k): str(v) for k, v in self.model.config.id2label.items()
        }

    def _prepare_inputs(self, samples: Sequence[VQASample]) -> dict:
        images = [s.image for s in samples]
        questions = [s.question for s in samples]
        enc = self.processor(
            images,
            questions,
            return_tensors="pt",
            padding=True,
            truncation=True,
        )
        return {k: v.to(self.device) for k, v in enc.items()}

    def forward_samples(self, model: nn.Module, samples: Sequence[VQASample]) -> torch.Tensor:
        enc = self._prepare_inputs(samples)
        return model(**enc).logits

    @torch.no_grad()
    def predict_batch(self, model: nn.Module, samples: Sequence[VQASample]) -> BatchPrediction:
        logits = self.forward_samples(model, samples).float()
        probs = F.softmax(logits, dim=-1)
        conf, idx = probs.max(dim=-1)
        answers = [self.id2label.get(int(i), "") for i in idx.cpu().tolist()]
        return BatchPrediction(
            answers=answers,
            confidences=[float(c) for c in conf.cpu().tolist()],
            logits=logits.cpu().numpy(),
        )

    def clone_model(self) -> nn.Module:
        import copy

        return copy.deepcopy(self.model).eval()


def iter_linear_layers(model: nn.Module) -> List[Tuple[str, nn.Linear]]:
    """Return all named nn.Linear layers in deterministic traversal order."""
    return [(name, mod) for name, mod in model.named_modules() if isinstance(mod, nn.Linear)]
