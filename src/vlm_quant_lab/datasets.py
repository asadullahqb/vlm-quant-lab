"""Public VQA loader and deterministic synthetic VQA generator for offline CI."""

from __future__ import annotations

import random
import re
from collections import Counter
from dataclasses import dataclass
from typing import Iterable, List, Sequence

import numpy as np
from PIL import Image, ImageDraw

COLORS = ("red", "green", "blue", "yellow")
COLOR_RGB = {
    "red": (220, 48, 48),
    "green": (40, 170, 75),
    "blue": (45, 105, 225),
    "yellow": (235, 195, 35),
}
SHAPES = ("circle", "square", "triangle")

SYNTH_VOCAB: List[str] = [
    "<pad>",
    "is",
    "there",
    "a",
    "how",
    "many",
    "what",
    "color",
    "the",
    "shapes",
    "are",
    "in",
    "image",
    "left",
    "right",
    *COLORS,
    *SHAPES,
]
SYNTH_TOKEN_TO_ID = {tok: i for i, tok in enumerate(SYNTH_VOCAB)}
SYNTH_ANSWERS: List[str] = ["yes", "no", "0", "1", "2", "3", "4", *COLORS]
SYNTH_ANSWER_TO_ID = {ans: i for i, ans in enumerate(SYNTH_ANSWERS)}

_PUNCT_RE = re.compile(r"[^\w\s]")
_NUMBER_WORDS = {
    "zero": "0",
    "one": "1",
    "two": "2",
    "three": "3",
    "four": "4",
    "five": "5",
    "six": "6",
    "seven": "7",
    "eight": "8",
    "nine": "9",
    "ten": "10",
}


@dataclass
class VQASample:
    """Normalized visual question-answering evaluation example."""

    image: Image.Image
    question: str
    answers: List[str]
    category: str  # "yes/no" | "number" | "other"
    sample_id: str


def normalize_answer(ans: str) -> str:
    """Lowercase, strip punctuation, normalize number words and extra whitespace."""
    cleaned = _PUNCT_RE.sub(" ", str(ans).lower()).strip()
    cleaned = " ".join(cleaned.split())
    return _NUMBER_WORDS.get(cleaned, cleaned)


def infer_category(answers: Sequence[str], question: str = "") -> str:
    """Bucket a VQA example into yes/no, number, or other reasoning slices."""
    norm = [normalize_answer(a) for a in answers if str(a).strip()]
    if norm:
        top = Counter(norm).most_common(1)[0][0]
        if top in {"yes", "no"}:
            return "yes/no"
        if top.isdigit():
            return "number"
    q = question.lower().strip()
    if q.startswith("how many"):
        return "number"
    if q.startswith(("is ", "are ", "do ", "does ", "can ", "has ", "have ")):
        return "yes/no"
    return "other"


def vqa_soft_accuracy(prediction: str, answers: Iterable[str]) -> float:
    """Compute standard VQA accuracy: min(1.0, matching_annotations / 3) for multi-annotator sets.

    For single-answer datasets, falls back to exact match (0.0 or 1.0).
    """
    norm_pred = normalize_answer(prediction)
    norm_gt = [normalize_answer(a) for a in answers if str(a).strip()]
    if not norm_gt:
        return 0.0
    if len(norm_gt) == 1:
        return 1.0 if norm_pred == norm_gt[0] else 0.0
    matches = sum(1 for a in norm_gt if a == norm_pred)
    return float(min(1.0, matches / 3.0))


def _extract_answers(row: dict) -> List[str]:
    if "answers" in row and isinstance(row["answers"], list):
        out: List[str] = []
        for item in row["answers"]:
            if isinstance(item, dict) and "answer" in item:
                out.append(str(item["answer"]))
            elif isinstance(item, str):
                out.append(item)
        if out:
            return out
    for key in ("multiple_choice_answer", "answer", "label"):
        val = row.get(key)
        if val is not None and str(val).strip():
            return [str(val)]
    return []


def load_public_vqa_samples(
    n_samples: int = 200,
    seed: int = 42,
    dataset_name: str | None = None,
) -> tuple[List[VQASample], str]:
    """Load real public VQA samples from Hugging Face using streaming to stay lightweight."""
    from datasets import load_dataset  # optional dependency

    candidates = (
        [(dataset_name, "validation")]
        if dataset_name
        else [
            ("merve/vqav2-small", "validation"),
            ("HuggingFaceM4/VQAv2", "validation"),
            ("Graphcore/vqa", "validation"),
        ]
    )

    last_err: Exception | None = None
    for name, split in candidates:
        try:
            ds = load_dataset(name, split=split, streaming=True)
            pool: List[VQASample] = []
            # Collect a bounded buffer larger than n_samples for balanced shuffling.
            buffer_limit = max(n_samples * 3, 450)
            for idx, row in enumerate(ds):
                img = row.get("image")
                q = row.get("question")
                answers = _extract_answers(row)
                if img is None or not q or not answers:
                    continue
                if not isinstance(img, Image.Image):
                    continue
                rgb = img.convert("RGB")
                cat = infer_category(answers, str(q))
                pool.append(
                    VQASample(
                        image=rgb,
                        question=str(q).strip(),
                        answers=answers,
                        category=cat,
                        sample_id=str(row.get("question_id", idx)),
                    )
                )
                if len(pool) >= buffer_limit:
                    break
            if len(pool) >= min(n_samples, 30):
                rng = random.Random(seed)
                # Stratified selection across yes/no, number, and other for balanced slices.
                by_cat: dict[str, List[VQASample]] = {"yes/no": [], "number": [], "other": []}
                for s in pool:
                    by_cat.setdefault(s.category, []).append(s)
                for items in by_cat.values():
                    rng.shuffle(items)

                selected: List[VQASample] = []
                quota = n_samples // 3
                for cat in ("yes/no", "number", "other"):
                    selected.extend(by_cat[cat][:quota])
                leftovers = [
                    s
                    for cat in ("yes/no", "number", "other")
                    for s in by_cat[cat][quota:]
                ]
                rng.shuffle(leftovers)
                selected.extend(leftovers[: max(0, n_samples - len(selected))])
                rng.shuffle(selected)
                return selected[:n_samples], f"{name}:{split}"
        except Exception as exc:  # pragma: no cover - network fallback path
            last_err = exc
            continue

    raise RuntimeError(f"Unable to load any public VQA dataset from Hugging Face: {last_err}")


def encode_synthetic_question(question: str, max_len: int = 8) -> np.ndarray:
    """Encode synthetic question tokens into a fixed-length integer ID vector."""
    tokens = normalize_answer(question).split()
    ids = [SYNTH_TOKEN_TO_ID.get(t, 0) for t in tokens[:max_len]]
    ids.extend([0] * (max_len - len(ids)))
    return np.asarray(ids, dtype=np.int64)


def _render_scene(rng: random.Random, size: int = 64) -> tuple[Image.Image, List[tuple[str, str]]]:
    img = Image.new("RGB", (size, size), color=(245, 246, 248))
    draw = ImageDraw.Draw(img)
    n_objs = rng.randint(1, 4)
    slots = [(16, 16), (48, 16), (16, 48), (48, 48)]
    rng.shuffle(slots)
    objects: List[tuple[str, str]] = []
    for i in range(n_objs):
        cx, cy = slots[i]
        r = rng.randint(8, 11)
        color = rng.choice(COLORS)
        shape = rng.choice(SHAPES)
        rgb = COLOR_RGB[color]
        if shape == "circle":
            draw.ellipse([cx - r, cy - r, cx + r, cy + r], fill=rgb, outline=(30, 30, 35))
        elif shape == "square":
            draw.rectangle([cx - r, cy - r, cx + r, cy + r], fill=rgb, outline=(30, 30, 35))
        else:
            pts = [(cx, cy - r), (cx - r, cy + r), (cx + r, cy + r)]
            draw.polygon(pts, fill=rgb, outline=(30, 30, 35))
        objects.append((color, shape))
    return img, objects


def build_synthetic_vqa_dataset(
    n_train: int = 600,
    n_eval: int = 240,
    seed: int = 42,
) -> tuple[List[VQASample], List[VQASample]]:
    """Generate a deterministic multi-slice visual reasoning dataset for offline CI."""
    rng = random.Random(seed)
    total = n_train + n_eval
    samples: List[VQASample] = []

    for idx in range(total):
        img, objs = _render_scene(rng)
        cat = ("yes/no", "number", "other")[idx % 3]
        if cat == "yes/no":
            target_c = rng.choice(COLORS)
            target_s = rng.choice(SHAPES)
            present = any(c == target_c and s == target_s for c, s in objs)
            question = f"is there a {target_c} {target_s}"
            ans = "yes" if present else "no"
        elif cat == "number":
            target_c = rng.choice(COLORS)
            count = sum(1 for c, _ in objs if c == target_c)
            question = f"how many {target_c} shapes"
            ans = str(count)
        else:
            target_s = rng.choice(SHAPES)
            matches = [c for c, s in objs if s == target_s]
            if not matches:
                # Re-query a shape guaranteed to be in the scene.
                ans, target_s = rng.choice(objs)
            else:
                ans = matches[0]
            question = f"what color is the {target_s}"
        samples.append(
            VQASample(
                image=img,
                question=question,
                answers=[ans],
                category=cat,
                sample_id=f"synth-{idx}",
            )
        )

    return samples[:n_train], samples[n_train:]
