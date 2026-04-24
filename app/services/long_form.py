from __future__ import annotations

import re
from typing import Iterable

import numpy as np


SENTENCE_BOUNDARY_RE = re.compile(r"(?<=[.!?…。！？])\s+|\n+")
CLAUSE_BOUNDARY_RE = re.compile(r"(?<=[,;:，；：])\s*")


def split_long_form_text(text: str, *, max_chars: int, min_chars: int) -> list[str]:
    normalized = _normalize_text(text)
    if not normalized:
        return []

    chunks: list[str] = []
    for paragraph in _split_paragraphs(normalized):
        sentences = _split_sentences(paragraph)
        current = ""
        for sentence in sentences:
            if not sentence:
                continue
            if len(sentence) > max_chars:
                for clause in _split_long_sentence(sentence, max_chars):
                    current = _append_or_flush(chunks, current, clause, max_chars, min_chars)
                continue
            current = _append_or_flush(chunks, current, sentence, max_chars, min_chars)
        if current:
            chunks.append(current.strip())
    return _merge_short_chunks(chunks, min_chars=min_chars, max_chars=max_chars)


def select_reference_seed_text(text: str, *, max_chars: int) -> str:
    normalized = _normalize_text(text)
    if not normalized:
        return ""
    sentences = _split_sentences(normalized)
    selected: list[str] = []
    total = 0
    for sentence in sentences:
        addition = len(sentence) + (1 if selected else 0)
        if selected and total + addition > max_chars:
            break
        if not selected and len(sentence) > max_chars:
            return sentence[:max_chars].strip()
        selected.append(sentence)
        total += addition
        if total >= max_chars * 0.7:
            break
    return " ".join(selected).strip() or normalized[:max_chars].strip()


def merge_wavs_with_silence(
    wavs: Iterable[np.ndarray],
    *,
    sample_rate: int,
    silence_ms: int,
) -> np.ndarray:
    wav_list = [np.asarray(wav, dtype=np.float32).reshape(-1) for wav in wavs if np.asarray(wav).size > 0]
    if not wav_list:
        return np.zeros(0, dtype=np.float32)
    if len(wav_list) == 1:
        return wav_list[0]

    silence_samples = max(int(sample_rate * silence_ms / 1000), 0)
    silence = np.zeros(silence_samples, dtype=np.float32)
    merged: list[np.ndarray] = []
    for index, wav in enumerate(wav_list):
        merged.append(wav)
        if index < len(wav_list) - 1 and silence_samples > 0:
            merged.append(silence)
    return np.concatenate(merged, axis=0)


def _normalize_text(text: str) -> str:
    return re.sub(r"\r\n?", "\n", text).strip()


def _split_paragraphs(text: str) -> list[str]:
    paragraphs = [paragraph.strip() for paragraph in re.split(r"\n\s*\n+", text) if paragraph.strip()]
    return paragraphs or [text]


def _split_sentences(text: str) -> list[str]:
    parts = [part.strip() for part in SENTENCE_BOUNDARY_RE.split(text) if part.strip()]
    return parts or [text.strip()]


def _split_long_sentence(sentence: str, max_chars: int) -> list[str]:
    clauses = [part.strip() for part in CLAUSE_BOUNDARY_RE.split(sentence) if part.strip()]
    if len(clauses) <= 1:
        return [sentence.strip()[start : start + max_chars].strip() for start in range(0, len(sentence), max_chars)]

    chunks: list[str] = []
    current = ""
    for clause in clauses:
        candidate = f"{current} {clause}".strip() if current else clause
        if current and len(candidate) > max_chars:
            chunks.append(current.strip())
            current = clause
        else:
            current = candidate
    if current:
        chunks.append(current.strip())
    return chunks


def _append_or_flush(
    chunks: list[str],
    current: str,
    sentence: str,
    max_chars: int,
    min_chars: int,
) -> str:
    candidate = f"{current} {sentence}".strip() if current else sentence
    if current and len(candidate) > max_chars:
        chunks.append(current.strip())
        return sentence if len(sentence) >= min_chars else sentence
    return candidate


def _merge_short_chunks(chunks: list[str], *, min_chars: int, max_chars: int) -> list[str]:
    if not chunks:
        return []
    merged: list[str] = []
    for chunk in chunks:
        if merged and len(chunk) < min_chars and len(merged[-1]) + 1 + len(chunk) <= max_chars:
            merged[-1] = f"{merged[-1]} {chunk}".strip()
        else:
            merged.append(chunk)
    return merged
