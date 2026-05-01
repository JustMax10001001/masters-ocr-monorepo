"""Monotonic DP alignment of OCR texts to a gold transcript."""

from __future__ import annotations

import bisect
import re
from dataclasses import dataclass
from itertools import permutations

from rapidfuzz import fuzz
from rapidfuzz.process import cdist as fuzz_cdist
from multiprocessing import Pool

WORD_BOUNDARY_PATTERN = re.compile(r"\s+")
WHITESPACE_NORM_PATTERN = re.compile(r"\s+")

@dataclass
class AlignmentResult:
    folder_name: str
    page_index_fixed: int | None  # position in aligned sequence within folder (None if skipped)
    original_page_index: int      # original dataset order-column value
    gold_start: int
    gold_end: int
    gold_text: str
    ocr_text: str
    similarity_score: float
    confidence: str


def _word_boundaries(text: str) -> list[int]:
    positions = {0, len(text)}
    for m in WORD_BOUNDARY_PATTERN.finditer(text):
        positions.add(m.start())
        positions.add(m.end())
    return sorted(positions)


def _normalize_ws(text: str) -> str:
    return text.replace("\n", " ").strip()


def _confidence(score: float) -> str:
    if score >= 0.7:
        return "high"
    if score >= 0.5:
        return "medium"
    return "low"


def dp_align(
    ocr_texts: list[str],
    gold_text: str,
    slack: float = 0.15,
) -> list[AlignmentResult]:
    N = len(ocr_texts)
    L = len(gold_text)

    if N == 0:
        return []

    W = _word_boundaries(gold_text)
    M = len(W)

    ocr_norm = [_normalize_ws(t) for t in ocr_texts]

    seg_cache: dict[tuple[int, int], str] = {}

    def seg(k: int, j: int) -> str:
        if (k, j) not in seg_cache:
            seg_cache[(k, j)] = _normalize_ws(gold_text[W[k]:W[j]])
        return seg_cache[(k, j)]

    def score(ocr: str, k: int, j: int) -> float:
        return fuzz.ratio(ocr, seg(k, j)) / 100.0

    if N == 1:
        s = score(ocr_norm[0], 0, M - 1)
        return [AlignmentResult("", 0, -1, 0, L, gold_text, ocr_texts[0], round(s, 4), _confidence(s))]

    NEG_INF = float("-inf")
    lo = [0] * (N + 1)
    hi = [M - 1] * (N + 1)

    for i in range(1, N):
        exp = i * L / N
        window = slack * L / N
        lo[i] = max(0, min(bisect.bisect_left(W, exp - window), M - 1))
        hi[i] = max(lo[i], min(bisect.bisect_right(W, exp + window) - 1, M - 1))

    lo[0] = hi[0] = 0
    lo[N] = hi[N] = M - 1

    prev = [NEG_INF] * M
    prev[0] = 0.0
    parent = [[None] * M for _ in range(N + 1)]

    for i in range(N):
        curr = [NEG_INF] * M
        j_lo, j_hi = lo[i + 1], hi[i + 1]

        kj_pairs: list[tuple[int, int]] = []
        for j in range(j_lo, j_hi + 1):
            k_lo = 0 if i == 0 else lo[i]
            k_hi = 0 if i == 0 else (min(j - 1, hi[i]) if j > 0 else lo[i])
            for k in range(k_lo, k_hi + 1):
                if prev[k] != NEG_INF:
                    kj_pairs.append((k, j))

        if not kj_pairs:
            prev = curr
            continue

        segs = [seg(k, j) for k, j in kj_pairs]
        raw = fuzz_cdist([ocr_norm[i]], segs, scorer=fuzz.ratio)[0]

        for p, (k, j) in enumerate(kj_pairs):
            total = prev[k] + raw[p] / 100.0
            if total > curr[j]:
                curr[j] = total
                parent[i + 1][j] = k
        prev = curr

    boundaries_w = [0] * (N + 1)
    boundaries_w[N] = M - 1
    for i in range(N, 0, -1):
        boundaries_w[i - 1] = parent[i][boundaries_w[i]]

    results = []
    exp_len = L / N
    for i in range(N):
        start = W[boundaries_w[i]]
        end = W[boundaries_w[i + 1]]
        gold_seg = gold_text[start:end]
        s = score(ocr_norm[i], boundaries_w[i], boundaries_w[i + 1])

        if end - start > 3 * exp_len and N > 1:
            print(f"[warn] Page {i}: gold segment {end - start} chars, expected ~{exp_len:.0f}")

        results.append(AlignmentResult(
            folder_name="",
            page_index_fixed=i,
            original_page_index=-1,
            gold_start=start,
            gold_end=end,
            gold_text=gold_seg,
            ocr_text=ocr_texts[i],
            similarity_score=round(s, 4),
            confidence=_confidence(s),
        ))

    return results


def dp_align_best_order(
    ocr_texts: list[str],
    gold_text: str,
    slack: float = 0.15,
    max_pages_to_reorder: int = 8,
) -> tuple[list[int], list[AlignmentResult]]:
    n = len(ocr_texts)
    if n <= 1 or n > max_pages_to_reorder:
        return list(range(n)), dp_align(ocr_texts, gold_text, slack=slack)

    best_order = list(range(n))
    best_results = dp_align(ocr_texts, gold_text, slack=slack)
    best_score = sum(r.similarity_score for r in best_results)

    for perm in permutations(range(n)):
        if list(perm) == best_order:
            continue
        results = dp_align([ocr_texts[i] for i in perm], gold_text, slack=slack)
        s = sum(r.similarity_score for r in results)
        if s > best_score:
            best_score = s
            best_order = list(perm)
            best_results = results

    return best_order, best_results
