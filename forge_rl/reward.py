"""Translation reward: sentence chrF++ with a few anti-hacking penalties."""

from __future__ import annotations

from sacrebleu.metrics import CHRF

_CHRF = CHRF(word_order=2)

_BAD_PREFIXES = (
    "translation:",
    "translation：",
    "翻译:",
    "翻译：",
    "sure,",
    "of course",
    "好的，",
    "以下是",
)


def sentence_chrf(hyp: str, ref: str) -> float:
    if not hyp.strip():
        return 0.0
    return _CHRF.sentence_score(hyp, [ref]).score / 100.0


def translation_reward(hyp: str, ref: str, src: str) -> float:
    hyp = hyp.strip()
    if not hyp:
        return 0.0
    if hyp == src.strip():
        return 0.0
    score = sentence_chrf(hyp, ref)
    ratio = len(hyp) / max(1, len(ref))
    if ratio < 0.3 or ratio > 3.0:
        score -= 0.1
    low = hyp.lower()
    if any(low.startswith(p) for p in _BAD_PREFIXES):
        score -= 0.05
    if hyp.count("\n") > 2:
        score -= 0.05
    return max(0.0, min(1.0, score))


def corpus_chrf(hyps, refs) -> float:
    return _CHRF.corpus_score(list(hyps), [[r] for r in refs]).score / 100.0
