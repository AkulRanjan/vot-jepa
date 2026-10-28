"""The one text normalizer every WER/CER computation uses. Bump NORMALIZER_VERSION on any change:
every report records it, and old and new checkpoints are only compared under the same version."""
import unicodedata

NORMALIZER_VERSION = "1"
CER_LANGUAGES = {"hi"}  # scored by characters, not words


def normalize(text: str) -> str:
    text = unicodedata.normalize("NFC", text).casefold()
    kept = (" " if unicodedata.category(ch).startswith(("P", "S")) else ch for ch in text)
    return " ".join("".join(kept).split())


def _edits(ref: list[str], hyp: list[str]) -> int:
    prev = list(range(len(hyp) + 1))
    for i, r in enumerate(ref, 1):
        cur = [i]
        for j, h in enumerate(hyp, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (r != h)))
        prev = cur
    return prev[-1]


def error_rate(refs: list[str], hyps: list[str], language: str) -> float:
    """Corpus WER (CER for CER_LANGUAGES): total edits over total reference units."""
    by_char = language.split("-")[0] in CER_LANGUAGES

    def units(s: str) -> list[str]:
        return list(normalize(s).replace(" ", "")) if by_char else normalize(s).split()

    edits = total = 0
    for ref, hyp in zip(refs, hyps, strict=True):
        r = units(ref)
        edits += _edits(r, units(hyp))
        total += len(r)
    return edits / total if total else 0.0
