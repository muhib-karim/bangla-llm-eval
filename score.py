"""Score every runs/<model>.jsonl against items.jsonl. Pure function of committed files.

Optionally accelerated by the native Rust extension ``bleval_fast`` (``rust/bleval_fast``)
with a 100% parity pure-Python fallback. Set ``BLEVAL_PURE_PYTHON=1`` to force pure Python.
"""

import importlib
import json
import math
import os
import statistics
import sys
import tempfile
import unicodedata
from collections import Counter
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from sacrebleu.metrics.chrf import CHRF

ROOT = Path(__file__).resolve().parent
BN_DIGITS = "০১২৩৪৫৬৭৮৯"
TO_ASCII = str.maketrans(BN_DIGITS, "0123456789")
TO_BN = str.maketrans("0123456789", BN_DIGITS)
LABELS = ("entailment", "contradiction", "neutral")
_ASCII_PUNCTS = frozenset("!\"#$%&'()*+,-./:;<=>?@[\\]^_`{|}~")
_BN_VIRAMA = "\u09cd"
_ZWJ = "\u200d"
_ZWNJ = "\u200c"

try:
    _bleval_fast: Any = importlib.import_module("bleval_fast")
except ImportError:
    _bleval_fast = None

Record = dict[str, Any]


def using_rust() -> bool:
    """Return True when the native ``bleval_fast`` extension is loaded and enabled."""
    return _bleval_fast is not None and os.environ.get("BLEVAL_PURE_PYTHON", "").strip() not in {
        "1",
        "true",
        "TRUE",
        "yes",
    }


def _atomic_write_text(path: Path, content: str) -> None:
    """Write UTF-8 text with LF endings atomically (temp file + fsync + os.replace)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as handle:
            handle.write(content)
            handle.flush()
            os.fsync(handle.fileno())
        tmp_path.replace(path)
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise


def as_text(value: object) -> str:
    """A model output as text: None (no answer) is empty, a non-string is its string form."""
    if value is None:
        return ""
    return value if isinstance(value, str) else str(value)


def _py_canonicalize_bangla(text: str) -> str:
    if text.isascii():
        return text
    nfc = (
        unicodedata.normalize("NFC", text)
        .replace("\u09a1\u09bc", "\u09dc")
        .replace("\u09a2\u09bc", "\u09dd")
        .replace("\u09af\u09bc", "\u09df")
        .replace("\u09c7\u09be", "\u09cb")
        .replace("\u09c7\u09d7", "\u09cc")
    )
    deduped: list[str] = []
    for ch in nfc:
        if ch in (_ZWJ, _ZWNJ) and deduped and deduped[-1] == ch:
            continue
        deduped.append(ch)
    n = len(deduped)
    out: list[str] = []
    for i, ch in enumerate(deduped):
        if ch in (_ZWJ, _ZWNJ):
            if (i > 0 and deduped[i - 1] == _BN_VIRAMA) or (i + 1 < n and deduped[i + 1] == _BN_VIRAMA):
                out.append(ch)
        else:
            out.append(ch)
    return "".join(out)


def canonicalize_bangla(text: str) -> str:
    """Unicode NFC + Bengali nukta recomposition (ড়/ঢ়/য়) + virama-aware ZWJ/ZWNJ normalization."""
    if using_rust():
        res: str = _bleval_fast.canonicalize_bangla(text)
        return res
    return _py_canonicalize_bangla(text)


def canonicalize_bangla_batch(texts: Sequence[str]) -> list[str]:
    """Batch Bangla canonicalization (Rayon-parallel when ``bleval_fast`` is available)."""
    if using_rust():
        res: list[str] = _bleval_fast.canonicalize_bangla_batch(list(texts))
        return res
    return [_py_canonicalize_bangla(t) for t in texts]


def bn_to_ascii(text: str) -> str:
    """Convert Bengali digits (U+09E6..U+09EF) to ASCII (0-9); other scripts are left unchanged."""
    if using_rust():
        res: str = _bleval_fast.bn_to_ascii(text)
        return res
    return text.translate(TO_ASCII)


def bn_to_ascii_batch(texts: Sequence[str]) -> list[str]:
    if using_rust():
        res: list[str] = _bleval_fast.bn_to_ascii_batch(list(texts))
        return res
    return [t.translate(TO_ASCII) for t in texts]


def ascii_to_bn(text: str) -> str:
    """Convert ASCII digits (0-9) to Bengali digits (U+09E6..U+09EF)."""
    if using_rust():
        res: str = _bleval_fast.ascii_to_bn(text)
        return res
    return text.translate(TO_BN)


def ascii_to_bn_batch(texts: Sequence[str]) -> list[str]:
    if using_rust():
        res: list[str] = _bleval_fast.ascii_to_bn_batch(list(texts))
        return res
    return [t.translate(TO_BN) for t in texts]


def _digit_ascii_or_bn(ch: str) -> str | None:
    o = ord(ch)
    if 0x30 <= o <= 0x39:
        return ch
    if 0x09E6 <= o <= 0x09EF:
        return chr(0x30 + (o - 0x09E6))
    return None


def _py_extract_numerals(text: str) -> list[str]:
    out: list[str] = []
    n = len(text)
    i = 0
    while i < n:
        neg = text[i] == "-" and i + 1 < n and _digit_ascii_or_bn(text[i + 1]) is not None
        if neg:
            i += 1
        elif _digit_ascii_or_bn(text[i]) is None:
            i += 1
            continue
        buf: list[str] = ["-"] if neg else []
        has_dot = False
        while i < n:
            d = _digit_ascii_or_bn(text[i])
            if d is not None:
                buf.append(d)
                i += 1
            elif text[i] == "," and not has_dot and i + 1 < n and _digit_ascii_or_bn(text[i + 1]) is not None:
                i += 1
            elif text[i] == "." and not has_dot and i + 1 < n and _digit_ascii_or_bn(text[i + 1]) is not None:
                has_dot = True
                buf.append(".")
                i += 1
            else:
                break
        out.append("".join(buf))
    return out


def extract_numerals(text: str) -> list[str]:
    """Extract Bengali/ASCII numeric tokens normalized to ASCII digits without commas."""
    if using_rust():
        res: list[str] = _bleval_fast.extract_numerals(text)
        return res
    return _py_extract_numerals(text)


def extract_numerals_batch(texts: Sequence[str]) -> list[list[str]]:
    if using_rust():
        res: list[list[str]] = _bleval_fast.extract_numerals_batch(list(texts))
        return res
    return [_py_extract_numerals(t) for t in texts]


def nli_label(text: object) -> str | None:
    """The first label word mentioned in the reply (the documented rule), or None."""
    t = as_text(text).strip().lower()
    hits = [(t.find(label), label) for label in LABELS if label in t]
    return min(hits)[1] if hits else None


def clean_num(text: object) -> str:
    """Trim spaces, commas and a trailing period. Frozen for v1.0.0: ASCII punctuation only."""
    return as_text(text).strip().strip(".").replace(",", "").replace(" ", "")


def bengali_share(text: object) -> float:
    s = as_text(text)
    if using_rust():
        val: float = _bleval_fast.bengali_script_share(s)
        return val
    letters = [c for c in s if c.isalpha()]
    # Share of alphabetic characters in the Bengali Unicode block (U+0980 to U+09FF).
    return sum(0x0980 <= ord(c) <= 0x09FF for c in letters) / len(letters) if letters else 0.0


def bengali_script_share_batch(texts: Sequence[str]) -> list[float]:
    if using_rust():
        vals: list[float] = _bleval_fast.bengali_script_share_batch(list(texts))
        return vals
    return [bengali_share(t) for t in texts]


def chrf_corpus_score(
    hyps: Sequence[str],
    refs: Sequence[str],
    *,
    char_order: int = 6,
    word_order: int = 2,
    beta: float = 2.0,
    lowercase: bool = False,
    whitespace: bool = False,
    eps_smoothing: bool = False,
) -> float:
    """Corpus chrF / chrF++ with exact ``sacrebleu==2.6.0`` parity."""
    if len(hyps) != len(refs):
        raise ValueError("hyps and refs must have equal length")
    if not hyps:
        return 0.0
    if using_rust():
        val: float = _bleval_fast.chrf_corpus_score(
            list(hyps),
            list(refs),
            char_order,
            word_order,
            beta,
            lowercase,
            whitespace,
            eps_smoothing,
        )
        return val
    chrf = CHRF(
        char_order=char_order,
        word_order=word_order,
        beta=int(beta) if beta.is_integer() else beta,  # type: ignore[arg-type]
        lowercase=lowercase,
        whitespace=whitespace,
        eps_smoothing=eps_smoothing,
    )
    return float(chrf.corpus_score(list(hyps), [list(refs)]).score)


def _chrf_tokenize_words_py(sent: str) -> list[str]:
    tokens: list[str] = []
    for w in sent.split():
        if len(w) == 1:
            tokens.append(w)
        elif w[-1] in _ASCII_PUNCTS:
            tokens.extend((w[:-1], w[-1]))
        elif w[0] in _ASCII_PUNCTS:
            tokens.extend((w[0], w[1:]))
        else:
            tokens.append(w)
    return tokens


def bleu_corpus_score(
    hyps: Sequence[str],
    refs: Sequence[str],
    *,
    max_order: int = 4,
    smooth: bool = False,
) -> float:
    """Corpus BLEU-N score in [0.0, 100.0] with Rayon-accelerated Rust backend."""
    if len(hyps) != len(refs):
        raise ValueError("hyps and refs must have equal length")
    if max_order < 1:
        raise ValueError("max_order must be >= 1")
    if not hyps:
        return 0.0
    if using_rust():
        val: float = _bleval_fast.bleu_corpus_score(list(hyps), list(refs), max_order, smooth)
        return val
    matches = [0] * max_order
    totals = [0] * max_order
    hyp_len = 0
    ref_len = 0
    for h, r in zip(hyps, refs, strict=True):
        h_toks = _chrf_tokenize_words_py(h)
        r_toks = _chrf_tokenize_words_py(r)
        hyp_len += len(h_toks)
        ref_len += len(r_toks)
        for n in range(1, max_order + 1):
            if len(h_toks) < n:
                continue
            totals[n - 1] += len(h_toks) - n + 1
            if len(r_toks) < n:
                continue
            ref_counts = Counter(tuple(r_toks[i : i + n]) for i in range(len(r_toks) - n + 1))
            hyp_counts = Counter(tuple(h_toks[i : i + n]) for i in range(len(h_toks) - n + 1))
            matches[n - 1] += sum(min(c, ref_counts[ng]) for ng, c in hyp_counts.items() if ng in ref_counts)
    if hyp_len == 0:
        return 0.0
    log_sum = 0.0
    for n in range(1, max_order + 1):
        m, t = matches[n - 1], totals[n - 1]
        if smooth and n >= 2:
            prec = (m + 1) / (t + 1)
        elif m == 0 or t == 0:
            return 0.0
        else:
            prec = m / t
        log_sum += math.log(prec)
    bp = 1.0 if hyp_len >= ref_len else math.exp(1.0 - ref_len / hyp_len)
    return 100.0 * bp * math.exp(log_sum / max_order)


def exact_match_batch(
    hyps: Sequence[str],
    refs: Sequence[str],
    *,
    canonicalize: bool = False,
    digit_normalise: bool = False,
) -> tuple[int, float]:
    """Batch exact-match count and accuracy with optional Bangla canonicalization."""
    if len(hyps) != len(refs):
        raise ValueError("hyps and refs must have equal length")
    if not hyps:
        return 0, 0.0
    if using_rust():
        cnt, acc = _bleval_fast.exact_match_batch(list(hyps), list(refs), canonicalize, digit_normalise)
        return int(cnt), float(acc)
    matched = 0
    for h, r in zip(hyps, refs, strict=True):
        hs, rs = h.strip(), r.strip()
        if canonicalize:
            hs = _py_canonicalize_bangla(hs)
            rs = _py_canonicalize_bangla(rs)
        if digit_normalise:
            hs = hs.translate(TO_ASCII)
            rs = rs.translate(TO_ASCII)
        matched += hs == rs
    return matched, matched / len(hyps)


def _splitmix64_next(state: int) -> tuple[int, int]:
    state = (state + 0x9E3779B97F4A7C15) & 0xFFFFFFFFFFFFFFFF
    z = state
    z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & 0xFFFFFFFFFFFFFFFF
    z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & 0xFFFFFFFFFFFFFFFF
    return state, (z ^ (z >> 31)) & 0xFFFFFFFFFFFFFFFF


def _percentile_sorted(vals: list[float], p: float) -> float:
    n = len(vals)
    if n == 1:
        return vals[0]
    idx = p * (n - 1)
    lo = math.floor(idx)
    hi = min(lo + 1, n - 1)
    frac = idx - lo
    return vals[lo] + frac * (vals[hi] - vals[lo])


def stratified_bootstrap_ci(
    strata: Sequence[Sequence[float]],
    *,
    n_resamples: int = 2000,
    confidence: float = 0.95,
    seed: int = 20261017,
) -> tuple[float, float, float]:
    """Deterministic stratified bootstrap percentile CI returning ``(point, low, high)``."""
    if n_resamples < 1:
        raise ValueError("n_resamples must be >= 1")
    if not (0.0 < confidence < 1.0):
        raise ValueError("confidence must lie strictly in (0.0, 1.0)")
    non_empty = [list(map(float, s)) for s in strata if len(s) > 0]
    total_n = sum(len(s) for s in non_empty)
    if total_n == 0:
        raise ValueError("strata must contain at least one observation")
    if using_rust():
        pt, lo, hi = _bleval_fast.stratified_bootstrap_ci(non_empty, n_resamples, confidence, seed)
        return float(pt), float(lo), float(hi)
    inv_total = 1.0 / total_n
    point = sum(sum(s) for s in non_empty) * inv_total
    means: list[float] = []
    for b in range(n_resamples):
        rng = (seed + b * 0x9E3779B97F4A7C15) & 0xFFFFFFFFFFFFFFFF
        total = 0.0
        for s in non_empty:
            m = len(s)
            for _ in range(m):
                rng, rval = _splitmix64_next(rng)
                total += s[rval % m]
        means.append(total * inv_total)
    means.sort()
    alpha = 0.5 * (1.0 - confidence)
    return point, _percentile_sorted(means, alpha), _percentile_sorted(means, 1.0 - alpha)


def last_rows(items: list[Record], rows: list[Record]) -> dict[str, Record]:
    """The last row per item id.

    A resumed run appends a new row for an item that failed earlier, so only the latest row counts.
    Rows without an id, or for ids outside the item set, are ignored.
    """
    ids = {i["id"] for i in items}
    by: dict[str, Record] = {}
    for r in rows:
        rid = r.get("id")
        if isinstance(rid, str) and rid in ids:
            by[rid] = r
    return by


def usage_tokens(row: Record, *aliases: str) -> int:
    """Token count under the first alias the provider reported (OpenAI and Anthropic name them differently)."""
    usage = row.get("usage") or {}
    for key in aliases:
        if usage.get(key):
            return int(usage[key])
    return 0


def score_model(items: list[Record], rows: list[Record]) -> dict[str, Any]:
    """Scores for one model. A task with no items scores None rather than failing."""
    by = last_rows(items, rows)
    final = list(by.values())

    # Single-pass grouping by task + answered count (replaces 5 passes over items).
    grouped: dict[str, list[tuple[Record, str]]] = {
        "translate_bn_en": [],
        "translate_en_bn": [],
        "nli": [],
        "bangla_numerals": [],
    }
    n_answered = 0
    for item in items:
        row = by.get(item["id"])
        text = as_text(row.get("output") if row is not None else None)
        if text.strip():
            n_answered += 1
        bucket = grouped.get(item["task"])
        if bucket is not None:
            bucket.append((item, text))

    out: dict[str, Any] = {"n_items": len(items), "n_answered": n_answered}
    for task in ("translate_bn_en", "translate_en_bn"):
        pairs = grouped[task]
        if pairs:
            hyp = [text.strip() for _, text in pairs]
            refs = [item["reference"] for item, _ in pairs]
            out[task + "_chrfpp"] = round(chrf_corpus_score(hyp, refs, char_order=6, word_order=2), 2)
            if task == "translate_en_bn":
                out["en_bn_bengali_script_share"] = round(statistics.mean(bengali_script_share_batch(hyp)), 4)
        else:
            out[task + "_chrfpp"] = None
            if task == "translate_en_bn":
                out["en_bn_bengali_script_share"] = None

    nli_pairs = grouped["nli"]
    preds = [nli_label(text) for _, text in nli_pairs]
    correct = sum(p == item["reference"] for p, (item, _) in zip(preds, nli_pairs, strict=True))
    out["nli_accuracy"] = round(correct / len(nli_pairs), 4) if nli_pairs else None
    out["nli_unparsed"] = sum(p is None for p in preds)

    num_pairs = grouped["bangla_numerals"]
    if num_pairs:
        if using_rust():
            strict, lenient = _bleval_fast.score_numerals_batch(
                [text for _, text in num_pairs],
                [item["reference"] for item, _ in num_pairs],
            )
        else:
            strict = lenient = 0
            for item, text in num_pairs:
                o = clean_num(text)
                ref = item["reference"]
                strict += o == ref
                lenient += o.translate(TO_ASCII) == ref.translate(TO_ASCII)
        out["numerals_exact_strict"] = round(strict / len(num_pairs), 4)
        out["numerals_exact_digit_normalised"] = round(lenient / len(num_pairs), 4)
    else:
        out["numerals_exact_strict"] = None
        out["numerals_exact_digit_normalised"] = None

    lat = [r["latency_s"] for r in final if r.get("latency_s") is not None]
    out["latency_median_s"] = round(statistics.median(lat), 2) if lat else None
    out["input_tokens"] = sum(usage_tokens(r, "prompt_tokens", "input_tokens") for r in final)
    out["output_tokens"] = sum(usage_tokens(r, "completion_tokens", "output_tokens") for r in final)
    out["errors"] = sum(1 for r in final if r.get("error"))
    return out


def read_jsonl(path: Path) -> list[Record]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def main(run_dir: str | Path | None = None, out_dir: str | Path | None = None) -> dict[str, dict[str, Any]]:
    """Score runs/*.jsonl into results/summary.json. Defaults are next to this file, whatever the CWD."""
    runs = Path(run_dir) if run_dir is not None else ROOT / "runs"
    out = Path(out_dir) if out_dir is not None else ROOT / "results"
    items = read_jsonl(ROOT / "items.jsonl")
    res = {f.stem: score_model(items, read_jsonl(f)) for f in sorted(runs.glob("*.jsonl"))}
    text = json.dumps(res, indent=2, ensure_ascii=False) + "\n"
    _atomic_write_text(out / "summary.json", text)
    print(json.dumps(res, indent=1))
    return res


if __name__ == "__main__":
    main(*sys.argv[1:])
