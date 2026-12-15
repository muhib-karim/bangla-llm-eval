"""Reproducible BEFORE (Python) vs AFTER (Rust ``bleval_fast``) benchmark suite.

Measures realistic large Bangla LLM evaluation workloads across all five accelerated ops:
1. Unicode NFC + Bengali nukta + ZWJ/ZWNJ canonicalization (10,000 Bangla sentences)
2. Bengali-to-ASCII numeral conversion & extraction (25,000 Bangla strings)
3. Corpus chrF++ (word_order=2) scoring vs ``sacrebleu==2.6.0`` (2,000 Bangla-English pairs)
4. Corpus BLEU-4 scoring (2,000 sentence pairs)
5. Exact-match + canonicalization + Bengali script share (20,000 Bangla outputs)
6. Stratified bootstrap 95% CI (4 task strata x 1,000 items x 5,000 resamples)
"""

from __future__ import annotations

import json
import math
import os
import statistics
import sys
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import score  # noqa: E402


def _build_workloads() -> dict[str, Any]:
    items = score.read_jsonl(ROOT / "items.jsonl")
    bn_en_refs = [i["reference"] for i in items if i["task"] == "translate_bn_en"]
    bn_en_srcs = [i["source"] for i in items if i["task"] == "translate_bn_en"]
    en_bn_refs = [i["reference"] for i in items if i["task"] == "translate_en_bn"]

    # 10,000 realistic Bangla sentences with decomposed nuktas, split vowels, and joiner noise
    canon_inputs = [
        f"{en_bn_refs[i % len(en_bn_refs)]} \u09a1\u09bc\u09c7\u09be \u200dর\u200d\u09cdয\u200c {i}"
        for i in range(10_000)
    ]

    # 25,000 Bangla numeral conversion & extraction strings
    num_inputs = [
        f"মোট ফলাফল ২,৬১৩.{(i % 90) + 10} এবং -{score.ascii_to_bn(str(1000 + i))} টাকা ({i})" for i in range(25_000)
    ]

    # 2,000 translation pairs for chrF++ and BLEU-4
    chrf_hyps = [
        (bn_en_refs[i % len(bn_en_refs)] if i % 3 != 0 else bn_en_refs[(i + 1) % len(bn_en_refs)]) for i in range(2_000)
    ]
    chrf_refs = [bn_en_refs[i % len(bn_en_refs)] for i in range(2_000)]

    # 20,000 outputs for exact match + Bengali script share
    em_hyps = [bn_en_srcs[i % len(bn_en_srcs)] for i in range(20_000)]
    em_refs = [
        (bn_en_srcs[i % len(bn_en_srcs)] if i % 2 == 0 else en_bn_refs[i % len(en_bn_refs)]) for i in range(20_000)
    ]

    # Stratified bootstrap: 4 task strata totaling 1,000 items, 5,000 resamples
    strata = [
        [(i % 100) / 100.0 for i in range(250)],
        [((i * 7) % 100) / 100.0 for i in range(250)],
        [1.0 if i % 4 != 0 else 0.0 for i in range(300)],
        [1.0 if i % 5 != 0 else 0.0 for i in range(200)],
    ]

    return {
        "canon_inputs": canon_inputs,
        "num_inputs": num_inputs,
        "chrf_hyps": chrf_hyps,
        "chrf_refs": chrf_refs,
        "em_hyps": em_hyps,
        "em_refs": em_refs,
        "strata": strata,
    }


def _median_ms(fn: Callable[[], Any], repeats: int = 5) -> float:
    fn()
    samples: list[float] = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        fn()
        samples.append((time.perf_counter() - t0) * 1000.0)
    return statistics.median(samples)


def main() -> None:
    if not score.using_rust():
        raise SystemExit("bleval_fast Rust extension is not installed or disabled.")

    w = _build_workloads()
    results: list[dict[str, Any]] = []

    def measure(
        name: str,
        fn: Callable[[], Any],
        *,
        repeats: int = 5,
        approx: bool = False,
    ) -> None:
        os.environ["BLEVAL_PURE_PYTHON"] = "1"
        py_res = fn()
        py_ms = _median_ms(fn, repeats=repeats)
        os.environ.pop("BLEVAL_PURE_PYTHON", None)
        ru_res = fn()
        ru_ms = _median_ms(fn, repeats=repeats)
        if approx:
            if isinstance(py_res, tuple | list):
                assert all(
                    math.isclose(a, b, rel_tol=1e-11, abs_tol=1e-11) for a, b in zip(py_res, ru_res, strict=True)
                )
            else:
                assert math.isclose(py_res, ru_res, rel_tol=1e-11, abs_tol=1e-11), f"{py_res} != {ru_res}"
        else:
            assert py_res == ru_res, f"Parity mismatch in {name}!"
        speedup = py_ms / ru_ms if ru_ms > 0 else float("inf")
        results.append(
            {
                "workload": name,
                "before_ms": round(py_ms, 2),
                "after_ms": round(ru_ms, 2),
                "speedup": round(speedup, 2),
            }
        )

    measure(
        "Bangla NFC/nukta/ZWJ canonicalize (10,000 sentences)",
        lambda: score.canonicalize_bangla_batch(w["canon_inputs"]),
    )
    measure(
        "Bengali numeral extract + ASCII normalize (25,000 texts)",
        lambda: score.extract_numerals_batch(w["num_inputs"]),
    )
    measure(
        "Corpus chrF++ (word_order=2, 2,000 pairs vs sacrebleu)",
        lambda: score.chrf_corpus_score(w["chrf_hyps"], w["chrf_refs"], char_order=6, word_order=2),
        approx=True,
    )
    measure(
        "Corpus BLEU-4 (2,000 sentence pairs)",
        lambda: score.bleu_corpus_score(w["chrf_hyps"], w["chrf_refs"], max_order=4, smooth=True),
        approx=True,
    )
    measure(
        "Bengali script share (20,000 Bangla outputs)",
        lambda: score.bengali_script_share_batch(w["em_hyps"]),
        approx=True,
    )
    measure(
        "Canonical exact-match batch (20,000 Bangla pairs)",
        lambda: score.exact_match_batch(w["em_hyps"], w["em_refs"], canonicalize=True, digit_normalise=True),
    )
    measure(
        "Stratified bootstrap 95% CI (1,000 items x 5,000)",
        lambda: score.stratified_bootstrap_ci(w["strata"], n_resamples=5_000, confidence=0.95, seed=20261017),
        repeats=3,
        approx=True,
    )

    print(f"{'Workload':<58} | {'Before (ms)':>11} | {'After (ms)':>10} | {'Speedup':>8}")
    print("-" * 97)
    for r in results:
        print(f"{r['workload']:<58} | {r['before_ms']:>11.2f} | {r['after_ms']:>10.2f} | {r['speedup']:>7.1f}x")
    print("\nBENCH_JSON=" + json.dumps(results))


if __name__ == "__main__":
    main()
