"""Parity and corner-case tests for the ``bleval_fast`` Rust accelerator and Ponytail hardening."""

import json
import math
from pathlib import Path

import pytest

import score

ROOT = Path(__file__).resolve().parents[1]


def test_canonicalize_bangla_parity_and_joiners(monkeypatch: pytest.MonkeyPatch) -> None:
    samples = [
        "plain ASCII 123",
        "\u09a1\u09bc \u09a2\u09bc \u09af\u09bc",  # decomposed ড়, ঢ়, য়
        "\u09dc \u09dd \u09df",  # already precomposed
        "\u0995\u09c7\u09be \u0995\u09c7\u09d7",  # split ো, ৌ
        "\u200dর\u200d\u200d\u09cdয\u200c ক\u09cd\u200c\u200cষ\u200d",  # stray + valid joiners
        "বাংলাদেশ\u200c\u200d ২০২৬",  # stray joiners between letters
    ]
    monkeypatch.setenv("BLEVAL_PURE_PYTHON", "1")
    py_single = [score.canonicalize_bangla(s) for s in samples]
    py_batch = score.canonicalize_bangla_batch(samples)
    monkeypatch.delenv("BLEVAL_PURE_PYTHON", raising=False)
    ru_single = [score.canonicalize_bangla(s) for s in samples]
    ru_batch = score.canonicalize_bangla_batch(samples)

    assert py_single == py_batch == ru_single == ru_batch
    assert ru_single[1] == "\u09dc \u09dd \u09df"
    assert ru_single[3] == "\u0995\u09cb \u0995\u09cc"
    assert ru_single[4] == "র\u200d\u09cdয ক\u09cd\u200cষ"
    assert ru_single[5] == "বাংলাদেশ ২০২৬"


def test_numerals_convert_and_extract_parity(monkeypatch: pytest.MonkeyPatch) -> None:
    samples = [
        "মোট দাম ২,৬১৩.৫০ টাকা এবং -৪৫ বা 100।",
        "১৫" + chr(0x0968) + chr(0x0966),  # Bengali 15 + Devanagari 20
        "কোনো সংখ্যা নেই",
        "0123456789 এবং ০১২৩৪৫৬৭৮৯",
        "-0.25, -১,২৩৪,৫৬৭.৮৯",
    ]
    monkeypatch.setenv("BLEVAL_PURE_PYTHON", "1")
    py_to_ascii = score.bn_to_ascii_batch(samples)
    py_to_bn = score.ascii_to_bn_batch(samples)
    py_ext = score.extract_numerals_batch(samples)

    monkeypatch.delenv("BLEVAL_PURE_PYTHON", raising=False)
    ru_to_ascii = score.bn_to_ascii_batch(samples)
    ru_to_bn = score.ascii_to_bn_batch(samples)
    ru_ext = score.extract_numerals_batch(samples)

    assert ru_to_ascii == py_to_ascii
    assert ru_to_bn == py_to_bn
    assert ru_ext == py_ext
    assert ru_ext[0] == ["2613.50", "-45", "100"]
    # Devanagari digits are NOT converted or extracted as Bengali numerals
    assert ru_to_ascii[1] == "15" + chr(0x0968) + chr(0x0966)
    assert ru_ext[1] == ["15"]


def test_chrf_and_chrfpp_exact_parity_on_all_committed_runs(monkeypatch: pytest.MonkeyPatch) -> None:
    items = score.read_jsonl(ROOT / "items.jsonl")
    for run_file in sorted((ROOT / "runs").glob("*.jsonl")):
        rows = score.read_jsonl(run_file)
        monkeypatch.setenv("BLEVAL_PURE_PYTHON", "1")
        py_scores = score.score_model(items, rows)
        monkeypatch.delenv("BLEVAL_PURE_PYTHON", raising=False)
        ru_scores = score.score_model(items, rows)
        assert ru_scores == py_scores, f"Mismatch on {run_file.name}: {ru_scores} != {py_scores}"


def test_chrf_bleu_exact_match_and_script_share_parity(monkeypatch: pytest.MonkeyPatch) -> None:
    hyps = [
        "The quick brown fox jumps over the lazy dog.",
        "বিড়ালটি মাদুরের ওপর শান্তভাবে বসে আছে।",
        "(hello), world!",
        "",
        "short",
    ]
    refs = [
        "The quick brown fox jumped over a lazy dog.",
        "বিড়ালটি মাদুরের উপর বসে আছে।",
        "(hello) world!",
        "nonempty reference",
        "short",
    ]
    monkeypatch.setenv("BLEVAL_PURE_PYTHON", "1")
    py_chrf = score.chrf_corpus_score(hyps, refs, char_order=6, word_order=0)
    py_chrfpp = score.chrf_corpus_score(hyps, refs, char_order=6, word_order=2)
    py_chrf_eps = score.chrf_corpus_score(hyps, refs, char_order=6, word_order=2, eps_smoothing=True)
    py_chrf_lc = score.chrf_corpus_score(hyps, refs, char_order=6, word_order=2, lowercase=True, whitespace=True)
    py_bleu = score.bleu_corpus_score(hyps, refs, max_order=4, smooth=True)
    py_bleu_raw = score.bleu_corpus_score(hyps[:2], refs[:2], max_order=4, smooth=False)
    py_em = score.exact_match_batch(
        ["\u09a1\u09bc ১২৩", "abc"],
        ["\u09dc 123", "xyz"],
        canonicalize=True,
        digit_normalise=True,
    )
    py_share = score.bengali_script_share_batch(hyps)

    monkeypatch.delenv("BLEVAL_PURE_PYTHON", raising=False)
    ru_chrf = score.chrf_corpus_score(hyps, refs, char_order=6, word_order=0)
    ru_chrfpp = score.chrf_corpus_score(hyps, refs, char_order=6, word_order=2)
    ru_chrf_eps = score.chrf_corpus_score(hyps, refs, char_order=6, word_order=2, eps_smoothing=True)
    ru_chrf_lc = score.chrf_corpus_score(hyps, refs, char_order=6, word_order=2, lowercase=True, whitespace=True)
    ru_bleu = score.bleu_corpus_score(hyps, refs, max_order=4, smooth=True)
    ru_bleu_raw = score.bleu_corpus_score(hyps[:2], refs[:2], max_order=4, smooth=False)
    ru_em = score.exact_match_batch(
        ["\u09a1\u09bc ১২৩", "abc"],
        ["\u09dc 123", "xyz"],
        canonicalize=True,
        digit_normalise=True,
    )
    ru_share = score.bengali_script_share_batch(hyps)

    assert math.isclose(ru_chrf, py_chrf, rel_tol=1e-12, abs_tol=1e-12)
    assert math.isclose(ru_chrfpp, py_chrfpp, rel_tol=1e-12, abs_tol=1e-12)
    assert math.isclose(ru_chrf_eps, py_chrf_eps, rel_tol=1e-12, abs_tol=1e-12)
    assert math.isclose(ru_chrf_lc, py_chrf_lc, rel_tol=1e-12, abs_tol=1e-12)
    assert math.isclose(ru_bleu, py_bleu, rel_tol=1e-12, abs_tol=1e-12)
    assert math.isclose(ru_bleu_raw, py_bleu_raw, rel_tol=1e-12, abs_tol=1e-12)
    assert ru_em == py_em == (1, 0.5)
    assert all(math.isclose(a, b, rel_tol=1e-12, abs_tol=1e-12) for a, b in zip(ru_share, py_share, strict=True))


def test_stratified_bootstrap_ci_bit_for_bit_parity(monkeypatch: pytest.MonkeyPatch) -> None:
    strata = [
        [1.0, 0.8, 0.9, 0.7, 0.6, 1.0, 0.5, 0.85],
        [0.4, 0.5, 0.6, 0.45, 0.55, 0.5],
        [1.0, 1.0, 0.0, 1.0, 1.0, 0.0, 1.0, 1.0, 1.0, 0.0],
    ]
    monkeypatch.setenv("BLEVAL_PURE_PYTHON", "1")
    py_ci = score.stratified_bootstrap_ci(strata, n_resamples=1000, confidence=0.95, seed=20261017)
    monkeypatch.delenv("BLEVAL_PURE_PYTHON", raising=False)
    ru_ci = score.stratified_bootstrap_ci(strata, n_resamples=1000, confidence=0.95, seed=20261017)
    assert all(math.isclose(a, b, rel_tol=1e-12, abs_tol=1e-12) for a, b in zip(ru_ci, py_ci, strict=True))
    assert ru_ci[1] <= ru_ci[0] <= ru_ci[2]


def test_atomic_write_leaves_no_temp_files(tmp_path: Path) -> None:
    target = tmp_path / "nested" / "out.json"
    score._atomic_write_text(target, json.dumps({"ok": True}) + "\n")
    assert target.read_text(encoding="utf-8") == '{"ok": true}\n'
    assert [p.name for p in target.parent.iterdir()] == ["out.json"]
