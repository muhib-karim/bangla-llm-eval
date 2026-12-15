//! High-throughput native accelerator for `bangla-llm-eval`.
//!
//! Provides Rayon-parallel:
//! - Unicode NFC + Bengali nukta recomposition + virama-aware ZWJ/ZWNJ canonicalization
//! - Bengali (`০-৯`) <-> ASCII (`0-9`) numeral conversion, extraction, and Bengali script share
//! - Exact `sacrebleu==2.6.0` parity `chrF` / `chrF++` corpus scorer, corpus `BLEU`, and batch exact match
//! - Deterministic SplitMix64 stratified bootstrap confidence intervals

use rayon::prelude::*;
use std::collections::HashMap;
use std::hash::{BuildHasher, Hasher};
use unicode_general_category::{get_general_category, GeneralCategory};
use unicode_normalization::UnicodeNormalization;

const BN_ZERO: u32 = 0x09E6; // '০'
const BN_NINE: u32 = 0x09EF; // '৯'
const BN_VIRAMA: char = '\u{09CD}';
const BN_NUKTA: char = '\u{09BC}';
const ZWJ: char = '\u{200D}';
const ZWNJ: char = '\u{200C}';

/// Fast non-cryptographic FNV-1a hasher for short n-gram keys (zero external dep).
#[derive(Default)]
struct FastHasher(u64);

impl Hasher for FastHasher {
    #[inline]
    fn finish(&self) -> u64 {
        self.0
    }

    #[inline]
    fn write(&mut self, bytes: &[u8]) {
        let mut h = if self.0 == 0 {
            0xcbf2_9ce4_8422_2325_u64
        } else {
            self.0
        };
        for &b in bytes {
            h ^= u64::from(b);
            h = h.wrapping_mul(0x0000_0100_0000_01b3);
        }
        self.0 = h;
    }
}

#[derive(Default, Clone)]
struct FastBuildHasher;

impl BuildHasher for FastBuildHasher {
    type Hasher = FastHasher;

    #[inline]
    fn build_hasher(&self) -> Self::Hasher {
        FastHasher(0xcbf2_9ce4_8422_2325)
    }
}

type FastMap<K, V> = HashMap<K, V, FastBuildHasher>;

// ---------------------------------------------------------------------------
// 1. Unicode NFC / Nukta / ZWJ / ZWNJ Canonicalizer
// ---------------------------------------------------------------------------

/// Canonicalize Bangla text:
/// 1. Unicode NFC (composes split vowel signs `ে+া -> ো`, `ে+ৗ -> ৌ`).
/// 2. Recompose Bengali nukta composition-exclusion letters to canonical precomposed codepoints:
///    `ড+় -> ড় (U+09DC)`, `ঢ+় -> ঢ় (U+09DD)`, `য+় -> য় (U+09DF)`.
/// 3. Collapse consecutive ZWJ/ZWNJ duplicates and strip stray ZWJ/ZWNJ not immediately
///    preceded or followed by Bengali virama/hasanta (`্`, U+09CD).
pub fn canonicalize_bangla_core(text: &str) -> String {
    if text.is_ascii() {
        return text.to_owned();
    }

    // Step 1 + 2: NFC followed by Bengali nukta & split-vowel recomposition.
    let mut composed: Vec<char> = Vec::with_capacity(text.len());
    for ch in text.nfc() {
        if ch == BN_NUKTA {
            if let Some(prev) = composed.last_mut() {
                match *prev {
                    '\u{09A1}' => {
                        *prev = '\u{09DC}'; // ড়
                        continue;
                    }
                    '\u{09A2}' => {
                        *prev = '\u{09DD}'; // ঢ়
                        continue;
                    }
                    '\u{09AF}' => {
                        *prev = '\u{09DF}'; // য়
                        continue;
                    }
                    _ => {}
                }
            }
        } else if ch == '\u{09BE}' && composed.last() == Some(&'\u{09C7}') {
            if let Some(prev) = composed.last_mut() {
                *prev = '\u{09CB}'; // ো
                continue;
            }
        } else if ch == '\u{09D7}' && composed.last() == Some(&'\u{09C7}') {
            if let Some(prev) = composed.last_mut() {
                *prev = '\u{09CC}'; // ৌ
                continue;
            }
        }
        composed.push(ch);
    }

    // Step 3a: Collapse consecutive identical joiner runs (e.g. ZWJ+ZWJ -> ZWJ).
    let mut deduped: Vec<char> = Vec::with_capacity(composed.len());
    for ch in composed {
        if (ch == ZWJ || ch == ZWNJ) && deduped.last() == Some(&ch) {
            continue;
        }
        deduped.push(ch);
    }

    // Step 3b: Keep ZWJ/ZWNJ only when immediately adjacent to Bengali virama (U+09CD).
    let mut out = String::with_capacity(text.len());
    let n = deduped.len();
    for i in 0..n {
        let ch = deduped[i];
        if ch == ZWJ || ch == ZWNJ {
            let prev_virama = i > 0 && deduped[i - 1] == BN_VIRAMA;
            let next_virama = i + 1 < n && deduped[i + 1] == BN_VIRAMA;
            if prev_virama || next_virama {
                out.push(ch);
            }
        } else {
            out.push(ch);
        }
    }
    out
}

pub fn canonicalize_bangla_batch_core(texts: &[String]) -> Vec<String> {
    if texts.len() < 128 {
        texts.iter().map(|s| canonicalize_bangla_core(s)).collect()
    } else {
        texts.par_iter().map(|s| canonicalize_bangla_core(s)).collect()
    }
}

// ---------------------------------------------------------------------------
// 2. Bengali-ASCII Numeral Converter, Extractor & Bengali Script Share
// ---------------------------------------------------------------------------

/// Convert Bengali digits `০-৯` (U+09E6..=U+09EF) to ASCII `0-9`.
/// Digits of other scripts (e.g. Devanagari, Arabic-Indic) are left untouched.
pub fn bn_to_ascii_core(text: &str) -> String {
    if text.is_ascii() {
        return text.to_owned();
    }
    let mut out = String::with_capacity(text.len());
    for ch in text.chars() {
        let code = ch as u32;
        if (BN_ZERO..=BN_NINE).contains(&code) {
            out.push((b'0' + (code - BN_ZERO) as u8) as char);
        } else {
            out.push(ch);
        }
    }
    out
}

pub fn bn_to_ascii_batch_core(texts: &[String]) -> Vec<String> {
    if texts.len() < 256 {
        texts.iter().map(|s| bn_to_ascii_core(s)).collect()
    } else {
        texts.par_iter().map(|s| bn_to_ascii_core(s)).collect()
    }
}

/// Convert ASCII digits `0-9` to Bengali digits `০-৯`.
pub fn ascii_to_bn_core(text: &str) -> String {
    let mut out = String::with_capacity(text.len() * 3);
    for ch in text.chars() {
        if ch.is_ascii_digit() {
            let cp = BN_ZERO + u32::from(ch as u8 - b'0');
            if let Some(bn_ch) = char::from_u32(cp) {
                out.push(bn_ch);
            }
        } else {
            out.push(ch);
        }
    }
    out
}

pub fn ascii_to_bn_batch_core(texts: &[String]) -> Vec<String> {
    if texts.len() < 256 {
        texts.iter().map(|s| ascii_to_bn_core(s)).collect()
    } else {
        texts.par_iter().map(|s| ascii_to_bn_core(s)).collect()
    }
}

#[inline]
fn digit_ascii_or_bn(ch: char) -> Option<char> {
    if ch.is_ascii_digit() {
        Some(ch)
    } else {
        let code = ch as u32;
        if (BN_ZERO..=BN_NINE).contains(&code) {
            Some((b'0' + (code - BN_ZERO) as u8) as char)
        } else {
            None
        }
    }
}

/// Extract all Bengali (`০-৯`) and ASCII (`0-9`) numerals from `text`, normalized to
/// ASCII digits with commas removed (optional leading `-` and optional decimal `.`).
pub fn extract_numerals_core(text: &str) -> Vec<String> {
    let chars: Vec<char> = text.chars().collect();
    let n = chars.len();
    let mut out = Vec::new();
    let mut i = 0;

    while i < n {
        let neg = chars[i] == '-' && i + 1 < n && digit_ascii_or_bn(chars[i + 1]).is_some();
        let start_digit = if neg {
            i += 1;
            true
        } else {
            digit_ascii_or_bn(chars[i]).is_some()
        };
        if !start_digit {
            i += 1;
            continue;
        }
        let mut token = String::new();
        if neg {
            token.push('-');
        }
        let mut has_dot = false;
        while i < n {
            if let Some(d) = digit_ascii_or_bn(chars[i]) {
                token.push(d);
                i += 1;
            } else if chars[i] == ',' && !has_dot && i + 1 < n && digit_ascii_or_bn(chars[i + 1]).is_some() {
                i += 1;
            } else if chars[i] == '.' && !has_dot && i + 1 < n && digit_ascii_or_bn(chars[i + 1]).is_some() {
                has_dot = true;
                token.push('.');
                i += 1;
            } else {
                break;
            }
        }
        out.push(token);
    }
    out
}

pub fn extract_numerals_batch_core(texts: &[String]) -> Vec<Vec<String>> {
    if texts.len() < 256 {
        texts.iter().map(|s| extract_numerals_core(s)).collect()
    } else {
        texts.par_iter().map(|s| extract_numerals_core(s)).collect()
    }
}

#[inline]
fn is_python_alpha(ch: char) -> bool {
    matches!(
        get_general_category(ch),
        GeneralCategory::UppercaseLetter
            | GeneralCategory::LowercaseLetter
            | GeneralCategory::TitlecaseLetter
            | GeneralCategory::ModifierLetter
            | GeneralCategory::OtherLetter
    )
}

/// Share of Unicode letter characters (`L*`, exact parity with Python `str.isalpha()`)
/// that lie in the Bengali Unicode block (`U+0980..=U+09FF`).
pub fn bengali_script_share_core(text: &str) -> f64 {
    let mut total = 0usize;
    let mut bn = 0usize;
    for ch in text.chars() {
        if is_python_alpha(ch) {
            total += 1;
            let code = ch as u32;
            if (0x0980..=0x09FF).contains(&code) {
                bn += 1;
            }
        }
    }
    if total == 0 {
        0.0
    } else {
        (bn as f64) / (total as f64)
    }
}

pub fn bengali_script_share_batch_core(texts: &[String]) -> Vec<f64> {
    if texts.len() < 256 {
        texts.iter().map(|s| bengali_script_share_core(s)).collect()
    } else {
        texts.par_iter().map(|s| bengali_script_share_core(s)).collect()
    }
}

// ---------------------------------------------------------------------------
// 3. Exact sacrebleu==2.6.0 chrF / chrF++, Corpus BLEU, and Exact Match
// ---------------------------------------------------------------------------

#[inline]
fn is_ascii_chrf_punct(ch: char) -> bool {
    ch.is_ascii_punctuation()
}

/// Exact match to `sacrebleu.metrics.chrf.CHRF._remove_punctuation`.
fn chrf_tokenize_words(sent: &str) -> Vec<&str> {
    let mut tokens = Vec::new();
    for w in sent.split_whitespace() {
        let mut chars = w.chars();
        let first = match chars.next() {
            Some(c) => c,
            None => continue,
        };
        if chars.next().is_none() {
            // Single character token
            tokens.push(w);
            continue;
        }
        let last = w.chars().next_back().unwrap_or(first);
        if is_ascii_chrf_punct(last) {
            let split_at = w.len() - last.len_utf8();
            tokens.push(&w[..split_at]);
            tokens.push(&w[split_at..]);
        } else if is_ascii_chrf_punct(first) {
            let split_at = first.len_utf8();
            tokens.push(&w[..split_at]);
            tokens.push(&w[split_at..]);
        } else {
            tokens.push(w);
        }
    }
    tokens
}

fn char_ngram_stats(
    hyp_chars: &[char],
    ref_chars: &[char],
    char_order: usize,
    out_stats: &mut [u64],
) {
    for n in 1..=char_order {
        let base = 3 * (n - 1);
        if ref_chars.len() < n {
            // sacrebleu: hyp_count if ref_ngrams else 0; ref_count = 0; match = 0
            continue;
        }
        let n_ref = (ref_chars.len() - n + 1) as u64;
        out_stats[base + 1] += n_ref;
        if hyp_chars.len() < n {
            continue;
        }
        let n_hyp = (hyp_chars.len() - n + 1) as u64;
        out_stats[base] += n_hyp;

        let mut ref_counts: FastMap<&[char], u32> =
            FastMap::with_capacity_and_hasher(ref_chars.len() - n + 1, FastBuildHasher);
        for win in ref_chars.windows(n) {
            *ref_counts.entry(win).or_insert(0) += 1;
        }
        let mut matches = 0u64;
        for win in hyp_chars.windows(n) {
            if let Some(rem) = ref_counts.get_mut(win) {
                if *rem > 0 {
                    *rem -= 1;
                    matches += 1;
                }
            }
        }
        out_stats[base + 2] += matches;
    }
}

fn word_ngram_stats(
    hyp_words: &[&str],
    ref_words: &[&str],
    char_order: usize,
    word_order: usize,
    out_stats: &mut [u64],
) {
    for n in 1..=word_order {
        let base = 3 * (char_order + n - 1);
        if ref_words.len() < n {
            continue;
        }
        let n_ref = (ref_words.len() - n + 1) as u64;
        out_stats[base + 1] += n_ref;
        if hyp_words.len() < n {
            continue;
        }
        let n_hyp = (hyp_words.len() - n + 1) as u64;
        out_stats[base] += n_hyp;

        let mut ref_counts: FastMap<&[&str], u32> =
            FastMap::with_capacity_and_hasher(ref_words.len() - n + 1, FastBuildHasher);
        for win in ref_words.windows(n) {
            *ref_counts.entry(win).or_insert(0) += 1;
        }
        let mut matches = 0u64;
        for win in hyp_words.windows(n) {
            if let Some(rem) = ref_counts.get_mut(win) {
                if *rem > 0 {
                    *rem -= 1;
                    matches += 1;
                }
            }
        }
        out_stats[base + 2] += matches;
    }
}

fn compute_chrf_f_score(stats: &[u64], order: usize, beta: f64, eps_smoothing: bool) -> f64 {
    let eps = 1e-16_f64;
    let factor = beta * beta;
    let mut score = 0.0_f64;
    let mut effective_order = 0usize;
    let mut avg_prec = 0.0_f64;
    let mut avg_rec = 0.0_f64;

    for i in 0..order {
        let n_hyp = stats[3 * i];
        let n_ref = stats[3 * i + 1];
        let n_match = stats[3 * i + 2];

        let prec = if n_hyp > 0 {
            (n_match as f64) / (n_hyp as f64)
        } else {
            eps
        };
        let rec = if n_ref > 0 {
            (n_match as f64) / (n_ref as f64)
        } else {
            eps
        };

        let denom = factor * prec + rec;
        score += if denom > 0.0 {
            (1.0 + factor) * prec * rec / denom
        } else {
            eps
        };

        if n_hyp > 0 && n_ref > 0 {
            avg_prec += prec;
            avg_rec += rec;
            effective_order += 1;
        }
    }

    if eps_smoothing {
        return 100.0 * score / (order as f64);
    }

    if effective_order == 0 {
        return 0.0;
    }
    avg_prec /= effective_order as f64;
    avg_rec /= effective_order as f64;

    if avg_prec + avg_rec > 0.0 {
        let f = (1.0 + factor) * avg_prec * avg_rec / (factor * avg_prec + avg_rec);
        100.0 * f
    } else {
        0.0
    }
}

#[allow(clippy::too_many_arguments)]
pub fn chrf_corpus_score_core(
    hyps: &[String],
    refs: &[String],
    char_order: usize,
    word_order: usize,
    beta: f64,
    lowercase: bool,
    whitespace: bool,
    eps_smoothing: bool,
) -> Result<f64, String> {
    if hyps.len() != refs.len() {
        return Err(format!(
            "hypotheses ({}) and references ({}) must have equal length",
            hyps.len(),
            refs.len()
        ));
    }
    let order = char_order + word_order;
    if order == 0 {
        return Err("char_order + word_order must be >= 1".to_owned());
    }
    if hyps.is_empty() {
        return Ok(0.0);
    }

    let stats_len = 3 * order;
    let accumulate_pair = |acc: &mut [u64], h_raw: &str, r_raw: &str| {
        let h_owned;
        let r_owned;
        let (h_str, r_str) = if lowercase {
            h_owned = h_raw.to_lowercase();
            r_owned = r_raw.to_lowercase();
            (h_owned.as_str(), r_owned.as_str())
        } else {
            (h_raw, r_raw)
        };

        if char_order > 0 {
            let h_chars: Vec<char> = if whitespace {
                h_str.chars().collect()
            } else {
                h_str.chars().filter(|c| !c.is_whitespace()).collect()
            };
            let r_chars: Vec<char> = if whitespace {
                r_str.chars().collect()
            } else {
                r_str.chars().filter(|c| !c.is_whitespace()).collect()
            };
            char_ngram_stats(&h_chars, &r_chars, char_order, acc);
        }
        if word_order > 0 {
            let h_words = chrf_tokenize_words(h_str);
            let r_words = chrf_tokenize_words(r_str);
            word_ngram_stats(&h_words, &r_words, char_order, word_order, acc);
        }
    };

    let totals = if hyps.len() < 128 {
        let mut acc = vec![0u64; stats_len];
        for (h, r) in hyps.iter().zip(refs.iter()) {
            accumulate_pair(&mut acc, h, r);
        }
        acc
    } else {
        hyps.par_iter()
            .zip(refs.par_iter())
            .fold(
                || vec![0u64; stats_len],
                |mut acc, (h, r)| {
                    accumulate_pair(&mut acc, h, r);
                    acc
                },
            )
            .reduce(
                || vec![0u64; stats_len],
                |mut a, b| {
                    for (x, y) in a.iter_mut().zip(b.iter()) {
                        *x += *y;
                    }
                    a
                },
            )
    };

    Ok(compute_chrf_f_score(&totals, order, beta, eps_smoothing))
}

/// Fast corpus BLEU-N scorer (Papineni et al. 2002) with Rayon parallelism.
/// Uses `chrf_tokenize_words` (whitespace + edge punctuation separation) for deterministic
/// cross-language parity on Bangla and English text. Returns score in `[0.0, 100.0]`.
pub fn bleu_corpus_score_core(
    hyps: &[String],
    refs: &[String],
    max_order: usize,
    smooth: bool,
) -> Result<f64, String> {
    if hyps.len() != refs.len() {
        return Err(format!(
            "hypotheses ({}) and references ({}) must have equal length",
            hyps.len(),
            refs.len()
        ));
    }
    if max_order == 0 {
        return Err("max_order must be >= 1".to_owned());
    }
    if hyps.is_empty() {
        return Ok(0.0);
    }

    // State layout: [hyp_len, ref_len, match_1, total_1, ..., match_N, total_N]
    let state_len = 2 + 2 * max_order;
    let accumulate_pair = |acc: &mut [u64], h: &str, r: &str| {
        let h_toks = chrf_tokenize_words(h);
        let r_toks = chrf_tokenize_words(r);
        acc[0] += h_toks.len() as u64;
        acc[1] += r_toks.len() as u64;
        for n in 1..=max_order {
            if h_toks.len() < n {
                continue;
            }
            let total_n = (h_toks.len() - n + 1) as u64;
            acc[2 + 2 * (n - 1) + 1] += total_n;
            if r_toks.len() < n {
                continue;
            }
            let mut ref_counts: FastMap<&[&str], u32> =
                FastMap::with_capacity_and_hasher(r_toks.len() - n + 1, FastBuildHasher);
            for win in r_toks.windows(n) {
                *ref_counts.entry(win).or_insert(0) += 1;
            }
            let mut matches = 0u64;
            for win in h_toks.windows(n) {
                if let Some(rem) = ref_counts.get_mut(win) {
                    if *rem > 0 {
                        *rem -= 1;
                        matches += 1;
                    }
                }
            }
            acc[2 + 2 * (n - 1)] += matches;
        }
    };

    let totals = if hyps.len() < 128 {
        let mut acc = vec![0u64; state_len];
        for (h, r) in hyps.iter().zip(refs.iter()) {
            accumulate_pair(&mut acc, h, r);
        }
        acc
    } else {
        hyps.par_iter()
            .zip(refs.par_iter())
            .fold(
                || vec![0u64; state_len],
                |mut acc, (h, r)| {
                    accumulate_pair(&mut acc, h, r);
                    acc
                },
            )
            .reduce(
                || vec![0u64; state_len],
                |mut a, b| {
                    for (x, y) in a.iter_mut().zip(b.iter()) {
                        *x += *y;
                    }
                    a
                },
            )
    };

    let hyp_len = totals[0];
    let ref_len = totals[1];
    if hyp_len == 0 {
        return Ok(0.0);
    }

    let mut log_sum = 0.0_f64;
    for n in 1..=max_order {
        let m = totals[2 + 2 * (n - 1)];
        let t = totals[2 + 2 * (n - 1) + 1];
        let prec = if smooth && n >= 2 {
            ((m + 1) as f64) / ((t + 1) as f64)
        } else if m == 0 || t == 0 {
            return Ok(0.0);
        } else {
            (m as f64) / (t as f64)
        };
        log_sum += prec.ln();
    }

    let bp = if hyp_len >= ref_len {
        1.0
    } else {
        (1.0 - (ref_len as f64) / (hyp_len as f64)).exp()
    };
    Ok(100.0 * bp * (log_sum / (max_order as f64)).exp())
}

#[inline]
fn clean_num_str(s: &str) -> String {
    let trimmed = s.trim().trim_matches('.');
    let mut out = String::with_capacity(trimmed.len());
    for ch in trimmed.chars() {
        if ch != ',' && ch != ' ' {
            out.push(ch);
        }
    }
    out
}

/// Score Bengali numerals batch in one Rayon pass: returns `(strict_matches, digit_normalised_matches)`.
pub fn score_numerals_batch_core(hyps: &[String], refs: &[String]) -> Result<(usize, usize), String> {
    if hyps.len() != refs.len() {
        return Err("hyps and refs must have equal length".to_owned());
    }
    let score_pair = |(h, r): (&String, &String)| -> (usize, usize) {
        let cleaned = clean_num_str(h);
        let strict = usize::from(cleaned == *r);
        let lenient = if strict == 1 {
            1
        } else {
            usize::from(bn_to_ascii_core(&cleaned) == bn_to_ascii_core(r))
        };
        (strict, lenient)
    };
    if hyps.len() < 256 {
        Ok(hyps.iter().zip(refs.iter()).fold((0, 0), |(s, l), pair| {
            let (ds, dl) = score_pair(pair);
            (s + ds, l + dl)
        }))
    } else {
        Ok(hyps
            .par_iter()
            .zip(refs.par_iter())
            .map(score_pair)
            .reduce(|| (0, 0), |(s1, l1), (s2, l2)| (s1 + s2, l1 + l2)))
    }
}

/// Batch exact-match scorer with optional Bangla NFC/ZWJ/nukta canonicalization and digit normalization.
pub fn exact_match_batch_core(
    hyps: &[String],
    refs: &[String],
    canonicalize: bool,
    digit_normalise: bool,
) -> Result<(usize, f64), String> {
    if hyps.len() != refs.len() {
        return Err("hyps and refs must have equal length".to_owned());
    }
    if hyps.is_empty() {
        return Ok((0, 0.0));
    }
    let check_pair = |(h, r): (&String, &String)| -> usize {
        let mut hs = h.trim().to_owned();
        let mut rs = r.trim().to_owned();
        if canonicalize {
            hs = canonicalize_bangla_core(&hs);
            rs = canonicalize_bangla_core(&rs);
        }
        if digit_normalise {
            hs = bn_to_ascii_core(&hs);
            rs = bn_to_ascii_core(&rs);
        }
        usize::from(hs == rs)
    };
    let matches: usize = if hyps.len() < 256 {
        hyps.iter().zip(refs.iter()).map(check_pair).sum()
    } else {
        hyps.par_iter().zip(refs.par_iter()).map(check_pair).sum()
    };
    Ok((matches, (matches as f64) / (hyps.len() as f64)))
}

// ---------------------------------------------------------------------------
// 4. Deterministic Stratified Bootstrap Confidence Interval Engine
// ---------------------------------------------------------------------------

#[inline]
fn splitmix64_next(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

#[inline]
fn percentile_sorted(sorted: &[f64], p: f64) -> f64 {
    let n = sorted.len();
    if n == 1 {
        return sorted[0];
    }
    let idx = p * ((n - 1) as f64);
    let lo = idx.floor() as usize;
    let hi = (lo + 1).min(n - 1);
    let frac = idx - (lo as f64);
    sorted[lo] + frac * (sorted[hi] - sorted[lo])
}

/// Deterministic stratified bootstrap percentile CI for the overall mean across strata.
///
/// Each resample `b` uses an independent SplitMix64 stream seeded from
/// `seed.wrapping_add((b as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15))` so Rayon parallel
/// execution produces bit-for-bit identical results to the pure-Python fallback.
pub fn stratified_bootstrap_ci_core(
    strata: &[Vec<f64>],
    n_resamples: usize,
    confidence: f64,
    seed: u64,
) -> Result<(f64, f64, f64), String> {
    if n_resamples == 0 {
        return Err("n_resamples must be >= 1".to_owned());
    }
    if !(0.0 < confidence && confidence < 1.0) {
        return Err("confidence must lie strictly in (0.0, 1.0)".to_owned());
    }
    let non_empty: Vec<&[f64]> = strata
        .iter()
        .map(Vec::as_slice)
        .filter(|s| !s.is_empty())
        .collect();
    let total_n: usize = non_empty.iter().map(|s| s.len()).sum();
    if total_n == 0 {
        return Err("strata must contain at least one observation".to_owned());
    }
    let inv_total = 1.0 / (total_n as f64);
    let point: f64 = non_empty
        .iter()
        .flat_map(|s| s.iter().copied())
        .sum::<f64>()
        * inv_total;

    let mut means: Vec<f64> = (0..n_resamples)
        .into_par_iter()
        .map(|b| {
            let mut rng = seed.wrapping_add((b as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15));
            let mut sum = 0.0_f64;
            for stratum in &non_empty {
                let m = stratum.len() as u64;
                for _ in 0..stratum.len() {
                    let pick = (splitmix64_next(&mut rng) % m) as usize;
                    sum += stratum[pick];
                }
            }
            sum * inv_total
        })
        .collect();

    means.sort_by(f64::total_cmp);
    let alpha = 0.5 * (1.0 - confidence);
    let lo = percentile_sorted(&means, alpha);
    let hi = percentile_sorted(&means, 1.0 - alpha);
    Ok((point, lo, hi))
}

// ---------------------------------------------------------------------------
// 5. PyO3 Bindings
// ---------------------------------------------------------------------------

#[cfg(feature = "python")]
mod py_bindings {
    use super::*;
    use pyo3::exceptions::PyValueError;
    use pyo3::prelude::*;

    #[pyfunction]
    fn canonicalize_bangla(text: &str) -> String {
        canonicalize_bangla_core(text)
    }

    #[pyfunction]
    fn canonicalize_bangla_batch(py: Python<'_>, texts: Vec<String>) -> Vec<String> {
        py.allow_threads(move || canonicalize_bangla_batch_core(&texts))
    }

    #[pyfunction]
    fn bn_to_ascii(text: &str) -> String {
        bn_to_ascii_core(text)
    }

    #[pyfunction]
    fn bn_to_ascii_batch(py: Python<'_>, texts: Vec<String>) -> Vec<String> {
        py.allow_threads(move || bn_to_ascii_batch_core(&texts))
    }

    #[pyfunction]
    fn ascii_to_bn(text: &str) -> String {
        ascii_to_bn_core(text)
    }

    #[pyfunction]
    fn ascii_to_bn_batch(py: Python<'_>, texts: Vec<String>) -> Vec<String> {
        py.allow_threads(move || ascii_to_bn_batch_core(&texts))
    }

    #[pyfunction]
    fn extract_numerals(text: &str) -> Vec<String> {
        extract_numerals_core(text)
    }

    #[pyfunction]
    fn extract_numerals_batch(py: Python<'_>, texts: Vec<String>) -> Vec<Vec<String>> {
        py.allow_threads(move || extract_numerals_batch_core(&texts))
    }

    #[pyfunction]
    fn bengali_script_share(text: &str) -> f64 {
        bengali_script_share_core(text)
    }

    #[pyfunction]
    fn bengali_script_share_batch(py: Python<'_>, texts: Vec<String>) -> Vec<f64> {
        py.allow_threads(move || bengali_script_share_batch_core(&texts))
    }

    #[pyfunction]
    #[pyo3(signature = (hyps, refs, char_order=6, word_order=2, beta=2.0, lowercase=false, whitespace=false, eps_smoothing=false))]
    #[allow(clippy::too_many_arguments)]
    fn chrf_corpus_score(
        py: Python<'_>,
        hyps: Vec<String>,
        refs: Vec<String>,
        char_order: usize,
        word_order: usize,
        beta: f64,
        lowercase: bool,
        whitespace: bool,
        eps_smoothing: bool,
    ) -> PyResult<f64> {
        py.allow_threads(move || {
            chrf_corpus_score_core(
                &hyps,
                &refs,
                char_order,
                word_order,
                beta,
                lowercase,
                whitespace,
                eps_smoothing,
            )
        })
        .map_err(PyValueError::new_err)
    }

    #[pyfunction]
    #[pyo3(signature = (hyps, refs, max_order=4, smooth=false))]
    fn bleu_corpus_score(
        py: Python<'_>,
        hyps: Vec<String>,
        refs: Vec<String>,
        max_order: usize,
        smooth: bool,
    ) -> PyResult<f64> {
        py.allow_threads(move || bleu_corpus_score_core(&hyps, &refs, max_order, smooth))
            .map_err(PyValueError::new_err)
    }

    #[pyfunction]
    fn score_numerals_batch(
        py: Python<'_>,
        hyps: Vec<String>,
        refs: Vec<String>,
    ) -> PyResult<(usize, usize)> {
        py.allow_threads(move || score_numerals_batch_core(&hyps, &refs))
            .map_err(PyValueError::new_err)
    }

    #[pyfunction]
    #[pyo3(signature = (hyps, refs, canonicalize=false, digit_normalise=false))]
    fn exact_match_batch(
        py: Python<'_>,
        hyps: Vec<String>,
        refs: Vec<String>,
        canonicalize: bool,
        digit_normalise: bool,
    ) -> PyResult<(usize, f64)> {
        py.allow_threads(move || {
            exact_match_batch_core(&hyps, &refs, canonicalize, digit_normalise)
        })
        .map_err(PyValueError::new_err)
    }

    #[pyfunction]
    #[pyo3(signature = (strata, n_resamples=2000, confidence=0.95, seed=20261017))]
    fn stratified_bootstrap_ci(
        py: Python<'_>,
        strata: Vec<Vec<f64>>,
        n_resamples: usize,
        confidence: f64,
        seed: u64,
    ) -> PyResult<(f64, f64, f64)> {
        py.allow_threads(move || {
            stratified_bootstrap_ci_core(&strata, n_resamples, confidence, seed)
        })
        .map_err(PyValueError::new_err)
    }

    #[pymodule]
    fn bleval_fast(m: &Bound<'_, PyModule>) -> PyResult<()> {
        m.add_function(wrap_pyfunction!(canonicalize_bangla, m)?)?;
        m.add_function(wrap_pyfunction!(canonicalize_bangla_batch, m)?)?;
        m.add_function(wrap_pyfunction!(bn_to_ascii, m)?)?;
        m.add_function(wrap_pyfunction!(bn_to_ascii_batch, m)?)?;
        m.add_function(wrap_pyfunction!(ascii_to_bn, m)?)?;
        m.add_function(wrap_pyfunction!(ascii_to_bn_batch, m)?)?;
        m.add_function(wrap_pyfunction!(extract_numerals, m)?)?;
        m.add_function(wrap_pyfunction!(extract_numerals_batch, m)?)?;
        m.add_function(wrap_pyfunction!(bengali_script_share, m)?)?;
        m.add_function(wrap_pyfunction!(bengali_script_share_batch, m)?)?;
        m.add_function(wrap_pyfunction!(chrf_corpus_score, m)?)?;
        m.add_function(wrap_pyfunction!(bleu_corpus_score, m)?)?;
        m.add_function(wrap_pyfunction!(score_numerals_batch, m)?)?;
        m.add_function(wrap_pyfunction!(exact_match_batch, m)?)?;
        m.add_function(wrap_pyfunction!(stratified_bootstrap_ci, m)?)?;
        Ok(())
    }
}

// ---------------------------------------------------------------------------
// 6. Pure-Rust Unit Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_canonicalize_bangla_nukta_vowels_and_joiners() {
        // Decomposed nukta -> precomposed ড় (U+09DC), ঢ় (U+09DD), য় (U+09DF)
        let decomposed = "\u{09A1}\u{09BC} \u{09A2}\u{09BC} \u{09AF}\u{09BC}";
        assert_eq!(canonicalize_bangla_core(decomposed), "\u{09DC} \u{09DD} \u{09DF}");
        // Split vowels -> ো (U+09CB), ৌ (U+09CC)
        assert_eq!(
            canonicalize_bangla_core("\u{0995}\u{09C7}\u{09BE} \u{0995}\u{09C7}\u{09D7}"),
            "\u{0995}\u{09CB} \u{0995}\u{09CC}"
        );
        // Stray ZWJ/ZWNJ stripped, virama-adjacent joiner preserved & deduplicated
        let noisy = "\u{200D}র\u{200D}\u{200D}\u{09CD}য\u{200C} ক\u{09CD}\u{200C}\u{200C}ষ\u{200D}";
        assert_eq!(
            canonicalize_bangla_core(noisy),
            "র\u{200D}\u{09CD}য ক\u{09CD}\u{200C}ষ"
        );
    }

    #[test]
    fn test_numerals_convert_and_extract_bengali_only() {
        assert_eq!(bn_to_ascii_core("২৬১৩৭৫০"), "2613750");
        assert_eq!(ascii_to_bn_core("-2613750"), "-২৬১৩৭৫০");
        // Devanagari digits must NOT be mapped by bn_to_ascii
        let mixed = "১৫\u{0968}\u{0966}";
        assert_eq!(bn_to_ascii_core(mixed), "15\u{0968}\u{0966}");
        assert_eq!(
            extract_numerals_core("দাম ২,৬১৩.৫০ টাকা এবং -৪৫ বা 100।"),
            vec!["2613.50", "-45", "100"]
        );
    }

    #[test]
    fn test_bengali_script_share_matches_python_isalpha() {
        // Vowel signs (Mc) are excluded, only L* letters counted
        assert_eq!(bengali_script_share_core("আমি ভাত খাই"), 1.0);
        assert_eq!(bengali_script_share_core("ami bhat khai"), 0.0);
        assert_eq!(bengali_script_share_core("12345!!!"), 0.0);
        // "আa" -> 1 Bengali letter, 1 Latin letter -> 0.5
        assert!((bengali_script_share_core("আa") - 0.5).abs() < 1e-12);
    }

    #[test]
    fn test_chrf_and_bleu_scoring() {
        let hyps = vec!["The cat sat.".to_owned(), "বিড়ালটি বসল।".to_owned()];
        let refs = hyps.clone();
        let chrf_perfect = chrf_corpus_score_core(&hyps, &refs, 6, 2, 2.0, false, false, false).unwrap();
        assert!((chrf_perfect - 100.0).abs() < 1e-12);
        let bleu_perfect = bleu_corpus_score_core(&hyps, &refs, 4, true).unwrap();
        assert!((bleu_perfect - 100.0).abs() < 1e-12);

        let partial = chrf_corpus_score_core(
            &["The cat sat on the mat.".to_owned()],
            &["The cat sat.".to_owned()],
            6,
            2,
            2.0,
            false,
            false,
            false,
        )
        .unwrap();
        assert!(partial > 0.0 && partial < 100.0);
    }

    #[test]
    fn test_exact_match_and_stratified_bootstrap_ci() {
        let hyps = vec![" ২,৬১৩. ".to_owned(), "2613".to_owned()];
        let refs = vec!["২৬১৩".to_owned(), "২৬১৩".to_owned()];
        assert_eq!(score_numerals_batch_core(&hyps, &refs).unwrap(), (1, 2));

        let strata = vec![vec![1.0, 1.0, 0.0, 1.0], vec![0.0, 1.0, 0.0, 0.0]];
        let (pt1, lo1, hi1) = stratified_bootstrap_ci_core(&strata, 1000, 0.95, 42).unwrap();
        let (pt2, lo2, hi2) = stratified_bootstrap_ci_core(&strata, 1000, 0.95, 42).unwrap();
        assert_eq!((pt1, lo1, hi1), (pt2, lo2, hi2));
        assert!((pt1 - 0.5).abs() < 1e-12);
        assert!(lo1 <= pt1 && pt1 <= hi1);
    }
}
