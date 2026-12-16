---
version: alpha
name: Bangla LLM Eval Monograph
description: >-
  Swiss archival linguistic monograph for bangla-llm-eval — warm cotton rag paper,
  carbon ink, deep Bengal indigo accent, Noto Sans Bengali for authentic Bengali
  script & numerals alongside Source Serif 4, IBM Plex Sans, and tabular IBM Plex Mono.
colors:
  paper: "#faf8f3"
  surface: "#ffffff"
  sunken: "#f2efe7"
  ink: "#151412"
  ink-secondary: "#545049"
  ink-muted: "#706b62"
  rule: "#d9d4c7"
  rule-strong: "#b5ae9e"
  accent: "#1b4079"
  accent-soft: "#e9eff8"
  signal: "#99261d"
  signal-soft: "#f9e8e6"
  dark:
    paper: "#111315"
    surface: "#171a1d"
    sunken: "#0c0d0f"
    ink: "#eeebe4"
    ink-secondary: "#aeb4bc"
    ink-muted: "#7e8691"
    rule: "#2b3038"
    rule-strong: "#424954"
    accent: "#7ea9ec"
    accent-soft: "#182436"
    signal: "#e5887d"
    signal-soft: "#331a18"
typography:
  display-xl:
    fontFamily: "'Source Serif 4', Georgia, 'Noto Sans Bengali', serif"
    fontSize: 42px
    fontWeight: 600
    lineHeight: 1.12
    letterSpacing: -0.8px
  heading-md:
    fontFamily: "'Source Serif 4', Georgia, 'Noto Sans Bengali', serif"
    fontSize: 22px
    fontWeight: 600
    lineHeight: 1.25
    letterSpacing: -0.25px
  body-lg:
    fontFamily: "'IBM Plex Sans', 'Noto Sans Bengali', system-ui, sans-serif"
    fontSize: 16px
    fontWeight: 400
    lineHeight: 1.62
    letterSpacing: 0px
  body-bn:
    fontFamily: "'Noto Sans Bengali', 'Bangla Sangam MN', 'Vrinda', system-ui, sans-serif"
    fontSize: 16px
    fontWeight: 400
    lineHeight: 1.72
    letterSpacing: 0px
  label-mono:
    fontFamily: "'IBM Plex Mono', ui-monospace, SFMono-Regular, Menlo, monospace"
    fontSize: 12px
    fontWeight: 500
    lineHeight: 1.4
    letterSpacing: 0.2px
  table-numeric:
    fontFamily: "'IBM Plex Mono', ui-monospace, SFMono-Regular, Menlo, monospace"
    fontSize: 14px
    fontWeight: 500
    lineHeight: 1.45
    letterSpacing: 0px
    fontFeature: "tnum"
rounded:
  none: 0px
  xs: 4px
  sm: 6px
spacing:
  xs: 4px
  sm: 8px
  md: 12px
  lg: 16px
  xl: 24px
  xxl: 32px
  section: 48px
  gutter: 24px
motion:
  hover:
    duration: 140ms
    delay: 0ms
    timingFunction: "ease-out"
components:
  masthead:
    backgroundColor: "{colors.paper}"
    textColor: "{colors.ink}"
    padding: "{spacing.xxl} 0px {spacing.xl} 0px"
  leaderboard-table:
    backgroundColor: "{colors.surface}"
    textColor: "{colors.ink}"
    typography: "{typography.table-numeric}"
    rounded: "{rounded.xs}"
    padding: "{spacing.md}"
  specimen-panel:
    backgroundColor: "{colors.sunken}"
    textColor: "{colors.ink}"
    typography: "{typography.body-bn}"
    rounded: "{rounded.xs}"
    padding: "{spacing.lg}"
  code-inline:
    backgroundColor: "{colors.sunken}"
    textColor: "{colors.ink}"
    typography: "{typography.label-mono}"
    rounded: "{rounded.xs}"
    padding: "2px 6px"
  footer:
    backgroundColor: "{colors.paper}"
    textColor: "{colors.ink-secondary}"
    typography: "{typography.label-mono}"
    padding: "{spacing.xl} 0px {spacing.xxl} 0px"
---

# bangla-llm-eval · Design System

## Overview

`bangla-llm-eval` is a deterministic, reproducible linguistic evaluation monograph covering 270 frozen Bengali items across bidirectional translation (`FLORES-200`), natural-language inference (`XNLI-bn`), and Bengali-digit arithmetic/transcription (`০১২৩৪৫৬৭৮৯`). Its leaderboard and methodology report are styled as a **bilingual archival research folio** — crisp cotton rag paper (`{colors.paper}`), high-contrast carbon ink (`{colors.ink}`), `1px` hairline rules (`{colors.rule}`), and genuine **`Noto Sans Bengali`** typography paired with `Source Serif 4`, `IBM Plex Sans`, and tabular `IBM Plex Mono`.

Both light and dark color schemes (`prefers-color-scheme`) maintain >= 7:1 primary ink contrast and clear editorial hierarchy without neon badges, bright yellow support pills, or dark-dashboard clutter.

## Colors

- **Primary Canvas & Surfaces:** Light mode uses warm archival paper (`#faf8f3`), pure white leaderboard sheet (`#ffffff`), and oat specimen surface (`#f2efe7`). Dark mode switches cleanly to charcoal folio (`#111315`), elevated table surface (`#171a1d`), and sunken code surface (`#0c0d0f`).
- **Accent & Threshold Signal:** Deep Bengal indigo (`#1b4079` light / `#7ea9ec` dark) handles links and focal column emphasis; archival vermilion (`#99261d` light / `#e5887d` dark) highlights the `60.0%` numeral failure mode or threshold notes sparingly.

## Typography

- **Bilingual Integrity (`Noto Sans Bengali`):** Loaded via Google Fonts alongside `Source Serif 4`, `IBM Plex Sans`, and `IBM Plex Mono`, with local fallback (`Bangla Sangam MN`, `Vrinda`, `system-ui`). Every Bengali passage (`lang="bn"`) uses `line-height: 1.72` and `letter-spacing: 0` (never negative or wide tracking, and never synthetic italic) so Bengali matras, conjuncts, and nukta glyphs never clip.
- **Editorial Contrast:** Display titles and section headings use `Source Serif 4` (`600`), body prose uses `IBM Plex Sans` (`400`), and every benchmark number uses `IBM Plex Mono` with `font-variant-numeric: tabular-nums`.
- **Weights:** Strictly `400`, `500`, and `600`.

## Layout

- **Max Width:** Centered `1040px` (`65rem`) reading column with `24px` gutters (`16px` mobile).
- **Hierarchy:** Compact mono provenance bar -> Title + bilingual subtitle -> 4-figure suite metadata strip (`270 items · 4 tasks · 2026-10-17 · sacrebleu 2.6.0`) -> Primary Leaderboard Table (`scroll` container with `role="region"` and `tabindex="0"`) -> Two-column Task & Script Specimen grid (showing authentic Bengali prompt/numeral contrast alongside task metrics) -> Methodology, Limits & Rust Parity Engine (`bleval_fast`) -> Hairline Footer.

## Elevation & Depth

Zero drop shadows and zero background gradients. Depth derives strictly from `1px solid {colors.rule}` borders and subtle tonal surface contrast (`paper` vs `surface` vs `sunken`).

## Shapes

Crisp `4px` (`{rounded.xs}`) corners on table containers, code chips, and specimen cards. Full-width `1px` top and bottom rules separate editorial sections cleanly.

## Motion & Micro-interaction

Completely static on load (`report.py` output is deterministic and CI-verified byte-for-byte). Hover states on table rows and links apply subtle `140ms ease-out` background/color transitions only.

## Voice & Content Strategy

- Reproducible academic prose: state exact counts (`60 FLORES-200`, `90 XNLI`, `60 Numerals`), `sacrebleu` signature, list pricing provenance, and explicit contamination/noise caveats.
- No marketing adjectives, no exclamation points, no placeholder numbers.

## Components

- **`leaderboard-table`:** Semantic `<table>` with `<caption>`, `<th scope="col">` column headers, `<th scope="row">` model names, right-aligned `tabular-nums` metric columns (`BN→EN chrF++`, `EN→BN chrF++`, `NLI acc.`, `Numerals exact`, `Median latency (s)`, `Cost (USD)`), and top-row editorial rule (`2px solid {colors.ink}`).
- **`specimen-panel`:** Compact side-by-side Bengali script & numeral specimen card (`lang="bn"`) showcasing real benchmark items (`৭৩৩৯৭৮৯ → 7339789`, `৭৪৮৭ + ৫৪২ = ৮০২৯`) rendered in `Noto Sans Bengali` against `IBM Plex Mono`.
- **`footer`:** Clean `1px` top-ruled monograph footer with repository link and direct text links to `https://muhibkarim.me/` and `https://buymeacoffee.com/muhib.karim`.

## Do's and Don'ts

### Do
- Keep `site/template.html` deterministic with `{{HEAD}}` and `{{BODY}}` markers so `report.py` and `make check` reproduce `site/index.html` byte-for-byte.
- Set `lang="bn"` and zero letter-spacing on all Bengali script blocks.
- Keep `tabular-nums` monospace aligned across every leaderboard cell.

### Don't
- Don't reintroduce inline yellow `Buy Me a Coffee` button bars or CI `img.shields.io` badge dumps.
- Don't apply `letter-spacing` or `font-style: italic` to Bengali text.
- Don't add client-side JavaScript or heavy CSS shadows.
