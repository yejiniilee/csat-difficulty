---
name: csat-reading-feature-extractor
description: Extract reproducible linguistic and structural features from Korean CSAT English reading passages and question metadata, generating machine-readable feature tables for difficulty and incorrect-answer-rate analysis.
version: 1.1 (final project; changes from v1 are marked [v1.1])
---

# CSAT Reading Feature Extractor

## Purpose
Convert CSAT/mock-CSAT English reading passages into auditable, consistent features for downstream analysis of question difficulty and incorrect-answer rates. Do not predict difficulty or infer actual incorrect-answer rates unless separately requested and supported by labeled data.

## Inputs
- Required: `item_id`, passage text.
- Optional: exam year, exam type, question number, question type, answer options, answer key, official incorrect-answer rate, source document and page.
- If an essential input is missing, ask for it; if optional fields are missing, record null, not a guessed value.

## Workflow
1. Preserve the original passage verbatim in a traceable record. Keep passage separate from question stem, options, instructions, and Korean explanations.
   - [v1.1] Remove before counting: Korean footnote lines (`* word: 뜻`), circled option marks and insertion slots (`①`, `( ② )`), paragraph labels `(A)`–`(D)` and `(a)`–`(e)`, `[3점]`, blank underscores. For summary items (40), stop the passage at the arrow line before the summary sentence.
   - [v1.1] A shared instruction header (`[31～34] 다음 빈칸에…`) is the stem of each item under it, not a passage. A shared passage header (`[41～42]`, `[43～45]`) carries the passage for every item under it.
2. Normalize whitespace and line breaks without changing words, punctuation, or spelling. Log every correction of extraction errors; do not silently rewrite.
   - [v1.1] Expand PDF ligatures (ﬀ ﬁ ﬂ ﬃ ﬄ), strip accents (café → cafe), unify curly quotes. A line-final hyphen followed by a lowercase word is joined with the hyphen kept.
3. Segment sentences using terminal punctuation, with caution for abbreviations, initials, decimals, and quoted text. Report ambiguous segmentation.
   - [v1.1] Split at `.` `!` `?` (plus closing quotes/brackets) followed by a space and a capital letter or digit; never after Mr./Dr./e.g./U.S. or a single-letter initial.
4. Tokenize words using a consistent documented rule: English alphabetic tokens including internal apostrophes; hyphenated expressions split into component tokens. Record tokenization rule and count.
   - [v1.1] Numbers are never tokens, and a token containing a digit is dropped whole: `mid-1800s` → `mid`; `carbon-14` → `carbon`; `1800s`, `14`, `3D` → nothing. Letters joined by dots become one token (`U.S.` → `US`). Web and e-mail addresses are dropped.
5. Calculate: `word_count`, `sentence_count`, `mean_sentence_length_words`, `unique_word_count`, `type_token_ratio`, `mean_word_length_chars`, `long_word_ratio_7plus`, and `question_type` if provided. Use null for undefined ratios.
   - [v1.1] Compute every ratio from raw counts and store it unrounded. Round once, only when displaying (TTR 3 decimals, FRE 2). Never round an intermediate value.
6. Calculate Flesch Reading Ease only if a reliable syllable-counting tool is available. State tool/version and formula: 206.835 - 1.015*(words/sentences) - 84.6*(syllables/words). Otherwise output null and state why. Do not fabricate CEFR levels, syntactic parse complexity, or vocabulary frequency statistics without an explicit validated resource.
   - [v1.1] Syllables, in this order: (a) the project correction list (`syllable_corrections_project.json`, reviewed words such as `radiocarbon` = 5); (b) CMU Pronouncing Dictionary (cmudict 1.1.3, first pronunciation); (c) the documented vowel-group heuristic. Report how many tokens used (c).
   - [v1.1] Validated resources allowed: word frequency = wordfreq 3.1.1 Zipf scale (top 60k list, frozen); syntax = spaCy en_core_web_sm 3.8 dependency parse.
7. Never derive `incorrect_answer_rate` from the passage. Join it only from a supplied source using `item_id`, verifying uniqueness, denominator, year, exam and item mapping. Record whether values are percentages (0–100) or proportions (0–1).
   - [v1.1] For EBSi TOP15 data, check each row: wrong rate = 100 − share choosing the answer; 15 rows per exam; ranks follow the rates. Cross-check item points (2/3) extracted from the PDF against the source.
8. Check duplicates, missing values, sentence-count anomalies, and impossible ranges. Separate extraction warnings from numeric results.
   - [v1.1] Check that every exam yields 28 reading items (18–45) and that each stem contains its type keyword (빈칸, 순서, 주어진 문장, 요약 …).
9. Output one CSV-compatible feature table, a short method note, a data quality log, and a list of unavailable metrics. Use identical schema and rules across batches.
   - [v1.1] When the same rules run in two implementations (e.g., Python and a browser), test that both return identical values on the full corpus.

## Output schema
`item_id,exam_year,exam_type,question_number,question_type,word_count,sentence_count,mean_sentence_length_words,unique_word_count,type_token_ratio,mean_word_length_chars,long_word_ratio_7plus,flesch_reading_ease,incorrect_answer_rate,rate_unit,source_reference,warnings`

## Constraints
- No invented source, answer, official rate, readability score, or experimental outcome.
- Missing numeric values are `null`.
- For fewer than 2 sentences or very short passages, caution against overinterpreting readability and lexical diversity.
- Explain how each metric was computed and show at least one checkable intermediate calculation when requested.
- Do not leak the correct answer into text features intended to model passage difficulty.
- Distinguish observed features from causal explanations: correlation does not establish causation.
- [v1.1] When relating features to difficulty, compare against a model that uses item type alone; a feature that only separates item types is not evidence that the passage itself is harder.

## Final response format
1. Feature table in CSV-compatible Markdown table or CSV text.
2. Processing methods (sentence and word boundaries, optional tools).
3. Quality checks and warnings.
4. Interpretation limits and next recommended analysis step.
