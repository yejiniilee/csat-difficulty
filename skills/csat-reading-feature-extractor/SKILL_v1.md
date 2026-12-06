---
name: csat-reading-feature-extractor
description: Extract reproducible linguistic and structural features from Korean CSAT English reading passages and question metadata, generating machine-readable feature tables for difficulty and incorrect-answer-rate analysis.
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
2. Normalize whitespace and line breaks without changing words, punctuation, or spelling. Log every correction of extraction errors; do not silently rewrite.
3. Segment sentences using terminal punctuation, with caution for abbreviations, initials, decimals, and quoted text. Report ambiguous segmentation.
4. Tokenize words using a consistent documented rule: English alphabetic tokens including internal apostrophes; hyphenated expressions split into component tokens. Record tokenization rule and count.
5. Calculate: `word_count`, `sentence_count`, `mean_sentence_length_words`, `unique_word_count`, `type_token_ratio`, `mean_word_length_chars`, `long_word_ratio_7plus`, and `question_type` if provided. Use null for undefined ratios.
6. Calculate Flesch Reading Ease only if a reliable syllable-counting tool is available. State tool/version and formula: 206.835 - 1.015*(words/sentences) - 84.6*(syllables/words). Otherwise output null and state why. Do not fabricate CEFR levels, syntactic parse complexity, or vocabulary frequency statistics without an explicit validated resource.
7. Never derive `incorrect_answer_rate` from the passage. Join it only from a supplied source using `item_id`, verifying uniqueness, denominator, year, exam and item mapping. Record whether values are percentages (0–100) or proportions (0–1).
8. Check duplicates, missing values, sentence-count anomalies, and impossible ranges. Separate extraction warnings from numeric results.
9. Output one CSV-compatible feature table, a short method note, a data quality log, and a list of unavailable metrics. Use identical schema and rules across batches.

## Output schema
`item_id,exam_year,exam_type,question_number,question_type,word_count,sentence_count,mean_sentence_length_words,unique_word_count,type_token_ratio,mean_word_length_chars,long_word_ratio_7plus,flesch_reading_ease,incorrect_answer_rate,rate_unit,source_reference,warnings`

## Constraints
- No invented source, answer, official rate, readability score, or experimental outcome.
- Missing numeric values are `null`.
- For fewer than 2 sentences or very short passages, caution against overinterpreting readability and lexical diversity.
- Explain how each metric was computed and show at least one checkable intermediate calculation when requested.
- Do not leak the correct answer into text features intended to model passage difficulty.
- Distinguish observed features from causal explanations: correlation does not establish causation.

## Final response format
1. Feature table in CSV-compatible Markdown table or CSV text.
2. Processing methods (sentence and word boundaries, optional tools).
3. Quality checks and warnings.
4. Interpretation limits and next recommended analysis step.
