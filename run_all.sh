#!/usr/bin/env bash
# Reproduce every number in the report. Usage: bash run_all.sh <folder with the 24 KICE PDFs/zips>
set -euo pipefail
PDF_DIR="${1:?usage: bash run_all.sh <pdf folder>}"
python src/unzip_kice.py "$PDF_DIR"                                # 2020-2023 CSAT come as zip
python src/extract_pdf.py "$PDF_DIR" data/private/passages.jsonl   # 672 items, warnings 0
python src/build_dataset.py                                         # data/processed/item_features.csv
python src/model.py                                                 # results/model_comparison.csv
python src/stats.py                                                 # results/*.csv quoted in the report
python src/figures.py                                               # results/figures/*.png
python src/export_demo_model.py                                     # demo/data/*.json
python tests/test_parity.py data/private/passages.jsonl             # Python == JavaScript features
python tests/test_demo_model.py                                     # demo predictions == scikit-learn
python tests/crosscheck_pdfplumber.py "$PDF_DIR"                    # independent extractor check
