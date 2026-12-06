"""
Join passage features with EBSi wrong-answer rates.

in : data/private/passages.jsonl          (extracted text, not committed)
     data/processed/wrong_rate_top15.csv  (EBSi TOP15)
out: data/processed/item_features.csv     (one row per reading item 18-45; no passage text)
     data/processed/data_quality_log.csv
"""
import json
import re
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from features import extract, tokenize  # noqa: E402

HANGUL = re.compile(r"[가-힣]")


def option_features(opts: list[str], item_type: str) -> dict:
    if not opts or item_type in ("order", "long_order"):
        return {"option_lang": "none", "option_mean_words": 0.0}
    blob = " ".join(opts)
    if HANGUL.search(blob):
        return {"option_lang": "ko", "option_mean_words": 0.0}
    return {"option_lang": "en", "option_mean_words": len(tokenize(blob)) / 5}


def main():
    items = [json.loads(l) for l in open(ROOT / "data/private/passages.jsonl")]
    cache, rows = {}, []
    for it in items:
        key = it["passage"]
        if key not in cache:                      # 41-42 and 43-45 share a passage
            cache[key] = extract(key, with_syntax=True)
        f = dict(cache[key])
        exam_id = it["exam_id"]
        year, kind = exam_id.split("_")
        row = {
            "item_id": it["item_id"], "exam_id": exam_id, "academic_year": int(year),
            "exam_type": {"CSAT": "수능", "M06": "6월모평", "M09": "9월모평"}[kind],
            "item_no": it["item_no"], "item_type": it["item_type"], "type_group": it["type_group"],
            "points": it["points"], "shared_passage": it["item_no"] >= 41,
        }
        row.update(option_features(it["options"], it["item_type"]))
        row.update(f)
        rows.append(row)
    df = pd.DataFrame(rows)

    wall = pd.read_csv(ROOT / "data/processed/wrong_rate_top15.csv")
    w = wall[wall.item_no >= 18][["item_id", "wrong_rate", "rank"]]
    df = df.merge(w, on="item_id", how="left")
    df["in_top15"] = df.wrong_rate.notna().astype(int)
    df["rate_unit"] = "percent_0_100"
    df = df.sort_values("item_id").reset_index(drop=True)   # row order independent of PDF file names

    # quality log (SKILL step 8)
    log = []
    dup = df.item_id.duplicated().sum()
    log.append(("duplicate item_id", int(dup)))
    log.append(("items", len(df)))
    log.append(("exams", df.exam_id.nunique()))
    per_exam = df.groupby("exam_id").size()
    log.append(("exams without 28 items", int((per_exam != 28).sum())))
    log.append(("items with wrong_rate (TOP15, reading)", int(df.in_top15.sum())))
    log.append(("EBSi reading items not matched to a PDF item", int(len(set(w.item_id) - set(df.item_id)))))
    log.append(("wrong_rate outside 0-100", int(((df.wrong_rate < 0) | (df.wrong_rate > 100)).sum())))
    correct = wall.apply(lambda r: r[f"opt{int(r.answer)}"], axis=1)
    log.append(("EBSi rows where wrong_rate != 100 - share choosing the answer (>0.15)",
                int(((100 - correct - wall.wrong_rate).abs() > 0.15).sum())))
    log.append(("EBSi exams without exactly 15 rows", int((wall.groupby("exam_id").size() != 15).sum())))
    pts = wall[wall.item_no >= 18][["item_id", "points"]].merge(df[["item_id", "points"]], on="item_id", suffixes=("_ebsi", "_pdf"))
    log.append(("points: PDF [3점] mark agrees with EBSi (of rated items)", f"{int((pts.points_ebsi == pts.points_pdf).sum())}/{len(pts)}"))
    log.append(("passages with < 2 sentences", int((df.sentence_count < 2).sum())))
    log.append(("words not in CMU dict (heuristic syllables), total", int(df.syllable_source_heuristic.sum())))
    for name, v in log:
        print(f"{name}: {v}")
    pd.DataFrame(log, columns=["check", "value"]).to_csv(ROOT / "data/processed/data_quality_log.csv", index=False)
    df.to_csv(ROOT / "data/processed/item_features.csv", index=False)
    print(df.shape)


if __name__ == "__main__":
    main()
