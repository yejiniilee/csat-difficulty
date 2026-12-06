"""Descriptive statistics quoted in the report (sections 4.1, 4.3-4.5): writes results/*.csv."""
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
TEXT = ["word_count", "mean_sentence_length_words", "max_sentence_length_words", "type_token_ratio", "mattr_50",
        "mean_word_length_chars", "long_word_ratio_7plus", "syllables_per_word", "polysyllable_ratio_3plus",
        "flesch_reading_ease", "fk_grade_level", "mean_zipf", "rare_word_ratio_zipf_lt4",
        "subordinators_per_sentence", "option_mean_words", "dep_clauses_per_sentence",
        "mean_dependency_distance", "mean_parse_depth", "passive_sentence_ratio", "lexical_density"]


def main():
    df = pd.read_csv(ROOT / "data/processed/item_features.csv")
    rated = df[df.in_top15 == 1].copy()

    # 4.1 by item number
    by_no = df.groupby("item_no").agg(item_type=("item_type", "first"), top15_share=("in_top15", "mean"),
                                      mean_wrong_rate_top15=("wrong_rate", "mean"), n_rated=("wrong_rate", "count"),
                                      points3_share=("points", lambda s: (s == 3).mean()))
    by_no.to_csv(RES / "by_item_number.csv")
    print(rated.groupby("points").wrong_rate.mean().round(1).rename("mean wrong rate by points").to_string())

    # 4.3 within-type correlations (feature and wrong rate both minus their item-type mean)
    rows = []
    for f in TEXT + ["points"]:
        r_all, p_all = spearmanr(rated[f], rated.wrong_rate)
        fr = rated[f] - rated.groupby("item_type")[f].transform("mean")
        wr = rated.wrong_rate - rated.groupby("item_type").wrong_rate.transform("mean")
        r_w, p_w = spearmanr(fr, wr)
        r_c, p_c = spearmanr(df[f], df.in_top15)
        rows.append({"feature": f, "rho_wrong_rate_top15": r_all, "p": p_all, "rho_within_type": r_w,
                     "p_within_type": p_w, "rho_in_top15_all_items": r_c, "p_in_top15": p_c})
    corr = pd.DataFrame(rows)
    corr.to_csv(RES / "correlations.csv", index=False)
    print("max |rho| within type, text features:", corr[corr.feature != "points"].rho_within_type.abs().max().round(3))

    # 4.5 exploratory, by type group
    groups = {"blank": (31, 32, 33, 34), "order": (36, 37), "insertion": (38, 39), "grammar_vocab": (29, 30),
              "implication_topic_title": (21, 23, 24)}
    out = []
    for g, nos in groups.items():
        s = rated[rated.item_no.isin(nos)]
        for f in TEXT + ["points", "item_no"]:
            if s[f].std() == 0:
                continue
            r, p = spearmanr(s[f], s.wrong_rate)
            out.append({"group": g, "n": len(s), "feature": f, "rho": r, "p": p})
    pd.DataFrame(out).to_csv(RES / "correlations_by_type_group.csv", index=False)

    # 4.3 type-group medians of passage features (unique passages)
    u = df.drop_duplicates(["exam_id", "word_count", "flesch_reading_ease"])
    med = u.groupby("type_group")[["flesch_reading_ease", "word_count", "subordinators_per_sentence"]].median()
    med["top15_share"] = df.groupby("type_group").in_top15.mean()
    med.to_csv(RES / "type_group_medians.csv")

    # 4.4 exam-level summary and trend tests
    e = u.groupby(["exam_id", "academic_year", "exam_type"])[
        ["word_count", "mean_sentence_length_words", "flesch_reading_ease", "rare_word_ratio_zipf_lt4",
         "dep_clauses_per_sentence", "long_word_ratio_7plus"]].mean().reset_index()
    e = e.merge(df.groupby("exam_id").wrong_rate.mean().rename("top15_mean_wr"), on="exam_id")
    e.to_csv(RES / "exam_level_summary.csv", index=False)
    trend = [{"measure": c, "rho_vs_academic_year": spearmanr(e.academic_year, e[c])[0],
              "p": spearmanr(e.academic_year, e[c])[1]} for c in e.columns[3:]]
    pd.DataFrame(trend).to_csv(RES / "trend_tests.csv", index=False)
    print(e.groupby("academic_year")[["word_count", "top15_mean_wr"]].mean().round(1).T.to_string())
    print(pd.DataFrame(trend).round(3).to_string(index=False))


def within_type_z_experiment():
    """Section 4.3: re-fit the wrong-rate ridge with text features standardised within item type
    (type means/sds from the training exams only), leave-one-exam-out."""
    import sys
    sys.path.insert(0, str(ROOT / "src"))
    from model import TEXT as MTEXT, reg, eval_reg
    df = pd.read_csv(ROOT / "data/processed/item_features.csv")
    rated = df[df.in_top15 == 1].copy()
    out = []
    for name, ztext in [("TYPE (reference)", []), ("TYPE + TEXT z-scored within type", MTEXT)]:
        yhat = pd.Series(np.nan, index=rated.index)
        for e in sorted(df.exam_id.unique()):
            trn, tst = rated[rated.exam_id != e].copy(), rated[rated.exam_id == e].copy()
            if not len(tst):
                continue
            allt = df[df.exam_id != e]
            for c in ztext:
                mu = allt.groupby("item_type")[c].mean()
                sd = allt.groupby("item_type")[c].std().replace(0, 1)
                for d in (trn, tst):
                    d[c + "_z"] = (d[c] - d.item_type.map(mu)) / d.item_type.map(sd)
            num = ["points"] + [c + "_z" for c in ztext]
            m = reg("ridge", ["item_type"], num).fit(trn[["item_type"] + num], trn.wrong_rate)
            yhat[tst.index] = m.predict(tst[["item_type"] + num])
        out.append({"model": name, **eval_reg(rated, yhat.values)})
    res = pd.DataFrame(out)
    res.to_csv(RES / "within_type_z_experiment.csv", index=False)
    print(res.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
    within_type_z_experiment()
