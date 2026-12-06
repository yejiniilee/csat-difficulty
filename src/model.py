"""
Models and validation.

Task A  (all 672 reading items)   : classify whether an item enters the exam's EBSi wrong-rate TOP15
Task B  (356 items with a rate)   : regress the wrong-answer rate (%)

Feature sets
  TYPE : item type (one-hot) + points (2/3)
  TEXT : passage features (SKILL rules + frequency + syntax) + option length
  ALL  : TYPE + TEXT
Validation
  1. temporal hold-out: train 2020-2026 academic years, test the newest year 2027 (Jun/Sep/CSAT)
  2. leave-one-exam-out (24 folds) for a more stable estimate
Outputs go to results/.
"""
import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier, DummyRegressor
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import (brier_score_loss, mean_absolute_error, r2_score,
                             roc_auc_score)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
RES.mkdir(exist_ok=True)
SEED = 42

TEXT_RULE = ["word_count", "mean_sentence_length_words", "max_sentence_length_words",
             "type_token_ratio", "mattr_50", "mean_word_length_chars", "long_word_ratio_7plus",
             "syllables_per_word", "polysyllable_ratio_3plus", "flesch_reading_ease",
             "fk_grade_level", "mean_zipf", "rare_word_ratio_zipf_lt4",
             "subordinators_per_sentence", "option_mean_words"]
TEXT_SYN = ["dep_clauses_per_sentence", "mean_dependency_distance", "mean_parse_depth",
            "passive_sentence_ratio", "lexical_density"]
TEXT = TEXT_RULE + TEXT_SYN
TYPE_CAT, TYPE_NUM = ["item_type"], ["points"]

SETS = {
    "TYPE": (TYPE_CAT, TYPE_NUM),
    "TEXT": ([], TEXT),
    "ALL": (TYPE_CAT, TYPE_NUM + TEXT),
    "LITE": (TYPE_CAT, TYPE_NUM + TEXT_RULE),     # browser demo: no parser features
}


def prep(cat, num):
    tr = []
    if cat:
        tr.append(("cat", OneHotEncoder(handle_unknown="ignore"), cat))
    if num:
        tr.append(("num", StandardScaler(), num))
    return ColumnTransformer(tr)


def clf(kind, cat, num):
    if kind == "baseline":
        return DummyClassifier(strategy="prior")
    m = LogisticRegression(C=1.0, max_iter=2000) if kind == "logit" else \
        RandomForestClassifier(n_estimators=500, min_samples_leaf=5, random_state=SEED, n_jobs=-1)
    return Pipeline([("prep", prep(cat, num)), ("m", m)])


def reg(kind, cat, num):
    if kind == "baseline":
        return DummyRegressor(strategy="mean")
    m = Ridge(alpha=10.0) if kind == "ridge" else \
        RandomForestRegressor(n_estimators=500, min_samples_leaf=5, random_state=SEED, n_jobs=-1)
    return Pipeline([("prep", prep(cat, num)), ("m", m)])


def top_k_recall(df, score, k_frac=0.10):
    """Share of the truly hardest items (top 10% by wrong rate) that the model also ranks in its top 10%."""
    k = max(1, int(round(len(df) * k_frac)))
    truth = df.assign(_wr=df.wrong_rate.fillna(0)).nlargest(k, "_wr").index
    pred = df.assign(_s=score).nlargest(k, "_s").index
    return len(set(truth) & set(pred)) / k


def per_exam_top3(df, score):
    hits = []
    for _, g in df.assign(_s=score, _wr=df.wrong_rate.fillna(0)).groupby("exam_id"):
        hits.append(len(set(g.nlargest(3, "_wr").index) & set(g.nlargest(3, "_s").index)) / 3)
    return float(np.mean(hits))


def eval_cls(df_te, p):
    y = df_te.in_top15.values
    return {"auc": roc_auc_score(y, p) if len(set(y)) > 1 else np.nan,
            "brier": brier_score_loss(y, p),
            "acc": float(((p >= 0.5).astype(int) == y).mean()),
            "top10pct_recall": top_k_recall(df_te, p),
            "exam_top3_hit": per_exam_top3(df_te, p)}


def eval_reg(df_te, yhat):
    y = df_te.wrong_rate.values
    return {"mae": mean_absolute_error(y, yhat), "r2": r2_score(y, yhat),
            "spearman": spearmanr(y, yhat)[0] if np.std(yhat) > 0 else np.nan}


def run():
    df = pd.read_csv(ROOT / "data/processed/item_features.csv")
    df.index = range(len(df))
    rated = df[df.in_top15 == 1].copy()
    rows = []
    preds_holdout = {}

    # ---------------- 1. temporal hold-out
    tr, te = df[df.academic_year <= 2026], df[df.academic_year == 2027]
    rtr, rte = rated[rated.academic_year <= 2026], rated[rated.academic_year == 2027]
    for name, (cat, num) in [("BASELINE", ([], []))] + list(SETS.items()):
        for kind in (["baseline"] if name == "BASELINE" else ["logit", "rf"]):
            m = clf(kind, cat, num)
            X = tr[cat + num] if name != "BASELINE" else np.zeros((len(tr), 1))
            Xt = te[cat + num] if name != "BASELINE" else np.zeros((len(te), 1))
            m.fit(X, tr.in_top15)
            p = m.predict_proba(Xt)[:, 1]
            preds_holdout[f"cls_{name}_{kind}"] = p
            rows.append({"validation": "holdout_2027", "task": "A_top15", "features": name, "model": kind,
                         "n_train": len(tr), "n_test": len(te), **eval_cls(te, p)})
        for kind in (["baseline"] if name == "BASELINE" else ["ridge", "rf"]):
            m = reg(kind, cat, num)
            X = rtr[cat + num] if name != "BASELINE" else np.zeros((len(rtr), 1))
            Xt = rte[cat + num] if name != "BASELINE" else np.zeros((len(rte), 1))
            m.fit(X, rtr.wrong_rate)
            yhat = m.predict(Xt)
            preds_holdout[f"reg_{name}_{kind}"] = yhat
            rows.append({"validation": "holdout_2027", "task": "B_wrong_rate", "features": name, "model": kind,
                         "n_train": len(rtr), "n_test": len(rte), **eval_reg(rte, yhat)})

    # ---------------- 2. leave-one-exam-out
    exams = sorted(df.exam_id.unique())
    for name, (cat, num) in [("BASELINE", ([], []))] + list(SETS.items()):
        kinds_c = ["baseline"] if name == "BASELINE" else ["logit", "rf"]
        kinds_r = ["baseline"] if name == "BASELINE" else ["ridge", "rf"]
        for kind in kinds_c:
            p = pd.Series(np.nan, index=df.index)
            for e in exams:
                trn, tst = df[df.exam_id != e], df[df.exam_id == e]
                m = clf(kind, cat, num)
                m.fit(trn[cat + num] if name != "BASELINE" else np.zeros((len(trn), 1)), trn.in_top15)
                p[tst.index] = m.predict_proba(tst[cat + num] if name != "BASELINE" else np.zeros((len(tst), 1)))[:, 1]
            rows.append({"validation": "leave_one_exam_out", "task": "A_top15", "features": name, "model": kind,
                         "n_train": len(df) - 28, "n_test": len(df), **eval_cls(df, p.values)})
            if name in ("ALL", "TYPE", "TEXT", "LITE"):
                df[f"loeo_p_{name}_{kind}"] = p
        for kind in kinds_r:
            yhat = pd.Series(np.nan, index=rated.index)
            for e in exams:
                trn, tst = rated[rated.exam_id != e], rated[rated.exam_id == e]
                if len(tst) == 0:
                    continue
                m = reg(kind, cat, num)
                m.fit(trn[cat + num] if name != "BASELINE" else np.zeros((len(trn), 1)), trn.wrong_rate)
                yhat[tst.index] = m.predict(tst[cat + num] if name != "BASELINE" else np.zeros((len(tst), 1)))
            r = eval_reg(rated, yhat.values)
            # within-exam ranking quality
            sp = [spearmanr(g.wrong_rate, yhat[g.index])[0] for _, g in rated.groupby("exam_id") if yhat[g.index].std() > 0]
            r["within_exam_spearman"] = float(np.nanmean(sp)) if sp else np.nan
            rows.append({"validation": "leave_one_exam_out", "task": "B_wrong_rate", "features": name, "model": kind,
                         "n_train": len(rated) - 15, "n_test": len(rated), **r})
            if name in ("ALL", "TYPE", "TEXT", "LITE"):
                rated[f"loeo_yhat_{name}_{kind}"] = yhat

    res = pd.DataFrame(rows)
    res.to_csv(RES / "model_comparison.csv", index=False)

    # ---------------- 3. hold-out item-level predictions (for qualitative review)
    hold = te[["item_id", "exam_id", "item_no", "item_type", "points", "in_top15", "wrong_rate"]].copy()
    for k in ["cls_TYPE_logit", "cls_ALL_logit", "cls_LITE_logit", "cls_ALL_rf"]:
        hold[k] = preds_holdout[k]
    hold.to_csv(RES / "holdout_2027_predictions.csv", index=False)
    df.to_csv(RES / "loeo_predictions_items.csv", index=False)
    rated.to_csv(RES / "loeo_predictions_rated.csv", index=False)
    return res


if __name__ == "__main__":
    res = run()
    pd.set_option("display.width", 250)
    cols_a = ["validation", "features", "model", "auc", "brier", "acc", "top10pct_recall", "exam_top3_hit"]
    cols_b = ["validation", "features", "model", "mae", "r2", "spearman", "within_exam_spearman"]
    print(res[res.task == "A_top15"][cols_a].round(3).to_string(index=False))
    print(res[res.task == "B_wrong_rate"][cols_b].round(3).to_string(index=False))
