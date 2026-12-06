"""Train the final demo models on all 24 exams and export them (and reference data) as JSON for demo/."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from model import TEXT_RULE, clf, reg  # noqa: E402
from extract_pdf import ITEM_TYPES  # noqa: E402
from figures import TYPE_KO  # noqa: E402

OUT = ROOT / "demo" / "data"
OUT.mkdir(parents=True, exist_ok=True)


def export_pipe(pipe, num):
    pre, m = pipe.named_steps["prep"], pipe.named_steps["m"]
    cats = list(pre.named_transformers_["cat"].categories_[0])
    sc = pre.named_transformers_["num"]
    coef = (m.coef_[0] if m.coef_.ndim == 2 else m.coef_).tolist()
    icpt = float(m.intercept_[0] if np.ndim(m.intercept_) else m.intercept_)
    return {"categories": cats, "numeric": num, "mean": sc.mean_.tolist(), "scale": sc.scale_.tolist(),
            "coef": coef, "intercept": icpt}


def main():
    df = pd.read_csv(ROOT / "data/processed/item_features.csv")
    rated = df[df.in_top15 == 1]
    models = {}
    for name, num in [("TYPE", ["points"]), ("LITE", ["points"] + TEXT_RULE)]:
        c = clf("logit", ["item_type"], num).fit(df[["item_type"] + num], df.in_top15)
        r = reg("ridge", ["item_type"], num).fit(rated[["item_type"] + num], rated.wrong_rate)
        models[name] = {"cls": export_pipe(c, num), "reg": export_pipe(r, num)}
        # self-check: recompute one prediction by hand
        x = df.iloc[0]
        p = models[name]["cls"]
        z = p["intercept"] + sum(p["coef"][i] for i, k in enumerate(p["categories"]) if k == x.item_type)
        z += sum(p["coef"][len(p["categories"]) + j] * (x[f] - p["mean"][j]) / p["scale"][j] for j, f in enumerate(num))
        assert abs(1 / (1 + np.exp(-z)) - c.predict_proba(df[["item_type"] + num].iloc[[0]])[0, 1]) < 1e-9

    res = pd.read_csv(ROOT / "results/model_comparison.csv")
    loeo = res[res.validation == "leave_one_exam_out"]
    def pick(task, feat, model, col):
        return float(loeo[(loeo.task == task) & (loeo.features == feat) & (loeo.model == model)][col].iloc[0])
    metrics = {
        "auc": {k: pick("A_top15", k, "baseline" if k == "BASELINE" else "logit", "auc") for k in ["BASELINE", "TEXT", "TYPE", "LITE"]},
        "mae": {k: pick("B_wrong_rate", k, "baseline" if k == "BASELINE" else "ridge", "mae") for k in ["BASELINE", "TEXT", "TYPE", "LITE"]},
        "r2": {k: pick("B_wrong_rate", k, "baseline" if k == "BASELINE" else "ridge", "r2") for k in ["BASELINE", "TEXT", "TYPE", "LITE"]},
    }

    # reference distributions: unique passages per item type
    u = df.drop_duplicates(["exam_id", "item_type", "word_count", "flesch_reading_ease"])
    ref = {t: {f: sorted(round(v, 6) for v in g[f].tolist()) for f in TEXT_RULE} for t, g in u.groupby("item_type")}
    stats = {}
    for no, (t, grp) in ITEM_TYPES.items():
        g = df[df.item_no == no]
        stats[no] = {"type": t, "type_ko": TYPE_KO[t], "group": grp, "top15_share": float(g.in_top15.mean()),
                     "mean_wrong_rate": None if g.wrong_rate.isna().all() else float(g.wrong_rate.mean()),
                     "n_rated": int(g.wrong_rate.notna().sum()), "points3_share": float((g.points == 3).mean()),
                     "median_option_words": float(g.option_mean_words.median())}
    json.dump({"models": models, "metrics": metrics, "items": stats, "n_items": len(df), "n_rated": len(rated),
               "n_exams": int(df.exam_id.nunique())}, open(OUT / "model.json", "w"), ensure_ascii=False)
    json.dump(ref, open(OUT / "reference.json", "w"), separators=(",", ":"))
    lex = ROOT / "data" / "lexicon"
    zipf = {}
    for line in (lex / "zipf_en_top60k.tsv").read_text().splitlines()[1:]:
        w, z = line.split("\t"); zipf[w] = float(z)
    json.dump({"SYL_EXC": json.loads((lex / "syllable_exceptions_cmu.json").read_text()),
               "SYL_PROJECT": json.loads((lex / "syllable_corrections_project.json").read_text()),
               "ZIPF": zipf}, open(OUT / "lexicon.json", "w"), separators=(",", ":"))
    for f in OUT.iterdir():
        print(f.name, f.stat().st_size)
    print(json.dumps(metrics, indent=1))


if __name__ == "__main__":
    main()
