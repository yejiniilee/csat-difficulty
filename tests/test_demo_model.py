"""The demo page's predictions (JS, from exported JSON) must equal scikit-learn's predictions."""
import json, subprocess, sys, tempfile
from pathlib import Path
import pandas as pd
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from model import TEXT_RULE, clf, reg

df = pd.read_csv(ROOT / "data/processed/item_features.csv")
rated = df[df.in_top15 == 1]
num = ["points"] + TEXT_RULE
c = clf("logit", ["item_type"], num).fit(df[["item_type"] + num], df.in_top15)
r = reg("ridge", ["item_type"], num).fit(rated[["item_type"] + num], rated.wrong_rate)
P = {json.loads(l)["item_id"]: json.loads(l) for l in open(ROOT / "data/private/passages.jsonl")}
items = [{"item_id": i, "passage": P[i]["passage"], "points": int(p), "item_type": t, "option_mean_words": float(o)}
         for i, p, t, o in df[["item_id", "points", "item_type", "option_mean_words"]].itertuples(index=False)]
with tempfile.TemporaryDirectory() as d:
    a, b = Path(d) / "a.json", Path(d) / "b.json"
    a.write_text(json.dumps(items))
    subprocess.run(["node", str(ROOT / "tests/demo_predict_node.js"), str(a), str(b)], check=True)
    js = json.loads(b.read_text())
pc = c.predict_proba(df[["item_type"] + num])[:, 1]
pr = r.predict(df[["item_type"] + num])
dp = max(abs(js[i]["pL"] - p) for i, p in zip(df.item_id, pc))
dr = max(abs(js[i]["rL"] - p) for i, p in zip(df.item_id, pr))
print(f"items={len(df)}  max|prob diff|={dp:.2e}  max|rate diff|={dr:.2e}")
sys.exit(0 if dp < 1e-9 and dr < 1e-9 else 1)
