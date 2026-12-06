"""Check that the browser demo (demo/features.js) computes exactly what src/features.py computes.
usage: python tests/test_parity.py [passages.jsonl]   (default: built-in samples)"""
import json, subprocess, sys, tempfile
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from features import rule_features

SAMPLES = {
    "s1": "The radiocarbon method, developed in the mid-1800s by Dr. Smith (U.S.), uses carbon-14. It's well-known! Mr. Kim said, \"Peak-only service fails.\" The company's 14 trains ran.",
    "s2": "Clocks — like most machines — repeat. J. K. Rowling wrote it, e.g. in 1997. Why? Because: it works...",
    "s3": "",
}

def load(path):
    if not path:
        return SAMPLES
    texts = {}
    for line in open(path):
        r = json.loads(line)
        texts[r["item_id"]] = r["passage"]
    return texts

def main():
    texts = load(sys.argv[1] if len(sys.argv) > 1 else None)
    with tempfile.TemporaryDirectory() as d:
        inp, out = Path(d) / "in.json", Path(d) / "out.json"
        inp.write_text(json.dumps(texts))
        subprocess.run(["node", str(ROOT / "tests" / "parity_node.js"), str(inp), str(out)], check=True)
        js = json.loads(out.read_text())
    n_items = n_fields = bad = 0
    worst = 0.0
    for k, t in texts.items():
        py = rule_features(t)
        py.pop("syllable_source_heuristic", None)
        n_items += 1
        for f, v in py.items():
            n_fields += 1
            w = js[k].get(f)
            if v is None or w is None:
                ok = v is None and w is None
            else:
                diff = abs(v - w); worst = max(worst, diff); ok = diff <= 1e-9
            if not ok:
                bad += 1
                if bad <= 10:
                    print("MISMATCH", k, f, v, w)
    print(f"items={n_items} fields={n_fields} mismatches={bad} max_abs_diff={worst:.2e}")
    return bad

if __name__ == "__main__":
    sys.exit(1 if main() else 0)
