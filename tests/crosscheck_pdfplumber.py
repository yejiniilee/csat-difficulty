"""Independent check of passage extraction: every passage should be found, in order,
in text that pdfplumber (a different PDF library) extracts column by column."""
import glob, json, random, sys
from pathlib import Path
import fitz, pdfplumber
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from features import tokenize
from extract_pdf import exam_id_from_cover

def column_text(path):
    out = []
    with pdfplumber.open(path) as pdf:
        doc = fitz.open(path)
        for i, pg in enumerate(pdf.pages):
            t = doc[i].get_text()
            if "짝수형" in t and "홀수형" not in t:
                continue
            w = pg.width
            for box in [(0, 0, w / 2, pg.height), (w / 2, 0, w, pg.height)]:
                out.append(pg.crop(box).extract_text() or "")
    return " ".join(tokenize(" ".join(out))).lower()

def main(pdf_dir, n=None, seed=7):
    items = [json.loads(l) for l in open(ROOT / "data/private/passages.jsonl")]
    idmap = {}
    for p in glob.glob(f"{pdf_dir}/**/*.pdf", recursive=True):
        c = fitz.open(p)[0].get_text()
        if "대본" in c[:200]:
            continue
        e, _ = exam_id_from_cover(c)
        if e and "홀수형" in c or (e and "짝수형" not in c):
            idmap.setdefault(e, p)
    if n:
        random.seed(seed); items = random.sample(items, n)
    cache, ok, bad, cover = {}, 0, [], []
    for it in items:
        p = idmap[it["exam_id"]]
        if p not in cache:
            cache[p] = column_text(p)
        ref = cache[p]
        toks = [t.lower() for t in tokenize(it["passage"])]
        # share of 6-token windows (step 6) found in the independent text
        wins = [" ".join(toks[i:i + 6]) for i in range(0, max(1, len(toks) - 5), 6)]
        found = sum(w in ref for w in wins) / len(wins)
        cover.append(found)
        if found >= 0.9: ok += 1
        else: bad.append((it["item_id"], round(found, 2)))
    print(f"items={len(items)}  >=90% windows found: {ok}  mean coverage={sum(cover)/len(cover):.3f}")
    print("lowest:", sorted(bad, key=lambda x: x[1])[:12])

if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else None)
