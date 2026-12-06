"""
Extract reading items 18-45 from KICE English answer-sheet PDFs (CSAT / June & September mock).

Output (data/private/passages.jsonl, NOT committed: copyrighted text) one line per item:
  item_id, exam_id, item_no, item_type, stem, points, passage, options, warnings
and data/processed/extraction_log.csv (committed: counts and warnings only).

Layout: A3-like pages with two columns. Each item starts with "NN." at the column's
left margin; grouped items start with "[41～42]" / "[43～45]" headers.
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import fitz  # PyMuPDF

ROOT = Path(__file__).resolve().parents[1]

HANGUL = re.compile(r"[가-힣]")
CIRCLED = "①②③④⑤"
ITEM_START = re.compile(r"^(\d{1,2})\s*\.\s*(.*)$")
GROUP_START = re.compile(r"^\[\s*(\d{2})\s*[～~∼\-–]\s*(\d{2})\s*\]\s*(.*)$")
NOISE = re.compile(r"(이 문제지에 관한 저작권|홀수형|짝수형|^영어\s*영역$|^\d{1,2}$|^\d+\s+\d+$|확인 사항|답안지의 해당란|^\(\s*\d+\s*\)$)")

ITEM_TYPES = {
    18: ("purpose", "대의"), 19: ("mood", "대의"), 20: ("claim", "대의"),
    21: ("implication", "함축"), 22: ("gist", "대의"), 23: ("topic", "대의"),
    24: ("title", "대의"), 25: ("graph", "세부"), 26: ("detail_bio", "세부"),
    27: ("notice", "세부"), 28: ("notice", "세부"), 29: ("grammar", "어법어휘"),
    30: ("vocabulary", "어법어휘"), 31: ("blank", "빈칸"), 32: ("blank", "빈칸"),
    33: ("blank", "빈칸"), 34: ("blank", "빈칸"), 35: ("irrelevant", "간접쓰기"),
    36: ("order", "간접쓰기"), 37: ("order", "간접쓰기"), 38: ("insertion", "간접쓰기"),
    39: ("insertion", "간접쓰기"), 40: ("summary", "요약"), 41: ("long_title", "장문"),
    42: ("long_vocab", "장문"), 43: ("long_order", "장문"), 44: ("long_reference", "장문"),
    45: ("long_detail", "장문"),
}
# stem keywords used to double-check the number -> type mapping
STEM_CHECK = {
    "purpose": "목적", "mood": "심경", "claim": "주장", "implication": "의미",
    "gist": "요지", "topic": "주제", "title": "제목", "graph": "표",
    "detail_bio": "일치", "notice": "내용과", "grammar": "어법", "vocabulary": "쓰임|낱말",
    "blank": "빈칸", "irrelevant": "관계 없는", "order": "순서", "insertion": "주어진 문장",
    "summary": "요약", "long_title": "제목", "long_vocab": "쓰임", "long_order": "순서",
    "long_reference": "가리키는", "long_detail": "윗글",
}
EMBEDDED_OPTIONS = {25, 29, 30, 35, 38, 39}


def exam_id_from_cover(text: str) -> tuple[str | None, str]:
    t = re.sub(r"\s+", "", text)
    m = re.search(r"(20\d\d)학년도대학수학능력시험(6월|9월)?모의평가", t)
    if m:
        return f"{m.group(1)}_M{'06' if m.group(2) == '6월' else '09'}", "mock"
    m = re.search(r"(20\d\d)학년도대학수학능력시험", t)
    if m:
        return f"{m.group(1)}_CSAT", "csat"
    return None, ""


def page_lines(page) -> list[dict]:
    """Lines of one page, left column then right column, top to bottom."""
    W, H = page.rect.width, page.rect.height
    mid = W / 2
    out = []
    for b in page.get_text("dict")["blocks"]:
        for l in b.get("lines", []):
            spans = [s for s in l["spans"] if s["text"].strip()]
            if not spans:
                continue
            text = "".join(s["text"] for s in l["spans"]).strip()
            x0, y0, x1, y1 = l["bbox"]
            if y0 < H * 0.06 or y1 > H * 0.965:
                continue                     # running header / footer
            if NOISE.search(text):
                continue
            out.append({"text": text, "x0": x0, "y0": y0, "col": 0 if x0 < mid - 5 else 1,
                        "size": max(s["size"] for s in spans)})
    # merge fragments on the same baseline within a column
    out.sort(key=lambda d: (d["col"], round(d["y0"] / 2.5), d["x0"]))
    merged = []
    for d in out:
        if merged and merged[-1]["col"] == d["col"] and abs(merged[-1]["y0"] - d["y0"]) < 2.5:
            merged[-1]["text"] += " " + d["text"]
        else:
            merged.append(dict(d))
    return merged


def is_korean(line: str) -> bool:
    letters = re.findall(r"[A-Za-z가-힣]", line)
    return bool(letters) and sum(1 for c in letters if HANGUL.match(c)) / len(letters) > 0.3


def is_arrow(line: str) -> bool:
    t = line.strip()
    return len(t) <= 3 and (bool(re.search(r"[\ue000-\uf8ff\U000f0000-\U000ffffd↓⇩⬇]", t)))


def clean_passage(lines: list[str]) -> str:
    text = ""
    for ln in lines:
        if text.endswith("-") and ln[:1].islower():
            text += ln                        # keep compound hyphen, join line
        else:
            text += (" " if text else "") + ln
    text = re.sub(r"\(\s*[①②③④⑤]\s*\)", " ", text)      # insertion slots
    text = re.sub(r"[①②③④⑤]", " ", text)                 # underlined option marks
    text = re.sub(r"\(\s*[a-eA-D]\s*\)", " ", text)       # (a)..(e), (A)..(D)
    text = re.sub(r"\[\s*3\s*점\s*\]", " ", text)
    text = re.sub(r"_{2,}", " ", text)
    text = HANGUL.sub("", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def parse_options(lines: list[str]) -> list[str]:
    blob = " ".join(lines)
    parts = re.split(r"([①②③④⑤])", blob)
    opts, cur = [], None
    for p in parts:
        if p and p in CIRCLED:
            if cur is not None:
                opts.append(cur.strip())
            cur = ""
        elif cur is not None:
            cur += p
    if cur is not None:
        opts.append(cur.strip())
    return [re.sub(r"\s+", " ", o) for o in opts]


def split_item(no: int, lines: list[str], group_stem: str | None = None) -> dict:
    warn = []
    stem, i = [], 0
    if group_stem is not None:          # [31~34], [36~37], [38~39]: the instruction is shared
        stem = [group_stem]
    else:                               # stem: leading Korean lines (may wrap)
        while i < len(lines) and (HANGUL.search(lines[i]) or not stem) and not lines[i].startswith(("①",)):
            stem.append(lines[i]); i += 1
            if re.search(r"(\?|시오\.)\s*(\[\s*3\s*점\s*\])?\s*$", stem[-1]):
                break
    body = lines[i:]
    # drop footnotes (*word: 뜻) and Korean-only lines
    kept = []
    for ln in body:
        if ln.lstrip().startswith(("*", "＊", "※")):
            continue
        kept.append(ln)
    if no in EMBEDDED_OPTIONS:
        passage_lines, option_lines = [l for l in kept if not is_korean(l)], []
        if no == 25:
            k = next((j for j, l in enumerate(passage_lines)
                      if re.match(r"^(①\s*)?(The|This|These|Above)\b.*(graph|table|chart|figure)", l)), None)
            if k is None:
                warn.append("graph_intro_not_found")
            else:
                passage_lines = passage_lines[k:]
    elif no == 40 and any(is_arrow(l) for l in kept):
        a = next(j for j, l in enumerate(kept) if is_arrow(l))
        passage_lines = [l for l in kept[:a] if not is_korean(l)]
        option_lines = [l for l in kept[a + 1:] if "①" in l or "②" in l or "③" in l or "④" in l or "⑤" in l]
    else:
        k = next((j for j, l in enumerate(kept) if l.lstrip().startswith("①")), len(kept))
        passage_lines, option_lines = kept[:k], kept[k:]
        if no == 40:
            a = next((j for j, l in enumerate(passage_lines) if is_arrow(l)), None)
            if a is not None:
                passage_lines = passage_lines[:a]
            else:
                warn.append("summary_arrow_not_found")
        passage_lines = [l for l in passage_lines if not is_korean(l)]
    stem_text = re.sub(r"\s+", " ", " ".join(stem))
    return {
        "stem": stem_text,
        "points": 3 if re.search(r"\[\s*3\s*점\s*\]", " ".join(lines) + " " + (stem_text if group_stem is None else "")) else 2,
        "passage": clean_passage(passage_lines),
        "options": parse_options(option_lines) if option_lines else [],
        "warnings": warn,
    }


def extract_pdf(path: Path) -> tuple[str | None, list[dict]]:
    doc = fitz.open(path)
    cover = doc[0].get_text()
    if "대본" in cover[:200]:
        return None, []                    # listening script, not the booklet
    exam_id, _ = exam_id_from_cover(cover)
    if exam_id is None:
        return None, []
    kinds = [("odd" if "홀수형" in pg.get_text() else "") + ("even" if "짝수형" in pg.get_text() else "") for pg in doc]
    if any(k == "odd" for k in kinds):
        use = [i for i, k in enumerate(kinds) if k != "even"]   # odd booklet only
        if kinds[-1] == "even" and "odd" in kinds:
            use = [i for i in use if i < kinds.index("even")]
    elif all(k == "even" for k in kinds):
        return exam_id + "_EVEN", []
    else:
        use = list(range(len(doc)))
    stream = []
    for pno in use:
        page = doc[pno]
        for d in page_lines(page):
            d["page"] = pno + 1
            stream.append(d)
    # locate item / group starts (numbers must increase)
    starts, expect = [], 18
    for idx, d in enumerate(stream):
        g = GROUP_START.match(d["text"])
        if g and int(g.group(1)) >= expect:
            starts.append((idx, "group", int(g.group(1)), int(g.group(2))))
            continue
        m = ITEM_START.match(d["text"])
        if m and 18 <= int(m.group(1)) <= 45 and int(m.group(1)) == expect:
            starts.append((idx, "item", int(m.group(1)), None))
            expect += 1
    items, group_passage, group_stem = [], {}, {}
    for k, (idx, kind, a, b) in enumerate(starts):
        end = starts[k + 1][0] if k + 1 < len(starts) else len(stream)
        seg = [d["text"] for d in stream[idx:end]]
        if kind == "group":
            body = [l for l in seg[1:] if not l.lstrip().startswith(("*", "＊", "※")) and not is_korean(l)]
            text = clean_passage(body)
            instr = GROUP_START.match(seg[0]).group(3)
            instr += " " + " ".join(l for l in seg[1:3] if is_korean(l))
            for n in range(a, b + 1):
                if len(text.split()) >= 30:       # shared passage: [41~42], [43~45]
                    group_passage[n] = text
                else:                             # shared instruction only
                    group_stem[n] = re.sub(r"\s+", " ", instr).strip()
            continue
        first = ITEM_START.match(seg[0]).group(2)
        seg = ([first] if first else []) + seg[1:]
        r = split_item(a, seg, group_stem.get(a))
        if a in group_passage:            # 41-45: passage comes from the group header
            r["options"] = r["options"] or parse_options([l for l in seg if l.lstrip().startswith("①")])
            r["passage"] = group_passage[a]
        t, grp = ITEM_TYPES[a]
        if not re.search(STEM_CHECK[t], r["stem"]):
            r["warnings"].append(f"stem_type_check_failed({t})")
        r.update({"item_id": f"{exam_id}_Q{a:02d}", "exam_id": exam_id, "item_no": a,
                  "item_type": t, "type_group": grp, "page": stream[idx]["page"]})
        items.append(r)
    return exam_id, items


def main(pdf_dir: str, out_jsonl: str):
    pdf_dir = Path(pdf_dir)
    files = sorted(p for p in pdf_dir.rglob("*.pdf"))
    seen, all_items, log = {}, [], []
    for p in files:
        try:
            exam_id, items = extract_pdf(p)
        except Exception as e:  # noqa
            log.append({"file": p.name, "exam_id": None, "status": f"error: {e}"})
            continue
        if not exam_id:
            log.append({"file": p.name, "exam_id": None, "status": "not an answer sheet (skipped)"})
            continue
        if exam_id.endswith("_EVEN"):
            log.append({"file": p.name, "exam_id": exam_id, "status": "even-type booklet (skipped)"})
            continue
        if exam_id in seen:
            log.append({"file": p.name, "exam_id": exam_id, "status": f"duplicate of {seen[exam_id]} (skipped)"})
            continue
        seen[exam_id] = p.name
        all_items.extend(items)
        log.append({"file": p.name, "exam_id": exam_id, "status": f"ok: {len(items)} items"})
    Path(out_jsonl).parent.mkdir(parents=True, exist_ok=True)
    with open(out_jsonl, "w") as f:
        for it in all_items:
            f.write(json.dumps(it, ensure_ascii=False) + "\n")
    for r in log:
        print(r)
    print(f"exams={len(seen)} items={len(all_items)}")
    return log


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
