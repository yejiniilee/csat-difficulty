"""Unpack the KICE .zip archives (2020-2023 CSAT) in place; Korean file names are cp949-encoded."""
import sys, zipfile
from pathlib import Path
for z in Path(sys.argv[1]).glob("*.zip"):
    out = z.with_suffix("")
    out.mkdir(exist_ok=True)
    with zipfile.ZipFile(z) as f:
        for i in f.infolist():
            name = i.filename
            try:
                name = name.encode("cp437").decode("cp949")
            except Exception:
                pass
            if name.lower().endswith(".pdf"):
                (out / Path(name).name).write_bytes(f.read(i))
    print("unpacked", z.name)
