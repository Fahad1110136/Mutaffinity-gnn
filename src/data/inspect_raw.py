from pathlib import Path
import pandas as pd

RAW = Path("data/raw")

def human(n):
    for u in ["B", "KB", "MB", "GB"]:
        if n < 1024:
            return f"{n:.1f} {u}"
        n /= 1024
    return f"{n:.1f} TB"

for ds in sorted(p for p in RAW.iterdir() if p.is_dir()):
    files = [f for f in ds.rglob("*") if f.is_file()]
    total = sum(f.stat().st_size for f in files)
    exts = {}
    for f in files:
        exts[f.suffix.lower()] = exts.get(f.suffix.lower(), 0) + 1
    print(f"\n=== {ds.name} === {len(files)} files, {human(total)}")
    print("extensions:", dict(sorted(exts.items(), key=lambda x: -x[1])[:8]))
    print("sample files:", [str(f.relative_to(ds)) for f in files[:5]])

    for f in files:
        if f.suffix.lower() in {".csv", ".tsv", ".txt"} and f.stat().st_size < 50e6:
            try:
                df = pd.read_csv(f, sep=None, engine="python", nrows=5, comment="#")
                print(f"\n-- table preview: {f.name} --")
                print(df.columns.tolist())
                print(df.head(3).to_string())
                break
            except Exception:
                pass