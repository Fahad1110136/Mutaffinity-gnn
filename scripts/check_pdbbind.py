from pathlib import Path

root = Path("data/raw/pdbbind")
index = root / "index" / "INDEX_general_PL.2020R1.lst"
complexes = root / "complexes" / "P-L"

rows = []
for line in index.read_text(errors="ignore").splitlines():
    if line.startswith("#") or not line.strip():
        continue
    parts = line.split()
    rows.append(parts[:5])  # code, resolution, year, -logAffinity, affinity string

print("Index entries:", len(rows))
print("First 3 rows:", rows[:3])

folders = {p.name for p in complexes.glob("*/*") if p.is_dir()}
print("Complex folders on disk:", len(folders))

missing = [r[0] for r in rows if r[0] not in folders]
print("Indexed but missing on disk:", len(missing), missing[:5])

# Look inside one complex
sample = next(iter(sorted(folders)))
print(f"\nFiles in {sample}:")
for f in sorted((next(complexes.glob(f"*/{sample}"))).iterdir()):
    print(" ", f.name)