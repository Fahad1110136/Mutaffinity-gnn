from pathlib import Path
dirs = [
    "configs",
    "data/raw/pdbbind", "data/raw/psnpbind", "data/raw/platinum",
    "data/interim", "data/processed",
    "notebooks",
    "src/data",       
    "src/graphs",     
    "src/features",   
    "src/models",    
    "src/training",    
    "src/explain",     
    "src/evaluation",
    "scripts", "tests", "results/figures", "results/checkpoints", "docs",
]
for d in dirs:
    Path(d).mkdir(parents=True, exist_ok=True)
    if d.startswith(("src", "tests")):
        (Path(d) / "__init__.py").touch()
for d in ["data/raw", "data/interim", "data/processed", "results/checkpoints"]:
    (Path(d) / ".gitkeep").touch()
(Path("src") / "__init__.py").touch()
print("Structure Created!")