"""Copy NEU-DET images into dataset/<Class>/.

Usage:  python sort_dataset.py "path/to/unzipped/NEU-DET"
"""
import shutil
import sys
from pathlib import Path

CLASSES = ["Crazing", "Inclusion", "Patches", "Pitted_Surface", "Rolled-in_Scale", "scratches"]
DEST = Path(__file__).resolve().parent / "dataset"

if len(sys.argv) != 2 or not Path(sys.argv[1]).is_dir():
    sys.exit(__doc__)

images = [p for p in Path(sys.argv[1]).rglob("*") if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp"}]
for name in CLASSES:
    folder = DEST / name
    folder.mkdir(parents=True, exist_ok=True)
    for p in images:
        if p.name.lower().startswith(name.lower() + "_"):
            shutil.copy2(p, folder / p.name)
    count = len(list(folder.iterdir()))
    print(f"{name:16} {count}" + ("" if count == 300 else "   <- expected 300"))
