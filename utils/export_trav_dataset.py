"""Package the original unlabeled inference pairs for a Hugging Face dataset."""
import argparse
import csv
from itertools import islice
from pathlib import Path
from zipfile import ZipFile

ROOT = Path("/home/edward/data/extracted")
SOURCE = Path("/home/edward/data/trav/unlabeled_image_depth_pair.csv")


def export(destination, limit=None):
    try:
        destination.mkdir(parents=True, exist_ok=False)
    except FileExistsError:
        if (destination / SOURCE.name).is_file():
            archives = sorted(destination.glob("pairs-*.zip"))
            size = sum(path.stat().st_size for path in archives)
            print(f"{destination} already contains {len(archives)} ZIP files ({size:,} bytes).")
            if (destination / "README.md").is_file():
                print("An export already exists. No files changed.")
            else:
                raise SystemExit("Export is running or incomplete. No files changed. "
                                 "If interrupted, restart in a new directory.")
            return
        raise SystemExit(f"{destination} already exists. Choose a new output directory.")
    seen = set()
    count = 0
    with SOURCE.open(newline="") as src, (destination / "unlabeled_image_depth_pair.csv").open("w", newline="") as out:
        rows = islice(csv.DictReader(src), limit)
        writer = csv.writer(out)
        writer.writerow(["img_path", "depth_path"])
        while batch := list(islice(rows, 5000)):
            archive = destination / f"pairs-{count // 5000:04d}.zip"
            with ZipFile(archive, "x") as bundle:
                for row in batch:
                    names = []
                    for field, suffix in (("img_path", ".jpg"), ("depth_path", ".pkl")):
                        path = Path(row[field])
                        name = path.resolve(strict=True).relative_to(ROOT.resolve()).as_posix()
                        if path.suffix.lower() != suffix or name in seen or not path.stat().st_size:
                            raise ValueError(f"Unexpected, duplicate or empty file: {path}")
                        seen.add(name)
                        bundle.write(path, name)
                        names.append(name)
                    writer.writerow(names)
                    count += 1
            with ZipFile(archive) as check:
                if check.testzip() is not None:
                    raise ValueError(f"Failed CRC verification: {archive}")
            print(f"Verified {archive} ({count} pairs so far)", flush=True)
    if not count:
        raise ValueError("Empty input")
    (destination / "README.md").write_text(f"""---
tags:
- robotics
- lidar
---

# Trav unlabeled inference pairs

This release contains {count:,} RGB JPEG and front laser scan pairs in source CSV order.
It excludes labels, predicted masks and model weights.

Download all ZIP files and the CSV to one directory. From that directory run

```bash
for file in pairs-*.zip; do unzip -q "$file"; done
```

Paths in `unlabeled_image_depth_pair.csv` are relative to this directory.
The `img_path` column points to JPEGs. The `depth_path` column points to
original Python pickle files containing laser scans. Only unpickle trusted data.
The DFormerTrav loader uses `scan['ranges'][::-1][540:900]`.
""")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("destination", type=Path, help="New output directory")
    parser.add_argument("--limit", type=int, help="Export only the first N pairs for testing")
    args = parser.parse_args()
    export(args.destination, args.limit)
