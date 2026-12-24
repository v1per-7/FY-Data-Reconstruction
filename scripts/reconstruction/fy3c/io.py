"""Shared numerical output helpers."""

import csv
import json


def js(path, obj):
    path.write_text(
        json.dumps(
            obj, ensure_ascii=False, indent=2, default=lambda a: a.tolist(), allow_nan=False
        ),
        encoding="utf8",
    )


def csvout(path, rows):
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
        writer.writeheader()
        writer.writerows(rows)
