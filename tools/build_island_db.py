"""v17 (2026-11-30): build the island / lighting background database.

Source: data/Research_Area_Panoramas.csv (panoramas organised under
images/Research Area/<島嶼>/<島嶼>_<時段>_<遠拍|近拍>.png). For every image
this stores
  * a normalised HSV histogram (18 x 8 x 8) used to recognise the island,
  * the dominant floor colour (Lab) of the central ground, the seed of the
    adaptive floor model of islands without a hand-tuned floor detector.
Output: patrol_data/datasets/island_db/island_features.npz + manifest.json.
Run again after adding panoramas:  py -3.12 tools\\build_island_db.py
"""
from __future__ import annotations

import csv
import hashlib
import json
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
CSV = ROOT / "data" / "Research_Area_Panoramas.csv"
OUT = ROOT / "patrol_data" / "datasets" / "island_db"
ISLAND_KEYS = {"灰褐洞窟": "taupe_hollow", "琥褐溪谷": "canyon", "寶藍湖畔": "cyan_grass",
               "黃金舊發電廠": "old_gold_plant", "萌綠之島": "greengrass_isle", "天青沙灘": "cyan_beach",
               "白花雪原": "snowdrop_tundra"}
# v17b/v17p (2026-11-30): islands calibrated on panoramas only.
LIVE_UNVERIFIED = {"old_gold_plant", "greengrass_isle", "cyan_beach", "snowdrop_tundra"}
# v17p (user rule 2026-11-30 15:08): the game background has no 「凌晨」; local
# time 06:00-15:59 白天, 16:00-17:59 黃昏, 18:00-05:59 夜晚.
TIME_PERIODS = ("白天", "黃昏", "夜晚")
HIST_BINS = (18, 8, 8)


def read(path):
    return cv2.imdecode(np.fromfile(str(path), np.uint8), cv2.IMREAD_COLOR)


def histogram(bgr):
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    h = cv2.calcHist([hsv], [0, 1, 2], None, list(HIST_BINS), [0, 180, 0, 256, 0, 256]).flatten()
    return (h / max(1.0, float(h.sum()))).astype(np.float32)


def floor_seed(bgr):
    """Dominant Lab colour of the central ground (k-means, largest cluster)."""
    h, w = bgr.shape[:2]
    centre = bgr[int(h * .35):int(h * .85), int(w * .1):int(w * .9)]
    lab = cv2.cvtColor(centre, cv2.COLOR_BGR2LAB).reshape(-1, 3)[::37].astype(np.float32)
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 40, .5)
    cv2.setRNGSeed(7)
    _, labels, centres = cv2.kmeans(lab, 5, None, criteria, 3, cv2.KMEANS_PP_CENTERS)
    return centres[int(np.argmax(np.bincount(labels.ravel(), minlength=5)))].astype(np.float32)


def main():
    rows = list(csv.DictReader(CSV.open(encoding="utf-8-sig")))
    hists, seeds, meta = [], [], []
    for row in rows:
        path = ROOT / row["path"]
        data = path.read_bytes()
        digest = hashlib.sha256(data).hexdigest()
        if row.get("sha256") and row["sha256"] != digest:
            raise SystemExit(f"雜湊不符：{path}")
        if row["time_of_day"] not in TIME_PERIODS:
            raise SystemExit(f"時段必須是 白天／黃昏／夜晚：{path}（{row['time_of_day']}）")
        image = read(path)
        image = cv2.resize(image, (600, int(image.shape[0] * 600 / image.shape[1])), interpolation=cv2.INTER_AREA)
        hists.append(histogram(image))
        seeds.append(floor_seed(image))
        key = ISLAND_KEYS[row["island_zh"]]
        meta.append({"island_zh": row["island_zh"], "island": key,
                     "time_of_day": row["time_of_day"], "shot": row["shot"], "path": row["path"],
                     "sha256": digest, "live_verified": key not in LIVE_UNVERIFIED,
                     "verification": row.get("verification") or ("未實機驗證" if key in LIVE_UNVERIFIED else "")})
    OUT.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(OUT / "island_features.npz", hist=np.stack(hists), floor_lab=np.stack(seeds))
    (OUT / "manifest.json").write_text(json.dumps({"bins": HIST_BINS, "images": meta}, ensure_ascii=False, indent=1),
                                       encoding="utf-8")
    print(f"已建立島嶼背景資料庫：{len(meta)} 張 → {OUT}")


if __name__ == "__main__":
    sys.exit(main())
