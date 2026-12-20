"""Summarise a CMD run log (start.ps1 output) into comparable counts.

Usage: py -3.12 tools\\log_stats.py <log or summary.txt> [...]
Offline helper for development comparisons; the patrol program never needs it.
"""
from collections import Counter
import re
import sys


PATTERNS = [
    ("bubble_tap", r"看到(幫忙|糖果)氣泡，已點"),
    ("bubble_triggered", r"已觸發幫忙並看到掉落物|氣泡已消失"),
    ("drop_tap", r"已點取(樹果|食材)"),
    ("drop_departed", r"已點取(樹果|食材).*物件已離開原位"),
    ("drop_energy_or_bag", r"已點取.*已確認(卡比獸能量上升|食材背包變化)"),
    ("drop_unknown", r"已點取.*結果待確認"),
    ("drag_moved", r"・第 \d+ 次(・改用同向替代路徑)?・背景已移動"),
    ("drag_still", r"・第 \d+ 次(・改用同向替代路徑)?・已確認背景無位移"),
    ("drag_unknown", r"・第 \d+ 次(・改用同向替代路徑)?・結果待確認"),
    ("drag_variant", r"改用同向替代路徑"),
    ("auto_resume", r"此為局部／暫時性阻礙"),
    ("blocked_stop", r"巡場已停在目前進度"),
    ("cycle_completed", r"COMPLETED 第 \d+ 循環已完成[三四]圈"),
    ("cancel_total", r"畫面已變動，本次未送出操作"),
    ("cancel_harvest", r"採集前的目標或優先順序改變"),
    ("cancel_path", r"營地鏡頭或拖曳路徑已變動"),
    ("cancel_new_target", r"拖曳前出現氣泡、掉落物或腳邊遮擋"),
    ("cancel_camp_changed", r"拖曳前營地已改變"),
    ("manual_wait", r"疑似人工操作，停止觸控並等待固定 120 秒"),
    ("top_banner", r"頂部出現手機系統通知橫幅"),
    ("lap_progress", r"（\d/[34] 圈）"),
]


def main(paths):
    for path in paths:
        text = open(path, encoding="utf-8", errors="replace").read().splitlines()
        counts = Counter()
        reasons = Counter()
        laps = []
        for line in text:
            for key, pattern in PATTERNS:
                if re.search(pattern, line):
                    counts[key] += 1
            m = re.search(r"重新觀察（([^）]*)）", line)
            if m:
                reasons[m.group(1)] += 1
            m = re.search(r"（(\d)/[34] 圈）", line)
            if m:
                laps.append(int(m.group(1)))
        stamps = [m.group(1) for line in text for m in [re.search(r"\[(\d\d:\d\d:\d\d)\]", line)] if m]
        print(f"== {path}")
        print("   span:", stamps[0] if stamps else "-", "->", stamps[-1] if stamps else "-",
              " laps:", (min(laps), max(laps)) if laps else "-")
        for key, _ in PATTERNS:
            print(f"   {key:22s} {counts[key]}")
        for reason, n in reasons.most_common(12):
            print(f"   cancel> {n:3d}  {reason}")


if __name__ == "__main__":
    main(sys.argv[1:])
