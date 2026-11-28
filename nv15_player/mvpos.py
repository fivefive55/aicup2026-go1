"""11/17：替已經抽好的 kata_dump3 特徵檔補「每手落點」（kata_dump3 有算 mpos 但沒存）。只讀 SGF，不用 KataGo。
python mvpos.py out/k3_bg2.npz data/train_bg2.csv      → out/k3_bg2_mvpos.npy（int16，0–360，跟 mv_game 同長度）
CSV 要跟當初 kata_dump3 用的一樣、同順序（同一份 rows_of）。會檢查每手的執色跟 mv_col 一致。
"""
import re
import sys

import numpy as np

from seq_dump import rows_of

MOVE = re.compile(r";([BW])\[([a-s]{0,2})\]")   # 跟 ref/humansl.py 的 MOVE 相同


def main():
    out, paths = sys.argv[1], sys.argv[2:]
    rows = [r for p in paths for r in rows_of(p)]
    z = np.load(out)
    if len(z["owner"]) != len(rows) or any(str(a) != str(r[0]) or str(c) != str(r[2]).upper()[:1]
                                           for a, c, r in zip(z["owner"], z["color"], rows)):
        raise SystemExit(f"CSV 跟 {out} 對不上（盤數 {len(rows)} vs {len(z['owner'])}，或 owner／執色順序不同）")
    g, no, col = z["mv_game"], z["mv_no"].astype(np.int64), z["mv_col"]
    pos = np.full(len(g), -1, np.int16)
    bad = 0
    start = np.searchsorted(g, np.arange(len(rows)), "left")
    end = np.searchsorted(g, np.arange(len(rows)), "right")
    for gi in range(len(rows)):
        s, e = start[gi], end[gi]
        if s == e:
            continue
        mv = MOVE.findall(rows[gi][3])
        for i in range(s, e):
            c, m = mv[no[i] - 1]
            if (c == "W") != bool(col[i]) or len(m) != 2:
                bad += 1
                continue
            pos[i] = (ord(m[1]) - 97) * 19 + (ord(m[0]) - 97)
    stem = out[:-4]
    if bad or (pos < 0).any():   # 檢查沒過就不寫檔
        raise SystemExit(f"沒有寫檔：對不上 {bad}；缺 {(pos < 0).sum()}")
    np.save(stem + "_mvpos.npy", pos)
    print(f"完成 → {stem}_mvpos.npy；{len(pos):,} 手；對不上 0；缺 0", flush=True)


if __name__ == "__main__":
    main()
