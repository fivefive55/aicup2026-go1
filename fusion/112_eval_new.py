"""112（任務 13）：GPU 新成分的評估介面。新成分一出來就能照第八輪的規則評。
輸入兩種：
  --match 前綴   分數型：%AICUP_DATA%\\nv15\\<前綴>_{v3,pub2,priv2}.npz，鍵 question_ids、candidate_ids、S、lno1、lno2（格式見 conf13.py）
  --emb 名稱     向量型（跟 F10 同格式）：nv15\\<名稱>_{v3,test2}.npz，這裡自己算 cos
評法（基準 v16：八個成分、F10 權重 3，其他權重不動）：
  另加：新成分每題 zrow 後乘權重加進去。權重事先定：看新成分在 v3 真題開發折的單獨分數 a——a ≥ 0.74 → 3、0.60 ≤ a < 0.74 → 2、a < 0.60 → 1
        （對照現有成分：F10 單獨 0.774 權重 3、res 0.564 權重 2、習慣 0.418 權重 1）。--w 可以改，但那就不是事先定的。
  取代：新成分取代 F10、權重 3（只有 a ≥ F10 的單獨分數 − 0.01 時才算主要結果，否則只是參考）。
  公平版自測 = conf13 的格子題（每位候選人都拿掉同位置的盤；正解沒有分身的題）：1 盤題、2 盤題各算平均，兩者再平均 = 那個池的分數。
  過關：pub2、priv2 都 > 0，兩池平均 ≥ +0.003；而且 v3 真題開發折的差 ≥ 1 倍標準誤。標準誤以候選人為單位。
  另加模式多一個對照：把 F10 自己加同樣的權重（= F10 權重 3＋w）。對帳時發現這樣做本身就會「過關」（F10 該加重的效應），
        但 v18（F10 權重 4）上傳後 Public 沒有漲。所以新成分要在 pub2、priv2 都贏過這個對照、平均 ≥ +0.003，才算帶來新資訊。
  另外印：單獨分數、跟 F10 的正解 z 相關、正式題重排後第一名會改幾題。
    python 112_eval_new.py 標籤 --match match
    python 112_eval_new.py 標籤 --emb mvO30
    python 112_eval_new.py 對帳 --emb mvF10        （取代 F10 的差應該全部是 0）"""
import argparse
import importlib.util
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import conf8  # noqa: E402
import conf13  # noqa: E402
from conf8 import K8, official, se  # noqa: E402
from flib3 import NV, mv_cos, zrow  # noqa: E402

spec = importlib.util.spec_from_file_location("s99", os.path.join(HERE, "99_struct_sim.py"))
S99 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(S99)

W16 = np.array([1.0, 0.5, 2.0, 2.0, 1.0, 1.0, 3.0, 0.5])
IMV = K8.index("mv")
POOLS = ("pub2", "priv2", "v3")


def reorder(M, have, want, axis):
    ix = {str(x): i for i, x in enumerate(have)}
    miss = [w for w in want if w not in ix]
    if miss:
        raise SystemExit(f"檔案裡找不到 {len(miss)} 個 id（例如 {miss[:3]}）")
    return np.take(M, [ix[w] for w in want], axis=axis)


def cse(d, gold):
    """以候選人為單位的平均與標準誤。"""
    s = np.bincount(gold, weights=d)
    n = np.bincount(gold)
    m = s[n > 0] / n[n > 0]
    return float(m.mean()), float(m.std() / np.sqrt(len(m)))


def fuse(Z, Nz, mode, w, E=0.0):
    """E：已經先加進基準的其他新成分（--extra），權重已乘好。"""
    S = Z @ W16 + E
    return S + w * Nz if mode == "add" else S + W16[IMV] * (Nz - Z[..., IMV])


class NS:
    def __init__(self, kind, key):
        self.match, self.emb = (key, None) if kind == "match" else (None, key)


def extra_sum(extras, fn, *args):
    """Σ 權重 × zrow(分數)；有任何一個缺檔就回傳 None。"""
    tot = 0.0
    for ns, w in extras:
        M = fn(ns, *args)
        if M is None:
            return None
        tot = tot + w * zrow(M)
    return tot


def new_grid(a, name, cids):
    """新成分在格子題上的分數（15C×C，未 zrow）；沒有檔案回傳 None。"""
    if a.emb:
        if not os.path.exists(os.path.join(NV, f"{a.emb}_{conf13.TAG[name]}.npz")):
            return None
        return conf13.emb_grid(name, a.emb)
    path = os.path.join(NV, f"{a.match}_{name}.npz")
    if not os.path.exists(path):
        return None
    z = np.load(path)
    C = len(cids)
    out = []
    for key, n in (("lno1", 10), ("lno2", 5)):
        M = z[key].astype(np.float64)
        assert M.shape == (n, C, C), f"{path} 的 {key} 形狀 {M.shape}，應為 {(n, C, C)}"
        M = reorder(reorder(M, z["candidate_ids"], cids, 1), z["candidate_ids"], cids, 2)
        out.append(M.reshape(n * C, C))
    return np.concatenate(out)


def new_real(a, tag, qids, cids):
    """新成分在真題上的分數（Q×C）。tag：v3、pub2、priv2。"""
    if a.emb:
        f = os.path.join(NV, f"{a.emb}_{'v3' if tag == 'v3' else 'test2'}.npz")
        return mv_cos(np.load(f), qids, cids).astype(np.float64) if os.path.exists(f) else None
    path = os.path.join(NV, f"{a.match}_{tag}.npz")
    if not os.path.exists(path):
        return None
    z = np.load(path)
    return reorder(reorder(z["S"].astype(np.float64), z["question_ids"], qids, 0), z["candidate_ids"], cids, 1)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("label")
    ap.add_argument("--match")
    ap.add_argument("--emb")
    ap.add_argument("--mv", default="mvF10", help="基準用的池化模型")
    ap.add_argument("--w", type=float, help="另加時的權重（不給就照事先定的規則）")
    ap.add_argument("--extra", action="append", default=[], help="先加進基準的其他新成分，格式 match:前綴:權重 或 emb:名稱:權重；可以給好幾個")
    a = ap.parse_args()
    assert bool(a.match) != bool(a.emb), "--match 和 --emb 要給一個"
    EXTRA = [(NS(k, key), float(w)) for k, key, w in (x.split(":") for x in a.extra)]
    print(f"===== 新成分「{a.label}」（{'分數型 ' + a.match if a.match else '向量型 ' + a.emb}）；基準 v16（{a.mv}×3）"
          + ("＋" + "＋".join(a.extra) if a.extra else "") + " =====")

    # ---------- v3 真題 ----------
    V = conf8.load_v3(a.mv)
    gold, dev, fold, ng = V["gold"], V["dev"], V["fold"], V["ng"]
    Ev = extra_sum(EXTRA, new_real, "v3", V["qids"], V["cids"]) if EXTRA else 0.0
    assert Ev is not None, "--extra 的成分缺 v3 的檔"
    b = official(V["Z"] @ W16 + Ev, gold)
    R = new_real(a, "v3", V["qids"], V["cids"])
    f10 = official(V["Z"][..., IMV], gold)
    wp, rep_ok, Rz = 2.0, False, None
    if R is None:
        print("v3 真題：沒有檔案 → 另加的權重用 2（沒辦法照規則定）")
    else:
        Rz = zrow(R)
        al = official(Rz, gold)
        aa = al[dev].mean()
        wp = 3.0 if aa >= 0.74 else (2.0 if aa >= 0.60 else 1.0)
        rep_ok = aa >= f10[dev].mean() - 0.01
        ar = np.arange(len(gold))
        cc = np.corrcoef(Rz[ar, gold][dev], V["Z"][ar, gold, IMV][dev])[0, 1]
        print(f"v3 真題開發折：新成分單獨 {aa:.4f}（" + "／".join(f"{al[dev & (ng == n)].mean():.3f}" for n in (1, 2, 3, 5)) + f"）；F10 單獨 {f10[dev].mean():.4f}（"
              + "／".join(f"{f10[dev & (ng == n)].mean():.3f}" for n in (1, 2, 3, 5)) + f"）；正解 z 跟 F10 的相關 {cc:+.2f}")
        print(f"  → 事先定的另加權重 = {wp:g}；取代 F10 {'算主要結果' if rep_ok else '只當參考（單獨分數比 F10 低超過 0.01）'}")
    if a.w:
        wp = a.w
        print(f"  （--w 指定權重 {wp:g}：不是事先定的）")
    MODES = [(f"另加 w={wp:g}（主要）", "add", wp)] + [(f"另加 w={w:g}（參考）", "add", float(w)) for w in (1, 2, 3) if w != wp] \
        + [("取代 F10、權重 3（" + ("主要" if rep_ok else "參考") + "）", "rep", 3.0)]

    # ---------- 公平版自測（格子題）----------
    res = {m[0]: {} for m in MODES}
    for name in POOLS:
        _, cids, _, _, _, _, _ = conf13.grid(name)
        N = new_grid(a, name, cids)
        if N is None:
            print(f"[{name}] 沒有檔案，略過")
            continue
        Ep = extra_sum(EXTRA, new_grid, name, cids) if EXTRA else 0.0
        if Ep is None:
            print(f"[{name}] --extra 的成分沒有檔案，略過")
            continue
        L = conf13.load_grid(name, a.mv)
        Z, g, n_, cl = L["Z"], L["gold"], L["ng"], L["clean"]
        Nz = zrow(N)
        base = official(Z @ W16 + Ep, g)
        al, fa = official(Nz, g), official(Z[..., IMV], g)
        ar = np.arange(len(g))
        m1 = cl & (n_ == 1)
        cc = np.corrcoef(Nz[ar, g][m1], Z[ar, g, IMV][m1])[0, 1]
        print(f"[{name}] 格子題 {len(g)} 題（乾淨 {int(cl.sum())}）；基準 乾淨 1 盤 {base[m1].mean():.4f}、2 盤 {base[cl & (n_ == 2)].mean():.4f}｜新成分單獨 1 盤 {al[m1].mean():.4f}、2 盤 {al[cl & (n_ == 2)].mean():.4f}"
              f"（F10 {fa[m1].mean():.4f}、{fa[cl & (n_ == 2)].mean():.4f}）；1 盤題正解 z 跟 F10 的相關 {cc:+.2f}", flush=True)
        m2 = cl & (n_ == 2)
        for lab, mode, w in MODES:
            d = official(fuse(Z, Nz, mode, w, Ep), g) - base
            r1, r2 = cse(d[m1], g[m1]), cse(d[m2], g[m2])
            ex = None
            if mode == "add":                           # 對照：把 F10 自己加同樣的權重（= F10 權重 3＋w）。新成分要贏過它才算新資訊
                e = d - (official(fuse(Z, Z[..., IMV], "add", w, Ep), g) - base)
                e1, e2 = cse(e[m1], g[m1]), cse(e[m2], g[m2])
                ex = ((e1[0] + e2[0]) / 2, float(np.hypot(e1[1], e2[1]) / 2))
            res[lab][name] = (r1, r2, (r1[0] + r2[0]) / 2, ex)
    print("\n公平版自測（對 v16 的差；1 盤 ± 標準誤／2 盤 ± 標準誤｜兩者平均｜另加時：贏過「F10 自己加同樣權重」多少）")
    for lab, mode, w in MODES:
        print(f"  {lab}")
        for name in POOLS:
            if name in res[lab]:
                r1, r2, av, ex = res[lab][name]
                print(f"      {name:<6} {r1[0]:+.4f} ± {r1[1]:.4f}／{r2[0]:+.4f} ± {r2[1]:.4f}｜{av:+.4f}" + (f"｜對照之上 {ex[0]:+.4f} ± {ex[1]:.4f}" if ex else ""))

    # ---------- v3 真題的融合 ----------
    v3res = {}
    if Rz is not None:
        print("\nv3 真題開發折（對 v16 的差）")
        for lab, mode, w in MODES:
            d = official(fuse(V["Z"], Rz, mode, w, Ev), gold) - b
            ex = ""
            if mode == "add":
                e = d - (official(fuse(V["Z"], V["Z"][..., IMV], "add", w, Ev), gold) - b)
                ex = f"｜對照之上 {e[dev].mean():+.4f} ± {se(e[dev]):.4f}"
            v3res[lab] = (d[dev].mean(), se(d[dev]))
            print(f"  {lab:<24} {d[dev].mean():+.4f} ± {se(d[dev]):.4f}（各折 " + " ".join(f"{d[fold == f].mean():+.4f}" for f in (0, 1, 2)) + "；"
                  + " ".join(f"{n}盤 {d[dev & (ng == n)].mean():+.4f}" for n in (1, 2, 3, 5)) + "）" + ex)

    # ---------- 判定 ----------
    print("\n判定（規則：pub2、priv2 都 > 0 且兩池平均 ≥ +0.003；v3 真題 ≥ 1 倍標準誤）")
    for lab, mode, w in MODES:
        r = res[lab]
        if "pub2" not in r or "priv2" not in r:
            print(f"  {lab:<24} 缺 pub2 或 priv2 的檔，無法判定")
            continue
        p, q = r["pub2"][2], r["priv2"][2]
        ok_pool = p > 0 and q > 0 and (p + q) / 2 >= 0.003
        ok_v3 = lab in v3res and v3res[lab][0] >= v3res[lab][1]
        new_info, ok_new = "", True
        if mode == "add":
            ep, eq = r["pub2"][3][0], r["priv2"][3][0]
            ok_new = ep > 0 and eq > 0 and (ep + eq) / 2 >= 0.003
            new_info = f"；對「F10 自己加同樣權重」的對照：pub2 {ep:+.4f}、priv2 {eq:+.4f} → {'贏過對照' if ok_new else '沒贏過對照'}"
        rule = ok_pool and ok_v3
        final = "**過關，增益夠大**" if (rule and ok_new) else ("照原規則過關，但增益不超過「F10 加重」" if rule else "不過關")
        print(f"  {lab:<24} pub2 {p:+.4f}、priv2 {q:+.4f}、平均 {(p + q) / 2:+.4f} → 自測{'過' if ok_pool else '不過'}；v3 真題 "
              + (f"{v3res[lab][0]:+.4f} ± {v3res[lab][1]:.4f} → {'過' if ok_v3 else '不過'}" if lab in v3res else "沒有檔") + new_info + f" ⇒ {final}")

    # ---------- 正式題會改幾題（沒有答案）----------
    if Rz is not None:
        one = dev & (ng == 1)
        t16 = S99.best_tau((V["Z"] @ W16)[one], gold[one])
        print("\n正式題重排後，第一名跟 v16 不同的題數（尺度照 93_submit_w 的做法用 v3 的 1 盤題校正；有 --extra 時也是對原本的 v16 比）")
        for sp, tag in (("public", "pub2"), ("private", "priv2")):
            T = conf8.load_test2(sp, a.mv)
            Rt = new_real(a, tag, T["qids"], T["cids"])
            Et = extra_sum(EXTRA, new_real, tag, T["qids"], T["cids"]) if EXTRA else 0.0
            if Rt is None or Et is None:
                print(f"  {sp}：沒有檔案")
                continue
            Tz = zrow(Rt)
            r0, _ = S99.rerank(T["Z"] @ W16, T["ng"])
            for lab, mode, w in MODES:
                sc = t16 / S99.best_tau(fuse(V["Z"], Rz, mode, w, Ev)[one], gold[one])
                r1, _ = S99.rerank(sc * fuse(T["Z"], Tz, mode, w, Et), T["ng"])
                ch = r1.argmax(1) != r0.argmax(1)
                print(f"  {sp} {lab:<24} {int(ch.sum()):>3} 題（" + " ".join(f"{n}盤 {int((ch & (T['ng'] == n)).sum())}" for n in (1, 2, 3, 5)) + f"；尺度 ×{sc:.3f}）")
