"""conf8：任務 8「依可信度逐題調整融合權重」的共用程式（基準 v9hd_cbk：v3 開發折到加 HD 為止 0.7844）。

八個成分（每題 zrow）與固定權重：hab（含 0.15×(cbk2＋cbk3)）1、seq 0.5、res 2、ply 2、ph 1、rw 1、mv 4、hd 0.5。
逐題權重：w_k(q) = W_k · exp(b_k + Σ_j A_kj · φ_kj(q))，φ 是標準化過的可信度特徵；b、A 全 0 就是基準。
資料：
  load_v3(mv)        v3 真題（折 0–2 才評分；第 3 折鎖定，這裡完全不讀它的分數）
  load_lno(name, mv) 公平版留 n 盤自測的 1、2 盤題（習慣分支用 87_fair_lno.fair_scores；快取在 fable\\conf8\\）
  load_test2(sp, mv) 正式新題（沒有答案）
mv 可以換（預設 mvD）：讀 %AICUP_DATA%\\nv15\\<mv>_v3.npz、<mv>_test2.npz。"""
import importlib.util
import os
import pickle
import re
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from flib3 import B, KEYS, NV, OUT, W7, dev_mask, load_lno as _load_lno, load_v7, mv_cos, nrm, official, zrow  # noqa: E402

if "hab6b" not in sys.modules:                      # 86 的檔名以數字開頭，不能直接 import；多行程的子行程也要找得到，所以在這裡註冊
    _spec = importlib.util.spec_from_file_location("hab6b", os.path.join(HERE, "86_hab6b_opening.py"))
    _m = importlib.util.module_from_spec(_spec)
    sys.modules["hab6b"] = _m
    _spec.loader.exec_module(_m)

K8 = ("hab", "seq", "res", "ply", "ph", "rw", "mv", "hd")
W8 = np.array([1.0, 0.5, 2.0, 2.0, 1.0, 1.0, 4.0, 0.5])
IMV = K8.index("mv")
ODIR = os.path.join(OUT, "v9hd_cbk_test2")          # 88_v9hd_cbk.py 的輸出
CDIR = os.path.join(OUT, "conf8")
T2 = os.path.join(B, "tests_v2", "x", "tests")
V3 = os.path.join(B, "bench", "v3_8001")
W_CBK = 0.15
HDre = re.compile(r"HD\[(\d+)\]")
MOVE = re.compile(r";[BW]\[[a-s]{2}\]")
LNO_SRC = {"pub2": (os.path.join(T2, "player_identification_candidates2_public.csv"), "test2", "official"),
           "priv2": (os.path.join(T2, "player_identification_candidates2_private.csv"), "test2", "official"),
           "v3": (os.path.join(V3, "player_identification_candidates_val.csv"), "v3", "v3")}


def hd_of(s):
    m = HDre.search(s)
    return 1.0 if (m and m.group(1) != "0") else 0.0


def game_state(sgf, color):
    return len(MOVE.findall(sgf)), hd_of(sgf), 0.0 if str(color).upper().startswith("W") else 1.0


def state_of(games):
    """games：一題的 [(sgf, 執色)] → [log 平均手數, HD 比例, 執黑比例]。"""
    g = np.array([game_state(s, c) for s, c in games], float)
    return [np.log(max(g[:, 0].mean(), 1.0)), g[:, 1].mean(), g[:, 2].mean()]


def test_state(test_csv, qids):
    t = pd.read_csv(test_csv, dtype=str, keep_default_na=False).set_index("question_id")
    out = []
    for q in qids:
        r = t.loc[q]
        out.append(state_of([(r[f"sgf_{i}"], r[f"color_{i}"] or "B") for i in range(1, int(r["num_games"]) + 1) if r[f"sgf_{i}"].strip()]))
    return np.array(out), t.loc[qids, "num_games"].astype(int).to_numpy()


def lstd_of(hab_std, mv_raw, hd_std):
    """Q×K：每題各成分「zrow 之前的原始分數」的標準差取 log；只有 hab、mv、hd 有原始分數，其他成分填 0（= 不能做尺度門控）。"""
    L = np.zeros((len(hd_std), len(K8)))
    L[:, K8.index("hab")] = np.log(hab_std + 1e-12)
    L[:, IMV] = np.log(mv_raw.std(1) + 1e-12)
    L[:, K8.index("hd")] = np.log(hd_std + 1e-12)
    return L


def build_v3_raw(pool):
    """v3 真題的習慣原始分數（含 cbk）每題的標準差 → fable\\conf8\\v3_raw.npz（v7cbk 的存檔只有 zrow 過的）。"""
    spec = importlib.util.spec_from_file_location("m88", os.path.join(HERE, "88_v9hd_cbk.py"))
    m88 = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m88)
    import hab6
    p, C, base = load_v7()
    cand, test, qo, qs = m88.read_games(os.path.join(V3, "player_identification_candidates_val.csv"), os.path.join(V3, "player_identification_test_val.csv"))
    bgc = pickle.load(open(os.path.join(OUT, "hab6", "bg_cbk.pkl"), "rb"))["v3"]
    S = m88.pool_scores(pool, cand, qo, qs, p.qids, p.cids, [(("cbk2", "cbk3"), sys.modules["hab6b"].job, bgc)])
    R0 = np.load(os.path.join(OUT, "hab6", "real_v3.npz"))
    raw = sum(w * R0[n].astype(np.float64) for n, w in hab6.H.NEW_FORMAT.items()) + W_CBK * (S["cbk2"] + S["cbk3"])
    z = np.load(os.path.join(ODIR, "v3", "v7cbk", "scores_val.npz"))["scores"].astype(np.float64) - base + W7["hab"] * C["hab"]
    err = np.abs(zrow(raw) - z).max()
    assert err < 1e-4, err
    os.makedirs(CDIR, exist_ok=True)
    np.savez(os.path.join(CDIR, "v3_raw.npz"), hab_std=raw.std(1))
    return err


def load_v3(mv="mvD"):
    p, C, base = load_v7()
    z = np.load(os.path.join(ODIR, "v3", "v7cbk", "scores_val.npz"))
    assert [str(x) for x in z["question_ids"]] == list(p.qids) and [str(x) for x in z["candidate_ids"]] == list(p.cids)
    hab = z["scores"].astype(np.float64) - base + W7["hab"] * C["hab"]            # = zrow(習慣原始分數 ＋ 0.15×(cbk2＋cbk3))
    hd_raw = np.load(os.path.join(ODIR, "v3", "hd", "scores_val.npz"))["scores"].astype(np.float64)
    mv_raw = mv_cos(np.load(os.path.join(NV, f"{mv}_v3.npz")), p.qids, p.cids).astype(np.float64)
    mvz = zrow(mv_raw)
    if mv == "mvD":
        assert np.abs(mvz - C["mv"]).max() < 1e-6
    Z = np.stack([hab, C["seq"], C["res"], C["ply"], C["ph"], C["rw"], mvz, zrow(hd_raw)], -1)
    st, ng = test_state(os.path.join(V3, "player_identification_test_val.csv"), p.qids)
    assert np.array_equal(ng, p.ng)
    D = dict(Z=Z, gold=p.gold, ng=p.ng, fold=p.fold, dev=dev_mask(p), state=st, qids=list(p.qids), cids=list(p.cids))
    rp = os.path.join(CDIR, "v3_raw.npz")
    if os.path.exists(rp):
        D["lstd"] = lstd_of(np.load(rp)["hab_std"], mv_raw, hd_raw.std(1))
    return D


def load_test2(sp, mv="mvD"):
    z = np.load(os.path.join(ODIR, "v7cbk", f"scores_2_{sp}.npz"), allow_pickle=False)
    qids, cids = [str(x) for x in z["question_ids"]], [str(x) for x in z["candidate_ids"]]
    parts = dict(np.load(os.path.join(B, "v2run", "v5dscore_test2", f"parts_2_{sp}.npz")))
    D = zrow(mv_cos(np.load(os.path.join(NV, "mvD_test2.npz")), qids, cids)).astype(np.float64)
    rest = sum(W7[k] * parts[k].astype(np.float64) for k in KEYS if k not in ("hab", "mv"))
    hab = z["scores"].astype(np.float64) - rest - W7["mv"] * D                   # v7cbk 扣掉其他六個成分 = 新的習慣成分
    assert np.abs(hab.mean(1)).max() < 1e-6 and np.abs(hab.std(1) - 1).max() < 1e-4, "習慣成分還原失敗（應該是 zrow 過的）"
    mv_raw = mv_cos(np.load(os.path.join(NV, f"{mv}_test2.npz")), qids, cids).astype(np.float64)
    mvz = zrow(mv_raw)
    h = np.load(os.path.join(OUT, "hd_term_test2", f"scores_2_{sp}.npz"), allow_pickle=False)
    assert [str(x) for x in h["question_ids"]] == qids and [str(x) for x in h["candidate_ids"]] == cids
    hd_raw = h["scores"].astype(np.float64)
    Z = np.stack([hab] + [parts[k].astype(np.float64) for k in ("seq", "res", "ply", "ph", "rw")] + [mvz, zrow(hd_raw)], -1)
    st, ng = test_state(os.path.join(T2, f"player_identification_test2_{sp}.csv"), qids)
    cz = np.load(os.path.join(ODIR, f"cbk_2_{sp}.npz"))
    hab_raw = cz["hab_raw"] + W_CBK * (cz["cbk2"] + cz["cbk3"])
    assert np.abs(zrow(hab_raw) - hab).max() < 1e-4
    return dict(Z=Z, ng=ng, state=st, qids=qids, cids=cids, lstd=lstd_of(hab_raw.std(1), mv_raw, hd_raw.std(1)), v7cbk=z["scores"].astype(np.float64))


# ---------------- 公平版留 n 盤自測（1、2 盤題）----------------

def build_lno(name, pool):
    """建快取：sel（1、2 盤題）的 hab（公平版，含 cbk）、seq、res、ply、ph、rw、hd、題目狀態、是否乾淨題。mv 另外算（可換）。"""
    import hab6
    from lno_tool import rebuild
    spec = importlib.util.spec_from_file_location("fair87", os.path.join(HERE, "87_fair_lno.py"))
    fair87 = importlib.util.module_from_spec(spec)
    sys.modules["fair87"] = fair87
    spec.loader.exec_module(fair87)
    hab6b = fair87.hab6b
    assert (hab6b.FIRST, hab6b.LOCAL, hab6.ALPHA["cbk2"]) == (80, 12, 1.0)
    NF = hab6.H.NEW_FORMAT
    L = _load_lno(name)
    cand, cids, rows_of, gc, Qc, QH, Qn = rebuild(name)
    assert np.array_equal(Qc, L["gold"]) and np.array_equal(Qn, L["ng"])
    tag = LNO_SRC[name][2]
    pos = np.zeros(len(cand), np.int64)
    for c in cids:
        pos[rows_of[c]] = np.arange(len(rows_of[c]))
    sel = np.where(Qn <= 2)[0]
    d = pickle.load(open(os.path.join(OUT, "hab6", f"games_{name}.pkl"), "rb"))
    assert d["cand_owner"] == cand["player_id"].tolist()
    bgo = pickle.load(open(os.path.join(OUT, f"habit_bg_{tag}.pkl"), "rb"))
    bgc = pickle.load(open(os.path.join(OUT, "hab6", "bg_cbk.pkl"), "rb"))[tag]
    CG = pool.map(hab6b.job, list(zip(cand["sgf_content"], cand["color"])), chunksize=100)
    raw = sum(w * fair87.fair_scores(f, [g[0][f] for g in d["cand"]], [g[1][f] for g in d["cand"]], gc, pos, len(cids), Qc, QH, sel, bgo, hab6.ALPHA[f]) for f, w in NF.items())
    cb = sum(fair87.fair_scores(f, [g[0][f] for g in CG], [g[1][f] for g in CG], gc, pos, len(cids), Qc, QH, sel, bgc, hab6.ALPHA[f]) for f in ("cbk2", "cbk3"))
    hab_old = zrow(raw)
    hab = zrow(raw + W_CBK * cb)
    hdg = cand["sgf_content"].map(hd_of).to_numpy()                          # HD：照 66_hd_term.py（正解候選人扣掉留出盤）
    ck, cn = np.bincount(gc, hdg, len(cids)), np.bincount(gc, minlength=len(cids)).astype(float)
    p0 = hdg.mean()
    HD = np.zeros((len(sel), len(cids)))
    for a, q in enumerate(sel):
        h = QH[q]
        k, n = ck.copy(), cn.copy()
        k[Qc[q]] -= hdg[h].sum()
        n[Qc[q]] -= len(h)
        pp = (k + p0 * 2) / (n + 2)
        HD[a] = hdg[h].sum() * np.log(pp) + (len(h) - hdg[h].sum()) * np.log(1 - pp)
    st = np.array([state_of([(cand["sgf_content"][g], cand["color"][g]) for g in QH[q]]) for q in sel])
    tw = np.load(os.path.join(OUT, "61_twins.npz"))
    clean = tw[f"S_{name}"].max(1)[Qc[sel]] < -20
    os.makedirs(CDIR, exist_ok=True)
    np.savez_compressed(os.path.join(CDIR, f"lno_{name}.npz"), sel=sel, gold=Qc[sel], ng=Qn[sel], clean=clean, state=st,
                        hab=hab.astype(np.float32), hab_old=hab_old.astype(np.float32), hd=zrow(HD).astype(np.float32),
                        hab_std=(raw + W_CBK * cb).std(1), hd_std=HD.std(1),
                        **{k: L[k][sel].astype(np.float32) for k in ("seq", "res", "ply", "ph", "rw", "mv")})


def load_lno(name, mv="mvD"):
    from lno_tool import make_funcs, rebuild
    z = np.load(os.path.join(CDIR, f"lno_{name}.npz"))
    cand, cids, rows_of, gc, Qc, QH, Qn = rebuild(name)
    align, sums, cos_lno = make_funcs(cand, cids, rows_of, gc, Qc, QH)
    zz = np.load(os.path.join(NV, f"{mv}_{LNO_SRC[name][1]}.npz"))
    mv_raw = cos_lno(nrm(zz["emb"][align(zz)].astype(np.float32)))[z["sel"]].astype(np.float64)
    mvz = zrow(mv_raw)
    if mv == "mvD":
        assert np.abs(mvz - z["mv"]).max() < 1e-3
    Z = np.stack([z["hab"], z["seq"], z["res"], z["ply"], z["ph"], z["rw"], mvz, z["hd"]], -1).astype(np.float64)
    D = dict(Z=Z, gold=z["gold"], ng=z["ng"], clean=z["clean"], state=z["state"], name=name)
    if "hab_std" in z.files:
        D["lstd"] = lstd_of(z["hab_std"], mv_raw, z["hd_std"])
    return D


# ---------------- 可信度特徵 ----------------
OWN = ("top1", "gap", "gap5", "agree", "zwin")
GLB = ("logng", "lognm", "hdfrac", "black", "bgap", "nagree")


def feats(D):
    """回傳 {名稱: Q×K（成分各自的）或 Q（全題共用的）}。都只用分數矩陣與題目本身，不用答案。"""
    Z = D["Z"]
    Q = len(Z)
    srt = -np.sort(-Z, axis=1)
    base = Z @ W8
    ab = base.argmax(1)
    am = Z.argmax(1)                                         # Q×K
    bs = -np.sort(-zrow(base), axis=1)
    F = {"top1": srt[:, 0, :],                               # 第一名的 z
         "gap": srt[:, 0, :] - srt[:, 1, :],                 # 第一名與第二名的差
         "gap5": srt[:, 0, :] - srt[:, 1:6, :].mean(1),      # 第一名與第 2–6 名平均的差
         "agree": (am == ab[:, None]).astype(float),         # 這個成分的第一名是不是合併的第一名
         "zwin": Z[np.arange(Q), ab, :],                     # 這個成分給「合併的第一名」幾個標準差
         "logng": np.log(D["ng"].astype(float)),
         "lognm": D["state"][:, 0], "hdfrac": D["state"][:, 1], "black": D["state"][:, 2],
         "bgap": bs[:, 0] - bs[:, 1],                        # 合併分數第一、二名的差
         "nagree": (am == ab[:, None]).sum(1).astype(float)}  # 幾個成分的第一名跟合併一樣
    return F


def gate_tensor(F, names, stats=None):
    """把選到的特徵排成 Q×K×J（全題共用的特徵複製到每個成分），用訓練集的平均／標準差標準化。回傳 (X, stats)。"""
    if not names:
        return np.zeros((len(F["logng"]), len(K8), 0)), None
    cols = []
    for n in names:
        x = F[n]
        cols.append(x if x.ndim == 2 else np.repeat(x[:, None], len(K8), 1))
    X = np.stack(cols, -1)
    if stats is None:
        stats = (X.mean(0, keepdims=True), X.std(0, keepdims=True) + 1e-9)
    return (X - stats[0]) / stats[1], stats


# ---------------- 小型學習式合併 ----------------

def fit(Z, X, gold, lam, free_b=False, shared=False, obj="ce", mask=None, iters=150):
    """w_k(q) = W_k·exp(b_k + Σ_j A_kj X_qkj)。shared=True → 每個特徵所有成分共用一個斜率。mask（K×J，0/1）可以關掉某些成分的門控。
    目標：ce = 候選人上的 softmax 交叉熵（溫度一起學）；soft = 官方分數的平滑版（exp(−平滑名次)）。L2 懲罰 lam·(‖b‖²＋‖A‖²)。"""
    import torch
    torch.manual_seed(0)
    Zt, Xt = torch.tensor(Z, dtype=torch.float64), torch.tensor(X, dtype=torch.float64)
    g = torch.tensor(gold, dtype=torch.long)
    Wt = torch.tensor(W8)
    K, J = X.shape[1], X.shape[2]
    A = torch.zeros((1 if shared else K, J), dtype=torch.float64, requires_grad=True)
    b = torch.zeros(K, dtype=torch.float64, requires_grad=free_b)
    logT = torch.tensor(np.log(3.0), dtype=torch.float64, requires_grad=True)
    Mk = torch.ones((K, J), dtype=torch.float64) if mask is None else torch.tensor(mask, dtype=torch.float64)
    params = [A, logT] + ([b] if free_b else [])
    opt = torch.optim.LBFGS(params, lr=0.5, max_iter=iters, history_size=20, line_search_fn="strong_wolfe")

    def loss_fn():
        lw = b[None, :] + (Xt * (A * Mk)[None]).sum(-1)                  # Q×K
        S = (Zt * (Wt[None, :] * torch.exp(lw))[:, None, :]).sum(-1) / torch.exp(logT)
        if obj == "ce":
            main = torch.nn.functional.cross_entropy(S, g)
        else:
            sg = S.gather(1, g[:, None])
            rank = torch.sigmoid(S - sg).sum(1) - 0.5
            main = -torch.exp(-rank).mean()
        return main + lam * ((A * Mk) ** 2).sum() + lam * (b ** 2).sum()

    def closure():
        opt.zero_grad()
        ls = loss_fn()
        ls.backward()
        return ls

    opt.step(closure)
    return dict(A=(A * Mk).detach().numpy().copy(), b=b.detach().numpy().copy(), T=float(torch.exp(logT)))


def log_gate(X, m):
    return m["b"][None, :] + (X * m["A"][None]).sum(-1)                  # Q×K


def apply(Z, X, m):
    """逐題權重正規化成「總權重跟基準一樣」（每題整體縮放不影響名次，但結構重排與 τ1 需要同樣的尺度）。"""
    w = W8[None, :] * np.exp(log_gate(X, m))
    w = w * (W8.sum() / w.sum(1, keepdims=True))
    return (Z * w[:, None, :]).sum(-1), w


def se(d):
    return d.std() / np.sqrt(len(d))
