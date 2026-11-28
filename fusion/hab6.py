"""hab6：習慣分支的新特徵與通用計分（只 import tools\\habits.py，不改它）。

新特徵（都在「有提子的正確盤面」上算；每一手一個 token，計數型）：
  resp  條件式反應：對手上一手周圍 3×3 的棋形（從我的角度：空／我／敵／盤外）＋我這手相對它的位移（切比雪夫距離 ≤2，否則 far）；
        棋形和位移一起做 8 種對稱的標準化。現有的 pat 只記「我下的地方長什麼樣」，opp 只記位移。
  tac   戰術類型：我每一手的（階段 3 段、提子數 0/1/2+、有沒有叫吃、下完自己那塊的氣 1/2/3/4+、相鄰己子 0/1/2+、相鄰敵子 0/1/2+）
  atk   戰術反射：對手上一手叫吃我（塊大小 1／2–3／4+）→ 我 提子 cap／長出 ext／附近 near／脫先 far；
        對手上一手的那塊只剩 1 氣 → 我提 y／不提 n
  line  落點線高：折到一個角後的 (a, b)（a ≤ b，0 = 一線），依全盤手數每 50 手一段（收官段也有；copen 只看前 50 手）
  apos  絕對位置：我的第 1–30 手（每 5 手一組）下在棋盤哪一格（不做對稱；黑白分開）
  areg  絕對區域：全盤每一手落在 3×3 九個區域的哪一區，依手數每 50 手一段（不做對稱；黑白分開）
計分：
  multinomial（跟 habits.feature_scores 同一個式子）或 Dirichlet-multinomial（爆發性：同一盤裡重複出現的 token 遞減計分，濃度 s；s→∞ 就是 multinomial）。
  真題（題目×候選人）與留 n 盤自測（正解候選人扣掉留出盤）各一個函式。"""
import os
import re
import sys
from collections import Counter

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "tools"))
import habits as H  # noqa: E402

NEW = ("resp", "tac", "atk", "line", "apos", "areg")
OLD = tuple(H.NEW_FORMAT)                       # open hd opp own pat copen
ALPHA = dict(H.ALPHA, resp=50.0, tac=50.0, atk=10.0, line=50.0, apos=10.0, areg=50.0)
SETF = H.SET_FEATS
SETUP = re.compile(r"A([BW])((?:\[[a-s]{2}\])+)")
NB4 = [[(x + dx) * 19 + y + dy for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)) if 0 <= x + dx < 19 and 0 <= y + dy < 19]
       for x in range(19) for y in range(19)]
NEIGH = H.NEIGH
_G = [(fx, fy, sw) for fx in (1, -1) for fy in (1, -1) for sw in (False, True)]


def _g(t, dx, dy):
    fx, fy, sw = t
    dx, dy = dx * fx, dy * fy
    return (dy, dx) if sw else (dx, dy)


_SH = [[2 * NEIGH.index(_g(t, dx, dy)) for dx, dy in NEIGH] for t in _G]      # 每種對稱：第 i 格的值搬到哪一格（位移量）
_REG = [0 if v < 6 else (1 if v < 13 else 2) for v in range(19)]


def _group(bd, i):
    c = bd[i]
    seen, st, libs = {i}, [i], set()
    while st:
        for v in NB4[st.pop()]:
            b = bd[v]
            if b == 0:
                libs.add(v)
            elif b == c and v not in seen:
                seen.add(v)
                st.append(v)
    return seen, libs


def _play(bd, i, c):
    """下子＋提子。回傳 (提子數, 自己那塊的氣集合, 自己那塊大小, 相鄰敵塊裡只剩 1 氣的 [(大小, 那口氣)])。"""
    bd[i] = c
    o = 3 - c
    ncap, groups, seen = 0, [], set()
    for nb in NB4[i]:
        if bd[nb] == o and nb not in seen:
            g, l = _group(bd, nb)
            seen |= g
            if not l:
                for s in g:
                    bd[s] = 0
                ncap += len(g)
            else:
                groups.append((g, l))
    if ncap:
        groups = [_group(bd, next(iter(g))) for g, _ in groups]
    g, l = _group(bd, i)
    return ncap, l, len(g), [(len(a), next(iter(b))) for a, b in groups if len(b) == 1]


def _sb(n):
    return 1 if n == 1 else (2 if n <= 3 else 3)


def tokens(sgf, me="B"):
    """一盤棋 → {新特徵: token 清單}。"""
    mine = 2 if str(me).upper().startswith("W") else 1
    wp = "W" if mine == 2 else ""
    out = {n: [] for n in NEW}
    bd = [0] * 361
    for col, pts in SETUP.findall(sgf):
        for m in re.findall(r"\[([a-s]{2})\]", pts):
            bd[H.COORD[m[0]] * 19 + H.COORD[m[1]]] = 1 if col == "B" else 2
    last_opp, p_at, p_cap, k_my = None, None, None, 0
    for n, (color, m) in enumerate(H.MOVE.findall(sgf)):
        c = 1 if color == "B" else 2
        if len(m) != 2:
            if c != mine:
                last_opp, p_at, p_cap = None, None, None
            continue
        x, y = H.COORD[m[0]], H.COORD[m[1]]
        i = x * 19 + y
        if c != mine:
            ncap, l, sz, at = _play(bd, i, c)
            last_opp = (x, y)
            p_at = max(at) if at else None
            p_cap = (sz, next(iter(l))) if len(l) == 1 else None
            continue
        k_my += 1
        ph = min(n // 50, 4)
        if last_opp is not None:
            ox, oy = last_opp
            cells = []
            for dx, dy in NEIGH:
                a, b = ox + dx, oy + dy
                if not (0 <= a < 19 and 0 <= b < 19):
                    cells.append(3)
                else:
                    v = bd[a * 19 + b]
                    cells.append(0 if v == 0 else (1 if v == mine else 2))
            dx, dy = x - ox, y - oy
            near = max(abs(dx), abs(dy)) <= 2
            best = None
            for t, sh in zip(_G, _SH):
                code = 0
                for v, s in zip(cells, sh):
                    code |= v << s
                if near:
                    a, b = _g(t, dx, dy)
                    key = code * 32 + (a + 2) * 5 + (b + 2)
                else:
                    key = code * 32 + 31
                if best is None or key < best:
                    best = key
            out["resp"].append(best)
        adj_own = adj_opp = 0
        for nb in NB4[i]:
            if bd[nb] == mine:
                adj_own += 1
            elif bd[nb] != 0:
                adj_opp += 1
        ncap, l, sz, at = _play(bd, i, c)
        out["tac"].append(f"{0 if n < 50 else (1 if n < 150 else 2)}{min(ncap, 2)}{1 if at else 0}{min(len(l), 4)}{min(adj_own, 2)}{min(adj_opp, 2)}")
        if p_at is not None and last_opp is not None:
            r = "cap" if ncap else ("ext" if i == p_at[1] else ("near" if max(abs(x - last_opp[0]), abs(y - last_opp[1])) <= 2 else "far"))
            out["atk"].append(f"A{_sb(p_at[0])}{r}")
        if p_cap is not None:
            out["atk"].append(f"K{_sb(p_cap[0])}{'y' if i == p_cap[1] else 'n'}")
        a, b = min(x, 18 - x), min(y, 18 - y)
        if a > b:
            a, b = b, a
        out["line"].append(ph * 100 + a * 10 + b)
        if k_my <= 30:
            out["apos"].append(f"{wp}{(k_my - 1) // 5}:{x},{y}")
        out["areg"].append(f"{wp}{ph}:{_REG[x]}{_REG[y]}")
        p_at = p_cap = None
    return out


def game_counters(sgf, me, old=True):
    """一盤 → ({特徵: Counter}, {特徵: 分母增量})；old=True 時連現有的六種習慣一起算。"""
    f = tokens(sgf, me)
    if old:
        f.update(H.feats(sgf, list(OLD), me))
    cnt = {n: Counter(set(t) if n in SETF else t) for n, t in f.items()}
    tn = {n: (1 if n in SETF else len(t)) for n, t in f.items()}
    return cnt, tn


# ---------------- 計分 ----------------

def _matrix(counters, vocab):
    from scipy import sparse
    r, c, d = [], [], []
    for g, ct in enumerate(counters):
        for t, k in ct.items():
            j = vocab.get(t)
            if j is not None:
                r.append(g)
                c.append(j)
                d.append(k)
    return sparse.csr_matrix((np.array(d, np.float32), (np.array(r, np.int64), np.array(c, np.int64))), shape=(len(counters), len(vocab)))


def _prep(feat, cg, ctn, gcand, C, qg, bg):
    """cg／qg：候選盤、題目盤的 Counter 清單；回傳 vocab、候選人計數（C×V 稠密）、分母、全體機率 pg、題目盤的稀疏矩陣。"""
    g_cnt, g_tot = bg
    vocab = {}
    for ct in qg:
        for t in ct:
            if t not in vocab:
                vocab[t] = len(vocab)
    V = len(vocab)
    Gm = _matrix(cg, vocab)
    from scipy import sparse
    A = sparse.csr_matrix((np.ones(len(cg), np.float32), (gcand, np.arange(len(cg)))), shape=(C, len(cg)))
    cc = np.asarray((A @ Gm).todense(), np.float32)
    N = np.bincount(gcand, weights=np.asarray(ctn, float), minlength=C)
    pg = np.array([(g_cnt[feat].get(t, 0) + 0.5) / g_tot[feat] for t in vocab], np.float64)
    return vocab, V, Gm, cc, N, pg, _matrix(qg, vocab)


def _game_scores(Qm, cc, N, pg, a, s):
    """每盤題目棋對每位候選人的對數似然比（G×C）。s=None → multinomial；否則 Dirichlet-multinomial（濃度 s）。"""
    from scipy import sparse
    lden = np.log(N + a)
    if s is None:
        M = np.log(cc + a * pg[None, :]) - np.log(pg)[None, :]
        K = np.asarray(Qm.sum(1)).ravel().astype(float)
        return np.asarray(Qm.astype(np.float64) @ M.T) - K[:, None] * lden[None, :]
    th = (cc + a * pg[None, :]) / (N + a)[:, None]                 # C×V
    coo = Qm.tocoo()
    out = np.zeros((Qm.shape[0], cc.shape[0]))
    j = 0
    while True:
        sel = coo.data > j
        if not sel.any():
            break
        cols = np.unique(coo.col[sel])
        remap = np.zeros(Qm.shape[1], np.int64)
        remap[cols] = np.arange(len(cols))
        Bj = sparse.csr_matrix((np.ones(int(sel.sum()), np.float32), (coo.row[sel], remap[coo.col[sel]])), shape=(Qm.shape[0], len(cols)))
        Dj = np.log(s * th[:, cols] + j) - np.log(s * pg[cols] + j)[None, :]
        out += np.asarray(Bj @ Dj.T.astype(np.float32))
        j += 1
    return out


def score_real(feat, cg, ctn, gcand, C, qg, qq, Q, bg, s=None, alpha=None):
    """真題：cg／ctn／gcand = 候選盤的 Counter、分母增量、屬於哪位候選人；qg／qq = 題目盤的 Counter、屬於哪一題。回傳 Q×C。"""
    a = ALPHA[feat] if alpha is None else alpha
    vocab, V, Gm, cc, N, pg, Qm = _prep(feat, cg, ctn, gcand, C, qg, bg)
    SG = _game_scores(Qm, cc, N, pg, a, s)
    S = np.zeros((Q, C))
    np.add.at(S, qq, SG)
    return S


def score_lno(feat, cg, ctn, gcand, C, Qc, QH, bg, s=None, alpha=None):
    """留 n 盤自測：每題 = 候選人 Qc[q] 留出 QH[q] 那幾盤；其他候選人用全部的盤，正解候選人扣掉留出盤。回傳 Q×C。"""
    a = ALPHA[feat] if alpha is None else alpha
    vocab, V, Gm, cc, N, pg, Qm = _prep(feat, cg, ctn, gcand, C, cg, bg)
    SG = _game_scores(Qm, cc, N, pg, a, s)
    S = np.stack([SG[h].sum(0) for h in QH])
    Qd = Qm.tocsr()
    tn = np.asarray(ctn, float)
    lpg = np.log(pg)
    for qi, (c0, h) in enumerate(zip(Qc, QH)):
        held = np.asarray(Qd[h].sum(0)).ravel()
        idx = np.nonzero(held)[0]
        n0 = cc[c0, idx] - held[idx]
        den = N[c0] - tn[h].sum()
        if s is None:
            S[qi, c0] = (held[idx] * (np.log(n0 + a * pg[idx]) - lpg[idx])).sum() - held[idx].sum() * np.log(den + a)
        else:
            th = np.zeros(V)
            th[idx] = (n0 + a * pg[idx]) / (den + a)
            tot = 0.0
            for g in h:
                row = Qd[g]
                ti, k = row.indices, row.data
                for j in range(int(k.max()) if len(k) else 0):
                    m = k > j
                    tot += (np.log(s * th[ti[m]] + j) - np.log(s * pg[ti[m]] + j)).sum()
            S[qi, c0] = tot
    return S
