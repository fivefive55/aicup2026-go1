"""兩協方差 PLDA（Ioffe, ECCV 2006；Prince & Elder, ICCV 2007）＋長度正規化（Garcia-Romero & Espy-Wilson, Interspeech 2011）。
2026/11/13 三家討論的共識：用大量「別的玩家」學「同一人每盤之間的變化」和「人與人之間的差別」，取代只用候選池估的高斯判別。
  1. 減均值 → 類內共變異數白化（往 tr/D·I 收縮 alpha）→ 長度正規化
  2. 在正規化後的空間再估一次類內 W、類間 B（16 盤均值的共變異數減 W/m）→ 同時對角化 → 取 B 最大的 k 個方向 ψ
  3. 打分用集合似然比：候選 n_e 盤、題目 n_t 盤
       Q(n, z̄) = n² Σ ψ_i/(1+nψ_i) z̄_i²,  LLR = ½(Q(n_e+n_t, z̄_both) − Q(n_e, z̄_e) − Q(n_t, z̄_t))
"""
import numpy as np


def _inv_sqrt(S):
    w, V = np.linalg.eigh(S)
    return V @ np.diag(1 / np.sqrt(np.maximum(w, 1e-10))) @ V.T


class PLDA:
    def __init__(self, k=128, alpha=0.1):
        self.k, self.alpha = k, alpha

    def fit(self, X, y):
        X = np.asarray(X, np.float64)
        y = np.asarray(y)
        self.mu = X.mean(0)
        Xc = X - self.mu
        D = X.shape[1]
        Sw = self._within(Xc, y)
        Sw = (1 - self.alpha) * Sw + self.alpha * np.trace(Sw) / D * np.eye(D)
        self.A = _inv_sqrt(Sw)
        Z = self._ln(Xc @ self.A)
        self.mu2 = Z.mean(0)
        Z = Z - self.mu2
        W2 = self._within(Z, y)
        T = _inv_sqrt(W2 + 1e-6 * np.eye(D))
        Z = Z @ T
        labs, inv, cnt = np.unique(y, return_inverse=True, return_counts=True)
        means = np.zeros((len(labs), D))
        np.add.at(means, inv, Z)
        means /= cnt[:, None]
        Bc = np.cov(means.T, bias=True) - np.eye(D) * np.mean(1.0 / cnt)
        w, V = np.linalg.eigh(Bc)
        idx = np.argsort(w)[::-1][:self.k]
        self.psi = np.maximum(w[idx], 0)
        self.P = T @ V[:, idx]
        return self

    @staticmethod
    def _within(Xc, y):
        labs, inv = np.unique(y, return_inverse=True)
        m = np.zeros((len(labs), Xc.shape[1]))
        np.add.at(m, inv, Xc)
        cnt = np.bincount(inv)
        m /= cnt[:, None]
        R = Xc - m[inv]
        return R.T @ R / max(len(R) - len(labs), 1)

    @staticmethod
    def _ln(Z):
        return Z / np.maximum(np.linalg.norm(Z, axis=1, keepdims=True), 1e-12) * np.sqrt(Z.shape[1])

    def transform(self, X):
        Z = self._ln((np.asarray(X, np.float64) - self.mu) @ self.A) - self.mu2
        return Z @ self.P

    def score(self, E, ne, Tq, nt):
        """E：候選人投影後的盤平均（C,k）、ne：每位候選人盤數（C,）；Tq：題目投影後的盤平均（Q,k）、nt：題目盤數（Q,）。回傳 (Q,C) LLR。"""
        psi = self.psi
        ne = np.asarray(ne, float)[None, :, None]
        nt = np.asarray(nt, float)[:, None, None]
        nb = ne + nt
        c = psi / (1 + nb * psi)
        e, t = E[None, :, :], Tq[:, None, :]
        Qb = (c * (ne * e + nt * t) ** 2).sum(-1)
        Qe = (ne[..., 0] ** 2) * ((psi / (1 + ne * psi)) * e ** 2).sum(-1)
        Qt = (nt[..., 0] ** 2) * ((psi / (1 + nt * psi)) * t ** 2).sum(-1)
        return 0.5 * (Qb - Qe - Qt)
