"""連續片段神經網路（序列模型）：一盤棋的連續多手 → 一個「這盤棋的風格」向量。

依據：McIlroy-Young et al., NeurIPS 2021, "Detecting Individual Decision-Making Style:
Exploring Behavioral Stylometry in Chess"（arXiv 2208.01366）第 3 節：
  每一手 → SE-ResNet（6 塊、64 通道、SE 壓縮比 8）→ 全域平均 → 投影
  → Transformer（前置 LayerNorm、正弦位置編碼、沒有 CLS token、輸出取平均）→ MLP → 512 維、L2 正規化
跟論文不同的地方（理由見 PLAN_序列模型.md）：
  - Transformer 4 層 × 256 維 × 4 頭（論文 12 × 1024 × 8）：我們的資料約為論文的 1.5%
  - 位置編碼用「這一手在整盤棋的位置」（絕對位置）：訓練時取的是隨機一段，推論時給整盤，
    用絕對位置兩邊才一致，而且模型知道哪幾手是開局
損失：GE2E softmax（Wan et al., ICASSP 2018；arXiv 1710.10467）
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.utils.checkpoint

IN_CH = 17          # 沿用已抽好的窗口：自己 8 步 + 對手 8 步 + 顏色
MAX_POS = 512       # 一盤棋最多幾手（黑或白一方）；超過的截掉


class SEBlock(nn.Module):
    def __init__(self, ch, reduction=8):
        super().__init__()
        self.conv1 = nn.Conv2d(ch, ch, 3, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(ch)
        self.conv2 = nn.Conv2d(ch, ch, 3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(ch)
        self.fc1 = nn.Linear(ch, ch // reduction)
        self.fc2 = nn.Linear(ch // reduction, ch)

    def forward(self, x):
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        s = out.mean((2, 3))
        s = torch.sigmoid(self.fc2(F.relu(self.fc1(s))))
        return F.relu(out * s[:, :, None, None] + x)


class MoveEncoder(nn.Module):
    """一個窗口（某一手下之前的 8 步歷史）→ 向量。"""

    def __init__(self, ch=64, blocks=6):
        super().__init__()
        self.stem = nn.Sequential(nn.Conv2d(IN_CH, ch, 3, padding=1, bias=False), nn.BatchNorm2d(ch), nn.ReLU())
        self.blocks = nn.ModuleList([SEBlock(ch) for _ in range(blocks)])
        self.out_dim = ch

    def forward(self, x, checkpoint=False):
        x = self.stem(x)
        for b in self.blocks:
            if checkpoint and x.requires_grad:
                # 省記憶體：反向傳播時重算這一塊（一個 batch 有上萬個窗口）
                x = torch.utils.checkpoint.checkpoint(b, x, use_reentrant=False)
            else:
                x = b(x)
        return x.mean((2, 3))


def sinusoid(n, d):
    pos = torch.arange(n, dtype=torch.float32)[:, None]
    div = torch.exp(torch.arange(0, d, 2, dtype=torch.float32) * (-math.log(10000.0) / d))
    pe = torch.zeros(n, d)
    pe[:, 0::2] = torch.sin(pos * div)
    pe[:, 1::2] = torch.cos(pos * div)
    return pe


class GameEncoder(nn.Module):
    def __init__(self, ch=64, blocks=6, d_model=256, layers=4, heads=4, embed_dim=512):
        super().__init__()
        self.move = MoveEncoder(ch, blocks)
        self.proj = nn.Linear(self.move.out_dim, d_model)
        self.register_buffer("pe", sinusoid(MAX_POS, d_model), persistent=False)
        layer = nn.TransformerEncoderLayer(d_model, heads, dim_feedforward=2 * d_model, dropout=0.1,
                                           activation="gelu", batch_first=True, norm_first=True)
        self.encoder = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(d_model)
        self.head = nn.Sequential(nn.Linear(d_model, embed_dim), nn.GELU(), nn.Linear(embed_dim, embed_dim))

    def forward(self, windows, pos, mask, checkpoint=False):
        """windows：(G, L, 17, 19, 19)；pos：(G, L) 這一手在整盤棋的序號；mask：(G, L) True = 有這一手。
        回傳 (G, embed_dim)，已 L2 正規化。"""
        G, L = mask.shape
        flat = windows[mask]                                   # 只算真的有的窗口
        v = self.move(flat.float(), checkpoint=checkpoint)
        tok = torch.zeros(G, L, v.shape[1], device=v.device, dtype=v.dtype)
        tok[mask] = v
        h = self.proj(tok) + self.pe[pos.clamp(max=MAX_POS - 1)]
        h = self.encoder(h, src_key_padding_mask=~mask)
        h = self.norm(h)
        m = mask.unsqueeze(-1).to(h.dtype)
        h = (h * m).sum(1) / m.sum(1).clamp(min=1)
        return F.normalize(self.head(h), dim=-1)


class GE2E(nn.Module):
    """Wan et al. 2018，softmax 版本。e：(N, M, D) 已正規化。
    S[ji,k] = w·cos(e_ji, c_k) + b；k = j 時用排除自己的中心 c_j^(-i)。w > 0。"""

    def __init__(self, w=10.0, b=-5.0):
        super().__init__()
        self.w = nn.Parameter(torch.tensor(w))
        self.b = nn.Parameter(torch.tensor(b))

    def forward(self, e):
        N, M, _ = e.shape
        cent = e.mean(1)                                       # (N, D)
        excl = (e.sum(1, keepdim=True) - e) / (M - 1)          # (N, M, D) 排除自己的中心
        cos_all = torch.einsum("nmd,kd->nmk", e, F.normalize(cent, dim=-1))
        cos_own = F.cosine_similarity(e, excl, dim=-1)         # (N, M)
        idx = torch.arange(N, device=e.device)
        cos_all = cos_all.clone()
        cos_all[idx, :, idx] = cos_own
        S = self.w.clamp(min=1e-6) * cos_all + self.b
        target = idx[:, None].expand(N, M)
        # Wan 2018 式 (10)：總損失是所有 e_ji 的加總（不是平均）；搭配梯度範數上限 3
        loss = F.cross_entropy(S.reshape(N * M, N), target.reshape(-1), reduction="sum")
        acc = (S.argmax(-1) == target).float().mean()
        return loss, acc
