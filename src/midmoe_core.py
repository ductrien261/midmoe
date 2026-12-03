"""midmoe_core — module dùng chung cho mọi notebook P2/P3/P4 của bản sửa MIDMoE.

Nội dung
  1. Nạp dữ liệu P1 (us_v2 / vn_v2) và kiểm tra.
  2. Đánh giá: danh mục top-K giữ 1 phiên (h1) và 5 tầng xoay vòng giữ 5 phiên (h5),
     Sharpe, lợi suất tích luỹ, nDCG@5, MaxDD, turnover, phí giao dịch, bootstrap khối ghép cặp + Holm.
  3. Mô hình MIDMoE (port từ notebook midmoe-model-train, sửa: suy luận tất định eps = 0,
     SSAM chia sqrt(F) thay vì sqrt(N)) và các baseline cũ.
  4. MASTER (Li et al., AAAI 2024) — chép nguyên lớp từ repo chính thức SJTU-DMTai/MASTER.
  5. StockMixer (Fan & Shen, AAAI 2024) — chép nguyên lớp từ repo chính thức SJTU-DMTai/StockMixer.
  6. Vòng huấn luyện cho từng họ mô hình và bộ chạy song song nhiều GPU (mỗi GPU một tiến trình).

Quy ước: x có dạng (W, 1, T, N, D) — W cửa sổ (mỗi cửa sổ = một ngày quyết định), y1 (W, N) là lợi suất
từ giá đóng cửa ngày cuối cửa sổ tới giá đóng cửa phiên kế tiếp.
"""
import os, io, json, glob, math, copy, time, random, traceback
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

CORE_VERSION = 'p2-core-9'

# 1. DỮ LIỆU

def find_one(pattern, root='/kaggle/input'):
    hits = sorted(glob.glob(os.path.join(root, '**', pattern), recursive=True))
    if not hits:
        raise FileNotFoundError(f'Không tìm thấy {pattern} trong {root} — kiểm tra đã Add Input chưa.')
    if len(hits) > 1:
        print(f'[cảnh báo] {pattern} có {len(hits)} bản, dùng bản đầu: {hits[0]}')
    return hits[0]


def split_tail(s, frac, embargo=5):
    """v9: tách val = `frac` cửa sổ CUỐI của một split; bỏ `embargo` cửa sổ trước val để nhãn y5 của train
    không chạm vào giai đoạn val. Trả về (train, val)."""
    n = len(s['y1']); nv = int(round(n * frac))
    cut = lambda a, b: {k: (v[a:b] if isinstance(v, np.ndarray) and len(v) == n else v) for k, v in s.items()}
    return cut(0, n - nv - embargo), cut(n - nv, n)


def load_market(market='us', root='/kaggle/input', with_news=True, vn_val_frac=None):
    """Trả về dict: splits{name: {...}}, graph, tickers, dir.
    US: train/val/test/y2020 trong thư mục us_v2. VN: vn_train/vn_test trong vn_v2;
    v9: vn_val_frac (vd 0.2) tách val từ cuối vn_train (embargo 5 cửa sổ) để dừng sớm."""
    if market == 'us':
        d = os.path.dirname(find_one('us_v2/train_cube.npz', root))
        names = ['train', 'val', 'test', 'y2020']
        files = {n: f'{d}/{n}_cube.npz' for n in names}
    elif market == 'vn':
        d = os.path.dirname(find_one('vn_v2/vn_train_cube.npz', root))
        names = ['train', 'test']
        files = {n: f'{d}/vn_{n}_cube.npz' for n in names}
    else:
        raise ValueError(market)
    splits = {}
    for n, f in files.items():
        z = np.load(f, allow_pickle=False)
        s = {'x': z['x'].astype(np.float32), 'y1': z['y1'].astype(np.float32), 'y5': z['y5'].astype(np.float32),
             'm5': z['m5'].astype(np.float32),
             'dates': pd.to_datetime(z['window_end_date']).values, 'label_dates': pd.to_datetime(z['label_date']).values}
        if with_news:
            s['news_emb'] = z['news_emb'].astype(np.float32)
            s['news_mask'] = z['news_mask'].astype(np.float32)
        else:
            W, N = s['y1'].shape
            s['news_emb'] = np.zeros((W, N, 1), np.float32)
            s['news_mask'] = np.zeros((W, N), np.float32)
        assert np.isfinite(s['x']).all() and np.isfinite(s['y1']).all(), f'NaN/Inf trong {f}'
        splits[n] = s
    if market == 'vn' and vn_val_frac:
        splits['train'], splits['val'] = split_tail(splits['train'], vn_val_frac)
        splits = {k: splits[k] for k in ('train', 'val', 'test')}
    graph = np.load(f'{d}/sector_graph.npy').astype(np.float32)
    tickers = json.load(open(f'{d}/tickers_order.json'))
    N = len(tickers)
    for n, s in splits.items():
        assert s['x'].shape[3] == N and s['y1'].shape[1] == N, (n, s['x'].shape, N)
    return {'splits': splits, 'graph': graph, 'tickers': tickers, 'dir': d, 'market': market}


def describe(data):
    for n, s in data['splits'].items():
        print(f"{n:6s} x={tuple(s['x'].shape)} | {str(s['dates'][0])[:10]} -> {str(s['dates'][-1])[:10]} "
              f"| nhãn tới {str(s['label_dates'][-1])[:10]} | tin={s['news_mask'].mean():.3f}")
    print('N =', len(data['tickers']), '| thư mục:', data['dir'])


def norm_adj(graph):
    """Chuẩn hoá đối xứng D^-1/2 (A+I) D^-1/2 — giống notebook cũ."""
    N = graph.shape[0]
    A_hat = graph + np.eye(N, dtype=np.float32) * (graph.diagonal() == 0)
    deg = A_hat.sum(1)
    dis = np.zeros_like(deg); dis[deg > 0] = deg[deg > 0] ** -0.5
    return (dis[:, None] * A_hat * dis[None, :]).astype(np.float32)


def adj_mask(graph):
    return ((graph + np.eye(graph.shape[0])) > 0).astype(np.float32)


# 2. ĐÁNH GIÁ

def topk_index(P, k=5):
    """P: (..., N) -> chỉ số top-k theo điểm giảm dần. Hoà điểm: ưu tiên chỉ số nhỏ (ổn định)."""
    return np.argsort(-P, axis=-1, kind='stable')[..., :k]


def weights_topk(P, k=5):
    """(T, N) điểm -> (T, N) tỷ trọng 1/k trên top-k."""
    W = np.zeros_like(P, dtype=np.float64)
    np.put_along_axis(W, topk_index(P, k), 1.0 / k, axis=-1)
    return W


def weights_h5(P, k=5, hold=5):
    """5 tầng: mỗi ngày mở 1 tầng mới (top-k ngày đó) giữ `hold` phiên, mỗi tầng 1/hold vốn.
    Tỷ trọng ngày t = trung bình tỷ trọng top-k của các ngày t-hold+1..t (chỉ khi đủ hold tầng)."""
    W1 = weights_topk(P, k)
    T = len(W1)
    W = np.full_like(W1, np.nan)
    for t in range(hold - 1, T):
        W[t] = W1[t - hold + 1:t + 1].mean(0)
    return W


def portfolio_returns(W, Y):
    """W (T,N) tỷ trọng quyết định ở cuối ngày t, Y (T,N) lợi suất t->t+1. Bỏ các ngày W NaN."""
    ok = ~np.isnan(W).any(1)
    return (W[ok] * Y[ok]).sum(1), ok


def turnover(W):
    """½ Σ|w_t − w_{t−1}| trung bình theo ngày (bỏ trôi tỷ trọng trong ngày)."""
    W = W[~np.isnan(W).any(1)]
    if len(W) < 2:
        return np.nan, np.zeros(len(W))
    d = np.abs(np.diff(W, axis=0)).sum(1)
    traded = np.concatenate([[np.abs(W[0]).sum()], d])        # ngày đầu mua từ tiền mặt
    return 0.5 * d.mean(), traded


def sharpe(R, axis=-1):
    R = np.asarray(R, dtype=np.float64)
    return R.mean(axis) / (R.std(axis) + 1e-12)


def max_drawdown(R):
    c = np.cumprod(1 + np.asarray(R, dtype=np.float64))
    peak = np.maximum.accumulate(np.concatenate([[1.0], c]))[1:]
    return float((1 - c / peak).max())


def quintile_grades(y, n_grades=5):
    """rel = min(floor(5·rank/N), 4), rank tăng dần theo y (giống bài)."""
    ranks = np.argsort(np.argsort(y, kind='stable'), kind='stable')
    return np.minimum((ranks * n_grades) // len(y), n_grades - 1)


def ndcg_at_k(P, Y, k=5, mask=None):
    disc = 1.0 / np.log2(np.arange(2, k + 2))
    vals = []
    for t in range(len(P)):
        if mask is not None and not mask[t]:
            continue
        g = quintile_grades(Y[t])
        top = topk_index(P[t], k)
        idcg = (np.sort(g)[::-1][:k] * disc).sum()
        vals.append((g[top] * disc).sum() / idcg if idcg > 0 else 0.0)
    return float(np.mean(vals)) if vals else np.nan


def evaluate(P, split, k=5, horizon='h1', cost_bps=0.0):
    """P (T,N) điểm của MỘT seed trên một split. Trả về dict chỉ số."""
    Y1 = split['y1'].astype(np.float64)
    assert P.shape == Y1.shape, (P.shape, Y1.shape)
    if horizon == 'h1':
        W = weights_topk(P, k)
        nd = ndcg_at_k(P, Y1, k)
    elif horizon == 'h5':
        W = weights_h5(P, k, 5)
        nd = ndcg_at_k(P, split['y5'], k, mask=split['m5'] > 0)
    else:
        raise ValueError(horizon)
    R, ok = portfolio_returns(W, Y1)
    to, traded = turnover(W)
    if cost_bps:
        R = R - cost_bps * 1e-4 * traded
    X = R - Y1[ok].mean(1)                     # lợi suất vượt đồng tỷ trọng cả universe (chốt 01/12, trước khi chạy MIDMoE)
    return {'SR': float(sharpe(R)), 'SR_excess': float(sharpe(X)), 'MeanExcess': float(X.mean()), 'SR_ann': float(sharpe(R) * np.sqrt(252)), 'CumRet': float(np.prod(1 + R) - 1),
            'MeanRet': float(R.mean()), 'nDCG@5': nd, 'MaxDD': max_drawdown(R), 'Turnover': float(to), 'days': int(len(R))}


def daily_returns(P, split, k=5, horizon='h1', cost_bps=0.0, excess=False):
    """P (S,T,N) -> R (S,T') lợi suất danh mục mỗi ngày cho từng seed.
    excess=True: trừ lợi suất đồng tỷ trọng cả universe cùng ngày (cho kiểm định information ratio)."""
    out = []
    Y = split['y1'].astype(np.float64)
    for p in P:
        W = weights_topk(p, k) if horizon == 'h1' else weights_h5(p, k, 5)
        R, ok = portfolio_returns(W, Y)
        if cost_bps:
            R = R - cost_bps * 1e-4 * turnover(W)[1]
        if excess:
            R = R - Y[ok].mean(1)
        out.append(R)
    return np.stack(out)


def evaluate_seeds(P, split, k=5, horizon='h1', cost_bps=0.0):
    df = pd.DataFrame([evaluate(p, split, k, horizon, cost_bps) for p in P])
    return df


def equal_weight_returns(split):
    return split['y1'].astype(np.float64).mean(1)


def block_bootstrap_index(T, n_boot=2000, block=5, seed=0):
    """Chỉ số bootstrap khối vòng (circular), dùng CHUNG cho mọi mô hình -> ghép cặp theo ngày."""
    rng = np.random.RandomState(seed)
    nb = int(np.ceil(T / block))
    starts = rng.randint(0, T, size=(n_boot, nb))
    return ((starts[:, :, None] + np.arange(block)) % T).reshape(n_boot, -1)[:, :T]


def boot_sharpe(R, idx):
    """R (S,T) -> (n_boot,) Sharpe trung bình qua seed trên các mẫu ngày bootstrap."""
    R = np.atleast_2d(R)
    return sharpe(R[:, idx], axis=-1).mean(0)


def holm(p):
    p = np.asarray(p, dtype=float); order = np.argsort(p); m = len(p)
    adj = np.empty(m); run = 0.0
    for r, i in enumerate(order):
        run = max(run, (m - r) * p[i]); adj[i] = min(1.0, run)
    return adj


def paired_tests(Rdict, ref, others, n_boot=2000, block=5, seed=0):
    """Kiểm định ΔSR (ref − other) bằng bootstrap khối ghép cặp; p hai phía; Holm trên `others`."""
    T = np.atleast_2d(Rdict[ref]).shape[1]
    idx = block_bootstrap_index(T, n_boot, block, seed)
    bref = boot_sharpe(Rdict[ref], idx); sref = sharpe(np.atleast_2d(Rdict[ref]), -1).mean()
    rows = []
    for o in others:
        assert np.atleast_2d(Rdict[o]).shape[1] == T, f'{o}: số ngày khác {ref}'
        so = sharpe(np.atleast_2d(Rdict[o]), -1).mean()
        d_hat = sref - so; d_b = bref - boot_sharpe(Rdict[o], idx)
        p = (1 + np.sum(np.abs(d_b - d_hat) >= abs(d_hat))) / (1 + n_boot)
        lo, hi = np.percentile(d_b, [2.5, 97.5])
        rows.append({'ref': ref, 'vs': o, 'SR_ref': sref, 'SR_vs': so, 'dSR': d_hat, 'CI95_lo': lo, 'CI95_hi': hi, 'p_raw': p})
    df = pd.DataFrame(rows)
    if len(df):
        df['p_holm'] = holm(df['p_raw'].values)
    return df


# 3. MIDMoE + BASELINE CŨ

class MarketConvFlatten1D(nn.Module):
    def __init__(self, N, D, F_dim, hidden=192):
        super().__init__()
        self.N = N
        self.conv = nn.Conv1d(N * D, hidden, kernel_size=1)
        self.proj = nn.Linear(hidden, F_dim)

    def forward(self, x):
        B, _, T, N, D = x.shape
        xt = x.squeeze(1).reshape(B, T, N * D).permute(0, 2, 1)
        feat = torch.relu(self.conv(xt)).mean(dim=2)
        return self.proj(feat).unsqueeze(1).expand(-1, self.N, -1)


class MarketConv2D(nn.Module):
    def __init__(self, N, D, F_dim, kernel_n=5, kernel_d=3, hidden=32):
        super().__init__()
        pad_n, pad_d = kernel_n // 2, kernel_d // 2
        self.conv1 = nn.Conv2d(1, hidden, kernel_size=(kernel_n, kernel_d), padding=(pad_n, pad_d))
        self.conv2 = nn.Conv2d(hidden, hidden, kernel_size=(kernel_n, kernel_d), padding=(pad_n, pad_d))
        self.proj = nn.Linear(hidden * D, F_dim)

    def forward(self, x):
        B, _, T, N, D = x.shape
        h = torch.relu(self.conv1(x.squeeze(1).reshape(B * T, 1, N, D)))
        h = torch.relu(self.conv2(h))
        h = h.reshape(B, T, -1, N, D).mean(dim=1)
        return self.proj(h.permute(0, 2, 1, 3).reshape(B, N, -1))


class MarketConv3D(nn.Module):
    def __init__(self, N, D, F_dim, kernel_t=3, kernel_n=5, kernel_d=3, hidden=32):
        super().__init__()
        pad = (kernel_t // 2, kernel_n // 2, kernel_d // 2)
        self.conv1 = nn.Conv3d(1, hidden, kernel_size=(kernel_t, kernel_n, kernel_d), padding=pad)
        self.conv2 = nn.Conv3d(hidden, hidden, kernel_size=(kernel_t, kernel_n, kernel_d), padding=pad)
        self.proj = nn.Linear(hidden * D, F_dim)

    def forward(self, x):
        B, _, T, N, D = x.shape
        h = torch.relu(self.conv2(torch.relu(self.conv1(x)))).mean(dim=2)
        return self.proj(h.permute(0, 2, 1, 3).reshape(B, N, -1))


class ZeroMarketConv(nn.Module):
    def __init__(self, N, F_dim):
        super().__init__(); self.N, self.F_dim = N, F_dim

    def forward(self, x):
        return torch.zeros(x.shape[0], self.N, self.F_dim, device=x.device, dtype=x.dtype)


def build_market_conv(kind, N, D, F_dim, **kw):
    if kind == 'flatten1d': return MarketConvFlatten1D(N, D, F_dim)
    if kind == 'conv2d': return MarketConv2D(N, D, F_dim, hidden=kw.get('conv2d_hidden', 32))
    if kind == 'conv3d': return MarketConv3D(N, D, F_dim)
    if kind == 'no_market': return ZeroMarketConv(N, F_dim)
    raise ValueError(kind)


class GraphEmbed(nn.Module):
    def __init__(self, in_dim, F_dim):
        super().__init__(); self.proj = nn.Linear(in_dim, F_dim)

    def forward(self, x_flat, A_norm):
        return self.proj(torch.einsum('nm,bmf->bnf', A_norm, x_flat))


class NewsProj(nn.Module):
    def __init__(self, emb_dim, F_dim, dropout=0.1):
        super().__init__()
        self.fc = nn.Linear(emb_dim, F_dim); self.dropout = nn.Dropout(dropout)

    def forward(self, news_emb, news_mask):
        return self.dropout(F.leaky_relu(self.fc(news_emb))) * news_mask.unsqueeze(-1)


class FourierMLPExpert(nn.Module):
    def __init__(self, in_dim, F_dim, hidden=64, num_fourier=16, dropout=0.1, fourier_scale='paper'):
        super().__init__()
        # 'paper' = bản nộp: B ~ 2·N(0,1) trên in_dim = 112 chiều -> góc 2π·x·B cỡ ±80 rad, đặc trưng gần như băm ngẫu nhiên.
        # 'unit'  = v2: B ~ N(0, 1/in_dim) -> góc cỡ ±2π, đặc trưng Fourier tần số thấp/vừa, học được (Tancik et al. 2020).
        sc = 2.0 if fourier_scale == 'paper' else 1.0 / math.sqrt(in_dim)
        self.register_buffer('Bf', torch.randn(in_dim, num_fourier) * sc)
        self.fc1 = nn.Linear(num_fourier * 2, hidden); self.fc2 = nn.Linear(hidden, hidden); self.fc3 = nn.Linear(hidden, 1)
        self.film1 = nn.Linear(F_dim * 2, hidden * 2); self.film2 = nn.Linear(F_dim * 2, hidden * 2)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x_in, G_shared, local_context):
        N_ = x_in.shape[1]
        combined = torch.cat([G_shared.unsqueeze(1).expand(-1, N_, -1), local_context], dim=-1)
        proj = 2 * math.pi * (x_in @ self.Bf)
        h = self.fc1(torch.cat([torch.sin(proj), torch.cos(proj)], dim=-1))
        s1, b1 = self.film1(combined).chunk(2, dim=-1)
        h = self.dropout(torch.relu(h * (1 + s1) + b1))
        h = self.fc2(h)
        s2, b2 = self.film2(combined).chunk(2, dim=-1)
        h = self.dropout(torch.relu(h * (1 + s2) + b2))
        return self.fc3(h).squeeze(-1)


class ConditionEncoder(nn.Module):
    def __init__(self, F_dim, dropout=0.1):
        super().__init__()
        self.ln_market, self.ln_ts, self.ln_news, self.ln_graph = (nn.LayerNorm(F_dim) for _ in range(4))
        self.fuse = nn.Sequential(nn.Linear(F_dim * 4, F_dim), nn.LeakyReLU(), nn.Dropout(dropout))

    def forward(self, m, ts, n, g):
        return self.fuse(torch.cat([self.ln_market(m), self.ln_ts(ts), self.ln_news(n), self.ln_graph(g)], dim=-1))


def make_beta_schedule(K, beta1=1e-4, betaK=0.2):
    k = torch.arange(1, K + 1, dtype=torch.float32)
    betas = ((K - k) / (K - 1) * math.sqrt(beta1) + (k - 1) / (K - 1) * math.sqrt(betaK)) ** 2
    alphas = 1 - betas
    return betas, alphas, torch.cumprod(alphas, dim=0)


class StepEmbedding(nn.Module):
    def __init__(self, dim):
        super().__init__(); self.dim = dim

    def forward(self, k):
        half = self.dim // 2
        freqs = torch.exp(-math.log(10000) * torch.arange(half, dtype=torch.float32, device=k.device) / half)
        args = k.float().unsqueeze(-1) * freqs.unsqueeze(0)
        return torch.cat([torch.sin(args), torch.cos(args)], dim=-1)


class TransformerBlock(nn.Module):
    def __init__(self, dim, heads, dropout=0.1, use_context=True):
        super().__init__()
        self.mha = nn.MultiheadAttention(dim, heads, batch_first=True, dropout=dropout)
        self.ln1 = nn.LayerNorm(dim)
        self.ffn = nn.Sequential(nn.Linear(dim, 4 * dim), nn.GELU(), nn.Dropout(dropout), nn.Linear(4 * dim, dim))
        self.ln2 = nn.LayerNorm(dim)
        self.con_proj = nn.Linear(dim, dim)
        self.use_context = use_context

    def forward(self, e, context):
        a, _ = self.mha(e, e, e)
        e = self.ln1(a + e)
        c = self.con_proj(context) if self.use_context else 0.0
        return self.ln2(self.ffn(e) + c + e)


class DIT(nn.Module):
    def __init__(self, in_dim, dim, heads, num_blocks, num_middle, G_dim, dropout=0.1, use_context=True):
        super().__init__()
        self.in_proj = nn.Linear(in_dim, dim); self.step_emb = StepEmbedding(dim)
        self.blocks = nn.ModuleList([TransformerBlock(dim, heads, dropout, use_context) for _ in range(num_blocks)])
        self.out_proj = nn.Linear(dim, in_dim)
        self.param_mlp = nn.Sequential(nn.Linear(dim, dim), nn.GELU(), nn.Linear(dim, dim), nn.GELU(),
                                       nn.Linear(dim, dim), nn.GELU(), nn.Linear(dim, num_middle * G_dim))
        self.num_middle, self.G_dim = num_middle, G_dim

    def forward(self, x_k, k_idx, context):
        e = self.in_proj(x_k) + self.step_emb(k_idx).unsqueeze(1)
        for blk in self.blocks:
            e = blk(e, context)
        G = self.param_mlp(e.mean(dim=1)).view(-1, self.num_middle, self.G_dim)
        return self.out_proj(e), G


class MiddleExpert(nn.Module):
    def __init__(self, num_bottom, G_dim):
        super().__init__(); self.phi = nn.Parameter(torch.randn(num_bottom, G_dim) * 0.1)

    def forward(self, G_i):
        return G_i.unsqueeze(1) * self.phi.unsqueeze(0)


def sparsemax(z, dim=-1):
    z_sorted, _ = torch.sort(z, dim=dim, descending=True)
    z_cumsum = z_sorted.cumsum(dim=dim)
    k = torch.arange(1, z.size(dim) + 1, device=z.device, dtype=z.dtype)
    shape = [1] * z.dim(); shape[dim] = -1
    k = k.view(*shape)
    support = (1 + k * z_sorted) > z_cumsum
    k_z = support.sum(dim=dim, keepdim=True).clamp(min=1)
    tau = (z_cumsum.gather(dim, k_z - 1) - 1) / k_z.to(z.dtype)
    return torch.clamp(z - tau, min=0)


class SSAMLevel(nn.Module):
    """Sửa so với bản nộp: chia sqrt(F) (số chiều của Q, K) thay vì sqrt(N) — R1.9."""
    def __init__(self, N, F_dim, noise_std=0.05, joint=True, scale='F'):
        super().__init__()
        self.Wq = nn.Linear(N, F_dim, bias=False); self.Wk = nn.Linear(N, F_dim, bias=False)
        self.scale = math.sqrt(F_dim if scale == 'F' else N)          # 'N' = đúng bản nộp (để đối chiếu)
        self.noise_std = noise_std; self.joint = joint

    def forward(self, O):
        B, E, _ = O.shape
        S = self.Wq(O) @ self.Wk(O).transpose(-1, -2) / self.scale
        if self.joint:      # chuẩn hoá trên cả ma trận E×E (bài)
            attn = torch.softmax(S.reshape(B, -1), dim=-1).reshape(B, E, E)
        else:               # chuẩn hoá theo hàng (so sánh cho R1.9)
            attn = torch.softmax(S, dim=-1)
        imp = attn.sum(dim=-1)
        if self.training and self.noise_std > 0:
            imp = imp + torch.randn_like(imp) * self.noise_std
        w = sparsemax(imp, dim=-1)
        return torch.einsum('be,ben->bn', w, O), w


class MeanSSAM(nn.Module):
    def forward(self, O):
        w = torch.full(O.shape[:2], 1.0 / O.shape[1], device=O.device, dtype=O.dtype)
        return torch.einsum('be,ben->bn', w, O), w


class MarketMoE(nn.Module):
    """MIDMoE. Khác bản cũ: (i) lúc eval eps = 0 nên dự đoán tất định (P0-3);
    (ii) các công tắc ablation nằm trong cấu hình: use_news, use_graph, const_G, ssam ('joint'|'row'|'mean'),
    dit_context (DIT có nhận ngữ cảnh hay không — thí nghiệm R1.4)."""
    def __init__(self, N, T, D, news_emb_dim, A_norm, market_conv_type='conv3d', F_dim=20, dit_dim=32, dit_heads=4,
                 dit_blocks=2, num_middle=3, num_bottom=3, diffusion_K=100, beta1=1e-4, betaK=0.2,
                 use_news=True, use_graph=True, const_G=False, ssam='joint', dit_context=True, conv2d_hidden=32, ssam_scale='F',
                 fourier_scale='paper'):
        super().__init__()
        self.N, self.T, self.D = N, T, D
        self.num_middle, self.num_bottom, self.K = num_middle, num_bottom, diffusion_K
        self.use_news, self.const_G = use_news, const_G
        A = torch.as_tensor(A_norm, dtype=torch.float32) if use_graph else torch.eye(N)
        self.register_buffer('A_norm', A)
        self.register_buffer('alpha_bars', make_beta_schedule(diffusion_K, beta1, betaK)[2])
        self.market_conv = build_market_conv(market_conv_type, N, D, F_dim, conv2d_hidden=conv2d_hidden)
        self.ts_proj = nn.Sequential(nn.Linear(T * D, F_dim), nn.LeakyReLU())
        self.news_proj = NewsProj(news_emb_dim, F_dim)
        self.graph_embed = GraphEmbed(T * D, F_dim)
        self.cond_encoder = ConditionEncoder(F_dim)
        self.context_proj = nn.Linear(F_dim, dit_dim)
        self.dit = DIT(T * D, dit_dim, dit_heads, dit_blocks, num_middle, F_dim, use_context=dit_context)
        self.middle_experts = nn.ModuleList([MiddleExpert(num_bottom, F_dim) for _ in range(num_middle)])
        self.bottom_experts = nn.ModuleList([nn.ModuleList([FourierMLPExpert(T * D, F_dim, fourier_scale=fourier_scale) for _ in range(num_bottom)])
                                             for _ in range(num_middle)])
        if ssam == 'mean':
            self.ssam_b2m, self.ssam_m2t = MeanSSAM(), MeanSSAM()
        else:
            j = (ssam == 'joint')
            self.ssam_b2m, self.ssam_m2t = SSAMLevel(N, F_dim, joint=j, scale=ssam_scale), SSAMLevel(N, F_dim, joint=j, scale=ssam_scale)

    def forward(self, x, news_emb, news_mask):
        B, _, T, N, D = x.shape
        x_flat = x.squeeze(1).permute(0, 2, 1, 3).reshape(B, N, T * D)
        if not self.use_news:
            news_mask = torch.zeros_like(news_mask)
        context = self.cond_encoder(self.market_conv(x), self.ts_proj(x_flat),
                                    self.news_proj(news_emb, news_mask), self.graph_embed(x_flat, self.A_norm))
        if self.training:
            k_idx = torch.randint(0, self.K, (B,), device=x.device)
            eps = torch.randn_like(x_flat)
        else:                                   # tất định: bước nhỏ nhất, không nhiễu
            k_idx = torch.zeros(B, dtype=torch.long, device=x.device)
            eps = torch.zeros_like(x_flat)
        ab = self.alpha_bars[k_idx].view(-1, 1, 1)
        x_k = torch.sqrt(ab) * x_flat + torch.sqrt(1 - ab) * eps
        eps_theta, G = self.dit(x_k, k_idx, self.context_proj(context))
        if self.const_G:
            G = torch.ones_like(G)
        M = []
        for i in range(self.num_middle):
            Gb = self.middle_experts[i](G[:, i, :])
            O = torch.stack([self.bottom_experts[i][j](x_flat, Gb[:, j, :], context) for j in range(self.num_bottom)], 1)
            M.append(self.ssam_b2m(O)[0])
        R, _ = self.ssam_m2t(torch.stack(M, 1))
        return R, eps, eps_theta


class BaselineMLP(nn.Module):
    def __init__(self, T, D, hidden=32):
        super().__init__(); self.net = nn.Sequential(nn.Linear(T * D, hidden), nn.ReLU(), nn.Linear(hidden, 1))

    def forward(self, x, news_emb=None, news_mask=None):
        B, _, T, N, D = x.shape
        return self.net(x.squeeze(1).permute(0, 2, 1, 3).reshape(B, N, T * D)).squeeze(-1), None, None


class LSTMPerStock(nn.Module):
    def __init__(self, D, hidden=32):
        super().__init__(); self.lstm = nn.LSTM(D, hidden, batch_first=True); self.fc = nn.Linear(hidden, 1)

    def forward(self, x, news_emb=None, news_mask=None):
        B, _, T, N, D = x.shape
        _, (h, _) = self.lstm(x.squeeze(1).permute(0, 2, 1, 3).reshape(B * N, T, D))
        return self.fc(h[-1]).view(B, N), None, None


class GCNRank(nn.Module):
    def __init__(self, T, D, A_norm, F_dim=20, hidden=32):
        super().__init__()
        self.register_buffer('A_norm', torch.as_tensor(A_norm, dtype=torch.float32))
        self.graph_embed = GraphEmbed(T * D, F_dim)
        self.mlp = nn.Sequential(nn.Linear(F_dim, hidden), nn.ReLU(), nn.Linear(hidden, 1))

    def forward(self, x, news_emb=None, news_mask=None):
        B, _, T, N, D = x.shape
        h = self.graph_embed(x.squeeze(1).permute(0, 2, 1, 3).reshape(B, N, T * D), self.A_norm)
        return self.mlp(h).squeeze(-1), None, None


class GATLayer(nn.Module):
    def __init__(self, in_dim, out_dim, dropout=0.1, alpha=0.2):
        super().__init__()
        self.W = nn.Linear(in_dim, out_dim, bias=False); self.a = nn.Linear(2 * out_dim, 1, bias=False)
        self.leakyrelu = nn.LeakyReLU(alpha); self.dropout = nn.Dropout(dropout)

    def forward(self, h, mask):
        B, N, _ = h.shape
        Wh = self.W(h)
        e = self.leakyrelu(self.a(torch.cat([Wh.unsqueeze(2).expand(-1, -1, N, -1),
                                             Wh.unsqueeze(1).expand(-1, N, -1, -1)], dim=-1)).squeeze(-1))
        e = e.masked_fill(mask.unsqueeze(0) == 0, float('-inf'))
        return F.elu(torch.einsum('bij,bjd->bid', self.dropout(torch.softmax(e, dim=-1)), Wh))


class GATRank(nn.Module):
    def __init__(self, T, D, mask, hidden=32):
        super().__init__()
        self.register_buffer('mask', torch.as_tensor(mask, dtype=torch.float32))
        self.proj_in = nn.Linear(T * D, hidden); self.gat1 = GATLayer(hidden, hidden); self.gat2 = GATLayer(hidden, hidden)
        self.out = nn.Linear(hidden, 1)

    def forward(self, x, news_emb=None, news_mask=None):
        B, _, T, N, D = x.shape
        h = F.relu(self.proj_in(x.squeeze(1).permute(0, 2, 1, 3).reshape(B, N, T * D)))
        return self.out(self.gat2(self.gat1(h, self.mask), self.mask)).squeeze(-1), None, None


class TransformerPerStock(nn.Module):
    def __init__(self, T, D, dim=32, heads=4, num_layers=2, dropout=0.1):
        super().__init__()
        self.in_proj = nn.Linear(D, dim)
        self.pos_emb = nn.Parameter(torch.randn(1, T, dim) * 0.02)
        layer = nn.TransformerEncoderLayer(d_model=dim, nhead=heads, dim_feedforward=dim * 4, dropout=dropout, batch_first=True)
        self.encoder = nn.TransformerEncoder(layer, num_layers=num_layers)
        self.out = nn.Linear(dim, 1)

    def forward(self, x, news_emb=None, news_mask=None):
        B, _, T, N, D = x.shape
        h = self.encoder(self.in_proj(x.squeeze(1).permute(0, 2, 1, 3).reshape(B * N, T, D)) + self.pos_emb)
        return self.out(h[:, -1, :]).view(B, N), None, None


# ---------------- loss MIDMoE ----------------

def rank_loss(r, y, lam=1.0, huber_delta=0.05, pointwise_weight=0.1):
    """Huber (tổng theo mã) × w + λ × RankNet trung bình trên các cặp y_i ≠ y_j — giống notebook cũ & Eq. 19–21."""
    pointwise = F.huber_loss(r, y, delta=huber_delta, reduction='none').sum(dim=1)
    diff_r = r.unsqueeze(2) - r.unsqueeze(1)
    sign_y = torch.sign(y.unsqueeze(2) - y.unsqueeze(1))
    valid = (sign_y != 0).float()
    pairwise = (F.softplus(-diff_r * sign_y) * valid).sum(dim=(1, 2)) / (valid.sum(dim=(1, 2)) + 1e-8)
    return (pointwise_weight * pointwise + lam * pairwise).mean()


def dhmoe_loss(r, y, lam=8.0):
    """Eq. 15 của DHMoE (giữ như bản cũ) — dùng cho dòng 'DHMoE† loss gốc'."""
    point = ((r - y) ** 2).sum(dim=1)
    hinge = F.relu(-(r.unsqueeze(2) - r.unsqueeze(1)) * (y.unsqueeze(2) - y.unsqueeze(1))).sum(dim=(1, 2))
    return (point + lam * hinge).mean()


# 3b. DHMoE theo bài gốc (Chen & Wang, AAAI-25, tr. 11490–11499). 

class _DITBlockPaper(nn.Module):
    """Eq. 9–10: attention theo chiều mã (iTransformer), mỗi đầu dùng đủ F chiều, nối H đầu rồi W_m;
    chia sqrt(N) như bài; E_o = LN(FFN(E_m) + ConEmb(C_i))."""
    def __init__(self, dm, heads, cond_dim, dropout=0.1):
        super().__init__()
        self.h = heads
        self.Wq = nn.Linear(dm, dm * heads, bias=False); self.Wk = nn.Linear(dm, dm * heads, bias=False)
        self.Wv = nn.Linear(dm, dm * heads, bias=False)
        self.Wm = nn.Linear(dm * heads, dm); self.ln1 = nn.LayerNorm(dm)
        self.ffn = nn.Sequential(nn.Linear(dm, 4 * dm), nn.GELU(), nn.Dropout(dropout), nn.Linear(4 * dm, dm))  # [CHỌN] FFN chuẩn 4×
        self.con = nn.Linear(cond_dim, dm); self.ln2 = nn.LayerNorm(dm)

    def forward(self, e, cond):
        B, N, dm = e.shape
        q = self.Wq(e).view(B, N, self.h, dm).transpose(1, 2)
        k = self.Wk(e).view(B, N, self.h, dm).transpose(1, 2)
        v = self.Wv(e).view(B, N, self.h, dm).transpose(1, 2)
        a = torch.softmax(q @ k.transpose(-1, -2) / math.sqrt(N), dim=-1) @ v          # (B, H, N, dm)
        em = self.ln1(self.Wm(a.transpose(1, 2).reshape(B, N, self.h * dm)) + e)
        return self.ln2(self.ffn(em) + self.con(cond))


class _DITPaper(nn.Module):
    """Eq. 8: E_in = InvEmb(x_k) + StepEmb(k) (hai MLP một lớp); Z khối; nối đầu ra mọi khối -> Linear -> ε̂."""
    def __init__(self, P, dm=256, heads=4, blocks=4):
        super().__init__()
        self.inv = nn.Linear(P, dm); self.step_sin = StepEmbedding(dm); self.step = nn.Linear(dm, dm)
        self.blocks = nn.ModuleList([_DITBlockPaper(dm, heads, P) for _ in range(blocks)])
        self.out = nn.Linear(dm * blocks, P)

    def forward(self, xk, k, cond):
        e = self.inv(xk) + self.step(self.step_sin(k)).unsqueeze(1)
        outs = []
        for b in self.blocks:
            e = b(e, cond); outs.append(e)
        return self.out(torch.cat(outs, -1))


class _SSAMPaper(nn.Module):
    """Eq. 13: O (B, E, N); Q, K = O W_q, O W_k (W ∈ R^{N×F}); Softmax(QK^T/√N) theo hàng; RSum;
    + nhiễu Gauss (chỉ khi huấn luyện); Sparsemax -> trọng số E; kết quả = trọng số · O.
    [CHỌN] RSum = cộng dồn theo hàng (mỗi chuyên gia nhận bao nhiêu chú ý từ các chuyên gia khác); nếu cộng trong
    từng hàng của softmax theo hàng thì luôn = 1 và trọng số đều nhau, nên cách hiểu này là cách duy nhất có nghĩa."""
    def __init__(self, N, F_dim, noise_std=0.05):
        super().__init__()
        self.Wq = nn.Linear(N, F_dim, bias=False); self.Wk = nn.Linear(N, F_dim, bias=False)
        self.N, self.noise_std = N, noise_std

    def forward(self, O):
        att = torch.softmax(self.Wq(O) @ self.Wk(O).transpose(-1, -2) / math.sqrt(self.N), dim=-1)
        imp = att.sum(dim=-2)
        if self.training and self.noise_std > 0:
            imp = imp + torch.randn_like(imp) * self.noise_std
        w = sparsemax(imp, dim=-1)
        return torch.einsum('be,ben->bn', w, O), w


class DHMoEPaper(nn.Module):
    """DHMoE theo bài: 3 phương thức (chuỗi giá x^h, tin E_n — Eq. 6, đồ thị E_g — Eq. 7, SGC).
    a chuyên gia giữa chia đều cho 3 phương thức; mỗi chuyên gia giữa có b chuyên gia đáy, chuyên gia đáy chỉ nhận
    đầu vào của phương thức mình. DIT sinh tham số theo từng phương thức với điều kiện C_i (Eq. 10).
    Tham số chuyên gia đáy (W1..3, b1..3 của FourierMLP 3 lớp, Eq. 12) được SINH ra: G_i = MLP_G(x0) (4 lớp),
    G_{i,1:b} = G_i ⊙ φ_i (Eq. 11). Gộp SSAM hai cấp (Eq. 13–14). Loss Eq. 15–16 (λ = 8, α = 4)."""
    def __init__(self, N, T, D, news_dim, A_norm, F_dim=20, dit_dim=256, dit_heads=4, dit_blocks=4,
                 num_middle=9, num_bottom=6, diffusion_K=100, beta1=1e-4, betaK=0.2, sgc_hops=2, n_fourier=None, ddim_steps=None):
        super().__init__()
        assert num_middle % 3 == 0, 'a phải chia hết cho 3 phương thức'
        P = T * D
        self.N, self.P, self.F, self.K = N, P, F_dim, diffusion_K
        self.a, self.b, self.a_mod = num_middle, num_bottom, num_middle // 3
        self.m = n_fourier or F_dim // 2                    # [CHỌN] số tần số Fourier: 2m = F
        self.ddim_steps = ddim_steps or diffusion_K         # [CHỌN] suy luận: DDIM tất định η = 0 qua đủ K bước
        self.register_buffer('A', torch.as_tensor(A_norm, dtype=torch.float32))
        self.register_buffer('alpha_bars', make_beta_schedule(diffusion_K, beta1, betaK)[2])
        self.news = nn.Linear(news_dim, P)                                       # Eq. 6
        self.sgc = nn.ModuleList([nn.Linear(P, P, bias=False) for _ in range(sgc_hops)])   # Eq. 7, S = 1 (chỉ đồ thị ngành)
        self.dit = _DITPaper(P, dit_dim, dit_heads, dit_blocks)                   # một DIT dùng chung, 3 điều kiện
        # kích thước tham số được sinh cho MỘT chuyên gia đáy: W1 (2m×F), b1, W2 (F×F), b2, W3 (F×1), b3
        self.shapes = [(2 * self.m, F_dim), (F_dim,), (F_dim, F_dim), (F_dim,), (F_dim, 1), (1,)]
        self.Pg = sum(int(np.prod(s)) for s in self.shapes)
        self.mlp_g = nn.ModuleList([nn.Sequential(nn.Linear(P, 256), nn.GELU(), nn.Linear(256, 256), nn.GELU(),
                                                  nn.Linear(256, 256), nn.GELU(), nn.Linear(256, self.a_mod * self.Pg))
                                    for _ in range(3)])                         # [CHỌN] MLP_G riêng mỗi phương thức
        for mlp in self.mlp_g:                    # [CHỌN] khởi tạo: G ≈ 1 lúc đầu (bias lớp cuối = 1) để W = G ⊙ φ có thang
            nn.init.ones_(mlp[-1].bias)          # He/fan-in như mạng thường; nếu không, trọng số sinh ra quá nhỏ và đầu ra sụp về hằng số
        # φ_i: khởi tạo theo fan-in từng khối để trọng số sinh ra có thang hợp lý ([CHỌN], bài không ghi)
        std = torch.cat([torch.full((int(np.prod(s)),), 1.0 / math.sqrt(s[0]) if len(s) == 2 else 0.1) for s in self.shapes])
        self.phi = nn.Parameter(torch.randn(num_middle, num_bottom, self.Pg) * std)
        # Fourier (Tancik et al. 2020), huấn luyện được. [CHỌN] B ~ N(0, 1/P): với P = T·D = 112 chiều, N(0, 1) cho góc 2π·x·B
        # cỡ ±40 rad — đặc trưng gần như băm ngẫu nhiên, mô hình không học được (đã thử: rank loss đứng ở log 2)
        self.Bf = nn.Parameter(torch.randn(num_middle, num_bottom, P, self.m) / math.sqrt(P))
        self.af = nn.Parameter(torch.ones(num_middle, num_bottom))
        self.ssam_mid = nn.ModuleList([_SSAMPaper(N, F_dim) for _ in range(num_middle)])
        self.ssam_top = _SSAMPaper(N, F_dim)

    def _conds(self, x, news_emb, news_mask):
        B, _, T, N, D = x.shape
        xh = x.squeeze(1).permute(0, 2, 1, 3).reshape(B, N, T * D)
        En = F.leaky_relu(self.news(news_emb)) * news_mask.unsqueeze(-1)       # [CHỌN] mã không có tin -> 0
        Eg, Ak = 0, None
        for lin in self.sgc:
            Ak = self.A if Ak is None else Ak @ self.A
            Eg = Eg + lin(torch.einsum('nm,bmp->bnp', Ak, xh))
        return xh, [xh, En, Eg]

    def _x0_hat(self, xk, k, eps_hat):
        ab = self.alpha_bars[k].view(-1, 1, 1)
        return (xk - torch.sqrt(1 - ab) * eps_hat) / torch.sqrt(ab)

    @torch.no_grad()
    def _ddim(self, cond, B, gen):
        """Quá trình ngược tất định (DDIM η = 0) từ x_K ~ N(0, I) (seed cố định) về x_0, điều kiện C_i — Eq. 4.
        cond có thể ghép nhiều phương thức theo lô (3B mẫu); nhiễu đầu rút lần lượt B mẫu một."""
        steps = torch.linspace(self.K - 1, 0, self.ddim_steps, device=cond.device).round().long()
        n = cond.shape[0]
        x = torch.cat([torch.randn(B, self.N, self.P, generator=gen, device='cpu') for _ in range(n // B)]).to(cond.device)
        for i, k in enumerate(steps):
            kk = k.repeat(n)
            eps = self.dit(x, kk, cond)
            x0 = self._x0_hat(x, kk, eps)
            if i == len(steps) - 1:
                return x0
            abn = self.alpha_bars[steps[i + 1]]
            x = torch.sqrt(abn) * x0 + torch.sqrt(1 - abn) * eps

    def _experts(self, x0s, conds):
        """Eq. 11–14. Tính cùng lúc b chuyên gia đáy của mỗi chuyên gia giữa (einsum theo lô) — cùng công thức với
        vòng lặp từng chuyên gia, nhanh hơn nhiều trên GPU."""
        B = conds[0].shape[0]
        sizes = [int(np.prod(sh)) for sh in self.shapes]
        M = []
        for mod in range(3):
            G = self.mlp_g[mod](x0s[mod]).mean(1).view(B, self.a_mod, self.Pg)    # [CHỌN] gộp theo mã bằng trung bình
            Xin = conds[mod]
            for j in range(self.a_mod):
                i = mod * self.a_mod + j
                Gb = G[:, j].unsqueeze(1) * self.phi[i].unsqueeze(0)              # Eq. 11: (B, b, Pg)
                W1, b1, W2, b2, W3, b3 = [w.reshape(B, self.b, *sh) for w, sh in zip(torch.split(Gb, sizes, dim=-1), self.shapes)]
                proj = 2 * math.pi * torch.einsum('bnp,kpm->bknm', Xin, self.Bf[i])
                fou = self.af[i].view(1, -1, 1, 1) * torch.cat([torch.sin(proj), torch.cos(proj)], -1)
                h = F.leaky_relu(torch.einsum('bknc,bkcf->bknf', fou, W1) + b1.unsqueeze(2))
                h = F.leaky_relu(torch.einsum('bknc,bkcf->bknf', h, W2) + b2.unsqueeze(2))
                O = F.leaky_relu(torch.einsum('bknc,bkcf->bknf', h, W3) + b3.unsqueeze(2)).squeeze(-1)   # Eq. 12: (B, b, N)
                M.append(self.ssam_mid[i](O)[0])
        return self.ssam_top(torch.stack(M, 1))[0]

    def forward(self, x, news_emb, news_mask, gen=None):
        """Huấn luyện / val loss: mỗi phương thức một lần DIT với k ngẫu nhiên; x̂0 ước lượng một bước (ngược Eq. 2).
        Trả về (r, eps (3 lần ghép), eps_hat)."""
        xh, conds = self._conds(x, news_emb, news_mask)
        B = xh.shape[0]
        ks, eps_l = [], []
        for mod in range(3):                     # cùng thứ tự rút số ngẫu nhiên như khi chạy từng phương thức
            ks.append(torch.randint(0, self.K, (B,), generator=gen, device='cpu').to(x.device))
            eps_l.append(torch.randn(xh.shape, generator=gen, device='cpu').to(x.device))
        k = torch.cat(ks); eps = torch.cat(eps_l)
        ab = self.alpha_bars[k].view(-1, 1, 1)
        xk = torch.sqrt(ab) * xh.repeat(3, 1, 1) + torch.sqrt(1 - ab) * eps
        eh = self.dit(xk, k, torch.cat(conds))   # DIT xử lý từng mẫu độc lập -> ghép 3 phương thức theo lô là tương đương
        x0 = self._x0_hat(xk, k, eh)
        x0s = list(x0.split(B)); E = eps.split(B); Eh = eh.split(B)
        return self._experts(x0s, conds), torch.cat(E, -1), torch.cat(Eh, -1)

    @torch.no_grad()
    def predict(self, x, news_emb, news_mask, seed=0):
        xh, conds = self._conds(x, news_emb, news_mask)
        gen = torch.Generator().manual_seed(seed)
        x0s = list(self._ddim(torch.cat(conds), xh.shape[0], gen).split(xh.shape[0]))
        return self._experts(x0s, conds)


def train_dhmoe_paper(model, train, val, dev, seed, epochs=30, lr=1e-3, batch_size=4, lam=8.0, alpha_cond=4.0, clip=5.0, loss='paper',
                      pointwise_weight=0.1):
    """Như bài: AdamW lr 1e-3, batch 4, 30 epoch, loss Eq. 15–16 (λ = 8, α = 4).
    loss='midmoe': thay L_R bằng loss xếp hạng của MIDMoE (cùng α) — dòng đối chiếu theo R1.5a.
    v8: pointwise_weight = trọng số phần Huber trong loss MIDMoE (0 = chỉ xếp hạng, như MIDMoE bản sửa).
    [CHỌN] Bài có tập valid nhưng không nói cách dùng: giữ epoch có val loss (cùng công thức, k và ε cố định) nhỏ nhất.
    [CHỌN] Cắt gradient (chuẩn 5): không có thì loss Eq. 15 phân kỳ trong vài epoch đầu (đã thử)."""
    def LR(r, y):
        return dhmoe_loss(r, y, lam) if loss == 'paper' else rank_loss(r, y, pointwise_weight=pointwise_weight)
    set_seed(seed); model = model.to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=lr)
    g = torch.Generator(); g.manual_seed(seed); n = len(train['x']); hist = []
    best, best_state = float('inf'), None
    for ep in range(epochs):
        model.train(); tl = []; t0 = time.time()
        perm = torch.randperm(n, generator=g).numpy()
        for i in range(0, n, batch_size):
            x, y, ne, nm = _tensors(train, dev, perm[i:i + batch_size])
            r, eps, eh = model(x, ne, nm)
            l = LR(r, y) + alpha_cond * F.mse_loss(eh, eps)
            opt.zero_grad(); l.backward()
            if clip: torch.nn.utils.clip_grad_norm_(model.parameters(), clip)
            opt.step(); tl.append(l.item())
        model.eval(); vl = []; gv = torch.Generator().manual_seed(12345)
        with torch.no_grad():
            for i in range(0, len(val['x']), 16):
                x, y, ne, nm = _tensors(val, dev, slice(i, i + 16))
                r, eps, eh = model(x, ne, nm, gen=gv)
                vl.append((LR(r, y) + alpha_cond * F.mse_loss(eh, eps)).item() * len(y))
        v = float(np.sum(vl) / len(val['x']))
        hist.append({'epoch': ep, 'train_loss': float(np.mean(tl)), 'val_loss': v, 'sec': time.time() - t0})
        if v < best:
            best, best_state = v, copy.deepcopy(model.state_dict())
    model.load_state_dict(best_state)
    return model, pd.DataFrame(hist)


@torch.no_grad()
def predict_dhmoe_paper(model, split, dev, bs=16):
    model.eval(); out = []
    for i in range(0, len(split['x']), bs):
        x, _, ne, nm = _tensors(split, dev, slice(i, i + bs))
        out.append(model.predict(x, ne, nm, seed=i).float().cpu().numpy())
    return np.concatenate(out).astype(np.float32)


# 4. MASTER — lớp chép nguyên từ github.com/SJTU-DMTai/MASTER 

class PositionalEncoding(nn.Module):
    def __init__(self, d_model, max_len=100):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term); pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer('pe', pe)

    def forward(self, x):
        return x + self.pe[:x.shape[1], :]


class SAttention(nn.Module):
    def __init__(self, d_model, nhead, dropout):
        super().__init__()
        self.d_model, self.nhead = d_model, nhead
        self.temperature = math.sqrt(self.d_model / nhead)
        self.qtrans = nn.Linear(d_model, d_model, bias=False)
        self.ktrans = nn.Linear(d_model, d_model, bias=False)
        self.vtrans = nn.Linear(d_model, d_model, bias=False)
        self.attn_dropout = nn.ModuleList([nn.Dropout(p=dropout) for _ in range(nhead)])
        self.norm1 = nn.LayerNorm(d_model, eps=1e-5); self.norm2 = nn.LayerNorm(d_model, eps=1e-5)
        self.ffn = nn.Sequential(nn.Linear(d_model, d_model), nn.ReLU(), nn.Dropout(p=dropout),
                                 nn.Linear(d_model, d_model), nn.Dropout(p=dropout))

    def forward(self, x):
        x = self.norm1(x)
        q = self.qtrans(x).transpose(0, 1); k = self.ktrans(x).transpose(0, 1); v = self.vtrans(x).transpose(0, 1)
        dim = int(self.d_model / self.nhead)
        att_output = []
        for i in range(self.nhead):
            sl = slice(i * dim, None) if i == self.nhead - 1 else slice(i * dim, (i + 1) * dim)
            qh, kh, vh = q[:, :, sl], k[:, :, sl], v[:, :, sl]
            a = torch.softmax(torch.matmul(qh, kh.transpose(1, 2)) / self.temperature, dim=-1)
            if self.attn_dropout:
                a = self.attn_dropout[i](a)
            att_output.append(torch.matmul(a, vh).transpose(0, 1))
        att_output = torch.concat(att_output, dim=-1)
        xt = self.norm2(x + att_output)
        return xt + self.ffn(xt)


class TAttention(nn.Module):
    def __init__(self, d_model, nhead, dropout):
        super().__init__()
        self.d_model, self.nhead = d_model, nhead
        self.qtrans = nn.Linear(d_model, d_model, bias=False)
        self.ktrans = nn.Linear(d_model, d_model, bias=False)
        self.vtrans = nn.Linear(d_model, d_model, bias=False)
        self.attn_dropout = nn.ModuleList([nn.Dropout(p=dropout) for _ in range(nhead)]) if dropout > 0 else []
        self.norm1 = nn.LayerNorm(d_model, eps=1e-5); self.norm2 = nn.LayerNorm(d_model, eps=1e-5)
        self.ffn = nn.Sequential(nn.Linear(d_model, d_model), nn.ReLU(), nn.Dropout(p=dropout),
                                 nn.Linear(d_model, d_model), nn.Dropout(p=dropout))

    def forward(self, x):
        x = self.norm1(x)
        q, k, v = self.qtrans(x), self.ktrans(x), self.vtrans(x)
        dim = int(self.d_model / self.nhead)
        att_output = []
        for i in range(self.nhead):
            sl = slice(i * dim, None) if i == self.nhead - 1 else slice(i * dim, (i + 1) * dim)
            qh, kh, vh = q[:, :, sl], k[:, :, sl], v[:, :, sl]
            a = torch.softmax(torch.matmul(qh, kh.transpose(1, 2)), dim=-1)
            if self.attn_dropout:
                a = self.attn_dropout[i](a)
            att_output.append(torch.matmul(a, vh))
        att_output = torch.concat(att_output, dim=-1)
        xt = self.norm2(x + att_output)
        return xt + self.ffn(xt)


class Gate(nn.Module):
    def __init__(self, d_input, d_output, beta=1.0):
        super().__init__()
        self.trans = nn.Linear(d_input, d_output); self.d_output = d_output; self.t = beta

    def forward(self, gate_input):
        return self.d_output * torch.softmax(self.trans(gate_input) / self.t, dim=-1)


class TemporalAttention(nn.Module):
    def __init__(self, d_model):
        super().__init__(); self.trans = nn.Linear(d_model, d_model, bias=False)

    def forward(self, z):
        h = self.trans(z)
        lam = torch.softmax(torch.matmul(h, h[:, -1, :].unsqueeze(-1)).squeeze(-1), dim=1).unsqueeze(1)
        return torch.matmul(lam, z).squeeze(1)


class MASTER(nn.Module):
    def __init__(self, d_feat, d_market, d_model=256, t_nhead=4, s_nhead=2, T_dropout_rate=0.5, S_dropout_rate=0.5, beta=5.0):
        super().__init__()
        self.feature_gate = Gate(d_market, d_feat, beta=beta)
        self.layers = nn.Sequential(
            nn.Linear(d_feat, d_model), PositionalEncoding(d_model),
            TAttention(d_model=d_model, nhead=t_nhead, dropout=T_dropout_rate),
            SAttention(d_model=d_model, nhead=s_nhead, dropout=S_dropout_rate),
            TemporalAttention(d_model=d_model), nn.Linear(d_model, 1))

    def forward(self, src, market):
        """src (N, T, d_feat) — mọi mã của MỘT ngày; market (d_market,) — thông tin thị trường ngày cuối cửa sổ.
        Giống bản gốc: gate_input = x[:, -1, start:end] (cùng giá trị cho mọi mã)."""
        g = self.feature_gate(market.unsqueeze(0).expand(src.shape[0], -1))
        return self.layers(src * g.unsqueeze(1)).squeeze(-1)


def master_drop_extreme(x):
    """base_model.drop_extreme: bỏ 2.5% nhãn thấp nhất và 2.5% cao nhất khi huấn luyện."""
    _, indices = x.sort()
    N = x.shape[0]; p = int(0.025 * N)
    keep = indices[p:-p] if p > 0 else indices
    mask = torch.zeros_like(x, dtype=torch.bool); mask[keep] = True
    return mask, x[mask]


def zscore_t(x):
    return (x - x.mean()) / x.std()


def robust_zscore_fit(X):
    """Qlib RobustZScoreNorm: median, MAD·1.4826 trên dữ liệu train; theo từng đặc trưng (trục cuối)."""
    flat = X.reshape(-1, X.shape[-1]).astype(np.float64)
    med = np.nanmedian(flat, 0)
    mad = np.nanmedian(np.abs(flat - med), 0) * 1.4826
    return med, np.where(mad > 1e-12, mad, 1.0)


def robust_zscore_apply(X, med, mad, clip=3.0):
    Z = (X - med) / mad
    return np.nan_to_num(np.clip(Z, -clip, clip), nan=0.0).astype(np.float32)   # + Fillna(0)


def master_market_features(px, dates_all):
    """Thông tin thị trường kiểu MASTER cho mỗi chỉ số S trong px:
    [ret_t] + với d ∈ {5,10,20,30,60}: mean(ret,d), std(ret,d), mean(amount,d)/amount, std(amount,d)/amount.
    px: dict tên -> DataFrame(index=ngày, cột 'close','amount'). Trả về DataFrame (ngày × 21·|S|), chỉ dùng dữ liệu tới ngày t."""
    cols = {}
    for name, df in px.items():
        df = df.sort_index()
        ret = df['close'].pct_change()
        amt = df['amount'].replace(0, np.nan)
        cols[f'{name}_ret'] = ret
        for d in (5, 10, 20, 30, 60):
            cols[f'{name}_retmean{d}'] = ret.rolling(d).mean()
            cols[f'{name}_retstd{d}'] = ret.rolling(d).std()
            cols[f'{name}_amtmean{d}'] = amt.rolling(d).mean() / amt
            cols[f'{name}_amtstd{d}'] = amt.rolling(d).std() / amt
    M = pd.DataFrame(cols)
    return M.reindex(pd.DatetimeIndex(dates_all), method='ffill')


# 5. StockMixer — lớp chép nguyên từ github.com/SJTU-DMTai/StockMixer (src/model.py)

acv = nn.GELU()


class MixerBlock(nn.Module):
    def __init__(self, mlp_dim, hidden_dim, dropout=0.0):
        super().__init__()
        self.dropout = dropout
        self.dense_1 = nn.Linear(mlp_dim, hidden_dim); self.LN = acv; self.dense_2 = nn.Linear(hidden_dim, mlp_dim)

    def forward(self, x):
        x = self.LN(self.dense_1(x))
        if self.dropout != 0.0: x = F.dropout(x, p=self.dropout)
        x = self.dense_2(x)
        if self.dropout != 0.0: x = F.dropout(x, p=self.dropout)
        return x


class TriU(nn.Module):
    """Bản gốc: ParameterList gồm T lớp nn.Linear(i+1, 1), lớp thứ i nhận x[..., :i+1].
    Ở đây viết lại thành MỘT phép nhân ma trận tam giác dưới (trọng số ngoài tam giác bị che, gradient = 0):
    cùng công thức, cùng phân phối khởi tạo (hàng i ~ U(±1/sqrt(i+1)) như nn.Linear), nhanh hơn ~15 lần trên GPU
    vì bỏ T lần gọi kernel nhỏ + T lần cat. So khớp đầu ra và gradient với bản gốc trong notebook core."""
    def __init__(self, time_step):
        super().__init__()
        self.time_step = T = time_step
        W = torch.zeros(T, T); b = torch.zeros(T)
        for i in range(T):
            bound = 1.0 / math.sqrt(i + 1)
            W[i, :i + 1].uniform_(-bound, bound); b[i].uniform_(-bound, bound)
        self.weight = nn.Parameter(W); self.bias = nn.Parameter(b)
        self.register_buffer('mask', torch.tril(torch.ones(T, T)))

    def forward(self, inputs):
        return inputs @ (self.weight * self.mask).t() + self.bias

    def load_from_official(self, official):
        with torch.no_grad():
            self.weight.zero_()
            for i in range(self.time_step):
                self.weight[i, :i + 1] = official.triU[i].weight[0]; self.bias[i] = official.triU[i].bias[0]


class Mixer2dTriU(nn.Module):
    def __init__(self, time_steps, channels):
        super().__init__()
        self.LN_1 = nn.LayerNorm([time_steps, channels]); self.LN_2 = nn.LayerNorm([time_steps, channels])
        self.timeMixer = TriU(time_steps); self.channelMixer = MixerBlock(channels, channels)

    def forward(self, inputs):
        x = self.LN_1(inputs).permute(0, 2, 1)
        x = self.timeMixer(x).permute(0, 2, 1)
        x = self.LN_2(x + inputs)
        return x + self.channelMixer(x)


class NoGraphMixer(nn.Module):
    def __init__(self, stocks, hidden_dim=20):
        super().__init__()
        self.dense1 = nn.Linear(stocks, hidden_dim); self.activation = nn.Hardswish()
        self.dense2 = nn.Linear(hidden_dim, stocks); self.layer_norm_stock = nn.LayerNorm(stocks)

    def forward(self, inputs):
        x = self.layer_norm_stock(inputs.permute(1, 0))
        x = self.dense2(self.activation(self.dense1(x)))
        return x.permute(1, 0)


class StockMixer(nn.Module):
    def __init__(self, stocks, time_steps, channels, market, scales=(2,)):
        super().__init__()
        self.scales = tuple(scales)
        self.mix_layer = Mixer2dTriU(time_steps, channels)
        self.convs = nn.ModuleList([nn.Conv1d(channels, channels, kernel_size=s, stride=s) for s in self.scales])
        self.scale_mix_layers = nn.ModuleList([Mixer2dTriU(time_steps // s, channels) for s in self.scales])
        tdim = time_steps * 2 + sum(time_steps // s for s in self.scales)
        self.channel_fc = nn.Linear(channels, 1)
        self.time_fc = nn.Linear(tdim, 1)
        self.stock_mixer = NoGraphMixer(stocks, market)
        self.time_fc_ = nn.Linear(tdim, 1)

    def forward(self, inputs):                      # inputs (N, T, C)
        parts = [inputs, self.mix_layer(inputs)]
        for conv, mix in zip(self.convs, self.scale_mix_layers):
            xs = conv(inputs.permute(0, 2, 1)).permute(0, 2, 1)
            parts.append(mix(xs))
        y = self.channel_fc(torch.cat(parts, dim=1)).squeeze(-1)     # (N, tdim)
        z = self.stock_mixer(y)
        return self.time_fc(y) + self.time_fc_(z)                    # (N, 1)


def stockmixer_loss(return_ratio, ground_truth, mask, alpha):
    """get_loss của bản gốc, bỏ bước (pred − base_price)/base_price vì đầu ra đã là tỷ suất lợi nhuận
    (dữ liệu của ta là chỉ báo không có thang giá). return_ratio, ground_truth, mask: (N,1)."""
    N = return_ratio.shape[0]
    all_one = torch.ones(N, 1, dtype=torch.float32, device=return_ratio.device)
    reg_loss = F.mse_loss(return_ratio * mask, ground_truth * mask)
    pre_pw_dif = return_ratio @ all_one.t() - all_one @ return_ratio.t()
    gt_pw_dif = all_one @ ground_truth.t() - ground_truth @ all_one.t()
    rank_loss_ = torch.mean(F.relu(pre_pw_dif * gt_pw_dif * (mask @ mask.t())))
    return reg_loss + alpha * rank_loss_, reg_loss, rank_loss_


# 6. HUẤN LUYỆN

def set_seed(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True; torch.backends.cudnn.benchmark = False


def _tensors(split, dev, idx):
    return (torch.from_numpy(split['x'][idx]).to(dev), torch.from_numpy(split['y1'][idx]).to(dev),
            torch.from_numpy(split['news_emb'][idx]).to(dev), torch.from_numpy(split['news_mask'][idx]).to(dev))


@torch.no_grad()
def predict_rank_model(model, split, dev, bs=16):
    model.eval(); out = []
    for i in range(0, len(split['x']), bs):
        x, _, ne, nm = _tensors(split, dev, slice(i, i + bs))
        out.append(model(x, ne, nm)[0].float().cpu().numpy())
    return np.concatenate(out).astype(np.float32)


def cs_zscore(y, scale=0.02):
    """Chuẩn hoá nhãn theo ngày: (y − trung bình các mã) / độ lệch các mã, nhân 0,02 để giữ thang lợi suất
    (Huber δ = 0,05 vẫn có nghĩa). Mô hình học "mã nào hơn mã nào hôm nay", bỏ biến động chung của thị trường."""
    return (y - y.mean(1, keepdim=True)) / (y.std(1, keepdim=True) + 1e-8) * scale


def train_rank_model(model, train, val, dev, seed, max_epochs=15, patience=6, lr=3e-4, weight_decay=1e-3, batch_size=8,
                     lam=1.0, alpha_cond=4.0, loss='midmoe', log=None, target='raw', pointwise_weight=0.1):
    """Port của train_one_run: AdamW, clip 5, ReduceLROnPlateau(0.5, 3) theo val rank loss,
    dừng sớm theo val rank loss (Huber + pairwise), khôi phục epoch tốt nhất.
    v2: target='cszscore' chuẩn hoá nhãn theo ngày (cả khi huấn luyện lẫn val loss); pointwise_weight = w trong loss."""
    tf = cs_zscore if target == 'cszscore' else (lambda y: y)
    set_seed(seed)
    model = model.to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    sch = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode='min', factor=0.5, patience=3)
    g = torch.Generator(); g.manual_seed(seed)

    def objective(r, y, eps, eps_t):
        if loss == 'bce':
            return F.binary_cross_entropy_with_logits(r, (y > 0).float())
        if loss == 'dhmoe':
            l = dhmoe_loss(r, y)
        else:
            l = rank_loss(r, tf(y), lam=lam, pointwise_weight=pointwise_weight)
        if eps is not None and alpha_cond > 0:
            l = l + alpha_cond * F.mse_loss(eps_t, eps)
        return l

    best, best_state, bad, hist = float('inf'), None, 0, []
    n = len(train['x'])
    for ep in range(max_epochs):
        model.train(); t0 = time.time(); tl = []
        perm = torch.randperm(n, generator=g).numpy()
        for i in range(0, n, batch_size):
            x, y, ne, nm = _tensors(train, dev, perm[i:i + batch_size])
            r, eps, eps_t = model(x, ne, nm)
            l = objective(r, y, eps, eps_t)
            opt.zero_grad(); l.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0); opt.step()
            tl.append(l.item())
        model.eval(); vr = []
        with torch.no_grad():
            for i in range(0, len(val['x']), 16):
                x, y, ne, nm = _tensors(val, dev, slice(i, i + 16))
                r = model(x, ne, nm)[0]
                vr.append(rank_loss(r, tf(y), lam=lam, pointwise_weight=pointwise_weight).item() * len(y))
        v = float(np.sum(vr) / len(val['x']))
        sch.step(v)
        hist.append({'epoch': ep, 'train_loss': float(np.mean(tl)), 'val_rank': v, 'sec': time.time() - t0})
        if v < best - 1e-5:
            best, best_state, bad = v, copy.deepcopy(model.state_dict()), 0
        else:
            bad += 1
            if bad >= patience:
                break
    model.load_state_dict(best_state)
    return model, pd.DataFrame(hist)


def train_dhmoe_original(model, train, dev, seed, epochs=30, lr=1e-3, batch_size=4, alpha_cond=4.0):
    """DHMoE† với cấu hình huấn luyện gốc (như bản nộp): AdamW lr 1e-3, 30 epoch, batch 4, không dừng sớm."""
    set_seed(seed); model = model.to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=lr)
    g = torch.Generator(); g.manual_seed(seed); n = len(train['x']); hist = []
    for ep in range(epochs):
        model.train(); tl = []
        perm = torch.randperm(n, generator=g).numpy()
        for i in range(0, n, batch_size):
            x, y, ne, nm = _tensors(train, dev, perm[i:i + batch_size])
            r, eps, eps_t = model(x, ne, nm)
            l = dhmoe_loss(r, y) + alpha_cond * F.mse_loss(eps_t, eps)
            opt.zero_grad(); l.backward(); opt.step(); tl.append(l.item())
        hist.append({'epoch': ep, 'train_loss': float(np.mean(tl))})
    return model, pd.DataFrame(hist)


# ---------------- MASTER ----------------

def master_prepare(data, market_df, T=8):
    """Chuẩn bị đầu vào MASTER: robust z-score (fit train) cho đặc trưng mã và thông tin thị trường."""
    sp = data['splits']
    xtr = sp['train']['x'][:, 0, -T:]                       # (W, T, N, D)
    med, mad = robust_zscore_fit(xtr)
    M_all = market_df
    mtr = M_all.loc[pd.DatetimeIndex(sp['train']['dates'])].values
    mmed, mmad = robust_zscore_fit(mtr)
    out = {}
    for n, s in sp.items():
        X = robust_zscore_apply(s['x'][:, 0, -T:], med, mad).transpose(0, 2, 1, 3)    # (W, N, T, D)
        Mk = robust_zscore_apply(M_all.loc[pd.DatetimeIndex(s['dates'])].values, mmed, mmad)
        out[n] = {'X': np.ascontiguousarray(X), 'M': Mk, 'y1': s['y1']}
    return out


def master_val_loss(model, sp, dev):
    """test_epoch của bản gốc: MSE trên nhãn z-score theo ngày, dùng mọi mã."""
    model.eval(); L = []
    with torch.no_grad():
        for t in range(len(sp['X'])):
            pred = model(torch.from_numpy(sp['X'][t]).to(dev), torch.from_numpy(sp['M'][t]).to(dev))
            lab = zscore_t(torch.from_numpy(sp['y1'][t]).to(dev))
            L.append(torch.mean((pred - lab) ** 2).item())
    return float(np.mean(L))


@torch.no_grad()
def master_predict(model, sp, dev):
    model.eval()
    return np.stack([model(torch.from_numpy(sp['X'][t]).to(dev), torch.from_numpy(sp['M'][t]).to(dev)).cpu().numpy()
                     for t in range(len(sp['X']))]).astype(np.float32)


def train_master(prep, dev, seed, d_model=256, t_nhead=4, s_nhead=2, dropout=0.5, beta=5.0, lr=1e-5, n_epochs=40):
    """Theo base_model.SequenceModel: Adam, mỗi bước = một ngày (mọi mã), ngày xáo trộn, drop_extreme + CSZScore nhãn,
    MSE, clip_grad_value 3.0. Chọn epoch: val loss nhỏ nhất (thay ngưỡng train loss 0.95 riêng cho dữ liệu CSI —
    tác giả khuyên chỉnh điểm dừng khi đổi dữ liệu; code qlib-update cũng có nhánh chọn theo val loss)."""
    set_seed(seed)
    tr = prep['train']; D = tr['X'].shape[-1]; Dm = tr['M'].shape[-1]
    model = MASTER(D, Dm, d_model, t_nhead, s_nhead, dropout, dropout, beta).to(dev)
    opt = torch.optim.Adam(model.parameters(), lr)
    best, best_state, hist = float('inf'), None, []
    rng = np.random.RandomState(seed)
    for ep in range(n_epochs):
        model.train(); tl = []; t0 = time.time()
        for t in rng.permutation(len(tr['X'])):
            feat = torch.from_numpy(tr['X'][t]).to(dev); lab = torch.from_numpy(tr['y1'][t]).to(dev)
            mask, lab = master_drop_extreme(lab)
            lab = zscore_t(lab)
            pred = model(feat[mask], torch.from_numpy(tr['M'][t]).to(dev))
            loss = torch.mean((pred - lab) ** 2)
            opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_value_(model.parameters(), 3.0); opt.step()
            tl.append(loss.item())
        v = master_val_loss(model, prep['val'], dev)
        hist.append({'epoch': ep, 'train_loss': float(np.mean(tl)), 'val_loss': v, 'sec': time.time() - t0})
        if v < best:
            best, best_state = v, copy.deepcopy(model.state_dict())
    model.load_state_dict(best_state)
    return model, pd.DataFrame(hist)


# ---------------- StockMixer ----------------

def stockmixer_inputs(split):
    return np.ascontiguousarray(split['x'][:, 0].transpose(0, 2, 1, 3))     # (W, N, T, D)


def stockmixer_eval_loss(model, X, Y, dev, alpha):
    model.eval(); L = []
    with torch.no_grad():
        for t in range(len(X)):
            rr = model(torch.from_numpy(X[t]).to(dev))
            gt = torch.from_numpy(Y[t]).to(dev).unsqueeze(1)
            L.append(stockmixer_loss(rr, gt, torch.ones_like(gt), alpha)[0].item())
    return float(np.mean(L))


@torch.no_grad()
def stockmixer_predict(model, X, dev):
    model.eval()
    return np.stack([model(torch.from_numpy(X[t]).to(dev))[:, 0].cpu().numpy() for t in range(len(X))]).astype(np.float32)


def train_stockmixer(data, dev, seed, market=20, alpha=0.1, lr=1e-3, epochs=100, scales=(2,)):
    """Theo src/train.py: Adam lr 1e-3, mỗi bước = một ngày, thứ tự ngày xáo mỗi epoch, 100 epoch,
    giữ epoch có val loss nhỏ nhất (bản gốc báo cáo test tại epoch val loss tốt nhất)."""
    set_seed(seed)
    sp = data['splits']
    Xtr, Ytr = stockmixer_inputs(sp['train']), sp['train']['y1']
    Xv, Yv = stockmixer_inputs(sp['val']), sp['val']['y1']
    W, N, T, D = Xtr.shape
    model = StockMixer(N, T, D, market, scales).to(dev)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    best, best_state, hist = float('inf'), None, []
    rng = np.random.RandomState(seed)
    for ep in range(epochs):
        model.train(); tl = []; t0 = time.time()
        for t in rng.permutation(W):
            rr = model(torch.from_numpy(Xtr[t]).to(dev))
            gt = torch.from_numpy(Ytr[t]).to(dev).unsqueeze(1)
            loss = stockmixer_loss(rr, gt, torch.ones_like(gt), alpha)[0]
            opt.zero_grad(); loss.backward(); opt.step(); tl.append(loss.item())
        v = stockmixer_eval_loss(model, Xv, Yv, dev, alpha)
        hist.append({'epoch': ep, 'train_loss': float(np.mean(tl)), 'val_loss': v, 'sec': time.time() - t0})
        if v < best:
            best, best_state = v, copy.deepcopy(model.state_dict())
    model.load_state_dict(best_state)
    return model, pd.DataFrame(hist)


# 7. ĐỊNH NGHĨA JOB + CHẠY SONG SONG NHIỀU GPU

def n_params(model):
    return int(sum(p.numel() for p in model.parameters() if p.requires_grad))


def build_rank_model(name, cfg, N, T, D, E, A_norm, mask):
    if name == 'midmoe':
        return MarketMoE(N, T, D, E, A_norm, **cfg)
    if name == 'dhmoe':          # DHMoE† như bản nộp: không ảnh thị trường, M=9, J=6, DIT rộng 256 × 4 khối
        kw = dict(market_conv_type='no_market', F_dim=20, dit_dim=256, dit_heads=4, dit_blocks=4, num_middle=9, num_bottom=6)
        kw.update(cfg); return MarketMoE(N, T, D, E, A_norm, **kw)
    if name == 'mlp': return BaselineMLP(T, D, **cfg)
    if name in ('lstm_reg', 'lstm_clf'): return LSTMPerStock(D, **cfg)
    if name == 'gcn': return GCNRank(T, D, A_norm, **cfg)
    if name == 'gat': return GATRank(T, D, mask, **cfg)
    if name == 'transformer': return TransformerPerStock(T, D, **cfg)
    raise ValueError(name)


def label_view(data, label='y1'):
    """Dữ liệu dùng để HUẤN LUYỆN và tính val loss cho một tầm dự báo.
    y1: giữ nguyên. y5: chỉ giữ cửa sổ có m5 = 1 (cả 5 phiên nhãn nằm trong cùng split) và đặt mục tiêu = y5.
    Dự đoán luôn làm trên dữ liệu gốc (mọi cửa sổ)."""
    if label == 'y1':
        return data
    assert label == 'y5', label
    out = dict(data); out['splits'] = {}
    for n, s in data['splits'].items():
        m = s['m5'] > 0
        v = {k: (val[m] if isinstance(val, np.ndarray) and len(val) == len(m) else val) for k, val in s.items()}
        v['y1'] = s['y5'][m]
        out['splits'][n] = v
    return out


def _master_label_view(prep, data, label):
    if label == 'y1':
        return prep
    out = dict(prep)
    for n in ('train', 'val'):
        m = data['splits'][n]['m5'] > 0
        out[n] = {'X': prep[n]['X'][m], 'M': prep[n]['M'][m], 'y1': data['splits'][n]['y5'][m]}
    return out


def stock_permutation(data, kind):
    """Thứ tự mã trong cube. 'sector' = gốc (sắp theo ngành rồi theo mã, như P1).
    'randomK' = hoán vị ngẫu nhiên cố định (seed K, không phụ thuộc seed huấn luyện).
    'corr' = phân cụm phân cấp (average linkage, khoảng cách 1 − tương quan) trên lợi suất ngày của TRAIN."""
    N = len(data['tickers'])
    if kind == 'sector':
        return np.arange(N)
    if kind.startswith('random'):
        return np.random.RandomState(1000 + int(kind[6:])).permutation(N)
    if kind == 'corr':
        from scipy.cluster.hierarchy import linkage, leaves_list
        from scipy.spatial.distance import squareform
        R = data['splits']['train']['y1'].astype(np.float64)
        Dm = np.clip(1 - np.corrcoef(R.T), 0, 2); np.fill_diagonal(Dm, 0)
        return leaves_list(linkage(squareform(Dm, checks=False), method='average'))
    raise ValueError(kind)


def permute_data(data, sperm, fperm=None):
    out = dict(data); out['splits'] = {}
    for n, s in data['splits'].items():
        v = dict(s)
        x = s['x'][:, :, :, sperm]
        v['x'] = np.ascontiguousarray(x[..., fperm] if fperm is not None else x)
        for k in ('y1', 'y5', 'news_mask'):
            v[k] = np.ascontiguousarray(s[k][:, sperm])
        v['news_emb'] = np.ascontiguousarray(s['news_emb'][:, sperm])
        out['splits'][n] = v
    out['graph'] = data['graph'][np.ix_(sperm, sperm)]
    out['tickers'] = [data['tickers'][i] for i in sperm]
    return out


def add_relative_features(data):
    """v2: ghép thêm 7 chỉ báo so với thị trường cùng ngày: x − trung bình các mã + 0,5 (D: 7 -> 14)."""
    out = dict(data); out['splits'] = {}
    for n, s in data['splits'].items():
        v = dict(s); x = s['x']
        v['x'] = np.ascontiguousarray(np.concatenate([x, x - x.mean(3, keepdims=True) + 0.5], -1).astype(np.float32))
        out['splits'][n] = v
    return out


def cv_fold(data, fold):
    """Kiểm định chéo theo thời gian để CHỌN biến thể (không đụng test):
    'f1' = train: nhãn 2015–2016, val: nhãn 2017 (cả hai lấy từ split train); 'f2' = train 2015–2017, val 2018 (như giao thức)."""
    if fold == 'f2':
        return data
    tr = data['splits']['train']; yr = pd.DatetimeIndex(tr['label_dates']).year
    def sub(m):
        return {k: (v[m] if isinstance(v, np.ndarray) and len(v) == len(m) else v) for k, v in tr.items()}
    out = dict(data); out['splits'] = {'train': sub(np.asarray(yr <= 2016)), 'val': sub(np.asarray(yr == 2017))}
    return out


def run_job(job, data, dev, extra=None):
    if job.get('fold') or job.get('rel_feats'):
        d2 = cv_fold(data, job['fold']) if job.get('fold') else data
        d2 = add_relative_features(d2) if job.get('rel_feats') else d2
        return run_job({**job, 'fold': None, 'rel_feats': False}, d2, dev, extra)
    so, fp = job.get('stock_order', 'sector'), job.get('feat_perm')
    if so != 'sector' or fp is not None:
        sperm = stock_permutation(data, so)
        D = data['splits']['train']['x'].shape[-1]
        fperm = np.random.RandomState(2000 + int(fp)).permutation(D) if fp is not None else None
        res = run_job({**job, 'stock_order': 'sector', 'feat_perm': None}, permute_data(data, sperm, fperm), dev, extra)
        inv = np.argsort(sperm)                       # trả dự đoán về thứ tự mã gốc
        res['preds'] = {k: v[:, inv] for k, v in res['preds'].items()}
        return res
    return _run_job(job, data, dev, extra)


def _run_job(job, data, dev, extra=None):
    """job = {'id', 'model', 'cfg' (kiến trúc), 'train' (tham số huấn luyện), 'seed', 'splits' (cần dự đoán)}.
    Trả về dict: preds{split: (W,N)}, hist, n_params, sec."""
    t0 = time.time(); name = job['model']; cfg = dict(job.get('cfg', {})); tr = dict(job.get('train', {}))
    sp = data['splits']; seed = job['seed']; label = job.get('label', 'y1')
    lv = label_view(data, label)['splits']
    fr = job.get('train_frac')
    if fr:                                         # v9: chỉ dùng `fr` phần cửa sổ train GẦN NHẤT (trước val)
        lv = dict(lv); t = lv['train']; n = len(t['y1']); k = max(1, int(round(n * fr)))
        lv['train'] = {kk: (v[n - k:] if isinstance(v, np.ndarray) and len(v) == n else v) for kk, v in t.items()}
    if name == 'dhmoe_paper':
        _, _, T, N, D = sp['train']['x'].shape
        set_seed(seed)
        model = DHMoEPaper(N, T, D, sp['train']['news_emb'].shape[-1], norm_adj(data['graph']), **cfg)
        model, hist = train_dhmoe_paper(model, lv['train'], lv['val'], dev, seed, **tr)
        preds = {s: predict_dhmoe_paper(model, sp[s], dev) for s in job['splits']}
        return {'preds': preds, 'hist': hist, 'n_params': n_params(model), 'sec': time.time() - t0}
    if name in ('master', 'stockmixer', 'lightgbm'):
        pass
    else:
        _, _, T, N, D = sp['train']['x'].shape
        E = sp['train']['news_emb'].shape[-1]
        set_seed(seed)
        model = build_rank_model(name, cfg, N, T, D, E, norm_adj(data['graph']), adj_mask(data['graph']))
        info = {}
        if job.get('init_from'):                   # v9: nạp mọi tham số cùng tên + cùng kích thước (bỏ đồ thị)
            src = torch.load(job['init_from'], map_location='cpu'); own = model.state_dict()
            ok = {k: v for k, v in src.items() if k in own and own[k].shape == v.shape and k != 'A_norm'}
            model.load_state_dict(ok, strict=False)
            info['n_loaded'] = int(sum(v.numel() for v in ok.values()))
            info['not_loaded'] = sorted(k for k in own if k not in ok)
        if job.get('trainable_only'):              # v9: đóng băng mọi tham số trừ các nhóm có tên bắt đầu bằng tiền tố cho trước
            for k, p in model.named_parameters():
                p.requires_grad_(any(k.startswith(pre) for pre in job['trainable_only']))
        info['n_trainable'] = int(sum(p.numel() for p in model.parameters() if p.requires_grad))
        if tr.pop('original_dhmoe', False):
            model, hist = train_dhmoe_original(model, lv['train'], dev, seed, **tr)
        else:
            if name == 'lstm_clf': tr.setdefault('loss', 'bce')
            if name not in ('midmoe', 'dhmoe'): tr.setdefault('alpha_cond', 0.0)
            model, hist = train_rank_model(model, lv['train'], lv['val'], dev, seed, **tr)
        if job.get('save_state'):                  # v9: lưu trọng số (mô hình nguồn cho chuyển giao)
            torch.save({k: v.detach().cpu() for k, v in model.state_dict().items()}, job['save_state'])
        preds = {s: predict_rank_model(model, sp[s], dev) for s in job['splits']}
        return {'preds': preds, 'hist': hist, 'n_params': n_params(model), 'sec': time.time() - t0, 'info': info}
    if name == 'master':
        prep = extra['master_prep'][cfg.get('T', 8)]
        kw = {k: v for k, v in cfg.items() if k != 'T'}; kw.update(tr)
        model, hist = train_master(_master_label_view(prep, data, label), dev, seed, **kw)
        preds = {s: master_predict(model, prep[s], dev) for s in job['splits']}
        return {'preds': preds, 'hist': hist, 'n_params': n_params(model), 'sec': time.time() - t0}
    if name == 'stockmixer':
        kw = dict(cfg); kw.update(tr)
        model, hist = train_stockmixer(label_view(data, label), dev, seed, **kw)
        preds = {s: stockmixer_predict(model, stockmixer_inputs(sp[s]), dev) for s in job['splits']}
        return {'preds': preds, 'hist': hist, 'n_params': n_params(model), 'sec': time.time() - t0}
    if name == 'lightgbm':
        return run_lightgbm(job, data, label_view(data, label))
    raise ValueError(name)


def _lgb_X(split):
    W, _, T, N, D = split['x'].shape
    return split['x'][:, 0].transpose(0, 2, 1, 3).reshape(W * N, T * D)


def run_lightgbm(job, data, lv=None):
    import lightgbm as lgb
    t0 = time.time(); sp = data['splits']; cfg = dict(job.get('cfg', {}))
    tr = (lv or data)['splits']['train']
    W, N = tr['y1'].shape
    grades = np.stack([quintile_grades(y) for y in tr['y1']]).reshape(-1)
    params = dict(objective='lambdarank', n_estimators=200, learning_rate=0.05, num_leaves=15, min_child_samples=20,
                  subsample=0.8, subsample_freq=1, colsample_bytree=0.8, random_state=job['seed'], verbose=-1, n_jobs=2)
    params.update(cfg)
    m = lgb.LGBMRanker(**params)
    m.fit(_lgb_X(tr), grades, group=[N] * W)
    preds = {s: m.predict(_lgb_X(sp[s])).reshape(len(sp[s]['y1']), N).astype(np.float32) for s in job['splits']}
    return {'preds': preds, 'hist': pd.DataFrame(), 'n_params': int(params['n_estimators'] * params['num_leaves']), 'sec': time.time() - t0}


def job_path(out_dir, job):
    return os.path.join(out_dir, f"{job['id']}.npz")


def save_result(out_dir, job, res):
    np.savez_compressed(job_path(out_dir, job), **{f'pred_{k}': v for k, v in res['preds'].items()},
                        job=json.dumps(job), n_params=res['n_params'], sec=res['sec'], info=json.dumps(res.get('info', {})),
                        hist=res['hist'].to_json() if len(res['hist']) else '{}')


def load_result(path):
    z = np.load(path, allow_pickle=False)
    return {'job': json.loads(str(z['job'])), 'preds': {k[5:]: z[k] for k in z.files if k.startswith('pred_')},
            'info': json.loads(str(z['info'])) if 'info' in z.files else {},
            'n_params': int(z['n_params']), 'sec': float(z['sec']), 'hist': pd.read_json(io.StringIO(str(z['hist']))) if str(z['hist']) != '{}' else pd.DataFrame()}


def _worker(gpu, jobs, out_dir, loader_spec, tag=None):
    """Một tiến trình. Tự nạp dữ liệu, chạy lần lượt các job, bỏ qua job đã có file (chạy lại được)."""
    import importlib
    torch.set_num_threads(1)
    dev = torch.device(f'cuda:{gpu}' if torch.cuda.is_available() and gpu is not None else 'cpu')
    if dev.type == 'cuda':
        torch.cuda.set_device(dev)
    fn = getattr(importlib.import_module(loader_spec[0]), loader_spec[1])
    data, extra = fn()
    log = open(os.path.join(out_dir, f'log_{tag or gpu}.txt'), 'a')
    deadline = float(os.environ.get('MIDMOE_DEADLINE', 'inf'))
    for job in jobs:
        if os.path.exists(job_path(out_dir, job)):
            continue
        if time.time() > deadline:
            log.write(f"SKIP {job['id']} (quá hạn giờ, để lần chạy sau)\n"); log.flush(); continue
        log.write(f"START {job['id']} {dev}\n"); log.flush()
        try:
            res = run_job(job, data, dev, extra)
            save_result(out_dir, job, res)
            info = ''
            vsplit = cv_fold(data, job['fold'])['splits']['val'] if job.get('fold') else data['splits']['val']
            if 'val' in res['preds'] and res['preds']['val'].shape == vsplit['y1'].shape:
                h = 'h5' if job.get('label') == 'y5' else 'h1'
                info = f" | val SR({h})={evaluate(res['preds']['val'], vsplit, horizon=h)['SR']:+.4f}"
            hist = res['hist']
            if len(hist):
                col = 'val_loss' if 'val_loss' in hist else 'val_rank'
                info += f" | {len(hist)} epoch, tốt nhất epoch {int(hist[col].idxmin())}, {hist['sec'].mean():.1f}s/epoch"
            log.write(f"OK {job['id']} {res['sec']:.0f}s{info}\n"); log.flush()
        except Exception:
            log.write(f"FAIL {job['id']}\n{traceback.format_exc()}\n"); log.flush()


def _worker_cli(gpu, jobs_file, out_dir, loader_mod, loader_fn, tag):
    jobs = json.load(open(jobs_file))
    _worker(None if gpu < 0 else gpu, jobs, out_dir, (loader_mod, loader_fn), tag)


def run_parallel(jobs, out_dir, loader_spec, n_gpu=None, workers_per_gpu=1):
    """Chia job cho n_gpu × workers_per_gpu tiến trình con (subprocess python riêng, không dùng multiprocessing
    nên chạy ổn trong Jupyter/Kaggle). Job chia xen kẽ theo thứ tự truyền vào — đưa job dài lên trước để cân tải.
    loader_spec = (tên module, tên hàm) — hàm trả về (data, extra); mỗi tiến trình tự nạp dữ liệu."""
    import subprocess, sys
    os.makedirs(out_dir, exist_ok=True)
    todo = [j for j in jobs if not os.path.exists(job_path(out_dir, j))]
    n_gpu = torch.cuda.device_count() if n_gpu is None else n_gpu
    n_proc = max(1, n_gpu) * workers_per_gpu
    print(f'{len(jobs)} job, còn {len(todo)} chưa chạy | {n_gpu} GPU × {workers_per_gpu} tiến trình')
    if not todo:
        return
    t0 = time.time(); procs = []
    env = dict(os.environ)
    env['PYTHONPATH'] = os.pathsep.join([os.path.dirname(os.path.abspath(__file__))] + [p for p in env.get('PYTHONPATH', '').split(os.pathsep) if p])
    for w in range(n_proc):
        part = todo[w::n_proc]
        if not part:
            continue
        jf = os.path.join(out_dir, f'_jobs_w{w}.json'); json.dump(part, open(jf, 'w'))
        gpu = (w % n_gpu) if n_gpu else -1
        code = (f"import midmoe_core as C; C._worker_cli({gpu}, {jf!r}, {out_dir!r}, {loader_spec[0]!r}, {loader_spec[1]!r}, 'w{w}')")
        err = open(os.path.join(out_dir, f'stderr_w{w}.txt'), 'a')
        procs.append(subprocess.Popen([sys.executable, '-c', code], env=env, stdout=err, stderr=err))
    # in từng dòng log của các tiến trình con ngay khi có (bắt đầu / xong / lỗi) + tiến độ và thời gian còn lại ước tính
    pos, n_done0 = {}, len(jobs) - len(todo)

    def drain():
        for f in sorted(glob.glob(os.path.join(out_dir, 'log_w*.txt'))):
            with open(f) as fh:
                fh.seek(pos.get(f, 0)); new = fh.read(); pos[f] = fh.tell()
            w = os.path.basename(f)[4:-4]
            for line in new.splitlines():
                if not line.strip():
                    continue
                el = (time.time() - t0) / 60
                if line.startswith(('START', 'OK', 'FAIL')):
                    msg = f'[{el:5.0f} ph] {w}: {line}'
                    if line.startswith('OK'):
                        done = sum(os.path.exists(job_path(out_dir, j)) for j in jobs)
                        k = done - n_done0
                        eta = el / k * (len(jobs) - done) if k else float('nan')
                        msg += f'   → {done}/{len(jobs)} xong, còn ~{eta:.0f} phút'
                    print(msg, flush=True)
                else:
                    print('      ' + line, flush=True)          # traceback của job lỗi

    for f in glob.glob(os.path.join(out_dir, 'log_w*.txt')):
        pos[f] = os.path.getsize(f)                              # bỏ log của lần chạy trước
    while any(p.poll() is None for p in procs):
        time.sleep(15)
        drain()
    drain()
    fails = []
    for f in sorted(glob.glob(os.path.join(out_dir, 'log_w*.txt'))):
        fails += [l.split()[1] for l in open(f) if l.startswith('FAIL')]
    done = sum(os.path.exists(job_path(out_dir, j)) for j in jobs)
    codes = [p.returncode for p in procs]
    print(f'Xong {done}/{len(jobs)} job sau {(time.time() - t0) / 60:.1f} phút | mã thoát tiến trình {codes}'
          + (f' | LỖI: {sorted(set(fails))} — xem log_w*.txt' if fails else '')
          + (' | có tiến trình chết — xem stderr_w*.txt' if any(codes) else ''))


def env_loader():
    """Hàm nạp dữ liệu cho tiến trình con (đọc biến môi trường do notebook đặt):
    MIDMOE_MARKET (us|vn), MIDMOE_ROOT, MIDMOE_NEWS (1|0), MIDMOE_MASTER_MARKET (đường dẫn parquet thông tin thị trường),
    MIDMOE_SENT_DIR (v8: thư mục *_sent.npz; khi đặt thì thay nhánh tin bằng đặc trưng FinBERT — nên đặt MIDMOE_NEWS=0)."""
    vf = os.environ.get('MIDMOE_VN_VAL')
    data = load_market(os.environ.get('MIDMOE_MARKET', 'us'), os.environ.get('MIDMOE_ROOT', '/kaggle/input'),
                       with_news=os.environ.get('MIDMOE_NEWS', '1') == '1', vn_val_frac=float(vf) if vf else None)
    sd = os.environ.get('MIDMOE_SENT_DIR')
    if sd:                                  # v8: nhánh tin = 10 đặc trưng cảm xúc FinBERT (output midmoe-p2-news-sentiment), mask = 1
        for s, sp in data['splits'].items():
            z = np.load(f'{sd}/{s}_sent.npz', allow_pickle=False)
            assert (pd.to_datetime(sp['dates']).strftime('%Y-%m-%d').values == z['window_end_date']).all(), s
            sp['news_emb'] = z['feat_z'].astype(np.float32)
            sp['news_mask'] = np.ones(sp['y1'].shape, np.float32)
    extra = {}
    mp = os.environ.get('MIDMOE_MASTER_MARKET')
    if mp:
        mdf = pd.read_parquet(mp)
        extra['master_prep'] = {T: master_prepare(data, mdf, T) for T in (8, 16)}
    return data, extra


def collect(out_dir, prefix=''):
    rows = []
    for f in sorted(glob.glob(os.path.join(out_dir, f'{prefix}*.npz'))):
        rows.append(load_result(f))
    return rows
