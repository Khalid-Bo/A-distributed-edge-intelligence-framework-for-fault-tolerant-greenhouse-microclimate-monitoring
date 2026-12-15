"""TSMP, Time-Series-based Microclimate Prediction (edge layer, on the coordinator).

When SEVERAL sensors of a node fail, or the whole node is lost, the coordinator forecasts all
five variables from the node's history. Models: LSTM, GRU and L-TransNet (LSTM followed by one
Transformer encoder block, no decoder). One multivariate model, 5 inputs and 5 outputs, per look-back.
During an outage each prediction is fed back into the window (recursive forecasting).

Note: the paper notebook (notebooks/) uses TensorFlow/Keras, with TSMixer in PyTorch. This package re-implements
LSTM, GRU and L-TransNet in PyTorch with the same structure; hyperparameters default to mid-range values of the
paper's search space (units 64, 2 layers, 2 heads, ff 128, dropout 0.1). Pass the tuned values from your study.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import torch
from torch import nn

from . import VARIABLES

DEFAULT_HP = {"units": 64, "layers": 2, "heads": 2, "ff_dim": 128, "dropout": 0.1}


class RNNNet(nn.Module):
    """Stacked LSTM or GRU, last hidden state -> linear output (as build_rnn in the paper notebook)."""

    def __init__(self, cell: str, n: int = 5, units: int = 64, layers: int = 2, dropout: float = 0.1, **_):
        super().__init__()
        rnn = nn.LSTM if cell == "LSTM" else nn.GRU
        self.rnn = rnn(n, units, num_layers=layers, batch_first=True, dropout=dropout if layers > 1 else 0.0)
        self.drop = nn.Dropout(dropout)
        self.head = nn.Linear(units, n)

    def forward(self, x):
        out, _ = self.rnn(x)
        return self.head(self.drop(out[:, -1]))


class LTransNet(nn.Module):
    """L-TransNet: two stacked LSTM layers, plus a linear projection of the input added as a learnable
    positional term, then ONE Transformer encoder block (multi-head attention + feed-forward, residuals and
    layer norm), and a linear output from the last time step. No decoder."""

    def __init__(self, n: int = 5, units: int = 64, heads: int = 2, ff_dim: int = 128, dropout: float = 0.1, **_):
        super().__init__()
        self.lstm1 = nn.LSTM(n, units, batch_first=True)
        self.lstm2 = nn.LSTM(units, units, batch_first=True)
        self.drop = nn.Dropout(dropout)
        self.pos = nn.Linear(n, units)
        self.attn = nn.MultiheadAttention(units, heads, dropout=0.0, batch_first=True)
        self.norm1 = nn.LayerNorm(units, eps=1e-6)
        self.ff = nn.Sequential(nn.Linear(units, ff_dim), nn.ReLU(), nn.Linear(ff_dim, units), nn.Dropout(dropout))
        self.norm2 = nn.LayerNorm(units, eps=1e-6)
        self.head = nn.Linear(units, n)

    def forward(self, x):
        h = self.drop(self.lstm1(x)[0])
        h = self.drop(self.lstm2(h)[0])
        h = h + self.pos(x)
        a, _ = self.attn(h, h, h, need_weights=False)
        h = self.norm1(h + self.drop(a))
        h = self.norm2(h + self.ff(h))
        return self.head(h[:, -1])


def build(name: str, hp: dict) -> nn.Module:
    if name in ("LSTM", "GRU"):
        return RNNNet(name, **hp)
    if name == "L-TransNet":
        return LTransNet(**hp)
    raise ValueError(name)


def windows(a: np.ndarray, lookback: int) -> tuple[np.ndarray, np.ndarray]:
    X, y = [], []
    for i in range(lookback, len(a)):
        w = a[i - lookback:i + 1]
        if np.all(np.isfinite(w)):
            X.append(w[:-1])
            y.append(w[-1])
    return np.array(X, dtype=np.float32), np.array(y, dtype=np.float32)


class TSMP:
    def __init__(self, model: str = "LSTM", lookback: int = 6, hp: dict | None = None, seed: int = 0):
        self.name, self.lookback, self.seed = model, lookback, seed
        self.hp = {**DEFAULT_HP, **(hp or {})}
        self.net: nn.Module | None = None
        self.lo = self.hi = None

    def _scale(self, a):
        return (a - self.lo) / (self.hi - self.lo + 1e-9)

    def _unscale(self, a):
        return a * (self.hi - self.lo + 1e-9) + self.lo

    def fit(self, train: pd.DataFrame, val: pd.DataFrame | None = None, epochs: int = 200, batch: int = 32,
            lr: float = 1e-3, patience: int = 10) -> TSMP:
        """Adam + MSE, early stopping on validation loss and halving the learning rate on plateaus, as in the paper."""
        torch.manual_seed(self.seed)
        a = train[list(VARIABLES)].to_numpy()
        self.lo, self.hi = np.nanmin(a, axis=0), np.nanmax(a, axis=0)
        X, y = windows(self._scale(a), self.lookback)
        Xv, yv = windows(self._scale(val[list(VARIABLES)].to_numpy()), self.lookback) if val is not None else (None, None)
        self.net = build(self.name, self.hp)
        opt = torch.optim.Adam(self.net.parameters(), lr=lr)
        sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, factor=0.5, patience=5, min_lr=1e-5)
        loss_fn = nn.MSELoss()
        best, best_state, wait = np.inf, None, 0
        Xt, yt = torch.from_numpy(X), torch.from_numpy(y)
        for _ in range(epochs):
            self.net.train()
            perm = torch.randperm(len(Xt))
            for i in range(0, len(Xt), batch):
                idx = perm[i:i + batch]
                opt.zero_grad()
                loss = loss_fn(self.net(Xt[idx]), yt[idx])
                loss.backward()
                opt.step()
            if Xv is not None and len(Xv):
                self.net.eval()
                with torch.no_grad():
                    v = loss_fn(self.net(torch.from_numpy(Xv)), torch.from_numpy(yv)).item()
                sched.step(v)
                if v < best - 1e-7:
                    best, best_state, wait = v, {k: t.clone() for k, t in self.net.state_dict().items()}, 0
                else:
                    wait += 1
                    if wait >= patience:
                        break
        if best_state:
            self.net.load_state_dict(best_state)
        self.net.eval()
        return self

    def forecast(self, history: np.ndarray, steps: int = 1) -> np.ndarray:
        """Recursive forecast of `steps` future rows from the last `lookback` rows of `history` (n x 5)."""
        w = self._scale(history[-self.lookback:].astype(np.float32))
        out = []
        with torch.no_grad():
            for _ in range(steps):
                p = self.net(torch.from_numpy(w[None].astype(np.float32))).numpy()[0]
                out.append(p)
                w = np.vstack([w[1:], p])
        return self._unscale(np.array(out))

    def n_params(self) -> int:
        return sum(p.numel() for p in self.net.parameters() if p.requires_grad)

    def save(self, path: str) -> None:
        torch.save({"name": self.name, "lookback": self.lookback, "hp": self.hp, "lo": self.lo, "hi": self.hi,
                    "state": self.net.state_dict()}, path)

    @staticmethod
    def load(path: str) -> TSMP:
        d = torch.load(path, weights_only=False)
        m = TSMP(d["name"], d["lookback"], hp=d.get("hp"))
        m.lo, m.hi = d["lo"], d["hi"]
        m.net = build(d["name"], m.hp)
        m.net.load_state_dict(d["state"])
        m.net.eval()
        return m


# Simple estimates every learned model must beat
def persistence(history: np.ndarray, steps: int) -> np.ndarray:
    return np.repeat(history[-1:], steps, axis=0)


def seasonal_naive(history: np.ndarray, steps: int, period: int = 144) -> np.ndarray:
    return np.array([history[-period + (i % period)] for i in range(steps)])
