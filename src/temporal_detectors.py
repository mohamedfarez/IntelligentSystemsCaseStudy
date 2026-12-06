"""Detectors that score sequences of windows (WP3).

All detectors take 3-D arrays ``(n_sequences, seq_len, n_channels)`` and
return one anomaly score per sequence (higher = more unusual). The settings
are fixed in the development log (WP3) and are not tuned.

* :class:`SequenceIForest` — Isolation Forest (Liu et al., 2008) on the
  flattened sequence: tests whether temporal context helps.
* :class:`SequencePCA` — linear reconstruction with principal components:
  tests whether scoring by reconstruction helps.
* :class:`LSTMAutoencoder` — encoder-decoder LSTM that reconstructs the
  sequence (Malhotra et al., 2016): tests whether a non-linear sequence
  model helps.

For the two reconstruction models the score is the mean squared error of the
**last** ``last_steps`` steps (the most recent window), so that a change in
the most recent window is not diluted by the context before it.
"""

from __future__ import annotations

import os
import random
from dataclasses import dataclass, field

import numpy as np
from sklearn.decomposition import PCA
from sklearn.ensemble import IsolationForest

from src import config

# Deterministic cuBLAS kernels must be configured before the first GPU matrix
# product, so this is set when the module is imported.
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")


def _flat(X: np.ndarray) -> np.ndarray:
    return X.reshape(len(X), -1)


# ---------------------------------------------------------------------------
# Step 2: Isolation Forest on flattened sequences
# ---------------------------------------------------------------------------
class SequenceIForest:
    """Isolation Forest on the flattened sequence (same settings as IF-1)."""

    name = "if_seq"

    def __init__(self, seed: int = config.RANDOM_SEED, n_estimators: int = 200,
                 max_samples: int = 256) -> None:
        self.model = IsolationForest(n_estimators=n_estimators, max_samples=max_samples,
                                     random_state=seed, n_jobs=-1)

    def fit(self, X: np.ndarray) -> "SequenceIForest":
        self.model.fit(_flat(X))
        return self

    def score(self, X: np.ndarray) -> np.ndarray:
        return -self.model.score_samples(_flat(X))


# ---------------------------------------------------------------------------
# Step 3: PCA reconstruction
# ---------------------------------------------------------------------------
class SequencePCA:
    """Reconstruction of the flattened sequence from ``n_components`` components."""

    name = "pca_seq"

    def __init__(self, n_components: int = 8, last_steps: int = 1) -> None:
        self.model = PCA(n_components=n_components, svd_solver="full")
        self.last_steps = last_steps
        self.shape_: tuple[int, int] | None = None

    def fit(self, X: np.ndarray) -> "SequencePCA":
        self.shape_ = X.shape[1:]
        self.model.fit(_flat(X))
        return self

    def reconstruct(self, X: np.ndarray) -> np.ndarray:
        flat = self.model.inverse_transform(self.model.transform(_flat(X)))
        return flat.reshape((len(X),) + self.shape_)

    def feature_errors(self, X: np.ndarray) -> np.ndarray:
        """Squared error per channel, averaged over the last steps: ``(n, n_channels)``."""
        err = (self.reconstruct(X) - X) ** 2
        return err[:, -self.last_steps:, :].mean(axis=1)

    def score(self, X: np.ndarray) -> np.ndarray:
        return self.feature_errors(X).mean(axis=1)


# ---------------------------------------------------------------------------
# Step 4/5: LSTM autoencoder
# ---------------------------------------------------------------------------
def set_torch_seed(seed: int) -> None:
    """Seed Python, NumPy and PyTorch and switch PyTorch to deterministic mode."""
    import torch

    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(True, warn_only=True)


@dataclass
class LSTMAEConfig:
    """Fixed settings of the LSTM autoencoder (development log, WP3)."""

    hidden: int = 32
    bottleneck: int = 8
    lr: float = 1e-3
    batch_size: int = 64
    max_epochs: int = 200
    patience: int = 10
    clip_norm: float = 1.0
    last_steps: int = 1          # 10 for the one-minute input (last 10 minutes)
    seed: int = config.RANDOM_SEED
    device: str | None = None    # None: GPU if available


def _build_module(n_in: int, hidden: int, bottleneck: int):
    import torch
    from torch import nn

    class _LSTMAE(nn.Module):
        """Encoder LSTM -> bottleneck -> repeated -> decoder LSTM -> linear output."""

        def __init__(self) -> None:
            super().__init__()
            self.encoder = nn.LSTM(n_in, hidden, batch_first=True)
            self.to_code = nn.Linear(hidden, bottleneck)
            self.decoder = nn.LSTM(bottleneck, hidden, batch_first=True)
            self.output = nn.Linear(hidden, n_in)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            _, (h, _) = self.encoder(x)                # h: (1, batch, hidden)
            code = self.to_code(h[-1])                 # (batch, bottleneck)
            rep = code.unsqueeze(1).expand(-1, x.shape[1], -1)
            dec, _ = self.decoder(rep)
            return self.output(dec)

    return _LSTMAE()


@dataclass
class TrainingHistory:
    train_loss: list[float] = field(default_factory=list)
    stop_loss: list[float] = field(default_factory=list)
    best_epoch: int = 0


class LSTMAutoencoder:
    """LSTM encoder-decoder trained to reconstruct normal sequences."""

    name = "lstm_ae"

    def __init__(self, cfg: LSTMAEConfig | None = None) -> None:
        self.cfg = cfg or LSTMAEConfig()
        self.module = None
        self.history = TrainingHistory()

    @property
    def device(self):
        import torch
        if self.cfg.device:
            return torch.device(self.cfg.device)
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")

    def n_parameters(self) -> int:
        return int(sum(p.numel() for p in self.module.parameters()))

    def fit(self, X_fit: np.ndarray, X_stop: np.ndarray, verbose: bool = False) -> "LSTMAutoencoder":
        """Train on ``X_fit``; stop early on the loss of ``X_stop``; keep the best weights."""
        import torch

        set_torch_seed(self.cfg.seed)
        dev = self.device
        self.module = _build_module(X_fit.shape[2], self.cfg.hidden, self.cfg.bottleneck).to(dev)
        opt = torch.optim.Adam(self.module.parameters(), lr=self.cfg.lr)
        loss_fn = torch.nn.MSELoss()
        gen = torch.Generator().manual_seed(self.cfg.seed)
        fit_t = torch.from_numpy(np.ascontiguousarray(X_fit, dtype="float32"))
        loader = torch.utils.data.DataLoader(torch.utils.data.TensorDataset(fit_t),
                                             batch_size=self.cfg.batch_size, shuffle=True,
                                             generator=gen)
        best, best_state, wait = np.inf, None, 0
        self.history = TrainingHistory()
        for epoch in range(1, self.cfg.max_epochs + 1):
            self.module.train()
            total = 0.0
            for (xb,) in loader:
                xb = xb.to(dev)
                opt.zero_grad()
                loss = loss_fn(self.module(xb), xb)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.module.parameters(), self.cfg.clip_norm)
                opt.step()
                total += loss.item() * len(xb)
            self.history.train_loss.append(total / len(fit_t))
            stop = float(self._errors(X_stop).mean())
            self.history.stop_loss.append(stop)
            if verbose:
                print(f"epoch {epoch:3d}  train {self.history.train_loss[-1]:.4f}  stop {stop:.4f}")
            if stop < best - 1e-7:
                best, wait, self.history.best_epoch = stop, 0, epoch
                best_state = {k: v.detach().clone() for k, v in self.module.state_dict().items()}
            else:
                wait += 1
                if wait >= self.cfg.patience:
                    break
        if best_state is not None:          # otherwise the last weights are kept
            self.module.load_state_dict(best_state)
        return self

    def _errors(self, X: np.ndarray, batch: int = 1024) -> np.ndarray:
        """Squared reconstruction error per element, shape like ``X``."""
        import torch

        self.module.eval()
        out = []
        with torch.no_grad():
            for i in range(0, len(X), batch):
                xb = torch.from_numpy(np.ascontiguousarray(X[i:i + batch], dtype="float32")).to(self.device)
                out.append(((self.module(xb) - xb) ** 2).cpu().numpy())
        return np.concatenate(out) if out else np.empty((0,) + X.shape[1:], dtype="float32")

    def feature_errors(self, X: np.ndarray) -> np.ndarray:
        """Squared error per channel, averaged over the last steps: ``(n, n_channels)``."""
        return self._errors(X)[:, -self.cfg.last_steps:, :].mean(axis=1)

    def score(self, X: np.ndarray) -> np.ndarray:
        return self.feature_errors(X).mean(axis=1)
