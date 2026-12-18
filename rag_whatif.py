"""Counterfactual what-ifs for RAG configs, with a known ground truth.

The setup I wanted: a RAG pipeline where I *know* the true score of every
config, so when a model says "change this one knob" I can measure whether
that advice was actually good (regret vs. the oracle best change), instead
of just checking held-out RMSE. Real benchmarks can't do that part.

Discrete choices (chunking, retrieval, ...) define the regime. Continuous
knobs (chunk size, top-k, ...) only mean something inside a regime --
alpha (hybrid weight) does literally nothing unless retrieval is hybrid.
That structural detail is the whole point, so it is baked into both the
ground truth and the set of allowed one-knob changes.
"""

from __future__ import annotations

import itertools
import math
from dataclasses import dataclass, replace

import numpy as np

DISCRETE = {
    "chunking": ("fixed", "semantic", "sliding"),
    "embedding": ("small", "large"),
    "retrieval": ("sparse", "dense", "hybrid"),
    "reranker": ("none", "cross"),
    "generator": ("small", "large"),
}
CONTINUOUS = ("chunk_size", "overlap", "top_k", "alpha", "temperature")


@dataclass(frozen=True)
class Config:
    chunking: str = "fixed"
    embedding: str = "small"
    retrieval: str = "dense"
    reranker: str = "none"
    generator: str = "small"
    chunk_size: float = 512.0
    overlap: float = 0.1
    top_k: float = 5.0
    alpha: float = 0.5       # hybrid dense/sparse weight; inert otherwise
    temperature: float = 0.2


# --------------------------------------------------------------------------
# ground truth (the part you never get in real life)
# --------------------------------------------------------------------------

def true_quality(c: Config, difficulty: float = 0.0) -> float:
    """difficulty is 0 (easy workload) or 1 (hard); it shifts every config."""
    q = 0.52 - 0.12 * difficulty
    q += {"fixed": 0.0, "semantic": 0.030, "sliding": 0.015}[c.chunking]
    q += {"sparse": 0.0, "dense": 0.020, "hybrid": 0.040}[c.retrieval]

    # a bigger embedder only pays if something actually reads the vectors
    if c.embedding == "large":
        q += {"sparse": 0.0, "dense": 0.035, "hybrid": 0.020}[c.retrieval]

    # a bigger generator is context-bound: great retrieval, then it shines;
    # weak retrieval and it mostly hallucinates more fluently
    if c.generator == "large":
        good_context = (c.retrieval == "hybrid") + (c.embedding == "large")
        q += (0.005, 0.030, 0.060)[good_context]

    # optimal chunk size depends on how you chunk -- there is no global one
    opt = {"fixed": 400.0, "semantic": 850.0, "sliding": 600.0}[c.chunking]
    q -= 0.055 * (math.log(c.chunk_size / opt)) ** 2

    # overlap rescues sliding windows, just duplicates context elsewhere
    q += {"sliding": 0.10, "fixed": -0.05, "semantic": -0.025}[c.chunking] * c.overlap

    # top-k: more context helps hybrid, drowns a small dense embedder
    logk = math.log(c.top_k / 4.0)
    if c.retrieval == "hybrid":
        q += 0.035 * logk - 0.010 * max(0.0, logk - 1.2) ** 2
    elif c.retrieval == "dense" and c.embedding == "small":
        q += 0.020 * logk - 0.006 * max(0.0, c.top_k - 8.0)
    elif c.retrieval == "dense":
        q += 0.028 * logk - 0.002 * max(0.0, c.top_k - 12.0)
    else:  # sparse
        q += 0.012 * logk

    # reranker: worth it when there is a deep candidate pool to re-order,
    # a small tax when there isn't, useless on sparse scores
    if c.reranker == "cross":
        if c.retrieval == "sparse":
            q -= 0.010
        else:
            q += 0.055 / (1.0 + math.exp(-(c.top_k - 8.0) / 3.0)) - 0.012

    # alpha exists only inside the hybrid regime
    if c.retrieval == "hybrid":
        q -= 0.10 * (c.alpha - 0.65) ** 2

    # temperature: small models want it low, large ones tolerate more
    opt_t = 0.1 if c.generator == "small" else 0.3
    q -= 0.06 * (c.temperature - opt_t) ** 2
    return float(np.clip(q, 0.05, 0.97))


def true_cost(c: Config) -> float:
    """Cost in quality points, so utility = quality - cost is one number."""
    cost = 0.0015 * c.top_k
    cost += 0.040 if c.generator == "large" else 0.0
    cost += 0.015 if c.embedding == "large" else 0.0
    cost += 0.020 if c.reranker == "cross" else 0.0
    cost += 300.0 / c.chunk_size * 0.01   # smaller chunks, bigger index
    return cost


def true_utility(c: Config, difficulty: float = 0.0) -> float:
    return true_quality(c, difficulty) - true_cost(c)


# --------------------------------------------------------------------------
# logged data: biased, like every real config history
# --------------------------------------------------------------------------

def sample_logged(n: int, rng: np.random.Generator, noise: float = 0.015):
    """Historical runs. Hard workloads got the fancy configs (confounding:
    difficulty drives both the config people chose and the score), and
    top-k tends to be set high exactly when a reranker is on."""
    configs, difficulty, y = [], [], []
    for _ in range(n):
        hard = rng.random() < 0.45
        fancy = 0.75 if hard else 0.30   # P(pick the expensive option)
        c = Config(
            chunking=rng.choice(DISCRETE["chunking"], p=[0.5, 0.3, 0.2]),
            embedding="large" if rng.random() < fancy else "small",
            retrieval=rng.choice(DISCRETE["retrieval"],
                                 p=[0.2, 0.45, 0.35] if hard else [0.4, 0.4, 0.2]),
            reranker="cross" if rng.random() < (0.6 if hard else 0.25) else "none",
            generator="large" if rng.random() < fancy else "small",
            chunk_size=float(np.exp(rng.normal(math.log(512), 0.45))),
            overlap=float(rng.uniform(0.0, 0.4)),
            top_k=float(rng.integers(8, 21) if rng.random() < 0.6
                        else rng.integers(2, 9)),
            alpha=float(rng.uniform(0.2, 0.9)),
            temperature=float(rng.uniform(0.0, 0.6)),
        )
        if c.reranker == "none" and rng.random() < 0.7:
            c = replace(c, top_k=float(rng.integers(2, 9)))
        configs.append(c)
        difficulty.append(1.0 if hard else 0.0)
        y.append(true_utility(c, difficulty[-1]) + rng.normal(0, noise))
    return configs, np.array(difficulty), np.array(y)


def sample_uniform(n: int, rng: np.random.Generator) -> list[Config]:
    return [Config(
        chunking=rng.choice(DISCRETE["chunking"]),
        embedding=rng.choice(DISCRETE["embedding"]),
        retrieval=rng.choice(DISCRETE["retrieval"]),
        reranker=rng.choice(DISCRETE["reranker"]),
        generator=rng.choice(DISCRETE["generator"]),
        chunk_size=float(np.exp(rng.uniform(math.log(200), math.log(1400)))),
        overlap=float(rng.uniform(0.0, 0.4)),
        top_k=float(rng.integers(2, 21)),
        alpha=float(rng.uniform(0.2, 0.9)),
        temperature=float(rng.uniform(0.0, 0.6)),
    ) for _ in range(n)]


# --------------------------------------------------------------------------
# structurally valid one-knob changes (the counterfactual menu)
# --------------------------------------------------------------------------

GRIDS = {
    "chunk_size": (256.0, 400.0, 512.0, 700.0, 850.0, 1100.0),
    "overlap": (0.0, 0.1, 0.2, 0.35),
    "top_k": (3.0, 5.0, 8.0, 12.0, 16.0, 20.0),
    "alpha": (0.35, 0.5, 0.65, 0.8),
    "temperature": (0.0, 0.1, 0.2, 0.3, 0.5),
}


def neighbours(c: Config) -> list[tuple[str, Config]]:
    """Every single-knob change that is structurally valid from c.
    No alpha tweaks outside hybrid -- that knob does not exist there."""
    out = []
    for knob, levels in DISCRETE.items():
        for level in levels:
            if level != getattr(c, knob):
                out.append((f"{knob} -> {level}", replace(c, **{knob: level})))
    for knob, grid in GRIDS.items():
        if knob == "alpha" and c.retrieval != "hybrid":
            continue
        for value in grid:
            if abs(value - getattr(c, knob)) > 1e-9:
                out.append((f"{knob} -> {value:g}", replace(c, **{knob: value})))
    return out


# --------------------------------------------------------------------------
# feature builders + ridge
# --------------------------------------------------------------------------

def _cont(c: Config) -> dict[str, float]:
    return {
        "log_chunk": math.log(c.chunk_size / 512.0),
        "overlap": c.overlap,
        "log_k": math.log(c.top_k / 5.0),
        "alpha": c.alpha - 0.5,
        "temperature": c.temperature,
    }


def features(c: Config, difficulty: float, mode: str) -> dict[str, float]:
    f: dict[str, float] = {"bias": 1.0, "difficulty": difficulty}
    for knob, levels in DISCRETE.items():
        for level in levels[1:]:            # first level is the reference
            f[f"{knob}={level}"] = 1.0 if getattr(c, knob) == level else 0.0
    cont = _cont(c)
    for name, v in cont.items():
        f[name] = v
        f[f"{name}^2"] = v * v
    if mode == "additive":
        return f
    # regime-aware: discrete x discrete, and discrete x the continuous
    # knobs whose meaning changes by regime
    keys = [k for k in f if "=" in k]
    for a, b in itertools.combinations(keys, 2):
        if a.split("=")[0] != b.split("=")[0]:
            f[f"{a} x {b}"] = f[a] * f[b]
    for knob in ("chunking", "retrieval", "reranker", "embedding", "generator"):
        for level in DISCRETE[knob][1:]:
            on = 1.0 if getattr(c, knob) == level else 0.0
            for name in ("log_chunk", "log_chunk^2", "overlap",
                         "log_k", "log_k^2", "alpha", "temperature"):
                f[f"{knob}={level} x {name}"] = on * f[name]
    return f


class RidgeModel:
    def __init__(self, mode: str):
        self.mode = mode

    def fit(self, configs, difficulty, y, lambdas=(0.1, 1.0, 10.0, 100.0)):
        rows = [features(c, d, self.mode) for c, d in zip(configs, difficulty)]
        self.names = sorted({k for r in rows for k in r} - {"bias"})
        X = self._matrix(rows)
        self.mu, self.sd = X.mean(0), X.std(0) + 1e-9
        Xs = (X - self.mu) / self.sd
        # 5-fold CV for the ridge strength; deterministic folds
        idx = np.arange(len(y))
        best, best_err = None, np.inf
        for lam in lambdas:
            err = 0.0
            for fold in range(5):
                te, tr = idx % 5 == fold, idx % 5 != fold
                w = self._solve(Xs[tr], y[tr], lam)
                err += float(np.mean((y[te] - self._pred(Xs[te], w)) ** 2))
            if err < best_err:
                best, best_err = lam, err
        self.lam = best
        self.w = self._solve(Xs, y, best)
        return self

    @staticmethod
    def _solve(Xs, y, lam):
        # intercept unpenalized, handled by centering y on the train mean
        ybar = y.mean()
        A = Xs.T @ Xs + lam * np.eye(Xs.shape[1])
        return np.concatenate([[ybar], np.linalg.solve(A, Xs.T @ (y - ybar))])

    @staticmethod
    def _pred(Xs, w):
        return w[0] + Xs @ w[1:]

    def _matrix(self, rows):
        return np.array([[r.get(k, 0.0) for k in self.names] for r in rows])

    def predict(self, configs, difficulty=0.0):
        if isinstance(configs, Config):
            configs = [configs]
        rows = [features(c, difficulty, self.mode) for c in configs]
        return self._pred((self._matrix(rows) - self.mu) / self.sd, self.w)


class MarginalModel:
    """The leaderboard approach: each knob level scored by its raw average
    in the logs, ignoring what it was combined with and how hard the
    workload was. This is how a lot of config decisions actually get made."""

    def fit(self, configs, difficulty, y):
        self.level_mean, self.bucket_mean = {}, {}
        for knob, levels in DISCRETE.items():
            for level in levels:
                vals = [yy for c, yy in zip(configs, y)
                        if getattr(c, knob) == level]
                self.level_mean[(knob, level)] = float(np.mean(vals))
        for knob, grid in GRIDS.items():
            for value in grid:
                vals = [yy for c, yy in zip(configs, y)
                        if abs(getattr(c, knob) - value)
                        == min(abs(getattr(c, knob) - g) for g in grid)]
                self.bucket_mean[(knob, value)] = float(np.mean(vals)) if vals else 0.0
        self._configs = configs
        return self

    def delta(self, c: Config, cand: Config) -> float:
        for knob in DISCRETE:
            if getattr(c, knob) != getattr(cand, knob):
                return (self.level_mean[(knob, getattr(cand, knob))]
                        - self.level_mean[(knob, getattr(c, knob))])
        for knob, grid in GRIDS.items():
            if getattr(c, knob) != getattr(cand, knob):
                nearest = min(grid, key=lambda g: abs(g - getattr(c, knob)))
                return (self.bucket_mean[(knob, getattr(cand, knob))]
                        - self.bucket_mean[(knob, nearest)])
        return 0.0


# --------------------------------------------------------------------------
# advice evaluation: regret against the oracle best one-knob change
# --------------------------------------------------------------------------

def evaluate_advice(predict_delta, starts: list[Config]) -> dict:
    """predict_delta(c, candidates) -> predicted gain per candidate.
    Realized gain and regret are scored on the true utility."""
    gains, regrets, hits, oracle_gains = [], [], 0, []
    for c in starts:
        cands = neighbours(c)
        true_deltas = np.array([true_utility(cand) - true_utility(c)
                                for _, cand in cands])
        oracle = max(0.0, float(true_deltas.max()))
        pred = np.asarray(predict_delta(c, [cand for _, cand in cands]))
        pick = int(np.argmax(pred))
        gain = float(true_deltas[pick]) if pred[pick] > 0 else 0.0
        gains.append(gain)
        regrets.append(oracle - gain)
        oracle_gains.append(oracle)
        hits += int(gain >= oracle - 1e-9)
    return {
        "mean_gain": float(np.mean(gains)),
        "mean_regret": float(np.mean(regrets)),
        "oracle_gain": float(np.mean(oracle_gains)),
        "oracle_hit_rate": hits / len(starts),
        "harmful_rate": float(np.mean([g < -0.005 for g in gains])),
    }
