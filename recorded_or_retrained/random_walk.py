"""Cases: zero-drift Gaussian random walks and the 21 statistics that the model sees.

Each case has 48 independent standard-normal returns and one more, unseen, next-period return. Since the returns are
independent with zero mean, the probability that the next one is positive is 50% in every case.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

WINDOW = 48


def _finite(x: float, default: float = 0.0) -> float:
    return float(x) if np.isfinite(x) else default


def _statistics(r: np.ndarray) -> list[tuple[str, float]]:
    """The last three standardized returns and 18 indicators, in prompt order. All are scale-free."""
    n, sd = len(r), r.std() + 1e-12
    z = (r - r.mean()) / sd
    level = np.cumsum(r)  # log-price
    s, returns = pd.Series(level), pd.Series(r)

    sma5, sma20, sd20 = (s.rolling(5).mean().iloc[-1], s.rolling(20).mean().iloc[-1], s.rolling(20).std().iloc[-1])
    macd = s.ewm(span=12).mean() - s.ewm(span=26).mean()
    signal = macd.ewm(span=9).mean()
    gain = returns.clip(lower=0).rolling(14).mean().iloc[-1]
    loss = (-returns.clip(upper=0)).rolling(14).mean().iloc[-1]
    rsi = 100 - 100 / (1 + gain / (loss + 1e-12))
    lower, upper = sma20 - 2 * sd20, sma20 + 2 * sd20
    low14, high14 = level[-14:].min(), level[-14:].max()
    tp = level[-20:]

    def roc(k):
        return _finite(r[-k:].sum() / (sd * np.sqrt(k)))

    sign, run = np.sign(r[-1]), 0
    for x in r[::-1]:
        if np.sign(x) != sign or sign == 0:
            break
        run += 1

    roc6, roc12, roc24 = roc(6), roc(12), roc(24)
    last = [round(float(v), 3) for v in z[-3:]]
    return [
        ("r1", last[2]), ("r2", last[1]), ("r3", last[0]),
        ("mom", round(_finite(r.sum() / (sd * np.sqrt(n))), 3)),
        ("mac", round(_finite((sma5 - sma20) / sd), 3)),
        ("macd", round(_finite((macd.iloc[-1] - signal.iloc[-1]) / sd), 3)),
        ("rsi", round(_finite(rsi, 50.0), 1)),
        ("lrz", round(_finite(z[-1]), 3)),
        ("bbp", round(_finite((level[-1] - lower) / ((upper - lower) + 1e-12), 0.5), 3)),
        ("stoch", round(_finite(100 * (level[-1] - low14) / ((high14 - low14) + 1e-12), 50.0), 1)),
        ("cci", round(_finite((level[-1] - tp.mean()) / (0.015 * (np.abs(tp - tp.mean()).mean() + 1e-12))), 1)),
        ("atr", round(_finite(np.abs(r[-14:]).mean() / sd, 1.0), 3)),
        ("roc6", round(roc6, 3)), ("roc12", round(roc12, 3)), ("roc24", round(roc24, 3)),
        ("ac1", round(_finite(np.corrcoef(r[:-1], r[1:])[0, 1]), 3)),
        ("r3h", round(_finite(r[-3:].sum() / (sd * np.sqrt(3))), 3)),
        ("accel", round(roc6 - roc12, 3)),
        ("up", round(float(np.mean(r > 0)), 3)),
        ("vr", round(_finite(r[-6:].std() / sd, 1.0), 3)),
        ("strk", round(float(run * sign), 1)),
    ]


def make_cases(n: int, seed: int) -> list[dict]:
    """`n` cases from one seed: {"seed", "case", "data"}, where "data" is the line of statistics in the prompt."""
    rng = np.random.default_rng(seed)
    cases = []
    for i in range(n):
        draws = rng.normal(0, 1.0, WINDOW + 1)  # draws[0] is a burn-in value that is not used
        rng.normal(0, 1.0)                      # the unseen next-period return
        line = " ".join(f"{name}={value}" for name, value in _statistics(draws[1:]))
        cases.append({"seed": seed, "case": i, "data": line})
    return cases
