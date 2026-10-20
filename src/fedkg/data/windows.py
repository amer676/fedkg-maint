"""Turn per-machine time series into fixed-length (window, features) samples."""

import numpy as np
import pandas as pd


def _left_pad(x: np.ndarray, window: int) -> np.ndarray:
    """Repeat the first row so series shorter than `window` still yield one sample."""
    if len(x) >= window:
        return x
    return np.concatenate([np.repeat(x[:1], window - len(x), axis=0), x])


def sliding_windows(
    df: pd.DataFrame, features: list[str], target: str, group: str, window: int, stride: int = 1
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """All windows inside each group; the label is the target at each window's last row.

    Returns X (N, window, F) float32, y (N,) float32 and the group id of every window.
    """
    xs, ys, ids = [], [], []
    for gid, g in df.groupby(group, sort=True):
        x = _left_pad(g[features].to_numpy(np.float32), window)
        y = _left_pad(g[target].to_numpy(np.float32)[:, None], window)[:, 0]
        ends = np.arange(window, len(x) + 1, stride)
        if ends[-1] != len(x):  # always keep the most recent window
            ends = np.append(ends, len(x))
        views = np.lib.stride_tricks.sliding_window_view(x, window, axis=0)  # (T-window+1, F, window)
        xs.append(views[ends - window].transpose(0, 2, 1))
        ys.append(y[ends - 1])
        ids.append(np.full(len(ends), gid))
    return np.concatenate(xs).astype(np.float32), np.concatenate(ys), np.concatenate(ids)


def last_windows(
    df: pd.DataFrame, features: list[str], target: str, group: str, window: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Only the final window of each group (the standard C-MAPSS test protocol)."""
    xs, ys, ids = [], [], []
    for gid, g in df.groupby(group, sort=True):
        xs.append(_left_pad(g[features].to_numpy(np.float32), window)[-window:])
        ys.append(g[target].iloc[-1])
        ids.append(gid)
    return np.stack(xs).astype(np.float32), np.asarray(ys, np.float32), np.asarray(ids)
