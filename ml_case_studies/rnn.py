"""NumPy implementation of an RNN's tanh forward recurrence."""

from __future__ import annotations

import numpy as np


def forward(
    inputs: np.ndarray,
    input_weights: np.ndarray,
    recurrent_weights: np.ndarray,
    bias: np.ndarray,
    initial_state: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Return all hidden states and the final hidden state.

    ``inputs``: (batch, time, input_features), ``input_weights``: (hidden, input_features),
    ``recurrent_weights``: (hidden, hidden), ``bias``: (hidden,),
    ``initial_state``: (batch, hidden), default zero.
    Uses the column-vector formula h_t = tanh(W x_t + U h_(t-1) + b),
    applied to batch rows. Output shape is (batch, time, hidden).
    """
    x, w, u, b = [np.asarray(v, dtype=np.float64) for v in (inputs, input_weights, recurrent_weights, bias)]
    if x.ndim != 3 or w.ndim != 2 or u.ndim != 2 or b.ndim != 1:
        raise ValueError("Expected rank-3 inputs, rank-2 weights and rank-1 bias")
    batch, time, features = x.shape
    hidden, w_features = w.shape
    if min(batch, features, hidden) < 1 or features != w_features or u.shape != (hidden, hidden) or b.shape != (hidden,):
        raise ValueError("Incompatible recurrence shapes")
    h = np.zeros((batch, hidden), dtype=np.float64) if initial_state is None else np.asarray(initial_state, dtype=np.float64).copy()
    if h.shape != (batch, hidden):
        raise ValueError("Initial state shape mismatch")
    if not all(np.isfinite(arr).all() for arr in (x, w, u, b, h)):
        raise ValueError("Recurrence requires finite arrays")
    states = np.empty((batch, time, hidden), dtype=np.float64)
    for t in range(time):
        h = np.tanh(x[:, t, :] @ w.T + h @ u.T + b)
        states[:, t, :] = h
    return states, h
