# ahiya badha quantum circuit ane encoding gates banavya che
from __future__ import annotations

import itertools

import numpy as np
import pennylane as qml

from utils import scale_to_pi


# aa function entangle_pairs niche mujab nu kam ane calculation kare che
def entangle_pairs(n: int, scheme: str) -> list[tuple[int, int]]:
    if scheme == "none":
        return []
    if scheme == "ring":
        return [(i, i + 1) for i in range(n - 1)]
    return list(itertools.combinations(range(n), 2))           


# aa function make_circuit niche mujab nu kam ane calculation kare che
def make_circuit(n_qubits: int, depth: int, encoding: str, entanglement: str,
                 readout: str = "pz", noise: tuple | None = None,
                 prescaled: bool = False):
    if noise:
        dev = qml.device("default.mixed", wires=n_qubits)
    else:
        dev = qml.device("default.qubit", wires=n_qubits)
    pairs = entangle_pairs(n_qubits, entanglement)
    ntype, p = noise if noise else (None, 0.0)

    # aa function _noise_all niche mujab nu kam ane calculation kare che
    def _noise_all():
        if p <= 0:
            return
        for w in range(n_qubits):
            if ntype == "depolarizing":
                qml.DepolarizingChannel(p, wires=w)                          
            elif ntype == "bitflip":
                qml.BitFlip(p, wires=w)
            elif ntype == "phaseflip":
                qml.PhaseFlip(p, wires=w)

    # aa function _encode niche mujab nu kam ane calculation kare che
    def _encode(xv):
        n = n_qubits
        if encoding == "angle":
            for i in range(n):
                qml.RY(xv[:, i], wires=i)
                qml.RZ(xv[:, i] / 2, wires=i)
        elif encoding == "basis":
            for i in range(n):
                qml.RZ(xv[:, i], wires=i)
        elif encoding == "amplitude":
            v = xv if xv.ndim == 2 else xv[None, :]
            norms = np.linalg.norm(v, axis=1, keepdims=True)
            v = v / (norms + 1e-12)
            zero_mask = (norms.flatten() < 1e-10)
            if np.any(zero_mask):
                v[zero_mask, 0] = 1.0
            dim = 2 ** n                                                           
            if v.shape[1] < dim:
                v = np.pad(v, ((0, 0), (0, dim - v.shape[1])))
            v = v / np.linalg.norm(v, axis=1, keepdims=True)
            if v.shape[0] == 1:                                                  
                v = v[0]
            qml.MottonenStatePreparation(v, wires=range(n))
        elif encoding == "iqp":
            for i in range(n):
                qml.Hadamard(i)
                qml.RZ(xv[:, i], wires=i)
            for a, b in entangle_pairs(n, "ring"):
                qml.CNOT([a, b])
                qml.RZ(xv[:, a] * xv[:, b], wires=b)
                qml.CNOT([a, b])

    # aa function _body niche mujab nu kam ane calculation kare che
    def _body(x, weights):
        n = n_qubits
        xv = np.asarray(x, dtype=np.float64)
        if xv.ndim == 1:
            xv = xv[None, :]
        if not (prescaled or encoding in ("amplitude", "basis")):
            mins, maxs = xv.min(axis=0), xv.max(axis=0)
            span = np.where(maxs - mins < 1e-12, 1.0, maxs - mins)
            xv = (xv - mins) / span * 2 * np.pi - np.pi

        _encode(xv)
        _noise_all()

        for l in range(depth):
            w = weights[l * 2 * n:(l + 1) * 2 * n]                    
            for i in range(n):
                qml.RY(w[i], wires=i)
                qml.RZ(w[n + i], wires=i)
            for a, b in pairs:
                qml.CNOT([a, b])
            _noise_all()

    # aa function circuit niche mujab nu kam ane calculation kare che
    def circuit(x, weights):
        _body(x, weights)
        if readout == "probs":
            return qml.probs(wires=range(n_qubits))
        return [qml.expval(qml.PauliZ(i)) for i in range(n_qubits)]

    # aa function state_circuit niche mujab nu kam ane calculation kare che
    def state_circuit(x, weights):
        _body(x, weights)
        return qml.state()

    return qml.qnode(dev)(circuit), qml.qnode(dev)(state_circuit)


# aa function run_circuit niche mujab nu kam ane calculation kare che
def run_circuit(circuit_fn, x, weights, noise=None) -> np.ndarray:
    return np.asarray(circuit_fn(x, weights), dtype=np.float64)


# aa function n_features niche mujab nu kam ane calculation kare che
def n_features(n_qubits: int, readout: str) -> int:
    return 2 ** n_qubits if readout == "probs" else n_qubits



# aa function _batched_states niche mujab nu kam ane calculation kare che
def _batched_states(state_circuit, X: np.ndarray, weights: np.ndarray) -> np.ndarray:
    try:
        out = state_circuit(X, weights)
        out = np.asarray(out)
        if out.ndim == 2 and out.shape[0] == len(X):
            return out
    except Exception:
        pass
    return np.array([state_circuit(x, weights) for x in X])


# aa function expressibility niche mujab nu kam ane calculation kare che
def expressibility(state_circuit, weights, n_qubits: int, samples: int = 1000,
                   bins: int = 60, seed: int = 42) -> float:
    rng = np.random.default_rng(seed)
    S = max(samples // 2, 2)
    X1 = rng.uniform(0, np.pi, (S, n_qubits))
    X2 = rng.uniform(0, np.pi, (S, n_qubits))
    s1 = _batched_states(state_circuit, X1, weights)
    s2 = _batched_states(state_circuit, X2, weights)
    fs = np.clip(np.abs(np.sum(s1.conj() * s2, axis=1)) ** 2, 0.0, 1.0)

    edges = np.linspace(0, 1, bins + 1)
    hist, _ = np.histogram(fs, bins=edges)
    p_theta = hist / max(hist.sum(), 1)
    centers = (edges[:-1] + edges[1:]) / 2
    p_haar = (1 - centers) ** (n_qubits - 1) if n_qubits >= 2 else np.ones(bins)
    p_haar = p_haar / max(p_haar.sum(), 1e-12)

    cdf_t, cdf_h = np.cumsum(p_theta), np.cumsum(p_haar)
    return float(np.trapezoid(np.abs(cdf_t - cdf_h), centers))


# aa function entanglement_entropy niche mujab nu kam ane calculation kare che
def entanglement_entropy(state_circuit, weights, n_qubits: int,
                         samples: int = 200, seed: int = 42) -> float:
    rng = np.random.default_rng(seed)
    n = n_qubits
    X = rng.uniform(0, np.pi, (samples, n))
    states = _batched_states(state_circuit, X, weights)                
    probs2 = np.abs(states) ** 2
    t = probs2.reshape(len(states), *([2] * n))
    Q = np.zeros(len(states))
    for k in range(n):
        t2 = np.moveaxis(t, n - k, 1)                            
        marg = t2.sum(axis=tuple(range(2, n + 1)))                        
        Q += 1.0 - np.sum(marg ** 2, axis=1)
    return float(np.mean(Q / n))
