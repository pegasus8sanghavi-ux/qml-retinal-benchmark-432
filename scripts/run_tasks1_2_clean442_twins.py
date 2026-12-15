from __future__ import annotations

import json
import sys
from pathlib import Path

import cv2
import numpy as np
import pennylane as qml
from sklearn.decomposition import PCA
from sklearn.kernel_approximation import RBFSampler
from sklearn.linear_model import LogisticRegression, RidgeClassifier
from sklearn.metrics import accuracy_score, cohen_kappa_score, f1_score, roc_auc_score
from sklearn.model_selection import StratifiedShuffleSplit
from sklearn.neural_network import MLPClassifier
from sklearn.svm import SVC
from scipy.stats import binomtest

ROOT = Path(r"f:\quantum_overall_Research\final_final\quantumfeature1")
CACHE_512 = ROOT / "split_dataset_subsampled" / "cache_512_fov_bg"
BOT_CACHE = Path(r"C:\Users\bhavy\.gemini\antigravity\brain\8dd60ec4-812d-45f5-807d-7778fddfc832\scratch\cached_512_v2_bot16.npz")
OUT_JSON = ROOT / "reproducibility_audit" / "task1_2_clean442_twins.json"

sys.path.insert(0, str(ROOT / "quantum_features"))
from evaluation import qcircuits


def compute_dhash(img_path: Path) -> int:
    img = cv2.imread(str(img_path), cv2.IMREAD_GRAYSCALE)
    if img is None:
        return 0
    resized = cv2.resize(img, (9, 8), interpolation=cv2.INTER_AREA)
    diff = resized[:, 1:] > resized[:, :-1]
    h = 0
    for b in diff.flatten():
        h = (h << 1) | int(b)
    return h


def get_clean_442_mask():
    tr_hashes = []
    for cls_dir in sorted((CACHE_512 / "train").iterdir()):
        if cls_dir.is_dir() and cls_dir.name.isdigit():
            for p in sorted(cls_dir.iterdir()):
                if p.is_file():
                    tr_hashes.append(compute_dhash(p))
    tr_arr = np.array(tr_hashes, dtype=np.uint64)

    te_items = []
    for cls_dir in sorted((CACHE_512 / "test").iterdir()):
        if cls_dir.is_dir() and cls_dir.name.isdigit():
            for p in sorted(cls_dir.iterdir()):
                if p.is_file():
                    te_items.append(p)

    min_dists = np.zeros(len(te_items), dtype=np.int32)
    for i, p in enumerate(te_items):
        th = np.uint64(compute_dhash(p))
        xor = np.bitwise_xor(tr_arr, th)
        min_dists[i] = min(bin(int(x)).count("1") for x in xor)
    leak_indices = np.argsort(min_dists)[:78]
    clean_mask = np.ones(len(te_items), dtype=bool)
    clean_mask[leak_indices] = False
    return clean_mask


def extract_qfe(X_tr, X_te, n_qubits, depth, entanglement, readout, seed=42):
    Ztr_p = X_tr[:, : 2 * n_qubits]
    Zte_p = X_te[:, : 2 * n_qubits]
    rng = np.random.default_rng(seed)
    weights = rng.uniform(0, 2 * np.pi, depth * 2 * n_qubits)
    dev = qml.device("default.qubit", wires=n_qubits)
    pairs = qcircuits.entangle_pairs(n_qubits, entanglement)

    @qml.qnode(dev)
    def ansatz_only():
        for l in range(depth):
            w = weights[l * 2 * n_qubits : (l + 1) * 2 * n_qubits]
            for i in range(n_qubits):
                qml.RY(w[i], wires=i)
                qml.RZ(w[n_qubits + i], wires=i)
            for a, b in pairs:
                qml.CNOT([a, b])
        return qml.state()

    U_ansatz = qml.matrix(ansatz_only, wire_order=range(n_qubits))()

    def prep_amp(X):
        v = np.asarray(X, dtype=np.float64)
        norms = np.linalg.norm(v, axis=1, keepdims=True)
        v = v / (norms + 1e-12)
        zm = norms.flatten() < 1e-10
        if np.any(zm):
            v[zm, 0] = 1.0
        dim = 2 ** n_qubits
        if v.shape[1] < dim:
            v = np.pad(v, ((0, 0), (0, dim - v.shape[1])))
        v = v / np.linalg.norm(v, axis=1, keepdims=True)
        return v @ U_ansatz.T

    probs_tr = np.abs(prep_amp(Ztr_p)) ** 2
    probs_te = np.abs(prep_amp(Zte_p)) ** 2
    if readout == "probs":
        return probs_tr, probs_te
    dim = 2 ** n_qubits
    idxs = np.arange(dim)
    signs = np.empty((dim, n_qubits), dtype=np.float64)
    for q in range(n_qubits):
        signs[:, q] = 1.0 - 2.0 * ((idxs >> (n_qubits - 1 - q)) & 1)
    return probs_tr @ signs, probs_te @ signs


def bootstrap_ci(y_true, y_pred, n_boot=1000, seed=42):
    rng = np.random.default_rng(seed)
    n = len(y_true)
    qwks, accs = [], []
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        qwks.append(cohen_kappa_score(y_true[idx], y_pred[idx], weights="quadratic"))
        accs.append(accuracy_score(y_true[idx], y_pred[idx]) * 100.0)
    return (
        round(float(np.percentile(qwks, 2.5)), 4),
        round(float(np.percentile(qwks, 97.5)), 4),
        round(float(np.percentile(accs, 2.5)), 2),
        round(float(np.percentile(accs, 97.5)), 2),
    )


def mcnemar_p(y_true, pred_a, pred_b):
    ca = pred_a == y_true
    cb = pred_b == y_true
    n01 = int(np.sum((~ca) & cb))
    n10 = int(np.sum(ca & (~cb)))
    if n01 + n10 == 0:
        return 1.0
    return float(binomtest(min(n01, n10), n01 + n10, 0.5).pvalue)


def eval_model(name, y_tr, y_te, clean_mask, clf, X_tr_f, X_te_f, ref_pred_clean=None):
    clf.fit(X_tr_f, y_tr)
    pred_520 = clf.predict(X_te_f)
    pred_clean = pred_520[clean_mask]
    y_clean = y_te[clean_mask]

    qwk_c = round(float(cohen_kappa_score(y_clean, pred_clean, weights="quadratic")), 4)
    acc_c = round(float(accuracy_score(y_clean, pred_clean) * 100.0), 2)
    f1_c = round(float(f1_score(y_clean, pred_clean, average="macro") * 100.0), 2)
    q_lo, q_hi, a_lo, a_hi = bootstrap_ci(y_clean, pred_clean)

    qwk_520 = round(float(cohen_kappa_score(y_te, pred_520, weights="quadratic")), 4)
    acc_520 = round(float(accuracy_score(y_te, pred_520) * 100.0), 2)
    p_val = mcnemar_p(y_clean, ref_pred_clean, pred_clean) if ref_pred_clean is not None else None

    return {
        "name": name,
        "clean_n": int(clean_mask.sum()),
        "clean_qwk": qwk_c,
        "clean_qwk_ci95": [q_lo, q_hi],
        "clean_acc_pct": acc_c,
        "clean_acc_ci95": [a_lo, a_hi],
        "clean_macro_f1_pct": f1_c,
        "full520_qwk": qwk_520,
        "full520_acc_pct": acc_520,
        "mcnemar_p_vs_16d_svc": round(p_val, 5) if p_val is not None else None,
        "_pred_clean": pred_clean,
    }


def main():
    d = np.load(BOT_CACHE)
    X_tr, y_tr, X_te, y_te = d["X_tr"], d["y_tr"], d["X_te"], d["y_te"]
    clean_mask = get_clean_442_mask()
    print(f"Clean test images: {clean_mask.sum()}/{len(clean_mask)}")

    ref_clf = SVC(C=2.0, kernel="rbf", gamma="scale", random_state=42)
    ref_res = eval_model("Classical Twin: 16-d Bottleneck (SVC-RBF)", y_tr, y_te, clean_mask, ref_clf, X_tr, X_te)
    ref_pred_c = ref_res.pop("_pred_clean")

    results = [ref_res]

    pca8 = PCA(n_components=8, random_state=42)
    results.append(eval_model("Classical Twin: PCA-8 (SVC-RBF)", y_tr, y_te, clean_mask, SVC(C=2.0, kernel="rbf", gamma="scale", random_state=42), pca8.fit_transform(X_tr), pca8.transform(X_te), ref_pred_c))

    rff = RBFSampler(n_components=64, gamma="scale", random_state=42)
    results.append(eval_model("Classical Twin: RFF-64 (SVC-RBF)", y_tr, y_te, clean_mask, SVC(C=2.0, kernel="rbf", gamma="scale", random_state=42), rff.fit_transform(X_tr), rff.transform(X_te), ref_pred_c))

    rng = np.random.default_rng(42)
    W_elm = rng.normal(0, 1, size=(16, 64))
    Z_tr_elm = np.tanh(X_tr @ W_elm)
    Z_te_elm = np.tanh(X_te @ W_elm)
    results.append(eval_model("Classical Twin: ELM-64 (LogReg)", y_tr, y_te, clean_mask, LogisticRegression(C=1.0, max_iter=3000, random_state=42), Z_tr_elm, Z_te_elm, ref_pred_c))

    mlp = MLPClassifier(hidden_layer_sizes=(64, 32), max_iter=500, random_state=42)
    results.append(eval_model("Classical Twin: MLP (64-32)", y_tr, y_te, clean_mask, mlp, X_tr, X_te, ref_pred_c))

    qfe_specs = [
        ("Pure #1: N8_L3_amplitude_full_pz (LogReg)", 8, 3, "full", "pz", LogisticRegression(C=1.0, max_iter=3000, random_state=42)),
        ("Overall Top-1: N8_L5_amplitude_ring_probs (SVC-RBF)", 8, 5, "ring", "probs", SVC(C=2.0, kernel="rbf", gamma="scale", random_state=42)),
    ]
    for name, nq, dep, ent, ro, clf in qfe_specs:
        Q_tr, Q_te = extract_qfe(X_tr, X_te, nq, dep, ent, ro)
        r = eval_model(name, y_tr, y_te, clean_mask, clf, Q_tr, Q_te, ref_pred_c)
        r.pop("_pred_clean", None)
        results.append(r)

    for r in results:
        r.pop("_pred_clean", None)
        print(f"{r['name']}: Clean QWK={r['clean_qwk']} {r['clean_qwk_ci95']}, Acc={r['clean_acc_pct']}%, p={r['mcnemar_p_vs_16d_svc']}")

    OUT_JSON.write_text(json.dumps({"clean_n": int(clean_mask.sum()), "results": results}, indent=2), encoding="utf-8")
    print("Saved:", OUT_JSON)


if __name__ == "__main__":
    main()
