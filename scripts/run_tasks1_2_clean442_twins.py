# Aa script ma niche mujab ni libraries vapri che: numpy (matrix ane vector ganatri mate), cv2 (image resize ane grayscale karva mate), pennylane (quantum circuit U_ansatz banava ane statevector mate), sklearn (PCA, RFF, MLP, SVC-RBF, LogReg ane QWK/Accuracy/F1 score mate), ane scipy.stats.binomtest (exact McNemar test p-value mate).
# 442 clean test image par classical twins ane QFE compare karva mate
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


# aa function compute_dhash niche mujab nu kam ane calculation kare che
# compute_dhash function image ne 9x8 grayscale ma resize kare che ane pachi baju-baju na pixel vache difference I(x, y+1) > I(x, y) check karine 64-bit binary hash banave che. Jo be image no Hamming distance <= 5 hoy to te near-duplicate ganay che.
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


# aa function get_clean_442_mask niche mujab nu kam ane calculation kare che
# get_clean_442_mask function badhi 4690 train image na dHash sathe 520 test image na dHash compare kare che ane je 78 image sabse najik (duplicate) hoy ene kadhi nakhine 442 clean test image no boolean mask return kare che.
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


# aa function extract_qfe niche mujab nu kam ane calculation kare che
# extract_qfe function 16-d bottleneck vector x ne L2 norm ||x||_2 thi divide karine unit hypersphere par normalize kare che ane zero-padding pachhi PennyLane na fixed random unitary matrix U_ansatz sathe multiply karine |psi(x)> = U_ansatz |x> banave che, ane measurement mate probabilities |<k|psi(x)>|^2 athva Pauli-Z expectation <Z_i> return kare che.
def extract_qfe(X_tr, X_te, n_qubits, depth, entanglement, readout, seed=42):
    Ztr_p = X_tr[:, : 2 * n_qubits]
    Zte_p = X_te[:, : 2 * n_qubits]
    rng = np.random.default_rng(seed)
    weights = rng.uniform(0, 2 * np.pi, depth * 2 * n_qubits)
    dev = qml.device("default.qubit", wires=n_qubits)
    pairs = qcircuits.entangle_pairs(n_qubits, entanglement)

    @qml.qnode(dev)
    # aa function ansatz_only niche mujab nu kam ane calculation kare che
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

    # aa function prep_amp niche mujab nu kam ane calculation kare che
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


# aa function bootstrap_ci niche mujab nu kam ane calculation kare che
# bootstrap_ci function 1000 vakhat random replacement sathe test sample ni indexing karine QWK ane Accuracy na 2.5th ane 97.5th percentile dwara 95% confidence interval [CI_low, CI_high] calculate kare che.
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


# aa function mcnemar_p niche mujab nu kam ane calculation kare che
# mcnemar_p function be model na discordant predictions (n01 ane n10) par two-sided exact binomial test (p = 0.5) lagavine McNemar p-value return kare che jethi khabar pade ke be model vache fark significant che ke nahi.
def mcnemar_p(y_true, pred_a, pred_b):
    ca = pred_a == y_true
    cb = pred_b == y_true
    n01 = int(np.sum((~ca) & cb))
    n10 = int(np.sum(ca & (~cb)))
    if n01 + n10 == 0:
        return 1.0
    return float(binomtest(min(n01, n10), n01 + n10, 0.5).pvalue)


# aa function eval_model niche mujab nu kam ane calculation kare che
# eval_model function train split par classifier fit kare che, 442 clean test ane 520 full test par QWK, Accuracy, Macro-F1, 95% bootstrap CI, ane 16-d SVC-RBF same no McNemar p-value calculate karine dictionary return kare che.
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


# aa function main niche mujab nu kam ane calculation kare che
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
