# badha 432 model na 5-class result ane calibration ahiya calculate thase
from __future__ import annotations

import itertools
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import pennylane as qml
import torch
import torch.nn as nn
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, cohen_kappa_score, confusion_matrix, f1_score, roc_auc_score
from sklearn.svm import SVC
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from torchvision.models import resnet50

ROOT = Path(r"f:\quantum_overall_Research\final_final\quantumfeature1")
CACHE_512 = ROOT / "split_dataset_subsampled" / "cache_512_fov_bg"
CKPT_PATH = ROOT / "reproducibility_audit" / "resnet50_512_v2_best.pt"
BOT_CACHE = Path(r"C:\Users\bhavy\.gemini\antigravity\brain\8dd60ec4-812d-45f5-807d-7778fddfc832\scratch\cached_512_v2_bot16.npz")
OUT_CSV = ROOT / "reproducibility_audit" / "table7b_all_432_results.csv"
OUT_JSON = ROOT / "reproducibility_audit" / "table7b_all_432_summary.json"

sys.path.insert(0, str(ROOT / "quantum_features"))
from evaluation.config import GRID
from evaluation import qcircuits


# aa class Cached512Dataset data ane model nu structure sambhale che
class Cached512Dataset(Dataset):
    # aa function __init__ niche mujab nu kam ane calculation kare che
    def __init__(self, split_dir: Path):
        self.items = []
        for cls_dir in sorted(split_dir.iterdir()):
            if cls_dir.is_dir() and cls_dir.name.isdigit():
                lbl = int(cls_dir.name)
                for p in sorted(cls_dir.iterdir()):
                    if p.is_file():
                        self.items.append((p, lbl))

    # aa function __len__ niche mujab nu kam ane calculation kare che
    def __len__(self):
        return len(self.items)

    # aa function __getitem__ niche mujab nu kam ane calculation kare che
    def __getitem__(self, idx):
        p, lbl = self.items[idx]
        bgr = cv2.imread(str(p), cv2.IMREAD_COLOR)
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        t = torch.from_numpy(rgb.transpose(2, 0, 1)).float() / 255.0
        return t, lbl


# aa class ResNet50Bottleneck16 data ane model nu structure sambhale che
class ResNet50Bottleneck16(nn.Module):
    # aa function __init__ niche mujab nu kam ane calculation kare che
    def __init__(self, bot_dim=16):
        super().__init__()
        self.backbone = resnet50(weights=None)
        self.backbone.fc = nn.Identity()
        self.bottleneck = nn.Sequential(
            nn.Linear(2048, 256),
            nn.BatchNorm1d(256),
            nn.GELU(),
            nn.Dropout(0.3),
            nn.Linear(256, bot_dim),
            nn.Tanh(),
        )
        self.head = nn.Linear(bot_dim, 5)

    # aa function forward niche mujab nu kam ane calculation kare che
    def forward(self, x):
        return self.bottleneck(self.backbone(x))


@torch.no_grad()
# aa function get_or_extract_bottleneck niche mujab nu kam ane calculation kare che
def get_or_extract_bottleneck():
    if BOT_CACHE.exists():
        d = np.load(BOT_CACHE)
        return d["X_tr"], d["y_tr"], d["X_te"], d["y_te"]

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = ResNet50Bottleneck16(16).to(device)
    model.load_state_dict(torch.load(CKPT_PATH, map_location=device, weights_only=True))
    model.eval()
    norm = transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])

    # aa function run_loader niche mujab nu kam ane calculation kare che
    def run_loader(split_name, use_tta):
        ds = Cached512Dataset(CACHE_512 / split_name)
        dl = DataLoader(ds, batch_size=32, shuffle=False, num_workers=0)
        bots, ys = [], []
        for imgs, labels in dl:
            imgs = imgs.to(device, non_blocking=True)
            views = [imgs]
            if use_tta:
                views.extend([torch.flip(imgs, [3]), torch.flip(imgs, [2]), torch.flip(imgs, [2, 3])])
            acc = 0
            for v in views:
                with torch.amp.autocast("cuda"):
                    acc = acc + model(norm(v)).float() / len(views)
            bots.append(acc.cpu().numpy())
            ys.append(labels.numpy())
        return np.vstack(bots), np.concatenate(ys)

    X_tr, y_tr = run_loader("train", use_tta=False)
    X_te, y_te = run_loader("test", use_tta=True)
    np.savez(BOT_CACHE, X_tr=X_tr, y_tr=y_tr, X_te=X_te, y_te=y_te)
    return X_tr, y_tr, X_te, y_te


# aa function extract_both_readouts niche mujab nu kam ane calculation kare che
def extract_both_readouts(n_qubits, depth, encoding, entanglement, X_tr, X_te, seed=42):
    rng = np.random.default_rng(seed)
    weights = rng.uniform(0, 2 * np.pi, depth * 2 * n_qubits)
    if encoding == "amplitude":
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

        S_tr, S_te = prep_amp(X_tr), prep_amp(X_te)
    else:
        _, state_fn = qcircuits.make_circuit(n_qubits, depth, encoding, entanglement, readout="probs", prescaled=True)
        S_tr = np.asarray(state_fn(X_tr, weights))
        S_te = np.asarray(state_fn(X_te, weights))

    probs_tr, probs_te = np.abs(S_tr) ** 2, np.abs(S_te) ** 2
    dim = 2 ** n_qubits
    idxs = np.arange(dim)
    signs = np.empty((dim, n_qubits), dtype=np.float64)
    for q in range(n_qubits):
        signs[:, q] = 1.0 - 2.0 * ((idxs >> (n_qubits - 1 - q)) & 1)
    return probs_tr @ signs, probs_te @ signs, probs_tr, probs_te


# aa function eval_full_7b niche mujab nu kam ane calculation kare che
def eval_full_7b(y_true, y_pred, probs):
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1, 2, 3, 4])
    row_dict = {
        "qwk": round(float(cohen_kappa_score(y_true, y_pred, weights="quadratic")), 4),
        "acc_pct": round(float(accuracy_score(y_true, y_pred) * 100.0), 2),
        "macro_f1_pct": round(float(f1_score(y_true, y_pred, average="macro") * 100.0), 2),
    }
    rt = (y_true >= 2).astype(int)
    row_dict["ref_auc"] = round(float(roc_auc_score(rt, probs[:, 2:].sum(axis=1))), 4)

    conf = probs.max(axis=1)
    correct = (y_pred == y_true).astype(np.float32)
    bins = np.linspace(0, 1, 11)
    ece = 0.0
    for i in range(10):
        m = (conf > bins[i]) & (conf <= bins[i + 1])
        if m.sum() > 0:
            ece += (m.sum() / len(y_true)) * abs(correct[m].mean() - conf[m].mean())
    y_oh = np.eye(5)[y_true]
    brier = float(np.mean(np.sum((probs - y_oh) ** 2, axis=1)))
    row_dict["ece"] = round(float(ece), 4)
    row_dict["brier"] = round(float(brier), 4)

    for c in range(5):
        tp = cm[c, c]
        fn = cm[c, :].sum() - tp
        fp = cm[:, c].sum() - tp
        tn = cm.sum() - tp - fn - fp
        sens = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        spec = tn / (tn + fp) if (tn + fp) > 0 else 0.0
        f1 = 2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) > 0 else 0.0
        row_dict[f"g{c}_sens_pct"] = round(sens * 100.0, 2)
        row_dict[f"g{c}_spec_pct"] = round(spec * 100.0, 2)
        row_dict[f"g{c}_f1_pct"] = round(f1 * 100.0, 2)
    return row_dict


# aa function main niche mujab nu kam ane calculation kare che
def main():
    t0 = time.perf_counter()
    X_tr, y_tr, X_te, y_te = get_or_extract_bottleneck()
    print(f"Loaded bottleneck train={X_tr.shape}, test={X_te.shape} ({time.perf_counter()-t0:.1f}s)", flush=True)

    X_by_N = {}
    for n in GRID["n_qubits"]:
        Ztr_p = X_tr[:, : 2 * n]
        Zte_p = X_te[:, : 2 * n]
        mn = Ztr_p.min(axis=0)
        sp_v = np.where(Ztr_p.max(axis=0) - mn < 1e-12, 1.0, Ztr_p.max(axis=0) - mn)
        X_by_N[n] = (
            -np.pi + 2.0 * np.pi * (Ztr_p - mn) / sp_v,
            -np.pi + 2.0 * np.pi * np.clip((Zte_p - mn) / sp_v, 0.0, 1.0),
            Ztr_p,
            Zte_p,
        )

    rows = []
    combos = list(itertools.product(GRID["n_qubits"], GRID["depth"], GRID["encoding"], GRID["entanglement"]))
    for idx, (n, L, enc, ent) in enumerate(combos, 1):
        Xin_tr = X_by_N[n][2] if enc == "amplitude" else X_by_N[n][0]
        Xin_te = X_by_N[n][3] if enc == "amplitude" else X_by_N[n][1]
        pz_tr, pz_te, probs_tr, probs_te = extract_both_readouts(n, L, enc, ent, Xin_tr, Xin_te, seed=42)
        for ro, Ztr_q, Zte_q, fdim in [("pz", pz_tr, pz_te, n), ("probs", probs_tr, probs_te, 2 ** n)]:
            tag = f"N{n}_L{L}_{enc}_{ent}_{ro}"
            for head_name, clf in [
                ("svc_rbf", SVC(kernel="rbf", C=2.0, gamma="scale", probability=True, random_state=42)),
                ("logreg", LogisticRegression(C=1.0, max_iter=3000, random_state=42)),
            ]:
                clf.fit(Ztr_q, y_tr)
                pr = clf.predict(Zte_q)
                pb = clf.predict_proba(Zte_q)
                m = eval_full_7b(y_te, pr, pb)
                rows.append({
                    "tag": tag,
                    "classifier": head_name,
                    "n_qubits": n,
                    "depth": L,
                    "encoding": enc,
                    "entanglement": ent,
                    "readout": ro,
                    "feature_dim": fdim,
                    **m,
                })
        if idx % 27 == 0:
            print(f"Completed {idx * 4}/432 configs ({time.perf_counter()-t0:.1f}s)", flush=True)

    df = pd.DataFrame(rows).sort_values(["qwk", "acc_pct", "macro_f1_pct"], ascending=False).reset_index(drop=True)
    df.to_csv(OUT_CSV, index=False)

    best_pure = df[df["classifier"] == "logreg"].iloc[0].to_dict()
    best_hybrid = df[df["classifier"] == "svc_rbf"].iloc[0].to_dict()
    best_overall_qwk = df.iloc[0].to_dict()
    best_overall_acc = df.sort_values(["acc_pct", "qwk", "macro_f1_pct"], ascending=False).iloc[0].to_dict()

    summary = {
        "total_configs": len(df),
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "best_pure_qwk": best_pure,
        "best_hybrid_qwk": best_hybrid,
        "best_overall_qwk": best_overall_qwk,
        "best_overall_acc": best_overall_acc,
    }
    OUT_JSON.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("Saved:", OUT_CSV)
    print("Best Pure (LogReg):", best_pure["tag"], best_pure["qwk"], best_pure["acc_pct"], best_pure["ece"])
    print("Best Hybrid (SVC-RBF):", best_hybrid["tag"], best_hybrid["qwk"], best_hybrid["acc_pct"], best_hybrid["ece"])
    print("Best Overall Acc:", best_overall_acc["tag"], best_overall_acc["classifier"], best_overall_acc["qwk"], best_overall_acc["acc_pct"], best_overall_acc["ece"])


if __name__ == "__main__":
    main()
