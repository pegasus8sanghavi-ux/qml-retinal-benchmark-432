# EyePACS single source 5-fold ane external dataset test ahiya che
from __future__ import annotations

import json
import re
import sys
import time
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pennylane as qml
import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, cohen_kappa_score, confusion_matrix, f1_score, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold, StratifiedShuffleSplit
from sklearn.svm import SVC
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from torchvision.models import ResNet50_Weights, resnet50

ROOT = Path(r"f:\quantum_overall_Research\final_final\quantumfeature1")
DATA_ROOT = ROOT / "split_dataset_subsampled"
OUT_FIG_DIR = ROOT / "paper_figures_q1"
OUT_JSON = ROOT / "reproducibility_audit" / "q1_clinical_and_external.json"
MEMMAP_PATH = Path(r"C:\Users\bhavy\.gemini\antigravity\brain\8dd60ec4-812d-45f5-807d-7778fddfc832\scratch\tmp_bg512.dat")

sys.path.insert(0, str(ROOT / "quantum_features"))
from evaluation import qcircuits

W_MAT = torch.tensor([[((i - j) ** 2) / 16.0 for j in range(5)] for i in range(5)], dtype=torch.float32)


# aa function classify_source niche mujab nu kam ane calculation kare che
def classify_source(fname: str) -> str:
    if "_left" in fname or "_right" in fname:
        return "EyePACS_LR"
    if "-GF-" in fname or re.match(r"^[0-9a-f]{12}-", fname):
        return "APTOS_GF_Hex"
    if re.match(r"^\d{3}-\d{4}-\d{3}", fname):
        return "DDR_ID_007"
    return "Other_Compiled"


# aa function extract_patient_id niche mujab nu kam ane calculation kare che
def extract_patient_id(fname: str) -> str:
    if "_left" in fname or "_right" in fname:
        return fname.split("_")[0]
    return fname.rsplit(".", 1)[0]


# aa function preprocess_fundus_512 niche mujab nu kam ane calculation kare che
def preprocess_fundus_512(bgr: np.ndarray) -> np.ndarray:
    rgb = cv2.cvtColor(cv2.resize(bgr, (512, 512), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)
    blur = cv2.GaussianBlur(rgb, (0, 0), sigmaX=16)
    ben = cv2.addWeighted(rgb, 4.0, blur, -4.0, 128)
    return cv2.addWeighted(rgb, 0.5, ben, 0.5, 0)


# aa function diff_qwk_loss niche mujab nu kam ane calculation kare che
def diff_qwk_loss(logits: torch.Tensor, targets: torch.Tensor, device: torch.device) -> torch.Tensor:
    probs = torch.softmax(logits, dim=1)
    y_oh = torch.zeros_like(probs).scatter_(1, targets.unsqueeze(1), 1.0)
    O = probs.T @ y_oh
    E = torch.outer(probs.sum(dim=0), y_oh.sum(dim=0)) / max(float(targets.size(0)), 1.0)
    W = W_MAT.to(device)
    return (W * O).sum() / ((W * E).sum() + 1e-8)


# aa class MemmapDataset data ane model nu structure sambhale che
class MemmapDataset(Dataset):
    # aa function __init__ niche mujab nu kam ane calculation kare che
    def __init__(self, mm: np.memmap, indices: np.ndarray, labels: np.ndarray, transform=None):
        self.mm = mm
        self.indices = indices
        self.labels = labels
        self.transform = transform

    # aa function __len__ niche mujab nu kam ane calculation kare che
    def __len__(self):
        return len(self.indices)

    # aa function __getitem__ niche mujab nu kam ane calculation kare che
    def __getitem__(self, i):
        idx = int(self.indices[i])
        arr = np.array(self.mm[idx], copy=True)
        img_t = torch.from_numpy(arr.transpose(2, 0, 1)).float() / 255.0
        if self.transform is not None:
            img_t = self.transform(img_t)
        return img_t, int(self.labels[idx])


# aa class ResNet50Bottleneck16 data ane model nu structure sambhale che
class ResNet50Bottleneck16(nn.Module):
    # aa function __init__ niche mujab nu kam ane calculation kare che
    def __init__(self, bot_dim=16):
        super().__init__()
        self.backbone = resnet50(weights=ResNet50_Weights.IMAGENET1K_V2)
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
    def forward(self, x, return_bot=False):
        z = self.bottleneck(self.backbone(x))
        logits = self.head(z)
        return (logits, z) if return_bot else logits


# aa function extract_qfe_n6_l1_amp_none_probs niche mujab nu kam ane calculation kare che
def extract_qfe_n6_l1_amp_none_probs(B_tr, B_te, n_qubits=6, depth=1, ent="none", seed=42):
    rng = np.random.default_rng(seed)
    weights = rng.uniform(0, 2 * np.pi, depth * 2 * n_qubits)
    dev = qml.device("default.qubit", wires=n_qubits)
    pairs = qcircuits.entangle_pairs(n_qubits, ent)

    @qml.qnode(dev)
    # aa function ansatz_only niche mujab nu kam ane calculation kare che
    def ansatz_only():
        for l in range(depth):
            w = weights[l * 2 * n_qubits : (l + 1) * 2 * n_qubits]
            for i in range(n_qubits):
                qml.RY(w[i], wires=i); qml.RZ(w[n_qubits + i], wires=i)
            for a, b in pairs:
                qml.CNOT([a, b])
        return qml.state()

    U = qml.matrix(ansatz_only, wire_order=range(n_qubits))()

    # aa function prep niche mujab nu kam ane calculation kare che
    def prep(X):
        v = np.asarray(X[:, : 2 * n_qubits], dtype=np.float64)
        norms = np.linalg.norm(v, axis=1, keepdims=True)
        v = v / (norms + 1e-12)
        zm = norms.flatten() < 1e-10
        if np.any(zm):
            v[zm, 0] = 1.0
        dim = 2 ** n_qubits
        if v.shape[1] < dim:
            v = np.pad(v, ((0, 0), (0, dim - v.shape[1])))
        v = v / np.linalg.norm(v, axis=1, keepdims=True)
        return np.abs(v @ U.T) ** 2

    return prep(B_tr), prep(B_te)


# aa function per_class_metrics niche mujab nu kam ane calculation kare che
def per_class_metrics(y_true, y_pred):
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1, 2, 3, 4])
    names = ["0: No DR", "1: Mild", "2: Moderate", "3: Severe", "4: PDR"]
    rows = []
    tot = cm.sum()
    for c in range(5):
        tp = int(cm[c, c])
        fn = int(cm[c, :].sum() - tp)
        fp = int(cm[:, c].sum() - tp)
        tn = int(tot - tp - fn - fp)
        sens = round(tp / max(tp + fn, 1) * 100.0, 2)
        spec = round(tn / max(tn + fp, 1) * 100.0, 2)
        prec = round(tp / max(tp + fp, 1) * 100.0, 2)
        f1 = round(2 * tp / max(2 * tp + fp + fn, 1) * 100.0, 2)
        rows.append({"grade": names[c], "support": int(cm[c, :].sum()), "sens_pct": sens, "spec_pct": spec, "prec_pct": prec, "f1_pct": f1})
    return rows


# aa function calibration_metrics niche mujab nu kam ane calculation kare che
def calibration_metrics(y_true, probs, n_bins=10):
    y_oh = np.eye(5)[y_true]
    brier = float(np.mean(np.sum((probs - y_oh) ** 2, axis=1)))
    confs = probs.max(axis=1)
    preds = probs.argmax(axis=1)
    accs = (preds == y_true).astype(float)
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    bin_confs, bin_accs = [], []
    for i in range(n_bins):
        m = (confs > bins[i]) & (confs <= bins[i + 1]) if i > 0 else (confs >= bins[i]) & (confs <= bins[i + 1])
        if np.any(m):
            bc, ba = float(confs[m].mean()), float(accs[m].mean())
            ece += (m.sum() / len(y_true)) * abs(ba - bc)
            bin_confs.append(bc); bin_accs.append(ba)
    return round(ece, 4), round(brier, 4), bin_confs, bin_accs


# aa function train_and_eval_model niche mujab nu kam ane calculation kare che
def train_and_eval_model(mm, all_labels, tr_idx, val_idx, eval_loaders_dict, epochs=18, device=torch.device("cuda")):
    norm = transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    tr_loader = DataLoader(MemmapDataset(mm, tr_idx, all_labels, norm), batch_size=16, shuffle=True, num_workers=0, pin_memory=True)
    val_loader = DataLoader(MemmapDataset(mm, val_idx, all_labels, norm), batch_size=16, shuffle=False, num_workers=0, pin_memory=True)

    model = ResNet50Bottleneck16(16).to(device)
    opt = torch.optim.AdamW([
        {"params": model.backbone.parameters(), "lr": 1.5e-4, "weight_decay": 1e-4},
        {"params": model.bottleneck.parameters(), "lr": 1e-3, "weight_decay": 1e-4},
        {"params": model.head.parameters(), "lr": 1e-3, "weight_decay": 1e-4},
    ])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    ce_loss = nn.CrossEntropyLoss(label_smoothing=0.05)
    scaler = torch.amp.GradScaler("cuda")

    best_vq, best_st = -1.0, None
    for ep in range(1, epochs + 1):
        model.train()
        for xb, yb in tr_loader:
            xb, yb = xb.to(device, non_blocking=True), yb.to(device, non_blocking=True)
            if torch.rand(1).item() < 0.5:
                xb = torch.flip(xb, [3])
            if torch.rand(1).item() < 0.5:
                xb = torch.flip(xb, [2])
            opt.zero_grad()
            with torch.amp.autocast("cuda"):
                lg = model(xb)
                loss = 0.55 * ce_loss(lg, yb) + 0.45 * diff_qwk_loss(lg, yb, device)
            scaler.scale(loss).backward()
            scaler.step(opt); scaler.update()
        sched.step()
        model.eval()
        vp, vy = [], []
        with torch.no_grad():
            for xb, yb in val_loader:
                with torch.amp.autocast("cuda"):
                    vp.append(model(xb.to(device)).argmax(dim=1).cpu().numpy())
                vy.append(yb.numpy())
        vq = cohen_kappa_score(np.concatenate(vy), np.concatenate(vp), weights="quadratic")
        print(f"  Epoch {ep:02d}/{epochs} | Val QWK={vq:.4f}", flush=True)
        if vq > best_vq:
            best_vq = vq
            best_st = {k: v.cpu().clone() for k, v in model.state_dict().items()}

    model.load_state_dict({k: v.to(device) for k, v in best_st.items()})
    model.eval()

    out = {}
    for name, (idxs, use_tta) in eval_loaders_dict.items():
        ld = DataLoader(MemmapDataset(mm, idxs, all_labels, norm), batch_size=16, shuffle=False, num_workers=0, pin_memory=True)
        zs, ys, pbs = [], [], []
        with torch.no_grad():
            for xb, yb in ld:
                xb = xb.to(device)
                views = [xb, torch.flip(xb, [3]), torch.flip(xb, [2]), torch.flip(xb, [2, 3])] if use_tta else [xb]
                za, pa = 0.0, 0.0
                for v in views:
                    with torch.amp.autocast("cuda"):
                        lg, z = model(v, return_bot=True)
                        pb = torch.softmax(lg.float(), dim=1)
                    za = za + z.float() / len(views)
                    pa = pa + pb / len(views)
                zs.append(za.cpu().numpy()); ys.append(yb.numpy()); pbs.append(pa.cpu().numpy())
        out[name] = (np.vstack(zs), np.concatenate(ys), np.vstack(pbs))
    return out


# aa function main niche mujab nu kam ane calculation kare che
def main():
    t0 = time.perf_counter()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Running Clinical Calibration + External Validation on {device}...", flush=True)

    paths, ys, srcs, pids, is_test = [], [], [], [], []
    for sp_flag, sp in [(0, "train"), (1, "test")]:
        for cdir in sorted((DATA_ROOT / sp).iterdir()):
            if cdir.is_dir():
                c = int(cdir.name)
                for f in sorted(cdir.iterdir()):
                    if f.is_file():
                        paths.append(f); ys.append(c); srcs.append(classify_source(f.name))
                        pids.append(extract_patient_id(f.name)); is_test.append(sp_flag)

    N = len(paths)
    ys = np.array(ys, dtype=np.int64)
    srcs = np.array(srcs)
    pids = np.array(pids)
    is_test = np.array(is_test)

    expected_bytes = N * 512 * 512 * 3
    if MEMMAP_PATH.exists() and MEMMAP_PATH.stat().st_size == expected_bytes:
        print(f"[1/3] Reusing existing memmap ({N} images)...", flush=True)
        mm = np.memmap(MEMMAP_PATH, dtype=np.uint8, mode="r", shape=(N, 512, 512, 3))
    else:
        print(f"[1/3] Caching {N} preprocessed 512x512 Ben Graham+RGB images to memmap...", flush=True)
        mm = np.memmap(MEMMAP_PATH, dtype=np.uint8, mode="w+", shape=(N, 512, 512, 3))
        for i, p in enumerate(paths):
            bgr = cv2.imread(str(p), cv2.IMREAD_COLOR)
            mm[i] = preprocess_fundus_512(bgr) if bgr is not None else 0
            if (i + 1) % 1000 == 0 or (i + 1) == N:
                print(f"  Cached {i+1}/{N} ({time.perf_counter()-t0:.1f}s)", flush=True)
        mm.flush()

    print("[2/3] Training 512x512 ResNet-50 (12 epochs) for Per-Class & Calibration metrics...", flush=True)
    tr_all_idx = np.where(is_test == 0)[0]
    te_idx = np.where(is_test == 1)[0]
    sss = StratifiedShuffleSplit(n_splits=1, test_size=0.1, random_state=42)
    t_sub, v_sub = next(sss.split(tr_all_idx, ys[tr_all_idx]))
    res_full = train_and_eval_model(
        mm, ys, tr_all_idx[t_sub], tr_all_idx[v_sub],
        {"train": (tr_all_idx, False), "test": (te_idx, True)},
        epochs=12, device=device,
    )
    B_tr, y_tr_f, _ = res_full["train"]
    B_te, y_te_f, pb_te_c = res_full["test"]
    pr_te_c = pb_te_c.argmax(axis=1)

    Zq_tr, Zq_te = extract_qfe_n6_l1_amp_none_probs(B_tr, B_te)
    clf_q = SVC(kernel="rbf", C=2.0, gamma="scale", probability=True, random_state=42).fit(Zq_tr, y_tr_f)
    pb_te_q = clf_q.predict_proba(Zq_te)
    pr_te_q = pb_te_q.argmax(axis=1)

    ece_c, brier_c, bc_c, ba_c = calibration_metrics(y_te_f, pb_te_c)
    ece_q, brier_q, bc_q, ba_q = calibration_metrics(y_te_f, pb_te_q)
    per_cls_c = per_class_metrics(y_te_f, pr_te_c)
    per_cls_q = per_class_metrics(y_te_f, pr_te_q)

    fig, ax = plt.subplots(figsize=(6.2, 4.8))
    ax.plot([0, 1], [0, 1], "k--", label="Perfect Calibration")
    ax.plot(bc_c, ba_c, "o-", color="#2874a6", linewidth=2, label=f"Fine-Tuned ResNet-50 (ECE={ece_c}, Brier={brier_c})")
    ax.plot(bc_q, ba_q, "s-", color="#0b5345", linewidth=2, label=f"Hybrid QFE N6_L1_amp_none (ECE={ece_q}, Brier={brier_q})")
    ax.set_xlabel("Mean Predicted Confidence", fontsize=10); ax.set_ylabel("Empirical Accuracy", fontsize=10)
    ax.set_title("5-Class ICDR Reliability Diagram (520-Image Test Set)", fontsize=11, fontweight="bold")
    ax.legend(fontsize=8.5, loc="upper left"); ax.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(OUT_FIG_DIR / "fig_calibration_reliability.png", dpi=300, bbox_inches="tight")
    plt.close(fig)

    print("[3/3] Single-Source EyePACS_LR -> Zero-Shot External Validation (APTOS & DDR)...", flush=True)
    eye_idx = np.where(srcs == "EyePACS_LR")[0]
    aptos_idx = np.where(srcs == "APTOS_GF_Hex")[0]
    ddr_idx = np.where(srcs == "DDR_ID_007")[0]
    sgkf = StratifiedGroupKFold(n_splits=5)
    tr_e_sub, va_e_sub = next(sgkf.split(eye_idx, ys[eye_idx], groups=pids[eye_idx]))
    res_ext = train_and_eval_model(
        mm, ys, eye_idx[tr_e_sub], eye_idx[va_e_sub],
        {"eye_tr": (eye_idx[tr_e_sub], False), "eye_val": (eye_idx[va_e_sub], True), "aptos": (aptos_idx, True), "ddr": (ddr_idx, True)},
        epochs=10, device=device,
    )
    Be_tr, ye_tr, _ = res_ext["eye_tr"]
    ext_summary = {}
    for cname in ["eye_val", "aptos", "ddr"]:
        Be_ev, ye_ev, pbe_c = res_ext[cname]
        pre_c = pbe_c.argmax(axis=1)
        Zeq_tr, Zeq_ev = extract_qfe_n6_l1_amp_none_probs(Be_tr, Be_ev)
        clf_eq = SVC(kernel="rbf", C=2.0, gamma="scale", probability=True, random_state=42).fit(Zeq_tr, ye_tr)
        pbe_q = clf_eq.predict_proba(Zeq_ev)
        pre_q = pbe_q.argmax(axis=1)
        ext_summary[cname] = {
            "n": int(len(ye_ev)),
            "classical_qwk": round(float(cohen_kappa_score(ye_ev, pre_c, weights="quadratic")), 4),
            "classical_acc": round(accuracy_score(ye_ev, pre_c) * 100.0, 2),
            "classical_auc": round(float(roc_auc_score((ye_ev >= 2).astype(int), pbe_c[:, 2:].sum(axis=1))), 4),
            "qfe_qwk": round(float(cohen_kappa_score(ye_ev, pre_q, weights="quadratic")), 4),
            "qfe_acc": round(accuracy_score(ye_ev, pre_q) * 100.0, 2),
            "qfe_auc": round(float(roc_auc_score((ye_ev >= 2).astype(int), pbe_q[:, 2:].sum(axis=1))), 4),
        }

    del mm
    if MEMMAP_PATH.exists():
        MEMMAP_PATH.unlink()

    final = {
        "elapsed_s": round(time.perf_counter() - t0, 1),
        "classical_512_qwk": round(float(cohen_kappa_score(y_te_f, pr_te_c, weights="quadratic")), 4),
        "classical_512_acc": round(accuracy_score(y_te_f, pr_te_c) * 100.0, 2),
        "qfe_512_qwk": round(float(cohen_kappa_score(y_te_f, pr_te_q, weights="quadratic")), 4),
        "qfe_512_acc": round(accuracy_score(y_te_f, pr_te_q) * 100.0, 2),
        "calibration": {"classical_ece": ece_c, "classical_brier": brier_c, "qfe_ece": ece_q, "qfe_brier": brier_q},
        "per_class_classical": per_cls_c,
        "per_class_qfe": per_cls_q,
        "external_validation": ext_summary,
    }
    OUT_JSON.write_text(json.dumps(final, indent=2), encoding="utf-8")
    print("Completed Part 2:", json.dumps(final, indent=2), flush=True)


if __name__ == "__main__":
    main()
