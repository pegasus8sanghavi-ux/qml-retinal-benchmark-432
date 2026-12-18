# 512x512 par ResNet-50 train karine 16-d bottleneck kadhva mate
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
from sklearn.metrics import accuracy_score, cohen_kappa_score, f1_score, roc_auc_score
from sklearn.model_selection import StratifiedShuffleSplit
from sklearn.svm import SVC
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from torchvision.models import ResNet50_Weights, resnet50

ROOT = Path(r"f:\quantum_overall_Research\final_final\quantumfeature1")
DATA_ROOT = ROOT / "split_dataset_subsampled"
OUT_CSV = ROOT / "icdr_5class_finetuned_512_qfe_432_results.csv"
OUT_JSON = ROOT / "reproducibility_audit" / "finetuned_512_qfe_432_summary.json"

sys.path.insert(0, str(ROOT / "quantum_features"))
from evaluation.config import GRID
from evaluation import qcircuits

W_MAT = torch.tensor([[((i - j) ** 2) / 16.0 for j in range(5)] for i in range(5)], dtype=torch.float32)


# aa function diff_qwk_loss niche mujab nu kam ane calculation kare che
def diff_qwk_loss(logits: torch.Tensor, targets: torch.Tensor, device: torch.device) -> torch.Tensor:
    probs = torch.softmax(logits, dim=1)
    y_oh = torch.zeros_like(probs).scatter_(1, targets.unsqueeze(1), 1.0)
    O = probs.T @ y_oh
    hist_p = probs.sum(dim=0)
    hist_y = y_oh.sum(dim=0)
    E = torch.outer(hist_p, hist_y) / max(float(targets.size(0)), 1.0)
    W = W_MAT.to(device)
    return (W * O).sum() / ((W * E).sum() + 1e-8)


# aa function preprocess_fundus_512 niche mujab nu kam ane calculation kare che
def preprocess_fundus_512(bgr: np.ndarray) -> np.ndarray:
    rgb = cv2.cvtColor(cv2.resize(bgr, (512, 512), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)
    blur = cv2.GaussianBlur(rgb, (0, 0), sigmaX=16)
    ben = cv2.addWeighted(rgb, 4.0, blur, -4.0, 128)
    blended = cv2.addWeighted(rgb, 0.5, ben, 0.5, 0)
    return blended


# aa class Retinal512Dataset data ane model nu structure sambhale che
class Retinal512Dataset(Dataset):
    # aa function __init__ niche mujab nu kam ane calculation kare che
    def __init__(self, items, transform=None):
        self.items = items
        self.transform = transform

    # aa function __len__ niche mujab nu kam ane calculation kare che
    def __len__(self):
        return len(self.items)

    # aa function __getitem__ niche mujab nu kam ane calculation kare che
    def __getitem__(self, idx):
        path, label = self.items[idx]
        bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if bgr is None:
            rgb = np.zeros((512, 512, 3), dtype=np.uint8)
        else:
            rgb = preprocess_fundus_512(bgr)
        img_t = torch.from_numpy(rgb.transpose(2, 0, 1)).float() / 255.0
        if self.transform is not None:
            img_t = self.transform(img_t)
        return img_t, label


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
        feat = self.backbone(x)
        z = self.bottleneck(feat)
        logits = self.head(z)
        return (logits, z) if return_bot else logits


# aa function collect_items niche mujab nu kam ane calculation kare che
def collect_items(split: str):
    items = []
    for cdir in sorted((DATA_ROOT / split).iterdir()):
        if cdir.is_dir():
            c = int(cdir.name)
            for f in sorted(cdir.iterdir()):
                if f.is_file():
                    items.append((f, c))
    return items


# aa function eval_qwk_metrics niche mujab nu kam ane calculation kare che
def eval_qwk_metrics(y_true, y_pred, probs=None):
    qwk = round(float(cohen_kappa_score(y_true, y_pred, weights="quadratic")), 4)
    acc = round(accuracy_score(y_true, y_pred) * 100.0, 2)
    mf1 = round(f1_score(y_true, y_pred, average="macro") * 100.0, 2)
    rt = (y_true >= 2).astype(int)
    rp = (y_pred >= 2).astype(int)
    tp = int(np.sum((rt == 1) & (rp == 1)))
    fn = int(np.sum((rt == 1) & (rp == 0)))
    tn = int(np.sum((rt == 0) & (rp == 0)))
    fp = int(np.sum((rt == 0) & (rp == 1)))
    sens = round(tp / max(tp + fn, 1) * 100.0, 2)
    spec = round(tn / max(tn + fp, 1) * 100.0, 2)
    auc = round(float(roc_auc_score(rt, probs[:, 2:].sum(axis=1))), 4) if probs is not None else None
    return qwk, acc, mf1, sens, spec, auc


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


# aa function main niche mujab nu kam ane calculation kare che
def main():
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA PyTorch is required.")

    device = torch.device("cuda")
    print(f"Using GPU: {torch.cuda.get_device_name(0)} | 512x512 BenGraham+RGB + TTA", flush=True)
    t0 = time.perf_counter()

    train_all = collect_items("train")
    test_items = collect_items("test")
    labels_all = np.array([y for _, y in train_all])
    sss = StratifiedShuffleSplit(n_splits=1, test_size=0.1, random_state=42)
    tr_idx, val_idx = next(sss.split(np.zeros(len(train_all)), labels_all))
    tr_items = [train_all[i] for i in tr_idx]
    val_items = [train_all[i] for i in val_idx]

    norm = transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    tr_tf = transforms.Compose([
        transforms.RandomHorizontalFlip(),
        transforms.RandomVerticalFlip(),
        transforms.RandomRotation(20),
        transforms.ColorJitter(brightness=0.15, contrast=0.15),
        norm,
    ])
    ev_tf = norm

    tr_loader = DataLoader(Retinal512Dataset(tr_items, tr_tf), batch_size=16, shuffle=True, num_workers=4, pin_memory=True)
    tr_eval_loader = DataLoader(Retinal512Dataset(train_all, ev_tf), batch_size=16, shuffle=False, num_workers=4, pin_memory=True)
    val_loader = DataLoader(Retinal512Dataset(val_items, ev_tf), batch_size=16, shuffle=False, num_workers=4, pin_memory=True)
    te_loader = DataLoader(Retinal512Dataset(test_items, ev_tf), batch_size=16, shuffle=False, num_workers=4, pin_memory=True)

    model = ResNet50Bottleneck16(bot_dim=16).to(device)
    opt = torch.optim.AdamW([
        {"params": model.backbone.parameters(), "lr": 1.5e-4, "weight_decay": 1e-4},
        {"params": model.bottleneck.parameters(), "lr": 1e-3, "weight_decay": 1e-4},
        {"params": model.head.parameters(), "lr": 1e-3, "weight_decay": 1e-4},
    ])
    epochs = 25
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    ce_loss = nn.CrossEntropyLoss(label_smoothing=0.05)
    scaler = torch.amp.GradScaler("cuda")

    best_val_qwk = -1.0
    best_state = None
    for ep in range(1, epochs + 1):
        model.train()
        for xb, yb in tr_loader:
            xb, yb = xb.to(device, non_blocking=True), yb.to(device, non_blocking=True)
            opt.zero_grad()
            with torch.amp.autocast("cuda"):
                logits = model(xb)
                loss = 0.55 * ce_loss(logits, yb) + 0.45 * diff_qwk_loss(logits, yb, device)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
        sched.step()

        model.eval()
        vp, vy = [], []
        with torch.no_grad():
            for xb, yb in val_loader:
                with torch.amp.autocast("cuda"):
                    pr = model(xb.to(device)).argmax(dim=1).cpu().numpy()
                vp.append(pr); vy.append(yb.numpy())
        vq = cohen_kappa_score(np.concatenate(vy), np.concatenate(vp), weights="quadratic")
        va = accuracy_score(np.concatenate(vy), np.concatenate(vp)) * 100.0
        print(f"Epoch {ep:02d}/{epochs} | Val Acc={va:.2f}% | Val QWK={vq:.4f} ({time.perf_counter()-t0:.1f}s)", flush=True)
        if vq > best_val_qwk:
            best_val_qwk = vq
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

    model.load_state_dict({k: v.to(device) for k, v in best_state.items()})
    model.eval()

    # aa function extract_bot_tta niche mujab nu kam ane calculation kare che
    def extract_bot_tta(loader, use_tta=True):
        zs, ys, prs, pbs = [], [], [], []
        with torch.no_grad():
            for xb, yb in loader:
                xb = xb.to(device)
                views = [xb]
                if use_tta:
                    views.extend([torch.flip(xb, [3]), torch.flip(xb, [2]), torch.flip(xb, [2, 3])])
                z_acc, pb_acc = 0.0, 0.0
                for v in views:
                    with torch.amp.autocast("cuda"):
                        logits, z = model(v, return_bot=True)
                        pb = torch.softmax(logits.float(), dim=1)
                    z_acc = z_acc + z.float() / len(views)
                    pb_acc = pb_acc + pb / len(views)
                pb_np = pb_acc.cpu().numpy()
                zs.append(z_acc.cpu().numpy())
                ys.append(yb.numpy())
                prs.append(pb_np.argmax(axis=1))
                pbs.append(pb_np)
        return np.vstack(zs), np.concatenate(ys), np.concatenate(prs), np.vstack(pbs)

    B_tr_16, y_tr, _, _ = extract_bot_tta(tr_eval_loader, use_tta=False)
    B_te_16, y_te, pr_te, pb_te = extract_bot_tta(te_loader, use_tta=True)
    qwk_ft, acc_ft, mf1_ft, se_ft, sp_ft, auc_ft = eval_qwk_metrics(y_te, pr_te, pb_te)
    print(f"Fine-Tuned ResNet-50 @512x512 + TTA (16-d): QWK={qwk_ft}, Acc={acc_ft}%, F1={mf1_ft}%, RefAUC={auc_ft}", flush=True)

    X_by_N = {}
    for n in GRID["n_qubits"]:
        Ztr_p = B_tr_16[:, : 2 * n]
        Zte_p = B_te_16[:, : 2 * n]
        mn = Ztr_p.min(axis=0)
        sp_v = np.where(Ztr_p.max(axis=0) - mn < 1e-12, 1.0, Ztr_p.max(axis=0) - mn)
        X_by_N[n] = (
            -np.pi + 2.0 * np.pi * (Ztr_p - mn) / sp_v,
            -np.pi + 2.0 * np.pi * np.clip((Zte_p - mn) / sp_v, 0.0, 1.0),
            Ztr_p,
            Zte_p,
        )

    rows = []
    feat_cache = {}
    combos = list(itertools.product(GRID["n_qubits"], GRID["depth"], GRID["encoding"], GRID["entanglement"]))
    for n, L, enc, ent in combos:
        Xin_tr = X_by_N[n][2] if enc == "amplitude" else X_by_N[n][0]
        Xin_te = X_by_N[n][3] if enc == "amplitude" else X_by_N[n][1]
        pz_tr, pz_te, probs_tr, probs_te = extract_both_readouts(n, L, enc, ent, Xin_tr, Xin_te, seed=42)
        for ro, Ztr_q, Zte_q, fdim in [("pz", pz_tr, pz_te, n), ("probs", probs_tr, probs_te, 2 ** n)]:
            tag = f"N{n}_L{L}_{enc}_{ent}_{ro}"
            feat_cache[tag] = (Ztr_q, Zte_q)
            for head_name, clf in [
                ("svc_rbf", SVC(kernel="rbf", C=2.0, gamma="scale", random_state=42)),
                ("logreg", LogisticRegression(C=1.0, max_iter=3000, random_state=42)),
            ]:
                clf.fit(Ztr_q, y_tr)
                pr = clf.predict(Zte_q)
                pb = clf.predict_proba(Zte_q) if head_name == "logreg" else None
                qwk, acc, mf1, se, sp, auc = eval_qwk_metrics(y_te, pr, pb)
                rows.append([tag, head_name, n, L, enc, ent, ro, fdim, qwk, acc, mf1, se, sp, auc])

    df = pd.DataFrame(rows, columns=[
        "tag", "classifier", "n_qubits", "depth", "encoding", "entanglement", "readout", "feature_dim",
        "test_qwk", "test_accuracy_pct", "test_macro_f1_pct", "referable_dr_sens_pct", "referable_dr_spec_pct", "referable_dr_auc"
    ])
    top_hyb = df[df["classifier"] == "svc_rbf"].sort_values(["test_qwk", "test_macro_f1_pct"], ascending=[False, False]).head(9).copy()
    for i, r in top_hyb.iterrows():
        Ztr_q, Zte_q = feat_cache[r["tag"]]
        cp = SVC(kernel="rbf", C=2.0, gamma="scale", probability=True, random_state=42).fit(Ztr_q, y_tr)
        pb = cp.predict_proba(Zte_q)
        auc_v = round(float(roc_auc_score((y_te >= 2).astype(int), pb[:, 2:].sum(axis=1))), 4)
        df.loc[i, "referable_dr_auc"] = auc_v
        top_hyb.loc[i, "referable_dr_auc"] = auc_v

    top_pure = df[df["classifier"] == "logreg"].sort_values(["test_qwk", "test_macro_f1_pct"], ascending=[False, False]).head(9).copy()
    df.to_csv(OUT_CSV, index=False)
    OUT_JSON.write_text(json.dumps({
        "finetuned_classical": {"qwk": qwk_ft, "acc": acc_ft, "f1": mf1_ft, "sens": se_ft, "spec": sp_ft, "auc": auc_ft},
        "top9_hybrid": top_hyb.to_dict(orient="records"),
        "top9_pure": top_pure.to_dict(orient="records"),
    }, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
