# aa script data leak ane source check mate che, pHash thi check thase
from __future__ import annotations

import json
import re
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.fft import dct
from scipy.optimize import minimize
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import (
    accuracy_score,
    cohen_kappa_score,
    confusion_matrix,
    f1_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedGroupKFold, StratifiedShuffleSplit
from sklearn.preprocessing import StandardScaler, label_binarize

try:
    import imagehash
    from PIL import Image
    HAS_IMAGEHASH = True
except ImportError:
    HAS_IMAGEHASH = False

ROOT = Path(r"f:\quantum_overall_Research\final_final\quantumfeature1")
DATA_ROOT = ROOT / "split_dataset_subsampled"
NPZ_PATH = DATA_ROOT / "cached_patch_data.npz"
OUT_DIR = ROOT / "reproducibility_audit"
OUT_DIR.mkdir(parents=True, exist_ok=True)
OUT_FIG = ROOT / "paper_figures_q1"
OUT_FIG.mkdir(parents=True, exist_ok=True)
OUT_JSON = OUT_DIR / "audit_tasks1_to_5_results.json"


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


# aa function crop_fov_border niche mujab nu kam ane calculation kare che
def crop_fov_border(img_gray: np.ndarray, thresh: int = 10) -> np.ndarray:
    mask = img_gray > thresh
    if not np.any(mask):
        return img_gray
    ys, xs = np.where(mask)
    return img_gray[ys.min() : ys.max() + 1, xs.min() : xs.max() + 1]


# aa function compute_phash_dhash_64 niche mujab nu kam ane calculation kare che
def compute_phash_dhash_64(img_path: Path) -> tuple[int, int]:
    if HAS_IMAGEHASH:
        im = Image.open(img_path).convert("L")
        arr = crop_fov_border(np.asarray(im))
        im_c = Image.fromarray(arr)
        ph = int(str(imagehash.phash(im_c, hash_size=8)), 16)
        dh = int(str(imagehash.dhash(im_c, hash_size=8)), 16)
        return ph, dh

    img = cv2.imread(str(img_path), cv2.IMREAD_GRAYSCALE)
    if img is None:
        return 0, 0
    cropped = crop_fov_border(img)
    small_p = cv2.resize(cropped, (32, 32), interpolation=cv2.INTER_AREA).astype(np.float64)
    d = dct(dct(small_p, axis=0, norm="ortho"), axis=1, norm="ortho")[:8, :8]
    med = np.median(d.flatten()[1:])
    bits_p = (d.flatten() > med).astype(np.uint64)
    ph = int(sum(int(b) << idx for idx, b in enumerate(bits_p)))

    small_d = cv2.resize(cropped, (9, 8), interpolation=cv2.INTER_AREA).astype(np.float64)
    diff = (small_d[:, 1:] > small_d[:, :-1]).flatten().astype(np.uint64)
    dh = int(sum(int(b) << idx for idx, b in enumerate(diff)))
    return ph, dh


# aa function hamming_dist_64 niche mujab nu kam ane calculation kare che
def hamming_dist_64(a: int, b: int) -> int:
    return (a ^ b).bit_count()


# aa function bootstrap_qwk_ci niche mujab nu kam ane calculation kare che
def bootstrap_qwk_ci(y_true: np.ndarray, y_pred: np.ndarray, n_boot: int = 1000, seed: int = 42) -> tuple[float, float, float]:
    rng = np.random.default_rng(seed)
    n = len(y_true)
    base = float(cohen_kappa_score(y_true, y_pred, weights="quadratic"))
    scores = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        scores.append(cohen_kappa_score(y_true[idx], y_pred[idx], weights="quadratic"))
    lo, hi = np.percentile(scores, [2.5, 97.5])
    return round(base, 4), round(float(lo), 4), round(float(hi), 4)


# aa function referable_metrics niche mujab nu kam ane calculation kare che
def referable_metrics(y_true: np.ndarray, y_pred: np.ndarray, cont_score: np.ndarray | None = None):
    rt = (y_true >= 2).astype(int)
    rp = (y_pred >= 2).astype(int)
    tp = int(np.sum((rt == 1) & (rp == 1)))
    fn = int(np.sum((rt == 1) & (rp == 0)))
    tn = int(np.sum((rt == 0) & (rp == 0)))
    fp = int(np.sum((rt == 0) & (rp == 1)))
    sens = round(tp / max(tp + fn, 1) * 100.0, 2)
    spec = round(tn / max(tn + fp, 1) * 100.0, 2)
    auc = round(float(roc_auc_score(rt, cont_score)), 4) if cont_score is not None else None
    return sens, spec, auc


# aa function purge_cross_split_leaks niche mujab nu kam ane calculation kare che
def purge_cross_split_leaks(df_tr: pd.DataFrame, df_te: pd.DataFrame, max_hamming: int = 5):
    tr_hashes = df_tr["phash"].values
    te_hashes = df_te["phash"].values
    leaked_indices_5, leaked_indices_8 = [], []
    removed_per_class_5 = {c: 0 for c in range(5)}
    for i, th in enumerate(te_hashes):
        min_h = min(hamming_dist_64(int(th), int(rh)) for rh in tr_hashes)
        if min_h <= 8:
            leaked_indices_8.append(i)
        if min_h <= max_hamming:
            leaked_indices_5.append(i)
            removed_per_class_5[int(df_te.iloc[i]["label"])] += 1
    df_te_clean = df_te.drop(df_te.index[leaked_indices_5]).reset_index(drop=True)
    return df_te_clean, len(leaked_indices_5), len(leaked_indices_8), removed_per_class_5


# aa function fit_ordinal_nelder_mead niche mujab nu kam ane calculation kare che
def fit_ordinal_nelder_mead(X_tr, y_tr, X_val, y_val):
    scaler = StandardScaler()
    X_tr_s = scaler.fit_transform(X_tr)
    X_val_s = scaler.transform(X_val)
    reg = Ridge(alpha=1.0, random_state=42).fit(X_tr_s, y_tr.astype(np.float64))
    s_val = reg.predict(X_val_s)

    # aa function loss niche mujab nu kam ane calculation kare che
    def loss(taus):
        return -cohen_kappa_score(y_val, np.digitize(s_val, np.sort(taus)), weights="quadratic")

    res = minimize(loss, np.array([0.5, 1.5, 2.5, 3.5]), method="Nelder-Mead", options={"maxiter": 400})
    taus = np.sort(res.x)
    return scaler, reg, taus


# aa function main niche mujab nu kam ane calculation kare che
def main():
    results = {}

    print("[Task 1] Auditing dataset provenance...", flush=True)
    recs = []
    for sp in ["train", "test"]:
        for cdir in sorted((DATA_ROOT / sp).iterdir()):
            if cdir.is_dir():
                c = int(cdir.name)
                for f in sorted(cdir.iterdir()):
                    if f.is_file():
                        recs.append((sp, f.name, c, classify_source(f.name), extract_patient_id(f.name), f))
    df_all = pd.DataFrame(recs, columns=["split", "fname", "label", "source", "pid", "path"])
    df_tr = df_all[df_all["split"] == "train"].reset_index(drop=True)
    df_te = df_all[df_all["split"] == "test"].reset_index(drop=True)

    results["task1_provenance"] = {
        "total_images": int(len(df_all)),
        "train_images": int(len(df_tr)),
        "test_images": int(len(df_te)),
        "source_totals": df_all["source"].value_counts().to_dict(),
        "train_class_x_source": pd.crosstab(df_tr["label"], df_tr["source"]).to_dict(),
        "test_class_x_source": pd.crosstab(df_te["label"], df_te["source"]).to_dict(),
    }

    print("[Task 2] Computing 64-bit pHash & dHash across all 5,210 images...", flush=True)
    phashes, dhashes = [], []
    periph_feats = []
    for p in df_all["path"]:
        ph, dh = compute_phash_dhash_64(p)
        phashes.append(ph)
        dhashes.append(dh)
        im = cv2.imread(str(p), cv2.IMREAD_GRAYSCALE)
        im32 = cv2.resize(im, (32, 32), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0
        corners = np.concatenate([
            im32[:6, :6].ravel(), im32[:6, -6:].ravel(),
            im32[-6:, :6].ravel(), im32[-6:, -6:].ravel(),
        ])
        periph_feats.append(corners)

    df_all["phash"] = phashes
    df_all["dhash"] = dhashes
    X_periph = np.array(periph_feats, dtype=np.float32)

    df_tr = df_all[df_all["split"] == "train"].reset_index(drop=True)
    df_te = df_all[df_all["split"] == "test"].reset_index(drop=True)
    df_te_clean, n_leak_5, n_leak_8, rem_per_cls = purge_cross_split_leaks(df_tr, df_te, max_hamming=5)
    pid_overlap = len(set(df_tr["pid"]) & set(df_te["pid"]))

    results["task2_phash_audit"] = {
        "method": "imagehash" if HAS_IMAGEHASH else "DCT_64bit_pHash_and_dHash",
        "hamming_le_5_leaks": n_leak_5,
        "hamming_le_8_leaks": n_leak_8,
        "removed_per_class_le_5": rem_per_cls,
        "clean_test_remaining": int(len(df_te_clean)),
        "patient_id_overlap": pid_overlap,
    }
    print("  Task 2:", json.dumps(results["task2_phash_audit"]), flush=True)

    print("[Task 3] Running Source-Prediction Control (peripheral corners + 8x8 patch)...", flush=True)
    tr_mask = (df_all["split"] == "train").values
    te_mask = (df_all["split"] == "test").values
    sources = sorted(df_all["source"].unique())
    src_to_id = {s: i for i, s in enumerate(sources)}
    y_src = df_all["source"].map(src_to_id).values

    clf_src = LogisticRegression(C=1.0, max_iter=1000, random_state=42)
    clf_src.fit(X_periph[tr_mask], y_src[tr_mask])
    src_preds = clf_src.predict(X_periph[te_mask])
    src_probs = clf_src.predict_proba(X_periph[te_mask])
    src_acc = round(accuracy_score(y_src[te_mask], src_preds) * 100.0, 2)
    src_auc = round(float(roc_auc_score(label_binarize(y_src[te_mask], classes=range(len(sources))), src_probs, multi_class="ovr", average="macro")), 4)
    src_cm = confusion_matrix(y_src[te_mask], src_preds).tolist()

    results["task3_source_control"] = {
        "sources": sources,
        "peripheral_linear_probe_acc_pct": src_acc,
        "peripheral_linear_probe_macro_auc": src_auc,
        "confusion_matrix": src_cm,
        "confounded": bool(src_auc > 0.70),
    }
    print(f"  Task 3: Source Acc={src_acc}%, Macro-AUC={src_auc} (Severe confound={src_auc > 0.70})", flush=True)

    print("[Task 4] Running StratifiedGroupKFold on single-source EyePACS_LR...", flush=True)
    d = np.load(NPZ_PATH)
    P_all = np.concatenate([d["P_train"], d["P_test"]], axis=0)
    dr_all = np.concatenate([d["dr_train"], d["dr_test"]], axis=0)

    eye_mask = (df_all["source"] == "EyePACS_LR").values
    P_eye = P_all[eye_mask].reshape(-1, 64)
    y_eye = dr_all[eye_mask]
    g_eye = df_all.loc[eye_mask, "pid"].values

    sgkf = StratifiedGroupKFold(n_splits=5)
    oof_preds = np.zeros_like(y_eye)
    oof_scores = np.zeros_like(y_eye, dtype=np.float64)
    for tr_i, te_i in sgkf.split(P_eye, y_eye, groups=g_eye):
        sss = StratifiedShuffleSplit(n_splits=1, test_size=0.2, random_state=42)
        sub_i, val_i = next(sss.split(P_eye[tr_i], y_eye[tr_i]))
        sc, reg, taus = fit_ordinal_nelder_mead(P_eye[tr_i][sub_i], y_eye[tr_i][sub_i], P_eye[tr_i][val_i], y_eye[tr_i][val_i])
        s_te = reg.predict(sc.transform(P_eye[te_i]))
        oof_scores[te_i] = s_te
        oof_preds[te_i] = np.digitize(s_te, taus)

    qwk_in, qwk_lo, qwk_hi = bootstrap_qwk_ci(y_eye, oof_preds)
    acc_in = round(accuracy_score(y_eye, oof_preds) * 100.0, 2)
    f1_in = round(f1_score(y_eye, oof_preds, average="macro") * 100.0, 2)
    sens_in, spec_in, auc_in = referable_metrics(y_eye, oof_preds, oof_scores)
    cm_in = confusion_matrix(y_eye, oof_preds).tolist()

    results["task4_eyepacs_sgkf5"] = {
        "n_images": int(len(y_eye)),
        "n_unique_patients": int(len(np.unique(g_eye))),
        "qwk": qwk_in,
        "qwk_95_ci": [qwk_lo, qwk_hi],
        "accuracy_pct": acc_in,
        "macro_f1_pct": f1_in,
        "referable_dr_sens_pct": sens_in,
        "referable_dr_spec_pct": spec_in,
        "referable_dr_auc": auc_in,
        "confusion_matrix_5x5": cm_in,
    }
    print("  Task 4:", json.dumps(results["task4_eyepacs_sgkf5"]), flush=True)

    print("[Task 5] Running Zero-Shot Cross-Domain External Validation...", flush=True)
    sss_eye = StratifiedShuffleSplit(n_splits=1, test_size=0.2, random_state=42)
    e_tr, e_val = next(sss_eye.split(P_eye, y_eye))
    sc_ext, reg_ext, taus_ext = fit_ordinal_nelder_mead(P_eye[e_tr], y_eye[e_tr], P_eye[e_val], y_eye[e_val])

    ext_results = []
    for ext_name in ["APTOS_GF_Hex", "DDR_ID_007"]:
        m_ext = (df_all["source"] == ext_name).values
        P_ext = P_all[m_ext].reshape(-1, 64)
        y_ext = dr_all[m_ext]
        s_ext = reg_ext.predict(sc_ext.transform(P_ext))
        p_ext = np.digitize(s_ext, taus_ext)
        q_ext, q_lo, q_hi = bootstrap_qwk_ci(y_ext, p_ext)
        se_ext, sp_ext, auc_ext = referable_metrics(y_ext, p_ext, s_ext)
        ext_results.append({
            "dataset": ext_name,
            "n_images": int(len(y_ext)),
            "qwk": q_ext,
            "qwk_95_ci": [q_lo, q_hi],
            "macro_f1_pct": round(f1_score(y_ext, p_ext, average="macro") * 100.0, 2),
            "referable_dr_sens_pct": se_ext,
            "referable_dr_spec_pct": sp_ext,
            "referable_dr_auc": auc_ext,
            "delta_qwk_gap": round(qwk_in - q_ext, 4),
        })
    results["task5_zero_shot_external"] = ext_results
    print("  Task 5:", json.dumps(ext_results), flush=True)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.0, 4.6))
    cm1 = np.array(src_cm)
    ax1.imshow(cm1, cmap="Oranges")
    for r in range(len(sources)):
        for c in range(len(sources)):
            ax1.text(c, r, str(cm1[r, c]), ha="center", va="center",
                     color="white" if cm1[r, c] > cm1.max() * 0.5 else "black", fontsize=9, fontweight="bold")
    short_src = ["APTOS_GF", "DDR_007", "EyePACS", "Other"]
    ax1.set_xticks(range(len(sources)))
    ax1.set_yticks(range(len(sources)))
    ax1.set_xticklabels(short_src, fontsize=8.5, rotation=20)
    ax1.set_yticklabels(short_src, fontsize=8.5)
    ax1.set_xlabel("Predicted Source Dataset", fontsize=10)
    ax1.set_ylabel("True Source Dataset", fontsize=10)
    ax1.set_title(f"Source-Prediction Control (AUC = {src_auc:.4f})", fontsize=11, fontweight="bold")

    cm2 = np.array(cm_in)
    ax2.imshow(cm2, cmap="Blues")
    for r in range(5):
        for c in range(5):
            ax2.text(c, r, str(cm2[r, c]), ha="center", va="center",
                     color="white" if cm2[r, c] > cm2.max() * 0.5 else "black", fontsize=9, fontweight="bold")
    ax2.set_xticks(range(5))
    ax2.set_yticks(range(5))
    ax2.set_xlabel("Predicted ICDR Grade", fontsize=10)
    ax2.set_ylabel("True ICDR Grade", fontsize=10)
    ax2.set_title(f"Single-Source EyePACS SGKF-5 (QWK = {qwk_in:.4f})", fontsize=11, fontweight="bold")
    plt.tight_layout()
    plt.savefig(OUT_FIG / "fig_audit_source_and_gkf.png", dpi=300, bbox_inches="tight")
    plt.close(fig)

    OUT_JSON.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"DONE! Saved audit JSON to {OUT_JSON}", flush=True)


if __name__ == "__main__":
    main()
