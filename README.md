<div align="center">

# A Systematic Quantum Machine Learning Benchmark for Low-Resolution Global-Appearance and Retinal Grading

**Bhavyakumar Sanghavi¹, Nalini N², and J Anuradha³**  
*Vellore Institute of Technology, Vellore, India*

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-green.svg)](requirements.md)
[![Configurations: 432](https://img.shields.io/badge/QFE%20Configurations-432-purple.svg)](#methodology)
[![Live Interactive Dashboard](https://img.shields.io/badge/Live%20Dashboard-GitHub%20Pages-orange.svg)](./docs/index.html)

[Methodology](#methodology) · [Key Results](#key-results) · [Figures](#figures) · [Interactive Dashboard](#live-interactive-dashboard) · [Quick Start](start.md) · [Dataset (Kaggle)](https://www.kaggle.com/datasets/bhavyakumarsanghavi/qml-retinal-benchmark-432-dataset)

</div>

---

## Overview

This repository provides the complete reproducible code, audit logs, 432-configuration Quantum Feature Engineering (QFE) results, and publication figures for our **Scientific Reports** benchmark on diabetic retinopathy (DR) grading.

### Four Core Findings
1. **Product-state circuits are enough:** Unentangled circuits (`0` CNOTs) match or outperform entangled topologies on low-resolution global-appearance signal preservation.
2. **Entanglement adds noise sensitivity:** Under calibrated IBM `FakeManilaV2` simulation (`4,096` shots), unentangled Minimalist retains `96.17 ± 0.23%` Macro-F1 vs. `91.28 ± 0.51%` for entangled Hybrid `#6`.
3. **Classical twins match or beat quantum extractors:** On `n = 442` leak-free 5-class ICDR grading (`16-d` ResNet-50 bottleneck), `N8_L5_amplitude_ring_probs` (`QWK = 0.8438`) is statistically indistinguishable from `16-d SVC-RBF` (`QWK = 0.8292`, McNemar `p = 0.7266`) and `MLP (64-32)` (`QWK = 0.8518`).
4. **Provenance auditing is essential:** Perceptual-hash screening uncovered `78` cross-split near-duplicates and strong multi-source confounding (`82.88%` source-prediction accuracy).

---

## Methodology

- **432-Configuration QFE Grid:** `216` fixed-weight quantum reservoir circuits (`4` encodings × `3` qubit widths `N ∈ {4, 6, 8}` × `3` depths `L ∈ {1, 3, 5}` × `3` entanglers × `2` readouts `pz, probs`) × `2` classical heads (`SVC-RBF`, `LogReg`).
- **Low-Resolution Signal-Preservation Benchmark (Signal-Preservation Check):** `32×32 → 8×8` central patch average-pooled to `2N` features.
- **5-Class ICDR Clinical Grading (5-Class ICDR Grading):** `512×512` Ben Graham-normalized ResNet-50 `16-d` bottleneck with 4-view TTA evaluated on both the leak-free `n = 442` clean test set and `n = 520` full sensitivity set, alongside matched `16-d` classical twins.
- **Single-Source & External Control:** `EyePACS_LR` (`n = 3,457`, `2,829` patients) 5-fold `StratifiedGroupKFold` CV and zero-shot external validation on `DDR_ID_007` (`n = 310`) and `APTOS_GF_Hex` (`n = 813`).

---

## Key Results

### 5-Class ICDR Clinical Grading: 16-d Bottleneck Classical Twins vs. Top QFE (`n = 442` Clean Test)

| Model (`16-d` Bottleneck Input) | Clean QWK (`95%` CI) | Clean Acc | Full-520 QWK / Acc | McNemar `p` vs. 16-d SVC |
| :--- | :--- | ---: | :--- | ---: |
| **Classical Twin: 16-d Bottleneck (`SVC-RBF`)** | `0.8292 [0.7870, 0.8693]` | 70.81% | `0.8220 / 71.92%` | Ref |
| **Classical Twin: `PCA-8` (`SVC-RBF`)** | `0.8264 [0.7813, 0.8652]` | 69.91% | — | `0.2188` |
| **Classical Twin: `RFF-64` (`SVC-RBF`)** | `0.8320 [0.7890, 0.8726]` | 71.04% | — | `1.0000` |
| **Classical Twin: `ELM-64` (`LogReg`)** | `0.8419 [0.8028, 0.8776]` | 70.14% | — | `0.6476` |
| **Classical Twin: `MLP (64-32)`** | **`0.8518 [0.8123, 0.8857]`** | 70.59% | — | `1.0000` |
| **Pure #1: `N8_L3_amplitude_full_pz` (`LogReg`)** | `0.7245 [0.6591, 0.7848]` | 64.25% | `0.7196 / 65.00%` | `0.0008` |
| **Overall Top-1: `N8_L5_amplitude_ring_probs` (`SVC-RBF`)** | `0.8438 [0.8025, 0.8806]` | 71.27% | `0.8411 / 71.73%` | `0.7266` |

---

## Figures

<div align="center">

| Provenance & Single-Source SGKF (Fig. 1) | 16-d Classical Twins vs. QFE (Fig. 2) |
| :---: | :---: |
| ![Fig 1](figures/fig_audit_source_and_gkf.png) | ![Fig 2](figures/fig_16d_twins_clean_vs_qfe.png) |

| 5-Class ICDR Calibration Reliability (Fig. 3) | Full-520 NISQ Noise Curves (Fig. 4) |
| :---: | :---: |
| ![Fig 3](figures/fig_calibration_reliability.png) | ![Fig 4](figures/fig_noise_full520.png) |

</div>

---

## Live Interactive Dashboard

The interactive HTML explorer for the top quantum models (`docs/index.html`) is included in `docs/` for one-click **GitHub Pages** hosting:
1. Push this repository to GitHub.
2. Open **Settings → Pages → Build and deployment → Deploy from a branch**.
3. Select branch **`main`** and folder **`/docs`**, then click **Save**.
4. Your live dashboard will be available at `https://<your-username>.github.io/qml-retinal-benchmark-432/`.

---

## Repository Structure

- [`scripts/`](scripts/): Python scripts for quantum circuits (`qcircuits.py`), grid configuration (`config.py`), provenance audit, 432-config sweep, and classical twins.
- [`results/`](results/): Verified CSV and JSON outputs (`table7b_all_432_results.csv`, `task1_2_clean442_twins.json`, `q1_clinical_and_external.json`, `q1_revision_results.json`).
- [`figures/`](figures/): Publication figures (`Fig. 1`–`Fig. 4`).
- [`docs/`](docs/): Interactive HTML dashboard for GitHub Pages.
- [`start.md`](start.md) & [`requirements.md`](requirements.md): Quick-start guide and dependencies.

## Manuscript & Supplementary Material
- **Main Manuscript:** Manuscript_Scientific_Reports_Final_Ready.docx (*Scientific Reports* IRDM format, 187-word abstract, 4 figures + 4 tables, 40 sequential references, validation-fold model selection, corrected g_CQ = 2.07 interpretation).
- **Supplementary Information:** Supplementary_Information_Complete.docx (Tables S1–S6 and Figs. S1–S22).
