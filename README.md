<div align="center">

# A Systematic Quantum Machine Learning Benchmark for Low-Resolution Global-Appearance and Retinal Grading

**Bhavyakumar Sanghavi¹, Nalini N², and J Anuradha³**  
*Vellore Institute of Technology, Vellore, India*

[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-green.svg)](requirements.md)
[![Configurations: 432](https://img.shields.io/badge/QFE%20Configurations-432-purple.svg)](#methodology)
[![Live Interactive Dashboard](https://img.shields.io/badge/Live%20Dashboard-GitHub%20Pages-orange.svg)](./docs/index.html)

[Methodology](#methodology) · [Key Results](#key-results) · [Figures](#figures) · [Interactive Dashboard](#live-interactive-dashboard) · [Quick Start](start.md) · [Dataset (Kaggle)](https://www.kaggle.com/datasets/bhavyakumarsanghavi/qml-retinal-benchmark-432-dataset)

</div>

---

## Overview

Herein we provide code and results from 432-configuration Quantum Feature Engineering (QFE) experiments, with related figures, to evaluate model performance on graded diabetic retinopathy (DR) images, as published in our paper in **Scientific Reports**.

### Four Core Findings

1. **Product-state circuits are enough:** Unentangled circuits (`0` CNOTs) outperform, or perform as well as, entangled circuits when extracting global features from down-sampled images.
2. **Entanglement adds noise sensitivity:** Using IBM’s `FakeManilaV2` simulator with `4,096` shots, the Minimalist unentangled model achieved an F1-score of `96.17 ± 0.23%` while the entangled Hybrid `#6` achieved `91.28 ± 0.51%`.
3. **Classical twins match or beat quantum extractors:** For classification of diabetic retinopathy on a 5 class scale using the clean `n = 442` subset (`16-d` ResNet-50 bottleneck features), `N8_L5_amplitude_ring_probs` achieved a quadratic weighted kappa (QWK) score of `0.8438` while `16-d SVC-RBF` achieved `0.8292` (McNemar `p = 0.7266`), and `MLP (64-32)` achieved `0.8518`.
4. **Provenance auditing is essential:** Screening for duplicate images using perceptual hashing detected `78` near duplicate images across subsets. Sources could also be identified with an accuracy of `82.88%`.

---

## Methodology

- **432-Configuration QFE Grid:** `216` fixed-weight quantum reservoir circuits with `4` different data encodings, `3` qubit sizes `N ∈ {4, 6, 8}`, depths `L ∈ {1, 3, 5}`, `3` different entangler layers and `2` types of measurements (`pz, probs`) with classification done using `SVC-RBF` and `LogReg`.
- **Low-Resolution Signal-Preservation Benchmark (Signal-Preservation Check):** Downsampled `32×32` pixel image down to `8×8` using average pooling to yield `2N` features.
- **5-Class ICDR Clinical Grading (5-Class ICDR Grading):** Normalized `512×512` images using the Ben Graham preprocessing pipeline, evaluated on a `16-d` bottleneck layer of ResNet-50 using 4-view test-time-augmentation. Tested on a clean test set of size `n = 442` and full sensitivity test set of size `n = 520`, with comparisons to classical classifiers on the same bottleneck features.
- **Single-Source & External Control:** Performed 5-fold `StratifiedGroupKFold` cross validation on the `EyePACS_LR` dataset (`n = 3,457`, `2,829` patients) and external validation on `DDR_ID_007` (`n = 310`) and `APTOS_GF_Hex` (`n = 813`) datasets.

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

The interactive HTML representation of the best quantum models (`docs/index.html`) has been included in the `docs/` folder, and can be used to set up **GitHub Pages**:

1. Upload this repository to GitHub.
2. In the repository settings, go to **Pages**, and under **Build and deployment** select **Deploy from a branch**.
3. Select the **`main`** branch and the **`/docs`** folder, then click **Save**.
4. Access the webpage using the URL `https://<your-username>.github.io/qml-retinal-benchmark-432/`.

---

## Repository Structure

- [`scripts/`](scripts/): Python scripts containing code for quantum circuits (`qcircuits.py`), grid configuration (`config.py`), provenance audit, 432 configuration sweep, and the classical twins.
- [`results/`](results/): Output files verifying results in CSV and JSON formats (`table7b_all_432_results.csv`, `task1_2_clean442_twins.json`, `q1_clinical_and_external.json`, `q1_revision_results.json`).
- [`figures/`](figures/): Figure files 1 through 4.
- [`docs/`](docs/): File containing HTML code to display the interactive dashboard.
- [`start.md`](start.md) & [`requirements.md`](requirements.md): Getting started guide and dependencies.

## Manuscript & Supplementary Material

- **Main Manuscript:** Manuscript_Scientific_Reports_Final_Ready.docx (Manuscript written in the style of *Scientific Reports* containing a 187 word abstract, 4 figures, 4 tables and 40 references. Results include correct interpretation of g_CQ = 2.07 and model selection based on cross validation results.)
- **Supplementary Information:** Supplementary_Information_Complete.docx (Includes Tables S1-S6 and Figures S1-S22.)
