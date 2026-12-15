# Quick Start Guide

## 1. 5-Class ICDR Grading Scale
- 0: No DR
- 1: Mild NPDR
- 2: Moderate NPDR
- 3: Severe NPDR
- 4: Proliferative DR (PDR)

## 2. Setup
Install Python 3.10 to 3.12 and the packages listed in requirements.md.

## 3. Run Order
1. python scripts/run_full_audit_tasks1_to_5.py
2. python scripts/finetune_resnet50_512_qfe_432.py
3. python scripts/run_table7b_all_432.py
4. python scripts/run_tasks1_2_clean442_twins.py
5. python scripts/run_q1_clinical_and_external.py
6. python scripts/run_q1_revision_experiments.py

## 4. Dataset
Download the 5,210-image 5-Class ICDR dataset from Kaggle:
https://www.kaggle.com/datasets/bhavyakumarsanghavi/qml-retinal-benchmark-432-dataset
