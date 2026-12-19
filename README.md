# Code and Evaluation Pipeline for Cross-Dataset Skin Lesion Classification, Robustness, and Explainability

Research codebase for **Cross-Dataset Generalization, Calibration, Robustness, Explainability, and Skin-Tone Sensitivity Analysis** in 7-class skin lesion classification using CNNs (**ResNet-50**, **EfficientNet-B0**) and Vision Transformers (**Swin-Tiny** and variants).

## Overview

This repository provides the end-to-end experimental pipeline used in our manuscript:
- **Data Auditing & Leakage-Free Splitting**: Exact and near-duplicate lesion auditing on HAM10000 (`splits/clean_metadata.csv`) with lesion-grouped train/validation/test splits (`8,009` / `1,002` / `1,002` images, ~80% / 10% / 10%).
- **Model Training & Comparison**: ResNet-50, EfficientNet-B0, Swin-Tiny, class-balanced Swin, and CE-corrected Swin variants across 7 diagnostic classes (`akiec`, `bcc`, `bkl`, `df`, `mel`, `nv`, `vasc`).
- **Cross-Dataset Generalization**: External evaluation on **BCN20000** (`splits/bcn_external_eval_7class.csv`) with paired lesion-cluster bootstrap analysis.
- **Skin-Tone Sensitivity Analysis**: Secondary evaluation on the **DDI** (Dermatology Diagnostics Initiative, 656 clinical images across Fitzpatrick I–II, III–IV, and V–VI) under clinical-image domain shift.
- **Explainability & Faithfulness**: Grad-CAM / Grad-CAM++, LayerCAM, and Swin Attention Rollout evaluations, including insertion/deletion faithfulness metrics.
- **Calibration, Robustness & Failure Analysis**: Expected calibration error, bootstrap confidence intervals, perturbation robustness, and error analysis.

## Repository Structure

```text
SkinLesionResearch/
├── scripts/                  # Ordered pipeline scripts (01_dataset_inventory.py ... 44_finalize_swin_explanation_faithfulness.py)
├── splits/                   # Leakage-free train/validation/test CSVs and BCN20000 external evaluation split
├── reports/                  # Evaluation tables, statistical summaries, figures, and XAI results
│   ├── DDI/                  # DDI skin-tone subgroup metrics, bootstrap CIs, and confusion matrices
│   ├── FINAL_RESULTS/        # Final thesis/manuscript tables and summaries
│   ├── calibration/          # Calibration curves and metrics
│   ├── classbalanced_swin_evaluation/
│   ├── corrected_bcn_external/
│   ├── corrected_ce_swin_evaluation/
│   ├── corrected_ce_swin_recovery_evaluation/
│   ├── corrected_internal_test/
│   ├── failure_analysis/     # Misclassification analysis
│   ├── robustness/
│   ├── three_swin_faithfulness/
│   ├── three_swin_variants_calibration/
│   ├── three_swin_variants_explainability/
│   ├── three_swin_variants_lesion_cluster_bootstrap/
│   ├── three_swin_variants_robustness/
│   └── xai/                  # Grad-CAM vs. Swin Attention Rollout comparisons
├── .gitignore                # Excludes .venv, datasets, model weights, caches, secrets, and large binaries
├── .zenodo.json              # Zenodo release metadata
├── LICENSE                   # MIT License
├── README.md
└── requirements.txt          # Pinned Python dependencies
```

> **Note:** Raw datasets (`data_external/`, `data_skin_tone/`), trained model checkpoints (`models/`), virtual environments (`.venv/`, `.venv-1/`), caches, and large binary heatmaps/archives (`*.rar`, `*.npz`, `*.npy`) are excluded from version control via `.gitignore`.

## Verified Computing Environment

All experiments were executed and verified on the following environment:

| Component | Version / Specification |
| --- | --- |
| **Operating System** | Windows 11 |
| **Python** | 3.12.10 |
| **PyTorch** | 2.14.0+cu126 |
| **Torchvision** | 0.29.0+cu126 |
| **CUDA** | 12.6 |
| **GPU** | NVIDIA GeForce RTX 3050 Laptop GPU |

## Setup & Reproduction

1. **Clone the repository**
   ```bash
   git clone https://github.com/Roy-29/skintone.git
   cd skintone
   ```

2. **Create a virtual environment and install dependencies**
   ```bash
   python -m venv .venv
   .venv\Scripts\activate
   pip install --upgrade pip
   pip install -r requirements.txt
   ```
   *(If installing CUDA 12.6 builds of PyTorch/Torchvision on Windows, pass `--index-url https://download.pytorch.org/whl/cu126` when installing `torch` and `torchvision`.)*

3. **Prepare datasets**
   Obtain the public datasets (**HAM10000**, **BCN20000**, and **DDI**) from their respective official sources and update the dataset path constants at the top of the relevant scripts in `scripts/`.

4. **Run the pipeline**
   Execute the scripts in numerical order by stage:
   - **Data audit & splits (`01`–`09`)**:
     ```bash
     python scripts/01_dataset_inventory.py
     python scripts/08_create_clean_metadata_and_split.py
     ```
   - **Baseline training & internal evaluation (`10`–`17`)**:
     ```bash
     python scripts/10_train_resnet50.py
     python scripts/12_train_efficientnet_b0.py
     python scripts/15_train_swin_t.py
     python scripts/16_evaluate_swin_t_test.py
     ```
   - **External BCN20000, XAI, calibration & robustness (`18`–`33`)**:
     Run scripts `18` through `33` for BCN20000 evaluation, Grad-CAM, Attention Rollout, calibration, and robustness analyses.
   - **DDI skin-tone analysis (`30_ddi`–`34_integrate`)**:
     Run `30_ddi_audit.py` through `34_integrate_ddi_results.py`.
   - **Swin variants & faithfulness (`34_train`–`44`)**:
     Run `34_train_swin_classbalanced.py` through `44_finalize_swin_explanation_faithfulness.py`.

## License

This project is licensed under the **MIT License** — see [LICENSE](LICENSE) for details.
