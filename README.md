# Explainable Multi-Class Skin Lesion Classification with CNNs and Vision Transformers

Research codebase for **Cross-Dataset Generalization, Calibration, Robustness, and Skin-Tone Sensitivity Analysis** in 7-class skin lesion classification using CNNs (**ResNet-50**, **EfficientNet-B0**) and Vision Transformers (**Swin-Tiny** and variants).

## Overview

This repository contains the end-to-end experimental pipeline for:
- **Data Auditing & Leakage-Free Splitting**: Exact and near-duplicate lesion auditing on HAM10000 (`splits/clean_metadata.csv`) with lesion-grouped train/validation/test splits (`8,009` / `1,002` / `1,002` images, ~80% / 10% / 10%).
- **Model Training & Comparison**: ResNet-50, EfficientNet-B0, Swin-Tiny, class-balanced Swin, and CE-corrected Swin variants across 7 diagnostic classes (`akiec`, `bcc`, `bkl`, `df`, `mel`, `nv`, `vasc`).
- **Cross-Dataset Generalization**: External evaluation on **BCN20000** (`splits/bcn_external_eval_7class.csv`) with lesion-cluster bootstrap analysis.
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
│   ├── FINAL_RESULTS/        # Final thesis tables and chapter summaries
│   ├── calibration/          # Calibration curves and metrics
│   ├── failure_analysis/     # Misclassification analysis
│   ├── xai/                  # Grad-CAM vs. Swin Attention Rollout comparisons
│   └── ...                   # Swin variant, BCN external, and robustness reports
└── .gitignore                # Excludes .venv, datasets, model weights, and large binary artifacts
```

> **Note:** Datasets (`data_external/`, `data_skin_tone/`), trained model checkpoints (`models/`), virtual environments (`.venv/`, `.venv-1/`), and large binary heatmaps/archives (`*.rar`, `*.npz`, `*.npy`) are excluded from version control via `.gitignore`.

## Pipeline Workflow (`scripts/`)

| Stage | Scripts | Description |
| --- | --- | --- |
| **1. Data Audit & Splits** | `01`–`09` | Dataset inventory, duplicate/near-duplicate leakage audit, image quality & metadata audit, clean lesion-grouped splits, and dataloader verification |
| **2. Baseline Training & Eval** | `10`–`17` | Train and evaluate ResNet-50, EfficientNet-B0, and Swin-Tiny on HAM10000 internal test set |
| **3. External Generalization** | `18`–`21`, `30`–`33` | Audit, prepare, and evaluate on BCN20000; paired lesion-cluster comparisons |
| **4. XAI, Calibration & Robustness** | `22`–`29` | Grad-CAM, Swin Attention Rollout, failure analysis, calibration, robustness, and thesis result synthesis |
| **5. DDI Skin-Tone Analysis** | `30_ddi`–`34_integrate` | DDI metadata audit, 7-class & common-5 mapping, Fitzpatrick I–II / III–IV / V–VI subgroup evaluation, and bootstrap statistics |
| **6. Swin Variants & Faithfulness** | `34_train`–`44` | Class-balanced & CE-corrected Swin training, cluster bootstrap, calibration, robustness, explainability, and faithfulness |

## Requirements

- Python 3.10+
- PyTorch & `torchvision`
- `timm`
- `numpy`, `pandas`, `scikit-learn`, `Pillow`, `matplotlib`

## Usage

Update dataset and output paths in the configuration block at the top of each script if running outside `D:\SkinLesionResearch`, then run scripts in order:

```bash
python scripts/01_dataset_inventory.py
python scripts/08_create_clean_metadata_and_split.py
python scripts/15_train_swin_t.py
python scripts/16_evaluate_swin_t_test.py
```
