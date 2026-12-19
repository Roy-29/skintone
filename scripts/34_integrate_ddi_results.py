from pathlib import Path
import pandas as pd
import numpy as np

# ============================================================
# CONFIG
# ============================================================

ROOT = Path(r"D:\SkinLesionResearch")

FINAL_DIR = (
    ROOT
    / "reports"
    / "FINAL_RESULTS"
)

DDI_DIR = (
    ROOT
    / "reports"
    / "DDI"
)

OUTPUT_DIR = (
    FINAL_DIR
    / "THESIS_FINAL"
)

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True
)

# ============================================================
# INPUT FILES
# ============================================================

MODEL_RESULTS = (
    FINAL_DIR
    / "master_model_results.csv"
)

GENERALIZATION = (
    FINAL_DIR
    / "master_generalization.csv"
)

XAI_RESULTS = (
    FINAL_DIR
    / "master_xai.csv"
)

CALIBRATION = (
    FINAL_DIR
    / "master_calibration.csv"
)

ROBUSTNESS = (
    FINAL_DIR
    / "master_robustness.csv"
)

FAILURE = (
    FINAL_DIR
    / "master_failure_analysis.csv"
)

BOOTSTRAP = (
    FINAL_DIR
    / "master_paired_bootstrap.csv"
)

MCNEMAR = (
    FINAL_DIR
    / "master_mcnemar.csv"
)

DDI_OVERALL = (
    DDI_DIR
    / "ddi_overall_metrics.csv"
)

DDI_SKIN_TONE = (
    DDI_DIR
    / "ddi_skin_tone_metrics.csv"
)

DDI_CI = (
    DDI_DIR
    / "ddi_common5_skin_tone_bootstrap_ci.csv"
)

DDI_PAIRWISE = (
    DDI_DIR
    / "ddi_common5_pairwise_skin_tone_bootstrap.csv"
)

DDI_RECALL = (
    DDI_DIR
    / "ddi_common5_per_class_recall_by_tone.csv"
)

DDI_STANDARDIZED = (
    DDI_DIR
    / "ddi_common5_class_composition_standardized_recall.csv"
)

DDI_STANDARDIZED_GAPS = (
    DDI_DIR
    / "ddi_common5_standardized_recall_gaps.csv"
)

DDI_CLASS_DISTRIBUTION = (
    DDI_DIR
    / "ddi_common5_class_distribution_by_tone.csv"
)

# ============================================================
# HELPER
# ============================================================

def load_csv(path):

    if not path.exists():

        print(
            f"WARNING: Missing file: {path}"
        )

        return None

    return pd.read_csv(path)


# ============================================================
# LOAD EXISTING RESULTS
# ============================================================

model_results = load_csv(
    MODEL_RESULTS
)

generalization = load_csv(
    GENERALIZATION
)

xai_results = load_csv(
    XAI_RESULTS
)

calibration = load_csv(
    CALIBRATION
)

robustness = load_csv(
    ROBUSTNESS
)

failure = load_csv(
    FAILURE
)

bootstrap = load_csv(
    BOOTSTRAP
)

mcnemar = load_csv(
    MCNEMAR
)

# ============================================================
# LOAD DDI
# ============================================================

ddi_overall = load_csv(
    DDI_OVERALL
)

ddi_skin_tone = load_csv(
    DDI_SKIN_TONE
)

ddi_ci = load_csv(
    DDI_CI
)

ddi_pairwise = load_csv(
    DDI_PAIRWISE
)

ddi_recall = load_csv(
    DDI_RECALL
)

ddi_standardized = load_csv(
    DDI_STANDARDIZED
)

ddi_standardized_gaps = load_csv(
    DDI_STANDARDIZED_GAPS
)

ddi_class_distribution = load_csv(
    DDI_CLASS_DISTRIBUTION
)

print("=" * 80)
print("FINAL THESIS RESULT INTEGRATION")
print("=" * 80)

# ============================================================
# 1. COPY CORE RESULTS
# ============================================================

core_files = {
    "Table_1_Internal_Model_Performance.csv":
        MODEL_RESULTS,

    "Table_3_Statistical_Model_Comparison.csv":
        FINAL_DIR / "THESIS_TABLES" /
        "Table_3_Statistical_Model_Comparison.csv",

    "Table_4_CrossDataset_Generalization.csv":
        FINAL_DIR / "THESIS_TABLES" /
        "Table_4_CrossDataset_Generalization.csv",

    "Table_6_XAI_Quantitative_Results.csv":
        FINAL_DIR / "THESIS_TABLES" /
        "Table_6_XAI_Quantitative_Results.csv",

    "Table_7_Calibration.csv":
        FINAL_DIR / "THESIS_TABLES" /
        "Table_7_Calibration.csv",

    "Table_8_Robustness.csv":
        FINAL_DIR / "THESIS_TABLES" /
        "Table_8_Robustness.csv",

    "Table_9_Failure_Analysis.csv":
        FINAL_DIR / "THESIS_TABLES" /
        "Table_9_Failure_Analysis.csv",
}

for output_name, source_path in core_files.items():

    if source_path.exists():

        df = pd.read_csv(
            source_path
        )

        df.to_csv(
            OUTPUT_DIR / output_name,
            index=False
        )

# ============================================================
# 2. DDI TABLE 10
# ============================================================

if ddi_skin_tone is not None:

    table10 = ddi_skin_tone.copy()

    table10 = table10[
        [
            "model",
            "skin_tone_group",
            "n",
            "accuracy",
            "balanced_accuracy",
            "macro_f1",
            "macro_precision",
            "macro_recall",
        ]
    ]

    table10.to_csv(
        OUTPUT_DIR
        / "Table_10_DDI_SkinTone_Subgroup_Performance.csv",
        index=False
    )

# ============================================================
# 3. DDI TABLE 11 — BOOTSTRAP CI
# ============================================================

if ddi_ci is not None:

    table11 = ddi_ci.copy()

    table11 = table11[
        [
            "model",
            "skin_tone_group",
            "n",
            "accuracy",
            "accuracy_ci_lower",
            "accuracy_ci_upper",
            "macro_f1",
            "macro_f1_ci_lower",
            "macro_f1_ci_upper",
            "macro_recall",
            "macro_recall_ci_lower",
            "macro_recall_ci_upper",
        ]
    ]

    table11.to_csv(
        OUTPUT_DIR
        / "Table_11_DDI_Bootstrap_Confidence_Intervals.csv",
        index=False
    )

# ============================================================
# 4. DDI TABLE 12 — PAIRWISE DIFFERENCES
# ============================================================

if ddi_pairwise is not None:

    table12 = ddi_pairwise.copy()

    table12.to_csv(
        OUTPUT_DIR
        / "Table_12_DDI_Pairwise_SkinTone_Differences.csv",
        index=False
    )

# ============================================================
# 5. DDI TABLE 13 — STANDARDIZED RECALL
# ============================================================

if ddi_standardized is not None:

    table13 = ddi_standardized.copy()

    table13.to_csv(
        OUTPUT_DIR
        / "Table_13_DDI_ClassComposition_Standardized_Recall.csv",
        index=False
    )

# ============================================================
# 6. DDI TABLE 14 — CLASS DISTRIBUTION
# ============================================================

if ddi_class_distribution is not None:

    table14 = ddi_class_distribution.copy()

    table14.to_csv(
        OUTPUT_DIR
        / "Table_14_DDI_Common5_Class_Distribution.csv",
        index=False
    )

# ============================================================
# 7. DDI TABLE 15 — STANDARDIZED GAPS
# ============================================================

if ddi_standardized_gaps is not None:

    table15 = ddi_standardized_gaps.copy()

    table15.to_csv(
        OUTPUT_DIR
        / "Table_15_DDI_Standardized_SkinTone_Gaps.csv",
        index=False
    )

# ============================================================
# 8. PER-CLASS RECALL
# ============================================================

if ddi_recall is not None:

    ddi_recall.to_csv(
        OUTPUT_DIR
        / "DDI_PerClass_Recall_By_SkinTone.csv",
        index=False
    )

# ============================================================
# 9. CREATE THESIS-READY DDI SUMMARY
# ============================================================

summary_text = r"""
DDI SKIN-TONE ANALYSIS — THESIS SUMMARY
========================================

Dataset and scope
-----------------
The Dermatology Diagnostics Initiative (DDI) dataset was used as a
secondary clinical-image dataset for skin-tone sensitivity analysis.
The analysis was not treated as a direct replacement for the primary
dermoscopic HAM10000/ISIC and BCN20000 evaluation.

The DDI audit contained 656 images and 656 metadata records, with no
missing image matches and no duplicate DDI filenames or DDI IDs.

Skin-tone groups
----------------
The DDI metadata provided three Fitzpatrick skin-tone groups:

- Fitzpatrick I-II
- Fitzpatrick III-IV
- Fitzpatrick V-VI

Strict seven-class mapping
--------------------------
Disease labels were mapped only where a reasonably direct correspondence
with the seven HAM10000 classes could be established.

The resulting mapped subset contained 328 images.

Mapped class distribution:

akiec = 4
bcc   = 49
bkl   = 75
df    = 22
mel   = 21
nv    = 143
vasc  = 14

Because of the sparse support of akiec and vasc, the main skin-tone
subgroup comparison was additionally conducted using five more usable
classes:

bkl, df, mel, nv, vasc

Common-five analysis
--------------------
The common-five subset contained 825 prediction rows, corresponding to
275 images per model.

Per-model skin-tone sample sizes:

Fitzpatrick I-II   = 95
Fitzpatrick III-IV = 112
Fitzpatrick V-VI   = 68

Macro-F1 by skin tone:

ResNet-50
I-II   = 0.1353
III-IV = 0.1506
V-VI   = 0.1106

EfficientNet-B0
I-II   = 0.1537
III-IV = 0.1486
V-VI   = 0.1387

Swin-Tiny
I-II   = 0.1638
III-IV = 0.1863
V-VI   = 0.1387

Macro-F1 max-min gaps:

ResNet-50       = 0.0399
EfficientNet-B0 = 0.0151
Swin-Tiny       = 0.0476

Class-composition-standardized recall gaps:

ResNet-50       = 0.0520
EfficientNet-B0 = 0.0246
Swin-Tiny       = 0.0186

Interpretation
--------------
Performance differed across Fitzpatrick skin-tone groups, but the
differences were not consistent across models.

The skin-tone groups also differed in disease-class composition and
sample size. Therefore, subgroup performance differences should not be
interpreted as direct causal evidence of skin-tone bias.

The DDI experiment is best described as a secondary skin-tone sensitivity
or subgroup performance analysis under clinical-image domain shift.

Recommended thesis language
---------------------------
"Performance varied across Fitzpatrick skin-tone groups on the DDI
clinical-image subset. However, subgroup differences were not consistent
across models and should be interpreted cautiously because disease-class
composition and sample sizes differed across skin-tone groups.
Class-composition-standardized recall showed relatively small subgroup
gaps across the three models."

Do not use the following claims:
---------------------------------
- "The models are fair across skin tones."
- "There is no skin-tone bias."
- "The models are unbiased."
- "Skin tone does not affect performance."

Recommended terminology:
-------------------------
- skin-tone sensitivity
- subgroup performance variation
- performance heterogeneity
- clinical-image domain shift
- exploratory subgroup analysis
"""

(
    OUTPUT_DIR
    / "DDI_THESIS_SUMMARY.txt"
).write_text(
    summary_text.strip(),
    encoding="utf-8"
)

# ============================================================
# 10. TITLE + KEYWORDS
# ============================================================

title_text = r"""
FINAL THESIS TITLE
==================

Explainable Multi-Class Skin Lesion Classification with CNNs and
Vision Transformers: Cross-Dataset Generalization, Calibration,
Robustness, and Skin-Tone Sensitivity Analysis


KEYWORDS
========

Skin lesion classification;
HAM10000;
BCN20000;
DDI;
Convolutional Neural Networks;
Vision Transformers;
Swin Transformer;
Explainable AI;
Grad-CAM++;
Attention Rollout;
Cross-dataset generalization;
Calibration;
Robustness;
Skin-tone sensitivity;
Fitzpatrick skin tone;
Clinical image domain shift
"""

(
    OUTPUT_DIR
    / "TITLE_AND_KEYWORDS.txt"
).write_text(
    title_text.strip(),
    encoding="utf-8"
)

# ============================================================
# 11. CHAPTER 4 DDI RESULTS TEXT
# ============================================================

chapter4 = r"""
4.X Skin-Tone Sensitivity Analysis on DDI

The Dermatology Diagnostics Initiative (DDI) dataset was incorporated as
a secondary clinical-image dataset to investigate model performance
variation across Fitzpatrick skin-tone groups. The DDI audit contained
656 image records with complete image matching. A strict disease-level
mapping to the seven HAM10000 categories retained 328 images. Because
the retained subset was highly imbalanced, with particularly sparse
support for akiec and vasc, a secondary common-class analysis was
performed on bkl, df, mel, nv, and vasc.

For the common-five analysis, the number of images per model was 275,
with 95 images from Fitzpatrick I-II, 112 from Fitzpatrick III-IV, and
68 from Fitzpatrick V-VI.

ResNet-50 produced Macro-F1 values of 0.1353, 0.1506, and 0.1106 for
Fitzpatrick I-II, III-IV, and V-VI, respectively. EfficientNet-B0
produced corresponding Macro-F1 values of 0.1537, 0.1486, and 0.1387,
while Swin-Tiny produced 0.1638, 0.1863, and 0.1387.

The corresponding maximum subgroup Macro-F1 gaps were 0.0399 for
ResNet-50, 0.0151 for EfficientNet-B0, and 0.0476 for Swin-Tiny.

Bootstrap confidence intervals and pairwise subgroup comparisons were
also calculated. The observed differences were not consistent across
models, and several confidence intervals included zero. In addition,
the disease-class composition differed between skin-tone groups,
limiting direct interpretation of raw subgroup metrics.

To reduce the influence of these composition differences, a
class-composition-standardized recall analysis was conducted. The
resulting maximum standardized-recall gaps were 0.0520 for ResNet-50,
0.0246 for EfficientNet-B0, and 0.0186 for Swin-Tiny.

These findings indicate measurable subgroup performance variation in the
DDI clinical-image setting, but they do not provide causal evidence
that skin tone itself accounts for the observed differences.
"""

(
    OUTPUT_DIR
    / "CHAPTER_4_DDI_RESULTS.txt"
).write_text(
    chapter4.strip(),
    encoding="utf-8"
)

# ============================================================
# 12. CHAPTER 5 DISCUSSION TEXT
# ============================================================

chapter5 = r"""
5.X Discussion of Skin-Tone Sensitivity

The DDI analysis extends the cross-dataset evaluation by examining
performance across Fitzpatrick skin-tone groups in a clinical-image
domain. Unlike the HAM10000/BCN20000 comparison, the DDI images are
not directly equivalent to the primary dermoscopic evaluation protocol;
therefore, the DDI results were interpreted as a secondary subgroup
analysis under domain shift.

All three models exhibited relatively low absolute performance on the
DDI mapped subset. Within the common-five analysis, Macro-F1 varied
across skin-tone groups, but the pattern differed between architectures.
This lack of a uniform direction suggests that subgroup performance
variation cannot be attributed to a single model-independent trend from
the current evidence.

A major consideration is class composition. Fitzpatrick groups differed
in the relative number of bkl, df, mel, nv, and vasc cases. The nv class
was the largest component, and the models showed substantially higher
recall for nv than for several other classes. Therefore, raw subgroup
accuracy and Macro-F1 are influenced by both skin-tone composition and
disease-class composition.

The standardized-recall analysis reduced this confounding influence.
Maximum subgroup gaps ranged from 0.0186 for Swin-Tiny to 0.0520 for
ResNet-50. These values suggest that the subgroup differences were
smaller after accounting for the pooled common-five class distribution.

The DDI findings therefore support reporting skin-tone sensitivity as an
observed evaluation dimension rather than making a categorical fairness
claim. Future work should use larger and more balanced skin-tone and
disease-stratified datasets, preferably with matched clinical conditions
and predefined subgroup evaluation protocols.
"""

(
    OUTPUT_DIR
    / "CHAPTER_5_DDI_DISCUSSION.txt"
).write_text(
    chapter5.strip(),
    encoding="utf-8"
)

# ============================================================
# 13. UPDATED ABSTRACT
# ============================================================

abstract = r"""
ABSTRACT

Skin lesion classification systems can achieve strong performance on
their development distribution while showing reduced generalization
under dataset shift. This study investigates multi-class skin lesion
classification using three architectures representing convolutional
and transformer-based approaches: ResNet-50, EfficientNet-B0, and
Swin-Tiny. The models were trained and evaluated on a cleaned and
leakage-controlled HAM10000/ISIC-derived dataset and externally
evaluated on BCN20000. Model behavior was further examined through
explainability, probability calibration, corruption robustness, and
failure analysis.

The internal evaluation showed that Swin-Tiny achieved the highest
overall accuracy and Macro-F1 among the three models, while the
cross-dataset evaluation on BCN20000 demonstrated a substantial
performance decline for all architectures. The analysis also revealed
class-dependent generalization gaps, calibration degradation, and
high-confidence external errors. Grad-CAM++ and attention rollout were
used to quantify the spatial alignment of model explanations with lesion
masks.

A secondary analysis using the Dermatology Diagnostics Initiative (DDI)
examined subgroup performance across Fitzpatrick skin-tone groups in a
clinical-image domain. Strict disease-level mapping retained 328 images,
while a common-five-class analysis was used for more stable subgroup
comparison. Performance varied across skin-tone groups, but differences
were not consistent across models. Class-composition-standardized recall
showed comparatively small subgroup gaps, indicating that disease
composition and dataset shift are important considerations when
interpreting skin-tone subgroup results.

Overall, the study demonstrates the importance of evaluating skin lesion
models beyond in-distribution accuracy, including external
generalization, explainability, calibration, robustness, failure modes,
and subgroup sensitivity.
"""

(
    OUTPUT_DIR
    / "UPDATED_ABSTRACT.txt"
).write_text(
    abstract.strip(),
    encoding="utf-8"
)

# ============================================================
# 14. FINAL CHECKLIST
# ============================================================

checklist = r"""
FINAL THESIS CHECKLIST
======================

[OK] HAM10000 leakage-controlled split
[OK] ResNet-50 evaluation
[OK] EfficientNet-B0 evaluation
[OK] Swin-Tiny evaluation
[OK] BCN20000 external evaluation
[OK] Cross-dataset generalization analysis
[OK] Paired bootstrap comparison
[OK] McNemar comparison
[OK] Grad-CAM++ analysis
[OK] Swin attention rollout analysis
[OK] Calibration analysis
[OK] Robustness analysis
[OK] Failure analysis
[OK] High-confidence error analysis
[OK] DDI dataset audit
[OK] DDI strict disease mapping
[OK] DDI skin-tone subgroup analysis
[OK] DDI bootstrap confidence intervals
[OK] DDI pairwise subgroup analysis
[OK] DDI class-composition standardization

Remaining work:
1. Integrate the generated thesis text into the final document.
2. Add Tables 10-15 to the Results/Appendix section as appropriate.
3. Add DDI figures.
4. Update Chapter 4, Chapter 5, Abstract, title and keywords.
5. Perform final formatting and reference checking.
"""

(
    OUTPUT_DIR
    / "FINAL_THESIS_CHECKLIST.txt"
).write_text(
    checklist.strip(),
    encoding="utf-8"
)

# ============================================================
# FINAL
# ============================================================

print(
    "\n" + "=" * 80
)

print(
    "FINAL THESIS INTEGRATION COMPLETE"
)

print(
    "=" * 80
)

print(
    "\nOutput directory:"
)

print(
    OUTPUT_DIR
)

print(
    "\nGenerated:"
)

for path in sorted(
    OUTPUT_DIR.iterdir()
):

    if path.is_file():

        print(
            " -",
            path.name
        )

print(
    "\nNext step: integrate these files into the thesis."
)