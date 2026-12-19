from pathlib import Path
import warnings

warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd


# ============================================================
# CONFIG
# ============================================================

ROOT = Path(r"D:\SkinLesionResearch")

REPORT_DIR = ROOT / "reports"

FINAL_DIR = REPORT_DIR / "FINAL_RESULTS"
FINAL_DIR.mkdir(
    parents=True,
    exist_ok=True,
)

MODELS = [
    "ResNet-50",
    "EfficientNet-B0",
    "Swin-Tiny",
]

CLASSES = [
    "akiec",
    "bcc",
    "bkl",
    "df",
    "mel",
    "nv",
    "vasc",
]


# ============================================================
# HELPERS
# ============================================================

def read_csv_safe(path, name):

    if not path.exists():

        print(
            f"[WARNING] Missing {name}:"
            f"\n{path}"
        )

        return pd.DataFrame()

    try:

        df = pd.read_csv(path)

        print(
            f"[OK] {name}: "
            f"{len(df)} rows"
        )

        return df

    except Exception as e:

        print(
            f"[ERROR] Could not read {name}: "
            f"{e}"
        )

        return pd.DataFrame()


def standardize_model_names(df):

    if df.empty:
        return df

    model_map = {
        "resnet": "ResNet-50",
        "resnet-50": "ResNet-50",
        "ResNet-50": "ResNet-50",

        "efficientnet":
            "EfficientNet-B0",
        "efficientnetb0":
            "EfficientNet-B0",
        "efficientnet-b0":
            "EfficientNet-B0",
        "EfficientNet-B0":
            "EfficientNet-B0",

        "swin":
            "Swin-Tiny",
        "swin-t":
            "Swin-Tiny",
        "swin-tiny":
            "Swin-Tiny",
        "Swin-Tiny":
            "Swin-Tiny",
    }

    if "model" in df.columns:

        df["model"] = (
            df["model"]
            .astype(str)
            .str.strip()
            .map(
                lambda x:
                    model_map.get(
                        x.lower(),
                        model_map.get(
                            x,
                            x,
                        ),
                    )
            )
        )

    return df


def save(df, filename):

    path = FINAL_DIR / filename

    df.to_csv(
        path,
        index=False,
    )

    print(
        f"Saved: {path}"
    )

    return path


# ============================================================
# 1. MODEL PERFORMANCE
# ============================================================

def load_model_performance():

    path = (
        REPORT_DIR
        / "model_comparison_summary.csv"
    )

    df = read_csv_safe(
        path,
        "Model comparison",
    )

    if df.empty:
        return df

    df = standardize_model_names(
        df
    )

    wanted = [
        "model",
        "accuracy",
        "balanced_accuracy",
        "macro_f1",
        "macro_precision",
        "macro_recall",
    ]

    wanted = [
        c for c in wanted
        if c in df.columns
    ]

    return df[wanted].copy()


# ============================================================
# 2. STATISTICAL COMPARISON
# ============================================================

def load_bootstrap():

    path = (
        REPORT_DIR
        / "paired_bootstrap_macro_f1.csv"
    )

    return read_csv_safe(
        path,
        "Paired bootstrap",
    )


def load_mcnemar():

    path = (
        REPORT_DIR
        / "mcnemar_results.csv"
    )

    return read_csv_safe(
        path,
        "McNemar",
    )


# ============================================================
# 3. GENERALIZATION
# ============================================================

def load_generalization():

    path = (
        REPORT_DIR
        / "final_generalization_summary.csv"
    )

    df = read_csv_safe(
        path,
        "Generalization summary",
    )

    if df.empty:
        return df

    df = standardize_model_names(
        df
    )

    return df


def load_per_class_generalization():

    path = (
        REPORT_DIR
        / "final_per_class_generalization_gap.csv"
    )

    df = read_csv_safe(
        path,
        "Per-class generalization",
    )

    if df.empty:
        return df

    df = standardize_model_names(
        df
    )

    return df


# ============================================================
# 4. INTERNAL PER-CLASS PERFORMANCE
# ============================================================

def calculate_internal_per_class():

    files = {
        "ResNet-50":
            REPORT_DIR
            / "resnet50_test_predictions.csv",

        "EfficientNet-B0":
            REPORT_DIR
            / "efficientnet_b0_test_predictions.csv",

        "Swin-Tiny":
            REPORT_DIR
            / "swin_t_test_predictions.csv",
    }

    rows = []

    for model, path in files.items():

        df = read_csv_safe(
            path,
            f"{model} internal predictions",
        )

        if df.empty:
            continue

        # Handle naming differences
        if "true_class" in df.columns:
            true_col = "true_class"
        else:
            true_col = "true_label"

        if "predicted_class" in df.columns:
            pred_col = "predicted_class"
        else:
            pred_col = "predicted_label"

        for cls in CLASSES:

            subset = df[
                df[true_col] == cls
            ]

            support = len(subset)

            if support == 0:
                continue

            correct = (
                subset[pred_col]
                == cls
            ).sum()

            recall = (
                correct / support
            )

            # Precision for this class
            predicted_subset = df[
                df[pred_col] == cls
            ]

            predicted_count = (
                len(predicted_subset)
            )

            precision = (
                correct
                / predicted_count
                if predicted_count > 0
                else 0.0
            )

            if (
                precision + recall
                > 0
            ):

                f1 = (
                    2
                    * precision
                    * recall
                    / (
                        precision
                        + recall
                    )
                )

            else:

                f1 = 0.0

            rows.append(
                {
                    "model": model,
                    "class": cls,
                    "support": support,
                    "precision": precision,
                    "recall": recall,
                    "f1": f1,
                }
            )

    return pd.DataFrame(
        rows
    )


# ============================================================
# 5. XAI
# ============================================================

def load_xai():

    grad_path = (
        REPORT_DIR
        / "xai"
        / "gradcam_overall_metrics.csv"
    )

    swin_path = (
        REPORT_DIR
        / "xai"
        / "swin_attention_rollout_overall_metrics.csv"
    )

    grad = read_csv_safe(
        grad_path,
        "Grad-CAM overall",
    )

    swin = read_csv_safe(
        swin_path,
        "Swin attention rollout",
    )

    frames = []

    if not grad.empty:
        frames.append(grad)

    if not swin.empty:
        frames.append(swin)

    if not frames:
        return pd.DataFrame()

    df = pd.concat(
        frames,
        ignore_index=True,
    )

    df = standardize_model_names(
        df
    )

    return df


def load_xai_per_class():

    grad_path = (
        REPORT_DIR
        / "xai"
        / "gradcam_per_class_metrics.csv"
    )

    swin_path = (
        REPORT_DIR
        / "xai"
        / "swin_attention_rollout_per_class_metrics.csv"
    )

    frames = []

    grad = read_csv_safe(
        grad_path,
        "Grad-CAM per-class",
    )

    swin = read_csv_safe(
        swin_path,
        "Swin XAI per-class",
    )

    if not grad.empty:
        frames.append(grad)

    if not swin.empty:
        frames.append(swin)

    if not frames:
        return pd.DataFrame()

    df = pd.concat(
        frames,
        ignore_index=True,
    )

    df = standardize_model_names(
        df
    )

    return df


# ============================================================
# 6. FAILURE ANALYSIS
# ============================================================

def load_failure_summary():

    path = (
        REPORT_DIR
        / "final_failure_summary.csv"
    )

    df = read_csv_safe(
        path,
        "Failure summary",
    )

    return standardize_model_names(
        df
    )


def load_failure_pairs():

    path = (
        REPORT_DIR
        / "final_failure_confusion_pairs.csv"
    )

    df = read_csv_safe(
        path,
        "Failure confusion pairs",
    )

    return standardize_model_names(
        df
    )


def load_high_confidence_errors():

    path = (
        REPORT_DIR
        / "final_high_confidence_errors.csv"
    )

    df = read_csv_safe(
        path,
        "High confidence errors",
    )

    return standardize_model_names(
        df
    )


# ============================================================
# 7. CALIBRATION
# ============================================================

def load_calibration():

    path = (
        REPORT_DIR
        / "final_calibration_summary.csv"
    )

    df = read_csv_safe(
        path,
        "Calibration summary",
    )

    return standardize_model_names(
        df
    )


def load_calibration_class():

    path = (
        REPORT_DIR
        / "calibration_per_class.csv"
    )

    df = read_csv_safe(
        path,
        "Per-class calibration",
    )

    return standardize_model_names(
        df
    )


# ============================================================
# 8. ROBUSTNESS
# ============================================================

def load_robustness():

    path = (
        REPORT_DIR
        / "final_robustness_results.csv"
    )

    df = read_csv_safe(
        path,
        "Robustness results",
    )

    return standardize_model_names(
        df
    )


def load_robustness_by_corruption():

    path = (
        REPORT_DIR
        / "robustness_by_corruption.csv"
    )

    df = read_csv_safe(
        path,
        "Robustness by corruption",
    )

    return standardize_model_names(
        df
    )


def load_robustness_worst():

    path = (
        REPORT_DIR
        / "robustness_worst_cases.csv"
    )

    df = read_csv_safe(
        path,
        "Robustness worst cases",
    )

    return standardize_model_names(
        df
    )


# ============================================================
# 9. MASTER MODEL TABLE
# ============================================================

def build_master_model_table(
    performance,
    generalization,
    calibration,
    failure,
):

    if performance.empty:
        return pd.DataFrame()

    master = performance.copy()

    # --------------------------------------------------------
    # Generalization columns
    # --------------------------------------------------------

    if not generalization.empty:

        gen_cols = [
            "model",
            "external_accuracy",
            "accuracy_gap",
            "external_balanced_accuracy",
            "balanced_accuracy_gap",
            "external_macro_f1",
            "macro_f1_gap",
            "external_macro_auroc",
            "macro_auroc_gap",
        ]

        gen_cols = [
            c for c in gen_cols
            if c in generalization.columns
        ]

        gen = generalization[
            gen_cols
        ].copy()

        master = master.merge(
            gen,
            on="model",
            how="left",
        )

    # --------------------------------------------------------
    # Calibration columns
    # --------------------------------------------------------

    if not calibration.empty:

        int_cal = calibration[
            calibration["dataset"]
            == "HAM10000 Internal Test"
        ].copy()

        ext_cal = calibration[
            calibration["dataset"]
            == "BCN20000 External"
        ].copy()

        calibration_cols = [
            "model",
            "ece",
            "brier_score",
            "nll",
        ]

        if not int_cal.empty:

            int_cal = int_cal[
                calibration_cols
            ].rename(
                columns={
                    "ece":
                        "internal_ece",

                    "brier_score":
                        "internal_brier",

                    "nll":
                        "internal_nll",
                }
            )

            master = master.merge(
                int_cal,
                on="model",
                how="left",
            )

        if not ext_cal.empty:

            ext_cal = ext_cal[
                calibration_cols
            ].rename(
                columns={
                    "ece":
                        "external_ece",

                    "brier_score":
                        "external_brier",

                    "nll":
                        "external_nll",
                }
            )

            master = master.merge(
                ext_cal,
                on="model",
                how="left",
            )

    # --------------------------------------------------------
    # Failure summary
    # --------------------------------------------------------

    if not failure.empty:

        ext_fail = failure[
            failure["dataset"]
            == "BCN20000 External"
        ].copy()

        if not ext_fail.empty:

            fail_cols = [
                "model",
                "error_rate",
                "mean_confidence",
            ]

            ext_fail = ext_fail[
                fail_cols
            ].rename(
                columns={
                    "error_rate":
                        "external_error_rate",

                    "mean_confidence":
                        "external_mean_confidence",
                }
            )

            master = master.merge(
                ext_fail,
                on="model",
                how="left",
            )

    return master


# ============================================================
# 10. EXTERNAL MODEL SNAPSHOT
# ============================================================

def build_external_summary(
    generalization,
    calibration,
    failure,
):

    if generalization.empty:
        return pd.DataFrame()

    cols = [
        "model",
        "external_accuracy",
        "external_balanced_accuracy",
        "external_macro_f1",
        "external_macro_auroc",
    ]

    cols = [
        c for c in cols
        if c in generalization.columns
    ]

    df = generalization[
        cols
    ].copy()

    if not calibration.empty:

        ext = calibration[
            calibration["dataset"]
            == "BCN20000 External"
        ].copy()

        cal_cols = [
            "model",
            "ece",
            "brier_score",
            "nll",
            "mean_confidence",
        ]

        ext = ext[
            [
                c for c in cal_cols
                if c in ext.columns
            ]
        ]

        ext = ext.rename(
            columns={
                "ece":
                    "external_ece",

                "brier_score":
                    "external_brier",

                "nll":
                    "external_nll",

                "mean_confidence":
                    "external_mean_confidence",
            }
        )

        df = df.merge(
            ext,
            on="model",
            how="left",
        )

    if not failure.empty:

        ext_fail = failure[
            failure["dataset"]
            == "BCN20000 External"
        ].copy()

        if not ext_fail.empty:

            ext_fail = ext_fail[
                [
                    "model",
                    "error_rate",
                ]
            ].rename(
                columns={
                    "error_rate":
                        "external_error_rate"
                }
            )

            df = df.merge(
                ext_fail,
                on="model",
                how="left",
            )

    return df


# ============================================================
# 11. THESIS SUMMARY TEXT
# ============================================================

def create_text_summary(
    master,
    generalization,
    xai,
    calibration,
    robustness,
    failure,
):

    lines = []

    lines.append(
        "SKIN LESION RESEARCH - FINAL RESULTS SUMMARY"
    )

    lines.append(
        "=" * 70
    )

    lines.append("")

    lines.append(
        "INTERNAL TEST PERFORMANCE"
    )

    lines.append(
        "-" * 70
    )

    if not master.empty:

        for _, row in master.iterrows():

            lines.append(
                f"{row['model']}: "
                f"Accuracy={row['accuracy']:.4f}, "
                f"Balanced Accuracy="
                f"{row['balanced_accuracy']:.4f}, "
                f"Macro-F1="
                f"{row['macro_f1']:.4f}"
            )

    lines.append("")

    lines.append(
        "CROSS-DATASET GENERALIZATION"
    )

    lines.append(
        "-" * 70
    )

    if not generalization.empty:

        for _, row in generalization.iterrows():

            lines.append(
                f"{row['model']}: "
                f"Internal F1="
                f"{row['internal_macro_f1']:.4f}, "
                f"External F1="
                f"{row['external_macro_f1']:.4f}, "
                f"Gap="
                f"{row['macro_f1_gap']:.4f}"
            )

    lines.append("")

    lines.append(
        "XAI"
    )

    lines.append(
        "-" * 70
    )

    if not xai.empty:

        for _, row in xai.iterrows():

            lines.append(
                f"{row['model']}: "
                f"Accuracy={row['accuracy']:.4f}, "
                f"Mean Dice="
                f"{row['mean_dice']:.4f}, "
                f"Mean IoU="
                f"{row['mean_iou']:.4f}"
            )

    lines.append("")

    lines.append(
        "CALIBRATION - EXTERNAL"
    )

    lines.append(
        "-" * 70
    )

    if not calibration.empty:

        ext = calibration[
            calibration["dataset"]
            == "BCN20000 External"
        ]

        for _, row in ext.iterrows():

            lines.append(
                f"{row['model']}: "
                f"ECE={row['ece']:.4f}, "
                f"Brier="
                f"{row['brier_score']:.4f}, "
                f"NLL="
                f"{row['nll']:.4f}"
            )

    lines.append("")

    lines.append(
        "ROBUSTNESS"
    )

    lines.append(
        "-" * 70
    )

    if not robustness.empty:

        worst = robustness[
            robustness["corruption"]
            != "clean"
        ].copy()

        for model in MODELS:

            subset = worst[
                worst["model"] == model
            ]

            if subset.empty:
                continue

            idx = subset[
                "macro_f1"
            ].idxmin()

            row = subset.loc[idx]

            lines.append(
                f"{model}: "
                f"Worst Macro-F1="
                f"{row['macro_f1']:.4f} "
                f"under "
                f"{row['corruption']} "
                f"(severity "
                f"{int(row['severity'])})"
            )

    lines.append("")

    lines.append(
        "FAILURE ANALYSIS - EXTERNAL"
    )

    lines.append(
        "-" * 70
    )

    if not failure.empty:

        ext = failure[
            failure["dataset"]
            == "BCN20000 External"
        ]

        for _, row in ext.iterrows():

            lines.append(
                f"{row['model']}: "
                f"Error rate="
                f"{row['error_rate']:.4f}, "
                f"Mean confidence="
                f"{row['mean_confidence']:.4f}"
            )

    lines.append("")

    lines.append(
        "Note:"
    )

    lines.append(
        "XAI Dice/IoU quantify spatial alignment "
        "between explanation maps and available "
        "lesion masks; they do not establish "
        "clinical correctness of explanations."
    )

    return "\n".join(lines)


# ============================================================
# 12. EXCEL WORKBOOK
# ============================================================

def create_excel_workbook(
    tables
):

    try:

        from openpyxl import load_workbook
        from openpyxl.styles import (
            Font,
            PatternFill,
            Alignment,
        )

    except ImportError:

        print(
            "[WARNING] openpyxl unavailable. "
            "Skipping Excel workbook."
        )

        return None

    excel_path = (
        FINAL_DIR
        / "thesis_results_summary.xlsx"
    )

    with pd.ExcelWriter(
        excel_path,
        engine="openpyxl",
    ) as writer:

        for sheet_name, df in tables.items():

            if df is None:
                continue

            if not isinstance(
                df,
                pd.DataFrame,
            ):
                continue

            if df.empty:

                df = pd.DataFrame(
                    {
                        "Note": [
                            "No data available"
                        ]
                    }
                )

            # Excel sheet name <=31 chars
            sheet_name = (
                sheet_name[:31]
            )

            df.to_excel(
                writer,
                sheet_name=sheet_name,
                index=False,
            )

    # Formatting
    wb = load_workbook(
        excel_path
    )

    header_fill = PatternFill(
        fill_type="solid",
        fgColor="1F4E78",
    )

    header_font = Font(
        color="FFFFFF",
        bold=True,
    )

    for ws in wb.worksheets:

        ws.freeze_panes = "A2"

        for cell in ws[1]:

            cell.fill = header_fill
            cell.font = header_font
            cell.alignment = Alignment(
                horizontal="center"
            )

        # Automatic widths
        for column_cells in ws.columns:

            max_length = 0

            column_letter = (
                column_cells[0]
                .column_letter
            )

            for cell in column_cells:

                value = cell.value

                if value is None:
                    continue

                max_length = max(
                    max_length,
                    len(str(value)),
                )

            ws.column_dimensions[
                column_letter
            ].width = min(
                max_length + 2,
                40,
            )

    wb.save(
        excel_path
    )

    return excel_path


# ============================================================
# MAIN
# ============================================================

def main():

    print(
        "=" * 80
    )

    print(
        "FINAL RESULTS SYNTHESIS"
    )

    print(
        "=" * 80
    )

    # --------------------------------------------------------
    # LOAD
    # --------------------------------------------------------

    performance = (
        load_model_performance()
    )

    bootstrap = (
        load_bootstrap()
    )

    mcnemar = (
        load_mcnemar()
    )

    generalization = (
        load_generalization()
    )

    per_class_generalization = (
        load_per_class_generalization()
    )

    internal_per_class = (
        calculate_internal_per_class()
    )

    xai = load_xai()

    xai_per_class = (
        load_xai_per_class()
    )

    failure = (
        load_failure_summary()
    )

    failure_pairs = (
        load_failure_pairs()
    )

    high_confidence = (
        load_high_confidence_errors()
    )

    calibration = (
        load_calibration()
    )

    calibration_class = (
        load_calibration_class()
    )

    robustness = (
        load_robustness()
    )

    robustness_corruption = (
        load_robustness_by_corruption()
    )

    robustness_worst = (
        load_robustness_worst()
    )

    # --------------------------------------------------------
    # MASTER TABLE
    # --------------------------------------------------------

    master = build_master_model_table(
        performance,
        generalization,
        calibration,
        failure,
    )

    external_summary = (
        build_external_summary(
            generalization,
            calibration,
            failure,
        )
    )

    # --------------------------------------------------------
    # SAVE MASTER CSVs
    # --------------------------------------------------------

    save(
        master,
        "master_model_results.csv",
    )

    save(
        external_summary,
        "master_external_results.csv",
    )

    save(
        generalization,
        "master_generalization.csv",
    )

    save(
        per_class_generalization,
        "master_per_class_generalization.csv",
    )

    save(
        internal_per_class,
        "master_internal_per_class.csv",
    )

    save(
        xai,
        "master_xai.csv",
    )

    save(
        xai_per_class,
        "master_xai_per_class.csv",
    )

    save(
        calibration,
        "master_calibration.csv",
    )

    save(
        calibration_class,
        "master_calibration_per_class.csv",
    )

    save(
        robustness,
        "master_robustness.csv",
    )

    save(
        robustness_corruption,
        "master_robustness_by_corruption.csv",
    )

    save(
        robustness_worst,
        "master_robustness_worst_cases.csv",
    )

    save(
        failure,
        "master_failure_analysis.csv",
    )

    save(
        failure_pairs,
        "master_failure_confusion_pairs.csv",
    )

    save(
        high_confidence,
        "master_high_confidence_errors.csv",
    )

    save(
        bootstrap,
        "master_paired_bootstrap.csv",
    )

    save(
        mcnemar,
        "master_mcnemar.csv",
    )

    # --------------------------------------------------------
    # TEXT SUMMARY
    # --------------------------------------------------------

    summary_text = create_text_summary(
        master,
        generalization,
        xai,
        calibration,
        robustness,
        failure,
    )

    summary_path = (
        FINAL_DIR
        / "THESIS_RESULTS_SUMMARY.txt"
    )

    summary_path.write_text(
        summary_text,
        encoding="utf-8",
    )

    print(
        f"Saved: {summary_path}"
    )

    # --------------------------------------------------------
    # EXCEL
    # --------------------------------------------------------

    tables = {
        "Master Model Results":
            master,

        "External Results":
            external_summary,

        "Generalization":
            generalization,

        "Per-Class Generalization":
            per_class_generalization,

        "Internal Per-Class":
            internal_per_class,

        "XAI Overall":
            xai,

        "XAI Per-Class":
            xai_per_class,

        "Calibration":
            calibration,

        "Calibration Per-Class":
            calibration_class,

        "Robustness":
            robustness,

        "Robustness Corruption":
            robustness_corruption,

        "Robustness Worst":
            robustness_worst,

        "Failure Summary":
            failure,

        "Failure Confusions":
            failure_pairs,

        "High Conf Errors":
            high_confidence,

        "Bootstrap":
            bootstrap,

        "McNemar":
            mcnemar,
    }

    excel_path = (
        create_excel_workbook(
            tables
        )
    )

    if excel_path:

        print(
            f"Saved: {excel_path}"
        )

    # --------------------------------------------------------
    # FINAL SCREEN
    # --------------------------------------------------------

    print(
        "\n" + "=" * 80
    )

    print(
        "MASTER MODEL RESULTS"
    )

    print(
        "=" * 80
    )

    if not master.empty:

        print(
            master.to_string(
                index=False
            )
        )

    print(
        "\n" + "=" * 80
    )

    print(
        "FINAL RESULTS SYNTHESIS COMPLETE"
    )

    print(
        "=" * 80
    )

    print(
        f"\nFolder:"
        f"\n{FINAL_DIR}"
    )


if __name__ == "__main__":
    main()