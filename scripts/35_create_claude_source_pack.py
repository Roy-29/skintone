from pathlib import Path
import shutil
import sys

try:
    import pandas as pd
    from docx import Document
    from docx.shared import Inches, Pt
    from docx.enum.text import WD_ALIGN_PARAGRAPH
    from docx.enum.section import WD_ORIENT
    from docx.enum.table import WD_TABLE_ALIGNMENT, WD_CELL_VERTICAL_ALIGNMENT
    from docx.oxml import OxmlElement
    from docx.oxml.ns import qn
except ModuleNotFoundError as exc:
    print(f"Missing package: {exc.name}")
    print("Run: pip install python-docx pandas pillow")
    sys.exit(1)

ROOT = Path(r"D:\SkinLesionResearch")
OUT = ROOT / "CLAUDE_THESIS_SOURCE_PACK.docx"

THESIS_FINAL = ROOT / "reports" / "FINAL_RESULTS" / "THESIS_FINAL"
THESIS_TABLES = ROOT / "reports" / "FINAL_RESULTS" / "THESIS_TABLES"
FIGURES_DIR = THESIS_TABLES / "FIGURES"
DDI_FIGURES = ROOT / "reports" / "DDI" / "figures"
FINAL_RESULTS = ROOT / "reports" / "FINAL_RESULTS"


def set_cell_text(cell, value, font_size=8):
    cell.text = ""
    p = cell.paragraphs[0]
    p.paragraph_format.space_after = Pt(0)
    r = p.add_run("" if pd.isna(value) else str(value))
    r.font.size = Pt(font_size)
    cell.vertical_alignment = WD_CELL_VERTICAL_ALIGNMENT.CENTER


def set_repeat_table_header(row):
    trPr = row._tr.get_or_add_trPr()
    tblHeader = OxmlElement("w:tblHeader")
    tblHeader.set(qn("w:val"), "true")
    trPr.append(tblHeader)


def add_csv_table(doc, csv_path):
    try:
        df = pd.read_csv(csv_path)
    except Exception as exc:
        doc.add_paragraph(f"[Could not read CSV: {exc}]")
        return

    # Avoid pathological tables while preserving all source rows.
    rows, cols = df.shape
    doc.add_paragraph(f"Rows: {rows} | Columns: {cols}")

    table = doc.add_table(rows=1, cols=len(df.columns))
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    table.style = "Table Grid"

    for j, col in enumerate(df.columns):
        set_cell_text(table.rows[0].cells[j], col, font_size=7.5)
    set_repeat_table_header(table.rows[0])

    for _, row in df.iterrows():
        cells = table.add_row().cells
        for j, value in enumerate(row.tolist()):
            set_cell_text(cells[j], value, font_size=7.5)


def add_text_file(doc, txt_path):
    text = txt_path.read_text(encoding="utf-8", errors="replace")
    for block in text.split("\n\n"):
        block = block.strip()
        if not block:
            continue
        p = doc.add_paragraph()
        p.paragraph_format.space_after = Pt(6)
        r = p.add_run(block)
        r.font.size = Pt(10.5)


def add_figure(doc, image_path):
    try:
        p = doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        run = p.add_run()
        run.add_picture(str(image_path), width=Inches(6.3))
        cap = doc.add_paragraph()
        cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
        r = cap.add_run(image_path.stem.replace("_", " "))
        r.bold = True
        r.font.size = Pt(9)
    except Exception as exc:
        doc.add_paragraph(f"[Could not insert image {image_path.name}: {exc}]")


def add_section_heading(doc, title, level=1):
    p = doc.add_paragraph(style=f"Heading {level}")
    p.add_run(title)
    return p


def configure_document(doc):
    section = doc.sections[0]
    section.top_margin = Inches(0.75)
    section.bottom_margin = Inches(0.75)
    section.left_margin = Inches(0.8)
    section.right_margin = Inches(0.8)

    styles = doc.styles
    styles["Normal"].font.name = "Calibri"
    styles["Normal"].font.size = Pt(10.5)
    for name in ["Heading 1", "Heading 2", "Heading 3"]:
        styles[name].font.name = "Calibri"


def add_manifest(doc, files):
    add_section_heading(doc, "SOURCE PACK INDEX", 1)
    p = doc.add_paragraph()
    p.add_run(
        "This document is a consolidated source pack for thesis generation. "
        "It contains verified thesis text, result tables, and figures from the existing project. "
        "Do not invent numerical results or administrative details."
    )
    for label, paths in files:
        add_section_heading(doc, label, 2)
        for path in paths:
            doc.add_paragraph(str(path.relative_to(ROOT)), style="List Bullet")


def main():
    if not THESIS_FINAL.exists():
        raise FileNotFoundError(f"Missing: {THESIS_FINAL}")

    doc = Document()
    configure_document(doc)

    title = doc.add_paragraph()
    title.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = title.add_run("CLAUDE THESIS SOURCE PACK")
    r.bold = True
    r.font.size = Pt(20)

    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = p.add_run(
        "Explainable Multi-Class Skin Lesion Classification with CNNs and Vision Transformers"
    )
    r.font.size = Pt(12)

    doc.add_paragraph(
        "Purpose: provide Claude with one editable DOCX containing the verified thesis material, "
        "tables, and figures needed to build the final thesis."
    )

    doc.add_page_break()

    # Administrative placeholders.
    add_section_heading(doc, "ADMINISTRATIVE INFORMATION — TO BE FILLED", 1)
    admin = [
        "Student Name: Swapnil Roy",
        "Student ID / Enrollment No.: [TO BE FILLED]",
        "Department: Computer Engineering",
        "Institution: Birla Vishvakarma Mahavidyalaya",
        "University: Gujarat Technological University",
        "Supervisor: [TO BE FILLED]",
        "Degree: B.Tech / Bachelor of Technology",
        "Academic Session: [TO BE FILLED]",
    ]
    for item in admin:
        doc.add_paragraph(item, style="List Bullet")

    # Text source files.
    txt_files = sorted(THESIS_FINAL.glob("*.txt"))
    add_section_heading(doc, "VERIFIED THESIS TEXT", 1)
    for path in txt_files:
        add_section_heading(doc, path.stem.replace("_", " "), 2)
        add_text_file(doc, path)

    # Final tables from THESIS_FINAL.
    csv_files = sorted(THESIS_FINAL.glob("*.csv"))
    add_section_heading(doc, "FINAL VERIFIED TABLES", 1)
    for path in csv_files:
        add_section_heading(doc, path.stem.replace("_", " "), 2)
        add_csv_table(doc, path)
        doc.add_paragraph()

    # Additional compact master files that may help reconstruct methodology/results.
    master_names = [
        "master_model_results.csv",
        "master_external_results.csv",
        "master_generalization.csv",
        "master_xai.csv",
        "master_calibration.csv",
        "master_robustness.csv",
        "master_failure_analysis.csv",
        "master_paired_bootstrap.csv",
        "master_mcnemar.csv",
    ]
    available_master = [FINAL_RESULTS / n for n in master_names if (FINAL_RESULTS / n).exists()]
    if available_master:
        add_section_heading(doc, "ADDITIONAL VERIFIED MASTER RESULT FILES", 1)
        for path in available_master:
            add_section_heading(doc, path.stem.replace("_", " "), 2)
            add_csv_table(doc, path)
            doc.add_paragraph()

    # Figures.
    figure_paths = []
    if FIGURES_DIR.exists():
        figure_paths.extend(sorted(FIGURES_DIR.glob("*.png")))
    if DDI_FIGURES.exists():
        figure_paths.extend(sorted(DDI_FIGURES.glob("*.png")))

    if figure_paths:
        add_section_heading(doc, "VERIFIED FIGURES", 1)
        for idx, path in enumerate(figure_paths, start=1):
            add_section_heading(doc, f"Figure Source {idx}: {path.stem.replace('_', ' ')}", 2)
            add_figure(doc, path)
            doc.add_page_break()

    # Interpretation guardrails.
    add_section_heading(doc, "INTERPRETATION GUARDRAILS", 1)
    guardrails = [
        "Do not fabricate numerical results, references, or administrative information.",
        "Treat BCN20000 as the external cross-dataset benchmark.",
        "Treat DDI as a secondary clinical-image skin-tone sensitivity/subgroup analysis, not a directly equivalent dermoscopic benchmark.",
        "Do not claim that the DDI experiment proves or disproves fairness, bias, or discrimination.",
        "Use exact values from the included verified tables.",
        "Preserve the distinction between internal performance, external generalization, calibration, robustness, explainability, failure analysis, and subgroup sensitivity.",
        "Clinical deployability or diagnostic effectiveness must not be claimed from these experiments alone.",
    ]
    for item in guardrails:
        doc.add_paragraph(item, style="List Bullet")

    add_section_heading(doc, "RECOMMENDED FINAL TITLE", 1)
    doc.add_paragraph(
        "Explainable Multi-Class Skin Lesion Classification with CNNs and Vision Transformers: "
        "Cross-Dataset Generalization, Calibration, Robustness, and Skin-Tone Sensitivity Analysis"
    )

    doc.save(OUT)
    print(f"Created: {OUT}")
    print(f"Size: {OUT.stat().st_size / (1024*1024):.2f} MB")


if __name__ == "__main__":
    main()
