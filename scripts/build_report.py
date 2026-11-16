"""Build the editable report and a complete text-source appendix from the project."""

import argparse
import csv
import hashlib
import json
from pathlib import Path
import re

ROOT = Path(__file__).resolve().parents[1]
REPORT = ROOT / "report"


def rows(path):
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def source_blocks():
    blocks = []
    for folder in ["src", "scripts", "tests"]:
        for path in sorted((ROOT / folder).iterdir()):
            if path.suffix in [".py", ".ps1"]:
                blocks.append((path.relative_to(ROOT).as_posix(), path.read_text(encoding="utf-8")))
    for path in sorted((ROOT / "notebooks").glob("*.ipynb")):
        notebook = json.loads(path.read_text(encoding="utf-8"))
        for index, cell in enumerate(notebook["cells"], 1):
            if cell["cell_type"] == "code":
                source = cell["source"]
                text = "".join(source) if isinstance(source, list) else source
                blocks.append((f"{path.relative_to(ROOT).as_posix()} code cell {index} {cell['id']}", text))
    for name in ["requirements.txt", "report/requirements.txt", ".gitignore", ".gitattributes",
                 "outputs/baseline_settings.json", "outputs/frozen_configuration.json"]:
        blocks.append((name, (ROOT / name).read_text(encoding="utf-8")))
    return blocks


def main_text_count(text):
    main = text.split("<!-- END MAIN -->")[0]
    main = re.sub(r"<!--.*?-->", "", main)
    main = re.sub(r"^# .*$", "", main, flags=re.M)  # Cover title is excluded.
    return len(re.findall(r"\b\w+\b", main))


def plot_figures():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import pandas as pd
    from sklearn.metrics import roc_curve

    assets = REPORT / "assets"
    assets.mkdir(exist_ok=True)
    contract = pd.read_csv(ROOT / "outputs/tables/category_churn_rates.csv")
    contract = contract.loc[contract.feature == "Contract"]
    plt.rcParams.update({"font.size": 10})
    fig, ax = plt.subplots(figsize=(6.6, 2.8))
    bars = ax.barh(contract.category, contract.churn_percent, color="#287C8E")
    ax.bar_label(bars, labels=[f"{p:.2f}%  n={n:,}" for p,n in zip(contract.churn_percent,contract.customers)], padding=4)
    ax.set(xlabel="Training churn within contract group (%)", xlim=(0,65))
    ax.invert_yaxis()
    fig.tight_layout()
    fig.savefig(assets / "contract_churn.png", dpi=220)
    plt.close(fig)
    predictions = pd.read_csv(ROOT / "data/processed/final_predictions.csv")
    fig, ax = plt.subplots(figsize=(6.6, 3.1))
    for name in ["KNN", "Logistic regression", "Random forest"]:
        fpr,tpr,_ = roc_curve(predictions.truth, predictions[f"Tuned: {name} probability"])
        ax.plot(fpr,tpr,label=name)
    ax.plot([0,1],[0,1],"k--",linewidth=0.8)
    ax.set(xlabel="False-positive rate",ylabel="Recall",xlim=(0,1),ylim=(0,1.02))
    ax.legend(fontsize=9,loc="lower right")
    fig.tight_layout()
    fig.savefig(assets / "test_roc.png", dpi=220)
    plt.close(fig)


def build():
    from docx import Document
    from docx.enum.table import WD_TABLE_ALIGNMENT, WD_CELL_VERTICAL_ALIGNMENT
    from docx.enum.text import WD_ALIGN_PARAGRAPH
    from docx.oxml import OxmlElement
    from docx.oxml.ns import qn
    from docx.shared import Inches, Pt, RGBColor

    source = (REPORT / "Report.md").read_text(encoding="utf-8")
    count = main_text_count(source)
    if count > 2000:
        raise ValueError(f"Main report exceeds word limit: {count}")
    document = Document()
    # Remove inherited paragraph borders, including Word's blue Title rule.
    for border in document.styles.element.xpath(".//w:pBdr"):
        border.getparent().remove(border)
    section = document.sections[0]
    section.page_width, section.page_height = Inches(8.5), Inches(11)
    section.top_margin = section.bottom_margin = Inches(0.7)
    section.left_margin = section.right_margin = Inches(0.7)
    section.header_distance = section.footer_distance = Inches(0.25)
    normal = document.styles["Normal"]
    normal.font.name, normal.font.size = "Calibri", Pt(11)
    normal.paragraph_format.space_after = Pt(6)
    normal.paragraph_format.line_spacing = 1.1
    for name, size in [("Title",25),("Heading 1",16),("Heading 2",12)]:
        style = document.styles[name]
        style.font.name, style.font.size, style.font.color.rgb = "Calibri", Pt(size), RGBColor(0,0,0)
        style.paragraph_format.space_before = Pt(12)
        style.paragraph_format.space_after = Pt(6)
        style.paragraph_format.keep_with_next = True
    for name,size in [("Code",9),("Source Label",10)]:
        style = document.styles.add_style(name,1)
        style.font.name,style.font.size = "Consolas",Pt(size)
        style.paragraph_format.space_after = Pt(0)
        style.paragraph_format.line_spacing = 1.0
        style.paragraph_format.keep_together = False
        if name == "Source Label":
            style.font.bold = True
            style.paragraph_format.space_before = Pt(10)
            style.paragraph_format.space_after = Pt(4)
            style.paragraph_format.keep_with_next = True
    header = section.header.paragraphs[0]
    header.text = "CM2604  |  Telco customer churn"
    header.runs[0].font.size = Pt(9)
    footer = section.footer.paragraphs[0]
    footer.alignment = WD_ALIGN_PARAGRAPH.CENTER
    footer.add_run("Page ").font.size=Pt(9)
    field=OxmlElement("w:fldSimple")
    field.set(qn("w:instr"),"PAGE")
    footer._p.append(field)
    document.core_properties.author="Hashini Bodhinagoda"
    document.core_properties.title="Telco customer churn classification"
    document.core_properties.subject="CM2604 Coursework Part 1 report and full text-code appendix"
    document.add_paragraph("Telco customer churn classification","Title")
    document.add_paragraph("Machine Learning Coursework Part 1")
    document.add_paragraph("Hashini Bodhinagoda\nCM2604\n16 November 2026")
    document.add_paragraph("Baseline and tuned models with final evaluation and complete source code")
    document.add_paragraph("Public project  https://github.com/hashnb/ML-coursework")
    document.add_paragraph(f"Main text: {count:,} words using a conservative alphanumeric count, including headings, captions and citations. Cover, mainly numeric tables, references and appendices are excluded under the brief's rules.")
    document.add_page_break()

    def table(headers, values, widths):
        t=document.add_table(rows=1,cols=len(headers))
        t.alignment=WD_TABLE_ALIGNMENT.CENTER
        t.autofit=False
        for column,width in zip(t.columns,widths):column.width=Inches(width)
        for cell,label,width in zip(t.rows[0].cells,headers,widths):
            cell.text=label; cell.width=Inches(width)
        repeat=OxmlElement("w:tblHeader"); t.rows[0]._tr.get_or_add_trPr().append(repeat)
        for value in values:
            for cell,text,width in zip(t.add_row().cells,value,widths):
                cell.text=str(text); cell.width=Inches(width)
        for ri,row in enumerate(t.rows):
            no_split=OxmlElement("w:cantSplit");row._tr.get_or_add_trPr().append(no_split)
            for ci,cell in enumerate(row.cells):
                cell.vertical_alignment=WD_CELL_VERTICAL_ALIGNMENT.CENTER
                props=cell._tc.get_or_add_tcPr()
                margins=OxmlElement("w:tcMar")
                for side in ["top","left","bottom","right"]:
                    item=OxmlElement("w:"+side); item.set(qn("w:w"),"80");item.set(qn("w:type"),"dxa");margins.append(item)
                props.append(margins)
                for p in cell.paragraphs:
                    p.paragraph_format.space_after=Pt(3);p.paragraph_format.space_before=Pt(3)
                    if ci: p.alignment=WD_ALIGN_PARAGRAPH.CENTER
                    for run in p.runs: run.font.size=Pt(10);run.font.bold=ri==0
        document.add_paragraph().paragraph_format.space_after=Pt(0)

    for block in source.split("\n\n"):
        block=block.strip()
        if not block or block.startswith("# ") or block=="<!-- END MAIN -->": continue
        if block.startswith("## "):
            title=block[3:]
            if title=="References":document.add_page_break()
            document.add_heading(title,1)
        elif block.startswith("<!-- figure:"):
            name="contract_churn.png" if "contract" in block else "test_roc.png"
            p=document.add_paragraph();p.paragraph_format.keep_with_next=True
            p.add_run().add_picture(str(REPORT/"assets"/name),width=Inches(6.6))
        elif block=="<!-- table:cv -->":
            values=[]
            for row in rows(ROOT/"outputs/tables/tuned_comparison.csv"):
                values.append([row["model"],*[f"{float(row[key]):.4f}" for key in ["baseline_f1","f1_mean","f1_std"]]])
            table(["Model","Baseline F1","Tuned F1","Tuned SD"],values,[2.8,1.4,1.4,1.4])
        elif block=="<!-- table:test -->":
            values=[]
            for row in rows(ROOT/"outputs/tables/final_results.csv"):
                label=row["configuration"].replace("Baseline: ","Base ").replace("Tuned: ","Tuned ")
                values.append([label,*[f"{float(row[key]):.4f}" for key in ["accuracy","precision","recall","f1","roc_auc","average_precision"]]])
            table(["Configuration","Acc","Prec","Recall","F1","AUC","AP"],values,[2.1,*([0.82]*6)])
        else:
            p=document.add_paragraph(block.replace("\n"," "))
            if block.startswith(("Figure ","Table ")) and len(block.split()) < 20:
                p.paragraph_format.space_after=Pt(10)
                for run in p.runs:run.font.size=Pt(10);run.italic=True
    document.add_page_break()
    document.add_heading("Appendix A Complete source code",1)
    document.add_paragraph("All project Python and PowerShell source files and every notebook code cell follow as editable text. Supporting dependency, ignore and model-configuration files are included. Notebook narration and output images remain in the notebooks; the executable code is reproduced here without alteration.")
    blocks=source_blocks()
    manifest=[];appendix=["# Complete source code\n"]
    for label,text in blocks:
        manifest.append({"source":label,"sha256":hashlib.sha256(text.encode()).hexdigest(),"lines":len(text.splitlines())})
        appendix.extend([f"\n## {label}\n", "~~~text\n"+text.rstrip("\n")+"\n~~~\n"])
        document.add_paragraph(label,"Source Label")
        for line in text.splitlines():document.add_paragraph(line,"Code")
    document.add_page_break()
    for block in (REPORT/"AI Assistance.md").read_text(encoding="utf-8").split("\n\n"):
        block=block.strip()
        if block.startswith("# "):document.add_heading(block[2:],1)
        elif block.startswith("- "):
            for line in block.splitlines():document.add_paragraph(line[2:],"List Bullet")
        elif block:document.add_paragraph(block.replace("\n"," "))
    document.save(REPORT/"ML Coursework Report.docx")
    (REPORT/"Code Appendix.md").write_text("\n".join(appendix),encoding="utf-8")
    record={"main_text_words":count,"limit":2000,"count_method":"alphanumeric tokens; includes headings, captions and citations",
            "source_blocks":manifest,"total_code_lines":sum(item["lines"] for item in manifest)}
    (REPORT/"code_manifest.json").write_text(json.dumps(record,indent=2)+"\n",encoding="utf-8")
    print(f"Built report: {count} counted words, {len(blocks)} complete source blocks, {record['total_code_lines']} code lines.")


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--plots",action="store_true",help="Create report figures using the ML environment")
    args=parser.parse_args()
    if args.plots:plot_figures()
    else:build()
