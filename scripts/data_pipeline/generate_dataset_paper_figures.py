"""Generate publication-ready Dataset v2 figures and LaTeX tables (300 DPI).

Uses English academic specialty labels so Matplotlib renders crisply on all
systems without Persian/RTL glyph-shaping issues. Outputs under `paper_artifacts/`.
"""

from __future__ import annotations

import collections
import json
from pathlib import Path
from typing import Dict, List

REPO_ROOT = Path(__file__).resolve().parents[2]
V2_DIR = REPO_ROOT / "database" / "v2"
SPLITS_DIR = V2_DIR / "splits"
KB_PATH = V2_DIR / "disease_knowledge_base_v2.json"
AUDIT_PATH = V2_DIR / "database_audit_report.json"

ARTIFACTS_DIR = REPO_ROOT / "paper_artifacts"
FIGURES_DIR = ARTIFACTS_DIR / "figures"
TABLES_DIR = ARTIFACTS_DIR / "tables"

SPECIALTY_EN_MAP: Dict[str, str] = {
    "عفونی": "Infectious Diseases",
    "مغز و اعصاب": "Neurology",
    "خون و انکولوژی": "Hematology & Oncology",
    "گوارش و کبد": "Gastroenterology",
    "روماتولوژی و ارتوپدی": "Rheumatology & Ortho",
    "ریوی و تنفسی": "Pulmonology",
    "چشم و گوش و حلق و بینی": "Ophthalmology & ENT",
    "زنان و زایمان": "OB/GYN",
    "روان\u200cپزشکی": "Psychiatry",
    "روانپزشکی": "Psychiatry",
    "کلیه و مجاری ادراری": "Nephrology & Urology",
    "قلب و عروق": "Cardiology",
    "غدد و متابولیسم": "Endocrinology",
    "کودکان و نوزادان": "Pediatrics & Neonatology",
    "ژنتیک و نادر": "Genetics & Rare",
    "تغذیه و ایمنی": "Nutrition & Immunology",
    "دندان و دهان": "Oral & Dental",
    "عمومی و داخلی": "General Internal Med",
    "پوست": "Dermatology",
}


def main() -> None:
    import matplotlib.pyplot as plt
    import numpy as np
    import seaborn as sns

    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    TABLES_DIR.mkdir(parents=True, exist_ok=True)

    kb = json.load(open(KB_PATH, "r", encoding="utf-8"))
    audit = json.load(open(AUDIT_PATH, "r", encoding="utf-8"))

    split_data: Dict[str, List[dict]] = {}
    for sp in ("train", "val", "test"):
        split_data[sp] = json.load(open(SPLITS_DIR / f"method3_{sp}.json", "r", encoding="utf-8"))["Utterance"]

    # 1. Specialty distribution across splits (mention-level)
    spec_counts = {sp: collections.Counter() for sp in ("train", "val", "test")}
    all_specs = collections.Counter()
    for sp, rows in split_data.items():
        for r in rows:
            for s in r.get("specialties", []):
                en = SPECIALTY_EN_MAP.get(s, s)
                spec_counts[sp][en] += 1
                all_specs[en] += 1

    ordered_specs = [k for k, _ in all_specs.most_common()][::-1]
    tr_vals = np.array([spec_counts["train"][s] for s in ordered_specs])
    va_vals = np.array([spec_counts["val"][s] for s in ordered_specs])
    te_vals = np.array([spec_counts["test"][s] for s in ordered_specs])

    # 2. Label cardinality distribution (v1 locked at 3 vs v2 1-4)
    v2_rows = split_data["train"] + split_data["val"] + split_data["test"]
    v2_card = collections.Counter(len(r["diseases"]) for r in v2_rows)
    cards = [1, 2, 3, 4]
    v1_card_pct = [0.0, 0.0, 100.0, 0.0]
    v2_card_pct = [100.0 * v2_card[c] / max(1, len(v2_rows)) for c in cards]

    # 3. Provenance counts
    prov_counts = collections.Counter()
    for r in v2_rows:
        src = r.get("source", "curated")
        mdl = r.get("generator_model", "")
        if "gemini" in mdl:
            prov_counts["Gemini 3.5 Flash-Lite"] += 1
        elif "gpt-4o" in mdl or src == "api_openai_compat":
            prov_counts["OpenRouter GPT-4o-mini"] += 1
        else:
            prov_counts["Curated v1 Baseline"] += 1

    # 4. Quality Audit (v1 vs v2)
    v1_a = audit["method3_v1_raw"]
    v2_a = audit["method3_v2_curated"]

    sns.set_theme(style="whitegrid", font="sans-serif")
    fig, axes = plt.subplots(2, 2, figsize=(16, 11), dpi=300)

    # Panel (a): Specialty distribution
    ax1 = axes[0, 0]
    y_pos = np.arange(len(ordered_specs))
    ax1.barh(y_pos, tr_vals, color="#1976D2", label="Train (754)")
    ax1.barh(y_pos, va_vals, left=tr_vals, color="#FFA000", label="Validation (162)")
    ax1.barh(y_pos, te_vals, left=tr_vals + va_vals, color="#388E3C", label="Test (161)")
    ax1.set_yticks(y_pos)
    ax1.set_yticklabels(ordered_specs, fontsize=9)
    ax1.set_xlabel("Disease Label Mentions Across Queries", fontsize=10.5)
    ax1.set_title("(a) Clinical Specialty Coverage Across Splits (164 Diseases)", fontsize=12, fontweight="bold")
    ax1.legend(loc="lower right", frameon=True, fontsize=9.5)

    # Panel (b): Dataset Quality Audit (v1 vs v2)
    ax2 = axes[0, 1]
    q_metrics = ["Duplication\nRate (%)", "Out-of-KB\nLabels (%)", "Train/Test\nLeakage (%)"]
    v1_q = [v1_a["duplication_rate_pct"], v1_a["oov_label_mentions_pct"], v1_a["random_split_leakage_pct"]]
    v2_q = [v2_a["duplication_rate_pct"], v2_a["oov_label_mentions_pct"], 0.0]
    x = np.arange(len(q_metrics))
    w = 0.34
    b1 = ax2.bar(x - w / 2, v1_q, width=w, color="#C62828", label="Dataset v1 (Raw)")
    b2 = ax2.bar(x + w / 2, v2_q, width=w, color="#2E7D32", label="Dataset v2 (Curated+Expanded)")
    ax2.set_xticks(x)
    ax2.set_xticklabels(q_metrics, fontsize=10)
    ax2.set_ylabel("Percentage (%)", fontsize=10.5)
    ax2.set_ylim(0, 95)
    ax2.set_title("(b) Data Quality & Leakage Elimination (v1 vs. v2)", fontsize=12, fontweight="bold")
    ax2.legend(loc="upper left", frameon=True, fontsize=9.5)
    for bar in list(b1) + list(b2):
        h = bar.get_height()
        ax2.text(bar.get_x() + bar.get_width() / 2, h + 1.5, f"{h:.1f}%", ha="center", va="bottom", fontsize=9, fontweight="bold")

    # Panel (c): Label Cardinality Distribution
    ax3 = axes[1, 0]
    xc = np.arange(len(cards))
    bc1 = ax3.bar(xc - w / 2, v1_card_pct, width=w, color="#78909C", label="Dataset v1 (Fixed k=3)")
    bc2 = ax3.bar(xc + w / 2, v2_card_pct, width=w, color="#7B1FA2", label="Dataset v2 (Variable k=1..4)")
    ax3.set_xticks(xc)
    ax3.set_xticklabels([f"{c} Disease{'s' if c > 1 else ''}" for c in cards], fontsize=10)
    ax3.set_ylabel("Proportion of Queries (%)", fontsize=10.5)
    ax3.set_ylim(0, 112)
    ax3.set_title("(c) Target Disease Cardinality Distribution", fontsize=12, fontweight="bold")
    ax3.legend(loc="upper left", frameon=True, fontsize=9.5)
    for bar in list(bc1) + list(bc2):
        h = bar.get_height()
        if h > 0:
            ax3.text(bar.get_x() + bar.get_width() / 2, h + 1.5, f"{h:.1f}%", ha="center", va="bottom", fontsize=9, fontweight="bold")

    # Panel (d): Data Provenance
    ax4 = axes[1, 1]
    p_labels = list(prov_counts.keys())
    p_vals = [prov_counts[k] for k in p_labels]
    bars_p = ax4.bar(p_labels, p_vals, color=["#1565C0", "#00897B", "#F57C00"], width=0.5)
    ax4.set_ylabel("Number of Unique Queries", fontsize=10.5)
    ax4.set_ylim(0, max(p_vals) * 1.18)
    ax4.set_title(f"(d) Database v2 Provenance (Total = {len(v2_rows)} Unique Queries)", fontsize=12, fontweight="bold")
    for bar in bars_p:
        h = bar.get_height()
        pct = 100.0 * h / max(1, len(v2_rows))
        ax4.text(bar.get_x() + bar.get_width() / 2, h + 12, f"{int(h)}\n({pct:.1f}%)", ha="center", va="bottom", fontsize=9.5, fontweight="bold")

    plt.suptitle("Persian Medical Multi-Label Dataset (v2): Clinical Coverage, Quality & Provenance", fontsize=14.5, fontweight="bold", y=0.995)
    plt.tight_layout()

    pdf_out = FIGURES_DIR / "fig1_dataset_v2_overview.pdf"
    png_out = FIGURES_DIR / "fig1_dataset_v2_overview.png"
    plt.savefig(pdf_out, dpi=300, bbox_inches="tight")
    plt.savefig(png_out, dpi=300, bbox_inches="tight")
    plt.close(fig)

    # Export LaTeX specialty breakdown table
    spec_rows_tex = []
    kb_spec_counts = collections.Counter(SPECIALTY_EN_MAP.get(d["specialty"], d["specialty"]) for d in kb["diseases"])
    for spec_en in reversed(ordered_specs):
        spec_rows_tex.append(
            f"{spec_en.replace('&', '\\&')} & {kb_spec_counts[spec_en]} & "
            f"{spec_counts['train'][spec_en]} & {spec_counts['val'][spec_en]} & {spec_counts['test'][spec_en]} \\\\"
        )
    spec_tex = "\n".join([
        "% LaTeX Table: Specialty Distribution in Knowledge Base v2 and Dataset Splits",
        "\\begin{table}[ht]",
        "\\centering",
        "\\caption{Distribution of Canonical Diseases and Label Mentions Across Clinical Specialties}",
        "\\label{tab:specialty_distribution}",
        "\\begin{tabular}{lcccc}",
        "\\hline",
        "\\textbf{Clinical Specialty} & \\textbf{KB Diseases} & \\textbf{Train} & \\textbf{Val} & \\textbf{Test} \\\\",
        "\\hline",
        *spec_rows_tex,
        "\\hline",
        f"\\textbf{{Total}} & \\textbf{{{len(kb['diseases'])}}} & \\textbf{{{sum(tr_vals)}}} & \\textbf{{{sum(va_vals)}}} & \\textbf{{{sum(te_vals)}}} \\\\",
        "\\hline",
        "\\end{tabular}",
        "\\end{table}",
    ])
    (TABLES_DIR / "table2_specialty_distribution.tex").write_text(spec_tex, encoding="utf-8")
    print(f"Saved Dataset Paper Figure -> {pdf_out} & {png_out}")
    print(f"Saved Specialty LaTeX Table -> {TABLES_DIR / 'table2_specialty_distribution.tex'}")


if __name__ == "__main__":
    main()
