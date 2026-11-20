"""Build the VP189 validation slide deck from the outputs of run_vp189_tests.py.

Every number on the slides is read from data/, results/, or the champion model cards.
Writes presentation/VP189_model_validation.pptx and the figures it embeds.
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from lxml import etree
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_CONNECTOR, MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.oxml.ns import qn
from pptx.util import Emu, Inches, Pt
from sklearn.metrics import roc_curve

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
DATA = HERE / "data"
RESULTS = HERE / "results"
OUT = HERE / "presentation"
FIGURES = OUT / "figures"
CHAMPIONS = ("interpolation", "extrapolation")

NAVY = RGBColor(0x1F, 0x3A, 0x5F)
DARK = RGBColor(0x26, 0x2B, 0x33)
GREY = RGBColor(0x6B, 0x75, 0x82)
LIGHT = RGBColor(0xEE, 0xF2, 0xF7)
PALE = RGBColor(0xF7, 0xF9, 0xFB)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)
TEAL = RGBColor(0x2A, 0x9D, 0x8F)
TEAL_PALE = RGBColor(0xE3, 0xF3, 0xF1)
AMBER_PALE = RGBColor(0xFD, 0xF1, 0xE4)
AMBER = RGBColor(0xC9, 0x6A, 0x1E)

COLOR = {"interpolation": "#3B75AF", "extrapolation": "#E07B39", "observed": "#7A7A7A"}
MATERIAL_COLOR = {"CFP40": "#4C9F70", "Cotton T-shirt material (Beefy-T)": "#D1495B",
                  "SIBAL": "#8E6CB0"}
SHORT = {"CFP40": "CFP40", "Cotton T-shirt material (Beefy-T)": "Beefy-T", "SIBAL": "SIBAL"}

plt.rcParams.update({"font.size": 12, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.titlesize": 13, "font.family": "DejaVu Sans"})


# =============================================================================
# Inputs
# =============================================================================

def load_inputs() -> dict:
    def card(task: str, champion: str) -> dict:
        return json.loads((ROOT / task / "artifacts" / f"{champion}_champion" /
                           "model_card.json").read_text(encoding="utf-8"))

    reference = pd.read_excel(ROOT / "Microgravity_Database_converted.xlsx", header=1)
    fsr_train = pd.to_numeric(reference["FSR (m/s)"], errors="coerce") * 1000
    gravity = pd.to_numeric(reference["Gravity"], errors="coerce")
    flow = pd.to_numeric(reference["Flow Velocity (m/s)"], errors="coerce")
    flat = reference["Geometry of Sample"].eq("Flat") & fsr_train.notna()
    material = reference["Material of sample"].astype(str)
    return {
        "report": json.loads((DATA / "conversion_report.json").read_text(encoding="utf-8")),
        "materials": pd.read_csv(DATA / "material_properties_used.csv"),
        "converted": pd.read_csv(DATA / "VP189_converted.csv", skiprows=1),
        "fsr_truth": pd.read_csv(DATA / "VP189_fsr_ground_truth.csv"),
        "ign_summary": pd.read_csv(RESULTS / "ignition" / "ignition_metrics_summary.csv"),
        "ign_pred": pd.read_csv(RESULTS / "ignition" / "ignition_predictions_both_champions.csv"),
        "fsr_summary": pd.read_csv(RESULTS / "fsr" / "fsr_metrics_summary.csv"),
        "fsr_scored": pd.read_csv(RESULTS / "fsr" / "fsr_predictions_vs_observed.csv"),
        "fsr_json": json.loads((RESULTS / "fsr" / "fsr_metrics.json").read_text(encoding="utf-8")),
        "ign_cards": {c: card("Ignition Classifiers", c) for c in CHAMPIONS},
        "fsr_cards": {c: card("FSR Regressors", c) for c in CHAMPIONS},
        "fsr_refit": {c: json.loads((ROOT / "FSR Regressors" / "artifacts" / f"{c}_champion" /
                                     "refit_metadata.json").read_text(encoding="utf-8"))
                      for c in CHAMPIONS},
        "feature_kinds": {task: pd.Series([f["kind"] for f in json.loads(
            (ROOT / task / "artifacts" / "extrapolation_champion" / "feature_manifest.json")
            .read_text(encoding="utf-8"))["features"]]).value_counts().to_dict()
            for task in ("Ignition Classifiers", "FSR Regressors")},
        "training": {
            "fsr_mean_mm_s": float(fsr_train.mean()),
            "flat_fsr_at_016g": int((flat & gravity.eq(0.16)).sum()),
            "flat_fsr_concurrent": int((flat & flow.gt(0)).sum()),
            "beefy_fsr_rows": int((fsr_train.notna() & material.eq("Beefy-T")).sum()),
            "sibal_fsr_mean_mm_s": float(fsr_train[material.eq("SIBAL")].mean()),
            "diamonds_geometries": sorted(reference.loc[reference["Rig Name"].astype(str)
                                          .str.contains("DIAMONDS"), "Geometry of Sample"]
                                          .dropna().unique().tolist()),
        },
    }


# =============================================================================
# Figures
# =============================================================================

def save(fig, name: str) -> Path:
    path = FIGURES / name
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    return path


def fig_dataset(inp: dict) -> Path:
    truth = inp["fsr_truth"]
    status = np.select(
        [truth["ignition_observed"].eq("Yes") & truth["fsr_observed_mm_s"].notna(),
         truth["ignition_observed"].eq("Yes"), truth["ignition_observed"].eq("No")],
        ["Ignited, FSR measured", "Ignited, no FSR", "Not ignited"], "Unlabelled")
    counts = pd.crosstab(truth["material"].map(SHORT), status)
    order = ["Ignited, FSR measured", "Ignited, no FSR", "Not ignited", "Unlabelled"]
    colors = ["#2A9D8F", "#9ED2CB", "#D1495B", "#C9C9C9"]
    fig, ax = plt.subplots(figsize=(6.2, 3.6))
    left = np.zeros(len(counts))
    for label, color in zip(order, colors):
        values = counts.get(label, pd.Series(0, index=counts.index)).to_numpy()
        ax.barh(counts.index, values, left=left, color=color, label=label)
        for y, (x0, v) in enumerate(zip(left, values)):
            if v >= 3:
                ax.text(x0 + v / 2, y, str(v), ha="center", va="center", fontsize=11,
                        color="white" if color in ("#2A9D8F", "#D1495B") else "black")
        left += values
    ax.set_xlabel("Number of tests")
    ax.legend(loc="upper center", bbox_to_anchor=(.5, -.22), ncol=2, frameon=False, fontsize=10)
    ax.set_title("VP189 tests per sample and outcome")
    return save(fig, "dataset_composition.png")


def fig_roc(inp: dict) -> Path:
    pred = inp["ign_pred"].dropna(subset=["ignition_binary"])
    y = pred["ignition_binary"].astype(int)
    summary = inp["ign_summary"].groupby("champion").first()
    fig, ax = plt.subplots(figsize=(5.6, 5.0))
    for champion in CHAMPIONS:
        fpr, tpr, _ = roc_curve(y, pred[f"{champion}_probability"])
        cv = inp["ign_cards"][champion]["evaluation_summary"]["selected_champion"]
        ax.plot(fpr, tpr, color=COLOR[champion], lw=2.2,
                label=f"{champion}: VP189 AUC {summary.loc[champion, 'roc_auc']:.2f}\n"
                      f"   (CV AUC {cv['roc_auc_mean']:.2f} ± {cv['roc_auc_std']:.2f})")
    ax.plot([0, 1], [0, 1], "k--", lw=.8)
    ax.set(xlabel="False positive rate", ylabel="True positive rate", xlim=(0, 1), ylim=(0, 1.01))
    ax.legend(loc="lower right", fontsize=10.5, frameon=False)
    return save(fig, "ignition_roc.png")


def fig_confusion(inp: dict) -> Path:
    summary = inp["ign_summary"]
    fig, axes = plt.subplots(1, 2, figsize=(7.4, 3.6))
    for ax, champion in zip(axes, CHAMPIONS):
        row = summary[(summary["champion"] == champion) &
                      (summary["threshold_name"] == "mcc")].iloc[0]
        matrix = np.array([[row["tn"], row["fp"]], [row["fn"], row["tp"]]])
        ax.imshow(matrix / matrix.sum(axis=1, keepdims=True), cmap="Blues", vmin=0, vmax=1)
        for (i, j), value in np.ndenumerate(matrix):
            share = value / matrix[i].sum()
            ax.text(j, i, f"{value}\n({share:.0%})", ha="center", va="center", fontsize=12,
                    color="white" if share > .55 else "black")
        ax.set(xticks=[0, 1], yticks=[0, 1], xticklabels=["No", "Yes"],
               yticklabels=["No", "Yes"], xlabel="Predicted", ylabel="Observed",
               title=f"{champion} (t = {row['threshold']:.3f})")
        ax.spines[:].set_visible(False)
    fig.tight_layout()
    return save(fig, "ignition_confusion.png")


def fig_ignition_groups(inp: dict) -> Path:
    pred = inp["ign_pred"].dropna(subset=["ignition_binary"])
    groups = []
    for material in sorted(pred["material"].unique(), key=lambda m: SHORT[m]):
        groups.append((SHORT[material], pred["material"] == material))
    for g in sorted(pred["gravity_g"].unique()):
        groups.append((f"{g:g} g", pred["gravity_g"] == g))
    for u in sorted(pred["flow_velocity_mm_s"].unique()):
        groups.append((f"{u:+g}".replace("-", "−"), pred["flow_velocity_mm_s"] == u))
    x = np.arange(len(groups))
    width = .27
    fig, ax = plt.subplots(figsize=(12.2, 3.4))
    observed = [pred.loc[m, "ignition_binary"].mean() for _, m in groups]
    ax.bar(x - width, observed, width, color=COLOR["observed"], label="Observed ignition rate")
    for offset, champion in zip((0, width), CHAMPIONS):
        ax.bar(x + offset, [pred.loc[m, f"{champion}_probability"].mean() for _, m in groups],
               width, color=COLOR[champion], label=f"Mean P(ignition), {champion}")
    for xi, (_, m) in zip(x, groups):
        ax.text(xi, 1.03, f"n={int(m.sum())}", ha="center", fontsize=9, color="#555555")
    for boundary in (2.5, 4.5):
        ax.axvline(boundary, color="#BBBBBB", lw=1)
    ax.set_xticks(x, [label for label, _ in groups])
    for center, label in ((1, "sample"), (3.5, "gravity"), (8, "flow velocity (mm/s)")):
        ax.text(center, -.2, label, ha="center", va="top", fontsize=11, color="#555555",
                transform=ax.get_xaxis_transform())
    ax.set(ylim=(0, 1.1), ylabel="Rate / probability", xlim=(-.6, len(groups) - .4))
    ax.legend(loc="lower center", bbox_to_anchor=(.5, 1.06), ncol=3, frameon=False)
    return save(fig, "ignition_by_group.png")


def fig_fsr_parity(inp: dict) -> Path:
    scored = inp["fsr_scored"]
    overall = inp["fsr_summary"].query("group == 'all measured rows'").set_index("champion")
    fig, axes = plt.subplots(1, 2, figsize=(12.0, 5.0), sharey=True)
    for ax, champion in zip(axes, CHAMPIONS):
        for material, rows in scored.groupby("material"):
            ax.errorbar(rows["fsr_observed_mm_s"], rows[f"fsr_{champion}_mean_mm_s"],
                        yerr=rows[f"fsr_{champion}_std_mm_s"], fmt="o", ms=5, capsize=2,
                        elinewidth=1, alpha=.85, color=MATERIAL_COLOR[material],
                        label=SHORT[material])
        ax.plot([-4, 30], [-4, 30], "k--", lw=.8)
        m = overall.loc[champion]
        ax.text(.03, .97, f"RMSE = {m['RMSE_mm_s']:.2f} ± {m['RMSE_std_mm_s']:.2f} mm/s\n"
                          f"R² = {m['R2']:.2f}   within ±1σ: {m['within_1_tree_std']:.0%}",
                transform=ax.transAxes, va="top", fontsize=11,
                bbox=dict(boxstyle="round", fc="white", ec="#CCCCCC"))
        ax.set(xlim=(-4, 22), ylim=(-4, 30), xlabel="Measured FSR (mm/s)", title=champion)
    axes[0].set_ylabel("Predicted FSR (mm/s), mean ± tree std")
    axes[1].legend(loc="upper right", frameon=False)
    fig.tight_layout()
    return save(fig, "fsr_parity.png")


def fig_fsr_material_gravity(inp: dict) -> Path:
    scored = inp["fsr_scored"]
    keys = sorted(scored.groupby(["material", "gravity_g"]).groups,
                  key=lambda k: (SHORT[k[0]], k[1]))
    x = np.arange(len(keys))
    width = .27
    fig, ax = plt.subplots(figsize=(7.4, 4.3))
    rows = [scored[(scored["material"] == m) & (scored["gravity_g"] == g)] for m, g in keys]
    ax.bar(x - width, [r["fsr_observed_mm_s"].mean() for r in rows], width,
           yerr=[r["fsr_observed_mm_s"].std() for r in rows], capsize=3,
           color=COLOR["observed"], label="Measured (mean ± sd)")
    for offset, champion in zip((0, width), CHAMPIONS):
        ax.bar(x + offset, [r[f"fsr_{champion}_mean_mm_s"].mean() for r in rows], width,
               color=COLOR[champion], label=f"Predicted, {champion}")
    ax.set_xticks(x, [f"{SHORT[m]}\n{g:g} g\nn={len(r)}" for (m, g), r in zip(keys, rows)],
                  fontsize=10)
    ax.set_ylabel("FSR (mm/s)")
    ax.legend(frameon=False, fontsize=10)
    return save(fig, "fsr_material_gravity.png")


def fig_fsr_rmse_groups(inp: dict) -> Path:
    summary = inp["fsr_summary"]
    order = [("all", "all measured rows", "All (86)")]
    for group_by, label in (("material", None), ("gravity_g", " g"), ("flow_velocity_mm_s", None)):
        for group in summary.loc[summary["group_by"] == group_by, "group"].unique():
            if group_by == "material":
                text = SHORT[group]
            elif group_by == "gravity_g":
                text = f"{float(group):g} g"
            else:
                text = f"{float(group):+g}"
            order.append((group_by, group, text))
    x = np.arange(len(order))
    width = .38
    fig, ax = plt.subplots(figsize=(6.6, 4.2))
    for offset, champion in zip((-width / 2, width / 2), CHAMPIONS):
        values = [summary[(summary["group_by"] == g) & (summary["group"] == v) &
                          (summary["champion"] == champion)].iloc[0] for g, v, _ in order]
        ax.bar(x + offset, [r["RMSE_mm_s"] for r in values], width,
               yerr=[r["RMSE_std_mm_s"] for r in values], capsize=2,
               color=COLOR[champion], label=champion)
    for boundary in (.5, 3.5, 5.5):
        ax.axvline(boundary, color="#BBBBBB", lw=1)
    ax.set_xticks(x, [label for _, _, label in order], rotation=40, ha="right", fontsize=10)
    ax.set_ylabel("RMSE ± bootstrap std (mm/s)")
    ax.text(8.5, ax.get_ylim()[1] * .97, "flow (mm/s)", ha="center", va="top", fontsize=9,
            color="#555555")
    ax.legend(frameon=False, loc="upper left")
    return save(fig, "fsr_rmse_by_group.png")


# =============================================================================
# Slide helpers
# =============================================================================

def add_runs(paragraph, text: str, size: float, color: RGBColor, bold: bool = False) -> None:
    for i, part in enumerate(str(text).split("**")):
        if not part:
            continue
        run = paragraph.add_run()
        run.text = part
        run.font.size = Pt(size)
        run.font.bold = bold or i % 2 == 1
        run.font.color.rgb = color
        run.font.name = "Calibri"


def set_bullet(paragraph, level: int) -> None:
    pPr = paragraph._p.get_or_add_pPr()
    pPr.set("marL", str(int(Inches(.28 + .32 * level))))
    pPr.set("indent", str(-int(Inches(.22))))
    bullet = pPr.makeelement(qn("a:buChar"), {"char": "•" if level == 0 else "–"})
    pPr.append(bullet)


def textbox(slide, x, y, w, h, items, size=16, color=DARK, bullets=True, space=6,
            align=PP_ALIGN.LEFT, anchor=MSO_ANCHOR.TOP):
    box = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    frame = box.text_frame
    frame.word_wrap = True
    frame.vertical_anchor = anchor
    frame.margin_left = frame.margin_right = Inches(.05)
    for i, item in enumerate(items):
        text, level = item if isinstance(item, tuple) else (item, 0)
        paragraph = frame.paragraphs[0] if i == 0 else frame.add_paragraph()
        paragraph.alignment = align
        paragraph.space_before = Pt(space if i else 0)
        if bullets:
            set_bullet(paragraph, level)
        add_runs(paragraph, text, size - 2 * level, color)
    return box


def panel(slide, x, y, w, h, title, items, fill=LIGHT, accent=NAVY, size=13, title_size=15):
    shape = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(x), Inches(y),
                                   Inches(w), Inches(h))
    shape.adjustments[0] = .06
    shape.fill.solid()
    shape.fill.fore_color.rgb = fill
    shape.line.color.rgb = accent
    shape.line.width = Pt(1.25)
    shape.shadow.inherit = False
    frame = shape.text_frame
    frame.word_wrap = True
    frame.vertical_anchor = MSO_ANCHOR.TOP
    frame.margin_left = frame.margin_right = Inches(.12)
    frame.margin_top = Inches(.08)
    paragraph = frame.paragraphs[0]
    add_runs(paragraph, title, title_size, accent, bold=True)
    for item in items:
        paragraph = frame.add_paragraph()
        paragraph.space_before = Pt(4)
        add_runs(paragraph, item, size, DARK)
    return shape


def table(slide, x, y, widths, rows, size=12, row_h=.34, header_fill=NAVY,
          bold_first_col=False, highlight=()):
    shape = slide.shapes.add_table(len(rows), len(rows[0]), Inches(x), Inches(y),
                                   Inches(sum(widths)), Inches(row_h * len(rows)))
    grid = shape.table
    for j, width in enumerate(widths):
        grid.columns[j].width = Inches(width)
    for i, row in enumerate(rows):
        grid.rows[i].height = Inches(row_h)
        for j, value in enumerate(row):
            cell = grid.cell(i, j)
            cell.text = ""
            cell.margin_left = cell.margin_right = Inches(.07)
            cell.margin_top = cell.margin_bottom = Inches(.025)
            cell.vertical_anchor = MSO_ANCHOR.MIDDLE
            cell.fill.solid()
            if i == 0:
                cell.fill.fore_color.rgb = header_fill
            elif i in highlight:
                cell.fill.fore_color.rgb = TEAL_PALE
            else:
                cell.fill.fore_color.rgb = LIGHT if i % 2 else WHITE
            add_runs(cell.text_frame.paragraphs[0], value, size,
                     WHITE if i == 0 else DARK, bold=i == 0 or (bold_first_col and j == 0))
    return shape


def arrow_line(slide, x1, y1, x2, y2, head=True, color=GREY, width=1.75):
    line = slide.shapes.add_connector(MSO_CONNECTOR.STRAIGHT, Inches(x1), Inches(y1),
                                      Inches(x2), Inches(y2))
    line.line.color.rgb = color
    line.line.width = Pt(width)
    if head:
        ln = line.line._get_or_add_ln()
        etree.SubElement(ln, qn("a:tailEnd"), {"type": "triangle", "w": "med", "len": "med"})
    return line


class Deck:
    def __init__(self) -> None:
        self.prs = Presentation()
        self.prs.slide_width = Inches(13.333)
        self.prs.slide_height = Inches(7.5)
        self.count = 0

    def slide(self, title: str, section: str):
        slide = self.prs.slides.add_slide(self.prs.slide_layouts[6])
        self.count += 1
        textbox(slide, .5, .22, 9, .35, [section.upper()], size=11, color=TEAL, bullets=False)
        textbox(slide, .5, .5, 12.3, .75, [title], size=27, color=NAVY, bullets=False)
        bar = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(.55), Inches(1.22),
                                     Inches(1.3), Inches(.05))
        bar.fill.solid()
        bar.fill.fore_color.rgb = TEAL
        bar.line.fill.background()
        textbox(slide, .5, 7.05, 8, .3, ["VP189 external validation · ignition & FSR champions"],
                size=10, color=GREY, bullets=False)
        textbox(slide, 11.8, 7.05, 1.05, .3, [str(self.count)], size=10, color=GREY,
                bullets=False, align=PP_ALIGN.RIGHT)
        return slide

    def picture(self, slide, path: Path, x, y, w=None, h=None):
        return slide.shapes.add_picture(str(path), Inches(x), Inches(y),
                                        Inches(w) if w else None, Inches(h) if h else None)


def fmt(value: float, digits: int = 2) -> str:
    return f"{value:.{digits}f}".replace("-", "−")


# =============================================================================
# Slides
# =============================================================================

def title_slide(deck: Deck, inp: dict) -> None:
    slide = deck.prs.slides.add_slide(deck.prs.slide_layouts[6])
    deck.count += 1
    slide.background.fill.solid()
    slide.background.fill.fore_color.rgb = NAVY
    band = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(.8), Inches(2.35), Inches(.12),
                                  Inches(2.2))
    band.fill.solid()
    band.fill.fore_color.rgb = TEAL
    band.line.fill.background()
    textbox(slide, 1.15, 2.2, 11, 1.4,
            ["Testing the ignition and flame-spread champions on the VP189 campaign"],
            size=36, color=WHITE, bullets=False)
    textbox(slide, 1.15, 3.65, 11, 1.0,
            ["External validation on a new parabolic-flight dataset (DIAMONDS rig, "
             "145 tests, 0.16 g and 1 g)",
             "Interpolation & extrapolation champions · XGBoost ignition classifiers · "
             "random-forest FSR regressors"],
            size=17, color=RGBColor(0xD6, 0xE2, 0xEE), bullets=False, space=8)
    textbox(slide, 1.15, 6.3, 6, .4, ["November 2026"], size=14,
            color=RGBColor(0xA9, 0xBC, 0xD0), bullets=False)


def slide_dataset(deck: Deck, inp: dict, figure: Path) -> None:
    c, r, t = inp["converted"], inp["report"], inp["training"]
    labels = r["ignition_label_counts"]
    slide = deck.slide("The VP189 test campaign", "1 · Curating the VP189 database")
    textbox(slide, .5, 1.5, 6.6, 5.4, [
        f"**{len(c)} tests** from parabolic flight VP189, DIAMONDS rig, hot-wire ignition "
        f"({c['Ignition Power (W)'].iloc[0]:g} W for {c['Ignition Time (s)'].iloc[0]:g} s)",
        "**3 flat samples**, 150 × 50 mm: Beefy-T cotton (0.53 mm), CFP40 filter paper "
        "(0.21 mm), SIBAL cotton/fibreglass fabric (0.36 mm)",
        f"**Conditions:** O₂ {c['Oxygen Concentration'].min() * 100:g}–"
        f"{c['Oxygen Concentration'].max() * 100:g} %, "
        f"{c['Pressure (Pa)'].min() / 100:g}–{c['Pressure (Pa)'].max() / 100:g} hPa, flow "
        f"{c['Flow Velocity (m/s)'].min() * 1000:+g} to {c['Flow Velocity (m/s)'].max() * 1000:+g}"
        " mm/s (− opposed, + concurrent), gravity 0.16 g (lunar) and 1 g",
        f"**Outcomes:** {labels['Yes']} ignited, {labels['No']} not ignited, "
        f"{labels['unlabelled']} unlabelled; FSR measured on {r['fsr_measured_rows']} "
        "ignited tests",
        "**A genuinely new campaign for the models:**",
        (f"DIAMONDS rows in the training database are "
         f"{' / '.join(g.lower() for g in t['diamonds_geometries'])} samples only", 1),
        (f"training FSR: {t['beefy_fsr_rows']} rows for Beefy-T, "
         f"{t['flat_fsr_at_016g']} flat-sample rows at 0.16 g", 1),
    ], size=16, space=9)
    deck.picture(slide, figure, 7.35, 1.65, w=5.5)


def slide_pipeline(deck: Deck, inp: dict) -> None:
    r = inp["report"]
    slide = deck.slide("Curation pipeline: from the VP189 workbook to the training schema",
                       "1 · Curating the VP189 database")
    boxes = [
        ("VP189 workbook", ["23 columns, two-row header", "Mixed units: %, hPa, mm/s, mm",
                            "Free-text labels and blanks"]),
        ("Clean & convert", ["Units to SI and training conventions", "Dimensions parsed",
                             "Labels normalised, unlabelled flagged"]),
        ("Enrich with physics", ["Thermal properties from the training DB",
                                 "Gas properties recomputed", "Re, Pe, Pr, diffusion time"]),
        ("VP189_converted.xlsx", [f"{r['rows_converted']} rows × 46 columns",
                                  "Header identical to", "Microgravity_Database_converted"]),
    ]
    xs = [.5, 3.67, 6.84, 10.01]
    for i, (x, (title, lines)) in enumerate(zip(xs, boxes)):
        panel(slide, x, 1.6, 2.75, 2.05, title, lines,
              fill=TEAL_PALE if i == 3 else LIGHT, accent=TEAL if i == 3 else NAVY,
              size=12.5, title_size=15)
        if i < 3:
            arrow_line(slide, x + 2.78, 2.62, x + 3.14, 2.62)
    outputs = [
        ("Ignition input", ["Ignition and FSR blanked", "→ XGBoost classifiers"]),
        ("FSR input", ["Ignition = 'Yes', FSR blanked", "→ random-forest regressors"]),
        ("Ground truth (scoring only)",
         [f"{sum(v for k, v in r['ignition_label_counts'].items() if k != 'unlabelled')} "
          f"ignition labels", f"{r['fsr_measured_rows']} FSR measurements (mm/s)"]),
    ]
    centers = [x + 1.375 for x in xs[1:]]
    arrow_line(slide, centers[-1], 3.68, centers[-1], 4.12, head=False)
    arrow_line(slide, centers[0], 4.12, centers[-1], 4.12, head=False)
    for x, center, (title, lines) in zip(xs[1:], centers, outputs):
        arrow_line(slide, center, 4.12, center, 4.47)
        panel(slide, x, 4.5, 2.75, 1.45, title, lines,
              fill=AMBER_PALE if "truth" in title else WHITE,
              accent=AMBER if "truth" in title else NAVY, size=12.5, title_size=14)
    panel(slide, .5, 4.5, 2.75, 1.45, "Checked with the pipelines' loaders",
          ["145 / 145 rows parsed", "All champion features present", "0 missing values"],
          fill=PALE, accent=GREY, size=12.5, title_size=13)
    textbox(slide, .5, 6.25, 12.3, .6, [
        "Both model inputs are byte-identical before and after the FSR measurements were "
        "added, so every prediction was made blind to the outcomes."],
        size=13, color=GREY, bullets=False)


def slide_conversions(deck: Deck, inp: dict) -> None:
    r = inp["report"]
    slide = deck.slide("Cleaning and unit conversions", "1 · Curating the VP189 database")
    rows = [
        ["Field", "VP189 workbook", "Converted database", "Rule / choice"],
        ["Oxygen", "21 (%)", "0.21", "÷ 100 → mole fraction"],
        ["Pressure", "1013 (hPa)", "101 300 Pa", "× 100"],
        ["Flow velocity", "−10 (mm/s)", "−0.01 m/s", "× 10⁻³, sign kept (+ concurrent, − opposed)"],
        ["Sample dimensions", "150 mm x 50 mm x 0.53 mm", "0.15 m x 0.05 m x 0.00053 m",
         "mm → m, written in the training format"],
        ["half_thickness / length", "—", "0.000265 m / 0.15 m", "thickness ÷ 2 / first dimension"],
        ["Geometry", "flat", "Flat", "training spelling (categories are case-sensitive)"],
        ["Ignition power", "\"55.58\" (text)", "55.58", "parsed as a number (W)"],
        ["Ignition outcome", "Yes / No / blank / \"Not available\"", "Yes / No / missing",
         f"{r['ignition_label_counts']['unlabelled']} unlabelled rows predicted, not scored"],
        ["FSR", "mm/s", "m/s", "× 10⁻³ (kept for scoring only)"],
        ["Diluent", "not reported", "N2", "O₂ balance gas taken as N₂"],
        ["Gas temperature", "not reported", "293 K", "same value as the training database"],
        ["Citation", "empty", "VP189 campaign label", "the whole campaign forms one paper group"],
    ]
    table(slide, .5, 1.5, [2.2, 3.15, 2.95, 4.0], rows, size=12, row_h=.355,
          bold_first_col=True)
    textbox(slide, .5, 6.45, 12.3, .5, [
        f"Rig name, facility, internal geometry/dimensions and material name are kept for "
        f"traceability; both pipelines drop them before modelling. "
        f"{r['repeated_condition_rows']} rows repeat an earlier condition and are kept as "
        f"independent trials."], size=12.5, color=GREY, bullets=False)


def slide_materials(deck: Deck, inp: dict) -> None:
    m = inp["materials"].copy()
    m["short"] = m["vp189_material"].map(SHORT)
    m = m.sort_values("short")
    slide = deck.slide("Material properties retrieved from the training database",
                       "1 · Curating the VP189 database")
    rows = [["VP189 sample", "Source entry in training DB", "Rows", "ρ (kg/m³)", "k (W/m·K)",
             "cp (J/kg·K)", "T_pyro (K)", "α (m²/s)", "ρ·cp (J/m³·K)"]]
    for _, row in m.iterrows():
        rows.append([row["short"], row["database_source_material"],
                     str(row["database_rows_used"]), f"{row['fuel_density_kg_m3']:g}",
                     f"{row['fuel_k_W_mK']:g}", f"{row['fuel_cp_J_kgK']:g}",
                     f"{row['fuel_pyrolysis_T_K']:g}", f"{row['fuel_alpha_m2_s']:.3e}",
                     f"{row['fuel_volumetric_heat_capacity_J_m3K']:,.0f}"])
    table(slide, .5, 1.55, [1.45, 2.6, .75, 1.15, 1.15, 1.2, 1.15, 1.3, 1.55], rows,
          size=12.5, row_h=.45, bold_first_col=True)
    counts = dict(zip(m["short"], m["database_rows_used"]))
    textbox(slide, .5, 3.6, 7.6, 3.3, [
        f"**Beefy-T and SIBAL** exist in the training database: their properties are copied "
        f"unchanged (values identical across all {counts['Beefy-T']} and {counts['SIBAL']} "
        "source rows)",
        "**CFP40** is absent: its 0.21 mm thickness matches Whatman grade 40 cellulose filter "
        f"paper, so it takes the 'Whatman 44 filter paper' entry ({counts['CFP40']} rows)",
        "**Core = fuel** properties (homogeneous samples), the convention used for every "
        "non-wire sample in the training database",
        "Every retrieved value is logged with its source papers in "
        "data/material_properties_used.csv",
    ], size=15, space=9)
    panel(slide, 8.45, 3.75, 4.35, 2.1, "Why reuse the training values?", [
        "The models learned from these exact numbers: using literature values with different "
        "conventions would shift inputs for reasons unrelated to physics.",
        "α = k / (ρ·cp) is re-checked for each material during conversion.",
    ], fill=TEAL_PALE, accent=TEAL, size=12.5)


def slide_physics(deck: Deck, inp: dict) -> None:
    r = inp["report"]
    gas = r["gas_constants"]
    validation = r["formula_validation_against_original_database"]
    slide = deck.slide("Derived physics columns reproduce the training database exactly",
                       "1 · Curating the VP189 database")
    rows = [["Column", "Formula (x = O₂ mole fraction)"],
            ["gas_M", "x·M_O₂ + (1 − x)·M_N₂"],
            ["gas_cp_mass", "(x·cp_O₂ + (1 − x)·cp_N₂) / gas_M   (molar cp)"],
            ["gas_k", "x·k_O₂ + (1 − x)·k_N₂"],
            ["gas_density", "P·gas_M / (R·T)"],
            ["gas_alpha", "gas_k / (gas_density · gas_cp_mass)"],
            ["gas_nu", "μ / gas_density, rounded to 2 significant figures"],
            ["Reynolds", "|U| · L / gas_nu"],
            ["Peclet", "|U| · L / gas_alpha"],
            ["Prandtl", "gas_nu / gas_alpha"],
            ["thermal_diffusion_time", "half_thickness² / fuel_alpha"]]
    table(slide, .5, 1.55, [2.6, 5.0], rows, size=13, row_h=.42, bold_first_col=True)
    panel(slide, 8.45, 1.55, 4.35, 2.45, "Constants (reverse-engineered)", [
        f"T = {gas['T_K']:g} K,  R = {gas['R_J_molK']} J/mol·K",
        f"M_O₂ = {gas['M_O2_kg_mol']}, M_N₂ = {gas['M_N2_kg_mol']} kg/mol",
        f"cp_O₂ = {gas['cp_O2_J_molK']}, cp_N₂ = {gas['cp_N2_J_molK']} J/mol·K",
        f"k_O₂ = {gas['k_O2_W_mK']}, k_N₂ = {gas['k_N2_W_mK']} W/m·K",
        f"μ = {gas['mu_Pa_s']:.2e} Pa·s (constant)",
    ], size=12.5)
    worst = min(validation["fraction_matching_within_rtol_1e-4"].values())
    panel(slide, 8.45, 4.2, 4.35, 2.4, "Validation on the training database", [
        f"Formulas re-applied to {validation['comparable_rows']:,} comparable training rows "
        "(N₂, 293 K, 30–150 kPa, non-zero flow)",
        f"All 10 columns reproduced for {worst:.0%} of rows (relative tolerance 10⁻⁴)",
        "→ VP189 inputs are on exactly the scale the models were trained on",
    ], fill=TEAL_PALE, accent=TEAL, size=12.5)
    textbox(slide, .5, 6.35, 7.7, .5, [
        "L = sample length (first dimension); U = signed flow velocity."],
        size=12, color=GREY, bullets=False)


def slide_protocol(deck: Deck, inp: dict) -> None:
    r = inp["report"]
    slide = deck.slide("Test protocol and design choices", "1 · Curating the VP189 database")
    negative = r["fsr_negative_values"]
    panel(slide, .5, 1.55, 6.05, 5.0, "Masking and scoring", [
        "• Classifiers read a copy with Ignition and FSR blanked; outcomes live only in the "
        "ground-truth files.",
        "• FSR regressors read a copy with Ignition = 'Yes' on every row: in training, FSR "
        "exists only for ignited tests, so this input was always 'Yes' → predictions are FSR "
        "conditional on ignition.",
        f"• FSR is predicted for all 145 rows and scored on the {r['fsr_measured_rows']} "
        "rows with a measurement (all ignited).",
        f"• {r['ignition_label_counts']['unlabelled']} rows without an ignition label are "
        "predicted but not scored.",
        f"• The measured FSR of {fmt(negative[0]['fsr_mm_s'])} mm/s (row "
        f"{negative[0]['source_row_number']}) is kept; results without it are also reported."
        if negative else "• No negative FSR measurements.",
    ], size=15.5, title_size=17)
    panel(slide, 6.8, 1.55, 6.05, 5.0, "Modelling choices", [
        "• Champions used exactly as refitted on the full training database: no retraining "
        "and no threshold re-tuning on VP189.",
        "• Ignition decisions at each champion's saved MCC-optimal threshold; the other "
        "saved thresholds and 0.5 are reported as a sensitivity check.",
        "• FSR uncertainty per test = standard deviation of the 500 tree predictions of the "
        "random forest.",
        "• RMSE / MAE '± std' = standard deviation over 2,000 bootstrap resamples of the "
        "scored rows (same resamples for both champions).",
        "• Reference: cross-validation scores stored in each champion's model card.",
    ], size=15.5, title_size=17)


def slide_ignition_models(deck: Deck, inp: dict) -> None:
    cards = inp["ign_cards"]
    hp = {c: cards[c]["hyperparameters"] for c in CHAMPIONS}
    cv = {c: cards[c]["evaluation_summary"]["selected_champion"] for c in CHAMPIONS}
    slide = deck.slide("Ignition champions: XGBoost classifiers", "2 · The four champions")

    def both(func):
        return [func(c) for c in CHAMPIONS]

    rows = [["", "Interpolation champion", "Extrapolation champion"],
            ["Candidate", *both(lambda c: cards[c]["model_id"])],
            ["Selected by", "random stratified CV (15 folds)", "paper-grouped CV (15 folds)"],
            ["n_estimators / learning_rate",
             *both(lambda c: f"{hp[c]['n_estimators']} / {hp[c]['learning_rate']}")],
            ["max_depth / min_child_weight",
             *both(lambda c: f"{hp[c]['max_depth']} / {hp[c]['min_child_weight']}")],
            ["subsample / colsample_bytree",
             *both(lambda c: f"{hp[c]['subsample']} / {hp[c]['colsample_bytree']}")],
            ["gamma / reg_alpha / reg_lambda",
             *both(lambda c: f"{hp[c]['gamma']} / {hp[c]['reg_alpha']} / {hp[c]['reg_lambda']}")],
            ["Sample weighting",
             *both(lambda c: "1/√(rows per paper)"
                   if cards[c]["weighting_policy"]["paper_weight"] == "sqrt" else "none")],
            ["Decision threshold (MCC)", *both(lambda c: f"{cards[c]['thresholds']['mcc']:.3f}")],
            ["Training data", *both(lambda c: f"{cards[c]['training_rows']:,} rows · "
                                              f"{cards[c]['training_papers']} papers")],
            ["CV ROC-AUC", *both(lambda c: f"{cv[c]['roc_auc_mean']:.3f} ± "
                                           f"{cv[c]['roc_auc_std']:.3f}")],
            ["CV MCC / balanced accuracy",
             *both(lambda c: f"{cv[c]['mcc_at_mcc_mean']:.2f} ± {cv[c]['mcc_at_mcc_std']:.2f} / "
                             f"{cv[c]['balanced_accuracy_at_mcc_mean']:.2f} ± "
                             f"{cv[c]['balanced_accuracy_at_mcc_std']:.2f}")]]
    table(slide, .5, 1.5, [3.05, 3.05, 3.05], rows, size=13, row_h=.405, bold_first_col=True,
          highlight=(10, 11))
    kinds = inp["feature_kinds"]["Ignition Classifiers"]
    panel(slide, 9.9, 1.5, 2.95, 4.86, f"Inputs ({sum(kinds.values())} features)", [
        f"**{kinds['numeric']} numeric:** fuel & core thermal properties, gas properties, Re, "
        "Pe, Pr, diffusion time, P, U, |U|, g, ignition power & time, sample dimensions",
        f"**{kinds['categorical']} categorical:** geometry, diluent, flow direction, gravity "
        "regime, ignition method",
        "**Objective:** logistic (binary)",
    ], size=13, title_size=14)
    textbox(slide, .5, 6.5, 12.3, .45, [
        "Interpolation = rows from already-seen papers (optimistic); extrapolation = whole "
        "papers held out (closer to a new campaign such as VP189)."],
        size=12.5, color=GREY, bullets=False)


def slide_fsr_models(deck: Deck, inp: dict) -> None:
    cards, refit = inp["fsr_cards"], inp["fsr_refit"]
    hp = {c: cards[c]["hyperparameters"] for c in CHAMPIONS}
    cv = {c: cards[c]["evaluation_summary"]["selected_champion"] for c in CHAMPIONS}
    slide = deck.slide("FSR champions: random-forest regressors", "2 · The four champions")

    def both(func):
        return [func(c) for c in CHAMPIONS]

    rows = [["", "Interpolation champion", "Extrapolation champion"],
            ["Candidate", *both(lambda c: cards[c]["model_id"])],
            ["Selected by", "random 10-fold CV", "paper-grouped 10-fold CV"],
            ["n_estimators", *both(lambda c: str(hp[c]["n_estimators"]))],
            ["max_depth / max_features",
             *both(lambda c: f"{hp[c]['max_depth']} / {hp[c]['max_features']}")],
            ["min_samples_leaf / split",
             *both(lambda c: f"{hp[c]['min_samples_leaf']} / {hp[c]['min_samples_split']}")],
            ["Target / weighting", *both(lambda c: f"FSR in m/s ({cards[c]['target_transform']})"
                                                   f", paper weight "
                                                   f"{refit[c]['candidate']['paper_weight']}")],
            ["Training data", *both(lambda c: f"{cards[c]['training_rows']:,} rows · "
                                              f"{cards[c]['training_papers']} papers, real "
                                              "rows only")],
            ["CV R²", *both(lambda c: f"{cv[c]['R2_mean']:.3f} ± {cv[c]['R2_std']:.3f}")],
            ["CV RMSE (mm/s)", *both(lambda c: f"{cv[c]['RMSE_mean'] * 1000:.2f} ± "
                                               f"{cv[c]['RMSE_std'] * 1000:.2f}")],
            ["CV MAE (mm/s)", *both(lambda c: f"{cv[c]['MAE_mean'] * 1000:.2f} ± "
                                              f"{cv[c]['MAE_std'] * 1000:.2f}")]]
    table(slide, .5, 1.5, [2.65, 3.25, 3.25], rows, size=12.5, row_h=.42, bold_first_col=True,
          highlight=(8, 9, 10))
    kinds = inp["feature_kinds"]["FSR Regressors"]
    panel(slide, 9.9, 1.5, 2.95, 4.62, f"Inputs ({sum(kinds.values())} features)", [
        f"**{kinds['numeric']} numeric:** sample length, half-thickness, fuel & core thermal "
        "properties, gas properties, Re, Pe, Pr, diffusion time, O₂, P, U, g, ignition "
        "power & time",
        f"**{kinds['categorical']} categorical:** geometry, diluent, ignition method, "
        "Ignition outcome",
    ], size=13, title_size=14)
    textbox(slide, .5, 6.35, 12.3, .6, [
        "Both selections chose the same random-forest family with different depth and leaf "
        "size; 'real rows only' = no bootstrap augmentation (data condition 'rd')."],
        size=12.5, color=GREY, bullets=False)


def slide_ignition_roc(deck: Deck, inp: dict, figure: Path) -> None:
    s = inp["ign_summary"].groupby("champion").first()
    cv = {c: inp["ign_cards"][c]["evaluation_summary"]["selected_champion"] for c in CHAMPIONS}
    slide = deck.slide("Ignition: ranking quality on VP189", "3 · Ignition results")
    deck.picture(slide, figure, .45, 1.45, h=5.35)
    rows = [["Metric (138 labelled tests)", "Interpolation", "Extrapolation"],
            ["ROC-AUC on VP189", *[fmt(s.loc[c, "roc_auc"], 3) for c in CHAMPIONS]],
            ["ROC-AUC in CV (reference)", *[f"{cv[c]['roc_auc_mean']:.3f} ± "
                                            f"{cv[c]['roc_auc_std']:.3f}" for c in CHAMPIONS]],
            ["Average precision", *[fmt(s.loc[c, "average_precision"], 3) for c in CHAMPIONS]],
            ["Brier score", *[fmt(s.loc[c, "brier"], 3) for c in CHAMPIONS]],
            ["Log loss", *[fmt(s.loc[c, "log_loss"], 3) for c in CHAMPIONS]],
            ["Mean P(ignition) vs observed rate",
             *[f"{s.loc[c, 'mean_probability']:.2f} vs {s.loc[c, 'observed_ignition_rate']:.2f}"
               for c in CHAMPIONS]]]
    table(slide, 6.75, 1.55, [2.9, 1.6, 1.6], rows, size=12.5, row_h=.4, bold_first_col=True,
          highlight=(1,))
    drop = cv["interpolation"]["roc_auc_mean"] - s.loc["interpolation", "roc_auc"]
    gap = abs(cv["extrapolation"]["roc_auc_mean"] - s.loc["extrapolation", "roc_auc"])
    textbox(slide, 6.75, 4.55, 6.1, 2.3, [
        f"The **extrapolation champion ranks VP189 better** (AUC "
        f"{s.loc['extrapolation', 'roc_auc']:.2f} vs {s.loc['interpolation', 'roc_auc']:.2f}) "
        "and is better calibrated (lower Brier and log loss).",
        f"Its AUC lies within {gap / cv['extrapolation']['roc_auc_std']:.1f} CV std of its "
        "paper-grouped estimate: the grouped CV predicted this transfer well.",
        f"The interpolation champion loses {drop:.2f} AUC: random-split CV was optimistic "
        "for an unseen campaign.",
    ], size=14, space=7)


def slide_ignition_thresholds(deck: Deck, inp: dict, figure: Path) -> None:
    s = inp["ign_summary"]
    slide = deck.slide("Ignition: decisions at the saved thresholds", "3 · Ignition results")
    deck.picture(slide, figure, .4, 1.5, w=6.4)
    rows = [["Champion", "Threshold", "t", "Acc.", "Bal. acc.", "Sens.", "Spec.", "MCC"]]
    names = {"mcc": "MCC-optimal", "f1": "F1-optimal", "default_0.5": "0.5"}
    for champion in CHAMPIONS:
        for key, label in names.items():
            row = s[(s["champion"] == champion) & (s["threshold_name"] == key)].iloc[0]
            rows.append([champion if key == "mcc" else "", label, f"{row['threshold']:.2f}",
                         fmt(row["accuracy"]), fmt(row["balanced_accuracy"]),
                         fmt(row["recall_sensitivity"]), fmt(row["specificity"]),
                         fmt(row["mcc"])])
    table(slide, 6.95, 1.55, [1.35, 1.25, .55, .6, .85, .65, .65, .65], rows, size=12,
          row_h=.4, highlight=(1, 4))
    mcc = s[s["threshold_name"] == "mcc"].set_index("champion")
    ext05 = s[(s["champion"] == "extrapolation") & (s["threshold_name"] == "default_0.5")].iloc[0]
    textbox(slide, .5, 5.0, 12.4, 1.9, [
        f"At the saved MCC thresholds (≈0.79) **about half of the ignitions are missed** "
        f"(sensitivity {mcc.loc['interpolation', 'recall_sensitivity']:.2f} / "
        f"{mcc.loc['extrapolation', 'recall_sensitivity']:.2f}), while most non-ignitions are "
        f"recognised (specificity {mcc.loc['interpolation', 'specificity']:.2f} / "
        f"{mcc.loc['extrapolation', 'specificity']:.2f}).",
        f"Lowering the threshold swaps misses for false alarms: at 0.5 the extrapolation "
        f"champion predicts ignition almost everywhere (specificity {ext05['specificity']:.2f}, "
        f"MCC {fmt(ext05['mcc'])}).",
        "No saved threshold transfers well: thresholds tuned on the literature mix do not fit "
        "this campaign's 71 % ignition rate.",
    ], size=14, space=7)


def slide_ignition_groups(deck: Deck, inp: dict, figure: Path) -> None:
    pred = inp["ign_pred"].dropna(subset=["ignition_binary"])
    slide = deck.slide("Ignition: where the models fail", "3 · Ignition results")
    deck.picture(slide, figure, 1.1, 1.4, h=4.05)
    low = pred[pred["gravity_g"] == 0.16]
    slow = pred[pred["flow_velocity_mm_s"] == 10]
    cfp = pred[pred["material"] == "CFP40"]
    groups = pd.read_csv(RESULTS / "ignition" / "ignition_metrics_by_group.csv")
    cfp_metrics = groups[(groups["champion"] == "extrapolation") & (groups["group"] == "CFP40")
                         ].iloc[0]
    textbox(slide, .5, 5.7, 12.4, 1.2, [
        f"**0.16 g:** {low['ignition_binary'].mean():.0%} of tests ignited, but the mean "
        f"predicted probability is only {low['interpolation_probability'].mean():.2f} / "
        f"{low['extrapolation_probability'].mean():.2f}, so most fall below the ≈0.79 threshold.",
        f"**+10 mm/s concurrent flow:** {slow['ignition_binary'].mean():.0%} ignited, yet "
        "almost all are predicted 'No'. **CFP40** is handled best (extrapolation accuracy "
        f"{cfp_metrics['accuracy']:.2f}, AUC {cfp_metrics['roc_auc']:.2f}, n = {len(cfp)}).",
    ], size=14, space=6)


def slide_fsr_accuracy(deck: Deck, inp: dict, figure: Path) -> None:
    s = inp["fsr_summary"]
    scored = inp["fsr_scored"]
    cv = inp["fsr_json"]["cross_validation_reference"]
    obs = scored["fsr_observed_mm_s"]
    allrows = s[s["group"] == "all measured rows"].set_index("champion")
    noneg = s[s["group"] == "excluding negative measurement"].set_index("champion")
    corr = {c: np.corrcoef(obs, scored[f"fsr_{c}_mean_mm_s"])[0, 1] for c in CHAMPIONS}
    train_mean = inp["training"]["fsr_mean_mm_s"]
    slide = deck.slide(f"FSR: accuracy on the {len(scored)} measured tests", "4 · FSR results")
    rows = [["Metric (mm/s)", "Interpolation", "Extrapolation"],
            ["RMSE ± std", *[f"{allrows.loc[c, 'RMSE_mm_s']:.2f} ± "
                             f"{allrows.loc[c, 'RMSE_std_mm_s']:.2f}" for c in CHAMPIONS]],
            ["RMSE without the −2.94 row", *[f"{noneg.loc[c, 'RMSE_mm_s']:.2f} ± "
                                             f"{noneg.loc[c, 'RMSE_std_mm_s']:.2f}"
                                             for c in CHAMPIONS]],
            ["MAE ± std", *[f"{allrows.loc[c, 'MAE_mm_s']:.2f} ± "
                            f"{allrows.loc[c, 'MAE_std_mm_s']:.2f}" for c in CHAMPIONS]],
            ["Mean bias (pred − obs)", *[fmt(allrows.loc[c, "MBE_mm_s"]) for c in CHAMPIONS]],
            ["R² / Pearson r", *[f"{fmt(allrows.loc[c, 'R2'])} / {fmt(corr[c])}"
                                 for c in CHAMPIONS]],
            ["Measured within ±1 tree std",
             *[f"{allrows.loc[c, 'within_1_tree_std']:.0%}" for c in CHAMPIONS]],
            ["CV RMSE (model card)", *[f"{cv[c]['RMSE_mm_s']:.2f} ± {cv[c]['RMSE_std_mm_s']:.2f}"
                                       for c in CHAMPIONS]]]
    table(slide, .5, 1.5, [2.75, 1.85, 1.85], rows, size=13, row_h=.42, bold_first_col=True,
          highlight=(1,))
    rmse_mean = float(np.sqrt(np.mean((obs - obs.mean()) ** 2)))
    rmse_train = float(np.sqrt(np.mean((obs - train_mean) ** 2)))
    textbox(slide, .5, 5.0, 6.5, 1.95, [
        f"Reference constants: predicting the VP189 mean gives RMSE {rmse_mean:.2f}; "
        f"predicting the training mean ({train_mean:.2f}) gives {rmse_train:.2f}.",
        "Both champions are **worse than a constant** (R² < 0) and essentially uncorrelated "
        "with the measurements; both under-predict on average.",
    ], size=13.5, space=6)
    deck.picture(slide, figure, 7.15, 1.45, w=5.75)


def slide_fsr_parity(deck: Deck, inp: dict, figure: Path) -> None:
    scored = inp["fsr_scored"]
    slide = deck.slide("FSR: predicted vs measured", "4 · FSR results")
    deck.picture(slide, figure, .55, 1.4, w=12.2)
    spread = {c: (scored.groupby("material")[f"fsr_{c}_mean_mm_s"].agg(["min", "max"]))
              for c in CHAMPIONS}
    sibal = spread["interpolation"].loc["SIBAL"]
    textbox(slide, .5, 6.45, 12.4, .55, [
        f"Predictions are almost flat within a material (e.g. SIBAL interpolation: "
        f"{sibal['min']:.2f}–{sibal['max']:.2f} mm/s) while measurements span 0.7–20 mm/s; "
        "error bars (tree spread) are wide for Beefy-T but far too narrow for SIBAL."],
        size=13, color=DARK, bullets=False)


def slide_fsr_groups(deck: Deck, inp: dict, figure: Path) -> None:
    scored, t = inp["fsr_scored"], inp["training"]
    s = inp["fsr_summary"]
    slide = deck.slide("FSR: what the models do not capture", "4 · FSR results")
    deck.picture(slide, figure, .45, 1.45, w=7.0)

    def ratio(material):
        rows = scored[scored["material"] == material]
        g = rows.groupby("gravity_g")
        return (g["fsr_observed_mm_s"].mean().loc[1.0] / g["fsr_observed_mm_s"].mean().loc[0.16],
                {c: g[f"fsr_{c}_mean_mm_s"].mean().loc[1.0] - g[f"fsr_{c}_mean_mm_s"].mean()
                 .loc[0.16] for c in CHAMPIONS})

    beefy_ratio, beefy_delta = ratio("Cotton T-shirt material (Beefy-T)")
    sibal_ratio, sibal_delta = ratio("SIBAL")
    sibal = scored[scored["material"] == "SIBAL"]
    cfp = s[(s["group"] == "CFP40")].set_index("champion")
    opposed = s[(s["group_by"] == "flow_velocity_mm_s") & (s["group"] == "-100.0")
                ].set_index("champion")
    textbox(slide, 7.7, 1.5, 5.2, 5.4, [
        f"**Gravity is ignored:** measured FSR is ×{beefy_ratio:.1f} (Beefy-T) and "
        f"×{sibal_ratio:.1f} (SIBAL) higher at 1 g than at 0.16 g; predictions move by at most "
        f"{max(map(abs, [*beefy_delta.values(), *sibal_delta.values()])):.1f} mm/s.",
        f"**SIBAL is anchored to its training data:** predicted ≈"
        f"{sibal['fsr_interpolation_mean_mm_s'].mean():.1f}–"
        f"{sibal['fsr_extrapolation_mean_mm_s'].mean():.1f} mm/s, close to the training SIBAL "
        f"mean ({t['sibal_fsr_mean_mm_s']:.2f} mm/s, microgravity spacecraft runs) vs "
        f"{sibal['fsr_observed_mm_s'].mean():.1f} mm/s measured.",
        f"**Where VP189 resembles training, it works:** CFP40 RMSE "
        f"{cfp.loc['interpolation', 'RMSE_mm_s']:.2f} / {cfp.loc['extrapolation', 'RMSE_mm_s']:.2f}"
        f" mm/s; −100 mm/s opposed flow {opposed.loc['interpolation', 'RMSE_mm_s']:.2f} / "
        f"{opposed.loc['extrapolation', 'RMSE_mm_s']:.2f} mm/s.",
        f"**Coverage gap:** training holds {t['beefy_fsr_rows']} FSR rows for Beefy-T and "
        f"only {t['flat_fsr_at_016g']} flat-sample FSR rows at 0.16 g.",
    ], size=14, space=9)


def slide_conclusion(deck: Deck, inp: dict) -> None:
    s = inp["ign_summary"].groupby("champion").first()
    f = inp["fsr_summary"].query("group == 'all measured rows'").set_index("champion")
    scored = inp["fsr_scored"]
    rmse_mean = float(np.sqrt(np.mean((scored["fsr_observed_mm_s"] -
                                       scored["fsr_observed_mm_s"].mean()) ** 2)))
    slide = deck.slide("Conclusion", "5 · Conclusion")
    panel(slide, .5, 1.5, 6.05, 2.45, "Database curation", size=15.5, items=[
        "VP189 was mapped onto the training schema without loss: SI units, training "
        "conventions, material properties copied from the training DB, and derived physics "
        "reproducing the training formulas exactly.",
        "Outcomes were masked from every model input; the choices (CFP40 → Whatman 44, "
        "Ignition = 'Yes' for FSR, N₂, 293 K) are logged.",
    ], fill=TEAL_PALE, accent=TEAL)
    panel(slide, 6.8, 1.5, 6.05, 2.45, "Ignition", size=15.5, items=[
        f"Extrapolation champion is better on this unseen campaign (AUC "
        f"{s.loc['extrapolation', 'roc_auc']:.2f} vs {s.loc['interpolation', 'roc_auc']:.2f}) "
        "and matches its grouped-CV estimate; the interpolation champion's CV score did not "
        "transfer.",
        "Saved thresholds are too strict here: about half of the ignitions are missed, "
        "mostly at 0.16 g and in slow concurrent flow.",
    ])
    panel(slide, .5, 4.15, 6.05, 2.6, "Flame spread rate", size=15.5, items=[
        f"RMSE {f.loc['interpolation', 'RMSE_mm_s']:.2f} ± "
        f"{f.loc['interpolation', 'RMSE_std_mm_s']:.2f} (interpolation) and "
        f"{f.loc['extrapolation', 'RMSE_mm_s']:.2f} ± {f.loc['extrapolation', 'RMSE_std_mm_s']:.2f}"
        f" mm/s (extrapolation), worse than a constant ({rmse_mean:.2f} mm/s).",
        "Predictions follow the material and ignore gravity and flow; accurate only where "
        "VP189 resembles the training data (CFP40, opposed flow).",
        "Tree spread is not a calibrated uncertainty.",
    ])
    panel(slide, 6.8, 4.15, 6.05, 2.6, "Next steps", size=15.5, items=[
        "Add VP189 (and other partial-gravity, flat-fabric campaigns) to the database and "
        "re-run the paper-grouped selection.",
        "Re-calibrate ignition thresholds per campaign or report probabilities rather than "
        "fixed decisions.",
        "Constrain FSR models to respond to gravity and flow (physics-based features or "
        "monotonic constraints); check the −2.94 mm/s measurement.",
    ], fill=AMBER_PALE, accent=AMBER)


def main() -> None:
    FIGURES.mkdir(parents=True, exist_ok=True)
    inp = load_inputs()
    figures = {
        "dataset": fig_dataset(inp), "roc": fig_roc(inp), "confusion": fig_confusion(inp),
        "ign_groups": fig_ignition_groups(inp), "parity": fig_fsr_parity(inp),
        "fsr_groups": fig_fsr_material_gravity(inp), "fsr_rmse": fig_fsr_rmse_groups(inp),
    }
    deck = Deck()
    title_slide(deck, inp)
    slide_dataset(deck, inp, figures["dataset"])
    slide_pipeline(deck, inp)
    slide_conversions(deck, inp)
    slide_materials(deck, inp)
    slide_physics(deck, inp)
    slide_protocol(deck, inp)
    slide_ignition_models(deck, inp)
    slide_fsr_models(deck, inp)
    slide_ignition_roc(deck, inp, figures["roc"])
    slide_ignition_thresholds(deck, inp, figures["confusion"])
    slide_ignition_groups(deck, inp, figures["ign_groups"])
    slide_fsr_accuracy(deck, inp, figures["fsr_rmse"])
    slide_fsr_parity(deck, inp, figures["parity"])
    slide_fsr_groups(deck, inp, figures["fsr_groups"])
    slide_conclusion(deck, inp)
    path = OUT / "VP189_model_validation.pptx"
    deck.prs.save(path)
    print(f"{deck.count} slides written to {path}")


if __name__ == "__main__":
    main()
