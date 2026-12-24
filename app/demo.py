"""Local demo: predicted 5-year type 2 diabetes risk from one baseline check-up.

Run notebooks 01, 03 and 04 first (they create data/split/ and data/results/), then:
    python3 app/demo.py
The app opens at http://127.0.0.1:7860 on this computer only. Do not host it or share
a public link: the model was trained on data that must stay within the project team.
"""
import sys
from pathlib import Path

import gradio as gr
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from project_utils import (CATEGORY_NAMES, CATEGORY_TITLES, NUMERIC_LABELS, final_features,
                           load_results, load_split)

results = load_results()
X_train, X_test, y_train, y_test = load_split()

MAIN_MODEL = results["main_model"]
MODEL = results["final_models"][MAIN_MODEL]
THRESHOLD = results["thresholds"][MAIN_MODEL]["F1-optimal"]
BASE_RATE = y_train.mean()
TEST = results["test_main"].loc[MAIN_MODEL]
FOUND, CASES, FLAGGED = int(TEST["TP"]), int(TEST["TP"] + TEST["FN"]), int(TEST["flagged"])

FEATURES = final_features(X_train)
NUMERIC = [c for c in FEATURES if c in NUMERIC_LABELS]
CATEGORICAL = [c for c in FEATURES if c in CATEGORY_NAMES]
GROUPS = {
    "Basic information": ["sex_male", "age"],
    "Body size": ["bmi", "waist_cm"],
    "Blood sugar": ["fpg_mgdl", "hba1c_pct"],
    "Blood fats": ["hdl_mgdl", "tc_mgdl", "tg_mgdl"],
    "Liver": ["alt", "ast", "ggt", "fatty_liver"],
    "Blood pressure": ["sbp"],
    "Lifestyle": ["ethanol_g_wk", "exercise", "smoking"],
}
assert sorted(sum(GROUPS.values(), [])) == sorted(FEATURES)
ORDER = sum(GROUPS.values(), [])

LOW = pd.Series({c: np.floor(X_train[c].min() * 10) / 10 for c in NUMERIC})
HIGH = pd.Series({c: np.ceil(X_train[c].max() * 10) / 10 for c in NUMERIC})
MEDIAN = X_train[NUMERIC].median()
DECIMALS = {c: 0 if pd.api.types.is_integer_dtype(X_train[c]) else 1 for c in NUMERIC}


def typical_example():
    values = {c: round(float(MEDIAN[c]), DECIMALS[c]) for c in NUMERIC}
    values.update({c: CATEGORY_NAMES[c][X_train[c].mode()[0]] for c in CATEGORICAL})
    return [values[c] for c in ORDER]


def higher_risk_example():
    upper = X_train[NUMERIC].quantile(0.95)
    lower = X_train[NUMERIC].quantile(0.05)
    values = {c: round(float(MEDIAN[c]), DECIMALS[c]) for c in NUMERIC}
    for c in ["age", "bmi", "waist_cm", "fpg_mgdl", "hba1c_pct", "tg_mgdl", "alt", "ggt", "sbp"]:
        values[c] = round(float(upper[c]), DECIMALS[c])
    values["hdl_mgdl"] = round(float(lower["hdl_mgdl"]), DECIMALS["hdl_mgdl"])
    values.update({"sex_male": "Male", "fatty_liver": "Yes", "exercise": "No", "smoking": "Current"})
    return [values[c] for c in ORDER]


CUTS = [0, BASE_RATE, results["thresholds"][MAIN_MODEL]["Recall ≥ 70%"], THRESHOLD, 1.0001]
BANDS = ["Low", "Slightly raised", "Raised", "High"]

PREP, LR = MODEL[:-1], MODEL[-1]
PREP_NAMES = PREP.get_feature_names_out()
TYPICAL = {c: f"{MEDIAN[c]:g}" for c in NUMERIC}
TYPICAL.update({c: CATEGORY_NAMES[c][X_train[c].mode()[0]] for c in CATEGORICAL})
TYPICAL_ROW = pd.DataFrame([{c: (MEDIAN[c] if c in NUMERIC else X_train[c].mode()[0]) if c in FEATURES else np.nan
                             for c in MODEL.feature_names_in_}])
TYPICAL_RISK = MODEL.predict_proba(TYPICAL_ROW)[0, 1]
REFERENCE = np.asarray(PREP.transform(TYPICAL_ROW))[0]


def contributions(row):
    effect = LR.coef_[0] * (np.asarray(PREP.transform(row))[0] - REFERENCE)
    by_feature = pd.Series(effect, index=PREP_NAMES)
    by_feature.index = [name.split("_")[0] if name.startswith("smoking_") else name for name in by_feature.index]
    return by_feature.groupby(level=0).sum()


def factor_rows(row, values, top=5):
    effect = contributions(row)
    effect = effect[effect.abs() >= 0.05]
    if effect.empty:
        return '<p class="muted" style="margin: 4px 0 0;">All values are close to a typical participant.</p>'
    effect = effect.reindex(effect.abs().sort_values(ascending=False).index)[:top]
    biggest = effect.abs().max()
    rows = []
    for c, e in effect.items():
        label = NUMERIC_LABELS.get(c, CATEGORY_TITLES.get(c))
        shown = CATEGORY_NAMES[c][values[c]] if c in CATEGORY_NAMES else f"{values[c]:g}"
        color, arrow = ("#e04f43", "↑ raises") if e > 0 else ("#3b82f6", "↓ lowers")
        rows.append(f"""
<tr><td style="padding: 5px 8px 5px 0;">{label}</td>
    <td style="padding: 5px 8px; white-space: nowrap;"><b>{shown}</b> <span class="muted">(typical {TYPICAL[c]})</span></td>
    <td style="padding: 5px 8px; width: 30%;"><div style="height: 10px; width: {abs(e) / biggest * 100:.0f}%;
        background: {color}; border-radius: 5px;"></div></td>
    <td style="padding: 5px 0 5px 8px; white-space: nowrap;">{arrow}</td></tr>""")
    return f'<table style="width: 100%; border-collapse: collapse; font-size: 15px;">{"".join(rows)}</table>'


def risk_scale(band):
    cells = []
    for i, name in enumerate(BANDS):
        high = "100%" if i == len(BANDS) - 1 else f"{CUTS[i + 1]:.1%}"
        here = i == band
        cells.append(f"""
<div style="flex: 1;">
  <div class="seg b{i}{' on' if here else ''}" style="height: 12px; border-radius: 6px;"></div>
  <div style="font-size: 13px; margin-top: 4px;{' font-weight: 700;' if here else ''}">{name}</div>
  <div class="muted" style="font-size: 12px;">{CUTS[i]:.1%}–{high}</div>
  <div style="font-size: 12px; font-weight: 700;">{'▲ this person' if here else '&nbsp;'}</div>
</div>""")
    return f'<div style="display: flex; gap: 4px; margin: 14px 0 16px;">{"".join(cells)}</div>'


def result_card(risk, row, values):
    band = int(np.searchsorted(CUTS, risk, side="right")) - 1
    flagged = risk >= THRESHOLD
    tone = "flag" if flagged else "calm"
    status = "Flagged as at risk" if flagged else "Not flagged"
    compare = f"{risk / BASE_RATE:.1f}×" if risk >= BASE_RATE else "Below"
    return f"""
<div class="risk-card {tone}" style="border-width: 1px 1px 1px 8px; border-style: solid; border-radius: 10px;
            padding: 18px 22px; font-size: 16px; line-height: 1.45;">
  <div class="muted" style="font-size: 14px;">Predicted risk of type 2 diabetes within 5 years</div>
  <div style="display: flex; align-items: baseline; gap: 14px; flex-wrap: wrap;">
    <span style="font-size: 44px; font-weight: 700;">{risk:.1%}</span>
    <span class="accent" style="font-size: 20px; font-weight: 700;">{BANDS[band]} risk · {status}</span>
  </div>
  <div class="muted" style="font-size: 15px;">{compare} the average risk in the study population ({BASE_RATE:.1%})</div>
  {risk_scale(band)}
  <div style="font-size: 17px; font-weight: 700; margin-bottom: 2px;">Main drivers</div>
  {factor_rows(row, values)}
  <details style="margin-top: 14px;">
    <summary style="cursor: pointer; font-weight: 600;">What do these mean?</summary>
    <ul class="muted" style="margin: 8px 0 0; padding-left: 20px; font-size: 14px;">
      <li><b>Flagged:</b> the model marks a person as at risk when their predicted risk is {THRESHOLD:.1%} or higher.</li>
      <li><b>Average risk:</b> {BASE_RATE:.1%} of the study population developed diabetes within 5 years.</li>
      <li><b>Main drivers:</b> the values that move this person's risk up (↑) or down (↓) the most, compared with a
          typical participant (median values, risk {TYPICAL_RISK:.1%}). Longer bar = bigger effect.</li>
      <li>These are patterns the model learned from the study data, <b>not proven causes</b>.</li>
    </ul>
  </details>
</div>"""


def predict(*inputs):
    values = dict(zip(ORDER, inputs))
    missing = [NUMERIC_LABELS.get(c, CATEGORY_TITLES.get(c)) for c in ORDER if values[c] in (None, "")]
    if missing:
        raise gr.Error("Please fill in: " + ", ".join(missing))
    for c in NUMERIC:
        if not LOW[c] <= values[c] <= HIGH[c]:
            raise gr.Error(f"{NUMERIC_LABELS[c]} must be between {LOW[c]:g} and {HIGH[c]:g}, "
                           "the range seen in the training data.")
    for c in CATEGORICAL:
        names_to_code = {name: code for code, name in CATEGORY_NAMES[c].items()}
        values[c] = names_to_code[values[c]]

    row = pd.DataFrame([{c: values.get(c, np.nan) for c in MODEL.feature_names_in_}])
    return result_card(MODEL.predict_proba(row)[0, 1], row, values)


def number_box(c):
    return gr.Number(label=f"{NUMERIC_LABELS[c]} ({LOW[c]:g}–{HIGH[c]:g})", value=None,
                     placeholder=f"typical: {round(float(MEDIAN[c]), DECIMALS[c]):g}",
                     minimum=float(LOW[c]), maximum=float(HIGH[c]), precision=DECIMALS[c])


def choice_box(c):
    return gr.Dropdown(list(CATEGORY_NAMES[c].values()), label=CATEGORY_TITLES[c], value=None)


CSS = """
.risk-card { background: var(--block-background-fill) !important; border-color: var(--border-color-primary) !important; }
.risk-card, .risk-card * { color: var(--body-text-color) !important; }
.risk-card .muted, .risk-card .muted * { color: var(--body-text-color-subdued) !important; }
.risk-card .muted b { color: var(--body-text-color) !important; }
.risk-card.flag { border-left-color: #d92d20 !important; }
.risk-card.calm { border-left-color: var(--body-text-color-subdued) !important; }
.risk-card.flag .accent { color: #b42318 !important; }
.dark .risk-card.flag .accent { color: #fda29b !important; }
.risk-card .seg { background: var(--border-color-primary); opacity: 0.6; }
.risk-card .seg.on { opacity: 1; }
.risk-card .seg.on.b0 { background: #93c5fd; }
.risk-card .seg.on.b1 { background: #fcd34d; }
.risk-card .seg.on.b2 { background: #fb923c; }
.risk-card .seg.on.b3 { background: #d92d20; }
"""


with gr.Blocks(title="5-year diabetes risk demo") as demo:
    gr.Markdown(
        "# Early Prediction of Type 2 Diabetes: demo\n"
        f"Enter the results of one baseline check-up, or click an example below. The **{MAIN_MODEL}** "
        "model predicts the risk of developing type 2 diabetes within 5 years.\n\n"
        "> ⚠️ **Class project demo, not a medical tool.** Only valid for adults like the NAGALA study "
        "population (Gifu, Japan) without diabetes at the check-up."
    )
    with gr.Accordion("How accurate is this model?", open=False):
        gr.Markdown(
            f"We tested the model on **{len(y_test):,} people it had never seen**. "
            f"Within 5 years, **{CASES}** of them developed diabetes.\n\n"
            f"- The model flagged **{FLAGGED}** people as at risk.\n"
            f"- **{FOUND}** of those {FLAGGED} really developed diabetes (*true positives*). "
            f"The other {FLAGGED - FOUND} were false alarms (*false positives*).\n"
            f"- It missed **{CASES - FOUND}** of the {CASES} people who developed diabetes (*false negatives*).\n\n"
            "| Key word | Meaning | This model |\n|---|---|---|\n"
            f"| **Recall** | Share of real future cases the model catches | {FOUND} ÷ {CASES} = **{FOUND / CASES:.0%}** "
            f"(about 1 in {round(CASES / FOUND)}) |\n"
            f"| **Precision** | Share of flagged people who really develop diabetes | {FOUND} ÷ {FLAGGED} = "
            f"**{FOUND / FLAGGED:.0%}** (about 1 in {round(FLAGGED / FOUND)}) |\n"
            f"| **Threshold** | Predicted risk at which a person is flagged | **{THRESHOLD:.1%}** |\n"
            f"| **PR-AUC** | Overall ranking score, 0 to 1 (random guessing ≈ {CASES / len(y_test):.3f}) | "
            f"**{TEST['PR-AUC']:.3f}** |\n\n"
            f"Picking {FLAGGED} people at random would find only about {FLAGGED * CASES / len(y_test):.0f} case."
        )
    boxes = {}
    with gr.Row():
        for column_groups in (list(GROUPS)[:4], list(GROUPS)[4:]):
            with gr.Column():
                for group in column_groups:
                    gr.Markdown(f"### {group}")
                    for c in GROUPS[group]:
                        boxes[c] = number_box(c) if c in NUMERIC else choice_box(c)
    inputs = [boxes[c] for c in ORDER]
    gr.Examples([typical_example(), higher_risk_example()], inputs=inputs,
                example_labels=["Typical values (training medians)", "Higher-risk profile"])
    with gr.Row():
        button = gr.Button("Predict risk", variant="primary", scale=3)
        clear = gr.ClearButton(value="Clear", scale=1)
    output = gr.HTML()
    clear.add(inputs + [output])
    button.click(predict, inputs=inputs, outputs=output)

if __name__ == "__main__":
    demo.launch(server_name="127.0.0.1", share=False, css=CSS)
