#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
KCN dual calculator v2.0:
- Calibrated patient-level out-of-fold probability
- Automatic plain-language top reasons directly below the score
- Baseline and two-scan calculators in one public app
"""
from pathlib import Path
from io import BytesIO
from datetime import datetime
import html
import numpy as np
import pandas as pd
import streamlit as st
import joblib
from reportlab.lib import colors
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.enums import TA_CENTER
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle

st.set_page_config(
    page_title="Northwestern KCN Decision Support Tool",
    page_icon="🟣",
    layout="centered",
)

PURPLE = "#4E2A84"
PURPLE_DARK = "#32145F"
PURPLE_LIGHT = "#EDE5F5"
BG = "#F7F6FA"
CARD = "#FFFFFF"
TEXT = "#25222A"
GREEN = "#2E7D32"
AMBER = "#B26A00"
RED = "#B3261E"

st.markdown(
    f"""
    <style>
    .stApp {{
        background: {BG};
        color: {TEXT};
    }}
    .block-container {{
        max-width: 980px;
        padding-top: 1.2rem;
        padding-bottom: 3rem;
    }}
    h1, h2, h3 {{
        color: {PURPLE_DARK};
        letter-spacing: -0.02em;
    }}
    .hero {{
        background: linear-gradient(135deg, {PURPLE_DARK}, {PURPLE});
        color: white;
        border-radius: 22px;
        padding: 1.4rem 1.5rem;
        margin-bottom: 1rem;
        box-shadow: 0 10px 26px rgba(78,42,132,.18);
    }}
    .hero h1 {{
        color: white;
        font-size: 1.9rem;
        margin: 0 0 .25rem 0;
    }}
    .hero p {{
        margin: 0;
        opacity: .92;
    }}
    .clinical-card {{
        background: {CARD};
        border: 1px solid rgba(78,42,132,.14);
        border-radius: 20px;
        padding: 1.1rem 1.25rem;
        margin: .75rem 0;
        box-shadow: 0 8px 22px rgba(31,23,45,.06);
    }}
    .score-label {{
        color: {PURPLE};
        font-weight: 800;
        font-size: .88rem;
        letter-spacing: .08em;
        text-transform: uppercase;
        text-align: center;
    }}
    .score-number {{
        text-align: center;
        font-size: 4rem;
        line-height: 1;
        font-weight: 850;
        color: {PURPLE_DARK};
        margin: .35rem 0;
    }}
    .score-sub {{
        text-align: center;
        font-size: 1.05rem;
        font-weight: 700;
        color: #5D5368;
    }}
    .gauge-labels {{
        display: flex;
        justify-content: space-between;
        font-size: .82rem;
        color: #61576B;
        margin-bottom: .35rem;
    }}
    .gauge {{
        position: relative;
        height: 18px;
        border-radius: 999px;
        background: linear-gradient(90deg, #2E7D32 0%, #8DBB53 28%, #F4C95D 55%, #E58A45 75%, #B3261E 100%);
        box-shadow: inset 0 1px 3px rgba(0,0,0,.18);
        margin: .45rem 0 1.4rem 0;
    }}
    .marker {{
        position: absolute;
        top: -8px;
        width: 4px;
        height: 34px;
        background: #1E1428;
        border-radius: 3px;
        transform: translateX(-2px);
    }}
    .marker::after {{
        content: "This eye";
        position: absolute;
        top: 37px;
        left: 50%;
        transform: translateX(-50%);
        white-space: nowrap;
        font-size: .75rem;
        font-weight: 700;
        color: #1E1428;
    }}
    .confidence-track {{
        height: 11px;
        border-radius: 999px;
        background: #E7E1EC;
        overflow: hidden;
    }}
    .confidence-fill {{
        height: 100%;
        border-radius: 999px;
        background: {PURPLE};
    }}
    .reason-up {{
        border-left: 5px solid {RED};
        background: #FFF4F3;
        padding: .75rem .9rem;
        border-radius: 12px;
        margin: .45rem 0;
    }}
    .reason-down {{
        border-left: 5px solid {GREEN};
        background: #F1FAF3;
        padding: .75rem .9rem;
        border-radius: 12px;
        margin: .45rem 0;
    }}
    .interpretation {{
        background: {PURPLE_LIGHT};
        border-radius: 14px;
        padding: .9rem 1rem;
        color: {PURPLE_DARK};
        font-weight: 600;
    }}
    .small-muted {{
        color: #6D6474;
        font-size: .82rem;
    }}
    div.stButton > button, div.stDownloadButton > button {{
        border-radius: 999px;
        border: 1px solid {PURPLE};
        min-height: 44px;
        font-weight: 700;
    }}
    div.stButton > button:hover, div.stDownloadButton > button:hover {{
        color: white;
        background: {PURPLE};
        border-color: {PURPLE};
    }}
    [data-testid="stMetric"] {{
        background: white;
        border-radius: 16px;
        padding: .8rem;
        border: 1px solid rgba(78,42,132,.12);
    }}
    @media (max-width: 640px) {{
        .score-number {{ font-size: 3.25rem; }}
        .hero h1 {{ font-size: 1.55rem; }}
        .block-container {{ padding-left: .8rem; padding-right: .8rem; }}
    }}
    </style>
    """,
    unsafe_allow_html=True,
)

BASELINE_BUNDLE = joblib.load(
    Path(__file__).with_name("kcn_baseline_calibrated_model_bundle.joblib")
)
TWO_SCAN_BUNDLE = joblib.load(
    Path(__file__).with_name("kcn_two_scan_calibrated_model_bundle.joblib")
)


def clip_probability(prob):
    return np.clip(np.asarray(prob, dtype=float), 1e-6, 1 - 1e-6)


def logit(prob):
    prob = clip_probability(prob)
    return np.log(prob / (1 - prob))


def predict_model_object(model_object, X):
    if isinstance(model_object, dict) and model_object.get("type") == "ensemble":
        probs = [
            model.predict_proba(X)[:, 1]
            for _, model in model_object["models"]
        ]
        return np.mean(np.vstack(probs), axis=0)
    return model_object.predict_proba(X)[:, 1]


def raw_probability(bundle, feature_row):
    fold_probabilities = []
    for _, model_object in bundle["cv_models"]:
        fold_probabilities.append(
            predict_model_object(model_object, feature_row)
        )
    return float(np.mean(np.vstack(fold_probabilities), axis=0)[0])


def calibrated_probability(bundle, feature_row):
    raw = raw_probability(bundle, feature_row)
    if not bundle.get("use_calibration", True):
        return raw
    calibrated = bundle["calibrator"].predict_proba(
        logit([raw]).reshape(-1, 1)
    )[:, 1]
    return float(calibrated[0])


def risk_category(bundle, probability):
    low_upper = bundle["risk_bands"]["low_upper"]
    high_lower = bundle["risk_bands"]["high_lower"]
    if probability < low_upper:
        return (
            "Low",
            "Below the model's high-sensitivity screening boundary.",
        )
    if probability < high_lower:
        return (
            "Intermediate",
            "Falls in the model's uncertainty zone.",
        )
    return (
        "High",
        "Above the model's high-specificity boundary.",
    )


def score_impact_explanation(bundle, feature_row):
    current = calibrated_probability(bundle, feature_row)
    rows = []
    for feature in bundle["features"]:
        ranges = bundle["training_feature_ranges"].get(feature)
        if not ranges:
            continue
        median_value = ranges["median"]
        reference_row = feature_row.copy()
        reference_row.loc[:, feature] = median_value
        reference_probability = calibrated_probability(
            bundle,
            reference_row,
        )
        impact = current - reference_probability
        rows.append({
            "feature_key": feature,
            "feature": bundle["feature_display_names"].get(feature, feature),
            "current": float(feature_row.iloc[0][feature]),
            "median": float(median_value),
            "impact": float(impact),
            "absolute_impact": float(abs(impact)),
        })
    return pd.DataFrame(rows).sort_values(
        "absolute_impact",
        ascending=False,
    )


def feature_phrase(row):
    feature = row["feature"]
    current = row["current"]
    median = row["median"]
    direction = "higher" if current > median else "lower"

    if "C / thinnest" in feature or feature == "Baseline C":
        clinical = (
            "a thicker cornea"
            if current > median
            else "a thinner cornea"
        )
    elif "ARTmax" in feature:
        clinical = (
            "a higher ARTmax"
            if current > median
            else "a lower ARTmax"
        )
    elif "Kmax" in feature:
        clinical = (
            "greater anterior steepening"
            if current > median
            else "less anterior steepening"
        )
    elif "BAD-D" in feature:
        clinical = (
            "a higher BAD-D"
            if current > median
            else "a lower BAD-D"
        )
    elif "Baseline B" in feature:
        clinical = (
            "a flatter posterior radius"
            if current > median
            else "a steeper posterior radius"
        )
    elif "Baseline A" in feature:
        clinical = (
            "a flatter anterior radius"
            if current > median
            else "a steeper anterior radius"
        )
    elif "worsening/year" in feature:
        clinical = (
            "more annualized worsening"
            if current > median
            else "less annualized worsening"
        )
    elif feature == "Age":
        clinical = (
            "older age"
            if current > median
            else "younger age"
        )
    else:
        clinical = f"a {direction} value"

    return (
        f"**{feature}** ({current:.2f} vs training median {median:.2f}): "
        f"{clinical}"
    )


def show_top_reasons(bundle, feature_row):
    explanation = score_impact_explanation(bundle, feature_row)
    upward = explanation[explanation["impact"] > 0].head(2)
    downward = explanation[explanation["impact"] < 0].head(2)

    st.markdown("#### Main reasons for this score")

    if len(upward):
        text = []
        for _, row in upward.iterrows():
            text.append(
                feature_phrase(row)
                + f" pushed the calibrated score **up by {100*row['impact']:.1f} points**."
            )
        st.markdown("**Pushing the score higher:**  \n" + "  \n".join(text))
    else:
        st.markdown("**Pushing the score higher:** No strong upward contributor was identified.")

    if len(downward):
        text = []
        for _, row in downward.iterrows():
            text.append(
                feature_phrase(row)
                + f" pushed the calibrated score **down by {100*abs(row['impact']):.1f} points**."
            )
        st.markdown("**Pushing the score lower:**  \n" + "  \n".join(text))
    else:
        st.markdown("**Pushing the score lower:** No strong downward contributor was identified.")

    st.caption(
        "Reasons are patient-specific model explanations generated by returning one feature "
        "at a time to the training median. They describe model behavior, not causality."
    )


def show_detailed_explanation(bundle, feature_row):
    with st.expander("See the full feature-impact explanation", expanded=False):
        explanation = score_impact_explanation(bundle, feature_row)
        displayed = explanation.copy()
        displayed["Score impact (points)"] = 100 * displayed["impact"]
        st.dataframe(
            displayed[[
                "feature",
                "current",
                "median",
                "Score impact (points)",
            ]].rename(columns={
                "feature": "Feature",
                "current": "Current value",
                "median": "Training median",
            }),
            width="stretch",
        )
        chart = displayed.set_index("feature")[["Score impact (points)"]]
        st.bar_chart(chart, width="stretch")


def show_range_warnings(bundle, feature_row):
    messages = []
    for feature in bundle["features"]:
        ranges = bundle["training_feature_ranges"].get(feature)
        if not ranges:
            continue
        value = float(feature_row.iloc[0][feature])
        display = bundle["feature_display_names"].get(feature, feature)
        if value < ranges["min"] or value > ranges["max"]:
            messages.append(
                f"**{display}** is outside the full training range "
                f"({ranges['min']:.2f}–{ranges['max']:.2f})."
            )
        elif value < ranges["p01"] or value > ranges["p99"]:
            messages.append(
                f"**{display}** is outside the 1st–99th percentile training range "
                f"({ranges['p01']:.2f}–{ranges['p99']:.2f})."
            )
    if messages:
        st.warning(
            "Some values are outside the range well represented by the model:\n\n"
            + "\n\n".join(messages)
        )


def show_model_details(bundle):
    with st.expander("Model and calibration details", expanded=False):
        summary = bundle["training_summary"]
        st.write("Model:", bundle["model_name"])
        st.write("Feature set:", bundle["feature_set"])
        st.write(
            "Patient-level five-fold CV AUC:",
            round(summary["calibrated_patient_level_5fold_auc"], 3),
        )
        st.write(
            "Raw out-of-fold Brier score:",
            round(summary["raw_oof_brier_score"], 3),
        )
        st.write(
            "Deployed out-of-fold Brier score:",
            round(summary.get("deployed_oof_brier_score", summary["calibrated_oof_brier_score"]), 3),
        )
        st.write("Calibration method:", bundle["calibration_method"])
        st.write("Training eyes:", summary["n_eyes"])
        st.write("CXL/progression-like eyes:", summary["n_cxl"])
        st.write("Control eyes:", summary["n_control"])
        st.info(bundle["calibration_note"])



def show_reference_comparison(bundle, probability):
    ref = bundle.get("reference_scores")
    if not ref:
        return

    control_avg = ref["control"]["mean"]
    cxl_avg = ref["cxl"]["mean"]

    st.markdown("#### Compared with validation cohort averages")

    comparison = pd.DataFrame(
        {
            "Reference group": [
                f"Stable/control average (n={ref['control']['n']})",
                "This eye",
                f"CXL/progression-like average (n={ref['cxl']['n']})",
            ],
            "Displayed probability (%)": [
                100 * control_avg,
                100 * probability,
                100 * cxl_avg,
            ],
        }
    ).set_index("Reference group")

    st.bar_chart(comparison, width="stretch")

    distance_to_control = abs(probability - control_avg)
    distance_to_cxl = abs(probability - cxl_avg)

    if distance_to_control < distance_to_cxl:
        closer_text = (
            f"This eye's score is **closer to the stable/control average "
            f"({100*control_avg:.1f}%)** than to the CXL/progression-like average "
            f"({100*cxl_avg:.1f}%)."
        )
    elif distance_to_cxl < distance_to_control:
        closer_text = (
            f"This eye's score is **closer to the CXL/progression-like average "
            f"({100*cxl_avg:.1f}%)** than to the stable/control average "
            f"({100*control_avg:.1f}%)."
        )
    else:
        closer_text = (
            "This eye's score falls approximately halfway between the stable/control "
            "and CXL/progression-like validation averages."
        )

    st.write(closer_text)
    st.caption(
        "These averages come from patient-level out-of-fold validation. "
        "They help interpret the score visually; they do not define treatment thresholds."
    )




def cxl_likeness_score(bundle, probability):
    ref = bundle["reference_scores"]
    control_avg = ref["control"]["mean"]
    cxl_avg = ref["cxl"]["mean"]
    denominator = max(cxl_avg - control_avg, 1e-8)
    score = 100 * (probability - control_avg) / denominator
    return float(np.clip(score, 0, 100))


def likeness_category(score):
    if score < 25:
        return "Stable-like"
    if score < 50:
        return "Low–Intermediate"
    if score < 75:
        return "CXL-like"
    return "Strongly CXL-like"


def cohort_match_confidence(bundle, feature_row):
    """
    Applicability score: how well the inputs are represented by the development cohort.
    This is not a statistical confidence interval or certainty of progression.
    """
    feature_scores = []
    outside = []
    for feature in bundle["features"]:
        ranges = bundle["training_feature_ranges"].get(feature)
        if not ranges:
            continue
        value = float(feature_row.iloc[0][feature])
        label = bundle["feature_display_names"].get(feature, feature)
        if ranges["p05"] <= value <= ranges["p95"]:
            s = 1.0
        elif ranges["p01"] <= value <= ranges["p99"]:
            s = 0.78
        elif ranges["min"] <= value <= ranges["max"]:
            s = 0.52
            outside.append(label)
        else:
            s = 0.20
            outside.append(label)
        feature_scores.append(s)
    confidence = 100 * float(np.mean(feature_scores)) if feature_scores else 0.0
    if confidence >= 85:
        label = "High cohort match"
    elif confidence >= 65:
        label = "Moderate cohort match"
    else:
        label = "Low cohort match"
    return confidence, label, outside


def reason_rows(bundle, feature_row):
    explanation = score_impact_explanation(bundle, feature_row)
    upward = explanation[explanation["impact"] > 0].head(2)
    downward = explanation[explanation["impact"] < 0].head(2)
    return upward, downward


def compact_reason(row, direction):
    phrase = feature_phrase(row).split(":")[0]
    points = 100 * abs(row["impact"])
    verb = "increased" if direction == "up" else "lowered"
    return f"{phrase} {verb} the displayed probability by about {points:.1f} points."


def clinical_interpretation(bundle, probability, likeness, category):
    control_avg = bundle["reference_scores"]["control"]["mean"]
    cxl_avg = bundle["reference_scores"]["cxl"]["mean"]
    if abs(probability - control_avg) < abs(probability - cxl_avg):
        relation = "closer to the stable/control cohort"
    else:
        relation = "closer to the CXL/progression-like cohort"
    return (
        f"This eye is {relation} in the internal validation data. "
        f"Its CXL-Likeness Score is {likeness:.0f}/100 ({category})."
    )


def make_pdf_report(bundle, feature_row, probability, raw, likeness, category, confidence, confidence_label):
    upward, downward = reason_rows(bundle, feature_row)
    buffer = BytesIO()
    doc = SimpleDocTemplate(
        buffer,
        pagesize=letter,
        rightMargin=42,
        leftMargin=42,
        topMargin=42,
        bottomMargin=42,
    )
    styles = getSampleStyleSheet()
    title_style = ParagraphStyle(
        "TitlePurple",
        parent=styles["Title"],
        textColor=colors.HexColor("#4E2A84"),
        alignment=TA_CENTER,
        fontSize=18,
        leading=22,
    )
    subtitle_style = ParagraphStyle(
        "Subtitle",
        parent=styles["Normal"],
        alignment=TA_CENTER,
        textColor=colors.HexColor("#5D5368"),
        fontSize=9,
    )
    story = [
        Paragraph("Northwestern Keratoconus Decision Support Tool", title_style),
        Paragraph("CXL-Likeness Assessment • Research Prototype • Version 4.0", subtitle_style),
        Spacer(1, 16),
    ]

    summary_data = [
        ["CXL-Likeness Score", f"{likeness:.0f}/100"],
        ["Category", category],
        ["Displayed probability", f"{100*probability:.1f}%"],
        ["Cohort match", f"{confidence:.0f}% ({confidence_label})"],
        ["Stable/control validation average", f"{100*bundle['reference_scores']['control']['mean']:.1f}%"],
        ["CXL/progression-like validation average", f"{100*bundle['reference_scores']['cxl']['mean']:.1f}%"],
    ]
    table = Table(summary_data, colWidths=[250, 220])
    table.setStyle(TableStyle([
        ("BACKGROUND", (0,0), (-1,0), colors.HexColor("#EDE5F5")),
        ("TEXTCOLOR", (0,0), (-1,-1), colors.HexColor("#25222A")),
        ("GRID", (0,0), (-1,-1), .4, colors.HexColor("#D7CBE5")),
        ("FONTNAME", (0,0), (0,-1), "Helvetica-Bold"),
        ("PADDING", (0,0), (-1,-1), 8),
    ]))
    story += [table, Spacer(1, 14)]

    story.append(Paragraph("<b>Interpretation</b>", styles["Heading3"]))
    story.append(Paragraph(
        clinical_interpretation(bundle, probability, likeness, category),
        styles["BodyText"],
    ))
    story.append(Spacer(1, 10))

    story.append(Paragraph("<b>Main reasons pushing the score higher</b>", styles["Heading3"]))
    if len(upward):
        for _, row in upward.iterrows():
            story.append(Paragraph("• " + compact_reason(row, "up"), styles["BodyText"]))
    else:
        story.append(Paragraph("• No major upward contributor identified.", styles["BodyText"]))

    story.append(Spacer(1, 8))
    story.append(Paragraph("<b>Main reasons pushing the score lower</b>", styles["Heading3"]))
    if len(downward):
        for _, row in downward.iterrows():
            story.append(Paragraph("• " + compact_reason(row, "down"), styles["BodyText"]))
    else:
        story.append(Paragraph("• No major downward contributor identified.", styles["BodyText"]))

    story.append(Spacer(1, 14))
    story.append(Paragraph("<b>Patient inputs</b>", styles["Heading3"]))
    rows = [["Variable", "Value"]]
    for feature in bundle["features"]:
        label = bundle["feature_display_names"].get(feature, feature)
        rows.append([label, f"{float(feature_row.iloc[0][feature]):.3f}"])
    input_table = Table(rows, colWidths=[300, 170])
    input_table.setStyle(TableStyle([
        ("BACKGROUND", (0,0), (-1,0), colors.HexColor("#4E2A84")),
        ("TEXTCOLOR", (0,0), (-1,0), colors.white),
        ("GRID", (0,0), (-1,-1), .35, colors.HexColor("#D9D3DE")),
        ("PADDING", (0,0), (-1,-1), 6),
    ]))
    story.append(input_table)
    story.append(Spacer(1, 14))
    story.append(Paragraph(
        "Research use only. This tool estimates similarity to CXL/progression-like eyes "
        "in the internal development cohort. It is not an externally validated probability "
        "of future biological progression and should not determine whether CXL is performed.",
        ParagraphStyle("Disclaimer", parent=styles["BodyText"], fontSize=8, textColor=colors.HexColor("#6D6474")),
    ))
    story.append(Paragraph(
        f"Generated {datetime.now().strftime('%Y-%m-%d %H:%M')}",
        ParagraphStyle("Timestamp", parent=styles["BodyText"], fontSize=8, textColor=colors.HexColor("#6D6474")),
    ))
    doc.build(story)
    buffer.seek(0)
    return buffer.getvalue()


def reset_app():
    st.session_state.clear()
    st.rerun()



def render_score(bundle, feature_row, title):
    raw = raw_probability(bundle, feature_row)
    probability = calibrated_probability(bundle, feature_row)
    likeness = cxl_likeness_score(bundle, probability)
    category = likeness_category(likeness)
    confidence, confidence_label, outside = cohort_match_confidence(bundle, feature_row)
    upward, downward = reason_rows(bundle, feature_row)

    st.markdown(
        f"""
        <div class="clinical-card">
            <div class="score-label">CXL-Likeness Score</div>
            <div class="score-number">{likeness:.0f}<span style="font-size:1.6rem;color:#6D6474"> / 100</span></div>
            <div class="score-sub">{category}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown(
        f"""
        <div class="clinical-card">
            <div class="gauge-labels"><span>Stable eye</span><span>CXL-like eye</span></div>
            <div class="gauge">
                <div class="marker" style="left:{likeness:.1f}%"></div>
            </div>
            <div class="small-muted" style="text-align:center">
                Higher scores indicate greater resemblance to the CXL/progression-like cohort.
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown(
        f"""
        <div class="clinical-card">
            <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:.45rem">
                <b style="color:{PURPLE_DARK}">Cohort Match Confidence</b>
                <b>{confidence:.0f}%</b>
            </div>
            <div class="confidence-track"><div class="confidence-fill" style="width:{confidence:.1f}%"></div></div>
            <div class="small-muted" style="margin-top:.45rem">{confidence_label}. This reflects how well the inputs are represented in the development cohort, not certainty of progression.</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    interpretation = clinical_interpretation(bundle, probability, likeness, category)
    st.markdown(
        f'<div class="clinical-card"><div class="score-label" style="text-align:left">Clinical interpretation</div>'
        f'<div class="interpretation">{html.escape(interpretation)}</div></div>',
        unsafe_allow_html=True,
    )

    st.markdown('<div class="clinical-card"><div class="score-label" style="text-align:left">Main reasons</div>', unsafe_allow_html=True)
    if len(upward):
        for _, row in upward.iterrows():
            st.markdown(f'<div class="reason-up">↑ {html.escape(compact_reason(row, "up"))}</div>', unsafe_allow_html=True)
    else:
        st.markdown('<div class="reason-up">↑ No major upward contributor was identified.</div>', unsafe_allow_html=True)
    if len(downward):
        for _, row in downward.iterrows():
            st.markdown(f'<div class="reason-down">↓ {html.escape(compact_reason(row, "down"))}</div>', unsafe_allow_html=True)
    else:
        st.markdown('<div class="reason-down">↓ No major downward contributor was identified.</div>', unsafe_allow_html=True)
    st.markdown('</div>', unsafe_allow_html=True)

    if outside:
        st.warning(
            "Interpret with caution: the following inputs are weakly represented in the "
            "development cohort: " + ", ".join(outside) + "."
        )
    else:
        st.success("The entered values are within ranges represented in the development cohort.")

    pdf_bytes = make_pdf_report(
        bundle, feature_row, probability, raw, likeness, category, confidence, confidence_label
    )
    col1, col2 = st.columns(2)
    with col1:
        st.download_button(
            "Download one-page PDF report",
            data=pdf_bytes,
            file_name=f"KCN_CXL_Likeness_Report_{datetime.now().strftime('%Y%m%d_%H%M')}.pdf",
            mime="application/pdf",
            width="stretch",
        )
    with col2:
        st.button("Reset patient", on_click=reset_app, width="stretch")

    with st.expander("Advanced model details", expanded=False):
        ref = bundle["reference_scores"]
        st.write(f"Displayed probability: **{100*probability:.1f}%**")
        st.write(f"Raw model score: **{100*raw:.1f}/100**")
        st.write(f"Stable/control validation average: **{100*ref['control']['mean']:.1f}%**")
        st.write(f"CXL/progression-like validation average: **{100*ref['cxl']['mean']:.1f}%**")
        st.write(
            "CXL-Likeness Score calculation: the displayed probability is positioned between "
            "the stable/control and CXL/progression-like validation averages, then rescaled from 0 to 100."
        )
        show_detailed_explanation(bundle, feature_row)
        show_model_details(bundle)

    st.caption(
        "Research prototype only. The CXL-Likeness Score is a relative similarity index, "
        "not a percentage chance of future progression or a treatment recommendation."
    )


def render_baseline():
    bundle = BASELINE_BUNDLE
    st.header("Baseline / First-Visit Calculator")
    st.write(
        "Use this calculator when only the patient's first Pentacam examination is available."
    )
    show_model_details(bundle)

    age = st.number_input(
        "Patient age at baseline scan",
        min_value=1.0,
        max_value=100.0,
        value=25.0,
        step=1.0,
        key="baseline_age",
    )

    columns = st.columns(3)
    with columns[0]:
        A = st.number_input("Baseline A", value=7.50, step=0.01, format="%.2f")
        Kmax = st.number_input("Baseline Kmax", value=50.0, step=0.1)
    with columns[1]:
        B = st.number_input("Baseline B", value=6.20, step=0.01, format="%.2f")
        BAD_D = st.number_input("Baseline BAD-D", value=5.0, step=0.1)
    with columns[2]:
        C = st.number_input("Baseline C / thinnest pachy", value=470.0, step=1.0)
        ARTmax = st.number_input("Baseline ARTmax", value=300.0, step=1.0)

    values = {
        "baseline_A": A,
        "baseline_B": B,
        "baseline_C": C,
        "baseline_Kmax": Kmax,
        "baseline_BAD_D": BAD_D,
        "baseline_ARTmax": ARTmax,
        "age": age,
    }
    feature_row = pd.DataFrame([
        {feature: values[feature] for feature in bundle["features"]}
    ])
    render_score(
        bundle,
        feature_row,
        "Baseline CXL-Likeness Assessment",
    )


def render_two_scan():
    bundle = TWO_SCAN_BUNDLE
    st.header("Two-Scan Longitudinal Calculator")
    st.write(
        "Use this calculator when baseline and follow-up Pentacam examinations are available. "
        "Annualized worsening is calculated automatically."
    )
    show_model_details(bundle)

    age = st.number_input(
        "Patient age at first scan",
        min_value=1.0,
        max_value=100.0,
        value=25.0,
        step=1.0,
        key="two_scan_age",
    )
    years = st.number_input(
        "Years between scans",
        min_value=0.05,
        max_value=10.0,
        value=1.0,
        step=0.1,
    )

    columns = st.columns(3)
    with columns[0]:
        A_first = st.number_input("A first scan", value=7.50, step=0.01, format="%.2f")
        A_final = st.number_input("A final scan", value=7.40, step=0.01, format="%.2f")
    with columns[1]:
        B_first = st.number_input("B first scan", value=6.20, step=0.01, format="%.2f")
        B_final = st.number_input("B final scan", value=6.10, step=0.01, format="%.2f")
    with columns[2]:
        C_first = st.number_input("C first scan", value=470.0, step=1.0)
        C_final = st.number_input("C final scan", value=462.0, step=1.0)

    columns = st.columns(3)
    with columns[0]:
        K_first = st.number_input("Kmax first scan", value=50.0, step=0.1)
        K_final = st.number_input("Kmax final scan", value=51.0, step=0.1)
    with columns[1]:
        BAD_first = st.number_input("BAD-D first scan", value=5.0, step=0.1)
        BAD_final = st.number_input("BAD-D final scan", value=5.5, step=0.1)
    with columns[2]:
        ART_first = st.number_input("ARTmax first scan", value=300.0, step=1.0)
        ART_final = st.number_input("ARTmax final scan", value=285.0, step=1.0)

    def worsening(first, final, interval, decrease_is_worse):
        slope = (final - first) / interval
        return -slope if decrease_is_worse else slope

    values = {
        "baseline_A": A_first,
        "baseline_B": B_first,
        "baseline_C": C_first,
        "baseline_Kmax": K_first,
        "baseline_BAD_D": BAD_first,
        "baseline_ARTmax": ART_first,
        "A_worse_per_year": worsening(A_first, A_final, years, True),
        "B_worse_per_year": worsening(B_first, B_final, years, True),
        "C_worse_per_year": worsening(C_first, C_final, years, True),
        "Kmax_worse_per_year": worsening(K_first, K_final, years, False),
        "BAD_D_worse_per_year": worsening(BAD_first, BAD_final, years, False),
        "ARTmax_worse_per_year": worsening(ART_first, ART_final, years, True),
        "age": age,
    }
    feature_row = pd.DataFrame([
        {feature: values[feature] for feature in bundle["features"]}
    ])

    with st.expander("Auto-calculated annualized worsening", expanded=False):
        st.dataframe(pd.DataFrame({
            "Variable": [
                "A worsening/year",
                "B worsening/year",
                "C worsening/year",
                "Kmax worsening/year",
                "BAD-D worsening/year",
                "ARTmax worsening/year",
            ],
            "Value": [
                values["A_worse_per_year"],
                values["B_worse_per_year"],
                values["C_worse_per_year"],
                values["Kmax_worse_per_year"],
                values["BAD_D_worse_per_year"],
                values["ARTmax_worse_per_year"],
            ],
        }), width="stretch")

    render_score(
        bundle,
        feature_row,
        "Two-scan CXL-Likeness Assessment",
    )


st.markdown(
    """
    <div class="hero">
        <h1>Northwestern Keratoconus Decision Support Tool</h1>
        <p>CXL-Likeness Assessment • Research Prototype • Version 4.0</p>
    </div>
    """,
    unsafe_allow_html=True,
)
st.info(
    "The main score shows how closely an eye resembles the CXL/progression-like cohort "
    "relative to the stable/control cohort. It is not a validated probability of future progression."
)

tab1, tab2 = st.tabs([
    "Baseline / first visit",
    "Two-scan longitudinal",
])
with tab1:
    render_baseline()
with tab2:
    render_two_scan()

st.markdown(
    """
    <div style="text-align:center;color:#746B7B;font-size:.78rem;margin-top:2.5rem">
        Northwestern Keratoconus Decision Support Tool • Research Prototype • Version 4.0
    </div>
    """,
    unsafe_allow_html=True,
)
