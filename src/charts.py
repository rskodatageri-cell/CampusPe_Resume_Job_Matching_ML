"""Dynamic matplotlib charts and live evaluation generated strictly from user-provided inputs."""
import base64
import io
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, precision_recall_fscore_support

LABELS = ["Unsuitable", "Partially Suitable", "Suitable"]


def _fig_to_data_uri(fig) -> str:
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=130, bbox_inches="tight")
    plt.close(fig)
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def render_single_input_charts(result: dict) -> dict:
    """Generate dynamic PNG charts from a single resume-vs-JD prediction."""
    fb = result["feature_breakdown"]

    # 1. Pairwise Feature Alignment Chart
    labels = [
        "Skill Overlap",
        "Skill Jaccard",
        "Mandatory Coverage",
        "Word TF-IDF Sim",
        "Char TF-IDF Sim",
        "Experience Fit",
        "Qualification Fit",
        "Title Overlap",
    ]
    vals = [
        fb["skill_overlap"] * 100,
        fb["skill_jaccard"] * 100,
        fb["mandatory_coverage"] * 100,
        min(100.0, fb["tfidf_word_cosine"] * 200),  # scale cosine for clear visual comparison
        min(100.0, fb["tfidf_char_cosine"] * 150),
        fb["exp_meets_min"] * 100,
        fb["qual_match"] * 100,
        fb["title_overlap"] * 100,
    ]
    fig, ax = plt.subplots(figsize=(6.8, 3.8))
    colors = ["#10b981" if v >= 70 else ("#f59e0b" if v >= 40 else "#ef4444") for v in vals]
    y_pos = np.arange(len(labels))
    ax.barh(y_pos, vals, color=colors)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(labels)
    ax.invert_yaxis()
    ax.set_xlim(0, 112)
    ax.set_xlabel("Alignment (%)")
    ax.set_title("Live Input Feature Alignment (Given Resume vs JD)")
    for i, v in enumerate(vals):
        ax.text(v + 1.5, i, f"{v:.1f}%", va="center", fontsize=8.5)
    plt.tight_layout()
    alignment_uri = _fig_to_data_uri(fig)

    # 2. Cross-Model Comparison on Given Input
    m_rows = result.get("model_comparison_on_input", [])
    fig, ax = plt.subplots(figsize=(7.0, 3.8))
    if m_rows:
        names = [r["model"] for r in m_rows]
        x = np.arange(len(names))
        w = 0.25
        p_suit = [r["probabilities"].get("Suitable", 0) * 100 for r in m_rows]
        p_part = [r["probabilities"].get("Partially Suitable", 0) * 100 for r in m_rows]
        p_unsuit = [r["probabilities"].get("Unsuitable", 0) * 100 for r in m_rows]
        ax.bar(x - w, p_suit, width=w, label="Suitable %", color="#10b981")
        ax.bar(x, p_part, width=w, label="Partially Suitable %", color="#f59e0b")
        ax.bar(x + w, p_unsuit, width=w, label="Unsuitable %", color="#ef4444")
        ax.set_xticks(x)
        ax.set_xticklabels(names, rotation=12, ha="right", fontsize=8.5)
        ax.set_ylim(0, 110)
        ax.set_ylabel("Class Probability (%)")
        ax.set_title("Live Model Comparison on Given Input")
        ax.legend(fontsize=8)
    plt.tight_layout()
    models_uri = _fig_to_data_uri(fig)

    # 3. Skill Breakdown Chart
    matched_n = len(result["matched_skills"])
    mand_miss_n = len(result["missing_mandatory_requirements"])
    opt_miss_n = max(0, len(set(result["missing_skills"]) - set(result["missing_mandatory_requirements"])))
    extra_n = len(result.get("extra_resume_skills", []))
    fig, ax = plt.subplots(figsize=(6.2, 3.6))
    cats = ["Matched\nJob Skills", "Missing\nOptional Skills", "Missing\nMandatory", "Additional\nResume Skills"]
    counts = [matched_n, opt_miss_n, mand_miss_n, extra_n]
    bar_cols = ["#10b981", "#f59e0b", "#ef4444", "#6366f1"]
    bars = ax.bar(cats, counts, color=bar_cols)
    for b, c in zip(bars, counts):
        ax.text(b.get_x() + b.get_width() / 2, c + 0.15, str(c), ha="center", fontsize=9.5, fontweight="bold")
    ax.set_ylim(0, max(counts + [1]) * 1.25)
    ax.set_ylabel("Skill Count")
    ax.set_title("Extracted Skill Distribution (Given Resume vs JD)")
    plt.tight_layout()
    skills_uri = _fig_to_data_uri(fig)

    return {
        "alignment_chart": alignment_uri,
        "models_chart": models_uri,
        "skills_chart": skills_uri,
    }


def render_batch_charts(items: list[dict]) -> dict:
    """Generate dynamic comparison charts across multiple uploaded Resume PDFs."""
    names = [it.get("candidate_name", f"Resume {i+1}")[:22] for i, it in enumerate(items)]
    scores = [it["matching_score"] for it in items]
    overlaps = [it["feature_breakdown"]["skill_overlap"] * 100 for it in items]
    suits = [it["suitability"] for it in items]

    # 1. Candidate Score Ranking
    fig, ax = plt.subplots(figsize=(7.2, max(3.4, 0.55 * len(items) + 1.5)))
    y = np.arange(len(names))
    cols = ["#10b981" if s >= 70 else ("#f59e0b" if s >= 40 else "#ef4444") for s in scores]
    ax.barh(y, scores, color=cols)
    ax.set_yticks(y)
    ax.set_yticklabels(names)
    ax.invert_yaxis()
    ax.set_xlim(0, 112)
    ax.set_xlabel("Matching Score (0-100)")
    ax.set_title("Uploaded Candidates Ranked by Suitability Score")
    for i, (sc, ov) in enumerate(zip(scores, overlaps)):
        ax.text(sc + 1.5, i, f"{sc}/100 ({ov:.0f}% skills)", va="center", fontsize=8.5)
    plt.tight_layout()
    rank_uri = _fig_to_data_uri(fig)

    # 2. Suitability Distribution of Uploaded Batch
    fig, ax = plt.subplots(figsize=(5.6, 3.6))
    band_counts = [suits.count(lbl) for lbl in LABELS]
    bars = ax.bar(LABELS, band_counts, color=["#ef4444", "#f59e0b", "#10b981"])
    for b, c in zip(bars, band_counts):
        ax.text(b.get_x() + b.get_width() / 2, c + 0.08, str(c), ha="center", fontweight="bold")
    ax.set_ylim(0, max(band_counts + [1]) * 1.25)
    ax.set_ylabel("Uploaded Resumes")
    ax.set_title("Suitability Breakdown (Uploaded Resumes)")
    plt.tight_layout()
    dist_uri = _fig_to_data_uri(fig)

    return {"batch_ranking_chart": rank_uri, "batch_distribution_chart": dist_uri}


def render_live_evaluation(y_true: list[str], model_preds: dict[str, list[str]], selected_model: str, items: list[dict]) -> dict:
    """Compute live accuracy, macro-F1, confusion matrix, and errors on user-labeled inputs."""
    comp_rows = []
    for name, preds in model_preds.items():
        acc = accuracy_score(y_true, preds)
        p, r, f, _ = precision_recall_fscore_support(y_true, preds, labels=LABELS, average="macro", zero_division=0)
        comp_rows.append({
            "model": name,
            "accuracy": round(float(acc), 4),
            "macro_precision": round(float(p), 4),
            "macro_recall": round(float(r), 4),
            "macro_f1": round(float(f), 4),
        })
    comp_rows.sort(key=lambda r: r["macro_f1"], reverse=True)

    best_preds = model_preds[selected_model]
    cm = confusion_matrix(y_true, best_preds, labels=LABELS)
    rep = classification_report(y_true, best_preds, labels=LABELS, output_dict=True, zero_division=0)

    fig, ax = plt.subplots(figsize=(5.6, 4.4))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=LABELS, yticklabels=LABELS, ax=ax)
    ax.set_xlabel("Predicted (Given Input)")
    ax.set_ylabel("Actual (User Label)")
    ax.set_title(f"Live Confusion Matrix ({selected_model})")
    plt.tight_layout()
    cm_uri = _fig_to_data_uri(fig)

    fig, ax = plt.subplots(figsize=(7.2, 4.0))
    m_names = [r["model"] for r in comp_rows]
    x = np.arange(len(m_names))
    w = 0.28
    ax.bar(x - w / 2, [r["accuracy"] for r in comp_rows], width=w, label="Accuracy", color="#6366f1")
    ax.bar(x + w / 2, [r["macro_f1"] for r in comp_rows], width=w, label="Macro-F1", color="#10b981")
    ax.set_xticks(x)
    ax.set_xticklabels(m_names, rotation=12, ha="right", fontsize=8.5)
    ax.set_ylim(0, 1.1)
    ax.set_ylabel("Score")
    ax.set_title("Live Model Evaluation on Given Labeled Inputs")
    ax.legend()
    plt.tight_layout()
    comp_uri = _fig_to_data_uri(fig)

    errors = []
    for idx, (actual, pred, it) in enumerate(zip(y_true, best_preds, items)):
        if actual != pred:
            errors.append({
                "item": it.get("candidate_name", f"Row {idx+1}"),
                "actual": actual,
                "predicted": pred,
                "matching_score": it.get("matching_score"),
                "matched_skills": ", ".join(it.get("matched_skills", [])),
                "missing_mandatory": ", ".join(it.get("missing_mandatory_requirements", [])),
            })

    return {
        "sample_count": len(y_true),
        "selected_model": selected_model,
        "model_comparison": comp_rows,
        "classification_report": rep,
        "confusion_matrix": cm.tolist(),
        "confusion_matrix_chart": cm_uri,
        "model_comparison_chart": comp_uri,
        "error_cases": errors,
    }
