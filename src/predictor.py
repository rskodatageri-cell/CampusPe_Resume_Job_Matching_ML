"""Prediction API: predict(resume, job_description) -> JSON-serializable dict, plus PDF and live batch evaluation."""
from pathlib import Path
import joblib
import pandas as pd
from .features import (
    STRUCTURED_FEATURE_COLS,
    pair_features,
    extract_skills,
    extract_mandatory_skills,
    extract_years,
    extract_degree,
)

ROOT = Path(__file__).resolve().parents[1]
ARTIFACT = ROOT / "model.joblib"
_BUNDLE_CACHE = None


def _get_bundle():
    global _BUNDLE_CACHE
    if not ARTIFACT.exists():
        raise RuntimeError("Model not trained. Run: python run_project.py --no-ui")
    mtime = ARTIFACT.stat().st_mtime
    if _BUNDLE_CACHE is None or _BUNDLE_CACHE[0] != mtime:
        _BUNDLE_CACHE = (mtime, joblib.load(ARTIFACT))
    return _BUNDLE_CACHE[1]


def extract_pdf_text(pdf_bytes: bytes) -> tuple[str, int]:
    """Extract text and page count from raw PDF bytes using PyMuPDF."""
    import pymupdf
    with pymupdf.open(stream=pdf_bytes, filetype="pdf") as doc:
        pages = len(doc)
        text = "\n".join(page.get_text() for page in doc).strip()
    return text, pages


def _score_from_probs(prob_map: dict[str, float], mandatory_missing: list[str]) -> tuple[int, str]:
    raw_score = 100.0 * (
        0.0 * prob_map.get("Unsuitable", 0.0)
        + 0.55 * prob_map.get("Partially Suitable", 0.0)
        + 1.0 * prob_map.get("Suitable", 0.0)
    )
    score = max(0, min(100, round(raw_score)))
    if mandatory_missing:
        score = max(0, round(score - min(22, 6 * len(mandatory_missing))))
    suitability = "Suitable" if score >= 70 else ("Partially Suitable" if score >= 40 else "Unsuitable")
    return score, suitability


def _live_feature_breakdown(model, features_df: pd.DataFrame, feat_row: dict) -> dict:
    breakdown = {k: round(float(feat_row[k]), 4) for k in feat_row if k not in ("resume", "job_description")}
    if hasattr(model, "named_steps") and "pair_features" in model.named_steps:
        vec = model.named_steps["pair_features"].transform(features_df)[0]
        if len(vec) == len(STRUCTURED_FEATURE_COLS):
            breakdown["tfidf_word_cosine"] = round(float(vec[-2]), 4)
            breakdown["tfidf_char_cosine"] = round(float(vec[-1]), 4)
    breakdown.setdefault("tfidf_word_cosine", 0.0)
    breakdown.setdefault("tfidf_char_cosine", 0.0)
    return breakdown


def predict(resume, job_description):
    resume = str(resume or "").strip()
    job = str(job_description or "").strip()
    if not resume or not job:
        raise ValueError("Both resume and job description must contain text.")

    bundle = _get_bundle()
    model = bundle["pipeline"]
    feat_row = pair_features(resume, job)
    features = pd.DataFrame([feat_row])

    probs = model.predict_proba(features)[0]
    classes = list(model.classes_)
    prob_map = {c: float(probs[i]) for i, c in enumerate(classes)}
    p_suitable = prob_map.get("Suitable", 0.0)
    p_partial = prob_map.get("Partially Suitable", 0.0)
    p_unsuitable = prob_map.get("Unsuitable", 0.0)

    rs = set(extract_skills(resume))
    js = set(extract_skills(job))
    matched = sorted(rs & js)
    missing = sorted(js - rs)
    extra_resume = sorted(rs - js)
    mandatory = extract_mandatory_skills(job)
    mandatory_missing = sorted(set(mandatory) - rs)

    score, suitability = _score_from_probs(prob_map, mandatory_missing)

    # Evaluate every trained model live on this exact user input
    all_models = bundle.get("all_models") or {bundle["model_name"]: model}
    model_comparison = []
    for m_name, m_pipe in all_models.items():
        m_probs = m_pipe.predict_proba(features)[0]
        m_cls = list(m_pipe.classes_)
        m_map = {c: round(float(m_probs[i]), 4) for i, c in enumerate(m_cls)}
        m_score, m_band = _score_from_probs(m_map, mandatory_missing)
        model_comparison.append({
            "model": m_name,
            "predicted_class": str(m_pipe.predict(features)[0]),
            "suitability_band": m_band,
            "matching_score": m_score,
            "probabilities": m_map,
        })

    exp_resume = extract_years(resume, is_job=False)
    exp_job = extract_years(job, is_job=True)
    exp_status = (
        "Not stated"
        if exp_resume is None
        else "Meets stated minimum"
        if exp_job is None or exp_resume >= exp_job
        else "Below stated minimum"
    )
    degree, _, is_tech_deg = extract_degree(resume)
    qualification = (
        "Not stated / not confidently extracted"
        if degree is None
        else ("Relevant tech qualification detected; verify details manually" if is_tech_deg else "Degree detected (non-CS/IT); verify domain relevance manually")
    )

    notes = []
    if mandatory_missing:
        notes.append("Potential mandatory skill gaps detected from text; confirm manually.")
    if not js:
        notes.append("Few known skills extracted from job description; score relies primarily on TF-IDF text similarity.")
    if exp_resume is None:
        notes.append("Resume experience duration was not confidently extracted.")

    return {
        "matching_score": score,
        "suitability": suitability,
        "matched_skills": matched,
        "missing_skills": missing,
        "extra_resume_skills": extra_resume,
        "missing_mandatory_requirements": mandatory_missing,
        "experience_assessment": {
            "resume_years": exp_resume,
            "job_minimum_years": exp_job,
            "status": exp_status,
        },
        "qualification_assessment": {
            "detected_resume_qualification": degree,
            "status": qualification,
        },
        "class_probabilities": {
            "Suitable": round(p_suitable, 4),
            "Partially Suitable": round(p_partial, 4),
            "Unsuitable": round(p_unsuitable, 4),
        },
        "feature_breakdown": _live_feature_breakdown(model, features, feat_row),
        "model_comparison_on_input": model_comparison,
        "selected_model": bundle["model_name"],
        "prediction_explanation": (
            f"Model: {bundle['model_name']}. "
            f"Class probabilities — Suitable: {p_suitable:.1%}, Partially Suitable: {p_partial:.1%}, Unsuitable: {p_unsuitable:.1%}. "
            f"Matched {len(matched)}/{len(js)} extracted job skills."
        ),
        "model_probability_suitable": round(p_suitable, 4),
        "score_definition": (
            "Expected suitability score derived from learned 3-class probabilities (0*P(Unsuitable) + 55*P(Partially Suitable) + 100*P(Suitable)), "
            "moderated for explicitly missing mandatory skills. Not a hiring probability."
        ),
        "limitations_notes": notes,
    }


def predict_pdf(pdf_bytes: bytes, job_description: str):
    resume_text, pages = extract_pdf_text(pdf_bytes)
    if not resume_text:
        raise ValueError("Uploaded PDF appears to be scanned/image-only or contains no extractable text.")
    result = predict(resume_text, job_description)
    result["extracted_resume_preview"] = resume_text[:1500]
    result["resume_pdf_pages"] = pages
    return result


def evaluate_labeled_pairs(pairs: list[dict]) -> dict:
    """Evaluate all trained models live on user-provided labeled (resume, job_description, label) pairs."""
    from .charts import LABELS, render_live_evaluation

    if not pairs:
        raise ValueError("Provide at least one labeled resume-job pair.")
    bundle = _get_bundle()
    all_models = bundle.get("all_models") or {bundle["model_name"]: bundle["pipeline"]}

    y_true = []
    items = []
    feat_rows = []
    for i, row in enumerate(pairs):
        lbl = str(row.get("label", "")).strip()
        if lbl not in LABELS:
            raise ValueError(f"Row {i+1}: invalid label '{lbl}'. Expected one of {LABELS}.")
        res_txt = str(row.get("resume", "")).strip()
        job_txt = str(row.get("job_description", "")).strip()
        if not res_txt or not job_txt:
            raise ValueError(f"Row {i+1}: both resume and job_description must be non-empty.")
        y_true.append(lbl)
        feat_rows.append(pair_features(res_txt, job_txt))
        pred_res = predict(res_txt, job_txt)
        pred_res["candidate_name"] = row.get("candidate_name") or f"Sample {i+1}"
        items.append(pred_res)

    X_eval = pd.DataFrame(feat_rows)
    model_preds = {name: [str(p) for p in pipe.predict(X_eval)] for name, pipe in all_models.items()}
    return render_live_evaluation(y_true, model_preds, bundle["model_name"], items)
