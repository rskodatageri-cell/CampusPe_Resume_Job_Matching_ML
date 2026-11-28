from pathlib import Path
import json
import pandas as pd
import streamlit as st
from src.predictor import predict

ROOT = Path(__file__).resolve().parent
REPORTS = ROOT / "reports"

SAMPLE_RESUME = (
    "Candidate Profile\n"
    "Education: BTech Computer Science\n"
    "Experience: 2 years of experience as a Python Backend Developer.\n"
    "Skills: python, sql, flask, git, api, docker, linux, testing.\n"
    "Projects: Built REST APIs with Flask and PostgreSQL; wrote automated unit tests."
)
SAMPLE_JOB = (
    "Role: Python Software Developer (Junior)\n"
    "Required skills: python, sql, api, git, linux, docker, testing.\n"
    "Mandatory skills: python, sql.\n"
    "Minimum experience: 1 years.\n"
    "Qualification: BTech / MCA or relevant computer science degree preferred."
)

st.set_page_config(page_title="CampusPe Resume–Job Match", page_icon="🧭", layout="wide")
st.title("Resume–Job Suitability Predictor")
st.caption("CampusPe AI/ML Internship Assignment • Offline ML prototype • Not an automated hiring decision")


def _extract_uploaded_text(uploaded):
    name = uploaded.name.lower()
    raw = uploaded.getvalue()
    if name.endswith(".pdf"):
        from src.predictor import extract_pdf_text
        return extract_pdf_text(raw)
    return raw.decode("utf-8", errors="replace"), 1


def _read_md(path: Path) -> str:
    return path.read_text(encoding="utf-8") if path.exists() else f"*File not generated yet: `{path.name}`. Run `python run_project.py --no-ui`.*"


if "resume_text" not in st.session_state:
    st.session_state["resume_text"] = ""
if "job_text" not in st.session_state:
    st.session_state["job_text"] = ""

with st.sidebar:
    st.header("How to use")
    st.write("Upload a PDF (or TXT) or paste text for both the Resume and Job Description, then click **Analyse suitability**.")
    if st.button("Load sample Resume & JD", use_container_width=True):
        st.session_state["resume_text"] = SAMPLE_RESUME
        st.session_state["job_text"] = SAMPLE_JOB
    if st.button("Clear inputs", use_container_width=True):
        st.session_state["resume_text"] = ""
        st.session_state["job_text"] = ""
        st.session_state.pop("last_resume_file", None)
        st.session_state.pop("last_job_file", None)
    st.divider()
    st.warning("Score is a learned model estimate on synthetic data, not a hiring probability. Verify all extracted details.")

tab_pred, tab_eda, tab_eval, tab_err, tab_docs = st.tabs([
    "1. Predictor (PDF / Text)",
    "2. Dataset & EDA",
    "3. Models & Evaluation",
    "4. Experiment Log & Errors",
    "5. Critical Thinking & Docs",
])

with tab_pred:
    col_r, col_j = st.columns(2)
    with col_r:
        st.subheader("Resume")
        up_resume = st.file_uploader("Upload Resume (PDF or TXT)", type=["pdf", "txt"], key="resume_uploader")
        if up_resume is not None:
            sig = (up_resume.name, up_resume.size)
            if st.session_state.get("last_resume_file") != sig:
                try:
                    extracted, pages = _extract_uploaded_text(up_resume)
                    st.session_state["resume_text"] = extracted
                    st.session_state["last_resume_file"] = sig
                    st.success(f"Extracted text from {up_resume.name} ({pages} page(s)).")
                except Exception as e:
                    st.error(f"Resume PDF/text extraction failed: {e}")
        st.text_area("Resume text", key="resume_text", height=240, placeholder="Upload a Resume PDF above or paste resume content here…")

    with col_j:
        st.subheader("Job Description")
        up_job = st.file_uploader("Upload Job Description (PDF or TXT)", type=["pdf", "txt"], key="job_uploader")
        if up_job is not None:
            sig = (up_job.name, up_job.size)
            if st.session_state.get("last_job_file") != sig:
                try:
                    extracted, pages = _extract_uploaded_text(up_job)
                    st.session_state["job_text"] = extracted
                    st.session_state["last_job_file"] = sig
                    st.success(f"Extracted text from {up_job.name} ({pages} page(s)).")
                except Exception as e:
                    st.error(f"Job Description PDF/text extraction failed: {e}")
        st.text_area("Job description text", key="job_text", height=240, placeholder="Upload a Job Description PDF above or paste the job description here…")

    if st.button("Analyse suitability", type="primary", use_container_width=True):
        try:
            result = predict(st.session_state["resume_text"], st.session_state["job_text"])
            st.divider()
            c1, c2, c3 = st.columns(3)
            c1.metric("Matching score", f"{result['matching_score']}/100")
            c2.metric("Suitability", result["suitability"])
            c3.metric("Suitable-class model probability", f"{result['model_probability_suitable']:.1%}")
            st.info(result["prediction_explanation"])
            left, right = st.columns(2)
            with left:
                st.subheader("Matched skills")
                st.write(result["matched_skills"] or "No known skill matches extracted.")
                st.subheader("Missing skills (extracted vocabulary)")
                st.write(result["missing_skills"] or "None detected.")
            with right:
                st.subheader("Potential missing mandatory skills")
                st.write(result["missing_mandatory_requirements"] or "None detected from explicit wording.")
                st.subheader("Experience")
                st.json(result["experience_assessment"])
                st.subheader("Qualification")
                st.json(result["qualification_assessment"])
            if result["limitations_notes"]:
                st.warning("Review notes: " + " ".join(result["limitations_notes"]))
            st.caption(result["score_definition"])
            st.download_button(
                "Download prediction JSON",
                data=json.dumps(result, indent=2),
                file_name="prediction_result.json",
                mime="application/json",
            )
        except Exception as e:
            st.error(str(e))

with tab_eda:
    st.markdown(_read_md(REPORTS / "dataset_methodology.md"))
    st.divider()
    st.markdown(_read_md(REPORTS / "eda_findings.md"))
    eda_imgs = [
        ("Label Distribution", REPORTS / "eda_label_distribution.png"),
        ("Job Categories by Label", REPORTS / "eda_job_categories.png"),
        ("Candidate vs Required Experience", REPORTS / "eda_experience_by_label.png"),
        ("Skill Overlap by Label", REPORTS / "eda_skill_overlap_by_label.png"),
        ("Feature Correlation Matrix", REPORTS / "eda_feature_correlation.png"),
    ]
    for i in range(0, len(eda_imgs), 2):
        cols = st.columns(2)
        for col, (title, img_path) in zip(cols, eda_imgs[i:i + 2]):
            with col:
                if img_path.exists():
                    st.image(str(img_path), caption=title, use_container_width=True)

with tab_eval:
    st.markdown(_read_md(REPORTS / "evaluation_results.md"))
    col_a, col_b = st.columns(2)
    with col_a:
        if (REPORTS / "model_comparison.png").exists():
            st.image(str(REPORTS / "model_comparison.png"), caption="Model Comparison", use_container_width=True)
    with col_b:
        if (REPORTS / "confusion_matrix.png").exists():
            st.image(str(REPORTS / "confusion_matrix.png"), caption="Confusion Matrix (Best Model)", use_container_width=True)
    if (REPORTS / "model_comparison.csv").exists():
        st.subheader("Model Comparison CSV")
        st.dataframe(pd.read_csv(REPORTS / "model_comparison.csv"), use_container_width=True)

with tab_err:
    st.markdown(_read_md(REPORTS / "experiment_log.md"))
    st.divider()
    st.markdown(_read_md(REPORTS / "error_analysis.md"))
    if (REPORTS / "five_error_cases.csv").exists():
        st.subheader("Five Representative Holdout Error Cases")
        st.dataframe(pd.read_csv(REPORTS / "five_error_cases.csv"), use_container_width=True)

with tab_docs:
    st.markdown(_read_md(ROOT / "src" / "critical_thinking.md"))
    st.divider()
    st.markdown(_read_md(ROOT / "README.md"))

st.divider()
st.caption("Prototype: synthetic training labels; not validated on CampusPe's confidential evaluation set. Human review is required.")
