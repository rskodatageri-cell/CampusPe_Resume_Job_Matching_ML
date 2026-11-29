"""Create a deterministic, multi-format synthetic resume/job dataset with cross-domain negatives."""
from pathlib import Path
import random
import pandas as pd

SEED = 20261127

SKILL_GROUPS = {
    "software": ["python", "java", "c++", "sql", "git", "api", "rest", "flask", "django", "fastapi", "testing", "linux", "docker", "oop", "data structures"],
    "data": ["python", "sql", "pandas", "numpy", "scikit-learn", "machine learning", "statistics", "power bi", "tableau", "excel", "tensorflow", "pytorch", "data visualization", "data analysis", "etl"],
    "security": ["linux", "networking", "tcp/ip", "wireshark", "siem", "python", "firewall", "incident response", "owasp", "cryptography", "vulnerability assessment", "penetration testing", "cybersecurity", "soc"],
    "web": ["html", "css", "javascript", "typescript", "react", "next.js", "node.js", "express", "sql", "rest", "git", "testing", "responsive design", "tailwind", "redux"],
    "cloud": ["aws", "azure", "google cloud", "docker", "kubernetes", "linux", "python", "terraform", "ansible", "ci/cd", "monitoring", "prometheus", "grafana", "networking", "bash"],
    "qa": ["testing", "unit testing", "pytest", "selenium", "cypress", "playwright", "python", "java", "javascript", "sql", "api", "rest", "git", "ci/cd", "jira"],
}

NON_TECH_PROFILES = [
    ("BCom Accounting", "Accountant", ["tally", "bookkeeping", "gst filing", "auditing", "invoicing", "payroll", "excel"]),
    ("BA Marketing", "Sales Executive", ["b2b sales", "cold calling", "crm", "lead generation", "negotiation", "client retention"]),
    ("MBA Human Resources", "HR Generalist", ["recruitment", "onboarding", "employee relations", "payroll", "compliance", "training"]),
    ("Diploma Mechanical", "Site Supervisor", ["autocad", "solidworks", "quality inspection", "safety compliance", "cad", "manufacturing"]),
]

SYNONYM_RENDER = {
    "machine learning": ["machine learning", "ML"],
    "react": ["React", "ReactJS"],
    "node.js": ["Node.js", "NodeJS"],
    "postgresql": ["PostgreSQL", "Postgres"],
    "kubernetes": ["Kubernetes", "K8s"],
    "javascript": ["JavaScript", "JS"],
    "typescript": ["TypeScript", "TS"],
    "scikit-learn": ["scikit-learn", "sklearn"],
    "ci/cd": ["CI/CD", "GitHub Actions"],
}

DEGREES = [
    "BTech Computer Science", "BSc Computer Science", "BCA", "MCA",
    "MSc Data Science", "Bachelor of Engineering", "MTech Artificial Intelligence",
    "Diploma IT", "MBA", "BA Economics", "Unknown",
]
TECH_DEGREES = {
    "BTech Computer Science", "BSc Computer Science", "BCA", "MCA",
    "MSc Data Science", "Bachelor of Engineering", "MTech Artificial Intelligence", "Diploma IT",
}
LEVELS = ["Intern", "Junior", "Associate", "Mid-level"]
ROLES = {
    "software": ["Python Software Developer", "Backend Software Engineer", "Software Engineer"],
    "data": ["Data Analyst / ML Intern", "Machine Learning Engineer", "Data Scientist"],
    "security": ["Cybersecurity Analyst", "SOC Security Engineer", "Application Security Analyst"],
    "web": ["Full Stack Web Developer", "Frontend React Developer", "MERN Stack Developer"],
    "cloud": ["Cloud Support Engineer", "DevOps Engineer", "Site Reliability Engineer"],
    "qa": ["QA Automation Engineer", "SDET", "Software Test Engineer"],
}


def _surface(skill, rng):
    opts = SYNONYM_RENDER.get(skill)
    return rng.choice(opts) if opts and rng.random() < 0.35 else skill


def _format_resume(rng, category, degree, exp_actual, resume_skills, role_hint):
    skills_str = ", ".join(_surface(s, rng) for s in resume_skills)
    edu_line = f"{degree}" if degree != "Unknown" else "Completed coursework and self-taught projects"
    exp_style = rng.choice([
        f"{exp_actual} years of professional experience",
        f"Experience: {exp_actual}+ yrs in {category} engineering",
        f"202{max(0, 6 - min(6, exp_actual))} - Present ({exp_actual} years experience)",
    ]) if exp_actual > 0 else rng.choice([
        "Fresher / 0 years professional experience (academic & internship projects)",
        "6 months internship experience in software projects",
    ])
    layout = rng.randint(0, 2)
    if layout == 0:
        return (
            f"Candidate Resume | Target: {role_hint}\n"
            f"Summary: Results-oriented candidate with {exp_style}.\n"
            f"Technical Skills: {skills_str}.\n"
            f"Experience: Built and maintained applications using {', '.join(resume_skills[:4]) if resume_skills else 'office tools'}.\n"
            f"Education: {edu_line}."
        )
    if layout == 1:
        bullets = "\n".join(f"- Implemented module with {_surface(s, rng)}" for s in resume_skills[:4])
        return (
            f"CURRICULUM VITAE\n"
            f"Education: {edu_line}\n"
            f"Work History: {exp_style}\n"
            f"{bullets}\n"
            f"Core Competencies: {skills_str}"
        )
    return (
        f"Profile: {role_hint} candidate. Education: {edu_line}. "
        f"{exp_style}. Skills: {skills_str}. "
        f"Delivered capstone projects in {category} domain."
    )


def _format_job(rng, category, role, level, job_skills, mandatory, exp_required):
    j_str = ", ".join(_surface(s, rng) for s in job_skills)
    m_str = ", ".join(mandatory)
    layout = rng.randint(0, 1)
    if layout == 0:
        return (
            f"Role: {role} ({level})\n"
            f"About the role: Seeking a {level} {role} to join our {category} team.\n"
            f"Required skills: {j_str}.\n"
            f"Mandatory skills: {m_str}.\n"
            f"Minimum experience: {exp_required} years.\n"
            f"Qualification: BTech / BCA / MCA or relevant Computer Science / IT degree preferred."
        )
    return (
        f"Position: {level} {role}\n"
        f"Responsibilities: Design, build, and test {category} solutions.\n"
        f"Must-have skills: {m_str}.\n"
        f"Preferred technical stack: {j_str}.\n"
        f"Experience required: {exp_required}+ years of experience.\n"
        f"Education: Bachelor's or Master's degree in Computer Science or IT."
    )


def make_pair(rng, idx):
    category = rng.choice(list(SKILL_GROUPS))
    all_skills = SKILL_GROUPS[category]
    role = rng.choice(ROLES[category])
    level = rng.choice(LEVELS)
    job_skills = rng.sample(all_skills, rng.randint(5, 8))
    mandatory = rng.sample(job_skills, min(rng.randint(2, 3), len(job_skills)))
    exp_required = rng.choice([0, 0, 1, 2, 3, 4, 5])

    # 12% explicit cross-domain / non-tech hard negatives
    if rng.random() < 0.12:
        deg, non_role, non_skills = rng.choice(NON_TECH_PROFILES)
        resume_skills = rng.sample(non_skills, min(4, len(non_skills)))
        exp_actual = rng.randint(0, 6)
        resume = _format_resume(rng, "operations", deg, exp_actual, resume_skills, non_role)
        job = _format_job(rng, category, role, level, job_skills, mandatory, exp_required)
        return {
            "pair_id": idx, "category": category, "resume": resume, "job_description": job,
            "resume_skills": ";".join(resume_skills), "job_skills": ";".join(job_skills),
            "mandatory_skills": ";".join(mandatory), "experience_years": exp_actual,
            "required_experience_years": exp_required, "qualification": deg,
            "label": "Unsuitable", "synthetic_rubric_score": round(rng.uniform(0.05, 0.22), 4),
        }

    # Diverse match rates including strong, partial, and weak tech candidates
    regime = rng.random()
    if regime < 0.30:
        match_rate = rng.uniform(0.75, 1.0)
    elif regime < 0.72:
        match_rate = rng.uniform(0.35, 0.74)
    else:
        match_rate = rng.uniform(0.0, 0.34)

    n_match = max(0, min(len(job_skills), round(match_rate * len(job_skills))))
    matched = rng.sample(job_skills, n_match)
    extra_pool = [s for grp in SKILL_GROUPS.values() for s in grp if s not in job_skills]
    extras = rng.sample(list(dict.fromkeys(extra_pool)), rng.randint(0, 4))
    resume_skills = list(dict.fromkeys(matched + extras))

    exp_actual = max(0, min(10, int(round(rng.gauss(exp_required + rng.choice([-2, -1, 0, 0, 1, 2]), 1.3)))))
    degree = rng.choice(DEGREES)
    qualification_ok = degree in TECH_DEGREES

    mandatory_missing = len(set(mandatory) - set(resume_skills))
    overlap = len(set(job_skills) & set(resume_skills)) / len(job_skills)
    exp_comp = 1.0 if exp_actual >= exp_required else max(0.0, exp_actual / max(1, exp_required))
    latent = (
        0.48 * overlap
        + 0.24 * (1 - mandatory_missing / len(mandatory))
        + 0.18 * exp_comp
        + 0.10 * float(qualification_ok)
    )
    noise = rng.uniform(-0.07, 0.07)
    score = max(0.0, min(1.0, latent + noise))
    if score >= 0.70 and mandatory_missing == 0 and exp_actual >= max(0, exp_required - 1):
        label = "Suitable"
    elif score >= 0.42:
        label = "Partially Suitable"
    else:
        label = "Unsuitable"

    role_hint = role if overlap >= 0.4 else rng.choice(ROLES[rng.choice(list(SKILL_GROUPS))])
    resume = _format_resume(rng, category, degree, exp_actual, resume_skills, role_hint)
    job = _format_job(rng, category, role, level, job_skills, mandatory, exp_required)
    return {
        "pair_id": idx, "category": category, "resume": resume, "job_description": job,
        "resume_skills": ";".join(resume_skills), "job_skills": ";".join(job_skills),
        "mandatory_skills": ";".join(mandatory), "experience_years": exp_actual,
        "required_experience_years": exp_required, "qualification": degree,
        "label": label, "synthetic_rubric_score": round(score, 4),
    }


def write_methodology(output_dir=None, n=2000, seed=SEED):
    reports_dir = Path(output_dir) if output_dir else Path(__file__).resolve().parents[1] / "reports"
    reports_dir.mkdir(parents=True, exist_ok=True)
    text = f"""# Dataset Preparation Methodology

## 1. Overview
- **Type:** Deterministic synthetic dataset (no private or scraped personal resumes).
- **Size & Seed:** {n} candidate–job pairs generated with `random.Random({seed})`.
- **Output file:** `data/resume_job_synthetic.csv`.

## 2. Schema
Each row represents one candidate resume paired with one job description:
- `pair_id`: sequential identifier (`1..{n}`).
- `category`: one of 6 balanced IT/engineering domains (`software`, `data`, `security`, `web`, `cloud`, `qa`).
- `resume` / `job_description`: multi-section, multi-format text profiles (including summary, work history/date spans, bullet points, skill synonyms, and cross-domain hard negatives).
- `resume_skills`, `job_skills`, `mandatory_skills`: semicolon-delimited skill lists.
- `experience_years`, `required_experience_years`: integer years of candidate experience (`0–10`) and job minimum (`0–5`).
- `qualification`: candidate education sampled across tech degrees, non-tech degrees (`MBA`, `BA Economics`), and `Unknown`.
- `synthetic_rubric_score`: continuous latent score + bounded noise used to assign the class label.
- `label`: `Suitable`, `Partially Suitable`, or `Unsuitable`.

## 3. Generation & Sampling Process
1. **Job requirements:** Sample a domain from `SKILL_GROUPS`, draw 5–8 `job_skills`, select 2–3 `mandatory_skills`, and sample `required_experience_years` from `[0, 0, 1, 2, 3, 4, 5]`.
2. **Candidate profiles & hard negatives:** 12% of pairs are cross-domain non-IT profiles (Accountant, Sales Executive, HR Generalist, Site Supervisor) labeled `Unsuitable` to enforce clear domain separation. The remaining 88% sample low, partial, and high skill-overlap regimes with synonym variations (`ReactJS`, `ML`, `Postgres`, `K8s`, `JS`, `TS`).
3. **Rubric-based label assignment:**
   - `overlap = |job_skills ∩ resume_skills| / |job_skills|`
   - `mandatory_coverage = 1 - |mandatory_skills - resume_skills| / |mandatory_skills|`
   - `exp_comp = 1.0` if `experience_years >= required_experience_years` else `experience_years / max(1, required_experience_years)`
   - `qualification_ok = 1` for CS/IT/Engineering degrees else `0`
   - `latent = 0.48 * overlap + 0.24 * mandatory_coverage + 0.18 * exp_comp + 0.10 * qualification_ok`
   - `score = clamp(latent + Uniform(-0.07, 0.07), 0, 1)`
   - **Label rule:** `Suitable` if `score >= 0.70`, `mandatory_missing == 0`, and `experience_years >= max(0, required_experience_years - 1)`; else `Partially Suitable` if `score >= 0.42`; else `Unsuitable`.

## 4. Assumptions & Label-Generation Bias
- **Pairwise feature alignment:** Models train on pairwise resume-vs-job alignment signals (TF-IDF word & character cosine similarities, canonicalized skill overlap, mandatory skill coverage, experience & qualification alignment) so scores generalize to real uploaded PDFs instead of memorizing synthetic template phrasing.
- **Heuristic rubric labels:** Labels reflect the documented scoring formula—not verified recruiter decisions. Synthetic metrics measure consistency with this rubric and require external human-labeled validation before production use.
"""
    (reports_dir / "dataset_methodology.md").write_text(text, encoding="utf-8")


def generate(output=None, n=2000, seed=SEED):
    rng = random.Random(seed)
    rows = [make_pair(rng, i + 1) for i in range(n)]
    df = pd.DataFrame(rows)
    path = Path(output) if output else Path(__file__).resolve().parents[1] / "data" / "resume_job_synthetic.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)
    write_methodology(path.parents[1] / "reports", n=n, seed=seed)
    return df


if __name__ == "__main__":
    d = generate()
    print(f"Generated {len(d)} synthetic pairs at data/resume_job_synthetic.csv")
    print(d.label.value_counts().to_string())
