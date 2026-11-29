"""Pairwise feature extraction and sklearn transformer shared by training and inference."""
import re
from datetime import datetime
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.feature_extraction.text import TfidfVectorizer

CURRENT_YEAR = 2026

SKILL_SYNONYMS = {
    "py": "python",
    "python3": "python",
    "js": "javascript",
    "ecmascript": "javascript",
    "ts": "typescript",
    "reactjs": "react",
    "react.js": "react",
    "nodejs": "node.js",
    "node js": "node.js",
    "vuejs": "vue",
    "vue.js": "vue",
    "nextjs": "next.js",
    "nextjs": "next.js",
    "ml": "machine learning",
    "dl": "deep learning",
    "nlp": "natural language processing",
    "cv": "computer vision",
    "sklearn": "scikit-learn",
    "scikit learn": "scikit-learn",
    "tf": "tensorflow",
    "postgres": "postgresql",
    "mongo": "mongodb",
    "k8s": "kubernetes",
    "gcp": "google cloud",
    "amazon web services": "aws",
    "microsoft azure": "azure",
    "rest api": "rest",
    "restful": "rest",
    "restful api": "rest",
    "apis": "api",
    "powerbi": "power bi",
    "ms excel": "excel",
    "cicd": "ci/cd",
    "ci cd": "ci/cd",
    "github actions": "ci/cd",
    "jenkins": "ci/cd",
    "cpp": "c++",
    "csharp": "c#",
    "dotnet": ".net",
    "spring boot": "spring boot",
    "springboot": "spring boot",
    "data viz": "data visualization",
    "vuln assessment": "vulnerability assessment",
    "html5": "html",
    "css3": "css",
    "mysql": "sql",
    "sqlite": "sql",
}

CANONICAL_SKILLS = sorted(set([
    "python", "java", "c++", "c#", ".net", "go", "rust", "r", "sql", "git", "api", "rest",
    "graphql", "flask", "django", "fastapi", "spring boot", "microservices", "testing",
    "unit testing", "pytest", "selenium", "cypress", "playwright", "linux", "bash",
    "pandas", "numpy", "scipy", "matplotlib", "seaborn", "scikit-learn", "xgboost",
    "lightgbm", "machine learning", "deep learning", "natural language processing",
    "computer vision", "statistics", "probability", "feature engineering", "a/b testing",
    "power bi", "tableau", "excel", "tensorflow", "pytorch", "keras", "llm", "rag",
    "langchain", "data visualization", "data analysis", "etl", "spark", "hadoop",
    "airflow", "snowflake", "bigquery", "wireshark", "siem", "firewall",
    "incident response", "owasp", "cryptography", "vulnerability assessment",
    "penetration testing", "cybersecurity", "networking", "tcp/ip", "soc",
    "html", "css", "javascript", "typescript", "react", "angular", "vue", "next.js",
    "node.js", "express", "tailwind", "redux", "responsive design", "ui/ux", "figma",
    "aws", "azure", "google cloud", "docker", "kubernetes", "terraform", "ansible",
    "ci/cd", "monitoring", "prometheus", "grafana", "cloud", "serverless",
    "database", "mongodb", "postgresql", "redis", "elasticsearch",
    "android", "kotlin", "swift", "flutter", "react native", "ios",
    "agile", "scrum", "jira", "communication", "problem solving", "oop",
    "data structures", "algorithms", "system design",
]), key=len, reverse=True)

SKILL_IMPLIES = {
    "postgresql": ["sql", "database"],
    "mongodb": ["database"],
    "redis": ["database"],
    "elasticsearch": ["database"],
    "unit testing": ["testing"],
    "pytest": ["testing", "python"],
    "selenium": ["testing"],
    "cypress": ["testing"],
    "playwright": ["testing"],
    "rest": ["api"],
    "graphql": ["api"],
    "fastapi": ["api", "python"],
    "flask": ["api", "python"],
    "django": ["api", "python"],
    "next.js": ["react", "javascript"],
    "react": ["javascript"],
    "angular": ["javascript"],
    "vue": ["javascript"],
    "scikit-learn": ["machine learning", "python"],
    "tensorflow": ["machine learning", "deep learning"],
    "pytorch": ["machine learning", "deep learning"],
    "keras": ["deep learning"],
}

TECH_DEGREE_TERMS = [
    "computer science", "information technology", "software engineering", "data science",
    "artificial intelligence", "machine learning", "cybersecurity", "computer engineering",
    "mca", "bca", "btech", "b.tech", "mtech", "m.tech", "b.e", "msc", "m.sc", "bsc", "b.sc",
    "computer applications", "it", "cse", "ece",
]

DEGREE_LEVELS = [
    (4, ["ph.d", "phd", "doctorate"]),
    (3, ["m.tech", "mtech", "mca", "m.sc", "msc", "m.s", "master", "mba"]),
    (2, ["b.tech", "btech", "b.e", "be ", "bca", "b.sc", "bsc", "bachelor", "b.com", "bcom", "b.a", "ba "]),
    (1, ["diploma", "associate degree"]),
]

MONTH_MAP = {
    "jan": 1, "january": 1, "feb": 2, "february": 2, "mar": 3, "march": 3,
    "apr": 4, "april": 4, "may": 5, "jun": 6, "june": 6, "jul": 7, "july": 7,
    "aug": 8, "august": 8, "sep": 9, "sept": 9, "september": 9, "oct": 10,
    "october": 10, "nov": 11, "november": 11, "dec": 12, "december": 12,
}

STRUCTURED_FEATURE_COLS = [
    "skill_overlap", "skill_jaccard", "mandatory_coverage", "mandatory_missing_count",
    "matched_skill_count", "missing_skill_count", "job_skill_count", "resume_skill_count",
    "exp_resume_years", "exp_job_min_years", "exp_known", "exp_meets_min", "exp_ratio",
    "exp_gap", "qual_match", "qual_resume_level", "title_overlap",
    "tfidf_word_cosine", "tfidf_char_cosine",
]


def normalize(text):
    return re.sub(r"\s+", " ", str(text or "").lower()).strip()


def _skill_pattern(term):
    return r"(?<![\w+#.])" + re.escape(term) + r"(?![\w+#]|\.\w)"


def extract_skills(text):
    t = normalize(text)
    found = set()
    for alias, canon in SKILL_SYNONYMS.items():
        if re.search(_skill_pattern(alias), t):
            found.add(canon)
    for skill in CANONICAL_SKILLS:
        if re.search(_skill_pattern(skill), t):
            found.add(skill)
    for skill in list(found):
        for implied in SKILL_IMPLIES.get(skill, ()):
            found.add(implied)
    return sorted(found)


def extract_mandatory_skills(job):
    text = str(job or "")
    lines = re.split(r"[\n.;]+", text)
    strict_collected = set()
    fallback_collected = set()
    for line in lines:
        low = normalize(line)
        if any(kw in low for kw in ["mandatory", "must have", "must-have", "essential skills", "core requirements"]):
            strict_collected.update(extract_skills(low))
        elif any(kw in low for kw in ["required skills", "minimum requirements"]):
            fallback_collected.update(extract_skills(low))
    if strict_collected:
        return sorted(strict_collected)
    if fallback_collected:
        return sorted(fallback_collected)
    m = re.search(r"(?:mandatory|required(?:\s+skills)?|must[- ]have)\s*[:\-]\s*([^\n.;]+)", normalize(text))
    return extract_skills(m.group(1)) if m else []


def _extract_date_range_years(text):
    t = normalize(text)
    month_pat = r"(?:" + "|".join(MONTH_MAP.keys()) + r")"
    # e.g. "jan 2021 - mar 2024", "2021 - present", "06/2020 - 08/2023"
    spans = []
    for m in re.finditer(rf"(?:{month_pat}\s+)?(20\d{{2}}|19\d{{2}})\s*(?:-|–|—|to)\s*(?:({month_pat})\s+)?(20\d{{2}}|19\d{{2}}|present|current|till date|now)", t):
        y1 = int(m.group(1))
        end_tok = m.group(3)
        y2 = CURRENT_YEAR if end_tok in {"present", "current", "till date", "now"} else int(end_tok)
        if 1980 <= y1 <= CURRENT_YEAR and y1 <= y2 <= CURRENT_YEAR + 1:
            spans.append((y1, y2))
    if not spans:
        return None
    # Merge overlapping year intervals
    spans.sort()
    merged = [spans[0]]
    for s, e in spans[1:]:
        if s <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], e))
        else:
            merged.append((s, e))
    total = sum(max(0.5, e - s) for s, e in merged)
    return round(min(25.0, float(total)), 1)


def extract_years(text, is_job=False):
    t = normalize(text)
    vals = []
    if is_job:
        patterns = [
            r"(?:minimum|min\.?|at least)\s+(?:experience\s*[:\-]?\s*)?(\d+(?:\.\d+)?)\s*\+?\s*(?:years|year|yrs|yr)",
            r"(\d+(?:\.\d+)?)\s*(?:-|–|to)\s*\d+(?:\.\d+)?\s*(?:years|year|yrs|yr)\s*(?:of\s+)?(?:[\w\s]{0,20})?experience",
            r"(\d+(?:\.\d+)?)\s*\+?\s*(?:years|year|yrs|yr)\s+(?:of\s+)?(?:[\w\s]{0,20})?experience",
            r"experience\s*[:\-]\s*(\d+(?:\.\d+)?)\s*\+?\s*(?:years|year|yrs|yr)",
        ]
    else:
        patterns = [
            r"(\d+(?:\.\d+)?)\s*\+?\s*(?:years|year|yrs|yr)\s+(?:of\s+)?(?:[\w\s]{0,25})?experience",
            r"experience\s*[:\-]\s*(\d+(?:\.\d+)?)\s*\+?\s*(?:years|year|yrs|yr)",
            r"over\s+(\d+(?:\.\d+)?)\s*(?:years|year|yrs|yr)",
            r"(\d+(?:\.\d+)?)\s*\+?\s*(?:years|year|yrs|yr)\s+(?:working|in\s+software|in\s+data|in\s+web|in\s+cloud|in\s+security|as\s+a)",
        ]
    for p in patterns:
        for x in re.findall(p, t):
            v = float(x)
            if 0.0 <= v <= 40.0:
                vals.append(v)
    for m in re.findall(r"(\d+(?:\.\d+)?)\s*(?:months|month|mos)\s+(?:of\s+)?(?:[\w\s]{0,20})?experience", t):
        vals.append(round(float(m) / 12.0, 2))
    if not is_job:
        date_yrs = _extract_date_range_years(t)
        if date_yrs is not None:
            vals.append(date_yrs)
    return max(vals) if vals else None


def extract_degree(text):
    t = normalize(text)
    found_label = None
    level = 0
    for lvl, terms in DEGREE_LEVELS:
        for term in terms:
            if re.search(_skill_pattern(term.strip()), t):
                found_label = term.strip()
                level = lvl
                break
        if found_label:
            break
    is_tech = any(re.search(_skill_pattern(dt), t) for dt in TECH_DEGREE_TERMS)
    return found_label, level, is_tech


def _title_overlap(resume_norm, job_raw):
    first_lines = [normalize(ln) for ln in str(job_raw or "").splitlines() if normalize(ln)][:3]
    title_text = ""
    for ln in first_lines:
        m = re.search(r"(?:role|position|title|job title)\s*[:\-]\s*(.+)", ln)
        if m:
            title_text = m.group(1)
            break
    if not title_text and first_lines:
        title_text = first_lines[0][:80]
    stop = {"role", "level", "junior", "senior", "intern", "associate", "mid", "job", "description", "developer", "engineer", "analyst", "and", "or", "the", "a", "for", "with", "in"}
    tokens = [w for w in re.findall(r"[a-z0-9+#.]+", title_text) if len(w) > 1 and w not in stop]
    if not tokens:
        return 0.0
    hits = sum(1 for w in tokens if re.search(_skill_pattern(w), resume_norm))
    return hits / len(tokens)


def pair_features(resume, job):
    r_norm = normalize(resume)
    j_norm = normalize(job)
    rs = set(extract_skills(r_norm))
    js = set(extract_skills(j_norm))
    ms = set(extract_mandatory_skills(job))

    matched = rs & js
    union = rs | js
    skill_overlap = len(matched) / len(js) if js else 0.0
    skill_jaccard = len(matched) / len(union) if union else 0.0
    mandatory_missing_count = len(ms - rs)
    mandatory_coverage = (len(ms & rs) / len(ms)) if ms else skill_overlap

    exp_r = extract_years(resume, is_job=False)
    exp_j = extract_years(job, is_job=True)
    exp_known = float(exp_r is not None and exp_j is not None)
    if exp_r is not None and exp_j is not None:
        exp_meets_min = float(exp_r >= exp_j)
        exp_ratio = min(exp_r / max(1.0, exp_j), 1.5) if exp_j > 0 else 1.2
        exp_gap = max(-5.0, min(5.0, exp_r - exp_j))
    elif exp_r is not None and exp_j is None:
        exp_meets_min = 1.0
        exp_ratio = 1.0
        exp_gap = 0.0
    elif exp_r is None and (exp_j is None or exp_j == 0):
        exp_meets_min = 0.75
        exp_ratio = 0.85
        exp_gap = 0.0
    else:
        exp_meets_min = 0.0
        exp_ratio = 0.0
        exp_gap = -float(exp_j)

    _, r_lvl, r_tech = extract_degree(resume)
    _, j_lvl, j_tech = extract_degree(job)
    if j_lvl == 0 and not j_tech:
        qual_match = 0.75 if r_lvl > 0 else 0.5
    elif r_lvl == 0:
        qual_match = 0.35
    elif j_tech and not r_tech:
        qual_match = 0.25
    elif r_lvl >= j_lvl:
        qual_match = 1.0
    else:
        qual_match = 0.6

    return {
        "resume": r_norm,
        "job_description": j_norm,
        "skill_overlap": float(skill_overlap),
        "skill_jaccard": float(skill_jaccard),
        "mandatory_coverage": float(mandatory_coverage),
        "mandatory_missing_count": float(mandatory_missing_count),
        "matched_skill_count": float(len(matched)),
        "missing_skill_count": float(len(js - rs)),
        "job_skill_count": float(len(js)),
        "resume_skill_count": float(len(rs)),
        "exp_resume_years": float(exp_r if exp_r is not None else 0.0),
        "exp_job_min_years": float(exp_j if exp_j is not None else 0.0),
        "exp_known": exp_known,
        "exp_meets_min": float(exp_meets_min),
        "exp_ratio": float(exp_ratio),
        "exp_gap": float(exp_gap),
        "qual_match": float(qual_match),
        "qual_resume_level": float(r_lvl),
        "title_overlap": float(_title_overlap(r_norm, job)),
    }


def features_dataframe(resumes, jobs):
    return pd.DataFrame([pair_features(r, j) for r, j in zip(resumes, jobs)])


class PairwiseFeatureTransformer(BaseEstimator, TransformerMixin):
    """Fit TF-IDF word & char vectorizers on training pairs and emit pairwise alignment features."""

    def __init__(self, max_word_features=20000, max_char_features=25000):
        self.max_word_features = max_word_features
        self.max_char_features = max_char_features

    def fit(self, X, y=None):
        df = X if isinstance(X, pd.DataFrame) else pd.DataFrame(X)
        corpus = pd.concat([df["resume"].fillna(""), df["job_description"].fillna("")], ignore_index=True)
        self.word_vec_ = TfidfVectorizer(
            ngram_range=(1, 2), min_df=2, max_features=self.max_word_features,
            stop_words="english", sublinear_tf=True,
        ).fit(corpus)
        self.char_vec_ = TfidfVectorizer(
            analyzer="char_wb", ngram_range=(3, 5), min_df=3,
            max_features=self.max_char_features, sublinear_tf=True,
        ).fit(corpus)
        return self

    def transform(self, X):
        df = X if isinstance(X, pd.DataFrame) else pd.DataFrame(X)
        res_list = df["resume"].fillna("").tolist()
        job_list = df["job_description"].fillna("").tolist()

        rw = self.word_vec_.transform(res_list)
        jw = self.word_vec_.transform(job_list)
        word_cos = np.asarray(rw.multiply(jw).sum(axis=1)).ravel()

        rc = self.char_vec_.transform(res_list)
        jc = self.char_vec_.transform(job_list)
        char_cos = np.asarray(rc.multiply(jc).sum(axis=1)).ravel()

        base_cols = [c for c in STRUCTURED_FEATURE_COLS if c not in ("tfidf_word_cosine", "tfidf_char_cosine")]
        mat = df[base_cols].to_numpy(dtype=float)
        return np.column_stack([mat, word_cos, char_cos])
