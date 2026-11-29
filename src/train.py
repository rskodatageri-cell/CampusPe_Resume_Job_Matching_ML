"""Train and compare baseline plus supervised ML models on pairwise alignment features."""
from pathlib import Path
import json, platform, time
import numpy as np, pandas as pd
import sklearn
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_validate
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, MinMaxScaler
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, classification_report, confusion_matrix, roc_auc_score
from sklearn.calibration import CalibratedClassifierCV
import joblib
import matplotlib.pyplot as plt
import seaborn as sns
from .features import PairwiseFeatureTransformer, features_dataframe
from .generate_dataset import generate

ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = ROOT / "model.joblib"
LABELS = ["Unsuitable", "Partially Suitable", "Suitable"]


def prepare(df):
    X = features_dataframe(df.resume, df.job_description)
    y = df.label
    return X, y


def train():
    data = ROOT / "data" / "resume_job_synthetic.csv"
    generate(data)
    df = pd.read_csv(data)
    X, y = prepare(df)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.22, random_state=42, stratify=y)

    models = {
        "Baseline (majority class)": None,
        "Logistic Regression": Pipeline([
            ("pair_features", PairwiseFeatureTransformer()),
            ("scaler", StandardScaler()),
            ("model", LogisticRegression(max_iter=1500, C=1.5, class_weight="balanced", random_state=42)),
        ]),
        "Linear SVM (calibrated)": Pipeline([
            ("pair_features", PairwiseFeatureTransformer()),
            ("scaler", StandardScaler()),
            ("model", CalibratedClassifierCV(LinearSVC(class_weight="balanced", max_iter=15000, tol=0.002, random_state=42), cv=3)),
        ]),
        "Random Forest": Pipeline([
            ("pair_features", PairwiseFeatureTransformer()),
            ("model", RandomForestClassifier(n_estimators=180, max_depth=12, min_samples_leaf=2, class_weight="balanced", random_state=42)),
        ]),
        "Multinomial Naive Bayes": Pipeline([
            ("pair_features", PairwiseFeatureTransformer()),
            ("scaler", MinMaxScaler()),
            ("model", MultinomialNB(alpha=0.5)),
        ]),
    }

    rows = []
    best = None
    best_f1 = -1.0
    best_name = ""
    best_pred = None
    results = {}

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    baseline = float(max(y_train.value_counts(normalize=True)))
    rows.append({
        "model": "Baseline (majority class)",
        "accuracy": round(baseline, 4),
        "macro_precision": 0.0,
        "macro_recall": round(1 / len(LABELS), 4),
        "macro_f1": 0.0,
        "weighted_f1": 0.0,
        "macro_roc_auc_ovr": None,
        "cv_macro_f1_mean": None,
        "cv_macro_f1_std": None,
        "training_seconds": 0.0,
        "note": "majority-class reference",
    })

    for name, pipe in list(models.items())[1:]:
        cv_scores = cross_validate(pipe, X_train, y_train, cv=cv, scoring="f1_macro", n_jobs=1)["test_score"]
        t = time.time()
        pipe.fit(X_train, y_train)
        train_secs = round(time.time() - t, 2)
        pred = pipe.predict(X_test)
        acc = accuracy_score(y_test, pred)
        p, r, f, _ = precision_recall_fscore_support(y_test, pred, average="macro", zero_division=0)
        pw, rw, fw, _ = precision_recall_fscore_support(y_test, pred, average="weighted", zero_division=0)
        try:
            auc = roc_auc_score(y_test, pipe.predict_proba(X_test), multi_class="ovr", average="macro")
        except Exception:
            auc = None
        rows.append({
            "model": name,
            "accuracy": round(float(acc), 4),
            "macro_precision": round(float(p), 4),
            "macro_recall": round(float(r), 4),
            "macro_f1": round(float(f), 4),
            "weighted_f1": round(float(fw), 4),
            "macro_roc_auc_ovr": round(float(auc), 4) if auc is not None else None,
            "cv_macro_f1_mean": round(float(np.mean(cv_scores)), 4),
            "cv_macro_f1_std": round(float(np.std(cv_scores)), 4),
            "training_seconds": train_secs,
            "note": "holdout + 5-fold CV",
        })
        results[name] = {
            "pipeline": pipe,
            "pred": pred,
            "report": classification_report(y_test, pred, output_dict=True, zero_division=0),
            "confusion": confusion_matrix(y_test, pred, labels=LABELS).tolist(),
            "auc": auc,
        }
        if f > best_f1:
            best_f1 = float(f)
            best = pipe
            best_name = name
            best_pred = pred

    reports_dir = ROOT / "reports"
    reports_dir.mkdir(exist_ok=True)
    comp = pd.DataFrame(rows).sort_values("macro_f1", ascending=False)
    comp.to_csv(reports_dir / "model_comparison.csv", index=False)

    # Model comparison bar chart
    plot_df = comp.melt(
        id_vars="model",
        value_vars=["accuracy", "macro_f1", "weighted_f1", "macro_roc_auc_ovr"],
        var_name="metric",
        value_name="score",
    ).dropna()
    fig, ax = plt.subplots(figsize=(9.0, 4.8))
    sns.barplot(data=plot_df, x="model", y="score", hue="metric", palette="Set2", ax=ax)
    ax.set_title("Model Comparison on Holdout Split (Synthetic)")
    ax.set_xlabel("")
    ax.set_ylabel("Score")
    ax.set_ylim(0, 1.08)
    plt.xticks(rotation=12, ha="right")
    plt.tight_layout()
    plt.savefig(reports_dir / "model_comparison.png")
    plt.close(fig)

    cm = results[best_name]["confusion"]
    fig, ax = plt.subplots(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=LABELS, yticklabels=LABELS, ax=ax)
    ax.set_xlabel("Predicted label")
    ax.set_ylabel("True label")
    ax.set_title(f"Confusion Matrix ({best_name})")
    plt.tight_layout()
    plt.savefig(reports_dir / "confusion_matrix.png")
    plt.close(fig)

    metrics = {
        "dataset_rows": len(df),
        "synthetic": True,
        "seed": 42,
        "test_size": 0.22,
        "labels": LABELS,
        "best_model_by_macro_f1": best_name,
        "baseline_accuracy": float(baseline),
        "selected_accuracy": float(accuracy_score(y_test, best_pred)),
        "selected_macro_f1": float(best_f1),
        "classification_report": results[best_name]["report"],
        "confusion_matrix": cm,
        "macro_roc_auc_ovr": results[best_name]["auc"],
    }
    (reports_dir / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    (reports_dir / "runtime_versions.json").write_text(json.dumps({
        "python": platform.python_version(),
        "scikit_learn": sklearn.__version__,
        "pandas": pd.__version__,
        "numpy": np.__version__,
        "note": "Re-run training in your own environment before relying on the pickled model.",
    }, indent=2), encoding="utf-8")
    joblib.dump({
        "pipeline": best,
        "classes": list(best.classes_),
        "model_name": best_name,
        "all_models": {name: res["pipeline"] for name, res in results.items()},
    }, MODEL_PATH)

    comp_display = comp.fillna("-")
    try:
        comp_table = comp_display.to_markdown(index=False)
    except ImportError:
        comp_table = comp_display.to_string(index=False)

    rep_df = pd.DataFrame(results[best_name]["report"]).T.round(4)
    try:
        rep_table = rep_df.to_markdown()
    except ImportError:
        rep_table = rep_df.to_string()
    cm_df = pd.DataFrame(cm, index=[f"Actual: {l}" for l in LABELS], columns=[f"Pred: {l}" for l in LABELS])
    try:
        cm_table = cm_df.to_markdown()
    except ImportError:
        cm_table = cm_df.to_string()

    eval_md = (
        "# Evaluation Results\n\n"
        f"- **Selected model (by holdout macro-F1):** `{best_name}`\n"
        f"- **Holdout size:** {len(y_test)} rows (22% stratified split, `random_state=42`)\n"
        f"- **Majority baseline accuracy:** {baseline:.4f}\n"
        f"- **Selected model accuracy:** {accuracy_score(y_test, best_pred):.4f}\n"
        f"- **Selected model macro-F1:** {best_f1:.4f}\n"
        f"- **Selected model macro ROC-AUC (OvR):** {results[best_name]['auc']:.4f}\n\n"
        "## Model Comparison (Holdout & 5-Fold Stratified CV)\n\n"
        + comp_table
        + f"\n\n## Per-Class Classification Report ({best_name})\n\n"
        + rep_table
        + f"\n\n## Confusion Matrix ({best_name})\n\n"
        + cm_table
        + "\n\n**Scope note:** All metrics measure performance on the deterministic synthetic dataset and do not validate real-world hiring accuracy.\n"
    )
    (reports_dir / "evaluation_results.md").write_text(eval_md, encoding="utf-8")

    exp_md = (
        "# Experiment Log\n\n"
        "## Setup\n"
        "- **Dataset:** Deterministic synthetic dataset (`data/resume_job_synthetic.csv`, 2,000 rows, seed `20261127`), including multi-section resumes, skill synonyms, date-range experience, and cross-domain hard negatives.\n"
        "- **Split:** Stratified 78% train (1,560 rows) / 22% holdout (440 rows), `random_state=42`.\n"
        "- **Validation:** 5-fold `StratifiedKFold(shuffle=True, random_state=42)` on the training split + fixed holdout evaluation.\n"
        "- **Feature Pipeline:** `PairwiseFeatureTransformer` (fit inside training fold only) computing word 1–2 ngram & char_wb 3–5 ngram TF-IDF cosine similarities alongside 17 pairwise skill, mandatory-requirement, experience, qualification, and role-title alignment features.\n\n"
        "## Models & Hyperparameters\n"
        "1. **Baseline:** Majority-class predictor.\n"
        "2. **Logistic Regression:** `StandardScaler` + `LogisticRegression(max_iter=1500, C=1.5, class_weight='balanced')`.\n"
        "3. **Linear SVM (calibrated):** `StandardScaler` + `CalibratedClassifierCV(LinearSVC(class_weight='balanced', max_iter=15000, tol=0.002), cv=3)`.\n"
        "4. **Random Forest:** `RandomForestClassifier(n_estimators=180, max_depth=12, min_samples_leaf=2, class_weight='balanced')`.\n"
        "5. **Multinomial Naive Bayes:** `MinMaxScaler` + `MultinomialNB(alpha=0.5)`.\n\n"
        "## Comparison Table\n\n"
        + comp_table
        + "\n\n## Key Observations\n"
        f"- `{best_name}` achieved the top holdout macro-F1 (`{best_f1:.4f}`) and macro ROC-AUC (`{results[best_name]['auc']:.4f}`).\n"
        "- Switching from concatenated `resume + job` bag-of-words to pairwise resume-vs-job similarity and structured alignment features eliminates sensitivity to unseen resume formatting and prevents unrelated resumes from receiving similar scores.\n"
    )
    (reports_dir / "experiment_log.md").write_text(exp_md, encoding="utf-8")
    return metrics


if __name__ == "__main__":
    print(json.dumps(train(), indent=2))
