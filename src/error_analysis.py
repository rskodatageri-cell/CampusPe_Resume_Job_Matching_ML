"""Generate a reproducible, case-specific error analysis of five holdout mistakes."""
import pandas as pd
from sklearn.model_selection import train_test_split
from .train import prepare, ROOT
import joblib

def _split_set(val):
    s=str(val or "").strip()
    return set(x for x in s.split(";") if x)

def _diagnose(r, actual, guess, probs):
    rs=_split_set(r.resume_skills); js=_split_set(r.job_skills); ms=_split_set(r.mandatory_skills)
    overlap=len(rs&js)/max(1,len(js))
    miss_mand=sorted(ms-rs)
    exp_gap=int(r.experience_years)-int(r.required_experience_years)
    rubric=float(r.synthetic_rubric_score)
    reasons=[]
    if abs(rubric-0.70)<=0.07 or abs(rubric-0.42)<=0.07:
        reasons.append(f"Rubric score ({rubric:.3f}) sits close to a class boundary (0.42/0.70) where +/-0.07 synthetic noise can flip labels")
    if miss_mand and actual=="Partially Suitable" and guess=="Unsuitable":
        reasons.append(f"Missing mandatory skill(s) ({', '.join(miss_mand)}) pushed the linear model toward Unsuitable despite {overlap:.0%} skill overlap")
    elif miss_mand:
        reasons.append(f"Missing mandatory skill(s): {', '.join(miss_mand)}")
    if exp_gap<0:
        reasons.append(f"Experience shortfall ({r.experience_years} vs {r.required_experience_years} required yrs) lowered predicted suitability")
    elif exp_gap>=0 and overlap>=0.5 and guess!=actual:
        reasons.append(f"High skill overlap ({overlap:.0%}) and sufficient experience ({r.experience_years} vs {r.required_experience_years} yrs) conflicted with qualification/noise factors")
    if not reasons:
        reasons.append(f"Boundary ambiguity between {actual} and {guess} (overlap {overlap:.0%}, rubric {rubric:.3f})")
    top_p=max(probs.items(), key=lambda kv: kv[1])
    reasons.append(f"Model confidence: {top_p[0]}={top_p[1]:.2f}, actual-class prob={probs.get(actual,0.0):.2f}")
    return "; ".join(reasons)+"."

def run():
    d=pd.read_csv(ROOT/"data"/"resume_job_synthetic.csv")
    X,y=prepare(d); _,Xtest,_,ytest=train_test_split(X,y,test_size=.22,random_state=42,stratify=y)
    # Keep original matching rows aligned to deterministic test split.
    _,dtest=train_test_split(d,test_size=.22,random_state=42,stratify=d.label)
    b=joblib.load(ROOT/"model.joblib"); pipe=b["pipeline"]
    pred=pipe.predict(Xtest)
    prob_matrix=pipe.predict_proba(Xtest)
    classes=list(pipe.classes_)

    all_errors=[]
    for ix,(actual,guess) in enumerate(zip(ytest,pred)):
        if actual!=guess:
            r=dtest.iloc[ix]
            probs={c:round(float(prob_matrix[ix][j]),3) for j,c in enumerate(classes)}
            rs=_split_set(r.resume_skills); ms=_split_set(r.mandatory_skills)
            all_errors.append({
                "case":int(r.pair_id),"category":r.category,"actual":actual,"predicted":guess,
                "prob_actual":probs.get(actual,0.0),"prob_predicted":probs.get(guess,0.0),
                "rubric_score":round(float(r.synthetic_rubric_score),3),
                "skills_resume":r.resume_skills,"skills_job":r.job_skills,
                "mandatory":r.mandatory_skills,"missing_mandatory":";".join(sorted(ms-rs)),
                "experience":int(r.experience_years),"required_experience":int(r.required_experience_years),
                "analysis":_diagnose(r,actual,guess,probs)
            })

    # Pick up to 5 diverse error cases across categories / error pairs when available
    selected=[]; seen_pairs=set()
    for row in all_errors:
        key=(row["actual"],row["predicted"],row["category"])
        if key not in seen_pairs:
            selected.append(row); seen_pairs.add(key)
        if len(selected)==5: break
    for row in all_errors:
        if len(selected)>=5: break
        if row not in selected: selected.append(row)

    reports_dir=ROOT/"reports"
    reports_dir.mkdir(exist_ok=True)
    df_five=pd.DataFrame(selected[:5])
    df_five.to_csv(reports_dir/"five_error_cases.csv",index=False)

    err_df=pd.DataFrame(all_errors)
    pair_summary=err_df.groupby(["actual","predicted"]).size().reset_index(name="count") if len(err_df) else pd.DataFrame(columns=["actual","predicted","count"])
    try:
        pair_md=pair_summary.to_markdown(index=False)
        five_md=df_five[["case","category","actual","predicted","prob_actual","prob_predicted","rubric_score","missing_mandatory","analysis"]].to_markdown(index=False)
    except ImportError:
        pair_md=pair_summary.to_string(index=False)
        five_md=df_five[["case","category","actual","predicted","prob_actual","prob_predicted","rubric_score","missing_mandatory","analysis"]].to_string(index=False)

    md=(
        "# Error Analysis (Holdout Set)\n\n"
        f"- **Total holdout examples:** {len(ytest)}\n"
        f"- **Misclassified examples:** {len(all_errors)} ({len(all_errors)/max(1,len(ytest))*100:.1f}%)\n"
        f"- **Model evaluated:** `{b['model_name']}`\n\n"
        "## Confusion Pattern Breakdown\n\n"
        + pair_md
        + "\n\n## Five Representative Error Cases\n\n"
        + five_md
        + "\n\n## Root-Cause Summary & Next Steps\n"
        "1. **Class-boundary noise:** Many errors occur near the synthetic `0.42` and `0.70` thresholds where `Uniform(-0.07, 0.07)` rubric noise flips adjacent labels (`Partially Suitable` vs `Unsuitable` or `Suitable`).\n"
        "2. **Soft vs hard gating:** ML classifiers blend skill overlap, TF-IDF cosine similarities, and experience features smoothly, whereas the synthetic rubric enforces a hard `mandatory_missing == 0` gate for `Suitable`.\n"
        "3. **Recommended fixes:** Tune probability decision thresholds on cross-validation and evaluate on real human-annotated resume/JD pairs.\n"
    )
    (reports_dir/"error_analysis.md").write_text(md,encoding="utf-8")

if __name__=="__main__": run()
