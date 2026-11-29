"""Generate statistical EDA findings and plots from generated dataset."""
from pathlib import Path
import pandas as pd, matplotlib.pyplot as plt, seaborn as sns
from .generate_dataset import generate

ROOT=Path(__file__).resolve().parents[1]
LABELS=["Unsuitable","Partially Suitable","Suitable"]

def _split_set(val):
    s=str(val or "").strip()
    return set(x for x in s.split(";") if x)

def run():
    p=ROOT/"data"/"resume_job_synthetic.csv"
    if not p.exists(): generate(p)
    d=pd.read_csv(p); out=ROOT/"reports"; out.mkdir(exist_ok=True)
    d["mandatory_gap_count"]=d.apply(lambda x: len(_split_set(x.mandatory_skills)-_split_set(x.resume_skills)),axis=1)
    d["skill_overlap"]=d.apply(lambda x: len(_split_set(x.job_skills)&_split_set(x.resume_skills))/max(1,len(_split_set(x.job_skills))),axis=1)
    d["experience_gap"]=d.experience_years-d.required_experience_years

    counts=d.label.value_counts().reindex(LABELS,fill_value=0)
    pct=(counts/len(d)*100).round(1)
    cat_counts=d.category.value_counts()

    findings=[]
    findings.append(f"1. **Class imbalance:** {counts.to_dict()} ({pct.to_dict()} %). Because `Partially Suitable` is {pct['Partially Suitable']}% of rows, accuracy alone can look inflated; macro-F1 and per-class recall are essential.")
    findings.append(f"2. **Balanced job domains:** {cat_counts.to_dict()} across {len(cat_counts)} synthetic categories ({', '.join(f'`{c}`' for c in cat_counts.index)}), preventing domain skew in the synthetic set (though real job boards are not uniformly distributed).")
    findings.append(f"3. **Experience & gap effect:** Candidate experience spans {int(d.experience_years.min())}–{int(d.experience_years.max())} years (mean {d.experience_years.mean():.2f}, median {d.experience_years.median():.1f}). Mean `experience_gap` (`actual - required`) is {d[d.label=='Suitable'].experience_gap.mean():+.2f} yrs for Suitable vs {d[d.label=='Unsuitable'].experience_gap.mean():+.2f} yrs for Unsuitable.")
    findings.append(f"4. **Mandatory-skill bottleneck:** Mean mandatory-skill gap is {d.mandatory_gap_count.mean():.2f} (median {d.mandatory_gap_count.median():.0f}); {(d.mandatory_gap_count==0).mean()*100:.1f}% of pairs satisfy all mandatory skills. Under the rubric, any missing mandatory skill disqualifies `Suitable`.")
    findings.append(f"5. **Skill overlap separation:** Skill overlap ranges {d.skill_overlap.min():.2f}–{d.skill_overlap.max():.2f} (overall mean {d.skill_overlap.mean():.2f}, std {d.skill_overlap.std():.2f}). Mean overlap rises from {d[d.label=='Unsuitable'].skill_overlap.mean():.2f} (Unsuitable) to {d[d.label=='Partially Suitable'].skill_overlap.mean():.2f} (Partially Suitable) to {d[d.label=='Suitable'].skill_overlap.mean():.2f} (Suitable).")

    summary=d.groupby("label")[["skill_overlap","mandatory_gap_count","experience_years","required_experience_years","synthetic_rubric_score"]].agg(["mean","median","std"]).round(3)
    flat_summary=pd.DataFrame({
        "count":counts,
        "share_%":pct,
        "mean_overlap":d.groupby("label").skill_overlap.mean().reindex(LABELS).round(3),
        "mean_mandatory_gap":d.groupby("label").mandatory_gap_count.mean().reindex(LABELS).round(3),
        "mean_exp_years":d.groupby("label").experience_years.mean().reindex(LABELS).round(2),
        "mean_rubric_score":d.groupby("label").synthetic_rubric_score.mean().reindex(LABELS).round(3),
    })

    # Plot 1: Label distribution
    fig,ax=plt.subplots(figsize=(6,4))
    sns.barplot(x=counts.index,y=counts.values,hue=counts.index,palette="viridis",legend=False,ax=ax)
    for i,v in enumerate(counts.values):
        ax.text(i,v+10,f"{v} ({pct.iloc[i]}%)",ha="center",fontsize=9)
    ax.set_title("Synthetic Label Distribution"); ax.set_xlabel("Label"); ax.set_ylabel("Count")
    ax.set_ylim(0,counts.max()*1.15)
    plt.tight_layout(); plt.savefig(out/"eda_label_distribution.png"); plt.close(fig)

    # Plot 2: Job categories by label
    fig,ax=plt.subplots(figsize=(7,4.2))
    pd.crosstab(d.category,d.label)[LABELS].plot(kind="bar",stacked=True,colormap="viridis",ax=ax)
    ax.set_title("Synthetic Examples by Job Category and Label"); ax.set_xlabel("Category"); ax.set_ylabel("Count")
    plt.xticks(rotation=0); plt.tight_layout(); plt.savefig(out/"eda_job_categories.png"); plt.close(fig)

    # Plot 3: Mean experience by label
    fig,ax=plt.subplots(figsize=(6,4))
    exp_means=d.groupby("label")[["experience_years","required_experience_years"]].mean().reindex(LABELS)
    exp_means.plot(kind="bar",ax=ax)
    ax.set_title("Mean Candidate vs Required Experience by Label"); ax.set_xlabel("Label"); ax.set_ylabel("Years")
    plt.xticks(rotation=0); plt.tight_layout(); plt.savefig(out/"eda_experience_by_label.png"); plt.close(fig)

    # Plot 4: Skill overlap distribution by label
    fig,ax=plt.subplots(figsize=(6,4))
    sns.boxplot(data=d,x="label",y="skill_overlap",order=LABELS,hue="label",palette="viridis",legend=False,ax=ax)
    ax.set_title("Skill Overlap Distribution by Label"); ax.set_xlabel("Label"); ax.set_ylabel("Skill Overlap Ratio")
    plt.tight_layout(); plt.savefig(out/"eda_skill_overlap_by_label.png"); plt.close(fig)

    # Plot 5: Feature correlation heatmap
    fig,ax=plt.subplots(figsize=(6.4,5))
    corr=d[["skill_overlap","mandatory_gap_count","experience_years","required_experience_years","synthetic_rubric_score"]].corr()
    sns.heatmap(corr,annot=True,fmt=".2f",cmap="coolwarm",vmin=-1,vmax=1,ax=ax)
    ax.set_title("Feature Correlation Matrix (Synthetic Dataset)")
    plt.tight_layout(); plt.savefig(out/"eda_feature_correlation.png"); plt.close(fig)

    try:
        table_md=flat_summary.to_markdown()
    except ImportError:
        table_md=flat_summary.to_string()

    report=(
        "# Exploratory Data Analysis & Statistical Findings\n\n"
        f"Dataset: `data/resume_job_synthetic.csv` ({len(d)} rows, 5 job categories, deterministic synthetic rubric).\n\n"
        "## Key Statistical Findings\n\n"
        + "\n\n".join(findings)
        + "\n\n## Class-Level Summary Statistics\n\n"
        + table_md
        + "\n\n## Generated Visualizations\n"
        "- `reports/eda_label_distribution.png`\n"
        "- `reports/eda_job_categories.png`\n"
        "- `reports/eda_experience_by_label.png`\n"
        "- `reports/eda_skill_overlap_by_label.png`\n"
        "- `reports/eda_feature_correlation.png`\n\n"
        "**Caution:** These statistics describe the synthetic rubric dataset and cannot substitute for analysis of real employer hiring data.\n"
    )
    (out/"eda_findings.md").write_text(report,encoding="utf-8")
    return findings

if __name__=="__main__": print("\n".join(run()))
