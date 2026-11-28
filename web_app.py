"""Self-contained Starlette web UI with direct PDF upload and dynamic input-driven graphs & evaluation."""
import argparse
import csv
import io
import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
REPORTS = ROOT / "reports"


def _ensure_venv():
    if os.environ.get("CAMPUSPE_IN_VENV") == "1":
        return
    for cand in (ROOT / ".venv" / "Scripts" / "python.exe", ROOT / ".venv" / "bin" / "python"):
        if cand.exists() and Path(sys.executable).resolve() != cand.resolve():
            env = os.environ.copy()
            env["CAMPUSPE_IN_VENV"] = "1"
            raise SystemExit(subprocess.call([str(cand), str(Path(__file__).resolve()), *sys.argv[1:]], cwd=ROOT, env=env))


if __name__ == "__main__":
    _ensure_venv()

from starlette.applications import Starlette
from starlette.responses import HTMLResponse, JSONResponse, FileResponse
from starlette.routing import Route
import uvicorn
from src.charts import render_batch_charts, render_single_input_charts
from src.predictor import evaluate_labeled_pairs, extract_pdf_text, predict

HTML_PAGE = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>CampusPe Resume–Job Suitability ML</title>
<style>
  :root {
    --bg: #0f172a; --card: #1e293b; --card2: #0b1220; --border: #334155;
    --text: #f1f5f9; --muted: #94a3b8; --accent: #6366f1; --accent2: #4f46e5;
    --green: #10b981; --amber: #f59e0b; --red: #ef4444;
  }
  * { box-sizing: border-box; }
  body { margin: 0; font-family: system-ui, -apple-system, Segoe UI, Roboto, sans-serif; background: var(--bg); color: var(--text); line-height: 1.5; }
  header { padding: 18px 28px; border-bottom: 1px solid var(--border); background: #0b1120; }
  header h1 { margin: 0; font-size: 1.35rem; }
  header p { margin: 2px 0 0; color: var(--muted); font-size: 0.85rem; }
  .tabs { display: flex; flex-wrap: wrap; gap: 8px; padding: 12px 28px; background: #111827; border-bottom: 1px solid var(--border); }
  .tab-btn { background: transparent; color: var(--muted); border: 1px solid var(--border); padding: 8px 14px; border-radius: 8px; cursor: pointer; font-weight: 600; font-size: 0.88rem; }
  .tab-btn.active { background: var(--accent); color: #fff; border-color: var(--accent); }
  .container { max-width: 1240px; margin: 22px auto; padding: 0 20px 48px; }
  .tab-panel { display: none; }
  .tab-panel.active { display: block; }
  .grid2 { display: grid; grid-template-columns: repeat(auto-fit, minmax(340px, 1fr)); gap: 18px; }
  .card { background: var(--card); border: 1px solid var(--border); border-radius: 12px; padding: 18px; }
  .card h2, .card h3 { margin-top: 0; font-size: 1.05rem; }
  .dropzone { border: 2px dashed #475569; border-radius: 10px; padding: 18px; text-align: center; background: var(--card2); cursor: pointer; transition: border-color .2s; display: block; }
  .dropzone:hover, .dropzone.drag { border-color: var(--accent); }
  .dropzone input[type=file] { display: none; }
  .file-badge { margin-top: 8px; font-size: 0.85rem; color: #a5b4fc; font-weight: 600; }
  textarea, select { width: 100%; background: var(--card2); color: var(--text); border: 1px solid var(--border); border-radius: 8px; padding: 8px 10px; font-family: inherit; font-size: 0.9rem; }
  textarea { min-height: 170px; resize: vertical; }
  .row-actions { display: flex; flex-wrap: wrap; gap: 8px; margin-top: 10px; align-items: center; }
  .btn { background: var(--accent); color: #fff; border: none; border-radius: 8px; padding: 9px 15px; font-weight: 600; cursor: pointer; font-size: 0.9rem; }
  .btn:hover { background: var(--accent2); }
  .btn-secondary { background: #334155; color: #e2e8f0; }
  .btn-secondary:hover { background: #475569; }
  .btn-lg { width: 100%; padding: 13px; font-size: 1rem; margin-top: 16px; }
  .metrics { display: grid; grid-template-columns: repeat(auto-fit, minmax(175px, 1fr)); gap: 14px; margin-top: 16px; }
  .metric-box { background: var(--card2); border: 1px solid var(--border); border-radius: 10px; padding: 14px; }
  .metric-label { font-size: 0.8rem; color: var(--muted); }
  .metric-val { font-size: 1.55rem; font-weight: 700; margin-top: 4px; }
  .badge { display: inline-block; padding: 4px 10px; border-radius: 999px; font-size: 0.85rem; font-weight: 700; }
  .badge-suitable { background: rgba(16,185,129,.2); color: #34d399; border: 1px solid #10b981; }
  .badge-partial { background: rgba(245,158,11,.2); color: #fbbf24; border: 1px solid #f59e0b; }
  .badge-unsuitable { background: rgba(239,68,68,.2); color: #f87171; border: 1px solid #ef4444; }
  .pill { display: inline-block; padding: 3px 9px; margin: 3px; border-radius: 999px; font-size: 0.8rem; background: #1e293b; border: 1px solid #475569; }
  .pill-ok { border-color: #10b981; color: #6ee7b7; }
  .pill-miss { border-color: #f59e0b; color: #fcd34d; }
  .pill-mand { border-color: #ef4444; color: #fca5a5; }
  .pill-extra { border-color: #6366f1; color: #c7d2fe; }
  .bar-wrap { background: #1e293b; border-radius: 6px; height: 10px; overflow: hidden; margin-top: 4px; }
  .bar-fill { height: 100%; background: var(--accent); }
  .alert { padding: 10px 14px; border-radius: 8px; margin-top: 12px; font-size: 0.9rem; }
  .alert-info { background: rgba(99,102,241,.15); border: 1px solid #6366f1; }
  .alert-warn { background: rgba(245,158,11,.15); border: 1px solid #f59e0b; color: #fde68a; }
  .alert-err { background: rgba(239,68,68,.15); border: 1px solid #ef4444; color: #fecaca; }
  .img-grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(360px, 1fr)); gap: 16px; margin-top: 16px; }
  .img-card { background: var(--card2); border: 1px solid var(--border); border-radius: 10px; padding: 12px; text-align: center; }
  .img-card img { max-width: 100%; border-radius: 6px; background: #fff; }
  table { width: 100%; border-collapse: collapse; margin-top: 10px; font-size: 0.85rem; }
  th, td { border: 1px solid var(--border); padding: 7px 9px; text-align: left; vertical-align: top; }
  th { background: #0b1120; color: #cbd5e1; }
  .md-box { white-space: pre-wrap; font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace; font-size: 0.84rem; background: var(--card2); padding: 14px; border-radius: 8px; border: 1px solid var(--border); overflow-x: auto; }
  details { margin-top: 10px; }
  summary { cursor: pointer; color: #a5b4fc; font-weight: 600; font-size: 0.88rem; }
</style>
</head>
<body>
<header>
  <div>
    <h1>CampusPe Resume–Job Suitability ML</h1>
    <p>Upload 1 or more Resume PDFs + Job Description — all graphs, model comparisons &amp; evaluation metrics are computed live from your input</p>
  </div>
</header>

<div class="tabs">
  <button class="tab-btn active" onclick="showTab('pred', this)">1. Upload PDF &amp; Live Graphs</button>
  <button class="tab-btn" onclick="showTab('eval', this)">2. Live Evaluation (Given Inputs)</button>
  <button class="tab-btn" onclick="showTab('bench', this)">3. Training Reference Reports</button>
  <button class="tab-btn" onclick="showTab('docs', this)">4. Critical Thinking &amp; Methodology</button>
</div>

<div class="container">
  <div id="tab-pred" class="tab-panel active">
    <div class="grid2">
      <div class="card">
        <h2>Step 1: Upload Resume PDF(s)</h2>
        <label class="dropzone" id="resume-drop" for="resume-file">
          <div><strong>Click to select 1 or multiple Resume PDFs</strong> (or drag &amp; drop)</div>
          <div style="font-size:0.82rem;color:var(--muted);margin-top:4px;">Supports .pdf and .txt • Multiple PDFs generate batch ranking &amp; comparison graphs</div>
          <div id="resume-file-name" class="file-badge">No file selected</div>
          <input id="resume-file" type="file" accept=".pdf,.txt" multiple />
        </label>
        <details>
          <summary>Optional: Paste resume text instead of uploading PDF</summary>
          <textarea id="resume-text" placeholder="Optional fallback: paste resume text here if not uploading a PDF..."></textarea>
        </details>
      </div>

      <div class="card">
        <h2>Step 2: Job Description (Text or PDF)</h2>
        <textarea id="job-text" placeholder="Paste the full job description (role, required skills, mandatory skills, minimum experience, qualification)..."></textarea>
        <div class="row-actions">
          <label class="btn btn-secondary" for="job-file" style="display:inline-block;">Upload JD PDF/TXT</label>
          <input id="job-file" type="file" accept=".pdf,.txt" style="display:none;" />
          <span id="job-file-name" style="font-size:0.82rem;color:var(--muted);"></span>
          <button type="button" class="btn btn-secondary" onclick="loadSample('python')">Sample Python JD</button>
          <button type="button" class="btn btn-secondary" onclick="loadSample('ml')">Sample ML JD</button>
          <button type="button" class="btn btn-secondary" onclick="clearAll()">Clear</button>
        </div>
      </div>
    </div>

    <button id="analyse-btn" class="btn btn-lg" onclick="runPredict()">Analyse &amp; Generate Live Graphs</button>
    <div id="error-box"></div>

    <div id="result-area" style="display:none;margin-top:20px;">
      <div id="batch-summary-card" class="card" style="display:none;margin-bottom:18px;">
        <h2>Batch Comparison Across Uploaded Resumes</h2>
        <div id="batch-stats" class="metrics"></div>
        <div id="batch-table-wrap" style="overflow-x:auto;margin-top:12px;"></div>
        <div id="batch-charts" class="img-grid"></div>
      </div>

      <div class="card">
        <div style="display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:10px;">
          <h2 id="focused-title" style="margin:0;">Candidate Analysis</h2>
          <div id="candidate-selector-wrap" style="display:none;min-width:260px;">
            <select id="candidate-select" onchange="renderFocusedCandidate(this.value)"></select>
          </div>
        </div>

        <div class="metrics">
          <div class="metric-box">
            <div class="metric-label">Matching Score</div>
            <div id="res-score" class="metric-val">-</div>
          </div>
          <div class="metric-box">
            <div class="metric-label">Suitability Band</div>
            <div id="res-band" class="metric-val">-</div>
          </div>
          <div class="metric-box">
            <div class="metric-label">Class Probabilities</div>
            <div id="res-probs" style="margin-top:6px;font-size:0.84rem;"></div>
          </div>
        </div>

        <div id="res-expl" class="alert alert-info"></div>
        <div id="res-notes"></div>

        <div class="grid2" style="margin-top:16px;">
          <div class="card" style="background:var(--card2);">
            <h3>Matched Job Skills</h3>
            <div id="res-matched"></div>
            <h3 style="margin-top:14px;">Missing Job Skills</h3>
            <div id="res-missing"></div>
            <h3 style="margin-top:14px;">Additional Resume Skills</h3>
            <div id="res-extra"></div>
          </div>
          <div class="card" style="background:var(--card2);">
            <h3>Potential Missing Mandatory Skills</h3>
            <div id="res-mandatory"></div>
            <h3 style="margin-top:14px;">Experience &amp; Qualification</h3>
            <div id="res-exp-qual" style="font-size:0.9rem;"></div>
          </div>
        </div>

        <h3 style="margin-top:20px;">Dynamic Graphs Generated From Given Input</h3>
        <div id="live-charts" class="img-grid"></div>

        <h3 style="margin-top:20px;">Live Model Comparison on Given Input</h3>
        <div id="live-model-table" style="overflow-x:auto;"></div>

        <details style="margin-top:14px;">
          <summary>Inspect extracted Resume PDF text &amp; download JSON</summary>
          <div class="row-actions" style="margin-bottom:8px;">
            <button type="button" class="btn btn-secondary" onclick="downloadJson()">Download prediction_result.json</button>
          </div>
          <div id="res-preview" class="md-box"></div>
        </details>
      </div>
    </div>
  </div>

  <div id="tab-eval" class="tab-panel">
    <div class="card">
      <h2>Live Evaluation on Your Given Inputs</h2>
      <p style="color:var(--muted);font-size:0.9rem;margin-top:0;">
        Evaluation metrics like <strong>Accuracy, Macro-F1, and Confusion Matrix</strong> require actual ground-truth labels for your inputs.
        Either label the Resume PDFs you uploaded in Tab 1 below, or upload a labeled CSV (<code>resume,job_description,label</code>).
      </p>

      <div class="grid2">
        <div class="card" style="background:var(--card2);">
          <h3>Option A: Label Your Uploaded Resumes</h3>
          <div id="label-uploaded-list" style="font-size:0.88rem;color:var(--muted);">Upload Resume PDF(s) and click Analyse in Tab 1 first.</div>
          <button type="button" class="btn" style="margin-top:10px;" onclick="evaluateUploaded()">Compute Live Evaluation on Uploaded Resumes</button>
        </div>

        <div class="card" style="background:var(--card2);">
          <h3>Option B: Upload Labeled CSV Dataset</h3>
          <p style="font-size:0.84rem;color:var(--muted);">Columns required: <code>resume</code>, <code>job_description</code>, <code>label</code> (<code>Suitable</code>, <code>Partially Suitable</code>, or <code>Unsuitable</code>).</p>
          <input id="eval-csv-file" type="file" accept=".csv" />
          <div style="margin-top:10px;">
            <button type="button" class="btn" onclick="evaluateCsv()">Evaluate Uploaded CSV</button>
          </div>
        </div>
      </div>

      <div id="live-eval-error"></div>
      <div id="live-eval-output" style="display:none;margin-top:18px;">
        <h3>Live Model Evaluation Results (<span id="eval-count"></span>)</h3>
        <div id="live-eval-table" style="overflow-x:auto;"></div>
        <div id="live-eval-charts" class="img-grid"></div>
        <h3 style="margin-top:16px;">Live Misclassified Cases on Given Input</h3>
        <div id="live-eval-errors" style="overflow-x:auto;"></div>
      </div>
    </div>
  </div>

  <div id="tab-bench" class="tab-panel">
    <div class="card">
      <h2>Training-Run Reference Reports (Synthetic Training Set Only)</h2>
      <p style="color:var(--muted);font-size:0.86rem;margin-top:0;">These charts and logs summarize the model training run on <code>data/resume_job_synthetic.csv</code>. For graphs and metrics on your own resumes, use Tabs 1 and 2.</p>
      <div id="md-eval" class="md-box">Loading...</div>
      <div class="img-grid">
        <div class="img-card"><h4>Training Model Comparison</h4><img src="/reports/model_comparison.png" alt="Model Comparison" /></div>
        <div class="img-card"><h4>Training Confusion Matrix</h4><img src="/reports/confusion_matrix.png" alt="Confusion Matrix" /></div>
      </div>
    </div>
    <div class="card" style="margin-top:16px;">
      <h2>Training EDA Findings &amp; Graphs</h2>
      <div id="md-eda" class="md-box">Loading...</div>
      <div class="img-grid">
        <div class="img-card"><h4>Label Distribution</h4><img src="/reports/eda_label_distribution.png" alt="Label Distribution" /></div>
        <div class="img-card"><h4>Job Categories</h4><img src="/reports/eda_job_categories.png" alt="Job Categories" /></div>
        <div class="img-card"><h4>Experience by Label</h4><img src="/reports/eda_experience_by_label.png" alt="Experience by Label" /></div>
        <div class="img-card"><h4>Skill Overlap by Label</h4><img src="/reports/eda_skill_overlap_by_label.png" alt="Skill Overlap by Label" /></div>
        <div class="img-card"><h4>Feature Correlation</h4><img src="/reports/eda_feature_correlation.png" alt="Feature Correlation" /></div>
      </div>
    </div>
    <div class="card" style="margin-top:16px;">
      <h2>Experiment Log &amp; Training Error Analysis</h2>
      <div id="md-exp" class="md-box">Loading...</div>
      <div id="md-err" class="md-box" style="margin-top:12px;">Loading...</div>
      <div id="err-table-wrap" style="overflow-x:auto;margin-top:12px;"></div>
    </div>
  </div>

  <div id="tab-docs" class="tab-panel">
    <div class="card">
      <h2>Dataset Preparation Methodology</h2>
      <div id="md-dataset" class="md-box">Loading...</div>
    </div>
    <div class="card" style="margin-top:16px;">
      <h2>Critical Thinking Answers</h2>
      <div id="md-crit" class="md-box">Loading...</div>
    </div>
    <div class="card" style="margin-top:16px;">
      <h2>README: Dependencies, Assumptions, Limitations &amp; AI Disclosure</h2>
      <div id="md-readme" class="md-box">Loading...</div>
    </div>
  </div>
</div>

<script>
let lastPayload = null;
let lastJobText = "";
const SAMPLE_JDS = {
  python: "Role: Python Backend Developer (Junior)\\nRequired skills: Python, SQL, Flask, FastAPI, REST API, Git, Docker, Linux, Unit Testing.\\nMandatory skills: Python, SQL, Git.\\nMinimum experience: 1 years.\\nQualification: BTech / MCA / BSc Computer Science or relevant IT degree.",
  ml: "Role: Machine Learning Intern / Junior Data Scientist\\nRequired skills: Python, SQL, Pandas, NumPy, Scikit-learn, Machine Learning, Statistics, Data Visualization, Git.\\nMandatory skills: Python, Machine Learning, Pandas.\\nMinimum experience: 0 years.\\nQualification: BTech / MSc / MCA in Computer Science or Data Science."
};

function showTab(id, btn) {
  document.querySelectorAll('.tab-panel').forEach(p => p.classList.remove('active'));
  document.querySelectorAll('.tab-btn').forEach(b => b.classList.remove('active'));
  document.getElementById('tab-' + id).classList.add('active');
  btn.classList.add('active');
}

const rInput = document.getElementById('resume-file');
const rDrop = document.getElementById('resume-drop');
function updateFileLabel() {
  const files = Array.from(rInput.files || []);
  document.getElementById('resume-file-name').textContent = files.length
    ? files.map(f => `${f.name} (${(f.size/1024).toFixed(1)} KB)`).join(' • ')
    : 'No file selected';
}
rInput.addEventListener('change', updateFileLabel);
rDrop.addEventListener('dragover', e => { e.preventDefault(); rDrop.classList.add('drag'); });
rDrop.addEventListener('dragleave', () => rDrop.classList.remove('drag'));
rDrop.addEventListener('drop', e => {
  e.preventDefault(); rDrop.classList.remove('drag');
  if (e.dataTransfer.files.length) { rInput.files = e.dataTransfer.files; updateFileLabel(); }
});

const jInput = document.getElementById('job-file');
jInput.addEventListener('change', () => {
  const f = jInput.files[0];
  document.getElementById('job-file-name').textContent = f ? `JD file: ${f.name}` : '';
});

function loadSample(key) { document.getElementById('job-text').value = SAMPLE_JDS[key]; }

function clearAll() {
  rInput.value = ''; jInput.value = '';
  updateFileLabel();
  document.getElementById('job-file-name').textContent = '';
  document.getElementById('resume-text').value = '';
  document.getElementById('job-text').value = '';
  document.getElementById('error-box').innerHTML = '';
  document.getElementById('result-area').style.display = 'none';
  lastPayload = null;
}

function pills(arr, cls, emptyMsg) {
  if (!arr || !arr.length) return `<span style="color:var(--muted);font-size:0.88rem;">${emptyMsg}</span>`;
  return arr.map(x => `<span class="pill ${cls}">${x}</span>`).join('');
}

function renderFocusedCandidate(idxStr) {
  if (!lastPayload || !lastPayload.items || !lastPayload.items.length) return;
  const idx = parseInt(idxStr, 10) || 0;
  const data = lastPayload.items[idx];
  document.getElementById('focused-title').textContent = `Candidate Analysis: ${data.candidate_name || 'Resume'}`;
  document.getElementById('res-score').textContent = `${data.matching_score}/100`;
  const cls = data.suitability === 'Suitable' ? 'badge-suitable' : (data.suitability === 'Partially Suitable' ? 'badge-partial' : 'badge-unsuitable');
  document.getElementById('res-band').innerHTML = `<span class="badge ${cls}">${data.suitability}</span>`;
  const cp = data.class_probabilities || {};
  document.getElementById('res-probs').innerHTML = ['Suitable', 'Partially Suitable', 'Unsuitable'].map(k => {
    const pct = ((cp[k] || 0) * 100).toFixed(1);
    return `<div style="margin-bottom:5px;">${k}: <strong>${pct}%</strong><div class="bar-wrap"><div class="bar-fill" style="width:${pct}%"></div></div></div>`;
  }).join('');
  document.getElementById('res-expl').textContent = data.prediction_explanation;
  document.getElementById('res-notes').innerHTML = (data.limitations_notes && data.limitations_notes.length)
    ? `<div class="alert alert-warn"><strong>Review notes:</strong> ${data.limitations_notes.join(' ')}</div>` : '';
  document.getElementById('res-matched').innerHTML = pills(data.matched_skills, 'pill-ok', 'No known skill matches extracted.');
  document.getElementById('res-missing').innerHTML = pills(data.missing_skills, 'pill-miss', 'None detected.');
  document.getElementById('res-extra').innerHTML = pills(data.extra_resume_skills, 'pill-extra', 'None detected.');
  document.getElementById('res-mandatory').innerHTML = pills(data.missing_mandatory_requirements, 'pill-mand', 'None missing from explicit mandatory wording.');
  const exp = data.experience_assessment || {};
  const qual = data.qualification_assessment || {};
  document.getElementById('res-exp-qual').innerHTML =
    `<p><strong>Experience:</strong> ${exp.status || '-'} (Resume: ${exp.resume_years ?? 'Not stated'} yrs, Job min: ${exp.job_minimum_years ?? 'Not stated'} yrs)</p>` +
    `<p><strong>Qualification:</strong> ${qual.status || '-'} (Detected: ${qual.detected_resume_qualification ?? 'Not stated'})</p>`;

  const charts = data.charts || {};
  document.getElementById('live-charts').innerHTML = [
    ['Pairwise Feature Alignment', charts.alignment_chart],
    ['Model Comparison on Given Input', charts.models_chart],
    ['Skill Distribution', charts.skills_chart],
  ].filter(x => x[1]).map(([title, src]) => `<div class="img-card"><h4>${title}</h4><img src="${src}" alt="${title}" /></div>`).join('');

  const mRows = data.model_comparison_on_input || [];
  if (mRows.length) {
    document.getElementById('live-model-table').innerHTML = `<table><thead><tr><th>Model</th><th>Predicted Class</th><th>Score (0-100)</th><th>P(Suitable)</th><th>P(Partially Suitable)</th><th>P(Unsuitable)</th></tr></thead><tbody>` +
      mRows.map(r => `<tr><td>${r.model}</td><td>${r.predicted_class}</td><td>${r.matching_score}/100</td><td>${(r.probabilities['Suitable']*100).toFixed(1)}%</td><td>${(r.probabilities['Partially Suitable']*100).toFixed(1)}%</td><td>${(r.probabilities['Unsuitable']*100).toFixed(1)}%</td></tr>`).join('') +
      `</tbody></table>`;
  }
  document.getElementById('res-preview').textContent = data.extracted_resume_preview || '(Text input used)';
}

function populateEvalLabels() {
  const wrap = document.getElementById('label-uploaded-list');
  if (!lastPayload || !lastPayload.items || !lastPayload.items.length) {
    wrap.innerHTML = 'Upload Resume PDF(s) and click Analyse in Tab 1 first.';
    return;
  }
  wrap.innerHTML = `<table><thead><tr><th>Resume</th><th>Predicted</th><th>Actual Label (Your Ground Truth)</th></tr></thead><tbody>` +
    lastPayload.items.map((it, i) => `<tr><td>${it.candidate_name}</td><td>${it.suitability} (${it.matching_score}/100)</td><td><select id="gt-lbl-${i}"><option value="Suitable"${it.suitability==='Suitable'?' selected':''}>Suitable</option><option value="Partially Suitable"${it.suitability==='Partially Suitable'?' selected':''}>Partially Suitable</option><option value="Unsuitable"${it.suitability==='Unsuitable'?' selected':''}>Unsuitable</option></select></td></tr>`).join('') +
    `</tbody></table>`;
}

async function runPredict() {
  const errBox = document.getElementById('error-box');
  errBox.innerHTML = '';
  const fd = new FormData();
  for (const f of Array.from(rInput.files || [])) fd.append('resume_pdfs', f);
  fd.append('resume_text', document.getElementById('resume-text').value);
  if (jInput.files[0]) fd.append('job_pdf', jInput.files[0]);
  fd.append('job_text', document.getElementById('job-text').value);

  const btn = document.getElementById('analyse-btn');
  btn.disabled = true; btn.textContent = 'Analysing & rendering live graphs...';
  try {
    const res = await fetch('/api/predict', { method: 'POST', body: fd });
    const data = await res.json();
    if (!res.ok) throw new Error(data.error || 'Prediction failed');
    lastPayload = data;
    lastJobText = data.job_text_used || '';
    document.getElementById('result-area').style.display = 'block';

    const batchCard = document.getElementById('batch-summary-card');
    const selWrap = document.getElementById('candidate-selector-wrap');
    if (data.items.length > 1) {
      batchCard.style.display = 'block';
      selWrap.style.display = 'block';
      const st = data.batch_stats || {};
      document.getElementById('batch-stats').innerHTML = [
        ['Uploaded Resumes', st.count],
        ['Mean Score', `${st.mean_score}/100`],
        ['Median Score', `${st.median_score}/100`],
        ['Range (Min–Max)', `${st.min_score}–${st.max_score}`],
      ].map(([k, v]) => `<div class="metric-box"><div class="metric-label">${k}</div><div class="metric-val">${v}</div></div>`).join('');
      document.getElementById('batch-table-wrap').innerHTML = `<table><thead><tr><th>Rank</th><th>Candidate</th><th>Score</th><th>Suitability</th><th>Matched Skills</th><th>Missing Mandatory</th><th>Experience (yrs)</th></tr></thead><tbody>` +
        data.items.map((it, idx) => `<tr><td>${idx+1}</td><td>${it.candidate_name}</td><td><strong>${it.matching_score}/100</strong></td><td>${it.suitability}</td><td>${it.matched_skills.join(', ') || '-'}</td><td>${it.missing_mandatory_requirements.join(', ') || 'None'}</td><td>${it.experience_assessment.resume_years ?? 'Not stated'}</td></tr>`).join('') +
        `</tbody></table>`;
      const bc = data.batch_charts || {};
      document.getElementById('batch-charts').innerHTML = [
        ['Candidate Ranking', bc.batch_ranking_chart],
        ['Batch Suitability Breakdown', bc.batch_distribution_chart],
      ].filter(x => x[1]).map(([t, s]) => `<div class="img-card"><h4>${t}</h4><img src="${s}" alt="${t}" /></div>`).join('');
    } else {
      batchCard.style.display = 'none';
      selWrap.style.display = 'none';
    }

    const sel = document.getElementById('candidate-select');
    sel.innerHTML = data.items.map((it, i) => `<option value="${i}">${it.candidate_name} (${it.matching_score}/100)</option>`).join('');
    renderFocusedCandidate(0);
    populateEvalLabels();
  } catch (e) {
    errBox.innerHTML = `<div class="alert alert-err">${e.message}</div>`;
  } finally {
    btn.disabled = false; btn.textContent = 'Analyse & Generate Live Graphs';
  }
}

function renderLiveEvalResult(d) {
  document.getElementById('live-eval-output').style.display = 'block';
  document.getElementById('eval-count').textContent = `${d.sample_count} labeled input(s), best model: ${d.selected_model}`;
  document.getElementById('live-eval-table').innerHTML = `<table><thead><tr><th>Model</th><th>Accuracy</th><th>Macro Precision</th><th>Macro Recall</th><th>Macro-F1</th></tr></thead><tbody>` +
    d.model_comparison.map(r => `<tr><td>${r.model}</td><td>${(r.accuracy*100).toFixed(1)}%</td><td>${(r.macro_precision*100).toFixed(1)}%</td><td>${(r.macro_recall*100).toFixed(1)}%</td><td>${(r.macro_f1*100).toFixed(1)}%</td></tr>`).join('') +
    `</tbody></table>`;
  document.getElementById('live-eval-charts').innerHTML = [
    ['Live Confusion Matrix (Given Input)', d.confusion_matrix_chart],
    ['Live Model Comparison (Given Input)', d.model_comparison_chart],
  ].map(([t, s]) => `<div class="img-card"><h4>${t}</h4><img src="${s}" alt="${t}" /></div>`).join('');
  document.getElementById('live-eval-errors').innerHTML = d.error_cases.length
    ? `<table><thead><tr><th>Item</th><th>Actual</th><th>Predicted</th><th>Score</th><th>Matched Skills</th><th>Missing Mandatory</th></tr></thead><tbody>` +
      d.error_cases.map(r => `<tr><td>${r.item}</td><td>${r.actual}</td><td>${r.predicted}</td><td>${r.matching_score}/100</td><td>${r.matched_skills || '-'}</td><td>${r.missing_mandatory || 'None'}</td></tr>`).join('') +
      `</tbody></table>`
    : `<div class="alert alert-info">Zero misclassifications on your provided labeled inputs!</div>`;
}

async function evaluateUploaded() {
  const err = document.getElementById('live-eval-error');
  err.innerHTML = '';
  if (!lastPayload || !lastPayload.items || !lastPayload.items.length) {
    err.innerHTML = '<div class="alert alert-err">Upload Resume PDF(s) and run Analyse in Tab 1 first.</div>';
    return;
  }
  const pairs = lastPayload.items.map((it, i) => ({
    candidate_name: it.candidate_name,
    resume: it.full_resume_text,
    job_description: lastJobText,
    label: document.getElementById(`gt-lbl-${i}`).value,
  }));
  try {
    const res = await fetch('/api/evaluate', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ pairs }) });
    const d = await res.json();
    if (!res.ok) throw new Error(d.error || 'Evaluation failed');
    renderLiveEvalResult(d);
  } catch (e) {
    err.innerHTML = `<div class="alert alert-err">${e.message}</div>`;
  }
}

async function evaluateCsv() {
  const err = document.getElementById('live-eval-error');
  err.innerHTML = '';
  const f = document.getElementById('eval-csv-file').files[0];
  if (!f) { err.innerHTML = '<div class="alert alert-err">Please choose a CSV file first.</div>'; return; }
  const fd = new FormData();
  fd.append('csv_file', f);
  try {
    const res = await fetch('/api/evaluate', { method: 'POST', body: fd });
    const d = await res.json();
    if (!res.ok) throw new Error(d.error || 'CSV evaluation failed');
    renderLiveEvalResult(d);
  } catch (e) {
    err.innerHTML = `<div class="alert alert-err">${e.message}</div>`;
  }
}

function downloadJson() {
  if (!lastPayload) return;
  const blob = new Blob([JSON.stringify(lastPayload, null, 2)], { type: 'application/json' });
  const a = document.createElement('a');
  a.href = URL.createObjectURL(blob);
  a.download = 'prediction_result.json';
  a.click();
}

async function loadReports() {
  try {
    const res = await fetch('/api/reports');
    const d = await res.json();
    document.getElementById('md-dataset').textContent = d.dataset_methodology || '';
    document.getElementById('md-eda').textContent = d.eda_findings || '';
    document.getElementById('md-eval').textContent = d.evaluation_results || '';
    document.getElementById('md-exp').textContent = d.experiment_log || '';
    document.getElementById('md-err').textContent = d.error_analysis || '';
    document.getElementById('md-crit').textContent = d.critical_thinking || '';
    document.getElementById('md-readme').textContent = d.readme || '';
    if (d.five_error_cases && d.five_error_cases.length) {
      const cols = Object.keys(d.five_error_cases[0]);
      const ths = cols.map(c => `<th>${c}</th>`).join('');
      const trs = d.five_error_cases.map(r => `<tr>${cols.map(c => `<td>${r[c] ?? ''}</td>`).join('')}</tr>`).join('');
      document.getElementById('err-table-wrap').innerHTML = `<table><thead><tr>${ths}</tr></thead><tbody>${trs}</tbody></table>`;
    }
  } catch (e) { console.error(e); }
}
loadReports();
</script>
</body>
</html>
"""


async def index(request):
    return HTMLResponse(HTML_PAGE, headers={"Cache-Control": "no-store, no-cache, must-revalidate"})


async def health(request):
    return JSONResponse({"status": "ok"})


async def _extract_upload(upload, label):
    raw = await upload.read()
    if not raw:
        return None, 0
    if upload.filename.lower().endswith(".pdf"):
        extracted, pages = extract_pdf_text(raw)
        if not extracted:
            raise ValueError(f"{label} ({upload.filename}) contains no extractable text (may be image-only/scanned).")
        return extracted, pages
    return raw.decode("utf-8", errors="replace").strip(), 1


async def api_predict(request):
    try:
        form = await request.form()
        job_upload = form.get("job_pdf")
        if job_upload is not None and getattr(job_upload, "filename", ""):
            job_text, _ = await _extract_upload(job_upload, "Job description")
        else:
            job_text = str(form.get("job_text") or "").strip()
        if not job_text:
            return JSONResponse({"error": "Please enter or upload a Job Description."}, status_code=400)

        resumes = []
        for upload in form.getlist("resume_pdfs"):
            if getattr(upload, "filename", ""):
                txt, pages = await _extract_upload(upload, "Resume")
                if txt:
                    resumes.append((upload.filename, txt, pages))
        if not resumes:
            single_upload = form.get("resume_pdf")
            if single_upload is not None and getattr(single_upload, "filename", ""):
                txt, pages = await _extract_upload(single_upload, "Resume")
                if txt:
                    resumes.append((single_upload.filename, txt, pages))
        if not resumes:
            pasted = str(form.get("resume_text") or "").strip()
            if pasted:
                resumes.append(("Pasted Resume", pasted, 0))
        if not resumes:
            return JSONResponse({"error": "Please upload one or more Resume PDFs (or paste resume text)."}, status_code=400)

        items = []
        for name, r_txt, pages in resumes:
            res = predict(r_txt, job_text)
            res["candidate_name"] = name
            res["full_resume_text"] = r_txt
            res["extracted_resume_preview"] = r_txt[:1500]
            if pages:
                res["resume_pdf_pages"] = pages
            res["charts"] = render_single_input_charts(res)
            items.append(res)

        items.sort(key=lambda x: x["matching_score"], reverse=True)
        scores = [x["matching_score"] for x in items]
        sorted_scores = sorted(scores)
        n = len(sorted_scores)
        median_sc = sorted_scores[n // 2] if n % 2 == 1 else round((sorted_scores[n // 2 - 1] + sorted_scores[n // 2]) / 2, 1)

        payload = {
            "items": items,
            "job_text_used": job_text,
            "batch_stats": {
                "count": n,
                "mean_score": round(sum(scores) / n, 1),
                "median_score": median_sc,
                "min_score": min(scores),
                "max_score": max(scores),
            },
            "batch_charts": render_batch_charts(items) if n > 1 else {},
            # Top-level convenience fields for single-resume API callers
            "matching_score": items[0]["matching_score"],
            "suitability": items[0]["suitability"],
            "matched_skills": items[0]["matched_skills"],
            "missing_skills": items[0]["missing_skills"],
            "missing_mandatory_requirements": items[0]["missing_mandatory_requirements"],
            "charts": items[0]["charts"],
        }
        return JSONResponse(payload)
    except Exception as exc:
        return JSONResponse({"error": str(exc)}, status_code=400)


async def api_evaluate(request):
    try:
        ctype = request.headers.get("content-type", "")
        if "application/json" in ctype:
            body = await request.json()
            pairs = body.get("pairs", [])
        else:
            form = await request.form()
            csv_up = form.get("csv_file")
            if csv_up is None or not getattr(csv_up, "filename", ""):
                return JSONResponse({"error": "No CSV file uploaded."}, status_code=400)
            raw = (await csv_up.read()).decode("utf-8-sig", errors="replace")
            pairs = list(csv.DictReader(io.StringIO(raw)))
        result = evaluate_labeled_pairs(pairs)
        return JSONResponse(result)
    except Exception as exc:
        return JSONResponse({"error": str(exc)}, status_code=400)


def _read_text(path: Path) -> str:
    return path.read_text(encoding="utf-8") if path.exists() else f"Not found: {path.name}"


async def api_reports(request):
    cases = []
    cases_path = REPORTS / "five_error_cases.csv"
    if cases_path.exists():
        with cases_path.open("r", encoding="utf-8", newline="") as f:
            cases = list(csv.DictReader(f))
    return JSONResponse({
        "dataset_methodology": _read_text(REPORTS / "dataset_methodology.md"),
        "eda_findings": _read_text(REPORTS / "eda_findings.md"),
        "evaluation_results": _read_text(REPORTS / "evaluation_results.md"),
        "experiment_log": _read_text(REPORTS / "experiment_log.md"),
        "error_analysis": _read_text(REPORTS / "error_analysis.md"),
        "critical_thinking": _read_text(ROOT / "src" / "critical_thinking.md"),
        "readme": _read_text(ROOT / "README.md"),
        "five_error_cases": cases,
    }, headers={"Cache-Control": "no-store"})


async def serve_report_file(request):
    filename = Path(request.path_params["filename"]).name
    target = REPORTS / filename
    if not target.exists():
        return JSONResponse({"error": "Not found"}, status_code=404)
    return FileResponse(target, headers={"Cache-Control": "no-store"})


app = Starlette(routes=[
    Route("/", index, methods=["GET"]),
    Route("/health", health, methods=["GET"]),
    Route("/api/predict", api_predict, methods=["POST"]),
    Route("/api/evaluate", api_evaluate, methods=["POST"]),
    Route("/api/reports", api_reports, methods=["GET"]),
    Route("/reports/{filename}", serve_report_file, methods=["GET"]),
])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8501)
    args = parser.parse_args()
    uvicorn.run(app, host=args.host, port=args.port)
