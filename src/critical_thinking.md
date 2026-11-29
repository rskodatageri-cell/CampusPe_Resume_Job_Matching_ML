# CampusPe Critical Thinking Responses

These answers are grounded in the actual experiments run on the 2,000-row deterministic synthetic dataset (`seed=20261127`), evaluated on a stratified 78% train (1,560 rows) / 22% holdout (440 rows) split (`random_state=42`).

## 1. How would you verify a claim of 98% accuracy?
1. **Audit data splitting and leakage:** Confirm that `PairwiseFeatureTransformer` (`TfidfVectorizer` word and char_wb vectorizers) and scalers are fit strictly on the training fold inside `sklearn.pipeline.Pipeline`, check for duplicate `(resume, job_description)` pairs across train and test, and ensure no label-derived field (such as `synthetic_rubric_score`) is leaked into features.
2. **Compare against a naive baseline & inspect imbalance:** On imbalanced data, raw accuracy is misleading. In our dataset, `Partially Suitable` is 47.0% (`940 / 2,000`), so a majority-class baseline gets `46.99%` accuracy with `0.0` macro-F1. A 98% accuracy claim must be accompanied by per-class precision, recall, F1, macro-F1, and the confusion matrix.
3. **Run stratified cross-validation & external validation:** Compute 5-fold stratified CV variance (in our run, Random Forest achieved `0.8955` holdout accuracy, `0.8988` macro-F1, `0.9736` macro ROC-AUC, and `0.8900 ± 0.0082` 5-fold CV macro-F1) and validate on CampusPe's confidential, human-annotated holdout distribution—never rely on synthetic accuracy alone.

## 2. How do you investigate the root cause of incorrect predictions?
1. **Inspect predictions alongside probabilities and extracted features:** Compare `actual` vs `predicted` labels, class probabilities (`prob_actual`, `prob_predicted`), and pairwise alignment features (`skill_overlap`, `mandatory_coverage`, `mandatory_missing_count`, `exp_ratio`, `tfidf_word_cosine`, `tfidf_char_cosine`).
2. **Slice errors by confusion pattern and category:** Group errors (`reports/error_analysis.md` and `reports/five_error_cases.csv`). In our 440-row holdout set, 46 examples (10.5%) were misclassified—all between adjacent classes (`Partially Suitable` vs `Unsuitable` or `Suitable`, with zero `Unsuitable`↔`Suitable` errors) near the `0.42` and `0.70` synthetic rubric cutoffs where `Uniform(-0.07, 0.07)` noise flips labels.
3. **Separate model errors from label noise and extraction gaps:** Check whether an error stems from missing synonyms/wording mismatches, boundary threshold sensitivity, or noisy synthetic labels, and verify real root causes on human-labeled examples.

## 3. How can you improve performance without collecting more data?
1. **Richer feature engineering from existing text:** Add explicit `mandatory_missing_count` and `experience_gap` features to `pair_features()`, normalize skill synonyms (e.g., `ml` ↔ `machine learning`, `postgres` ↔ `postgresql`), and combine word n-grams with character n-grams (`char_wb`) for partial/compound terms.
2. **Cross-validated tuning & calibration:** Tune `TfidfVectorizer` (`min_df`, `ngram_range`, `max_features`), regularization strength `C` for Logistic Regression / Linear SVM, and probability calibration (`CalibratedClassifierCV`) using 5-fold stratified CV on the training split.
3. **Threshold and class-weight optimization:** Adjust `class_weight` and probability decision thresholds to optimize macro-F1 or business-specific recall/precision trade-offs without touching the holdout set until final evaluation.

## 4. How should the model handle unseen skills, roles, or candidate profiles?
1. **Combine open-vocabulary text features with structured cues:** Relying solely on a closed `KNOWN_SKILLS` dictionary fails on unseen domains. Keeping full-text TF-IDF (`pair_text`) allows unseen terms to still contribute signal rather than dropping them completely.
2. **Avoid brittle hard-coded role branches:** Do not write per-role `if/elif` rules that break outside the 5 synthetic categories (`software`, `data`, `security`, `web`, `cloud`).
3. **Surface uncertainty transparently:** In `src/predictor.py`, when few known skills are extracted (`not js`) or experience/qualification text is absent, explicitly report `Not stated` and append `limitations_notes` rather than silently penalizing the candidate or claiming zero-shot comprehension.

## 5. How would you monitor model degradation after deployment?
1. **Input & extraction drift monitoring:** Track changes in resume/JD text length, PDF extraction failure rates, percentage of `Not stated` experience/qualification fields, and out-of-vocabulary skill rates.
2. **Prediction & calibration monitoring:** Alert on shifts in predicted class proportions (`Suitable` / `Partially Suitable` / `Unsuitable`), score distribution drift (e.g., PSI/KS), and latency.
3. **Delayed ground-truth feedback & governance:** Collect anonymized recruiter outcome feedback (while minimizing PII retention), periodically compute macro-F1, calibration error, and category-level subgroup metrics, and maintain versioned model artifacts with rollback capability.

## 6. Three key limitations and concrete improvements
1. **Synthetic rubric labels ≠ human hiring decisions:** The dataset uses a deterministic heuristic rubric (`latent + Uniform(-0.12, 0.12)`), introducing label-generation bias. *Improvement:* Train and validate on licensed, anonymized, human-annotated resume–JD pairs with inter-annotator agreement checks.
2. **Rule-assisted, English-centric extraction:** `KNOWN_SKILLS` (50 terms) and regex patterns for years/degrees miss synonyms, non-standard CV layouts, and non-English text. *Improvement:* Integrate a validated skill ontology/synonym normalizer and structured NLP entity extraction evaluated on real multi-column PDFs.
3. **Linear additive decision boundary vs non-linear requirements:** Logistic Regression combines features additively, whereas hiring rules often include hard gates (e.g., mandatory skills) and non-linear interactions (`experience_years >= required`). *Improvement:* Add explicit gate/interaction features and benchmark regularized tree ensembles or cross-encoder rerankers with calibrated probabilities.
