# QuestionCraft Phase 3: Governance and its justification

This document answers Phase 3 requirement 4: *elaborate the appropriate governance involved in the project and justify it.* Every control listed here is implemented in code and shown in the dashboard (`/dashboard#governance`).

## 1. Start from risk, then choose the controls

Governance should match the risk of the use case: too little exposes students and the department, and too much slows every release without a matching benefit.

| Question | Answer for QuestionCraft |
|---|---|
| What does the system decide? | Which questions go into a CIE paper, and the Bloom's level and CO printed next to each one. |
| Who is affected? | Every student who sits the test, and the faculty accountable for it under NBA/NAAC outcome-based assessment. |
| What can go wrong? | A paper repeats a past question (academic integrity). The Bloom's or CO mapping is wrong (accreditation evidence). A course outcome goes unassessed. A degraded model mislabels questions without anyone noticing. |
| Is personal data processed? | No. Only question text and paper metadata. No student or faculty identifiers. |
| Regulatory reference | The EU AI Act lists AI systems that *evaluate learning outcomes* as high-risk (Annex III, education and vocational training). India's DPDP Act, 2023 governs personal data, which this design avoids collecting. |

**Risk tier: High.** The model never grades a student, but it shapes how learning outcomes are measured, so the controls are set to the high tier. The key consequence is that **no paper leaves the system without a human decision.**

## 2. Accountability: who decides (RACI)

| Activity | Responsible | Accountable | Consulted | Informed |
|---|---|---|---|---|
| Curate past-paper corpus and BT labels | Exam cell | HoD | Course faculty | ML engineer |
| Train and register a model version | ML engineer | ML lead | Course coordinator | HoD |
| Promote a version to Production | ML engineer | **Course coordinator** | ML lead | Exam cell |
| Respond to a drift alarm | ML engineer | ML lead | Course coordinator | HoD |
| Generate a CIE paper draft | Question setter | Course coordinator | ML engineer | Exam cell |
| Approve and release a paper | **Course coordinator** | HoD | Question setter | Exam cell |

*Why:* the person who answers for a test paper in an accreditation audit is the course coordinator, so that role, not the ML team, holds the release decision.

## 3. Policies and why each exists

| ID | Policy | Implementation | Justification |
|---|---|---|---|
| GOV-01 | Human approval before release | `paper.approve()`; papers start as `draft`; the PDF footer says "not for release" until approved | Exam setting is a professional responsibility that cannot be delegated to a model. |
| GOV-02 | Gated promotion | `versioning.evaluate_gates()`: F1 ≥ 0.30, accuracy ≥ 0.45, golden set ≥ 60, data hash recorded, **no regression > 2 F1 points vs Production** | A newer model is not automatically a better one. The `unreviewed-labels` recipe shows a real candidate being refused. |
| GOV-03 | Academic integrity | Every candidate is scored against all 118 past AI254TA questions; similarity ≥ 0.45 is rejected before assembly. Questions used in approved papers are reused only when nothing else fits, and the reviewer is told which | Repeating past questions rewards memorisation and breaks test fairness. |
| GOV-04 | Outcome coverage | For a CIE, the MILP keeps each tested CO within 4 marks of an equal share and requires ≥ 25 marks at BT 3 or above. SEE marks per CO follow the real SEE layout | NBA attainment needs every CO assessed and higher-order skills tested. |
| GOV-05 | Traceability | Each paper stores seed, model version, blueprint hash and the approved papers it avoided; each model version stores data MD5, recipe, reason and parent | Any paper can be regenerated exactly, and any label explained, during an audit. |
| GOV-06 | Tamper-evident audit trail | `audit.py`: each event's SHA-256 covers the previous hash; `verify()` finds the first broken link | Logs that can be edited silently are not evidence. |
| GOV-07 | Drift response is a decision | `drift.recommend()` maps the drift signature to retrain / fix pipeline / block input / review mix | Retraining on OCR-corrupted or out-of-course text would make the model worse. The demo shows both cases. |
| GOV-08 | Data minimisation | Corpus is question text only; `paper_checks` scans for e-mail, phone and USN patterns | Nothing is collected that needs consent or protection under the DPDP Act. |

## 4. Model governance in practice

* **Versioning with reasons.** Each version carries `recipe`, `reason`, `triggered_by`, `data_hash`, and `parent_version` tags in the MLflow registry, plus a model card (`reports/phase3/model_cards/v<n>.json`) covering intended use, out-of-scope uses, data, metrics, limitations and owners.
* **Lifecycle.** None → Staging (after training) → Production (only through the gates) → Archived (when replaced). MLflow aliases `champion` and `challenger` mirror Production and Staging.
* **Artifact integrity.** The registry stores pickles, and unpickling runs code, so each version's `artifact_sha256` tag is checked before the file is loaded. A mismatch refuses the load and writes `model.integrity_failure` to the audit trail.
* **Rollback.** `rollback()` re-instates the version that most recently served Production, in one step, and logs who did it. Candidates archived after failing their gates are never eligible.
* **Honest metrics.** All versions are scored on the same fixed golden set (25%, stratified, seed 42), which none of them trains on.

## 5. Monitoring governance

* Every drift check is logged to MLflow (`questioncraft_phase3_monitoring`), to TensorBoard (`reports/phase3/tensorboard`), and to Prometheus gauges on `/metrics`, which Grafana charts.
* Alarms and warnings are written to the audit trail together with the recommended action, so an ignored alarm is visible later.
* Concept drift is measured only on questions the Production model never trained on, so accuracy is not inflated by memorised rows.

## 6. What is deliberately not automated

* Automatic promotion. A course coordinator clicks Promote, and the gates can still refuse.
* Automatic retraining on drift. The alarm recommends an action; a person decides.
* Automatic release of papers. The approval step is mandatory and logged.

These are the points where a wrong automated decision would directly reach students. Everything else, including detection, testing, logging and assembly, is automated.

## 7. Limitations

* The Bloom's classifier is trained on about 300 faculty-assigned BT labels. Its golden-set accuracy is roughly 0.5–0.6, which is why it acts as a second opinion that flags disagreements and never sets a BT level by itself.
* Novelty uses TF-IDF cosine similarity. It catches re-worded staples, but not deep paraphrases that share no vocabulary. A sentence-embedding check (Phase 1 duplicate detector) can be swapped in where `sentence-transformers` is installed.
