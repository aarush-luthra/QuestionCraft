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
| GOV-09 | Fairness to students | The SEE solver keeps the two options of every OR pair within 0.5 Bloom's levels of each other (marks-weighted), and `paper_checks` blocks any paper that breaks this. `fairness_report()` compares Production-model accuracy across question length, exam type and paper batch; gaps above 10 points are marked for review | A student's choice of question must not decide how hard their paper is, and a model that is weaker on one kind of question would mislabel exactly those questions. |

## 3a. Where each policy comes from

Each policy is tied to a clause of an official document. Article and subcategory numbers were checked against the publisher's text: EUR-Lex for the EU AI Act and GDPR, NIST's AI Resource Center for the AI RMF, and UNESCO's site for the Recommendation. The dashboard links each citation to its source.

| Policy | Official source |
|---|---|
| Risk tier: High | EU AI Act (Regulation (EU) 2024/1689), Annex III point 3(b): AI systems intended to be used to evaluate learning outcomes |
| GOV-01 Human approval | EU AI Act Art. 14 Human oversight; UNESCO Recommendation on the Ethics of AI (2021): human oversight and determination |
| GOV-02 Gated promotion | EU AI Act Art. 15 Accuracy, robustness and cybersecurity; NIST AI RMF 1.0, MEASURE function |
| GOV-03 Academic integrity | Institutional: RVCE examination practice (no reuse of past questions) |
| GOV-04 Outcome coverage | AICTE Examination Reforms policy (2018): questions mapped to COs and Bloom's levels; NBA outcome-based assessment |
| GOV-05 Traceability | EU AI Act Art. 11 Technical documentation |
| GOV-06 Tamper-evident audit trail | EU AI Act Art. 12 Record-keeping |
| GOV-07 Drift response | EU AI Act Art. 72 Post-market monitoring; NIST AI RMF MANAGE 4.1 (post-deployment monitoring plans) |
| GOV-08 Data minimisation | GDPR Art. 5(1)(c) Data minimisation; India's DPDP Act, 2023 |
| GOV-09 Fairness | EU AI Act Art. 10(2)(f) Examination of possible biases; NIST AI RMF MEASURE 2.11 (fairness and bias evaluated and documented); UNESCO: fairness and non-discrimination |

The governance process itself follows the eight-step template in the course text, *Introducing MLOps* (Treveil et al.), chapter 8: classify the use case, set an ethical position, assign responsibilities, set policies, build them into the pipeline, choose central tools, educate, then monitor and refine. The dashboard shows how each step maps to this project.

## 3b. Fairness (GOV-09)

No student data enters the system, so fairness cannot mean comparing outcomes between groups of students. It means two concrete things here:

1. **Equal choices.** In an SEE the student answers one question from each OR pair. If Q5 is an *Analyze* case study and Q6 a *Remember* definition for the same 16 marks, the choice decides how hard the paper is. The SEE integer program now constrains the marks-weighted Bloom's level of the two options to within 0.5 of each other, and the paper check "OR choices equally demanding" blocks release if a paper breaks it. Before this constraint, generated papers had OR gaps of up to 2.6 levels.
2. **The model treats every kind of question alike.** The Production model's accuracy on the golden set is split by question length, exam type (CIE vs SEE) and paper batch (2022 vs 2023). For v3 the length gap is 4 points, but SEE questions (46%) and 2023-batch questions (46%) trail CIE and 2022 questions by about 14 points. Both are above the 10-point limit and shown as **Review**: the reviewer double-checks Bloom's levels on those questions, and the gap is the target for the next retraining (it matches the temporal drift the monitor detects).

## 4. Model governance in practice

* **Versioning with reasons.** Each version carries `recipe`, `reason`, `triggered_by`, `data_hash`, and `parent_version` tags in the MLflow registry, plus a model card (`reports/phase3/model_cards/v<n>.json`) covering intended use, out-of-scope uses, data, metrics, limitations and owners.
* **Lifecycle.** None → Staging (after training) → Production (only through the gates) → Archived (when replaced). MLflow aliases `champion` and `challenger` mirror Production and Staging.
* **Artifact integrity.** The registry stores pickles, and unpickling runs code, so each version's `artifact_sha256` tag is checked before the file is loaded. A mismatch refuses the load and writes `model.integrity_failure` to the audit trail.
* **Rollback.** `rollback()` re-instates the version that most recently served Production, in one step, and logs who did it. Candidates archived after failing their gates are never eligible.
* **Evidence on new traffic, not only offline.** Gates score a version on the fixed golden set. Two further checks (`src/phase3/release.py`) score it on *post-release traffic*: the golden questions rewritten in the style of the latest drift, which no version has trained on.
  * **Canary:** the coordinator sends a share of `/phase3/classify` traffic (20% by default) to a Staging version. The evaluation reports each version's accuracy on its own share and on the same full set of requests, and says *stop* if the canary loses more than 3 accuracy points or 2 F1 points.
  * **Release check:** after a promotion, the new Production version and the one it replaced are scored on the same traffic. Beyond the same limits it recommends a rollback, and it counts how many answers flipped from right to wrong and back. Both checks are written to the audit trail.
  * In the reference run, *drift-reviewed* had the best golden-set F1 (0.396) yet lost 2.4 F1 points on covariate-style traffic. The canary said stop, and after a forced promotion the release check recommended the rollback. Offline gates alone would have let it through.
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
