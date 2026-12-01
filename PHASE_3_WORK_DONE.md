# QuestionCraft Phase 3: Productionization & Deployment (Final Demo)

RV College of Engineering · AI254TA Machine Learning Operations · 5th semester

## Run it

```bash
pip install -e . reportlab cloudpickle          # once (MLflow, scikit-learn, SciPy, FastAPI already pinned)
python scripts/run_phase3_demo.py --reset       # terminal walkthrough of every requirement (~3 min)
python scripts/serve.py                         # dashboard: http://127.0.0.1:8000/dashboard
pytest tests/test_phase3.py                     # 13 tests, isolated registry
```

Full observability stack, no Docker needed:

```bash
python scripts/monitoring_stack.py all   # API :8000 · MLflow :5000 · TensorBoard :6006 · Prometheus :9090 · Grafana :3000
```

Prometheus and Grafana run from their official Windows builds in `../tools` (override with `QC_TOOLS_DIR`), using the configs in `monitoring/local/`. Grafana opens straight to the QuestionCraft dashboard, including the 4 drift panels, as an anonymous viewer (admin login: admin / questioncraft). `docker compose up -d` still works where Docker is available. The dashboard header shows each service as live or off and links to it.

## Sign-in, roles and deployment

**Who may do what.** Governance actions on the dashboard and API need a signed-in user with the right role (from the RACI):

| Action | Allowed roles |
|---|---|
| Promote / roll back a model | Course coordinator, Head of department |
| Approve / reject a paper | Course coordinator, Head of department |
| Train and register a model | ML engineer |
| Draft a paper, run drift checks | Anyone (a signed-in setter is recorded as the author) |

* Passwords are stored only as PBKDF2-SHA256 hashes in `configs/phase3_users.yaml` (git-ignored). Sessions are HMAC-signed HttpOnly cookies, valid for 8 hours. Repeated wrong passwords lock the account for a minute, and cross-site requests are refused.
* `python scripts/manage_users.py --seed-demo` creates four demo users. Their passwords go to `configs/phase3_demo_logins.local.txt`, which is git-ignored. Use `--add` for real users.
* The audit log records the signed-in user and their real role. After every entry the chain head is **anchored in MLflow** (experiment `questioncraft_audit_anchor`, one immutable run per entry), so a rewritten or truncated log is detected even if its own hashes were recomputed.

**CIE portions are chosen by the teacher.** CIE 1/2/3 no longer have fixed units: the dashboard's *Units in this test* picker (or `"units": [3, 4]` in the API) sets them per paper, and every combination of the five units produces a valid paper. The config values are only defaults.

**Continuous deployment (`.github/workflows/cd.yml`).** On every push to `main` or a `v*` tag:
1. Build the production image, then smoke-test it: health, Phase 3 bootstrap, Phase 2 registry restored, dashboard, anonymous promote refused.
2. Push it to `ghcr.io/<owner>/questioncraft` (tags `sha-…`, `latest`, version).
3. Deploy the same Dockerfile to a Hugging Face Docker Space for a public URL.

One-time setup for step 3, in GitHub → Settings → Secrets and variables → Actions:
* Variable `HF_SPACE`, e.g. `your-hf-username/questioncraft`.
* Secret `HF_TOKEN`: a Hugging Face token with write access.
* Secret `QC_PHASE3_USERS`: the output of `python scripts/manage_users.py --export` (hashes only).
* Secret `QC_AUTH_SECRET` (optional): any long random string, so sign-ins survive restarts.

If `HF_SPACE` is unset, CD still publishes the image and skips the Space step. The container runs as a non-root user (uid 1000) and restores the Phase 2 registry at startup.

## SEE papers (semester end exam) and syllabus-based questions

The generator now produces **SEE papers in the real AI254TA layout**, chosen from the dashboard's *Test* menu (with an *Exam session* field) or via `POST /phase3/papers/generate {"exam": "SEE", "session": "..."}`:

| Format | Copied from | Part A | Part B | Columns |
|---|---|---|---|---|
| `SEE` | Feb/Mar 2026 paper (2023 batch) | 1.1–1.11 (nine 2-mark + two 1-mark) | Q2 compulsory (10+6); OR pairs 3/4 (6+10), 5/6 (6+6+4 / 8+8), 7/8 (8+8), 9/10 (6+10 / 10+6) | M · CO · BT |

* Each paper keeps its source's header: emblem, question paper reference and USN boxes for 2023; course code, USN and the capitalised college name for 2022. Instruction wording, two-digit marks and OR rows match too. The question-paper ID is a generated `QC-xxxxxx` reference, never a real exam-cell ID.
* **Units follow the real papers:** Q2 Unit 1, Q3/4 Unit 2, Q5/6 Unit 3, Q7/8 Unit 4, Q9/10 Unit 5, and both questions of an OR pair come from the same unit. Each paper totals 100 answerable marks (164 printed).
* **New questions from the unit notes:** 177 blueprints (121 Part B, 56 Part A). Units were realigned to the syllabus notes: Unit 2 is ch. 3–4 (key features, developing models), Unit 3 is ch. 5 (preparing for production), Unit 4 is ch. 6–7 (deployment, monitoring), Unit 5 is ch. 8 plus Practical MLOps ch. 6 (governance, cloud logging/monitoring).
* **Topic families:** at most one question per topic per paper, so Part A never answers a Part B question and OR pairs never repeat a topic.
* **Governance checks for SEE:** Part A = 20, every Part B question = 16, OR pairs share a unit, no topic asked twice, all of CO1–CO5 covered, plus the usual novelty, Bloom's, reproducibility and approval checks.
* Samples: `reports/phase3/sample/AI254TA_SEE_generated_paper.pdf` (draft, awaiting sign-off).

## Phase 2 → Phase 3 alignment

Phase 2's exact MLflow registry and proof reports come from the `phase2-deployment` branch and now share one MLflow store with Phase 3:

```bash
python scripts/import_phase2_registry.py   # idempotent; never deletes mlflow.db (the run_phase3_demo.py step 0 does this too)
```

| Registered model | Versions (stage · aliases) | Source |
|---|---|---|
| `questioncraft_difficulty_classifier` | v1 LR Production `champion/phase1` · v2 XGBoost Staging `challenger/phase2` | Phase 2 |
| `questioncraft_blooms_classifier` | v1 Production · v2 Staging | Phase 2 |
| `questioncraft_ct_classifier` | v1 Production · v2 Staging | Phase 2 |
| `questioncraft_cie_bloom_classifier` | v1–v4 (v3 Production) | Phase 3 |

* **Exact values.** Run names, params, metrics, tags, descriptions, stages and aliases come from `reports/phase2/model_registry.json`. Each version keeps its original run id as the tag `phase2_run_id`.
* **Live gates.** The six Phase 2 quality gates run against the restored metrics and give 6/6 for every model, matching `reports/phase2/quality_gates.json`. The data-hash gate is checked against the `data/processed/*.parquet` files on disk, and all three hashes match.
* **Dashboard §02 "Phase 2, still serving".** Per-model version tables, six-gate results, canary slider and registry reload, the 11 artifacts, the Phase 2 proof reports, and a Phase 2 → Phase 3 comparison table. The pipeline tiles count both phases (10 versions, 4 models), and Governance lists the Phase 2 models next to Phase 3.
* **Prometheus / Grafana.** `questioncraft_registry_version{model,stage,phase}` exports all four models, shown in a new "Model registry · Phase 2 + Phase 3" table panel, next to the Phase 2 traffic panels and the Phase 3 drift panels.
* **Proof reports** in `reports/phase2/`: CI/CD (53/53 tests), data validation (8/8), FastAPI audit (7 endpoints, HTTP 200), 11/11 artifacts, quality gates, and the registry export.

Note: the restored registry versions record metrics only. Phase 2's `setup_clean_mlflow_registry.py` registered them without model files, so the API keeps serving the local `models/*.pkl` for difficulty, Bloom's and CT.

## 1. Data / model drift: induce, detect, monitor

`src/phase3/drift.py` · dashboard §01

* **Induce.** Build an 80-question window and replace a chosen share of it with drifted traffic:
  * `temporal`: real 2023-batch papers.
  * `scenario`: case-study preambles (covariate shift).
  * `domain`: Data Structures questions from another course.
  * `ocr_noise`: simulated bad OCR (digits inside words, stray symbols, truncation).
  * `label_shift`: recall-heavy mix.
  * `live`: whatever was sent to `POST /phase3/classify`.
* **Detect.** Detection never sees the mode name. It runs four tests:
  * a KS test (Bonferroni) and PSI on 10 features: length, readability, digits, capitals, symbols, out-of-vocabulary rate and model confidence;
  * a two-sample χ² test on predicted Bloom's levels;
  * a classifier two-sample test (ROC-AUC);
  * accuracy on questions the Production model never trained on (concept drift).
* **Reference.** A fixed half of the data era the Production model was built on. Clean traffic comes from the other half and is sampled without replacement. Clean windows come back *stable* on every seed tested.
* **Monitor.** Each run goes to the MLflow experiment `questioncraft_phase3_monitoring`, TensorBoard scalars, the Prometheus gauges `questioncraft_drift_share`, `questioncraft_drift_domain_auc`, `questioncraft_drift_detected` and `questioncraft_window_accuracy` (charted in Grafana), a JSONL history, and the audit trail.
* **Act.** Each alarm comes with a recommendation drawn from its signature: OCR → *fix pipeline*, other course → *block input*, scenario or concept drop → *retrain*, prior shift → *review mix*.

Results from the demo:

| Mode | v1 (baseline-2022) | After retrain (v3) |
|---|---|---|
| none | stable | stable |
| temporal | **drift**, accuracy 0.57 → 0.40, retrain | stable (absorbed by the retrain) |
| scenario | drift, retrain | drift, retrain |
| ocr_noise | drift, fix pipeline | drift, fix pipeline |
| domain | drift, block input | drift, block input |
| label_shift | drift, review mix | warning, review mix |

## 2. Model versioning and why

`src/phase3/versioning.py` · dashboard §02 · MLflow model `questioncraft_cie_bloom_classifier`

| Version | Recipe | Why it exists | Golden F1 | Outcome |
|---|---|---|---|---|
| v1 | baseline-2022 | Initial production model (papers up to the 2022 batch) | 0.368 | Production, then Archived |
| v2 | drift-retrain | Temporal drift alarm; adds 2023 papers | 0.378 | Promoted |
| v3 | verb-features | Faculty assign BT by the action verb | 0.381 | Promoted (current) |
| v4 | unreviewed-labels | Shortcut retrain on unreviewed LLM labels | 0.334 | **Refused** by the no-regression gate |

Every version carries its recipe, reason, trigger, training-data MD5, artifact SHA-256 (checked before loading), parent version, metrics on the same fixed golden set, and a model card. Lifecycle: None → Staging → Production → Archived, mirrored by the `champion` and `challenger` aliases. Rollback restores the version that most recently served Production; a refused candidate is never eligible.

Versioning is needed so that any question label can be traced to the exact model and data that produced it, so a bad release can be undone in one step, and so a newer model must prove it is better before it serves.

## 3. Dashboard with the whole MLOps pipeline

`src/serving/static/` served by FastAPI at `/dashboard`, in cream and black.

The page has five chapters:

1. The pipeline: Phase 1 (data, features, models), Phase 2 (gates, registry, serving, observability and CI/CD) and Phase 3 (drift, versions, papers, governance), each step with its tool and a value read live where the system can report one.
2. The drift lab: induce a scenario, then read the drift alarm, domain score and accuracy, a feature-by-feature before/now table, and a summary of the latest run of every scenario with its recommended action.
3. The version lineage, with train / promote / rollback controls, gate results, model cards, a canary before release and a post-release check that recommends rollback on evidence.
4. The paper generator: CIE 1, CIE 2, CIE 3 or SEE in the RVCE format, PDF export, approve or reject. Novelty evidence and rejected near-repeats fold away under the paper.
5. Governance: risk tier with its EU AI Act source, every policy with its official source, the fairness report, model and paper checks, the hash-chained audit trail (latest 8 entries), and collapsible document list, course governance template and RACI.

UI rules applied: two colours only (cream `#F3EDE1` and ink `#141210`), Newsreader italic for accents and Satoshi for text, one motion family (blur-to-focus), status shown by shape and word rather than colour, and no gradients, glows or emoji.

## 4. Governance, justified

See [`docs/PHASE3_GOVERNANCE.md`](docs/PHASE3_GOVERNANCE.md). The use case evaluates learning outcomes, which is high-risk under EU AI Act Annex III, so the controls are:

* a RACI with the course coordinator accountable for release;
* 8 policies;
* gated promotion;
* a SHA-256 hash-chained audit log;
* nine automated paper checks;
* mandatory human sign-off.

Automatic promotion, automatic retraining and automatic release are deliberately left out.

## Output: a new AI254TA CIE paper

`src/phase3/paper.py` · `reports/phase3/sample/AI254TA_CIE-2_generated_paper.pdf`

1. 177 blueprints written from the AI254TA unit notes (121 long, 56 short) across all 5 units render into 583 CIE candidates and 366 SEE candidates.
2. Each candidate is compared with all 118 past AI254TA questions. Anything at TF-IDF cosine ≥ 0.45 is rejected; for CIE-2, 7 textbook staples were caught.
3. The Production model checks each Bloom's level.
4. A SciPy MILP (HiGHS) fills the RVCE Part-B layout (4+6, 4+6, 6+4, 5+5, 10 = 50 marks). Constraints: every CO of the test's units covered, ≥ 25 marks at BT ≥ 3, ≤ 20 marks at BT ≤ 2, one use per blueprint and per scenario domain, no near-duplicates inside the paper.

The generated CIE-2 paper's closest match to any past question is 0.20.
