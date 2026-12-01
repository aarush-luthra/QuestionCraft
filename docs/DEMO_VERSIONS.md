# Demo script: model versions, and why each one exists

About 10 minutes. It covers Phase 3 requirement 2 ("show model versioning and explain why") and touches requirement 1 (drift) and 4 (governance), because a new version should only ever exist for a reason the system can prove, and should only stay in Production while the evidence says it is better.

**The one-line message:** *every version is created by an event and carries that reason in MLflow; the gates judge it offline, the canary and the release check judge it on new traffic, and a named person decides at every step.*

All the numbers below were produced on 1 December 2026 with the default seeds; your run should match.

---

## 0. Before the session (not in front of the teacher)

```powershell
cd D:\QC\QuestionCraft
python scripts/run_phase3_demo.py --reset     # clean registry: v1 → v2 → v3 (Production) → v4 (refused)
python scripts/monitoring_stack.py all         # API :8000, MLflow :5000, TensorBoard :6006, Prometheus :9090, Grafana :3000
```

Open `http://127.0.0.1:8000/dashboard` and the MLflow UI at `http://127.0.0.1:5000`. Sign-in names are in `configs/phase3_demo_logins.local.txt` (git-ignored): you will use **mlengineer** and **coordinator**.

## Which model is this?

Everything in the **Versions** section is the **Phase 3** model, `questioncraft_cie_bloom_classifier`. It checks the Bloom's level of generated exam questions and is trained on Bloom's levels printed on real RVCE papers. The Phase 1 and Phase 2 models (difficulty, Bloom's and CT classifiers trained on ARC, RACE, SciQ and the Bloom's dataset) are in the **Pipeline** section and in MLflow.

## The recipes (what "train" actually does)

A recipe fixes the training **data**, the **features** and the **reason** written on the version. The classifier is always logistic regression (C = 5.0, seed 42), scored on the same fixed golden set of 79 real questions that no version trains on.

| Recipe | Data | Features | When to use it |
|---|---|---|---|
| baseline-2022 | Papers up to the 2022 batch | TF-IDF | Starting point only |
| drift-retrain | All labelled papers, incl. 2023 | TF-IDF | Temporal drift: newer papers already have labels |
| verb-features | All labelled papers | TF-IDF + Bloom's action verbs | Improving the model, not reacting to drift |
| **drift-reviewed** | All labelled papers **+ the drifted questions from the last drift check that said "retrain"**, once reviewed | TF-IDF + verbs | **Covariate drift**: the model needs to see the new style itself |
| unreviewed-labels | All papers, 40% of labels replaced by unchecked drafts | TF-IDF + verbs | Never for real: shows the gates refusing bad labels |

**Why do some versions have identical scores?** v2 and every later *drift-retrain* version use the same recipe, the same data (data hash `de179735`) and the same seed, so training is deterministic and produces the same model. That is reproducibility, and the data hash on each version proves it. *drift-reviewed* trains on 271 rows instead of 236 (data hash `653ca876`), so it is a genuinely different model with different scores.

**Where do the reviewed labels come from?** Each drifted question in the covariate window is a real paper question with a case-study preamble added, so the Bloom's level printed on that paper is the reviewed label. Questions from the golden set are always excluded from training, so no version is scored on a question it learned from.

## Which recipe for which drift?

| Drift scenario | Recommended action | What to do |
|---|---|---|
| Covariate (case-study preambles) | **Retrain** | **drift-reviewed**, then canary and release check |
| Temporal (2023 papers) | Retrain if accuracy drops | **drift-retrain** |
| Data quality (bad OCR) | **Fix pipeline** | No retraining; repair the input |
| Domain (another course) | **Block input** | No retraining; reject the input |
| Prior shift (recall-heavy mix) | Review the mix | No retraining until the mix is confirmed |

---

## 1. The lineage (1 minute)

**Show:** dashboard → **03 Versions**.

> "These are all the versions of our Bloom's checker in the MLflow Model Registry. Each one carries the reason it exists: v1 baseline, v2 after a drift alarm, v3 added verb features and is in Production, v4 used unreviewed labels and was refused by the gates."

**Proof:** MLflow → *Models → questioncraft_cie_bloom_classifier → Version 3 → Tags*: `recipe`, `reason`, `triggered_by`, `data_hash`, `parent_version`, `artifact_sha256`. In the dashboard, open **Model card** on v3: its first field is `why_this_version_exists`.

## 2. Drift decides whether to retrain at all (1.5 minutes)

**Show:** **02 Drift**. Run three scenarios at 60%:

| Run | Result | Action |
|---|---|---|
| Data quality | Drift | **Fix pipeline** |
| Domain | Drift | **Block input** |
| Covariate | Drift: 60% of features drifted, domain score 0.85, accuracy 56% → 45% | **Retrain** |

> "Same kind of alarm, three different actions, and only one of them is retraining. Retraining on garbled OCR text or on another course's questions would make the model worse. That's policy GOV-07."

Leave **Covariate** as the last run: it is the one that queues its drifted questions for review.

## 3. Train a genuinely new version (1 minute)

**Show:** **Go to retraining** → choose **drift-reviewed** → sign in as **mlengineer** → **Train and register**.

**Expected:** **v5** (in a clean demo) is registered in Staging with 271 training rows, a new data hash, and **golden F1 0.396**, the best of any version. All five gates pass.

> "This one is different from v2 because it learned from the drifted questions themselves. Offline it's our best model. But offline is the golden set. Is it better on the traffic it will actually see?"

## 4. Canary before release (1.5 minutes)

**Show:** *Release evidence → 1 · Canary before release*. Sign out, sign in as **coordinator** (releasing traffic is the coordinator's call), pick the new version, share 20%, **Start canary**, then **Send test traffic**.

**Expected (numbers from the reference run):**

| | Served | Accuracy on its share | Accuracy on all 79 | F1 on all 79 |
|---|---|---|---|---|
| Production v3 | 70 | 44.3% | 44.3% | 0.319 |
| Canary v5 | 9 | **55.6%** | **41.8%** | 0.295 |

**Verdict: Stop the canary.** Accuracy −2.5 points, F1 −2.4 points.

> "Look at the canary's own share: 9 requests, 56% right. On its own that looks better. But the dashboard also scores both versions on the same 79 requests, and there the new version is worse. A small canary share can mislead; comparing on the same requests doesn't."

Click **Stop**.

## 5. Promote, check after release, roll back (2 minutes)

> "Suppose we promoted it anyway, because its offline score was the best. How would we know it misbehaves in production?"

Click **Promote** on the new version (as coordinator): the gates pass and it becomes Production (`@champion`).

Then *2 · Check after release* → **Check Production on new traffic**.

**Expected:**

| | Accuracy | F1-macro |
|---|---|---|
| Now in Production (new version) | 41.8% | 0.295 |
| Replaced (v3) | 44.3% | 0.319 |

**Rollback recommended.** It answers 29 questions differently from v3: 10 that v3 got right are now wrong, 8 that v3 got wrong are now right, 11 are wrong either way. F1 dropped 2.4 points, beyond the 2-point limit.

> "That's the evidence: on new traffic, the new version turns more right answers into wrong ones than the reverse. So we roll back."

Click **Roll back Production**. Production returns to **v3** in one step. Run the check again: it now says **Keep v3**.

## 6. Proof: the audit trail (30 seconds)

**Show:** **05 Governance → Audit trail**.

```
model.rolled_back    coordinator          v5 → v3
release.checked      release-check        v5 41.8% vs v3 44.3% → rollback
model.promoted       coordinator          v5 replaced v3, gates: all passed
canary.stopped       coordinator
canary.evaluated     release-check        v5 41.8% vs v3 44.3% → stop
canary.started       coordinator          v5 gets 20% of traffic
model.registered     mlengineer           drift-reviewed, reason: Drift alarm…
drift.alarm          questioncraft-pipeline  scenario, share 0.6, AUC 0.85
```

> "Every decision is recorded with who made it and the evidence behind it. Each entry's hash includes the previous one, and the head is anchored in MLflow, so any edit to this history shows."

## 7. Close (20 seconds)

> "Versioning answers three questions for every model: **why** it exists (its reason and data hash in MLflow), **whether** it is good enough (gates offline, canary and release check on new traffic), and **who** let it serve (a role-checked, audited decision that can be undone in one click)."

---

## Blue-green and canary: where is the proof?

| Strategy | Where | What to show |
|---|---|---|
| **Blue-green** | Phase 3 Versions | Staging is green, Production is blue. **Promote** switches all traffic at once and **Roll back** switches it back, in one step each (step 5). |
| **Canary** | Phase 3 Versions → *Canary before release* | A share of `/phase3/classify` traffic goes to the Staging version. Each answer reports `served_by: canary` or `production`, and the panel counts live requests per version. |
| Canary and blue-green (Phase 2) | `POST /deploy/canary`, `GET /deploy/status`, `POST /models/reload` | Implemented for the Phase 2 models. The restored Phase 2 registry has no model files for Staging, so use the Phase 3 canary for the live demo. |

## Likely questions and answers

**Why not promote automatically when the gates pass?**
The EU AI Act lists systems that evaluate learning outcomes as high-risk (Annex III 3(b)), and Article 14 requires human oversight. The gates decide what the coordinator may choose from, not what goes live.

**Why did the best offline model lose on new traffic?**
The golden set is the plain questions. New traffic carries case-study preambles. drift-reviewed learned the preamble style from 35 examples and over-adjusted, which helps on some questions and hurts on more. That is exactly why a canary and a post-release check exist alongside the offline gates.

**What is "new traffic" here?**
The 79 golden-set questions, which no version trains on, rewritten in the style of the latest drift (case-study preambles for covariate drift). Each keeps the Bloom's level printed on its paper, so accuracy can be measured.

**Why are F1 scores only around 0.3–0.4?**
Six-way Bloom's classification from short question text is hard, and the labelled pool is about 300 questions. The model checks the blueprint's level; it never sets a level on a released paper by itself, and disagreements go to the reviewer.

**What stops someone loading a tampered model file?**
Each version stores `artifact_sha256`. The file is hashed before loading; on a mismatch the load is refused and `model.integrity_failure` is logged.

## If something goes wrong on the day

| Symptom | Fix |
|---|---|
| Dashboard shows "Bootstrapping…" | Wait about a minute on first start, then refresh |
| A button is greyed out | Hover it: the tooltip names the role you need |
| drift-reviewed fails with "No reviewed drift window yet" | Run the **Covariate** drift check first |
| "Needs a Production version and a previously served one" | Promote a version first; the check compares it with the one it replaced |
| Old layout in the browser | Ctrl+F5 |
| Want to rerun from scratch | `python scripts/run_phase3_demo.py --reset` |
