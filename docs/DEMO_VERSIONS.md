# Demo script: model versions, and why each one exists

About 8 minutes. It covers Phase 3 requirement 2 ("show model versioning and explain why") and touches requirement 1 (drift) and 4 (governance), because a new version should only ever exist for a reason the system can prove.

**The one-line message:** *every version in our registry was created by an event (a drift alarm, a feature idea, a shortcut we want to block), carries that reason in MLflow, and only reaches Production through gates and a named person.*

---

## 0. Before the session (5 minutes, not in front of the teacher)

```powershell
cd D:\QC\QuestionCraft
python scripts/run_phase3_demo.py --reset     # clean registry: v1 baseline → v2 drift-retrain → v3 verb-features (Production) → v4 refused
python scripts/monitoring_stack.py all         # API :8000, MLflow :5000, TensorBoard :6006, Prometheus :9090, Grafana :3000
```

Open three browser tabs:

1. `http://127.0.0.1:8000/dashboard`, section **03 Versions**
2. `http://127.0.0.1:5000`: MLflow, *Models → questioncraft_cie_bloom_classifier*
3. `http://127.0.0.1:8000/docs`: only if you are asked for the raw API

Sign-in names are in `configs/phase3_demo_logins.local.txt` (git-ignored, so passwords never go to GitHub). You will use **mlengineer** and **coordinator**.

---

## 1. The lineage (1 minute)

**Show:** dashboard → *Versions*. Point at the version list on the left and the F1 chart on the right.

**Say:**
> "These are all the versions of our Bloom's-level classifier in the MLflow Model Registry. Each one exists for a reason written on the version itself: v1 is the baseline trained on papers up to the 2022 batch. v2 was trained because the drift monitor fired on the 2023 papers. v3 added action-verb features, because faculty assign Bloom's levels mostly by the leading verb. v4 is the interesting one: it was trained on unreviewed labels, and the system refused to promote it."

**Proof to point at:** under each version, the reason line, F1 and accuracy, and the badge (PRODUCTION, STAGING, ARCHIVED). Hover the metric line to show training rows, data hash and parent version.

| Version | Recipe | Why it exists | Golden F1 | State |
|---|---|---|---|---|
| v1 | baseline-2022 | Initial production model, papers up to 2022 | 0.368 | Archived (served, then replaced) |
| v2 | drift-retrain | Drift alarm: 2023 papers use longer, scenario-led wording | 0.378 | Archived (served, then replaced) |
| v3 | verb-features | Feature upgrade: BT is set mostly by the action verb | 0.381 | **Production** (`@champion`) |
| v4 | unreviewed-labels | Governance counter-example: shortcut retrain without label review | 0.334 | Archived, **promotion refused** |

## 2. Proof 1: the reason lives in MLflow, not just on our page (1 minute)

**Show:** MLflow tab → *Models → questioncraft_cie_bloom_classifier* → click **Version 3** → *Tags*.

**Say:**
> "The dashboard reads these from the registry. Here are the same facts in MLflow itself: `recipe`, `reason`, `triggered_by`, `data_hash`, `parent_version` and `artifact_sha256`. The parent tag gives us lineage: v3 came from v2, which came from v1."

Then click the **Model card** link on v3 in the dashboard.
> "Every version also gets a model card: intended use, out-of-scope uses, data, metrics, limitations and owners. The first field is literally *why_this_version_exists*."

## 3. Live: drift creates the need for a new version (1 minute)

**Show:** dashboard → **02 Drift** → choose **Covariate** → share 60% → seed 42 → **Induce and detect**.

**Expected:** *Drift detected.* Drift alarm 60%, domain score 0.85, accuracy down from 56% to 45%, recommended action **Retrain**, with a *Go to retraining* button.

**Say:**
> "Detection never sees the scenario name. It compares this window with the reference data on ten features. Because the drift is real covariate shift (longer, case-study questions) and not bad data, the recommended action is retrain. For OCR noise it would say *fix pipeline* instead, and we never retrain on corrupted data. That's policy GOV-07."

## 4. Live: train and register, with a role check (1.5 minutes)

**Show:** click *Go to retraining* (the recipe becomes **drift-retrain**). While signed out, hover the greyed-out **Train and register** button.

**Expected:** the button is disabled and the tooltip says *Sign in as ML engineer to do this*.
> "Training is restricted to the ML engineer role. The API enforces it too: an anonymous request gets 401, so hiding the button is not the only protection."

**Sign in as `mlengineer`** → **Train and register**.

**Expected:** a new version (e.g. **v5**) appears at the top, unstaged, with the reason *"Drift alarm on live traffic…"* and *triggered_by: mlengineer*.

**Say:**
> "A new version is registered in MLflow with its data hash, its parent and the reason that caused it. Registering does not deploy it. Nothing changes for users yet."

Click **Gates** on the new version.
> "Before promotion we look at the five gates, all measured on the same fixed golden set of 79 questions that no version trains on, so the numbers compare directly."

| Gate | Rule |
|---|---|
| Minimum F1-macro | ≥ 0.30 |
| Minimum accuracy | ≥ 0.45 |
| No regression vs Production | F1 drop ≤ 0.02 |
| Golden-set size | ≥ 60 |
| Training-data fingerprint | MD5 recorded |

## 5. Live: promote, with separation of duties (1.5 minutes)

**Still signed in as `mlengineer`**, hover **Promote** on the new version.

**Expected:** the button is disabled; the tooltip says it needs the course coordinator or HoD, and that you're signed in as ML engineer.
> "The person who trains a model cannot release it. The API returns 403 if the engineer calls it directly. Promotion needs the course coordinator or HoD. That's the RACI in the governance section."

**Sign out → sign in as `coordinator`** → **Promote**.

**Expected:** all gates pass, the new version becomes **Production** (`@champion`), and v3 is archived and tagged as having served.

**Then show v4:** click **Gates** on v4.
> "This is why gates matter. v4 was trained on unreviewed labels. Its F1 dropped from 0.381 to 0.334, more than the 2-point limit, so promotion was refused automatically and the refusal is in the audit log."

## 6. Live: roll back (1 minute)

**Say first:**
> "The new version scored F1 0.378 against v3's 0.381. That's inside the 2-point allowance, so the gates let it through, but it isn't better. A newer model is not automatically a better one. So we roll back."

**Click _Roll back Production_** (still the coordinator).

**Expected:** Production returns to **v3** in one step. The new version is archived.

**Say:**
> "Rollback only restores a version that actually served Production. A candidate that failed its gates, like v4, can never come back through a rollback."

## 7. Proof 2: the audit trail (30 seconds)

**Show:** dashboard → **05 Governance** → *Audit trail*.

**Point at the latest entries, newest first:**

```
model.rolled_back   coordinator   course-coordinator   from v5 to v3
model.promoted      coordinator   course-coordinator   v5 replaced v3, gates: all passed
auth.signed_in      coordinator
model.registered    mlengineer    ml-engineer          drift-retrain, reason: Drift alarm…
auth.signed_in      mlengineer
drift.alarm         questioncraft-pipeline              scenario, share 0.6, AUC 0.85
```

> "Every step is recorded with who did it and in which role. Each entry's SHA-256 hash includes the previous one, and the head hash is anchored in MLflow, so if anyone edits the log file the chain shows exactly where."

## 8. Close (20 seconds)

> "So versioning here answers three questions for every model: **why** it exists (the reason and the trigger in MLflow), **whether** it was good enough (five gates on a fixed golden set), and **who** let it serve (a role-checked, audited decision, which can be undone in one click)."

---

## Likely questions and answers

**Why not promote automatically when the gates pass?**
The EU AI Act lists systems that evaluate learning outcomes as high-risk (Annex III 3(b)), and Article 14 requires human oversight. A coordinator decides; the gates only decide what they're allowed to choose from.

**Why a fixed golden set?**
If each version were scored on its own test split, the numbers would not be comparable. The golden set is 25% of the labelled pool, fixed by seed 42, and no version trains on it.

**Why are the F1 scores only around 0.38?**
The golden set has 79 real RVCE questions across five Bloom's levels, and the labels are what faculty printed on the papers. Exact six-way Bloom's classification is hard; the model is used to *check* the blueprint's level, not to decide it, and disagreements go to the reviewer.

**What stops someone loading a tampered model file?**
Each version stores `artifact_sha256`. The file is hashed before loading; on a mismatch the load is refused and `model.integrity_failure` is logged.

**Why did retraining after drift not improve F1?**
The 2023-batch papers are only a small part of the pool, so adding them barely moves a model scored mostly on older questions. The fairness report in Governance shows the same thing: the model is about 14 points less accurate on 2023-batch and SEE questions. That gap is the target for the next version, which is exactly what a versioned, gated process is for.

## If something goes wrong on the day

| Symptom | Fix |
|---|---|
| Dashboard shows "Bootstrapping…" | Wait about a minute on first start, then refresh |
| Promote button does nothing | You're signed in as `mlengineer`; sign in as `coordinator` |
| MLflow tab empty | `python scripts/monitoring_stack.py mlflow`, then refresh |
| Old layout in the browser | Ctrl+F5 |
| Want to rerun from scratch | `python scripts/run_phase3_demo.py --reset` |
