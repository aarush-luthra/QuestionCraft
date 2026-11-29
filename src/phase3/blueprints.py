"""
src/phase3/blueprints.py
========================
Question blueprints for AI254TA (MLOps), written fresh for Phase 3. None of them is
copied from a past paper. The generator checks every rendered question against all
118 past AI254TA questions and drops anything too similar (see generator.py).

Units follow the AI254TA syllabus notes (Introducing MLOps + Practical MLOps ch. 6):
  Unit 1 · CO1  Why MLOps, challenges, risk, responsible AI, people of MLOps      (ch. 1-2)
  Unit 2 · CO2  Key MLOps features, developing models, reproducibility, governance (ch. 3-4)
  Unit 3 · CO3  Preparing for production: runtime, model risk, QA, security        (ch. 5)
  Unit 4 · CO4  Deploying to production, CI/CD, scaling, monitoring, feedback loop (ch. 6-7)
  Unit 5 · CO5  Model governance, regulation, responsible AI, cloud logging/monitoring

``kind`` is "long" for Part B / CIE questions and "short" for SEE Part A (1-2 marks).

``bt`` is the intended Bloom's level (RVCE BT column). Scenario blueprints are rendered
once per domain below.
"""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class Blueprint:
    key: str
    unit: int
    topic: str
    bt: int
    marks: tuple[int, ...]
    text: str
    scenario: bool = False
    tags: tuple[str, ...] = field(default_factory=tuple)
    kind: str = "long"

    @property
    def co(self) -> str:
        return f"CO{self.unit}"


# Scenario domains. Chosen to avoid the settings used on past AI254TA papers
# (autonomous vehicles, cardiac monitoring, smart-city traffic, ShopSmart, fintech lending).
DOMAINS: list[dict[str, str]] = [
    {
        "key": "agritech",
        "org": "the agritech start-up KrishiSense",
        "system": "a crop-disease image classifier served through a farmer-facing mobile app",
        "inputs": "leaf photographs taken on low-end phones under varying light",
        "users": "farmers and agronomists across three states",
        "change": "a new pest variety appears after an unusually wet monsoon",
        "harm": "a missed diagnosis can destroy a season's harvest",
        "latency": "results are expected within five seconds on a 3G connection",
    },
    {
        "key": "grid",
        "org": "a state electricity distribution company",
        "system": "an hourly grid-load forecasting model",
        "inputs": "smart-meter readings, weather feeds and the public-holiday calendar",
        "users": "the load-dispatch control room",
        "change": "rooftop solar adoption doubles within a year",
        "harm": "under-forecasting causes load shedding across entire feeders",
        "latency": "forecasts must be published fifteen minutes before each hour",
    },
    {
        "key": "edtech",
        "org": "an ed-tech platform",
        "system": "an automated short-answer scoring model",
        "inputs": "typed answers from two lakh students every term",
        "users": "teachers who moderate the scores",
        "change": "the syllabus is revised and new question prompts are introduced",
        "harm": "a biased score can affect a student's internal assessment",
        "latency": "scores are returned in batches every night",
    },
    {
        "key": "upi",
        "org": "a UPI payments company",
        "system": "a real-time transaction fraud scorer",
        "inputs": "transaction metadata, device fingerprints and merchant history",
        "users": "the risk-operations team",
        "change": "fraudsters change tactics after every festival sale",
        "harm": "false declines block genuine customers while missed fraud costs money",
        "latency": "every transaction must be scored in under 50 milliseconds",
    },
    {
        "key": "metro",
        "org": "a metro-rail operator",
        "system": "a platform-crowding prediction model",
        "inputs": "ticket-gate counts, CCTV head-counts and the train timetable",
        "users": "station controllers who schedule extra trains",
        "change": "a new line opens and passenger routes shift overnight",
        "harm": "overcrowded platforms become a safety hazard",
        "latency": "predictions refresh every two minutes",
    },
    {
        "key": "pharmacy",
        "org": "a hospital pharmacy chain",
        "system": "a medicine-demand forecasting model",
        "inputs": "prescription records, seasonal illness trends and supplier lead times",
        "users": "procurement officers in 60 branches",
        "change": "a dengue outbreak changes demand patterns within weeks",
        "harm": "stock-outs of critical drugs put patients at risk",
        "latency": "orders are planned in a nightly batch run",
    },
    {
        "key": "insurance",
        "org": "a motor-insurance company",
        "system": "a claim-triage model that routes claims to fast-track or investigation",
        "inputs": "claim forms, garage estimates and photographs of the damage",
        "users": "claims officers",
        "change": "a new vehicle category (electric two-wheelers) enters the portfolio",
        "harm": "honest customers wait weeks when their claim is wrongly flagged",
        "latency": "triage decisions are needed within one working day",
    },
    {
        "key": "logistics",
        "org": "a quick-commerce delivery company",
        "system": "a delivery-time (ETA) prediction model",
        "inputs": "rider GPS traces, order size, traffic and weather",
        "users": "customers watching the app and the dispatch team",
        "change": "the company expands from metros into tier-2 cities",
        "harm": "wrong ETAs lead to cancellations and penalties for riders",
        "latency": "each ETA must be computed in under 200 milliseconds",
    },
]

B = Blueprint

BLUEPRINTS: list[Blueprint] = [
    # ── Unit 1 · CO1 · Foundations ────────────────────────────────────────────
    B(
        "u1-why-fail",
        1,
        "why ML projects stall",
        2,
        (4, 5),
        "Explain why many machine learning models that perform well in a notebook never reach production. Relate each reason to an MLOps practice that addresses it.",
    ),
    B(
        "u1-roles-handoff",
        1,
        "roles and hand-offs",
        2,
        (4, 5, 6),
        "Describe the responsibilities of the subject-matter expert, data engineer, ML architect and model risk manager in an MLOps team. Identify one hand-off between them where errors commonly occur.",
    ),
    B(
        "u1-mlops-vs-modelops",
        1,
        "MLOps vs ModelOps vs AIOps",
        2,
        (4, 5),
        "Distinguish between MLOps, ModelOps and AIOps with respect to scope, primary users and the assets each one manages.",
    ),
    B(
        "u1-maturity",
        1,
        "MLOps maturity levels",
        3,
        (5, 6),
        "Outline the levels of MLOps maturity from manual model handling to fully automated pipelines. Illustrate what a team must automate to move from each level to the next.",
    ),
    B(
        "u1-risk-matrix",
        1,
        "risk assessment of ML models",
        4,
        (5, 6),
        "Examine how the probability of a model failing and the impact of that failure together determine the level of MLOps rigour a use case needs. Support your answer with one low-risk and one high-risk use case.",
    ),
    B(
        "u1-lifecycle-loop",
        1,
        "lifecycle as a loop",
        2,
        (4, 5),
        '"The machine learning lifecycle is a loop, not a line." Interpret this statement by tracing how information flows back from production monitoring to data collection.',
    ),
    B(
        "u1-scenario-team",
        1,
        "roles in a scenario",
        3,
        (6,),
        "{org} plans to launch {system}. Identify the MLOps roles the team needs before the first release and apply a RACI split to the tasks of data collection, model approval and production monitoring.",
        scenario=True,
    ),
    # ── Unit 2 · CO2 · Development and preparing for production ──────────────
    B(
        "u2-experiment-tracking",
        2,
        "experiment tracking",
        3,
        (4, 5, 6),
        "Demonstrate how an experiment-tracking tool such as MLflow records parameters, metrics and artifacts for each training run. Show how this record helps a team pick the model to deploy.",
    ),
    B(
        "u2-data-leakage",
        2,
        "data leakage",
        4,
        (4, 5, 6),
        "Analyse how data leakage between training and test sets can inflate reported accuracy. Describe two checks that should run before a model is handed over for deployment.",
    ),
    B(
        "u2-feature-store",
        2,
        "feature stores",
        2,
        (4, 5),
        "Explain the purpose of a feature store and how it prevents training-serving skew between offline training and online inference.",
    ),
    B(
        "u2-env-pinning",
        2,
        "environment reproducibility",
        3,
        (4, 5),
        "A model trained on a data scientist's laptop gives different predictions when run on the production server. Identify the likely causes and apply suitable techniques to make the runtime environment reproducible.",
    ),
    B(
        "u2-model-risk-origins",
        2,
        "origins of model risk",
        2,
        (4, 5),
        "Summarise the main origins of model risk during development, such as biased samples, wrong assumptions and overfitting, giving one consequence of each.",
    ),
    B(
        "u2-eval-beyond-accuracy",
        2,
        "evaluation beyond accuracy",
        4,
        (5, 6),
        "Accuracy alone was used to choose between two candidate models for a class-imbalanced problem. Examine why this is misleading and justify a better set of evaluation criteria, including at least one business metric.",
    ),
    B(
        "u2-adversarial",
        2,
        "adversarial and poisoning attacks",
        4,
        (5, 6),
        "Differentiate between evasion attacks and data-poisoning attacks on ML models. Examine which stage of the MLOps pipeline each one targets and the control that limits it.",
    ),
    B(
        "u2-qa-checklist",
        2,
        "pre-production QA",
        3,
        (5, 6),
        "Prepare a pre-production quality-assurance checklist for a classification model covering data validation, unit tests for feature code, performance thresholds and robustness tests.",
    ),
    B(
        "u2-scenario-data",
        2,
        "data constraints in a scenario",
        4,
        (6, 10),
        "{org} is building {system} using {inputs}. Analyse the data-quality, labelling and representativeness problems the team is likely to face, and propose how each would be caught before training.",
        scenario=True,
    ),
    B(
        "u2-scenario-prod-ready",
        2,
        "production readiness",
        5,
        (10,),
        "{org} has a working prototype of {system}. Before it serves {users}, the team must decide whether it is ready for production. Evaluate the prototype's readiness against reproducibility, runtime environment, model risk and security, and recommend a go or no-go with clear criteria. Note that {latency}.",
        scenario=True,
    ),
    # Textbook staples. They read naturally but sit close to questions already set on past
    # AI254TA papers, so the novelty filter is expected to reject them.
    B(
        "u2-repro-audit",
        2,
        "reproducibility and auditability",
        2,
        (4, 5),
        "Discuss the need for reproducibility and auditability when building an MLOps pipeline.",
    ),
    B(
        "u3-batch-realtime",
        3,
        "batch vs real-time deployment",
        2,
        (4, 5),
        "Explain the difference between batch and real-time model deployment with suitable examples.",
    ),
    B(
        "u4-feedback-stages",
        4,
        "feedback loop stages",
        2,
        (4, 5, 6),
        "Explain the feedback loop in MLOps and describe its stages in improving model performance.",
    ),
    # ── Unit 3 · CO3 · Deployment ─────────────────────────────────────────────
    B(
        "u3-shadow-canary",
        3,
        "shadow vs canary release",
        4,
        (4, 5, 6),
        "Compare shadow deployment and canary deployment for releasing a new model version. Analyse which one exposes users to risk and which one gives faster feedback.",
    ),
    B(
        "u3-model-packaging",
        3,
        "model packaging",
        2,
        (4, 5),
        "Explain what must be packaged along with the model weights so that a model can be deployed reliably, such as preprocessing code, dependency lists and a model signature.",
    ),
    B(
        "u3-cicd-ml-tests",
        3,
        "tests in an ML CI pipeline",
        3,
        (5, 6),
        "Apply the idea of continuous integration to a machine learning repository by listing the automated checks you would place on every commit, separating code tests, data tests and model tests.",
    ),
    B(
        "u3-online-batch-choice",
        3,
        "choosing a serving mode",
        4,
        (4, 5),
        "Examine the factors that decide whether a model should be served as a real-time API or as a scheduled batch job, considering latency, cost and freshness of features.",
    ),
    B(
        "u3-k8s-autoscale",
        3,
        "autoscaling model servers",
        3,
        (4, 5),
        "Illustrate how a container orchestrator autoscales a model-serving deployment when request volume spikes. Mention the metric that should drive the scaling decision.",
    ),
    B(
        "u3-rollback",
        3,
        "rollback design",
        4,
        (4, 5, 6),
        "A newly deployed model version starts returning poor predictions within an hour of release. Analyse what must already be in place for the team to roll back within minutes, and describe the rollback steps.",
    ),
    B(
        "u3-image-size",
        3,
        "container pitfalls",
        2,
        (4, 5),
        "Discuss the practical problems of serving ML models from Docker images, such as large image size, GPU driver mismatch and slow cold starts, and suggest a mitigation for each.",
    ),
    B(
        "u3-model-registry",
        3,
        "model registry",
        2,
        (4, 5),
        "Describe the role of a model registry in deployment. Explain how stages such as Staging, Production and Archived control which version is served.",
    ),
    B(
        "u3-scenario-release",
        3,
        "release plan in a scenario",
        4,
        (6, 10),
        "{org} has retrained {system} and must release it while {users} keep using the current version. Note that {latency}. Analyse which release strategy suits this setting and design the step-by-step cut-over, including the signal that would trigger a rollback.",
        scenario=True,
    ),
    B(
        "u3-scenario-pipeline",
        3,
        "CI/CD pipeline design",
        6,
        (10,),
        "Design an end-to-end CI/CD pipeline for {system} at {org}. Draw a neat diagram showing the source repository, automated tests, training, model registry, deployment and monitoring stages, and explain the quality gate placed before each release.",
        scenario=True,
    ),
    B(
        "u3-scenario-scale",
        3,
        "scaling in a scenario",
        4,
        (6,),
        "{org} expects ten times more requests to {system} next quarter. Examine how the deployment should scale, and compare horizontal scaling of model servers with moving part of the workload to batch scoring.",
        scenario=True,
    ),
    # ── Unit 4 · CO4 · Monitoring and feedback ────────────────────────────────
    B(
        "u4-drift-types",
        4,
        "kinds of drift",
        2,
        (4, 5),
        "Differentiate between covariate drift, prior (label) drift and concept drift. Give one example of each from a real deployment.",
    ),
    B(
        "u4-psi-ks",
        4,
        "statistical drift tests",
        3,
        (5, 6),
        "Demonstrate how the Population Stability Index and the two-sample Kolmogorov-Smirnov test are used to detect a shift in a numeric input feature. State the threshold commonly used with each.",
    ),
    B(
        "u4-ground-truth-delay",
        4,
        "delayed ground truth",
        4,
        (4, 5, 6),
        "In many deployments the true label arrives weeks after the prediction. Analyse how a team can still monitor model quality during that delay using proxy signals.",
    ),
    B(
        "u4-retrain-policy",
        4,
        "retraining policy",
        5,
        (5, 6),
        "Evaluate fixed-schedule retraining against drift-triggered retraining. Justify which policy you would choose for a model whose inputs change seasonally.",
    ),
    B(
        "u4-not-every-drift",
        4,
        "drift that should not trigger retraining",
        4,
        (5, 6),
        '"Not every drift alarm should lead to retraining." Examine this statement using the cases of a broken upstream data feed and out-of-scope input traffic.',
    ),
    B(
        "u4-champion-challenger",
        4,
        "champion-challenger evaluation",
        3,
        (4, 5),
        "Explain champion-challenger evaluation in production. Show how a challenger model is compared against the champion without affecting user-facing decisions.",
    ),
    B(
        "u4-observability-signals",
        4,
        "monitoring signals",
        2,
        (4, 5),
        "List the service-level signals (such as latency and error rate) and the model-level signals (such as prediction distribution and confidence) that a monitoring dashboard should show, and explain why both are needed.",
    ),
    B(
        "u4-feedback-bias",
        4,
        "feedback-loop bias",
        4,
        (5, 6),
        "Analyse how a deployed model can influence the very data it is later retrained on, creating a self-reinforcing feedback loop. Suggest one way to break the loop.",
    ),
    B(
        "u4-scenario-drift",
        4,
        "drift investigation in a scenario",
        4,
        (6, 10),
        "{org} notices that {system} has become less reliable since {change}. Analyse which kinds of drift are likely to be involved, explain how each would be detected from the monitoring data, and decide whether retraining alone will fix the problem.",
        scenario=True,
    ),
    B(
        "u4-scenario-monitoring-plan",
        4,
        "monitoring plan",
        6,
        (10,),
        "Design a monitoring and feedback plan for {system} run by {org}. Specify the metrics, the alert thresholds, how ground truth is collected from {users}, and the retraining trigger, keeping in mind that {harm}.",
        scenario=True,
    ),
    B(
        "u4-scenario-dashboard",
        4,
        "monitoring dashboard",
        3,
        (6,),
        "Prepare the layout of a monitoring dashboard for {system}. Identify the panels the on-call engineer at {org} must see first and the alert each panel should raise.",
        scenario=True,
    ),
    # ── Unit 5 · CO5 · Governance ─────────────────────────────────────────────
    B(
        "u5-lineage",
        5,
        "lineage and audit trails",
        2,
        (4, 5),
        "Explain how data lineage and an immutable audit trail let an auditor reconstruct which data, code and model version produced a particular prediction.",
    ),
    B(
        "u5-model-card",
        5,
        "model cards",
        3,
        (4, 5),
        "Prepare the main sections of a model card for a deployed classifier and explain how each section supports governance reviews.",
    ),
    B(
        "u5-human-in-loop",
        5,
        "human oversight",
        4,
        (5, 6),
        "Examine where a human reviewer should sit in an ML decision pipeline for a high-impact use case, and analyse the trade-off between oversight and automation speed.",
    ),
    B(
        "u5-fairness-metrics",
        5,
        "fairness checks",
        4,
        (5, 6),
        "Analyse how demographic parity and equal opportunity measure fairness differently. Explain where in the MLOps pipeline these checks should be automated.",
    ),
    B(
        "u5-regulation",
        5,
        "regulatory obligations",
        2,
        (4, 5),
        "Discuss how data-protection law such as India's Digital Personal Data Protection Act, 2023 affects the collection, retention and use of training data in an MLOps pipeline.",
    ),
    B(
        "u5-approval-workflow",
        5,
        "approval workflow",
        3,
        (4, 5, 6),
        "Illustrate a sign-off workflow for promoting a model to production, naming who approves at each step and what evidence they must see.",
    ),
    B(
        "u5-scenario-governance",
        5,
        "governance framework in a scenario",
        5,
        (10,),
        "{org} is preparing to scale {system} to all {users}. Because {harm}, the leadership wants a governance framework before the roll-out. Evaluate the risk level of the use case and propose matching controls for data, model approval, monitoring and incident response, justifying each control.",
        scenario=True,
    ),
    B(
        "u5-scenario-audit",
        5,
        "audit readiness",
        4,
        (6,),
        "An external auditor asks {org} to explain one wrong decision made by {system}. Examine which records the MLOps platform must hold to answer the auditor, and how they should be protected from tampering.",
        scenario=True,
    ),
    B(
        "u5-scenario-responsible",
        5,
        "responsible AI in a scenario",
        5,
        (6, 10),
        "Evaluate {system} at {org} against the principles of responsible AI: fairness, transparency, accountability and privacy. Recommend one concrete control for each principle.",
        scenario=True,
    ),
]


# ── Syllabus realignment ───────────────────────────────────────────────────────
# The first blueprints above were tagged before the unit notes were available. These are
# their units per the AI254TA syllabus (e.g. runtime environments, model risk, QA and
# security are Unit 3 "Preparing for production"; deployment and monitoring are Unit 4).
_SYLLABUS_UNIT = {
    "u2-env-pinning": 3,
    "u2-model-risk-origins": 3,
    "u2-adversarial": 3,
    "u2-qa-checklist": 3,
    "u2-scenario-prod-ready": 3,
    "u2-repro-audit": 3,
    "u3-shadow-canary": 4,
    "u3-model-packaging": 4,
    "u3-cicd-ml-tests": 4,
    "u3-online-batch-choice": 4,
    "u3-k8s-autoscale": 4,
    "u3-rollback": 4,
    "u3-image-size": 4,
    "u3-model-registry": 4,
    "u3-scenario-release": 4,
    "u3-scenario-pipeline": 4,
    "u3-scenario-scale": 4,
    "u3-batch-realtime": 4,
}


def _realign(bp: Blueprint) -> Blueprint:
    unit = _SYLLABUS_UNIT.get(bp.key, bp.unit)
    if unit == bp.unit:
        return bp
    key = f"u{unit}-" + bp.key.split("-", 1)[1]
    return Blueprint(key, unit, bp.topic, bp.bt, bp.marks, bp.text, bp.scenario, bp.tags, bp.kind)


BLUEPRINTS = [_realign(bp) for bp in BLUEPRINTS]

# ── Questions written from the unit notes (Part B / long) ─────────────────────
BLUEPRINTS += [
    # Unit 1 · Why MLOps, risk, responsible AI, people
    B(
        "u1-scale-practices",
        1,
        "MLOps for scale",
        2,
        (6, 8, 10),
        "Explain how MLOps helps an organisation grow from a handful of models to hundreds in production. Discuss the minimum practices a team must have in place to manage models at that scale.",
    ),
    B(
        "u1-dataops",
        1,
        "DataOps vs MLOps",
        2,
        (5, 6),
        "Compare DataOps and MLOps in terms of goals, assets managed and the teams involved. Explain where the two meet in a production ML system with an example.",
    ),
    B(
        "u1-handover-gap",
        1,
        "notebook hand-over gap",
        4,
        (6, 8),
        "Data scientists often hand over a notebook to engineers and move on to the next project. Analyse the problems this creates once the model is in production and how the operationalization role in MLOps addresses them.",
    ),
    B(
        "u1-intent-account",
        1,
        "intentionality and accountability",
        2,
        (5, 6, 8),
        "Explain intentionality and accountability as the two pillars of responsible AI in MLOps. Give one real-world example of a failure of each.",
    ),
    B(
        "u1-scenario-pipeline-owners",
        1,
        "pipeline with owners",
        3,
        (10,),
        "{org} wants to move {system} from notebook experiments to a dependable service used by {users}. Draw a neat diagram of an end-to-end MLOps pipeline for this use case and explain which MLOps role owns each stage.",
        scenario=True,
    ),
    B(
        "u1-scenario-risk-rigour",
        1,
        "risk-based rigour",
        5,
        (8, 10),
        "Assess the risk of {system} at {org} using the probability and the impact of a model failure, given that {harm}. Recommend the level of MLOps rigour the team should adopt and justify your recommendation.",
        scenario=True,
    ),
    # Unit 2 · Key features, developing models, reproducibility, governance
    B(
        "u2-serve-vs-embed",
        2,
        "model-as-a-service vs embedded",
        2,
        (6, 8),
        "Differentiate between a model-as-a-service (live-scoring) deployment and an embedded model. Discuss when each is preferred, with examples, and the deployment requirements each must meet.",
    ),
    B(
        "u2-deploy-checks",
        2,
        "pre-deployment checks",
        2,
        (6, 8, 10),
        "For a customer-facing, mission-critical model, list the checks a robust CI/CD pipeline performs before deployment, from sign-off standards to load testing, and explain why each check matters.",
    ),
    B(
        "u2-algo-challenges",
        2,
        "algorithm-specific challenges",
        4,
        (6, 8, 10),
        "Different ML algorithms raise different MLOps challenges. Examine these challenges for linear models, tree-based ensembles such as random forest and gradient boosting, and neural networks.",
    ),
    B(
        "u2-repro-elements",
        2,
        "elements of reproducibility",
        2,
        (6, 8, 10),
        "To replay a model's training years later for an audit, several elements must be captured. Explain the role of assumptions, randomness, data, settings, results, implementation and environment in reproducing a model.",
    ),
    B(
        "u2-bias-variance",
        2,
        "bias and variance",
        2,
        (5, 6),
        "Explain the bias-variance trade-off and how it guides the choice between a simpler and a more complex model during experimentation.",
    ),
    B(
        "u2-edge-iteration",
        2,
        "iterating on the edge",
        4,
        (6, 8),
        "Compare centralised retraining, as used for Tesla's autopilot, with on-device learning, as used for Google's GBoard keyboard, for models deployed on millions of edge devices. Analyse the trade-offs of each.",
    ),
    B(
        "u2-data-process-gov",
        2,
        "data and process governance",
        2,
        (6, 8, 10),
        "Explain data governance and process governance in MLOps. Discuss how GDPR principles shape the way training data is collected, stored and used.",
    ),
    B(
        "u2-scenario-features",
        2,
        "feature engineering in a scenario",
        3,
        (8, 10),
        "{org} is building {system} from {inputs}. Apply feature engineering techniques (derivatives, enrichment, encoding and combination) to propose useful features, and explain how a feature store keeps them consistent between training and serving.",
        scenario=True,
    ),
    B(
        "u2-scenario-metrics",
        2,
        "choosing metrics in a scenario",
        5,
        (6, 8),
        "Choose suitable evaluation metrics for {system} at {org} and justify each choice, given that {harm}. Explain how you would cross-check the model's behaviour beyond these metrics before it is approved.",
        scenario=True,
    ),
    # Unit 3 · Preparing for production
    B(
        "u3-format-conversion",
        3,
        "tooling and performance considerations",
        2,
        (6, 8),
        "Explain the tooling and performance considerations when a model built in Python must run in a Java-based or latency-critical production environment. Give an example of converting a model to ONNX or PMML.",
    ),
    B(
        "u3-test-design",
        3,
        "designing model tests",
        3,
        (6, 8, 10),
        "Describe how a model test suite should be designed, covering curated realistic scenarios, deliberately problematic data, statistical metrics and computational metrics. Give an example of a condition that must fail the test.",
    ),
    B(
        "u3-subpopulation",
        3,
        "subpopulation analysis",
        2,
        (5, 6, 8),
        "Explain subpopulation analysis and its role in checking model fairness before release. Illustrate with an example where overall accuracy hides a poorly served group.",
    ),
    B(
        "u3-misuse-leakage",
        3,
        "misuse and data leakage",
        2,
        (6, 8),
        "Apart from adversarial attacks, discuss how an ML model can be misused in ways its designers did not intend, and how a deployed model can leak information about its training data.",
    ),
    B(
        "u3-model-interactions",
        3,
        "interactions between models",
        4,
        (6, 8, 10),
        "Analyse why interactions between several ML models in one organisation are hard to manage, and suggest MLOps controls that reduce the resulting risk.",
    ),
    B(
        "u3-changing-env",
        3,
        "changing environments and misbehaviour",
        2,
        (6, 8),
        "Explain how changing environments and model misbehaviour create risk after a model is released, and describe the mitigation measures MLOps provides for each.",
    ),
    B(
        "u3-scenario-validation",
        3,
        "validation plan in a scenario",
        6,
        (8, 10),
        "{org} must validate {system} before it serves {users}. Design a validation plan covering test data selection, fairness across subpopulations, security threats and final sign-off, keeping in mind that {harm}.",
        scenario=True,
    ),
    B(
        "u3-scenario-attacks",
        3,
        "attacks in a scenario",
        4,
        (6, 8),
        "Attackers are targeting {system} at {org}. Analyse how adversarial inputs and data poisoning could affect it, and propose a safeguard for each threat.",
        scenario=True,
    ),
    # Unit 4 · Deploying, scaling, monitoring, feedback loop
    B(
        "u4-cicd-vocabulary",
        4,
        "integration, delivery, deployment, release",
        2,
        (6, 8),
        "Differentiate between integration, delivery, deployment and release in the context of ML models, with an example for each.",
    ),
    B(
        "u4-deployment-topologies",
        4,
        "deployment topologies and logging",
        2,
        (8, 10),
        "Discuss the deployment scenarios from one model on one server to multiple versions of multiple models on many servers. Explain what a centralised logging system must handle as deployments grow.",
    ),
    B(
        "u4-retrain-bounds",
        4,
        "retraining bounds",
        2,
        (6, 8, 10),
        "Explain the upper and lower bounds on how often a model should be retrained, and how the domain, the cost of retraining and the model's performance shape this decision.",
    ),
    B(
        "u4-drift-root-causes",
        4,
        "root causes of data drift",
        2,
        (6, 8),
        "Explain sample selection bias and non-stationary environments as root causes of data drift, with an example of each. Describe how each can be detected in production.",
    ),
    B(
        "u4-evaluation-store",
        4,
        "model evaluation store",
        2,
        (6, 8),
        "Explain the role of a model evaluation store in MLOps and the information each logged version of a logical model must carry.",
    ),
    B(
        "u4-ab-vs-champion",
        4,
        "A/B testing vs champion/challenger",
        4,
        (8, 10),
        "Compare champion/challenger evaluation with A/B testing for ML models. Explain the stages of an A/B test and when each method should be preferred.",
    ),
    # Unit 5 · Governance, regulation, responsible AI, cloud logging and monitoring
    B(
        "u5-mrm-principles",
        5,
        "model risk management principles",
        2,
        (6, 8, 10),
        "Explain the four principles of model risk management defined for financial institutions (model definition, risk governance, life-cycle management and effective challenge) and how MLOps supports each.",
    ),
    B(
        "u5-ai-regulations",
        5,
        "AI-specific regulations",
        2,
        (6, 8),
        "Discuss the new wave of AI-specific regulations and guidelines, such as the EU framework for trustworthy AI, and their impact on how ML models are built and operated.",
    ),
    B(
        "u5-governance-template",
        5,
        "eight-step governance template",
        2,
        (8, 10),
        "Describe the eight-step template for MLOps governance, from understanding and classifying analytics use cases to monitoring and refining the process.",
    ),
    B(
        "u5-python-logging",
        5,
        "logging in Python",
        3,
        (6, 8),
        "Demonstrate how Python's logging module can be configured to send errors to STDERR, informational messages to STDOUT and all levels to a file. Explain why this is preferred over print statements.",
    ),
    B(
        "u5-sagemaker-azure",
        5,
        "cloud drift monitoring",
        4,
        (8, 10),
        "Compare drift monitoring in AWS SageMaker (data capture, baseline job and constraint violations) with dataset monitors in Azure ML. Examine which suits a team that needs email alerts on drift.",
    ),
    B(
        "u5-metric-types",
        5,
        "metric types",
        2,
        (5, 6),
        "Explain counters, timers and values as metric types in model monitoring, giving an example of each from a model-serving API.",
    ),
    B(
        "u5-scenario-cloud-obs",
        5,
        "cloud observability in a scenario",
        6,
        (8, 10),
        "{org} hosts {system} on a public cloud. Design the logging, monitoring and drift-alerting set-up for it, naming the metrics, log levels and alert thresholds you would use, given that {latency}.",
        scenario=True,
    ),
    B(
        "u5-scenario-template",
        5,
        "governance template in a scenario",
        3,
        (8, 10),
        "Apply the eight-step MLOps governance template to {system} at {org}. Show what each step produces for this use case, keeping in mind that {harm}.",
        scenario=True,
    ),
]

# Higher-order short questions so a CIE can be set on any single unit.
BLUEPRINTS += [
    B(
        "u1-risk-classify",
        1,
        "classifying use-case risk",
        3,
        (4, 5, 6),
        "Classify a movie recommender, a loan-approval model and a crop-yield forecaster used for a government subsidy as low, medium or high risk, using the probability and impact of failure. Justify each classification.",
    ),
    B(
        "u1-stakeholder-conflict",
        1,
        "data scientist vs risk manager",
        4,
        (5, 6),
        "A data scientist wants to ship a more accurate model, but the model risk manager blocks it because it is undocumented. Analyse this conflict and explain how MLOps processes resolve it.",
    ),
    B(
        "u1-responsible-failure",
        1,
        "responsible AI failure",
        4,
        (4, 5, 6),
        "A hiring model learned from historical data to favour one gender. Examine which responsible-AI principle failed and the MLOps control that would have caught the problem before release.",
    ),
    B(
        "u1-traceability-steps",
        1,
        "making models traceable",
        3,
        (4, 5),
        "An organisation cannot tell which model version produced last month's decisions. Apply MLOps practices to list the minimum steps that would make its models traceable.",
    ),
    B(
        "u3-latency-budget",
        3,
        "latency testing",
        3,
        (4, 5, 6),
        "A model must answer within 100 ms at the 95th percentile. Demonstrate how you would test this before release and what you would change if the test fails.",
    ),
    B(
        "u3-population-shift-risk",
        3,
        "risk of a new population",
        4,
        (4, 5, 6),
        "A credit-scoring model trained only on urban branches is about to be used in rural branches. Analyse the risks and propose the tests that must pass before release.",
    ),
    B(
        "u3-poisoning-defence",
        3,
        "defending against poisoning",
        3,
        (4, 5),
        "Apply two defences against data poisoning to a model that is retrained every week from user feedback, and explain what each defence catches.",
    ),
    B(
        "u3-repro-checklist",
        3,
        "reproducibility checklist",
        3,
        (4, 5, 6),
        "Prepare a reproducibility checklist that would let an auditor rebuild a production model's exact training run one year later.",
    ),
]

# ── SEE Part A (short answer, 1-2 marks) ───────────────────────────────────────
S = lambda key, unit, topic, bt, marks, text: Blueprint(  # noqa: E731
    key, unit, topic, bt, marks, text, kind="short"
)
BLUEPRINTS += [
    S(
        "a1-aiops",
        1,
        "MLOps vs AIOps",
        2,
        (2,),
        "State any two differences between MLOps and AIOps.",
    ),
    S("a1-dataops", 1, "DataOps", 1, (2,), "What is DataOps, and how does it relate to MLOps?"),
    S(
        "a1-sme",
        1,
        "subject matter expert",
        2,
        (2,),
        "Why is a subject matter expert needed at the start of an ML project? Give one reason.",
    ),
    S(
        "a1-risk-manager",
        1,
        "model risk manager",
        1,
        (2,),
        "What does a model risk manager or auditor verify before a model goes live?",
    ),
    S(
        "a1-inventory",
        1,
        "model inventory",
        2,
        (1,),
        "A bank has 300 models in production but no list of them. Name the MLOps capability that is missing.",
    ),
    S(
        "a1-architect",
        1,
        "ML architect",
        1,
        (2,),
        "Mention two responsibilities of a machine learning architect in an MLOps team.",
    ),
    S(
        "a1-intentionality",
        1,
        "intentionality",
        1,
        (2,),
        "What is meant by intentionality in responsible AI?",
    ),
    S(
        "a1-scale",
        1,
        "MLOps for scale",
        2,
        (2,),
        "Why does manual model management break down as the number of models grows? Give two reasons.",
    ),
    S(
        "a2-serve-embed",
        2,
        "deployment types",
        2,
        (2,),
        "Differentiate between a model-as-a-service and an embedded model.",
    ),
    S(
        "a2-ground-truth",
        2,
        "ground truth",
        2,
        (2,),
        "What is ground truth in model monitoring, and why can it arrive late?",
    ),
    S(
        "a2-fe-techniques",
        2,
        "feature engineering",
        1,
        (2,),
        "Name two feature engineering techniques and give an example of each.",
    ),
    S("a2-bias-variance", 2, "bias and variance", 1, (2,), "State the bias-variance trade-off."),
    S(
        "a2-random-forest",
        2,
        "random forest and responsible AI",
        2,
        (2,),
        "Why can a random forest model raise responsible AI concerns in production?",
    ),
    S(
        "a2-repro-elements",
        2,
        "reproducibility",
        1,
        (2,),
        "List any four elements that must be versioned to reproduce a trained model.",
    ),
    S("a2-feature-store", 2, "feature store", 1, (1,), "What is a feature store?"),
    S(
        "a2-gboard",
        2,
        "edge iteration",
        2,
        (2,),
        "How does Google's GBoard keyboard improve its model without sending raw typing data to a central server?",
    ),
    S(
        "a2-gdpr",
        2,
        "GDPR",
        1,
        (2,),
        "Mention two GDPR principles that affect how training data is used.",
    ),
    S(
        "a3-onnx",
        3,
        "model conversion",
        2,
        (2,),
        "Why might a scikit-learn model have to be converted to ONNX or PMML before production?",
    ),
    S(
        "a3-compute-metrics",
        3,
        "computational metrics",
        1,
        (2,),
        "Give two computational metrics that a model test should check besides accuracy.",
    ),
    S(
        "a3-subpopulation",
        3,
        "subpopulation analysis",
        1,
        (2,),
        "What is subpopulation analysis in model testing?",
    ),
    S(
        "a3-adversarial-example",
        3,
        "adversarial example",
        1,
        (1,),
        "Define an adversarial example.",
    ),
    S(
        "a3-leakage",
        3,
        "model leakage",
        2,
        (2,),
        "How can a deployed model leak information about its training data? Give one example.",
    ),
    S(
        "a3-interactions",
        3,
        "model interactions",
        2,
        (2,),
        "Why are interactions between models considered a source of risk?",
    ),
    S(
        "a3-validation-purpose",
        3,
        "model validation",
        1,
        (2,),
        "State the purpose of model validation before production.",
    ),
    S(
        "a3-extreme-values",
        3,
        "test data",
        2,
        (2,),
        "Why should model test data deliberately include extreme and missing values?",
    ),
    S(
        "a4-delivery-deployment",
        4,
        "delivery vs deployment",
        2,
        (2,),
        "Differentiate between continuous delivery and continuous deployment.",
    ),
    S(
        "a4-artifact",
        4,
        "ML artifact",
        1,
        (2,),
        "What does an ML artifact contain besides the trained model?",
    ),
    S(
        "a4-maintenance",
        4,
        "maintenance in production",
        1,
        (2,),
        "List three aspects of a model that must be monitored while it is maintained in production.",
    ),
    S(
        "a4-upper-bound",
        4,
        "retraining upper bound",
        2,
        (2,),
        "Why should a model be retrained at least once a year even if it still performs well?",
    ),
    S(
        "a4-univariate",
        4,
        "univariate drift tests",
        1,
        (2,),
        "Name two univariate statistical tests used to detect input drift.",
    ),
    S(
        "a4-selection-bias",
        4,
        "sample selection bias",
        2,
        (2,),
        "What is sample selection bias? Give an example.",
    ),
    S("a4-eval-store", 4, "model evaluation store", 1, (2,), "What is a model evaluation store?"),
    S(
        "a4-champion",
        4,
        "champion/challenger",
        2,
        (1,),
        "In champion/challenger evaluation, which model's predictions are shown to users?",
    ),
    S(
        "a4-ab-hard",
        4,
        "A/B testing",
        2,
        (2,),
        "Why is A/B testing harder to run for ML models than for user-interface changes?",
    ),
    S(
        "a5-pra",
        5,
        "model risk management",
        1,
        (2,),
        "List the four principles of model risk management defined by the UK PRA.",
    ),
    S("a5-gxp", 5, "GxP", 1, (2,), "What is GxP, and which industry does it regulate?"),
    S(
        "a5-ra-elements",
        5,
        "responsible AI elements",
        1,
        (2,),
        "Name any two of the five key elements of responsible AI.",
    ),
    S(
        "a5-log-levels",
        5,
        "log levels",
        1,
        (2,),
        "List the five common Python log levels from least to most severe.",
    ),
    S(
        "a5-logging-print",
        5,
        "logging vs print",
        2,
        (2,),
        "Give two advantages of using a logging facility over print() statements.",
    ),
    S(
        "a5-metric-types",
        5,
        "metric types",
        1,
        (2,),
        "Name three metric types found in metric-capturing systems.",
    ),
    S(
        "a5-data-capture",
        5,
        "SageMaker data capture",
        1,
        (2,),
        "What does data capture do in AWS SageMaker model monitoring?",
    ),
    S(
        "a5-multi-sink",
        5,
        "multiple log destinations",
        2,
        (2,),
        "Why might an application log to several destinations at the same time?",
    ),
    S(
        "a5-template-step1",
        5,
        "governance template",
        1,
        (1,),
        "What is the first step of the eight-step MLOps governance template?",
    ),
    S(
        "a5-cloudwatch",
        5,
        "CloudWatch",
        1,
        (2,),
        "What does AWS CloudWatch provide for a deployed ML model?",
    ),
]


def render_all() -> list[dict]:
    """Expand blueprints into concrete candidate questions."""
    out: list[dict] = []
    for bp in BLUEPRINTS:
        if bp.kind != "long":
            continue
        contexts = DOMAINS if bp.scenario else [None]
        for ctx in contexts:
            text = bp.text.format(**ctx) if ctx else bp.text
            text = text[0].upper() + text[1:]
            for marks in bp.marks:
                out.append(
                    {
                        "id": f"{bp.key}{'@' + ctx['key'] if ctx else ''}#{marks}",
                        "blueprint": bp.key,
                        "family": family_of(bp.key),
                        "domain": ctx["key"] if ctx else None,
                        "unit": bp.unit,
                        "co": bp.co,
                        "topic": bp.topic,
                        "bt": bp.bt,
                        "marks": marks,
                        "scenario": bp.scenario,
                        "question": text,
                    }
                )
    return out


def render_see() -> list[dict]:
    """One candidate per blueprint (x domain) for SEE papers; marks are chosen per slot."""
    out: list[dict] = []
    for bp in BLUEPRINTS:
        contexts = DOMAINS if bp.scenario else [None]
        for ctx in contexts:
            text = bp.text.format(**ctx) if ctx else bp.text
            out.append(
                {
                    "id": f"{bp.key}{'@' + ctx['key'] if ctx else ''}",
                    "blueprint": bp.key,
                    "family": family_of(bp.key),
                    "domain": ctx["key"] if ctx else None,
                    "unit": bp.unit,
                    "co": bp.co,
                    "topic": bp.topic,
                    "bt": bp.bt,
                    "marks_options": list(bp.marks),
                    "kind": bp.kind,
                    "scenario": bp.scenario,
                    "question": text[0].upper() + text[1:],
                }
            )
    return out


def fits_see_slot(marks_options: list[int], slot: int) -> bool:
    """Whether a question written for ``marks_options`` can carry ``slot`` marks on an SEE."""
    if slot in marks_options:
        return True
    bands = {4: {4, 5}, 6: {5, 6}, 8: {6, 8, 10}, 10: {8, 10}}
    return bool(bands.get(slot, set()) & set(marks_options))


# ── Topic families ─────────────────────────────────────────────────────────────
# Blueprints that test the same idea with different wording (e.g. "describe the
# governance template" and "apply the governance template"). A paper uses at most one
# question per family, so Part A never gives away a Part B answer and OR pairs differ.
FAMILIES: dict[str, list[str]] = {
    "gov-template": ["u5-governance-template", "u5-scenario-template", "a5-template-step1"],
    "py-logging": ["u5-python-logging", "a5-logging-print", "a5-log-levels", "a5-multi-sink"],
    "feature-store": ["u2-feature-store", "a2-feature-store", "u2-scenario-features"],
    "risk-rigour": ["u1-risk-matrix", "u1-scenario-risk-rigour", "u1-risk-classify"],
    "repro": ["u2-repro-elements", "a2-repro-elements", "u3-repro-audit", "u3-repro-checklist"],
    "runtime": ["u3-env-pinning", "u3-format-conversion", "a3-onnx"],
    "subpopulation": ["u3-subpopulation", "a3-subpopulation"],
    "adversarial": [
        "u3-adversarial",
        "u3-scenario-attacks",
        "a3-adversarial-example",
        "u3-poisoning-defence",
    ],
    "online-eval": ["u4-champion-challenger", "u4-ab-vs-champion", "a4-champion", "a4-ab-hard"],
    "eval-store": ["u4-evaluation-store", "a4-eval-store"],
    "retraining": ["u4-retrain-policy", "u4-retrain-bounds", "a4-upper-bound"],
    "drift-causes": ["u4-drift-root-causes", "a4-selection-bias", "u4-drift-types"],
    "serving-mode": [
        "u2-serve-vs-embed",
        "a2-serve-embed",
        "u4-online-batch-choice",
        "u4-batch-realtime",
    ],
    "cicd-vocab": ["u4-cicd-vocabulary", "a4-delivery-deployment"],
    "metric-types": ["u5-metric-types", "a5-metric-types"],
    "cloud-monitoring": [
        "u5-sagemaker-azure",
        "a5-data-capture",
        "a5-cloudwatch",
        "u5-scenario-cloud-obs",
    ],
    "mrm": ["u5-mrm-principles", "a5-pra"],
    "dataops": ["u1-dataops", "a1-dataops"],
    "intentionality": ["u1-intent-account", "a1-intentionality", "u1-responsible-failure"],
    "ra-elements": ["a5-ra-elements", "u5-scenario-responsible"],
    "bias-variance": ["u2-bias-variance", "a2-bias-variance"],
    "edge": ["u2-edge-iteration", "a2-gboard"],
    "gdpr": ["u2-data-process-gov", "a2-gdpr", "u5-regulation"],
    "scale": ["u1-scale-practices", "a1-scale"],
    "test-design": ["u3-test-design", "a3-compute-metrics", "a3-extreme-values", "u3-qa-checklist"],
    "interactions": ["u3-model-interactions", "a3-interactions"],
    "misuse": ["u3-misuse-leakage", "a3-leakage"],
    "validation": ["u3-scenario-validation", "a3-validation-purpose", "u3-scenario-prod-ready"],
    "artifact": ["u4-model-packaging", "a4-artifact"],
    "monitoring-signals": ["u4-observability-signals", "a4-maintenance", "u4-scenario-dashboard"],
    "pipeline-design": ["u1-scenario-pipeline-owners", "u4-scenario-pipeline"],
    "roles": ["u1-roles-handoff", "u1-scenario-team", "u1-handover-gap"],
    "eval-metrics": ["u2-eval-beyond-accuracy", "u2-scenario-metrics"],
    "drift-investigation": ["u4-scenario-drift", "u4-not-every-drift"],
    "release-rollback": ["u4-rollback", "u4-scenario-release", "u4-shadow-canary"],
    "ops-variants": ["u1-mlops-vs-modelops", "a1-aiops"],
    "drift-tests": ["u4-psi-ks", "a4-univariate"],
}
_FAMILY_OF = {key: fam for fam, keys in FAMILIES.items() for key in keys}
_unknown = set(_FAMILY_OF) - {bp.key for bp in BLUEPRINTS}
assert not _unknown, f"family lists unknown blueprints: {_unknown}"


def family_of(key: str) -> str:
    return _FAMILY_OF.get(key, key)
