/* QuestionCraft · Phase 3 dashboard. Vanilla JS, no build step. */
(() => {
  "use strict";

  const $ = (s, el = document) => el.querySelector(s);
  const esc = (s) => String(s ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
  const fmt = (x, d = 2) => (x === null || x === undefined || Number.isNaN(+x) ? "–" : (+x).toFixed(d));
  const pct = (x) => (x === null || x === undefined ? "–" : `${Math.round(x * 100)}%`);
  const when = (iso) => { try { return new Date(iso).toLocaleString(undefined, { day: "2-digit", month: "short", hour: "2-digit", minute: "2-digit" }); } catch { return iso; } };
  const SVGNS = "http://www.w3.org/2000/svg";

  async function api(path, opts = {}) {
    const res = await fetch(path, { headers: { "Content-Type": "application/json" }, credentials: "same-origin", ...opts });
    const body = await res.json().catch(() => ({}));
    if (res.status === 401 && !path.startsWith("/phase3/auth/")) openSignin(body.detail);
    if (!res.ok) throw new Error(body.detail || `${res.status} ${res.statusText}`);
    return body;
  }
  const post = (path, data) => api(path, { method: "POST", body: JSON.stringify(data || {}) });

  let toastTimer;
  function toast(msg) {
    const t = $("#toast");
    t.textContent = msg;
    t.classList.add("is-on");
    clearTimeout(toastTimer);
    toastTimer = setTimeout(() => t.classList.remove("is-on"), 4200);
  }

  async function busy(btn, label, fn) {
    const old = btn.textContent;
    btn.disabled = true;
    btn.textContent = label;
    try { return await fn(); }
    catch (e) { toast(e.message); throw e; }
    finally { btn.disabled = false; btn.textContent = old; }
  }

  // Round icon badges: check (ok), ! (warn, ring), ! (alarm, filled), cross (fail), dash (idle). The word is always shown.
  const ICON = {
    ok: '<path d="M5 8.3l2 2 4-4.4"/>',
    warn: '<path d="M8 4.8v3.6M8 11.1v.1"/>',
    fail: '<path d="M5.6 5.6l4.8 4.8M10.4 5.6l-4.8 4.8"/>',
    idle: '<path d="M5.5 8h5"/>',
    alert: '<path d="M8 4.8v3.6M8 11.1v.1"/>',
  };
  const mark = (status, word) => {
    const label = word || { ok: "OK", warn: "Watch", fail: "Fail", idle: "Idle", alert: "Alarm" }[status] || status;
    return `<span class="mark mark--${status}"><svg viewBox="0 0 16 16" aria-hidden="true"><circle cx="8" cy="8" r="7"/>${ICON[status] || ""}</svg>${label}</span>`;
  };

  /* ── Hero stagger ─────────────────────────────────── */
  document.querySelectorAll("[data-stagger]").forEach((el) => {
    const words = el.textContent.trim().split(/\s+/);
    el.innerHTML = words.map((w, i) => `<span class="stagger__item" style="--i:${i}">${esc(w)}</span>`).join(" ");
  });

  /* ── Overview / pipeline ──────────────────────────── */
  async function loadOverview() {
    const o = await api("/phase3/overview");
    const p = o.production;
    $("#led-prod").textContent = p ? `v${p.version} · ${p.tags.recipe}` : "Bootstrapping…";
    $("#led-drift").textContent = o.latest_drift ? `${o.latest_drift.status} · ${o.latest_drift.mode}` : "Not run";
    $("#led-paper").textContent = o.latest_paper ? `${o.latest_paper.exam} · ${o.latest_paper.status}` : "None yet";
    $("#led-audit").textContent = o.audit.valid ? `Intact · ${o.audit.entries}` : `Broken at #${o.audit.broken_at}`;

    const boot = $("#boot");
    if (o.bootstrap.state === "running" || (!p && o.bootstrap.state !== "error")) {
      boot.hidden = false;
      boot.textContent = "Registering v1 in MLflow. The first start takes about a minute.";
      setTimeout(refreshAll, 5000);
    } else if (o.bootstrap.state === "error") {
      boot.hidden = false;
      boot.textContent = `Bootstrap failed: ${o.bootstrap.error}`;
    } else boot.hidden = true;

    $("#stages").innerHTML = o.stages.map((s, i) => `
      <li class="stage is-${s.status}">
        <div class="stage__top"><span class="stage__idx">${String(i + 1).padStart(2, "0")}</span>${mark(s.status)}</div>
        <div class="stage__name">${esc(s.name)}</div>
        <div class="stage__tool">${esc(s.tool)}</div>
        <div class="stage__metric">${esc(s.metric)}</div>
        <div class="stage__detail">${esc(s.detail)}</div>
      </li>`).join("");
    return o;
  }

  async function loadServices() {
    try {
      const s = await api("/phase3/services");
      $("#services").innerHTML = s.filter((x) => x.port !== 8000).map((x) =>
        `<a class="svc ${x.up ? "is-up" : ""}" href="${x.url}" target="_blank" rel="noopener" title="${esc(x.name)} on :${x.port} ${x.up ? "is running" : "is not running. Start everything with: python scripts/monitoring_stack.py all"}"><span class="svc__dot"></span><span class="svc__name">${esc(x.name.split(" ")[0])}</span><span class="svc__state">${x.up ? "live" : "off"}</span></a>`).join("");
    } catch { /* optional */ }
  }

  /* ── Drift ─────────────────────────────────────────── */
  let driftMode = "temporal";
  let lastDrift = null;

  async function loadModes() {
    const modes = await api("/phase3/drift/modes");
    const wrap = $("#drift-modes");
    wrap.innerHTML = modes.map((m) => `<button type="button" role="radio" aria-checked="${m.mode === driftMode}" data-mode="${m.mode}" title="${esc(m.label)}">${esc(m.label.split(":")[0])}</button>`).join("");
    wrap.addEventListener("click", (e) => {
      const b = e.target.closest("button[data-mode]");
      if (!b) return;
      driftMode = b.dataset.mode;
      wrap.querySelectorAll("button").forEach((x) => x.setAttribute("aria-checked", x === b));
    });
  }

  $("#severity").addEventListener("input", (e) => { $("#sev-out").textContent = pct(+e.target.value); });

  $("#drift-form").addEventListener("submit", async (e) => {
    e.preventDefault();
    const r = await busy($("#drift-run"), "Running tests…", () => post("/phase3/drift/run", {
      mode: driftMode, severity: +$("#severity").value, seed: +$("#drift-seed").value,
    }));
    renderDrift(r);
    toast(`Drift check: ${r.status}. Logged to MLflow, TensorBoard and the audit trail.`);
    loadDriftHistory(); loadOverview(); loadGovernance();
  });

  function renderDrift(r, pick) {
    if (!r || !r.features) return;
    lastDrift = r;
    const word = { drift: "Drift detected.", warning: "Something moved.", stable: "Stable." }[r.status];
    const perf = r.performance;
    const sig = [
      ["Feature drift", pct(r.drift_share), "of features, alarm ≥ 20%", r.signals.feature_drift],
      ["Domain classifier", fmt(r.domain_auc), "ROC-AUC, alarm ≥ 0.75", r.signals.domain_classifier],
      ["Prediction mix", `p ${r.prediction.p_value < 0.001 ? "<.001" : fmt(r.prediction.p_value, 3)}`, "χ² on predicted BT, α 0.01", r.signals.prediction_drift],
      ["Accuracy", perf ? `${pct(perf.window_accuracy)}` : "n/a", perf ? `baseline ${pct(perf.baseline_accuracy)}, alarm −10 pts` : "unlabelled window", r.signals.performance],
    ];
    const sel = pick || (r.features.find((f) => f.drifted) || r.features[0]).feature;
    const feat = r.features.find((f) => f.feature === sel);
    const maxPsi = Math.max(0.4, ...r.features.map((f) => f.psi));

    $("#drift-result").innerHTML = `
      <div class="verdict">
        <div>
          <p class="verdict__word">${word}</p>
          <p class="verdict__meta">${esc(r.mode_label)} · ${r.mode === "live" ? `${r.window_rows} live questions` : `${pct(r.severity)} of ${r.window_rows} questions`} · model v${r.model_version} · reference ${r.reference_rows} rows · ${r.seconds}s</p>
        </div>
        <div class="action">
          <div class="action__label">Recommended action · ${esc(r.recommendation.action.replace("_", " "))}</div>
          <p>${esc(r.recommendation.text)}</p>
          ${r.recommendation.action === "retrain" ? `<div class="btn-row"><a class="btn btn--sm" href="#versions" data-goto-recipe="drift-retrain">Go to retraining</a></div>` : ""}
        </div>
      </div>
      <div class="signals">${sig.map(([n, v, rule, on]) => `
        <div class="signal ${on ? "is-on" : ""}"><div class="signal__name">${n}${on ? " · alarm" : ""}</div><div class="signal__val">${v}</div><div class="signal__rule">${rule}</div></div>`).join("")}
      </div>
      <div class="grid-2">
        <div>
          <h3 class="h3">Per-feature tests · click a row</h3>
          <table class="data">
            <thead><tr><th>Feature</th><th class="num">Ref. mean</th><th class="num">Now</th><th class="num">KS p</th><th>PSI</th><th></th></tr></thead>
            <tbody>${r.features.map((f) => `
              <tr data-feature="${f.feature}" class="${f.feature === sel ? "is-pick" : ""}">
                <td>${esc(f.feature.replaceAll("_", " "))}</td>
                <td class="num">${fmt(f.ref_mean)}</td>
                <td class="num">${fmt(f.cur_mean)}</td>
                <td class="num">${f.p_value < 0.001 ? "<.001" : fmt(f.p_value, 3)}</td>
                <td><div class="bar" title="PSI ${fmt(f.psi, 3)}"><span style="width:${Math.min(100, (f.psi / maxPsi) * 100)}%"></span><i style="left:${(0.2 / maxPsi) * 100}%"></i></div></td>
                <td>${f.drifted ? mark("fail", "Drift") : ""}</td>
              </tr>`).join("")}
            </tbody>
          </table>
          <p class="note">Flagged when the KS test is significant after Bonferroni correction and PSI ≥ 0.10. The tick on each bar marks PSI 0.2.</p>
        </div>
        <div>
          <h3 class="h3">${esc(feat.feature.replaceAll("_", " "))} · reference vs window</h3>
          <div class="chart" id="hist"></div>
          <div class="legend"><span>Reference</span><span class="is-solid">Window</span></div>
          <h3 class="h3" style="margin-top:32px">Predicted Bloom's level mix</h3>
          <div class="chart" id="predmix"></div>
          <div class="legend"><span>Reference</span><span class="is-solid">Window</span></div>
          ${r.sample && r.sample.length ? `<h3 class="h3" style="margin-top:32px">What the drifted traffic looks like</h3>
          <ul class="samples">${r.sample.slice(0, 3).map((s) => `<li><b>${esc(s.source)}</b>${esc(s.question)}</li>`).join("")}</ul>` : ""}
        </div>
      </div>`;

    drawPairedBars($("#hist"), feat.histogram.reference, feat.histogram.current,
      feat.histogram.edges.slice(0, -1).map((e) => fmt(e, Math.abs(e) < 10 ? 2 : 0)));
    drawPairedBars($("#predmix"), r.prediction.reference, r.prediction.current, r.prediction.classes);

    $("#drift-result").querySelectorAll("tr[data-feature]").forEach((tr) =>
      tr.addEventListener("click", () => renderDrift(lastDrift, tr.dataset.feature)));
    const go = $("#drift-result [data-goto-recipe]");
    if (go) go.addEventListener("click", () => { $("#recipe").value = go.dataset.gotoRecipe; describeRecipe(); });
  }

  function svg(w, h) {
    const s = document.createElementNS(SVGNS, "svg");
    s.setAttribute("viewBox", `0 0 ${w} ${h}`);
    s.setAttribute("role", "img");
    return s;
  }
  function el(tag, attrs, text) {
    const e = document.createElementNS(SVGNS, tag);
    for (const [k, v] of Object.entries(attrs)) e.setAttribute(k, v);
    if (text !== undefined) e.textContent = text;
    return e;
  }

  function drawPairedBars(host, ref, cur, labels) {
    const W = 460, H = 170, pad = { l: 4, r: 4, t: 8, b: 26 };
    const n = ref.length, max = Math.max(...ref, ...cur, 0.01);
    const bw = (W - pad.l - pad.r) / n;
    const y = (v) => pad.t + (H - pad.t - pad.b) * (1 - v / max);
    const s = svg(W, H);
    s.appendChild(el("line", { x1: pad.l, x2: W - pad.r, y1: H - pad.b, y2: H - pad.b, stroke: "#141210" }));
    const every = Math.ceil(n / 6);
    for (let i = 0; i < n; i++) {
      const x = pad.l + i * bw;
      const inner = bw * 0.38;
      s.appendChild(el("rect", { x: x + bw * 0.1, y: y(ref[i]), width: inner, height: H - pad.b - y(ref[i]), fill: "none", stroke: "#141210", "stroke-width": 1 }));
      s.appendChild(el("rect", { x: x + bw * 0.1 + inner + 2, y: y(cur[i]), width: inner, height: H - pad.b - y(cur[i]), fill: "#141210" }));
      if (i % every === 0 || n <= 8) s.appendChild(el("text", { x: x + bw / 2, y: H - 8, "text-anchor": "middle" }, labels[i]));
    }
    s.setAttribute("aria-label", "Paired bar chart: reference outline bars against current window solid bars");
    host.replaceChildren(s);
  }

  async function loadDriftHistory() {
    const h = await api("/phase3/drift/history?limit=30");
    const host = $("#drift-history-chart");
    if (!h.length) { host.innerHTML = `<p class="empty">Runs will appear here.</p>`; return; }
    const W = 560, H = 190, pad = { l: 34, r: 8, t: 12, b: 28 };
    const s = svg(W, H);
    const x = (i) => pad.l + (h.length === 1 ? (W - pad.l - pad.r) / 2 : (i * (W - pad.l - pad.r)) / (h.length - 1));
    const y = (v) => pad.t + (H - pad.t - pad.b) * (1 - v);
    [0, 0.2, 0.5, 1].forEach((v) => {
      s.appendChild(el("line", { x1: pad.l, x2: W - pad.r, y1: y(v), y2: y(v), stroke: v === 0.2 ? "#141210" : "rgba(20,18,16,.14)", "stroke-dasharray": v === 0.2 ? "4 3" : "" }));
      s.appendChild(el("text", { x: pad.l - 6, y: y(v) + 3, "text-anchor": "end" }, v === 0.2 ? "alarm" : v.toFixed(1)));
    });
    const pts = h.map((r, i) => `${x(i)},${y(r.drift_share)}`).join(" ");
    s.appendChild(el("polyline", { points: pts, fill: "none", stroke: "#141210", "stroke-width": 1.5 }));
    const auc = h.map((r, i) => `${x(i)},${y(Math.max(0, (r.domain_auc - 0.5) * 2))}`).join(" ");
    s.appendChild(el("polyline", { points: auc, fill: "none", stroke: "#141210", "stroke-width": 1, "stroke-dasharray": "2 3" }));
    h.forEach((r, i) => {
      const c = el("rect", { x: x(i) - 4, y: y(r.drift_share) - 4, width: 8, height: 8, fill: r.status === "stable" ? "#f3ede1" : "#141210", stroke: "#141210" });
      c.appendChild(el("title", {}, `${r.mode} · ${r.status} · share ${pct(r.drift_share)} · AUC ${fmt(r.domain_auc)}`));
      s.appendChild(c);
      if (h.length <= 12) s.appendChild(el("text", { x: x(i), y: H - 8, "text-anchor": "middle" }, r.mode.slice(0, 6)));
    });
    host.replaceChildren(s);
    const lg = document.createElement("div");
    lg.className = "legend";
    lg.innerHTML = `<span class="is-solid">Drift share (filled = alarm or watch)</span><span>Dashed: domain AUC, rescaled</span>`;
    host.appendChild(lg);
  }

  $("#classify-form").addEventListener("submit", async (e) => {
    e.preventDefault();
    const text = $("#classify-text").value.trim() || $("#classify-text").placeholder;
    const r = await post("/phase3/classify", { question_text: text });
    $("#classify-out").textContent = `${r.bloom_level} · confidence ${fmt(r.confidence)} · served by v${r.model_version}`;
    $("#classify-text").value = "";
  });

  /* ── Versions ──────────────────────────────────────── */
  let recipes = [];
  async function loadRecipes() {
    recipes = await api("/phase3/recipes");
    $("#recipe").innerHTML = recipes.map((r) => `<option value="${r.key}">${esc(r.key)} · ${esc(r.features)}</option>`).join("");
    $("#recipe").value = "drift-retrain";
    describeRecipe();
  }
  function describeRecipe() {
    const r = recipes.find((x) => x.key === $("#recipe").value);
    $("#recipe-desc").innerHTML = r ? `${esc(r.description)} <em>Reason recorded on the version:</em> ${esc(r.reason)}` : "";
  }
  $("#recipe").addEventListener("change", describeRecipe);

  $("#train-form").addEventListener("submit", async (e) => {
    e.preventDefault();
    const r = await busy($("#train-run"), "Training and logging to MLflow…", () => post("/phase3/versions/train", { recipe: $("#recipe").value }));
    toast(`Registered v${r.version} in Staging. Gates ${r.gates.passed ? "pass" : "fail"}.`);
    await loadVersions();
    renderGates(r.gates);
    loadOverview(); loadGovernance();
  });

  $("#rollback").addEventListener("click", async () => {
    const r = await busy($("#rollback"), "Rolling back…", () => post("/phase3/versions/rollback"));
    toast(r.rolled_back ? `Production rolled back: v${r.from} → v${r.to}` : r.reason);
    loadVersions(); loadOverview(); loadGovernance();
  });

  async function loadVersions() {
    const vs = await api("/phase3/versions");
    const host = $("#lineage");
    if (!vs.length) { host.innerHTML = `<li class="empty">No versions yet.</li>`; return; }
    host.innerHTML = vs.map((v) => `
      <li class="ver ${v.stage === "Production" ? "is-prod" : ""}">
        <div class="ver__no">v${v.version}</div>
        <div>
          <div class="ver__head"><span class="pill pill--${v.stage}">${v.stage}</span><span class="ver__recipe">${esc(v.tags.recipe || "")}</span>${v.aliases.map((a) => `<span class="mono">@${esc(a)}</span>`).join("")}</div>
          <p class="ver__reason">${esc(v.tags.reason || "")}</p>
          <div class="ver__meta">
            <span>F1 ${fmt(v.metrics.golden_f1_macro, 3)}</span>
            <span>acc ${fmt(v.metrics.golden_accuracy, 3)}</span>
            <span>${v.metrics.train_rows || "?"} rows</span>
            <span>data ${esc((v.tags.data_hash || "").slice(0, 8))}</span>
            <span>parent ${esc(v.tags.parent_version || "–")}</span>
            <span>${when(v.created)}</span>
          </div>
        </div>
        <div class="ver__actions">
          <button class="btn btn--ghost btn--sm" data-gates="${v.version}">Gates</button>
          ${v.stage === "Staging" ? `<button class="btn btn--sm" data-promote="${v.version}" data-perm="model.promote">Promote</button>` : ""}
          <button class="btn btn--ghost btn--sm" data-card="${v.version}">Model card</button>
        </div>
      </li>`).join("");

    host.querySelectorAll("[data-gates]").forEach((b) => b.addEventListener("click", async () => renderGates(await api(`/phase3/versions/${b.dataset.gates}/gates`))));
    host.querySelectorAll("[data-promote]").forEach((b) => b.addEventListener("click", async () => {
      const r = await busy(b, "Checking…", () => post(`/phase3/versions/${b.dataset.promote}/promote`));
      renderGates(r);
      toast(r.promoted ? `v${r.version} is now Production${r.replaced ? `; v${r.replaced} archived` : ""}.` : `Promotion refused: ${r.checks.filter((c) => !c.passed).map((c) => c.gate).join(", ")}`);
      loadVersions(); loadOverview(); loadGovernance();
    }));
    host.querySelectorAll("[data-card]").forEach((b) => b.addEventListener("click", async () => renderCard(await api(`/phase3/versions/${b.dataset.card}/card`))));

    drawF1(vs.slice().reverse());
  }

  function drawF1(vs) {
    const W = 380, H = 190, pad = { l: 44, r: 4, t: 22, b: 24 };
    const max = Math.max(0.45, ...vs.map((v) => v.metrics.golden_f1_macro || 0)) * 1.15;
    const bw = (W - pad.l - pad.r) / Math.max(vs.length, 4);
    const y = (v) => pad.t + (H - pad.t - pad.b) * (1 - v / max);
    const s = svg(W, H);
    const floor = 0.30;
    s.appendChild(el("line", { x1: pad.l, x2: W - pad.r, y1: y(floor), y2: y(floor), stroke: "#141210", "stroke-dasharray": "4 3" }));
    s.appendChild(el("text", { x: pad.l - 6, y: y(floor) + 3, "text-anchor": "end" }, "gate .30"));
    s.appendChild(el("line", { x1: pad.l, x2: W - pad.r, y1: H - pad.b, y2: H - pad.b, stroke: "#141210" }));
    vs.forEach((v, i) => {
      const f = v.metrics.golden_f1_macro || 0;
      const x = pad.l + i * bw + bw * 0.2;
      const bar = el("rect", { x, y: y(f), width: bw * 0.6, height: H - pad.b - y(f), fill: v.stage === "Production" ? "#141210" : "#f3ede1", stroke: "#141210", "stroke-dasharray": v.stage === "Archived" ? "3 2" : "" });
      bar.appendChild(el("title", {}, `v${v.version} ${v.stage}: F1 ${f.toFixed(3)}`));
      s.appendChild(bar);
      s.appendChild(el("text", { x: x + bw * 0.3, y: y(f) - 6, "text-anchor": "middle" }, f.toFixed(3)));
      s.appendChild(el("text", { x: x + bw * 0.3, y: H - 8, "text-anchor": "middle" }, `v${v.version}`));
    });
    $("#f1-chart").replaceChildren(s);
    const lg = document.createElement("div");
    lg.className = "legend";
    lg.innerHTML = `<span class="is-solid">Production</span><span>Staging</span><span style="opacity:.7">Dashed: archived</span>`;
    $("#f1-chart").appendChild(lg);
  }

  function renderGates(g) {
    $("#gate-panel").innerHTML = `
      <div class="gates">
        <p class="gates__title">v${g.version}: ${g.passed ? "every gate passes" : "blocked by the gates"}${g.promoted ? ", promoted" : ""}.</p>
        ${g.checks.map((c) => `<div class="gate">${mark(c.passed ? "ok" : "fail", c.passed ? "Pass" : "Fail")}<div>${esc(c.gate)}<small>${esc(c.rule)} · value ${esc(typeof c.value === "number" ? fmt(c.value, 3) : c.value)}</small></div></div>`).join("")}
      </div>`;
  }

  function renderCard(c) {
    $("#gate-panel").innerHTML = `
      <div class="gates">
        <p class="gates__title">Model card · v${c.version}</p>
        <p class="note"><strong>Why it exists.</strong> ${esc(c.why_this_version_exists)}</p>
        <p class="note"><strong>Intended use.</strong> ${esc(c.intended_use)}</p>
        <p class="note"><strong>Data.</strong> ${c.training_data.rows} rows (${Object.entries(c.training_data.by_subject).map(([k, v]) => `${k} ${v}`).join(", ")}), md5 <span class="mono">${esc(c.training_data.md5.slice(0, 12))}</span>. ${esc(c.training_data.personal_data)}</p>
        <p class="note"><strong>Out of scope.</strong> ${c.out_of_scope.map(esc).join("; ")}.</p>
        <p class="note"><strong>Limitations.</strong> ${c.limitations.map(esc).join(" ")}</p>
        <p class="note"><strong>Owners.</strong> ${esc(c.owners.model_owner)}; approver ${esc(c.owners.approver)}.</p>
      </div>`;
  }

  /* ── Paper ─────────────────────────────────────────── */
  $("#paper-date").valueAsDate = new Date();

  let exams = [];
  async function loadExams() {
    exams = await api("/phase3/exams");
    $("#exam").innerHTML = exams.map((x) => `<option value="${x.key}">${esc(x.label)}</option>`).join("");
    $("#exam").value = "CIE-2";
    syncExamFields();
  }
  const UNIT_TOPICS = {
    1: "Why MLOps, people",
    2: "Key features, developing models",
    3: "Preparing for production",
    4: "Deploying, monitoring",
    5: "Governance, cloud logging",
  };
  function setUnits(list) {
    $("#unit-picks").innerHTML = [1, 2, 3, 4, 5].map((u) =>
      `<button type="button" role="checkbox" aria-checked="${list.includes(u)}" data-unit="${u}" title="${UNIT_TOPICS[u]}">Unit ${u}</button>`).join("");
  }
  $("#unit-picks").addEventListener("click", (e) => {
    const b = e.target.closest("button[data-unit]");
    if (!b) return;
    const on = b.getAttribute("aria-checked") !== "true";
    if (!on && $("#unit-picks").querySelectorAll('[aria-checked="true"]').length === 1) {
      toast("A test needs at least one unit.");
      return;
    }
    b.setAttribute("aria-checked", on);
  });
  const pickedUnits = () => [...$("#unit-picks").querySelectorAll('[aria-checked="true"]')].map((b) => +b.dataset.unit);
  function syncExamFields() {
    const x = exams.find((e) => e.key === $("#exam").value) || {};
    const see = x.kind === "see";
    $("#units-field").hidden = see;
    if (!see) setUnits(x.units_default || [1, 2]);
    $("#session-field").hidden = !see;
    $("#date-field").hidden = see;
    if (see && !$("#paper-session").value) $("#paper-session").value = x.session_default || "";
    if (see) $("#paper-session").placeholder = x.session_default || "";
  }
  $("#exam").addEventListener("change", () => { $("#paper-session").value = ""; syncExamFields(); });

  $("#paper-form").addEventListener("submit", async (e) => {
    e.preventDefault();
    const d = $("#paper-date").value;
    const date = d ? d.split("-").reverse().join("/") : null;
    const see = $("#exam").value.startsWith("SEE");
    const p = await busy($("#paper-run"), "Solving the paper…", () => post("/phase3/papers/generate", {
      exam: $("#exam").value, seed: $("#paper-seed").value === "" ? null : +$("#paper-seed").value, date,
      session: see ? ($("#paper-session").value.trim() || null) : null,
      units: see ? null : pickedUnits(),
    }));
    renderPaper(p);
    toast(`${p.paper_id} generated as a draft.`);
    loadOverview(); loadGovernance();
  });

  function renderPaper(p) {
    const h = p.header, a = p.analytics;
    const blocking = p.checks.filter((c) => c.blocking && !c.passed && c.check !== "Human approval");
    $("#paper-out").innerHTML = `
      <div class="status-line">
        <span class="pill ${p.status === "approved" ? "pill--Production" : ""}">${esc(p.status)}</span>
        <span class="mono">${esc(p.paper_id)}</span>
        <span class="note" style="margin:0">model v${p.provenance.model_version} · seed ${p.provenance.seed} · ${esc(p.provenance.solver)}</span>
      </div>
      <div class="paper-wrap">
        ${(p.format || "cie").startsWith("see") ? seeSheet(p) : `<article class="sheet" aria-label="Generated question paper">
          <div class="sheet__letterhead">
            <img src="/static/rvce_emblem.png" alt="RVCE emblem" width="72" height="70" />
            <div><p class="sheet__inst">${esc(h.institution)}<sup>®</sup></p>
            <p class="sheet__addr">Mysore Road, RV Vidyaniketan Post,<br/>Bengaluru - 560059, Karnataka, India</p></div>
          </div>
          <p class="sheet__dept">${esc(h.department)}</p>
          <table>
            <tr><td><b>Date:</b> ${esc(h.date)}</td><td class="c"><b>${esc(h.test)}</b></td><td><b>Max. Marks:</b> ${h.max_marks}</td></tr>
            <tr><td><b>Semester:</b> ${esc(h.semester)}</td><td class="c"><b>${esc(h.program)}</b></td><td><b>Duration:</b> ${esc(h.duration)}</td></tr>
            <tr><td colspan="2"><b>Course Title:</b> ${esc(h.course_title)}</td><td><b>Course Code:</b> ${esc(h.course_code)}</td></tr>
          </table>
          <table class="sheet__q">
            <thead><tr><th>Sl no</th><th class="c">QUESTIONS – PART B</th><th>M</th><th>BT</th><th>CO</th></tr></thead>
            <tbody>${p.questions.map((q) => `
              <tr class="${q.model_check && !q.model_check.agrees ? "has-flag" : ""}"><td>${q.no}</td><td>${esc(q.question)}</td><td>${q.marks}</td><td>${q.bt}</td><td>${q.co.slice(2)}</td></tr>`).join("")}
            </tbody>
          </table>
          <p class="sheet__foot">Draft generated by QuestionCraft. Not for release until approved by the course coordinator.</p>
        </article>`}
        <aside>
          <dl class="facts">
            <div><dt>Total marks</dt><dd>${a.total_marks}${a.printed_marks && a.printed_marks !== a.total_marks ? `<small class="mono" style="font-size:.7rem"> / ${a.printed_marks} printed</small>` : ""}</dd></div>
            <div><dt>${(p.format || "cie").startsWith("see") ? "Part B BT ≥ 3" : "BT ≥ 3 marks"}</dt><dd>${a.higher_order_marks}</dd></div>
            <div><dt>Closest past match</dt><dd>${fmt(a.max_past_similarity)}</dd></div>
            <div><dt>Model agrees</dt><dd>${a.model_agreement}/${p.questions.length}</dd></div>
            <div><dt>Candidates</dt><dd>${a.candidates_considered}</dd></div>
            <div><dt>Too similar, dropped</dt><dd>${a.rejected_as_too_similar}</dd></div>
          </dl>
          <h3 class="h3" style="margin-top:28px">Marks by Bloom's level</h3>
          <div class="chart" id="bt-chart"></div>
          <h3 class="h3" style="margin-top:28px">Each question vs its closest past question</h3>
          <ul class="qlist">${p.questions.map((q) => `
            <li><details><summary><span class="mono">${q.no}</span><span>${esc(q.topic)}</span><span class="mono">${fmt(q.novelty.max_similarity)}</span></summary>
              <div class="past">Closest: <q>${esc(q.novelty.closest_past_question.slice(0, 180))}</q> (${esc(q.novelty.closest_past_exam)})<br/>
              Model BT ${q.model_check ? `${q.model_check.predicted_bt} (conf. ${fmt(q.model_check.confidence)})` : "–"} against blueprint BT ${q.bt}${q.model_check && !q.model_check.agrees ? " · <strong>reviewer to confirm</strong>" : ""}</div>
            </details></li>`).join("")}
          </ul>
          ${(a.rejected_examples || []).length ? `<h3 class="h3" style="margin-top:28px">Rejected as too close to a past paper</h3>
          <ul class="qlist">${a.rejected_examples.map((r) => `
            <li><details><summary><span class="mono">✕</span><span>${esc(r.question.slice(0, 70))}…</span><span class="mono">${fmt(r.similarity)}</span></summary>
              <div class="past">${esc(r.question)}<br/>Past: <q>${esc(r.closest_past_question.slice(0, 180))}</q> (${esc(r.closest_past_exam)})</div></details></li>`).join("")}
          </ul>` : ""}
          <div class="btn-row">
            <a class="btn" href="/phase3/papers/${encodeURIComponent(p.paper_id)}/pdf" target="_blank" rel="noopener">Open PDF</a>
            ${p.status === "draft" ? `<button class="btn btn--ghost" id="approve" data-perm="paper.review" ${blocking.length ? "disabled data-locked='1' title='Blocking checks failed'" : ""}>Approve</button>
            <button class="btn btn--ghost" id="reject" data-perm="paper.review">Reject</button>` : ""}
            ${p.approval && p.approval.by ? `<p class="note" style="width:100%">${esc(p.status)} by ${esc(p.approval.by)} (${esc(p.approval.role)})</p>` : ""}
          </div>
        </aside>
      </div>`;

    const bt = a.marks_by_bt;
    const labels = ["L1", "L2", "L3", "L4", "L5", "L6"];
    drawMarks($("#bt-chart"), labels, labels.map((l) => bt[l] || 0));

    const review = (decision) => async () => {
      const note = decision === "approve" ? "Checked questions, marks and CO mapping." : "Sent back to the setter.";
      const r = await post(`/phase3/papers/${encodeURIComponent(p.paper_id)}/review`, { decision, note });
      if (r.paper) renderPaper({ ...r.paper, checks: (await api(`/phase3/papers/${encodeURIComponent(p.paper_id)}`)).checks });
      toast(decision === "approve" ? (r.approved ? "Paper approved and logged." : r.reason) : "Paper rejected and logged.");
      loadOverview(); loadGovernance();
    };
    const ap = $("#approve"); if (ap) ap.addEventListener("click", review("approve"));
    const rj = $("#reject"); if (rj) rj.addEventListener("click", review("reject"));
    lastPaper = p;
  }
  let lastPaper = null;

  const mk = (m) => String(m).padStart(2, "0");
  function seeSheet(p) {
    const h = p.header, L = p.layout, cols = h.columns;
    const val = (q, c) => ({ M: mk(q.marks), CO: q.co.slice(2), BT: String(q.bt) }[c]);
    const partA = p.questions.filter((q) => q.part === "A");
    const byMain = {};
    p.questions.filter((q) => q.part === "B").forEach((q) => { (byMain[q.main] = byMain[q.main] || []).push(q); });
    const orAfter = new Set(L.or_pairs.map((x) => x[0]));
    const flag = (q) => (q.model_check && !q.model_check.agrees ? "has-flag" : "");
    const instr = h.instructions.map((t, i) => `<li>${esc(t)}</li>`).join("");
    if (h.style === "2023") {
      return `<article class="sheet sheet--see" aria-label="Generated SEE paper">
        <div class="see-top">
          <div class="sheet__letterhead"><img src="/static/rvce_emblem.png" alt="RVCE emblem" width="54" height="53" />
            <div><p class="sheet__inst" style="font-size:.95rem">${esc(h.institution)}<sup>®</sup></p><p class="sheet__addr">Mysore Road, RV Vidyaniketan Post,<br/>Bengaluru - 560059, Karnataka, India</p></div></div>
          <div class="see-ids"><b>Question Paper ID: ${esc(h.paper_ref)}</b><b>Course Code: ${esc(h.course_code)}</b>
            <div class="usn">USN ${"<i></i>".repeat(10)}</div></div>
        </div>
        <p class="c"><b>RV College of Engineering</b></p>
        <p class="c"><b>(An Autonomous Institution Affiliated to VTU)</b><br/>R V Vidyanikethan Post<br/>Mysuru Road Bengaluru - 560 059</p>
        <p class="c"><b>${esc(h.exam_line)}</b></p>
        <p class="c see-dept">${esc(h.department.toUpperCase())}</p>
        <div class="see-row"><b>Time : ${esc(h.time)}</b><b class="see-course">${esc(h.course_title)}</b><b>Maximum Marks : ${h.max_marks}</b></div>
        <p><b><i>Instructions to the students</i></b></p><ol class="see-ins">${instr}</ol>
        <p class="c"><b>Part A</b></p>
        <table class="sheet__q see-q"><thead><tr><th>Question No</th><th class="c">Question</th>${cols.map((c) => `<th>${c}</th>`).join("")}</tr></thead>
          <tbody>${partA.map((q) => `<tr class="${flag(q)}"><td class="c">${q.no}</td><td>${esc(q.question)}</td>${cols.map((c) => `<td>${val(q, c)}</td>`).join("")}</tr>`).join("")}</tbody></table>
        <p class="c" style="margin-top:18px"><b>Part B</b></p>
        <table class="sheet__q see-q"><thead><tr><th>Question No</th><th class="c">Question</th>${cols.map((c) => `<th>${c}</th>`).join("")}</tr></thead>
          <tbody>${L.part_b.map((m) => (byMain[m.no] || []).map((q, j, arr) => `<tr class="${flag(q)} ${j === arr.length - 1 ? "end" : ""}"><td class="c">${q.no}</td><td>${esc(q.question)}</td>${cols.map((c) => `<td>${val(q, c)}</td>`).join("")}</tr>`).join("") + (orAfter.has(m.no) ? `<tr class="or end"><td></td><td class="c"><b>OR</b></td>${cols.map(() => "<td></td>").join("")}</tr>` : "")).join("")}</tbody></table>
        <p class="sheet__foot">Draft generated by QuestionCraft (reference ${esc(h.paper_ref)}). Not for release until approved by the course coordinator.</p>
      </article>`;
    }
    return `<article class="sheet sheet--see see-2022" aria-label="Generated SEE paper">
      <div class="see-top"><img src="/static/rvce_emblem.png" alt="RVCE emblem" width="60" height="59" />
        <div class="see-ids"><b>${esc(h.course_code)}</b><div class="usn">USN ${"<i></i>".repeat(10)}</div></div></div>
      <p class="c" style="font-size:1.15rem"><b>RV COLLEGE OF ENGINEERING<sup>®</sup></b></p>
      <p class="c"><b>(An Autonomous Institution affiliated to VTU)<br/>${esc(h.exam_line)}<br/>${esc(h.department)}</b></p>
      <p class="c" style="font-size:1.05rem"><b>${esc(h.course_title.toUpperCase())}</b></p>
      <div class="see-row"><b><i>Time: ${esc(h.time)}</i></b><span></span><b><i>Maximum Marks: ${h.max_marks}</i></b></div>
      <p><b><i>Instructions to candidates:</i></b></p><ol class="see-ins">${instr}</ol>
      <div class="see-row"><span></span><b>PART-A</b><span class="mono">${cols.join("&nbsp;&nbsp;")}</span></div>
      <table class="sheet__q see-q see-boxed"><tbody>${partA.map((q, i) => `<tr class="${flag(q)}"><td>${i === 0 ? "1" : ""}</td><td>${q.no}</td><td>${esc(q.question)}</td>${cols.map((c) => `<td>${val(q, c)}</td>`).join("")}</tr>`).join("")}</tbody></table>
      <p class="c" style="margin-top:18px"><b>PART-B</b></p>
      <table class="sheet__q see-q see-boxed"><tbody>${L.part_b.map((m) => (byMain[m.no] || []).map((q, j, arr) => `<tr class="${flag(q)} ${j === arr.length - 1 && !orAfter.has(m.no) ? "end" : ""}"><td>${j === 0 ? m.no : ""}</td><td>${q.no.slice(-1)}</td><td>${esc(q.question)}</td>${cols.map((c) => `<td>${val(q, c)}</td>`).join("")}</tr>`).join("") + (orAfter.has(m.no) ? `<tr class="or end"><td></td><td></td><td class="c"><b>OR</b></td>${cols.map(() => "<td></td>").join("")}</tr>` : "")).join("")}</tbody></table>
      <p class="sheet__foot">Draft generated by QuestionCraft. Not for release until approved by the course coordinator.</p>
    </article>`;
  }

  function drawMarks(host, labels, vals) {
    const W = 360, H = 120, pad = { l: 4, r: 4, t: 16, b: 22 };
    const max = Math.max(20, ...vals);
    const bw = (W - pad.l - pad.r) / labels.length;
    const s = svg(W, H);
    labels.forEach((l, i) => {
      const v = vals[i], x = pad.l + i * bw + bw * 0.18, bh = ((H - pad.t - pad.b) * v) / max;
      s.appendChild(el("rect", { x, y: H - pad.b - bh, width: bw * 0.64, height: bh, fill: "#141210" }));
      s.appendChild(el("text", { x: x + bw * 0.32, y: H - pad.b - bh - 4, "text-anchor": "middle" }, v ? String(v) : ""));
      s.appendChild(el("text", { x: x + bw * 0.32, y: H - 6, "text-anchor": "middle" }, l));
    });
    s.appendChild(el("line", { x1: pad.l, x2: W - pad.r, y1: H - pad.b, y2: H - pad.b, stroke: "#141210" }));
    host.replaceChildren(s);
  }

  async function loadLatestPaper() {
    const list = await api("/phase3/papers");
    if (list.length) renderPaper(await api(`/phase3/papers/${encodeURIComponent(list[0].paper_id)}`));
  }

  /* ── Governance ────────────────────────────────────── */
  async function loadGovernance() {
    const g = await api("/phase3/governance");
    const paperChecks = lastPaper ? (await api(`/phase3/papers/${encodeURIComponent(lastPaper.paper_id)}`)).checks : null;
    const v = g.audit.verify;
    $("#gov-out").innerHTML = `
      <div class="risk">
        <div><div class="risk__label">Risk tier</div><div class="risk__level">${esc(g.risk_tier.level)}</div></div>
        <p>${esc(g.risk_tier.reason)}</p>
      </div>

      <h3 class="h3">Policies and why each one exists</h3>
      <ol class="policies">${g.policies.map((p) => `<li><b>${p.id}</b>${esc(p.name)}<span>${esc(p.why)}</span></li>`).join("")}</ol>

      <div class="gov-block grid-2">
        <div>
          <h3 class="h3">Who decides · RACI</h3>
          <table class="data">
            <thead><tr><th>Activity</th><th>Responsible</th><th>Accountable</th><th>Consulted</th></tr></thead>
            <tbody>${g.raci.map((r) => `<tr><td>${esc(r.activity)}</td><td>${esc(r.R)}</td><td><strong>${esc(r.A)}</strong></td><td>${esc(r.C)}</td></tr>`).join("")}</tbody>
          </table>
        </div>
        <div>
          <h3 class="h3">Phase 3 production model · v${g.model.production ?? "–"}</h3>
          ${g.model.checks.map((c) => `<div class="gate">${mark(c.passed ? "ok" : "fail", c.passed ? "Pass" : "Fail")}<div>${esc(c.check)}<small>${esc(c.evidence)}</small></div></div>`).join("")}
          ${paperChecks ? `<h3 class="h3" style="margin-top:32px">Latest paper · ${esc(lastPaper.paper_id)}</h3>
          ${paperChecks.map((c) => `<div class="gate">${mark(c.passed ? "ok" : c.blocking ? "fail" : "warn", c.passed ? "Pass" : c.blocking ? "Fail" : "Review")}<div>${esc(c.check)}<small>${esc(c.evidence)}</small></div></div>`).join("")}` : ""}
        </div>
      </div>

      ${(g.phase2_models || []).length ? `<div class="gov-block">
        <h3 class="h3">Phase 2 models in the same registry</h3>
        <div class="grid-2" style="grid-template-columns:repeat(3,minmax(0,1fr))">${g.phase2_models.map((m) => `<div>
          <p class="mono" style="margin:0 0 8px">${esc(m.model)}</p>
          ${m.checks.map((c) => `<div class="gate">${mark(c.passed ? "ok" : "fail", c.passed ? "Pass" : "Fail")}<div>${esc(c.check)}<small>${esc(c.evidence)}</small></div></div>`).join("")}
        </div>`).join("")}</div>
      </div>` : ""}

      <div class="gov-block">
        <div class="chain"><span class="chain__state">${v.valid ? "Audit chain intact." : `Chain broken at entry ${v.broken_at}.`}</span><span class="hash">${v.entries} entries · head ${esc(v.head || "–")} · ${v.anchor && v.anchor.seq ? `anchored in MLflow at #${v.anchor.seq} (${esc(v.anchor.head)})` : "not anchored yet"}</span></div>
        ${v.reason ? `<p class="p2-note">${esc(v.reason)}</p>` : ""}
        <table class="data">
          <thead><tr><th>#</th><th>When</th><th>Event</th><th>Who</th><th>Details</th><th>Hash</th></tr></thead>
          <tbody>${g.audit.recent.map((e) => `<tr>
            <td class="mono">${e.seq}</td><td class="mono">${when(e.ts)}</td><td>${esc(e.event)}</td><td>${esc(e.actor)}<br/><span class="mono" style="color:var(--ink-mute)">${esc(e.role)}</span></td>
            <td class="note" style="margin:0">${esc(summarise(e))}</td><td class="hash">${esc(e.hash.slice(0, 10))}</td></tr>`).join("")}
          </tbody>
        </table>
      </div>`;
  }

  function summarise(e) {
    const d = e.details || {};
    switch (e.event) {
      case "model.registered": return `v${d.version} from ${d.recipe}, F1 ${d.golden_f1_macro}`;
      case "model.promoted": return `v${d.version} to Production${d.replaced ? `, v${d.replaced} archived` : ""}`;
      case "model.promotion_refused": return `v${d.version} refused: ${(d.failed || []).join(", ")}`;
      case "model.rolled_back": return `v${d.from} → v${d.to}`;
      case "drift.alarm": case "drift.warning": return `${d.mode}: share ${pct(d.drift_share)}, AUC ${fmt(d.domain_auc)} → ${d.recommended_action}`;
      case "paper.generated": return `${d.paper_id}, closest past ${fmt(d.max_past_similarity)}`;
      default: return d.paper_id || JSON.stringify(d).slice(0, 90);
    }
  }

  /* ── Phase 2 ──────────────────────────────────────── */
  const P2_COLS = [
    ["test_accuracy", "Acc."], ["test_f1_macro", "F1"], ["test_f1_micro", "F1 µ"],
    ["cv_f1_macro_std", "CV std"], ["rvce_accuracy", "RVCE acc."], ["rvce_f1_micro", "RVCE F1 µ"],
  ];

  async function loadPhase2() {
    let d;
    try { d = await api("/phase3/phase2"); } catch (e) { $("#p2-out").innerHTML = `<p class="empty">${esc(e.message)}</p>`; return; }
    const versions = d.models.reduce((n, m) => n + m.versions.length, 0);
    const artOk = d.artifacts.filter((a) => a.ok).length;
    const preds = Object.values(d.traffic.predictions).reduce((a, b) => a + b, 0);
    const html = [];
    html.push(`
      <dl class="p2-summary">
        <div><dt>Registered models</dt><dd>${d.registered} / 3 · ${versions} versions</dd></div>
        <div><dt>Deployment</dt><dd>${esc(d.deployment.strategy)}</dd></div>
        <div><dt>ML artifacts present</dt><dd>${artOk} / ${d.artifacts.length}</dd></div>
        <div><dt>Predictions served</dt><dd>${preds}</dd></div>
      </dl>`);
    if (!d.registered) {
      html.push(`<p class="p2-note">The Phase 2 registry in <span class="mono">${esc(d.tracking_uri)}</span> has no difficulty, Bloom's or CT versions yet. Restore it with <span class="mono">python scripts/import_phase2_registry.py</span> (exact registry from the phase2-deployment branch); this section fills in automatically.</p>`);
    }
    d.models.forEach((m) => {
      const cols = P2_COLS.filter(([k]) => m.versions.some((v) => k in v.metrics));
      html.push(`
        <article class="p2-model">
          <div class="p2-model__head">
            <h3 class="p2-model__name">${esc(m.label)}</h3>
            <span class="p2-model__meta">${esc(m.registry_name)}</span>
            ${mark(m.loaded ? "ok" : "idle", m.loaded ? "Loaded" : "Not loaded")}
            <span class="p2-model__meta">serving ${esc(m.serving || "–")}${m.canary ? ` · canary ${esc(m.canary)}` : ""}</span>
          </div>
          <div class="p2-grid">
            <div>${m.versions.length ? `
              <div class="table-scroll"><table class="data">
                <thead><tr><th>Ver.</th><th>Stage</th><th>Phase · run</th><th>Model</th>${cols.map(([, l]) => `<th class="num">${l}</th>`).join("")}<th>Data</th></tr></thead>
                <tbody>${m.versions.map((v) => `<tr>
                  <td class="mono">v${v.version}</td>
                  <td><span class="pill ${v.stage === "Production" ? "pill--Production" : v.stage === "Archived" ? "pill--Archived" : ""}">${esc(v.stage)}</span></td>
                  <td>${esc(v.phase || "")}<span class="aliases">${esc(v.run_name || "–")} · ${(v.aliases || []).map((a) => `@${esc(a)}`).join(" ")}</span></td>
                  <td class="mono">${esc(v.model_type || "–")}</td>
                  ${cols.map(([k]) => `<td class="num">${k in v.metrics ? fmt(v.metrics[k], 3) : "–"}</td>`).join("")}
                  <td class="mono">${esc(v.data_hash || "–")}</td></tr>`).join("")}
                </tbody>
              </table></div>` : `<p class="empty">No registered versions.</p>`}
            </div>
            <div class="p2-gates">
              <h3 class="h3">Six quality gates · Staging candidate</h3>
              ${!m.gates ? `<p class="note">No Staging candidate to evaluate.</p>`
                : m.gates.error ? `<p class="note">${esc(m.gates.error)}</p>`
                : `<p class="note">v${esc(m.gates.candidate)} against Production v${esc(m.gates.production ?? "–")}: <strong>${m.gates.passed ? "promotion allowed" : "promotion blocked"}</strong></p>
                   <div class="gate-list">${m.gates.checks.map((c) => `<div class="gate">${mark(c.passed ? "ok" : "fail", c.passed ? "Pass" : "Fail")}<div>${esc(c.gate.replaceAll("_", " "))}<small>${esc(c.rule)}</small></div></div>`).join("")}</div>`}
            </div>
          </div>
        </article>`);
    });

    html.push(proofBlock(d.proof || {}));
    html.push(alignBlock(d));

    const ratio = d.deployment.canary_ratio;
    html.push(`
      <form class="deploy" id="canary-form">
        <div><div class="h3" style="margin-bottom:8px">Deployment strategy</div><div class="deploy__state">${esc(d.deployment.strategy)}</div>
          ${ratio > 0 && !d.deployment.canary_available ? `<p class="note" style="max-width:34ch">No Staging model files are loaded, so every request still goes to Production.</p>` : ""}</div>
        <label class="field" style="flex:1 1 280px">
          <span>Canary share to Staging <output id="canary-out">${pct(ratio)}</output></span>
          <input type="range" id="canary" min="0" max="1" step="0.05" value="${ratio}" />
        </label>
        <button class="btn" type="submit">Apply canary</button>
        <button class="btn btn--ghost" type="button" id="reload-models">Reload from registry</button>
      </form>
      <div class="split">
        <div>
          <h3 class="h3">The 11 ML artifacts</h3>
          <ol class="artifacts">${d.artifacts.map((a) => `<li><b>${String(a.number).padStart(2, "0")}</b><span>${esc(a.name)}</span><div>${mark(a.ok ? "ok" : "fail", a.ok ? "Present" : "Missing")}<small>${esc(a.detail || a.location || "")}</small></div></li>`).join("")}</ol>
        </div>
        <div>
          <h3 class="h3">Traffic exported to Prometheus</h3>
          ${traffic(d.traffic)}
          <h3 class="h3" style="margin-top:32px">MLflow experiments · Phase 1-3</h3>
          ${d.experiments.length ? `<table class="data"><tbody>${d.experiments.map((e) => `<tr><td>${esc(e.name)}</td><td class="mono">${esc(e.phase || "")}</td><td class="num">${e.runs} runs</td></tr>`).join("")}</tbody></table>` : `<p class="note">No Phase 1/2 experiments in this MLflow store yet.</p>`}
          <h3 class="h3" style="margin-top:32px">Honest evaluation · Phase 2 report (de-duplicated data)</h3>
          <table class="data"><thead><tr><th>Model</th><th>In-domain</th><th>RVCE held-out</th><th>Baseline</th></tr></thead>
            <tbody>${d.reported.map((r) => `<tr><td>${esc(r.model)}</td><td>${esc(r.in_domain)}</td><td>${esc(r.rvce)}</td><td class="num">${esc(r.baseline)}</td></tr>`).join("")}</tbody></table>
        </div>
      </div>`);
    $("#p2-out").innerHTML = html.join("");

    $("#canary").addEventListener("input", (e) => { $("#canary-out").textContent = pct(+e.target.value); });
    $("#canary-form").addEventListener("submit", async (e) => {
      e.preventDefault();
      const r = await post(`/deploy/canary?ratio=${encodeURIComponent($("#canary").value)}`);
      toast(r.message);
      loadPhase2();
    });
    $("#reload-models").addEventListener("click", async () => {
      await busy($("#reload-models"), "Reloading…", () => post("/models/reload"));
      toast("Phase 2 models reloaded from the registry.");
      loadPhase2();
    });
  }


  function proofBlock(p) {
    if (!Object.keys(p).length) return "";
    const rows = [];
    if (p.cicd) {
      const t = p.cicd.tests;
      rows.push(["CI/CD", t.tests_failed === 0, `${t.tests_passed}/${t.total_tests_collected} tests passed (${esc(t.test_runner)}) · ruff ${esc(p.cicd.lint.ruff_linter)} · black ${esc(p.cicd.lint.black_formatter)}`]);
    }
    if (p.data_validation) {
      const r = p.data_validation.remediation;
      rows.push(["Data validation", true, `${esc(p.data_validation.dataset)}: raw ${p.data_validation.raw} checks, cleaned ${p.data_validation.cleaned} · ${r.rows_before} → ${r.rows_after} rows`]);
    }
    if (p.quality_gates) {
      Object.entries(p.quality_gates.decisions).forEach(([k, g]) =>
        rows.push([`Gates · ${k}`, g.passed === g.total, `v${g.candidate} vs Production v${g.production}: ${g.passed}/${g.total} gates · ${esc(g.decision)}`]));
    }
    if (p.inference_audit) {
      const e = Object.entries(p.inference_audit);
      rows.push(["FastAPI audit", e.every(([, c]) => c === 200), e.map(([k, c]) => `${esc(k)} ${c}`).join(" · ")]);
    }
    if (p.artifacts_manifest) {
      const a = p.artifacts_manifest;
      rows.push(["11 artifacts", a.all_verified, `${a.artifacts_verified}/${a.total_artifacts_required} verified · ${esc(a.compliance_status)}`]);
    }
    return `
      <div class="gov-block" style="margin-top:48px">
        <h3 class="h3">Phase 2 proof reports · reports/phase2/ (from phase2-deployment${p.registry_export ? `, exported ${esc(p.registry_export.generated_at.slice(0, 10))}` : ""})</h3>
        ${rows.map(([n, ok, ev]) => `<div class="gate">${mark(ok ? "ok" : "fail", ok ? "Pass" : "Fail")}<div>${esc(n)}<small>${ev}</small></div></div>`).join("")}
      </div>`;
  }

  function alignBlock(d) {
    const p3 = (d.phase3 || {});
    const rows = [
      ["Model registry", "3 models · v1 Production, v2 Staging, aliases phase1/phase2", `adds ${esc(p3.model || "questioncraft_cie_bloom_classifier")} (v1-v${p3.versions || "?"}) in the same mlflow.db`],
      ["Bloom's level", "General Bloom's classifier on benchmark data", "CIE Bloom's verifier trained on BT printed on RVCE papers; checks every generated question"],
      ["Quality gates", "6 gates: accuracy, F1, no regression, CV stability, data hash, sample size", "Same idea on a fixed golden set; refuses v4 trained on unreviewed labels"],
      ["Deployment", "Blue-green and canary via /deploy/canary and /models/reload", "Gated promotion, rollback to the last served version, model-card per version"],
      ["Observability", "Requests, latency, predictions, models loaded in Prometheus and Grafana", "Drift share, domain AUC, drift alarm, window accuracy as new gauges and panels"],
      ["Data checks", "8 rule-based validation checks before training", "KS, PSI, χ² and classifier two-sample tests on live traffic"],
      ["Evidence", "11 ML artifacts, CI/CD report, FastAPI audit", "Hash-chained audit trail, governance checks, approved CIE paper"],
    ];
    return `
      <div class="gov-block">
        <h3 class="h3">How Phase 3 builds on Phase 2</h3>
        <table class="data"><thead><tr><th>Area</th><th>Phase 2</th><th>Phase 3</th></tr></thead>
          <tbody>${rows.map(([a, b, c]) => `<tr><td><strong>${a}</strong></td><td>${b}</td><td>${c}</td></tr>`).join("")}</tbody></table>
      </div>`;
  }

  function traffic(t) {
    const preds = Object.entries(t.predictions);
    const reqs = Object.entries(t.requests).filter(([k]) => !k.startsWith("/static")).sort((a, b) => b[1] - a[1]).slice(0, 6);
    const rows = (list) => {
      const max = Math.max(1, ...list.map(([, v]) => v));
      return list.map(([k, v]) => `<div class="tbar"><span class="mono">${esc(k)}</span><div class="bar"><span style="width:${(v / max) * 100}%"></span></div><span class="num">${v}</span></div>`).join("");
    };
    return `${preds.length ? rows(preds) : `<p class="note">No Phase 2 predictions yet. Send one with POST /predict.</p>`}
      <div style="margin-top:16px">${rows(reqs)}</div>`;
  }

  /* ── Sign-in ───────────────────────────────────────── */
  let me = { signed_in: false, permissions: [] };
  let roleNeeds = {};
  async function loadMe() {
    [me, roleNeeds] = await Promise.all([api("/phase3/auth/me"), api("/phase3/auth/roles")]);
    const box = $("#user-box");
    box.innerHTML = me.signed_in
      ? `<span class="who">${esc(me.name || me.username)}<small>${esc(me.role_label)}</small></span><button type="button" id="signout">Sign out</button>`
      : `<button type="button" id="signin-open">Sign in</button>`;
    const so = $("#signout");
    if (so) so.addEventListener("click", async () => { await post("/phase3/auth/logout"); toast("Signed out."); await loadMe(); loadGovernance(); });
    const si = $("#signin-open");
    if (si) si.addEventListener("click", () => openSignin());
    applyPerms();
  }
  function applyPerms() {
    document.querySelectorAll("[data-perm]").forEach((b) => {
      const ok = me.permissions.includes(b.dataset.perm);
      if (b.dataset.locked === "1") return;
      b.disabled = !ok;
      b.title = ok ? "" : me.signed_in
        ? `Needs ${(roleNeeds[b.dataset.perm] || []).join(" or ")}. You are signed in as ${me.role_label}.`
        : `Sign in as ${(roleNeeds[b.dataset.perm] || []).join(" or ")} to do this.`;
    });
  }
  function openSignin(reason) {
    const d = $("#signin");
    $("#signin-error").textContent = reason && reason !== "Sign in to do this." ? reason : "";
    if (!d.open) d.showModal();
    $("#signin-user").focus();
  }
  $("#signin-cancel").addEventListener("click", () => $("#signin").close());
  $("#signin-form").addEventListener("submit", async (e) => {
    e.preventDefault();
    const btn = $("#signin-go");
    btn.disabled = true;
    try {
      const r = await post("/phase3/auth/login", { username: $("#signin-user").value.trim(), password: $("#signin-pass").value });
      $("#signin").close();
      $("#signin-pass").value = "";
      toast(`Signed in as ${r.name || r.username} · ${r.role_label}.`);
      await loadMe();
      loadGovernance();
    } catch (err) {
      $("#signin-error").textContent = err.message;
    } finally {
      btn.disabled = false;
    }
  });
  new MutationObserver(() => applyPerms()).observe(document.querySelector("main"), { childList: true, subtree: true });

  /* ── Boot ──────────────────────────────────────────── */
  async function refreshAll() {
    const o = await loadOverview().catch((e) => { toast(e.message); return null; });
    if (!o || !o.production) return;
    await Promise.allSettled([loadVersions(), loadDriftHistory(), loadLatestPaper(), loadPhase2()]);
    const latest = await api("/phase3/drift/latest").catch(() => null);
    if (latest && latest.features) renderDrift(latest);
    loadGovernance();
  }

  loadServices();
  setInterval(loadServices, 10000);
  loadMe();
  loadModes();
  loadRecipes();
  loadExams();
  refreshAll();
})();
