/* QuestionCraft · Phase 3 dashboard. Vanilla JS, no build step. */
(() => {
  "use strict";

  const $ = (s, el = document) => el.querySelector(s);
  const esc = (s) => String(s ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
  const fmt = (x, d = 2) => (x === null || x === undefined || Number.isNaN(+x) ? "–" : (+x).toFixed(d));
  // Small ratios get three decimals so a real change never prints as 0.00 → 0.00.
  const num = (x) => (x === null || x === undefined ? "–" : Math.abs(+x) < 1 ? (+x).toFixed(3) : (+x).toFixed(2));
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
  function renderPhases(phases) {
    if (!phases.length) return;
    let n = 0;
    $("#phases").innerHTML = phases.map((ph) => `
      <section class="phase">
        <header class="phase__head"><span class="phase__tag">${esc(ph.phase)}</span><h3>${esc(ph.title)}</h3></header>
        <ol class="phase__steps">${ph.steps.map((s) => {
          n += 1;
          const inner = `
            <span class="step__no">${String(n).padStart(2, "0")}</span>
            <span class="step__body">
              <span class="step__name">${esc(s.name)}</span>
              <span class="step__tool">${esc(s.tool)}</span>
              <span class="step__what">${esc(s.what)}</span>
              <span class="flag ${s.live ? "flag--on" : ""} step__metric">${esc(s.metric)}</span>
            </span>`;
          return `<li class="step">${s.href ? `<a href="${s.href}">${inner}</a>` : `<div>${inner}</div>`}</li>`;
        }).join("")}</ol>
      </section>`).join("");
  }

  async function loadOverview() {
    const o = await api("/phase3/overview");
    const p = o.production;
    $("#led-prod").textContent = p ? `v${p.version} · ${p.tags.recipe}` : "Bootstrapping…";
    $("#led-drift").textContent = o.latest_drift ? `${o.latest_drift.status} · ${o.latest_drift.mode}` : "Not run";
    $("#led-paper").textContent = o.latest_paper ? `${o.latest_paper.exam} · ${o.latest_paper.status}` : "None yet";
    $("#led-audit").textContent = o.audit.valid ? `Intact · ${o.audit.entries}` : `Broken at #${o.audit.broken_at}`;
    renderPhases(o.phases || []);

    const boot = $("#boot");
    if (o.bootstrap.state === "running" || (!p && o.bootstrap.state !== "error")) {
      boot.hidden = false;
      boot.textContent = "Registering v1 in MLflow. The first start takes about a minute.";
      setTimeout(refreshAll, 5000);
    } else if (o.bootstrap.state === "error") {
      boot.hidden = false;
      boot.textContent = `Bootstrap failed: ${o.bootstrap.error}`;
    } else boot.hidden = true;

    if ($("#stages")) $("#stages").innerHTML = o.stages.map((s, i) => `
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
  let modeOrder = [];
  let modesReady = Promise.resolve();
  const modeName = {};

  async function loadModes() {
    const modes = (await api("/phase3/drift/modes")).filter((m) => m.mode !== "live");
    modeOrder = modes.map((m) => m.mode);
    modes.forEach((m) => { modeName[m.mode] = m.mode === "none" ? "No drift" : m.label.split(":")[0]; });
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
    toast(`Drift check: ${RESULT[r.status] || r.status}. Logged to MLflow, TensorBoard and the audit trail.`);
    loadDriftHistory(); loadOverview(); loadGovernance();
  });

  function renderDrift(r) {
    if (!r || !r.features) return;
    const word = { drift: "Drift detected.", warning: "Something moved.", stable: "Stable." }[r.status];
    const perf = r.performance;
    const sig = [
      ["Drift alarm", pct(r.drift_share), "of features drifted, alarm at 20%", r.signals.feature_drift],
      ["Domain score", fmt(r.domain_auc), "0.5 = same data, alarm at 0.75", r.signals.domain_classifier],
      ["Accuracy", perf ? pct(perf.window_accuracy) : "n/a", perf ? `was ${pct(perf.baseline_accuracy)}, alarm at −10 pts` : "unlabelled window", r.signals.performance],
    ];

    $("#drift-result").innerHTML = `
      <div class="verdict">
        <div>
          <p class="verdict__word">${word}</p>
          <p class="verdict__meta">${esc(r.mode_label)} · ${pct(r.severity)} of ${r.window_rows} questions · model v${r.model_version}</p>
        </div>
        <div class="action">
          <div class="action__label">Recommended action · ${esc(actionLabel(r.recommendation.action))}</div>
          <p>${esc(r.recommendation.text)}</p>
          ${r.recommendation.action === "retrain" ? `<div class="btn-row"><a class="btn btn--sm" href="#versions" data-goto-recipe="drift-retrain">Go to retraining</a></div>` : ""}
        </div>
      </div>
      <div class="signals">${sig.map(([n, v, rule, on]) => `
        <div class="signal ${on ? "is-on" : ""}"><div class="signal__name">${n}${on ? " · on" : ""}</div><div class="signal__val">${v}</div><div class="signal__rule">${rule}</div></div>`).join("")}
      </div>
      <h3 class="h3">Feature by feature</h3>
      <table class="data data--clean data--narrow">
        <colgroup><col /><col style="width:22%" /><col style="width:22%" /><col style="width:20%" /></colgroup>
        <thead><tr><th>Feature</th><th class="num">Before</th><th class="num">Now</th><th class="ctr">Drifted</th></tr></thead>
        <tbody>${r.features.map((f) => `
          <tr class="${f.drifted ? "is-flag" : ""}"><td>${esc(f.feature.replaceAll("_", " "))}</td><td class="num">${num(f.ref_mean)}</td><td class="num">${num(f.cur_mean)}</td>
          <td class="ctr">${f.drifted ? `<span class="flag flag--on">Yes</span>` : `<span class="flag">No</span>`}</td></tr>`).join("")}
        </tbody>
      </table>`;

    const go = $("#drift-result [data-goto-recipe]");
    if (go) go.addEventListener("click", () => { $("#recipe").value = go.dataset.gotoRecipe; describeRecipe(); });
  }

  const ACTIONS = { none: "Keep serving", retrain: "Retrain", fix_pipeline: "Fix pipeline", block_input: "Block input", review_mix: "Review mix", investigate: "Investigate", watch: "Watch" };
  const actionLabel = (a) => ACTIONS[a] || String(a || "").replace("_", " ");
  const RESULT = { stable: "Stable", drift: "Drift", warning: "Watch" };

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

  async function loadDriftHistory() {
    await modesReady.catch(() => {});
    const h = await api("/phase3/drift/history?limit=500");
    const host = $("#drift-summary");
    const latest = {};
    h.forEach((r) => { if (r.mode !== "live") latest[r.mode] = r; });
    const rows = modeOrder.filter((m) => latest[m]).map((m) => latest[m]);
    if (!rows.length) { host.innerHTML = `<p class="empty">Run a scenario above and its result appears here.</p>`; return; }
    host.innerHTML = `
      <table class="data data--clean">
        <thead><tr><th>Scenario</th><th>Result</th><th class="num">Features drifted</th><th class="num">Domain score</th><th class="num">Accuracy</th><th>Action</th></tr></thead>
        <tbody>${rows.map((r) => `<tr>
          <td>${esc(modeName[r.mode] || r.mode)}</td>
          <td><span class="flag ${r.status === "stable" ? "" : "flag--on"}">${RESULT[r.status] || r.status}</span></td>
          <td class="num">${pct(r.drift_share)}</td>
          <td class="num">${fmt(r.domain_auc)}</td>
          <td class="num">${r.window_accuracy == null ? "–" : pct(r.window_accuracy)}</td>
          <td>${esc(actionLabel(r.action))}</td></tr>`).join("")}
        </tbody>
      </table>`;
  }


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

  /* ── Release evidence: canary and post-release check ── */
  const pp = (x) => (x == null ? "–" : `${(x * 100).toFixed(1)}%`);
  const signed = (x, digits = 1) => `${x > 0 ? "+" : x < 0 ? "−" : "±"}${Math.abs(x * 100).toFixed(digits)} pts`;

  function renderCanary(st) {
    const sel = $("#canary-version");
    const staging = (window.__versions || []).filter((v) => v.stage === "Staging");
    sel.innerHTML = staging.length ? staging.map((v) => `<option value="${v.version}">v${v.version} · ${esc(v.tags.recipe || "")}</option>`).join("") : `<option value="">No Staging version</option>`;
    if (st.active) sel.value = String(st.version);
    const ev = st.last_evaluation;
    $("#canary-out-panel").innerHTML = `
      <p class="release__state">${st.active ? `<span class="flag flag--on">Canary running</span> v${st.version} gets ${pct(st.ratio)} of traffic; Production v${st.production} gets the rest.` : `<span class="flag">No canary running</span>`}
      ${st.live_requests && Object.keys(st.live_requests).length ? `<br/><small class="mono">Live requests served: ${Object.entries(st.live_requests).map(([k, n]) => `${k} ${n}`).join(" · ")}</small>` : ""}</p>
      ${st.active ? `<button class="btn btn--sm btn--ghost" type="button" id="canary-eval">Send test traffic</button>` : ""}
      ${ev ? `${st.active ? "" : `<p class="h3" style="margin:var(--s4) 0 0">Last canary result · v${ev.canary_version}</p>`}
        <table class="data data--clean release__table">
          <thead><tr><th></th><th class="num">Served</th><th class="num">Acc. on its share</th><th class="num">Acc. on all ${ev.traffic.n}</th><th class="num">F1 on all</th></tr></thead>
          <tbody>
            <tr><td>Production v${ev.production_version}</td><td class="num">${ev.split.production.n}</td><td class="num">${pp(ev.split.production.accuracy)}</td><td class="num">${pp(ev.shadow.production.accuracy)}</td><td class="num">${fmt(ev.shadow.production.f1_macro, 3)}</td></tr>
            <tr><td>Canary v${ev.canary_version}</td><td class="num">${ev.split.canary.n}</td><td class="num">${pp(ev.split.canary.accuracy)}</td><td class="num">${pp(ev.shadow.canary.accuracy)}</td><td class="num">${fmt(ev.shadow.canary.f1_macro, 3)}</td></tr>
          </tbody>
        </table>
        <p class="release__verdict ${ev.verdict === "stop" ? "is-bad" : ""}"><b>${ev.verdict === "stop" ? "Stop the canary." : "Safe to promote."}</b>
          Canary vs Production on the same ${ev.traffic.n} requests (${esc(ev.traffic.mode)} style): accuracy ${signed(ev.accuracy_delta)}, F1 ${signed(ev.f1_delta)}.
          ${ev.verdict === "stop" ? "It is worse on new traffic, so it should not get more users." : ""}</p>` : ""}`;
    const evb = $("#canary-eval");
    if (evb) evb.addEventListener("click", async () => {
      const r = await busy(evb, "Sending…", () => post("/phase3/canary/evaluate"));
      toast(`Canary v${r.canary_version}: ${r.verdict === "stop" ? "stop" : "safe to promote"}.`);
      loadCanary(); loadGovernance();
    });
  }
  async function loadCanary() { renderCanary(await api("/phase3/canary")); }

  $("#canary-ratio").addEventListener("input", (e) => { $("#canary-out").textContent = pct(+e.target.value); });
  $("#canary-form").addEventListener("submit", async (e) => {
    e.preventDefault();
    const version = +$("#canary-version").value;
    if (!version) return toast("Train a version first: only a Staging version can be a canary.");
    await busy($("#canary-start"), "Starting…", () => post("/phase3/canary/start", { version, ratio: +$("#canary-ratio").value }));
    toast(`Canary started on v${version}.`);
    loadCanary(); loadGovernance();
  });
  $("#canary-stop").addEventListener("click", async () => {
    await busy($("#canary-stop"), "Stopping…", () => post("/phase3/canary/stop"));
    loadCanary(); loadGovernance();
  });
  $("#release-check").addEventListener("click", async () => {
    const r = await busy($("#release-check"), "Scoring…", () => post("/phase3/versions/release-check"));
    const bad = r.verdict === "rollback";
    $("#release-out").innerHTML = `
      <table class="data data--clean release__table">
        <thead><tr><th></th><th class="num">Accuracy</th><th class="num">F1-macro</th></tr></thead>
        <tbody>
          <tr><td>Now in Production · v${r.production}</td><td class="num">${pp(r.new.accuracy)}</td><td class="num">${fmt(r.new.f1_macro, 3)}</td></tr>
          <tr><td>Replaced · v${r.previous}</td><td class="num">${pp(r.old.accuracy)}</td><td class="num">${fmt(r.old.f1_macro, 3)}</td></tr>
        </tbody>
      </table>
      <p class="release__verdict ${bad ? "is-bad" : ""}"><b>${bad ? "Rollback recommended." : `Keep v${r.production}.`}</b>
        On ${r.traffic.n} new ${esc(r.traffic.mode)}-style questions, v${r.production} answers ${r.changed_predictions} differently from v${r.previous}: ${r.flips.now_wrong} were right and are now wrong, ${r.flips.now_right} were wrong and are now right, ${r.flips.still_wrong} are wrong either way.
        Accuracy ${signed(-r.accuracy_drop)}, F1 ${signed(-r.f1_drop)} (limits: −${(r.limits.max_accuracy_drop * 100).toFixed(0)} pts accuracy, −${(r.limits.max_f1_drop * 100).toFixed(0)} pts F1).</p>
      ${bad ? `<p class="note">Use <b>Roll back Production</b> above to restore v${r.previous}. The check is in the audit trail.</p>` : ""}`;
    toast(bad ? `Rollback recommended: v${r.production} is worse than v${r.previous} on new traffic.` : `v${r.production} holds up on new traffic.`);
    loadGovernance();
  });

  async function loadVersions() {
    const vs = await api("/phase3/versions");
    window.__versions = vs;
    loadCanary();
    const host = $("#lineage");
    if (!vs.length) { host.innerHTML = `<li class="empty">No versions yet.</li>`; return; }
    host.innerHTML = vs.map((v) => `
      <li class="ver ${v.stage === "Production" ? "is-prod" : ""}">
        <div class="ver__no">v${v.version}</div>
        <div>
          <div class="ver__head"><span class="pill pill--${v.stage}">${v.stage}</span><span class="ver__recipe">${esc(v.tags.recipe || "")}</span>${v.aliases.map((a) => `<span class="mono">@${esc(a)}</span>`).join("")}</div>
          <p class="ver__reason">${esc(v.tags.reason || "")}</p>
          <div class="ver__meta" title="${v.metrics.train_rows || "?"} training rows · data ${esc((v.tags.data_hash || "").slice(0, 8))} · parent ${esc(v.tags.parent_version || "none")}">
            <span>F1 ${fmt(v.metrics.golden_f1_macro, 3)}</span>
            <span>accuracy ${fmt(v.metrics.golden_accuracy, 3)}</span>
            <span>${when(v.created)}</span>
          </div>
          <div class="ver__actions">
            <button class="linkbtn" data-gates="${v.version}">Gates</button>
            <button class="linkbtn" data-card="${v.version}">Model card</button>
            ${v.stage === "Staging" ? `<button class="btn btn--sm" data-promote="${v.version}" data-perm="model.promote">Promote</button>` : ""}
          </div>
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
          <details class="more"><summary>Evidence: closest past question for each item${(a.rejected_examples || []).length ? ` · ${a.rejected_examples.length} rejected drafts` : ""}</summary>
          <ul class="qlist">${p.questions.map((q) => `
            <li><details><summary><span class="mono">${q.no}</span><span>${esc(q.topic)}</span><span class="mono">${fmt(q.novelty.max_similarity)}</span></summary>
              <div class="past">Closest: <q>${esc(q.novelty.closest_past_question.slice(0, 180))}</q> (${esc(q.novelty.closest_past_exam)})<br/>
              Model BT ${q.model_check ? `${q.model_check.predicted_bt} (conf. ${fmt(q.model_check.confidence)})` : "–"} against blueprint BT ${q.bt}${q.model_check && !q.model_check.agrees ? " · <strong>reviewer to confirm</strong>" : ""}</div>
            </details></li>`).join("")}
          </ul>
          ${(a.rejected_examples || []).length ? `<h3 class="h3" style="margin-top:20px">Rejected as too close to a past paper</h3>
          <ul class="qlist">${a.rejected_examples.map((r) => `
            <li><details><summary><span class="mono">✕</span><span>${esc(r.question.slice(0, 70))}…</span><span class="mono">${fmt(r.similarity)}</span></summary>
              <div class="past">${esc(r.question)}<br/>Past: <q>${esc(r.closest_past_question.slice(0, 180))}</q> (${esc(r.closest_past_exam)})</div></details></li>`).join("")}
          </ul>` : ""}
          </details>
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
    const srcLink = (s) => s.url ? `<a href="${esc(s.url)}" target="_blank" rel="noopener">${esc(s.doc)}</a>` : esc(s.doc);
    const fair = g.fairness || { groups: [] };
    $("#gov-out").innerHTML = `
      <div class="risk">
        <div><div class="risk__label">Risk tier</div><div class="risk__level">${esc(g.risk_tier.level)}</div></div>
        <div>
          <p>${esc(g.risk_tier.reason)}</p>
          ${g.risk_tier.source ? `<p class="risk__src">Source: ${srcLink(g.risk_tier.source)}, ${esc(g.risk_tier.source.clause)}</p>` : ""}
        </div>
      </div>

      <h3 class="h3">Policies and where each comes from</h3>
      <table class="data data--clean policy-table">
        <colgroup><col style="width:72px" /><col /><col style="width:42%" /></colgroup>
        <thead><tr><th>ID</th><th>Policy</th><th>Official source</th></tr></thead>
        <tbody>${g.policies.map((p) => `<tr>
          <td class="mono">${p.id}</td>
          <td><strong>${esc(p.name)}</strong><span class="cell-sub">${esc(p.why)}</span></td>
          <td>${(p.sources || []).map((s) => `<span class="cite">${srcLink(s)} <span>${esc(s.clause)}</span></span>`).join("")}</td></tr>`).join("")}
        </tbody>
      </table>

      <div class="gov-block">
        <h3 class="h3">Fairness · GOV-09</h3>
        <p class="note">No student data is used, so fairness here means two things: every OR choice in an SEE is equally demanding (built into the paper solver and checked on every paper), and the Production model is about as accurate on every kind of question. Gaps above ${pct(fair.max_gap || 0.1)} are marked for review.</p>
        ${fair.groups.length ? `<table class="data data--clean">
          <colgroup><col style="width:22%" /><col /><col style="width:14%" /><col style="width:16%" /></colgroup>
          <thead><tr><th>Grouping</th><th>Accuracy by group (golden set, v${fair.version})</th><th class="num">Gap</th><th class="ctr">Result</th></tr></thead>
          <tbody>${fair.groups.map((x) => `<tr>
            <td>${esc(x.grouping)}</td>
            <td>${x.groups.map((gr) => `<span class="grp">${esc(gr.group)} <b>${pct(gr.accuracy)}</b> <small>n ${gr.n}</small></span>`).join("")}</td>
            <td class="num">${pct(x.gap)}</td>
            <td class="ctr"><span class="flag ${x.passed ? "" : "flag--on"}">${x.passed ? "Pass" : "Review"}</span></td></tr>`).join("")}
          </tbody>
        </table>` : `<p class="empty">No Production model yet.</p>`}
      </div>

      <div class="gov-block grid-2">
        <div>
          <h3 class="h3">Production model · v${g.model.production ?? "–"}</h3>
          ${g.model.checks.map((c) => `<div class="gate">${mark(c.passed ? "ok" : "fail", c.passed ? "Pass" : "Fail")}<div>${esc(c.check)}<small>${esc(c.evidence)}</small></div></div>`).join("")}
        </div>
        <div>
          ${paperChecks ? `<h3 class="h3">Latest paper · ${esc(lastPaper.paper_id)}</h3>
          ${paperChecks.map((c) => `<div class="gate">${mark(c.passed ? "ok" : c.blocking ? "fail" : "warn", c.passed ? "Pass" : c.blocking ? "Fail" : "Review")}<div>${esc(c.check)}<small>${esc(c.evidence)}</small></div></div>`).join("")}` : `<p class="note">No paper generated yet.</p>`}
        </div>
      </div>

      <details class="more"><summary>Official documents used (${(g.frameworks || []).length})</summary>
        <table class="data data--clean">
          <colgroup><col style="width:22%" /><col /><col style="width:36%" /></colgroup>
          <thead><tr><th>Source</th><th>Document</th><th>Used for</th></tr></thead>
          <tbody>${(g.frameworks || []).map((f) => `<tr><td>${f.url ? `<a href="${esc(f.url)}" target="_blank" rel="noopener">${esc(f.name)}</a>` : esc(f.name)}</td><td>${esc(f.full)}</td><td>${esc(f.used_for)}</td></tr>`).join("")}</tbody>
        </table>
      </details>
      <details class="more"><summary>Course governance template · Introducing MLOps ch. 8 (${(g.template || []).length} steps)</summary>
        <table class="data data--clean">
          <colgroup><col style="width:44px" /><col style="width:38%" /><col /></colgroup>
          <thead><tr><th>#</th><th>Step</th><th>What QuestionCraft does</th></tr></thead>
          <tbody>${(g.template || []).map((t, i) => `<tr><td class="mono">${i + 1}</td><td>${esc(t.step)}</td><td>${esc(t.here)}</td></tr>`).join("")}</tbody>
        </table>
      </details>
      <details class="more"><summary>Who decides · RACI (${g.raci.length} activities)</summary>
        <table class="data">
          <thead><tr><th>Activity</th><th>Responsible</th><th>Accountable</th><th>Consulted</th></tr></thead>
          <tbody>${g.raci.map((r) => `<tr><td>${esc(r.activity)}</td><td>${esc(r.R)}</td><td><strong>${esc(r.A)}</strong></td><td>${esc(r.C)}</td></tr>`).join("")}</tbody>
        </table>
      </details>

      <div class="gov-block">
        <h3 class="h3">Audit trail</h3>
        <div class="chain"><span class="chain__state">${v.valid ? "Audit chain intact." : `Chain broken at entry ${v.broken_at}.`}</span><span class="hash">${v.entries} entries · head ${esc(v.head || "–")} · ${v.anchor && v.anchor.seq ? `anchored in MLflow at #${v.anchor.seq} (${esc(v.anchor.head)})` : "not anchored yet"}</span></div>
        ${v.reason ? `<p class="p2-note">${esc(v.reason)}</p>` : ""}
        <table class="data">
          <thead><tr><th>#</th><th>When</th><th>Event</th><th>Who</th><th>Details</th><th>Hash</th></tr></thead>
          <tbody>${g.audit.recent.slice(0, AUDIT_ROWS).map((e) => `<tr>
            <td class="mono">${e.seq}</td><td class="mono">${when(e.ts)}</td><td>${esc(e.event)}</td><td>${esc(e.actor)}<br/><span class="mono" style="color:var(--ink-mute)">${esc(e.role)}</span></td>
            <td class="note" style="margin:0">${esc(summarise(e))}</td><td class="hash">${esc(e.hash.slice(0, 10))}</td></tr>`).join("")}
          </tbody>
        </table>
        ${g.audit.recent.length > AUDIT_ROWS ? `<p class="note">Showing the latest ${AUDIT_ROWS} of ${v.entries} entries. The full chain is in <a href="/phase3/governance">governance JSON</a>.</p>` : ""}
      </div>`;
  }
  const AUDIT_ROWS = 8;

  function summarise(e) {
    const d = e.details || {};
    switch (e.event) {
      case "model.registered": return `v${d.version} from ${d.recipe}, F1 ${d.golden_f1_macro}`;
      case "model.promoted": return `v${d.version} to Production${d.replaced ? `, v${d.replaced} archived` : ""}`;
      case "model.promotion_refused": return `v${d.version} refused: ${(d.failed || []).join(", ")}`;
      case "model.rolled_back": return `v${d.from} → v${d.to}`;
      case "canary.started": return `v${d.version} gets ${pct(d.ratio)} of traffic`;
      case "canary.stopped": return `v${d.version} canary ${d.reason || "stopped"}`;
      case "canary.evaluated": return `v${d.version} ${pct(d.accuracy)} vs v${d.vs} ${pct(d.production_accuracy)} → ${d.verdict}`;
      case "release.checked": return `v${d.production} ${pct(d.accuracy)} vs v${d.previous} ${pct(d.previous_accuracy)} → ${d.verdict}`;
      case "drift.alarm": case "drift.warning": return `${d.mode}: share ${pct(d.drift_share)}, AUC ${fmt(d.domain_auc)} → ${d.recommended_action}`;
      case "paper.generated": return `${d.paper_id}, closest past ${fmt(d.max_past_similarity)}`;
      default: return d.paper_id || JSON.stringify(d).slice(0, 90);
    }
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
    await Promise.allSettled([loadVersions(), loadDriftHistory(), loadLatestPaper()]);
    const latest = await api("/phase3/drift/latest").catch(() => null);
    if (latest && latest.features) renderDrift(latest);
    loadGovernance();
  }

  loadServices();
  setInterval(loadServices, 10000);
  loadMe();
  modesReady = loadModes();
  loadRecipes();
  loadExams();
  refreshAll();
})();
