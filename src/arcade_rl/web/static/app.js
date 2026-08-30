(() => {
  "use strict";

  const state = {
    runs: [],
    selectedRun: null,
    job: null,
    manifest: null,
    frameIndex: 0,
    frameRequestId: 0,
    pollTimer: null,
    evaluations: [],
    checkpoints: [],
    comparison: {
      leftId: "",
      rightId: "",
      requestId: 0,
      busy: false,
      status: "idle",
    },
  };

  const $ = (id) => document.getElementById(id);
  const text = (value, fallback = "—") => value === null || value === undefined || value === "" ? fallback : String(value);
  const displayValue = (value, fallback = "—", depth = 0) => {
    if (value === null || value === undefined || value === "") return fallback;
    if (depth > 2) return "…";
    if (Array.isArray(value)) return value.map((item) => displayValue(item, "", depth + 1)).filter(Boolean).join(", ");
    if (typeof value === "object") return Object.entries(value).map(([key, item]) => `${key}: ${displayValue(item, "", depth + 1)}`).filter(Boolean).join(" · ");
    return String(value);
  };
  const escapeHtml = (value) => displayValue(value).replace(/[&<>"']/g, (character) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#039;" })[character]);
  const formatNumber = (value) => Number.isInteger(value) ? String(value) : Number(value).toFixed(2);

  async function api(path, options = {}) {
    const response = await fetch(path, { headers: { Accept: "application/json", ...(options.headers || {}) }, ...options });
    let payload = null;
    try { payload = await response.json(); } catch (_) { /* image or empty body */ }
    if (!response.ok) {
      const detail = payload && payload.detail ? payload.detail : `${response.status} ${response.statusText}`;
      const error = new Error(typeof detail === "string" ? detail : JSON.stringify(detail));
      error.status = response.status;
      throw error;
    }
    return payload;
  }

  function setFeedback(message, tone = "") {
    const node = $("job-feedback");
    node.textContent = message || "";
    if (tone) node.dataset.tone = tone; else delete node.dataset.tone;
  }

  function statusLabel(status) {
    return ({ complete: "completed", completed: "completed", running: "running", pending: "pending", failed: "failed", interrupted: "interrupted" })[status] || text(status, "unknown");
  }

  function runIdentifier(run) {
    return text(run.run_id || run.job_id || run.id, "unidentified-run");
  }

  function evaluationIdentifier(evaluation) {
    return text(evaluation && (evaluation.evaluation_id || evaluation.id), "");
  }

  function evaluationPolicy(evaluation) {
    return String(evaluation && evaluation.policy || "").toLowerCase();
  }

  function evaluationStatus(evaluation) {
    if (evaluation && evaluation.evaluation_complete === true) return "completed";
    return String(evaluation && (evaluation.status || evaluation.evaluation_status) || "").toLowerCase();
  }

  function evaluationEpsilon(evaluation) {
    return evaluation && (evaluation.epsilon ?? evaluation.config?.evaluation?.epsilon);
  }

  function isComparisonEvaluation(evaluation) {
    const status = evaluationStatus(evaluation);
    return Boolean(evaluationIdentifier(evaluation)
      && ["complete", "completed", "imported"].includes(status)
      && evaluationPolicy(evaluation) === "checkpoint"
      && Number(evaluationEpsilon(evaluation)) === 0
      && (evaluation.checkpoint_id || evaluation.model_id));
  }

  function comparisonEvaluationLabel(evaluation) {
    const run = text(evaluation.run_id || evaluation.source_run_id, "run unavailable");
    const checkpoint = text(evaluation.checkpoint_id || evaluation.model_id, "checkpoint unavailable");
    const step = evaluation.checkpoint_step ?? evaluation.step;
    const suffix = step === null || step === undefined ? "" : ` · step ${displayValue(step)}`;
    return `${run} · ${checkpoint}${suffix} · ${evaluationIdentifier(evaluation)}`;
  }

  function comparisonEvaluations() {
    const seen = new Set();
    return state.evaluations.filter((evaluation) => {
      const id = evaluationIdentifier(evaluation);
      if (!isComparisonEvaluation(evaluation) || seen.has(id)) return false;
      seen.add(id);
      return true;
    });
  }

  function renderComparisonOptions() {
    const options = comparisonEvaluations();
    const left = $("left-evaluation");
    const right = $("right-evaluation");
    if (!left || !right) return;
    const selected = { left: state.comparison.leftId || left.value, right: state.comparison.rightId || right.value };
    [left, right].forEach((select, index) => {
      const side = index === 0 ? "left" : "right";
      const placeholder = document.createElement("option");
      placeholder.value = "";
      placeholder.textContent = options.length ? "Select a completed evaluation" : "No eligible evaluations registered";
      select.replaceChildren(placeholder);
      options.forEach((evaluation) => {
        const option = document.createElement("option");
        option.value = evaluationIdentifier(evaluation);
        option.textContent = comparisonEvaluationLabel(evaluation);
        select.appendChild(option);
      });
      const value = options.some((evaluation) => evaluationIdentifier(evaluation) === selected[side]) ? selected[side] : "";
      select.value = value;
      select.disabled = options.length === 0;
      state.comparison[`${side}Id`] = value;
    });
    syncComparisonControls();
    if (!options.length && !state.comparison.busy) {
      setComparisonState("idle", "No completed or imported checkpoint-policy evaluations with epsilon 0 are registered.");
    }
  }

  function mergeEvaluations(records) {
    const byId = new Map(state.evaluations.map((evaluation) => [evaluationIdentifier(evaluation), evaluation]));
    (records || []).forEach((evaluation) => {
      const id = evaluationIdentifier(evaluation);
      if (id) byId.set(id, evaluation);
    });
    state.evaluations = [...byId.values()];
    renderComparisonOptions();
  }

  async function loadEvaluationCatalog() {
    try {
      const payload = await api("/api/evaluations?limit=500");
      mergeEvaluations(payload.evaluations || payload.items || []);
    } catch (error) {
      if (!state.evaluations.length) renderComparisonOptions();
      setComparisonState("error", `Evaluation registry unavailable: ${error.message}`);
    }
  }

  function eligibleCheckpoints() {
    return state.checkpoints.filter((checkpoint) => checkpoint
      && checkpoint.checkpoint_id
      && ["completed", "imported"].includes(String(checkpoint.status || "").toLowerCase())
      && checkpoint.available === true);
  }

  function renderCheckpointTargets() {
    const select = $("checkpoint-target");
    if (!select) return;
    const previous = select.value;
    const records = eligibleCheckpoints();
    const placeholder = document.createElement("option");
    placeholder.value = "";
    placeholder.textContent = records.length ? "Select an available checkpoint" : "No available checkpoint registered";
    select.replaceChildren(placeholder);
    records.forEach((checkpoint) => {
      const option = document.createElement("option");
      option.value = checkpoint.checkpoint_id;
      option.textContent = `${checkpoint.checkpoint_id} · step ${displayValue(checkpoint.step)} · ${displayValue(checkpoint.sha256)}`;
      select.appendChild(option);
    });
    select.value = records.some((checkpoint) => checkpoint.checkpoint_id === previous) ? previous : "";
    select.disabled = records.length === 0;
  }

  async function loadCheckpointCatalog() {
    try {
      const payload = await api("/api/checkpoints?limit=500");
      state.checkpoints = payload.checkpoints || payload.items || [];
    } catch (_) {
      state.checkpoints = [];
    }
    renderCheckpointTargets();
  }

  function syncProfileFields() {
    const registeredEvaluation = $("profile").value === "checkpoint_evaluate";
    $("checkpoint-target-field").hidden = !registeredEvaluation;
    $("checkpoint-target").required = registeredEvaluation;
  }

  function renderRuns() {
    const stateNode = $("runs-state");
    const list = $("run-list");
    if (!state.runs.length) {
      stateNode.textContent = "No local runs yet. Start a bounded profile to create the first record.";
      list.innerHTML = "";
      return;
    }
    stateNode.textContent = `${state.runs.length} recorded run${state.runs.length === 1 ? "" : "s"}`;
    list.innerHTML = state.runs.map((run) => {
      const id = runIdentifier(run);
      const status = String(run.status || "unknown").toLowerCase();
      const profile = run.profile || run.algorithm || "run";
      const stamp = run.created_at || run.started_at || run.updated_at;
      return `<div class="run-entry" role="listitem"><button class="run-item" type="button" data-run-id="${escapeHtml(id)}" aria-current="${state.selectedRun && runIdentifier(state.selectedRun) === id ? "true" : "false"}">
        <span><span class="run-id">${escapeHtml(id)}</span><span class="run-meta">${escapeHtml(profile)} · ${escapeHtml(stamp || "time not recorded")}</span></span>
        <span class="run-status" data-status="${escapeHtml(status)}">${escapeHtml(statusLabel(status))}</span>
      </button></div>`;
    }).join("");
    list.querySelectorAll("[data-run-id]").forEach((button) => button.addEventListener("click", () => selectRun(button.dataset.runId)));
  }

  function findRun(id) { return state.runs.find((run) => runIdentifier(run) === id); }

  async function loadRuns({ selectFirst = true } = {}) {
    $("runs-state").textContent = "Reading the local registry…";
    try {
      const payload = await api("/api/runs");
      state.runs = payload.runs || payload.items || [];
      if (selectFirst && state.runs.length && !state.selectedRun) {
        await selectRun(runIdentifier(state.runs[state.runs.length - 1]));
      } else {
        renderRuns();
        if (state.selectedRun && findRun(runIdentifier(state.selectedRun))) await selectRun(runIdentifier(state.selectedRun), { quiet: true });
      }
    } catch (error) {
      $("runs-state").textContent = `Registry unavailable: ${error.message}`;
      $("run-list").innerHTML = "";
    }
  }

  function updateProvenance(run) {
    const values = [
      ["Source", run.source_digest || run.source_sha256 || run.source_manifest_hash],
      ["Config", run.config_digest || run.config_sha256 || run.config_hash],
      ["Runtime", run.runtime_digest || run.runtime_sha256 || run.runtime_hash],
      ["Seed / device", `${text(run.seed)} / ${text(run.device)}`],
      ["Command", run.command],
    ];
    $("provenance-list").innerHTML = values.map(([label, value]) => `<div><dt>${escapeHtml(label)}</dt><dd title="${escapeHtml(value)}">${escapeHtml(value)}</dd></div>`).join("");
    const limitations = run.limitations || run.caveats || [];
    const claim = run.claim || run.public_claim;
    const caveats = Array.isArray(limitations) ? limitations : [limitations];
    $("caveat-box").textContent = [claim ? `Claim: ${displayValue(claim)}` : "No public claim recorded.", ...caveats.filter(Boolean).map((item) => `Caveat: ${displayValue(item)}`)].join(" ");
  }

  function metricPoints(metrics, evaluations = []) {
    const recorded = (metrics || []).map((metric) => {
      const step = Number(metric.step ?? metric.transitions ?? metric.global_step);
      const value = Number(metric.value ?? metric.loss ?? metric.mean_reward ?? metric.reward ?? metric.training_reward);
      return Number.isFinite(step) && Number.isFinite(value) ? { step, value } : null;
    }).filter(Boolean).sort((a, b) => a.step - b.step);
    if (recorded.length) return recorded;
    return (evaluations || []).flatMap((evaluation) => (evaluation.episodes || []).map((episode, index) => {
        const value = Number(episode.reward);
        return Number.isFinite(value) ? { step: index + 1, value } : null;
      }).filter(Boolean));
  }

  function preferredEvaluation(evaluations = []) {
    return evaluations.find((evaluation) => String(evaluation.policy).toLowerCase() === "checkpoint")
      || evaluations[0]
      || null;
  }

  function renderChart(metrics, evaluations = []) {
    const trainingPoints = metricPoints(metrics);
    const points = trainingPoints.length ? trainingPoints : metricPoints([], evaluations);
    const hasTrainingMetrics = trainingPoints.length > 0;
    const line = $("metric-line");
    const pointLayer = $("metric-points");
    const frame = $("chart-frame");
    const summary = $("chart-summary");
    const description = $("chart-description");
    const title = $("chart-title");
    const axis = hasTrainingMetrics ? "STEP" : "EPISODE";
    if (!points.length) {
      line.setAttribute("points", "");
      pointLayer.innerHTML = "";
      frame.dataset.hasData = "false";
      const emptySummary = "No finite training metrics or evaluation episode rewards are registered for this run.";
      $("chart-state").textContent = emptySummary;
      summary.textContent = emptySummary;
      description.textContent = emptySummary;
      title.textContent = "Run metric chart";
      $("chart-axis-label").textContent = axis;
      return;
    }
    const minStep = points[0].step;
    const maxStep = points[points.length - 1].step || minStep + 1;
    const values = points.map((point) => point.value);
    const minValue = Math.min(...values);
    const maxValue = Math.max(...values);
    const valueSpan = maxValue - minValue || 1;
    const stepSpan = maxStep - minStep || 1;
    const scaled = points.map((point) => {
      const x = 48 + ((point.step - minStep) / stepSpan) * 692;
      const y = 180 - ((point.value - minValue) / valueSpan) * 150;
      return { ...point, x, y };
    });
    line.setAttribute("points", scaled.map((point) => `${point.x.toFixed(1)},${point.y.toFixed(1)}`).join(" "));
    const visible = scaled.length > 40 ? scaled.filter((_, index) => index % Math.ceil(scaled.length / 40) === 0) : scaled;
    pointLayer.innerHTML = visible.map((point) => `<circle cx="${point.x.toFixed(1)}" cy="${point.y.toFixed(1)}" r="2" />`).join("");
    frame.dataset.hasData = "true";
    const latest = points[points.length - 1];
    const minimum = Math.min(...values);
    const maximum = Math.max(...values);
    const chartKind = hasTrainingMetrics ? "training metric" : "evaluation reward";
    const dataSummary = `${chartKind} chart with ${points.length} registered points; ${axis.toLowerCase()} ${formatNumber(points[0].step)} to ${formatNumber(latest.step)}; values ${formatNumber(minimum)} to ${formatNumber(maximum)}; latest ${formatNumber(latest.value)}.`;
    $("chart-axis-label").textContent = axis;
    title.textContent = hasTrainingMetrics ? "Registered training metric chart" : "Registered evaluation reward chart";
    description.textContent = dataSummary;
    summary.textContent = dataSummary;
    $("chart-state").textContent = hasTrainingMetrics
      ? "Registered training metrics · finite values only"
      : "Registered evaluation rewards by episode";
  }

  function evaluationRows(evaluations) {
    if (!evaluations || !evaluations.length) return "";
    const evaluation = preferredEvaluation(evaluations);
    const aggregate = evaluation.aggregate || {};
    const values = [
      [aggregate.mean_reward, "mean reward"],
      [aggregate.std_reward ?? aggregate.population_std_reward, "population SD"],
      [aggregate.episodes ?? evaluation.episodes_completed, "episodes"],
      [aggregate.mean_length, "mean length"],
    ];
    const caveats = evaluation.limitations || evaluation.caveats || [];
    const comparisons = evaluations.filter((item) => item !== evaluation).map((item) => {
      const comparison = item.aggregate || {};
      return `${displayValue(item.policy || "other")} comparison (separate evaluation): mean ${displayValue(comparison.mean_reward)}, population SD ${displayValue(comparison.std_reward ?? comparison.std_reward_population ?? comparison.population_std_reward)}`;
    });
    return `<div class="evaluation-grid">${values.map(([value, label]) => `<div><span class="metric-value">${escapeHtml(value)}</span><span class="metric-label">${escapeHtml(label)}</span></div>`).join("")}</div><p class="evaluation-note">${escapeHtml(evaluation.policy || "Evaluation")} · epsilon ${escapeHtml(evaluation.epsilon)} · ${escapeHtml(Array.isArray(caveats) ? caveats.map((item) => displayValue(item)).join(" ") : displayValue(caveats || "raw episodes retained"))}</p>${comparisons.map((item) => `<p class="evaluation-note">${escapeHtml(item)}</p>`).join("")}`;
  }

  function setComparisonState(kind, message) {
    const node = $("comparison-status");
    if (!node) return;
    state.comparison.status = kind;
    node.dataset.state = kind;
    node.textContent = message;
  }

  function syncComparisonControls() {
    const left = $("left-evaluation");
    const right = $("right-evaluation");
    const button = $("compare-button");
    if (!left || !right || !button) return;
    state.comparison.leftId = left.value;
    state.comparison.rightId = right.value;
    const valid = Boolean(left.value && right.value && left.value !== right.value);
    button.disabled = !valid || state.comparison.busy;
  }

  function comparisonSelectionChanged() {
    syncComparisonControls();
    const left = $("left-evaluation");
    const right = $("right-evaluation");
    if (!left || !right || state.comparison.busy) return;
    if (!state.comparison.busy && left.value && right.value && left.value === right.value) {
      setComparisonState("error", "Choose two different evaluations; a record cannot be compared with itself.");
    } else if (left.value && right.value && left.value !== right.value) {
      setComparisonState("idle", "Ready to compare the selected registered evaluations.");
    }
  }

  function comparisonSide(payload, side, id) {
    const source = payload || {};
    const direct = source[side] || source[`${side}_evaluation`];
    const fromList = Array.isArray(source.evaluations)
      ? source.evaluations.find((item) => evaluationIdentifier(item) === id)
      : null;
    const value = direct || fromList || state.evaluations.find((item) => evaluationIdentifier(item) === id);
    if (!value) return null;
    if (value.evaluation && typeof value.evaluation === "object") return { ...value.evaluation, ...value };
    return value.record || value;
  }

  function comparisonAggregate(side) {
    return side && (side.aggregate || side.aggregates || side.metrics || {});
  }

  function comparisonDigest(side, names) {
    for (const name of names) {
      const value = side && side[name];
      if (value !== null && value !== undefined && value !== "") return value;
    }
    return null;
  }

  function renderComparisonCard(title, side) {
    const aggregate = comparisonAggregate(side);
    const fields = [
      ["Evaluation", evaluationIdentifier(side)],
      ["Run", side && side.run_id],
      ["Checkpoint", side && (side.checkpoint_id || side.model_id)],
      ["Mean reward", aggregate.mean_reward],
      ["Population SD", aggregate.population_std_reward ?? aggregate.std_reward ?? aggregate.std_reward_population],
      ["Episodes", aggregate.episodes ?? (side && side.episodes_completed)],
      ["Config digest", comparisonDigest(side, ["config_sha256", "config_hash", "config_digest"])],
      ["Source digest", comparisonDigest(side, ["source_sha256", "source_hash", "source_digest"])],
    ];
    return `<article class="comparison-card"><h3>${escapeHtml(title)}</h3><dl>${fields.map(([label, value]) => `<div><dt>${escapeHtml(label)}</dt><dd class="comparison-digest" title="${escapeHtml(value)}">${escapeHtml(value)}</dd></div>`).join("")}</dl></article>`;
  }

  function comparisonDifferences(payload) {
    const differences = payload.differences || payload.mismatches || payload.incompatibilities || [];
    const values = Array.isArray(differences) ? differences : [differences];
    return values.filter(Boolean).map((difference) => {
      if (typeof difference === "string") return difference;
      if (typeof difference !== "object") return displayValue(difference);
      const field = difference.field || difference.path || difference.name || "Unspecified field";
      const left = difference.left ?? difference.left_value ?? difference.actual;
      const right = difference.right ?? difference.right_value ?? difference.expected;
      const valuesText = left === undefined && right === undefined ? "" : `: left ${displayValue(left)}, right ${displayValue(right)}`;
      return `${field}${valuesText}`;
    });
  }

  function comparisonSeedRows(payload) {
    const records = payload.per_seed || payload.seed_comparisons || payload.per_seed_comparison || payload.episodes || [];
    if (Array.isArray(records)) return records;
    if (records && typeof records === "object") return Object.entries(records).map(([seed, record]) => ({ seed, ...(record || {}) }));
    return [];
  }

  function comparisonReward(record, side) {
    return record && (record[`${side}_reward`] ?? record[`${side}Reward`] ?? record[side]?.reward);
  }

  function renderComparisonSeeds(payload) {
    const rows = comparisonSeedRows(payload);
    if (!rows.length) return `<p class="comparison-empty">No per-seed records were returned; this result is aggregate-only.</p>`;
    return `<div class="comparison-seeds"><h3>Per-seed rewards</h3><ol aria-label="Per-seed reward comparison">${rows.map((record) => {
      const seed = record.seed ?? record.episode_seed ?? record.episode;
      const leftReward = comparisonReward(record, "left");
      const rightReward = comparisonReward(record, "right");
      const delta = record.delta ?? record.reward_delta ?? record.difference;
      return `<li class="comparison-seed-row"><span class="comparison-seed-label">Seed ${escapeHtml(seed)}</span><span>Left <strong>${escapeHtml(leftReward)}</strong></span><span>Right <strong>${escapeHtml(rightReward)}</strong></span><span>Observed delta <strong>${escapeHtml(delta)}</strong></span></li>`;
    }).join("")}</ol></div>`;
  }

  function renderComparison(payload) {
    const result = $("comparison-result");
    if (!result) return;
    const comparison = payload && (payload.comparison || payload);
    const left = comparisonSide(comparison, "left", state.comparison.leftId);
    const right = comparisonSide(comparison, "right", state.comparison.rightId);
    const differences = comparisonDifferences(comparison || {});
    const matched = comparison && (comparison.matched === true || comparison.status === "matched" || comparison.compatible === true);
    if (!matched || !left || !right) {
      const exact = differences.length ? differences : ["The API did not certify compatible checkpoint evidence."];
      result.innerHTML = `<div class="comparison-mismatch"><h3>Comparison blocked</h3><p>These registered evaluations cannot be reported together.</p><ul>${exact.map((difference) => `<li>${escapeHtml(difference)}</li>`).join("")}</ul></div>`;
      result.hidden = false;
      setComparisonState("mismatched", "Comparison blocked because the registered evidence is mismatched.");
      return;
    }
    result.innerHTML = `<div class="comparison-cards">${renderComparisonCard("Left evaluation", left)}${renderComparisonCard("Right evaluation", right)}</div>${renderComparisonSeeds(comparison)}`;
    result.hidden = false;
    setComparisonState("matched", "Evidence matched. Values below are descriptive records from the API.");
  }

  async function compareCheckpoints() {
    const left = $("left-evaluation").value;
    const right = $("right-evaluation").value;
    state.comparison.leftId = left;
    state.comparison.rightId = right;
    if (!left || !right) {
      setComparisonState("error", "Choose two registered evaluations before comparing.");
      return;
    }
    if (left === right) {
      setComparisonState("error", "Choose two different evaluations; a record cannot be compared with itself.");
      return;
    }
    const panel = $("comparison-panel") || document.querySelector(".comparison-panel");
    const result = $("comparison-result");
    const requestId = state.comparison.requestId + 1;
    state.comparison.requestId = requestId;
    state.comparison.busy = true;
    if (panel) panel.setAttribute("aria-busy", "true");
    if (result) result.hidden = true;
    syncComparisonControls();
    setComparisonState("loading", "Loading registered comparison evidence…");
    try {
      const payload = await api(`/api/comparisons/checkpoints?left_evaluation_id=${encodeURIComponent(left)}&right_evaluation_id=${encodeURIComponent(right)}`);
      if (state.comparison.requestId === requestId) renderComparison(payload);
    } catch (error) {
      if (state.comparison.requestId === requestId) {
        setComparisonState(error.status === 409 ? "mismatched" : "error", `Comparison unavailable: ${error.message}`);
        if (result) result.hidden = true;
      }
    } finally {
      if (state.comparison.requestId === requestId) {
        state.comparison.busy = false;
        if (panel) panel.setAttribute("aria-busy", "false");
        syncComparisonControls();
      }
    }
  }

  async function selectRun(id, { quiet = false } = {}) {
    if (!id) return;
    try {
      const payload = await api(`/api/runs/${encodeURIComponent(id)}`);
      state.selectedRun = payload.run || findRun(id);
      renderRuns();
      const run = state.selectedRun || {};
      const status = statusLabel(String(run.status || "unknown").toLowerCase());
      const configuredSteps = run.configured_steps ?? run.total_steps ?? run.steps ?? run.spec?.configured_steps ?? run.spec?.training?.total_steps ?? run.spec?.configuration?.training?.total_steps;
      const isCheckpointEvaluation = run.spec?.profile === "checkpoint_evaluate";
      const requestedEpisodes = run.spec?.episode_seeds?.length;
      const workSummary = isCheckpointEvaluation
        ? (requestedEpisodes ? `${displayValue(requestedEpisodes)} registered evaluation episodes` : "registered checkpoint evaluation")
        : (configuredSteps === null || configuredSteps === undefined ? "step budget not recorded" : `${displayValue(configuredSteps)} steps`);
      $("selected-run").innerHTML = `<div class="selected-run-header"><span class="selected-run-id">${escapeHtml(runIdentifier(run))}</span><span class="run-status" data-status="${escapeHtml(run.status || "unknown")}">${escapeHtml(status)}</span></div><p class="selected-run-summary">${escapeHtml(run.algorithm || run.profile || "policy run")} · ${escapeHtml(run.env_id || run.environment || "environment not recorded")} · ${escapeHtml(workSummary)}</p>`;
      updateProvenance(run);
      const evaluations = payload.evaluations || run.evaluations || [];
      mergeEvaluations(evaluations);
      const preferred = preferredEvaluation(evaluations);
      renderChart(payload.metrics || run.metrics || [], preferred ? [preferred] : []);
      $("evaluation-summary").innerHTML = evaluationRows(evaluations) || "Evaluation records appear here when the selected run has been evaluated.";
      await loadPlayback(payload.checkpoints || run.checkpoints || []);
    } catch (error) {
      if (!quiet) setFeedback(`Run detail unavailable: ${error.message}`, "error");
    }
  }

  async function loadPlayback(checkpoints) {
    const registered = (checkpoints || []).slice().reverse();
    const candidate = registered.find((item) => item.available !== false && (item.checkpoint_id || item.model_id || item.id));
    if (!candidate) {
      setPlaybackGate(registered.some((item) => item.available === false)
        ? "Playback is gated: this imported record preserves a checkpoint hash, but the checkpoint bytes are not included."
        : "Playback is gated: this run has no registered checkpoint model.");
      return;
    }
    const id = candidate.model_id || candidate.checkpoint_id || candidate.id;
    try {
      state.manifest = await api(`/api/playback/${encodeURIComponent(id)}/manifest`);
      state.frameIndex = 0;
      $("playback-count").textContent = `${state.manifest.frame_count || state.manifest.frames.length} registered frame${(state.manifest.frame_count || state.manifest.frames.length) === 1 ? "" : "s"}`;
      $("next-frame").disabled = false;
      $("previous-frame").disabled = true;
      renderFrame();
    } catch (error) {
      state.manifest = null;
      setPlaybackGate(error.status === 409 ? "Playback is gated until a complete checkpoint has registered rgb_array frames." : `Playback unavailable: ${error.message}`);
    }
  }

  function setPlaybackGate(message) {
    state.frameRequestId += 1;
    state.manifest = null;
    $("frame-gate").hidden = false;
    $("frame-gate").textContent = message;
    $("playback-frame").hidden = true;
    $("playback-count").textContent = "No manifest loaded.";
    $("frame-number").textContent = "— / —";
    $("next-frame").disabled = true;
    $("previous-frame").disabled = true;
  }

  function handleFrameLoadError() {
    const frameNumber = state.frameIndex + 1;
    setPlaybackGate(`Registered playback frame ${frameNumber} failed to load. Playback remains gated; no image is shown.`);
  }

  function handleFrameLoad() {
    if (!state.manifest) return;
    $("frame-gate").hidden = true;
    $("playback-frame").hidden = false;
  }

  function renderFrame() {
    if (!state.manifest || !state.manifest.frames || !state.manifest.frames.length) return;
    const frames = state.manifest.frames;
    const entry = frames[state.frameIndex];
    $("frame-gate").hidden = false;
    $("frame-gate").textContent = "Loading registered frame…";
    const image = $("playback-frame");
    const requestId = state.frameRequestId + 1;
    state.frameRequestId = requestId;
    image.onload = () => { if (state.frameRequestId === requestId) handleFrameLoad(); };
    image.onerror = () => { if (state.frameRequestId === requestId) handleFrameLoadError(); };
    image.hidden = true;
    image.src = entry.url;
    $("frame-number").textContent = `${state.frameIndex + 1} / ${frames.length}`;
    $("previous-frame").disabled = state.frameIndex <= 0;
    $("next-frame").disabled = state.frameIndex >= frames.length - 1;
  }

  async function submitJob(event) {
    event.preventDefault();
    const button = $("start-job");
    button.disabled = true;
    setFeedback("Starting one bounded local worker…");
    try {
      const request = { profile: $("profile").value };
      if (request.profile === "checkpoint_evaluate") request.checkpoint_id = $("checkpoint-target").value;
      const payload = await api("/api/jobs", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(request) });
      state.job = payload.job || payload;
      const id = runIdentifier(state.job);
      setFeedback(`Job ${id} started. Polling lifecycle state…`, "success");
      $("cancel-job").disabled = false;
      pollJob(id);
    } catch (error) {
      setFeedback(`Job was not started: ${error.message}`, "error");
    } finally {
      button.disabled = false;
    }
  }

  async function pollJob(id) {
    if (state.pollTimer) clearTimeout(state.pollTimer);
    try {
      const payload = await api(`/api/jobs/${encodeURIComponent(id)}`);
      const job = payload.job || payload;
      state.job = job;
      const status = String(job.status || "unknown").toLowerCase();
      setFeedback(`Job ${id}: ${statusLabel(status)}${status === "running" || status === "pending" ? " · checking again shortly" : ""}`, status === "failed" ? "error" : "success");
      $("cancel-job").disabled = !(status === "running" || status === "pending");
      await loadRuns({ selectFirst: false });
      if (status === "running" || status === "pending") state.pollTimer = setTimeout(() => pollJob(id), 1500);
    } catch (error) {
      setFeedback(`Job status unavailable: ${error.message}`, "error");
    }
  }

  async function cancelCurrentJob() {
    if (!state.job) return;
    const id = runIdentifier(state.job);
    try { await api(`/api/jobs/${encodeURIComponent(id)}/cancel`, { method: "POST" }); setFeedback(`Cancellation requested for ${id}.`, "success"); await pollJob(id); } catch (error) { setFeedback(`Cancellation failed: ${error.message}`, "error"); }
  }

  function bind() {
    $("job-form").addEventListener("submit", submitJob);
    $("profile").addEventListener("change", syncProfileFields);
    $("cancel-job").addEventListener("click", cancelCurrentJob);
    $("refresh-button").addEventListener("click", () => loadRuns({ selectFirst: false }));
    $("left-evaluation").addEventListener("change", comparisonSelectionChanged);
    $("right-evaluation").addEventListener("change", comparisonSelectionChanged);
    $("compare-button").addEventListener("click", compareCheckpoints);
    $("next-frame").addEventListener("click", () => { if (state.manifest && state.frameIndex < state.manifest.frames.length - 1) { state.frameIndex += 1; renderFrame(); } });
    $("previous-frame").addEventListener("click", () => { if (state.frameIndex > 0) { state.frameIndex -= 1; renderFrame(); } });
    document.addEventListener("keydown", (event) => { if (event.key.toLowerCase() === "r" && !["INPUT", "SELECT", "TEXTAREA"].includes(document.activeElement.tagName)) loadRuns({ selectFirst: false }); });
  }

  bind();
  syncProfileFields();
  loadRuns();
  loadEvaluationCatalog();
  loadCheckpointCatalog();
})();
