/**
 * Main Application Controller for ACD-MMKT v3 / v3.1 Evidence & Inference Explorer (Fold 0).
 *
 * Coordinates:
 * - Dataset isolation & hash routing (#eedi / #xes3g5m or #eedi/acd_mmkt_v3_1_pairwise_gcn).
 * - Multi-model switcher (ACD-MMKTv3 vs. ACD-MMKTv3.1 Pairwise GCN & Standard 0-Layer),
 *   with checkpoint discovery guidance & live disk re-scan.
 * - Sidebar student search (UID or Question ID), preset filtering, and pagination.
 * - Multi-model trajectory scrubbing, range zooming, and keyboard shortcuts.
 * - Live 4-tier evidence rendering, counterfactual monotonicity probes, and asynchronous
 *   XES3G5M Ollama question + hover token translation.
 */

(() => {
  const state = {
    dataset: "eedi",
    activeModel: "acd_mmkt_v3",
    datasetsCatalog: null,
    acdModelsByDataset: {},
    overviewCache: {},
    ollamaOnline: false,
    langMode: "bilingual",
    tokenDisplayMode: "hover",
    tier4Head: "mean",
    tokenGlossCache: new Map(),
    pendingGlossTimer: null,
    sidebarParams: {
      preset: "acd_beats_all",
      split: "all",
      search: "",
      sort_by: "acd_only_wins",
      limit: 35,
      offset: 0,
    },
    studentPage: { total: 0, items: [] },
    activeUid: null,
    activeTrajectory: null,
    selectedStep: 1,
    activeEvidence: null,
    translationState: "idle",
    visibleModels: new Set(["acd_mmkt_v3", "dkt", "dkvmn", "sakt"]),
    stepFilter: "all",
    viewRange: [0, 199],
  };

  function el(id) {
    return document.getElementById(id);
  }

  function updateUrlHash() {
    window.location.hash = `#${state.dataset}/${state.activeModel}`;
  }

  function parseUrlHash() {
    const raw = (window.location.hash || "").replace("#", "").trim();
    if (!raw) return;
    const parts = raw.split("/");
    const ds = parts[0].toLowerCase();
    if (ds === "eedi" || ds === "xes3g5m") {
      state.dataset = ds;
    }
    if (parts[1] && MODEL_META[parts[1]]) {
      state.activeModel = parts[1];
    }
  }

  // ------------------------------------------------------------------
  // Initialization & Health / Catalog Loading
  // ------------------------------------------------------------------
  async function init() {
    parseUrlHash();
    bindGlobalEvents();
    renderMath(document.body);

    try {
      const [health, catalog] = await Promise.all([
        ApiClient.getHealth(),
        ApiClient.getDatasets(),
      ]);
      state.datasetsCatalog = catalog;
      state.acdModelsByDataset = catalog.acd_models_by_dataset || {};
      updateOllamaStatus(health.ollama);
      updateDatasetTabs(catalog.datasets || []);
    } catch (err) {
      console.error("Failed to fetch startup catalog:", err);
    }

    // Ensure selected model is actually available on disk for this dataset; else fallback to v3
    const dsModels = state.acdModelsByDataset[state.dataset] || [];
    const curSpec = dsModels.find((m) => m.key === state.activeModel);
    if (!curSpec || !curSpec.available) {
      state.activeModel = "acd_mmkt_v3";
    }

    await switchDataset(state.dataset, false);
  }

  function updateOllamaStatus(ollama) {
    const pill = el("ollama-status-pill");
    const txt = el("ollama-status-text");
    if (!pill || !txt) return;
    pill.classList.remove("online", "offline");
    if (ollama && ollama.available && ollama.model_installed) {
      state.ollamaOnline = true;
      pill.classList.add("online");
      txt.textContent = `Translator: ${ollama.model}`;
    } else if (ollama && ollama.available) {
      state.ollamaOnline = false;
      pill.classList.add("offline");
      txt.textContent = "Ollama online (model missing)";
    } else {
      state.ollamaOnline = false;
      pill.classList.add("offline");
      txt.textContent = "Translator offline (Lexicon + Cached EN)";
    }
  }

  function updateDatasetTabs(datasets) {
    datasets.forEach((d) => {
      const metaEl = el(`meta-${d.key}`);
      const acdAuc = d.global_models?.acd_mmkt_v3?.auc;
      const dktAuc = d.global_models?.dkt?.auc;
      if (metaEl && acdAuc && dktAuc) {
        metaEl.textContent = `${d.num_test_students.toLocaleString()} students · AUC ${acdAuc.toFixed(3)} vs ${dktAuc.toFixed(3)}`;
      }
    });
  }

  function renderModelSwitcher() {
    const host = el("model-switcher");
    if (!host) return;
    const models = state.acdModelsByDataset[state.dataset] || [
      { key: "acd_mmkt_v3", short_name: "ACD-MMKTv3", color: "#2563EB", available: true },
      { key: "acd_mmkt_v3_1_pairwise_gcn", short_name: "v3.1 (GCN)", color: "#BE185D", available: false },
    ];

    host.innerHTML = models
      .map((m) => {
        const isActive = m.key === state.activeModel;
        const badge = !m.available ? '<span class="model-tab-badge" title="Checkpoint not found on disk">No Ckpt</span>' : "";
        return `
          <button
            class="model-tab${isActive ? " active" : ""}${!m.available ? " unavailable" : ""}"
            data-model="${escapeHtml(m.key)}"
            role="tab"
            aria-selected="${isActive ? "true" : "false"}"
            title="${escapeHtml(m.description || m.display_name || m.short_name)}"
          >
            <span class="model-tab-dot" style="background:${m.color}"></span>
            <span>${escapeHtml(m.short_name)}</span>
            ${badge}
          </button>
        `;
      })
      .join("");

    host.querySelectorAll(".model-tab").forEach((btn) => {
      btn.addEventListener("click", () => handleSelectModel(btn.dataset.model));
    });

    // Enable v3.1 vs v3 comparison controls when at least one v3.1 checkpoint is available
    const hasV31 = models.some((m) => m.version === "v3_1" && m.available);
    const v31PresetOpt = el("opt-preset-v31-beats");
    const v31FilterPill = el("pill-filter-v31-beats");
    if (v31PresetOpt) v31PresetOpt.disabled = !hasV31;
    if (v31FilterPill) v31FilterPill.classList.toggle("hidden", !hasV31);
  }

  function renderModelLegendToggles() {
    const host = el("model-legend-toggles");
    if (!host) return;
    const models = state.acdModelsByDataset[state.dataset] || [];
    const loadedAcdKeys = models.filter((m) => m.available).map((m) => m.key);
    if (!loadedAcdKeys.includes(state.activeModel)) loadedAcdKeys.unshift(state.activeModel);

    // Ensure active model & available ACD models are visible by default
    loadedAcdKeys.forEach((k) => state.visibleModels.add(k));

    const allKeys = [...loadedAcdKeys, ...BASELINE_MODEL_KEYS];
    host.innerHTML = allKeys
      .map((mKey) => {
        const meta = MODEL_META[mKey];
        if (!meta) return "";
        const checked = state.visibleModels.has(mKey) ? "checked" : "";
        const swatchStyle = meta.dash
          ? `background: repeating-linear-gradient(90deg, ${meta.color} 0 4px, transparent 4px 7px)`
          : `background:${meta.color}`;
        return `
          <label class="legend-chip">
            <input type="checkbox" data-model="${escapeHtml(mKey)}" ${checked} />
            <span class="swatch" style="${swatchStyle}"></span>
            ${escapeHtml(meta.name)}
          </label>
        `;
      })
      .join("");

    host.querySelectorAll("input[type=checkbox]").forEach((chk) => {
      chk.addEventListener("change", () => {
        const mKey = chk.dataset.model;
        if (chk.checked) state.visibleModels.add(mKey);
        else state.visibleModels.delete(mKey);
        if (state.activeTrajectory) {
          TrajectoryCharts.render({
            trajectory: state.activeTrajectory,
            activeModel: state.activeModel,
            selectedStep: state.selectedStep,
            visibleModels: state.visibleModels,
            stepFilter: state.stepFilter,
            viewRange: state.viewRange,
            onSelectStep: selectStep,
          });
        }
      });
    });

    const t2Name = el("track2-model-name");
    if (t2Name) {
      t2Name.textContent = (MODEL_META[state.activeModel] || MODEL_META.acd_mmkt_v3).name;
    }
  }

  async function handleSelectModel(modelKey) {
    const models = state.acdModelsByDataset[state.dataset] || [];
    const spec = models.find((m) => m.key === modelKey);
    if (spec && !spec.available) {
      openCheckpointGuideModal(spec);
      return;
    }
    if (modelKey === state.activeModel) return;

    state.activeModel = modelKey;
    state.visibleModels.add(modelKey);
    updateUrlHash();
    renderModelSwitcher();
    renderModelLegendToggles();

    // Preserve active student & step if already viewing one; otherwise reload student list
    const prevUid = state.activeUid;
    const prevStep = state.selectedStep;
    await loadStudentList(false);
    if (prevUid !== null) {
      await selectStudent(prevUid, prevStep);
    } else if (state.studentPage.items && state.studentPage.items.length > 0) {
      await selectStudent(state.studentPage.items[0].uid, null);
    }
  }

  function openCheckpointGuideModal(spec) {
    const modal = el("checkpoint-guide-modal");
    const sub = el("ckpt-guide-subtitle");
    const body = el("ckpt-guide-body");
    if (!modal || !body) return;

    sub.textContent = `Dataset: ${state.dataset.toUpperCase()} · Model: ${spec.display_name}`;
    const ref = spec.report_ref_metrics;
    const refHtml = ref
      ? `<div class="sub-block" style="margin-top:10px;">
           <div class="sub-block-title"><span>Validated Fold-0 Reference Metrics (from acd_mmkt_v3_1_fold0_results.json)</span></div>
           <div class="mono" style="font-size:12px;">
             AUC: <b>${ref.auc ? ref.auc.toFixed(4) : "—"}</b> ·
             ACC: <b>${ref.acc ? (ref.acc * 100).toFixed(2) + "%" : "—"}</b> ·
             Brier: <b>${ref.brier ? ref.brier.toFixed(4) : "—"}</b> ·
             ECE: <b>${ref.ece ? ref.ece.toFixed(4) : "—"}</b>
             ${ref.rho_b_irt_warm ? `<br/>ρ(μ̃, b<sub>IRT</sub>) Warm: <b>${ref.rho_b_irt_warm.toFixed(4)}</b> · ρ(a<sub>q</sub>, a<sub>IRT</sub>): <b>${(ref.rho_a_irt || 0).toFixed(4)}</b>` : ""}
           </div>
         </div>`
      : "";

    body.innerHTML = `
      <p style="margin-top:0;">
        The Fold-0 checkpoint (<code>best_model.pt</code>) for <b>${escapeHtml(spec.display_name)}</b> on
        <b>${state.dataset.toUpperCase()}</b> is not yet present on local disk.
      </p>
      <div style="font-size:12px;font-weight:600;">Copy your trained Colab/Drive checkpoint to:</div>
      <div class="ckpt-path-box">${escapeHtml(spec.expected_checkpoint_path)}</div>
      <div class="muted" style="font-size:11.5px;">
        (Optionally also copy <code>test_predictions.npy</code> into the same directory, or the explorer will compute and cache Fold-0 predictions automatically on first load.)
      </div>
      ${refHtml}
      <div style="margin-top:14px;display:flex;gap:8px;justify-content:flex-end;">
        <button id="btn-modal-scan-ckpts" class="secondary-btn" style="background:var(--acd);color:#fff;border-color:var(--acd);">
          ↻ Scan Checkpoints Now
        </button>
      </div>
    `;

    modal.classList.remove("hidden");
    const scanBtn = el("btn-modal-scan-ckpts");
    if (scanBtn) {
      scanBtn.addEventListener("click", async () => {
        scanBtn.disabled = true;
        scanBtn.textContent = "Scanning...";
        await scanForCheckpoints(spec.key);
        modal.classList.add("hidden");
      });
    }
  }

  async function scanForCheckpoints(autoSelectKey = null) {
    try {
      const res = await ApiClient.reloadModels();
      state.acdModelsByDataset = res.acd_models_by_dataset || {};
      state.overviewCache = {};
      renderModelSwitcher();
      renderModelLegendToggles();
      if (autoSelectKey) {
        const found = (state.acdModelsByDataset[state.dataset] || []).find(
          (m) => m.key === autoSelectKey && m.available
        );
        if (found) {
          await handleSelectModel(autoSelectKey);
        }
      }
    } catch (err) {
      console.error("Failed to reload models:", err);
    }
  }

  async function switchDataset(datasetKey, updateHash = true) {
    state.dataset = datasetKey;
    const dsModels = state.acdModelsByDataset[datasetKey] || [];
    const curSpec = dsModels.find((m) => m.key === state.activeModel);
    if (!curSpec || !curSpec.available) {
      state.activeModel = "acd_mmkt_v3";
    }
    if (updateHash) updateUrlHash();

    document.querySelectorAll(".ds-tab").forEach((btn) => {
      const active = btn.dataset.dataset === datasetKey;
      btn.classList.toggle("active", active);
      btn.setAttribute("aria-selected", active ? "true" : "false");
    });

    const splitGroup = el("split-filter-group");
    const miscOpt = el("opt-preset-misconceptions");
    if (datasetKey === "eedi") {
      splitGroup.classList.remove("hidden");
      miscOpt.disabled = false;
    } else {
      splitGroup.classList.add("hidden");
      state.sidebarParams.split = "all";
      el("split-select").value = "all";
      if (state.sidebarParams.preset === "misconceptions") {
        state.sidebarParams.preset = "acd_beats_all";
        el("preset-select").value = "acd_beats_all";
      }
      miscOpt.disabled = true;
    }

    renderModelSwitcher();
    renderModelLegendToggles();

    state.sidebarParams.offset = 0;
    state.activeUid = null;
    state.activeTrajectory = null;
    state.activeEvidence = null;

    await loadStudentList(true);
  }

  // ------------------------------------------------------------------
  // Sidebar Student List
  // ------------------------------------------------------------------
  async function loadStudentList(autoSelectFirst = false) {
    const listEl = el("student-list");
    listEl.innerHTML = '<div class="loading-state">Loading Fold-0 students...</div>';
    try {
      const data = await ApiClient.getStudents(state.dataset, {
        ...state.sidebarParams,
        model: state.activeModel,
      });
      state.studentPage = data;
      renderStudentList(data);

      if (autoSelectFirst && data.items && data.items.length > 0) {
        const first = data.items[0];
        const jumpStep = first.matched_steps && first.matched_steps.length ? first.matched_steps[0] : null;
        await selectStudent(first.uid, jumpStep);
      } else if (data.total === 0) {
        el("question-panel").innerHTML = '<div class="loading-state">No students matched the current filter.</div>';
        el("evidence-panel").innerHTML = '<div class="loading-state">Adjust sidebar filters to inspect a student.</div>';
      }
    } catch (err) {
      listEl.innerHTML = `<div class="loading-state">Error loading students: ${escapeHtml(err.message)}</div>`;
    }
  }

  function renderStudentList(data) {
    const listEl = el("student-list");
    const countBadge = el("student-count-badge");
    const pageInd = el("page-indicator");
    const prevBtn = el("btn-prev-page");
    const nextBtn = el("btn-next-page");

    countBadge.textContent = `${data.total.toLocaleString()} matches`;
    const curPage = Math.floor(data.offset / data.limit) + 1;
    const maxPage = Math.max(1, Math.ceil(data.total / data.limit));
    pageInd.textContent = `${data.total === 0 ? 0 : curPage} / ${maxPage}`;
    prevBtn.disabled = data.offset <= 0;
    nextBtn.disabled = data.offset + data.limit >= data.total;

    if (!data.items || data.items.length === 0) {
      listEl.innerHTML = '<div class="loading-state">No matching students.</div>';
      return;
    }

    listEl.innerHTML = "";
    const frag = document.createDocumentFragment();
    const activeMeta = MODEL_META[state.activeModel] || MODEL_META.acd_mmkt_v3;

    data.items.forEach((s) => {
      const card = document.createElement("div");
      card.className = `student-item${s.uid === state.activeUid ? " active" : ""}`;
      card.dataset.uid = String(s.uid);

      const acdAuc = s.auc?.[state.activeModel] ?? s.auc?.acd_mmkt_v3;
      const dktAuc = s.auc?.dkt;
      const gain = s.auc_gain_vs_dkt;
      const gainCls = gain !== null && gain >= 0 ? "gain-pos" : "gain-neg";
      const splitPill =
        state.dataset === "eedi"
          ? `<span class="tag tag-neutral mono" style="font-size:10px;padding:0 5px;">${escapeHtml(s.split)}</span>`
          : "";
      const matchHint = s.matched_steps
        ? `<div class="mono" style="font-size:10.5px;color:var(--acd);margin-top:3px;">Matched at steps: ${s.matched_steps.slice(0, 5).join(", ")}</div>`
        : "";

      card.innerHTML = `
        <div class="student-item-top">
          <div style="display:flex;align-items:center;gap:6px;">
            <span class="student-uid">UID ${s.uid}</span>
            ${splitPill}
          </div>
          <div style="display:flex;gap:4px;align-items:center;">
            ${s.acd_only_wins > 0 ? `<span class="win-pill">${s.acd_only_wins} wins</span>` : ""}
            ${gain !== null ? `<span class="gain-pill ${gainCls}">${fmtNum(gain, 3, true)}</span>` : ""}
          </div>
        </div>
        <div class="student-item-metrics mono">
          <span>T=${s.seq_len}</span>
          <span>Acc=${fmtPct(s.correct_rate, 0)}</span>
          <span>${escapeHtml(activeMeta.shortName)}=${acdAuc !== null && acdAuc !== undefined ? acdAuc.toFixed(3) : "—"}</span>
          <span>DKT=${dktAuc !== null ? dktAuc.toFixed(3) : "—"}</span>
        </div>
        ${matchHint}
      `;
      card.addEventListener("click", () => {
        const jumpStep = s.matched_steps && s.matched_steps.length ? s.matched_steps[0] : null;
        selectStudent(s.uid, jumpStep);
      });
      frag.appendChild(card);
    });
    listEl.appendChild(frag);
  }

  // ------------------------------------------------------------------
  // Student Trajectory Selection & View Range Management
  // ------------------------------------------------------------------
  async function selectStudent(uid, preferredStep = null) {
    state.activeUid = uid;
    document.querySelectorAll(".student-item").forEach((node) => {
      node.classList.toggle("active", Number(node.dataset.uid) === uid);
    });

    try {
      const traj = await ApiClient.getTrajectory(state.dataset, uid, state.activeModel);
      state.activeTrajectory = traj;

      let initStep = 1;
      if (preferredStep !== null && preferredStep >= 0 && preferredStep < traj.total_steps) {
        initStep = preferredStep;
      } else {
        const bestWin = traj.steps.find((s) => s.acd_beats_all);
        if (bestWin) initStep = bestWin.step;
        else if (traj.total_steps <= 1) initStep = 0;
      }

      populateWindowRangeSelector(traj.total_steps, initStep);
      renderStudentHeader(traj);
      await selectStep(initStep);
    } catch (err) {
      if (err.name === "AbortError") return;
      console.error("Failed to load trajectory:", err);
    }
  }

  function populateWindowRangeSelector(totalSteps, focusStep) {
    const sel = el("traj-window-select");
    sel.innerHTML = "";

    const opts = [];
    if (totalSteps <= 150) {
      opts.push({ label: `Full Sequence (0–${totalSteps - 1})`, range: [0, totalSteps - 1] });
    } else {
      const chunkSize = 120;
      const stepStride = 100;
      for (let start = 0; start < totalSteps; start += stepStride) {
        const end = Math.min(totalSteps - 1, start + chunkSize - 1);
        opts.push({ label: `Steps ${start}–${end}`, range: [start, end] });
        if (end >= totalSteps - 1) break;
      }
      opts.push({ label: `Full Overview (0–${totalSteps - 1})`, range: [0, totalSteps - 1] });
    }

    let chosenIdx = 0;
    opts.forEach((o, i) => {
      const optEl = document.createElement("option");
      optEl.value = `${o.range[0]}:${o.range[1]}`;
      optEl.textContent = o.label;
      sel.appendChild(optEl);
      if (focusStep >= o.range[0] && focusStep <= o.range[1] && chosenIdx === 0 && o.range[1] - o.range[0] < totalSteps - 1) {
        chosenIdx = i;
      }
    });

    if (totalSteps <= 150) chosenIdx = 0;
    sel.selectedIndex = chosenIdx;
    state.viewRange = opts[chosenIdx].range;
  }

  function ensureStepInViewRange(step) {
    const traj = state.activeTrajectory;
    if (!traj) return;
    if (step >= state.viewRange[0] && step <= state.viewRange[1]) return;

    const sel = el("traj-window-select");
    for (let i = 0; i < sel.options.length; i++) {
      const [a, b] = sel.options[i].value.split(":").map(Number);
      if (step >= a && step <= b) {
        sel.selectedIndex = i;
        state.viewRange = [a, b];
        return;
      }
    }
  }

  function renderStudentHeader(traj) {
    const s = traj.summary;
    el("active-student-title").textContent = `Student UID ${traj.uid}`;
    const splitEl = el("active-student-split");
    if (state.dataset === "eedi") {
      splitEl.textContent = s.split.toUpperCase();
      splitEl.classList.remove("hidden");
    } else {
      splitEl.classList.add("hidden");
    }
    el("active-student-length").textContent = `T = ${traj.total_steps} (${s.num_eval} eval)`;

    const faithEl = el("active-student-faith");
    if (typeof s.live_prediction_max_abs_diff === "number") {
      faithEl.textContent = `Exact Fold-0 Sync (Δ=${s.live_prediction_max_abs_diff.toExponential(1)})`;
      faithEl.classList.remove("hidden");
    }

    const models = state.acdModelsByDataset[state.dataset] || [];
    const loadedAcd = models.filter((m) => m.available).map((m) => m.key);
    if (!loadedAcd.includes(state.activeModel)) loadedAcd.unshift(state.activeModel);
    const chipKeys = [...loadedAcd, ...BASELINE_MODEL_KEYS];

    const kpiStrip = el("student-kpi-strip");
    kpiStrip.innerHTML = chipKeys
      .map((mKey) => {
        const meta = MODEL_META[mKey];
        if (!meta) return "";
        const auc = s.auc?.[mKey];
        const acc = s.acc?.[mKey];
        const brier = s.brier?.[mKey];
        if (auc === undefined && acc === undefined) return "";
        return `
          <span class="kpi-chip" style="border-left:3px solid ${meta.color};">
            <b>${escapeHtml(meta.name)}</b>
            <span>AUC ${auc !== null && auc !== undefined ? auc.toFixed(3) : "—"}</span>
            <span>ACC ${fmtPct(acc, 1)}</span>
            <span>Brier ${brier !== null && brier !== undefined ? brier.toFixed(3) : "—"}</span>
          </span>
        `;
      })
      .join("");
  }

  // ------------------------------------------------------------------
  // Step Selection, Evidence Fetching & Async XES3G5M Translation
  // ------------------------------------------------------------------
  async function selectStep(step) {
    const traj = state.activeTrajectory;
    if (!traj) return;
    const bounded = Math.max(0, Math.min(traj.total_steps - 1, Number(step)));
    state.selectedStep = bounded;

    ensureStepInViewRange(bounded);
    el("step-counter-badge").textContent = `Step ${bounded} / ${traj.total_steps - 1}`;

    TrajectoryCharts.render({
      trajectory: traj,
      activeModel: state.activeModel,
      selectedStep: bounded,
      visibleModels: state.visibleModels,
      stepFilter: state.stepFilter,
      viewRange: state.viewRange,
      onSelectStep: selectStep,
    });

    const reqUid = traj.uid;
    const reqStep = bounded;
    const reqModel = state.activeModel;
    try {
      const ev = await ApiClient.getStepEvidence(state.dataset, reqUid, reqStep, reqModel);
      if (state.activeUid !== reqUid || state.selectedStep !== reqStep || state.activeModel !== reqModel) return;
      state.activeEvidence = ev;
      state.translationState = ev.question.translation_cached ? "cached" : "idle";
      renderDeepDivePanels();

      if (state.dataset === "xes3g5m") {
        triggerXesTranslationsIfNeeded(ev);
      }
    } catch (err) {
      if (err.name === "AbortError") return;
      console.error("Failed to fetch step evidence:", err);
    }
  }

  async function triggerXesTranslationsIfNeeded(ev, force = false) {
    const q = ev.question;
    const t3 = ev.tier3_multimodal;

    // Collect top Chinese compound words + raw tokens (up to 35 unique)
    const zhWords = [];
    const seenW = new Set();
    const pushTok = (txt) => {
      if (txt && /[\u4e00-\u9fff]/.test(txt) && !seenW.has(txt)) {
        seenW.add(txt);
        zhWords.push(txt);
      }
    };
    (t3.top_words_q || []).forEach((w) => pushTok(w.text));
    (t3.top_words_s || []).forEach((w) => pushTok(w.text));
    (t3.tokens_q || []).forEach((t) => {
      if (!t.is_special) pushTok(t.word_text || t.text);
    });
    const topZhTokens = zhWords.slice(0, 35);

    const glossMap = t3.token_glosses || q.token_glosses || {};
    const missingGloss = topZhTokens.slice(0, 14).some(
      (t) => !glossMap[t] || glossMap[t].source === "math_lexicon"
    );
    const missingKc = (q.kcs || []).some((kc) => !kc.route_en);

    if (force || !q.translation_cached || (state.ollamaOnline && (missingGloss || missingKc))) {
      state.translationState = "loading";
      renderDeepDivePanels();
      try {
        const res = await ApiClient.translateQuestion(q.qid, topZhTokens, force);
        if (state.activeEvidence && state.activeEvidence.question.qid === q.qid) {
          if (res.status === "ok" && res.question) {
            const prevHist = state.activeEvidence.question.student_kc_history;
            state.activeEvidence.question = { ...res.question, student_kc_history: prevHist };
            // Merge newly returned token_glosses into Tier 3 gloss map
            const newGloss = res.question.token_glosses || {};
            const t3Gloss = state.activeEvidence.tier3_multimodal.token_glosses || {};
            Object.entries(newGloss).forEach(([k, v]) => {
              t3Gloss[k] = { gloss: v, source: "ollama_context" };
              state.tokenGlossCache.set(k, { gloss: v, source: "ollama_context" });
            });
            state.activeEvidence.tier3_multimodal.token_glosses = t3Gloss;
            state.translationState = "cached";
          } else {
            state.translationState = "unavailable";
          }
          renderDeepDivePanels();
        }
      } catch (_) {
        if (state.activeEvidence && state.activeEvidence.question.qid === q.qid) {
          state.translationState = "unavailable";
          renderDeepDivePanels();
        }
      }
    }

    const histMissing = (ev.tier4_history?.top_interactions || [])
      .filter((hi) => hi.question_preview && !hi.question_preview.stem_preview_en)
      .map((hi) => hi.q_id);
    if (histMissing.length > 0) {
      try {
        const batchRes = await ApiClient.translateBatch(histMissing);
        const transMap = batchRes.translations || {};
        if (state.activeEvidence && state.activeEvidence.step === ev.step && state.activeUid === ev.uid) {
          (state.activeEvidence.tier4_history.top_interactions || []).forEach((hi) => {
            const upd = transMap[String(hi.q_id)];
            if (upd) hi.question_preview = upd;
          });
          renderEvidencePanel();
        }
      } catch (_) {}
    }
  }

  function handleRequestTokenGloss(wordText, charText, callback) {
    const cached = state.tokenGlossCache.get(wordText) || state.tokenGlossCache.get(charText);
    if (cached) {
      callback({ [wordText]: cached });
      return;
    }
    clearTimeout(state.pendingGlossTimer);
    state.pendingGlossTimer = setTimeout(async () => {
      const ev = state.activeEvidence;
      if (!ev || state.dataset !== "xes3g5m") return;
      const q = ev.question;
      const reqTerms = [wordText, charText].filter((t) => t && /[\u4e00-\u9fff]/.test(t));
      if (reqTerms.length === 0) return;
      try {
        const res = await ApiClient.translateTokens(
          q.qid,
          reqTerms,
          q.stem_text_zh || "",
          q.stem_text_en || ""
        );
        const gMap = res.glosses || {};
        Object.entries(gMap).forEach(([k, v]) => {
          state.tokenGlossCache.set(k, v);
          if (ev.tier3_multimodal && ev.tier3_multimodal.token_glosses) {
            ev.tier3_multimodal.token_glosses[k] = v;
          }
        });
        callback(gMap);
      } catch (_) {}
    }, 90);
  }

  function renderEvidencePanel() {
    if (!state.activeEvidence) return;
    EvidenceCharts.render({
      dataset: state.dataset,
      activeModel: state.activeModel,
      evidence: state.activeEvidence,
      tier4Head: state.tier4Head,
      tokenDisplayMode: state.tokenDisplayMode,
      runtimeGlossCache: state.tokenGlossCache,
      onSelectStep: selectStep,
      onChangeTier4Head: (hVal) => {
        state.tier4Head = hVal;
        renderEvidencePanel();
      },
      onChangeTokenDisplayMode: (mode) => {
        state.tokenDisplayMode = mode;
        renderEvidencePanel();
      },
      onRequestTokenGloss: handleRequestTokenGloss,
      onRunCounterfactuals: () =>
        ApiClient.getCounterfactuals(
          state.dataset,
          state.activeUid,
          state.selectedStep,
          state.activeModel
        ),
    });
  }

  function renderDeepDivePanels() {
    if (!state.activeEvidence) return;
    QuestionPanel.render({
      dataset: state.dataset,
      activeModel: state.activeModel,
      evidence: state.activeEvidence,
      langMode: state.langMode,
      translationState: state.translationState,
      onChangeLangMode: (mode) => {
        state.langMode = mode;
        renderDeepDivePanels();
      },
      onRetranslate: () => {
        if (state.activeEvidence) triggerXesTranslationsIfNeeded(state.activeEvidence, true);
      },
      onOpenLightbox: openLightbox,
    });
    renderEvidencePanel();
  }

  // ------------------------------------------------------------------
  // Step Jumping Helpers
  // ------------------------------------------------------------------
  function jumpToAdjacentWin(direction) {
    const traj = state.activeTrajectory;
    if (!traj) return;
    const steps = traj.steps;
    const cur = state.selectedStep;
    if (direction > 0) {
      const next = steps.find((s) => s.step > cur && s.acd_beats_all);
      if (next) selectStep(next.step);
    } else {
      for (let i = steps.length - 1; i >= 0; i--) {
        if (steps[i].step < cur && steps[i].acd_beats_all) {
          selectStep(steps[i].step);
          return;
        }
      }
    }
  }

  // ------------------------------------------------------------------
  // Modals: Overview & Image Lightbox
  // ------------------------------------------------------------------
  async function openOverviewModal() {
    const modal = el("overview-modal");
    const body = el("overview-modal-body");
    const sub = el("overview-modal-subtitle");
    modal.classList.remove("hidden");
    body.innerHTML = '<div class="loading-state">Loading Fold-0 stratified benchmark...</div>';

    try {
      const cacheKey = `${state.dataset}:${state.activeModel}`;
      if (!state.overviewCache[cacheKey]) {
        state.overviewCache[cacheKey] = await ApiClient.getOverview(state.dataset, state.activeModel);
      }
      const ov = state.overviewCache[cacheKey];
      sub.textContent = `${ov.display_name} · Fold 0 · Active: ${(MODEL_META[state.activeModel] || MODEL_META.acd_mmkt_v3).name} · ${ov.num_test_students.toLocaleString()} Test Students · ${ov.num_eval_interactions.toLocaleString()} Evaluated Interactions`;

      const gm = ov.global_models || {};
      const psy = ov.psychometrics || {};
      const modelsList = ov.available_acd_models || [];
      const loadedAcd = modelsList.filter((m) => m.available && gm[m.key]).map((m) => m.key);
      if (!loadedAcd.includes(state.activeModel) && gm[state.activeModel]) loadedAcd.unshift(state.activeModel);
      const cardKeys = [...loadedAcd, ...BASELINE_MODEL_KEYS].filter((k) => gm[k]);

      const globalCards = cardKeys
        .map((mKey) => {
          const m = gm[mKey];
          const meta = MODEL_META[mKey];
          return `
            <div class="stat-mini-box" style="border-top:3px solid ${meta.color};padding:10px 12px;">
              <div style="font-weight:700;font-size:13px;margin-bottom:4px;">${escapeHtml(meta.name)}</div>
              <div class="mono" style="font-size:12px;">
                AUC: <b>${m.auc !== null ? m.auc.toFixed(4) : "—"}</b><br/>
                ACC: ${m.acc !== null ? (m.acc * 100).toFixed(2) + "%" : "—"}<br/>
                Brier: ${m.brier !== null ? m.brier.toFixed(4) : "—"} · ECE: ${m.ece !== null ? m.ece.toFixed(4) : "—"}
              </div>
            </div>
          `;
        })
        .join("");

      const pendingV31Note = modelsList
        .filter((m) => !m.available && m.report_ref_metrics)
        .map((m) => {
          const r = m.report_ref_metrics;
          return `<div class="muted mono" style="font-size:11.5px;margin-top:6px;">
            [Pending local checkpoint] <b>${escapeHtml(m.display_name)}</b> Fold-0 validation report ref:
            AUC=${r.auc?.toFixed(4)} · ACC=${r.acc ? (r.acc * 100).toFixed(2) + "%" : "—"} · ECE=${r.ece?.toFixed(4)} · ρ(μ̃, b_IRT)=${r.rho_b_irt_warm?.toFixed(4) || "—"}
          </div>`;
        })
        .join("");

      const tableHeaders = cardKeys.map((k) => `<th>${escapeHtml(MODEL_META[k].shortName)}</th>`).join("");
      const strataRows = (ov.stratified_table || [])
        .map((row) => {
          const cells = cardKeys
            .map((mKey) => {
              const md = row.models[mKey];
              if (!md || md.auc === null || md.auc === undefined) return "<td>—</td>";
              return `<td>${mKey === state.activeModel ? `<b>${md.auc.toFixed(4)}</b>` : md.auc.toFixed(4)}</td>`;
            })
            .join("");
          const acdA = row.models[state.activeModel]?.auc;
          const dktA = row.models.dkt?.auc;
          const delta = acdA !== null && acdA !== undefined && dktA !== null && dktA !== undefined ? acdA - dktA : null;
          const deltaColor = delta === null ? "var(--text-muted)" : delta >= 0 ? "var(--green)" : "var(--red)";
          return `
            <tr>
              <td>${escapeHtml(row.label)}</td>
              <td>${row.count.toLocaleString()}</td>
              ${cells}
              <td style="color:${deltaColor};font-weight:700;">
                ${delta !== null ? fmtNum(delta, 4, true) : "—"}
              </td>
            </tr>
          `;
        })
        .join("");

      const irtMetricsHtml = [
        psy.spearman_rho_b_irt_warm !== undefined ? `<span>2PL-IRT Warm ρ(μ̃, b<sub>IRT</sub>) = <b>${psy.spearman_rho_b_irt_warm.toFixed(4)}</b></span>` : "",
        psy.spearman_rho_b_irt_rare !== undefined ? `<span>Rare (N≤10) ρ = <b>${psy.spearman_rho_b_irt_rare.toFixed(4)}</b></span>` : "",
        psy.spearman_rho_a_irt !== undefined ? `<span>Discrim ρ(a<sub>q</sub>, a<sub>IRT</sub>) = <b>${psy.spearman_rho_a_irt.toFixed(4)}</b></span>` : "",
        psy.a_q_cv !== undefined ? `<span>CV(a<sub>q</sub>) = <b>${psy.a_q_cv.toFixed(4)}</b></span>` : "",
        psy.gate_geom_vs_algebra_cliffs_delta !== undefined ? `<span>Gate Geom vs Alg Cliff's δ = <b>${psy.gate_geom_vs_algebra_cliffs_delta.toFixed(4)}</b></span>` : "",
        psy.epsilon_q_seen_abs_max !== undefined ? `<span>max |ε<sub>q</sub>| (Seen/Unseen) = <b>${psy.epsilon_q_seen_abs_max.toFixed(3)} / ${(psy.epsilon_q_unseen_abs_max || 0).toFixed(3)}</b></span>` : "",
      ].filter(Boolean).join(" · ");

      body.innerHTML = `
        <div class="metric-grid-4" style="grid-template-columns:repeat(auto-fit, minmax(175px, 1fr));margin-bottom:10px;">${globalCards}</div>
        ${pendingV31Note}
        <div class="sub-block" style="margin:12px 0;">
          <div class="sub-block-title"><span>${escapeHtml((MODEL_META[state.activeModel] || MODEL_META.acd_mmkt_v3).name)} Psychometric Verification (Fold 0)</span></div>
          <div style="display:flex;gap:12px;flex-wrap:wrap;font-size:12px;" class="mono">
            <span>IRT Decision Faithfulness: <b>${(psy.decision_faithfulness_pct || 100).toFixed(2)}%</b></span>
            <span>Query-Decoupled: <b>${psy.query_decoupled ? "Yes (dθ/dμ̃ ≡ 0)" : "No (v3)"}</b></span>
            <span>Emp Error (${psy.active_items_count} items): r = <b>${(psy.pearson_r_mu_q || 0).toFixed(4)}</b> · ρ = <b>${(psy.spearman_rho_tilde_mu || 0).toFixed(4)}</b></span>
            <span>Ebbinghaus θ̄ = <b>${(psy.mean_theta_decay || 0).toFixed(4)}</b></span>
          </div>
          ${irtMetricsHtml ? `<div style="margin-top:6px;font-size:12px;" class="mono">${irtMetricsHtml}</div>` : ""}
        </div>
        <div class="sub-block" style="margin-bottom:12px;">
          <div class="sub-block-title"><span>Architectural Evolution: ACD-MMKTv3 → ACD-MMKTv3.1</span></div>
          <div style="font-size:12px;color:var(--text-secondary);line-height:1.55;">
            <b>C5:</b> 2-Layer HGNN → 1-Layer Pairwise Co-Occurrence GCN (or 0-Layer Semantic) ·
            <b>C6:</b> 3-Term LLTM → 4-Term LLTM-R (+ε<sub>q</sub> seen-only) ·
            <b>C8:</b> Removed formal 1D Gram-Schmidt ·
            <b>C10:</b> Legacy step-dominated decay → Pairwise real-time per-head Ebbinghaus + η<sub>first</sub>/η<sub>batch</sub> ·
            <b>C12:</b> Query-decoupled x<sub>query</sub>=c<sub>C</sub>+d<sub>q</sub> (0% monotonicity violation) ·
            <b>C13:</b> CTT BCE → Interaction-weighted 2PL-IRT MSE (L<sub>D</sub><sup>IRT-IW</sup>).
          </div>
        </div>
        <div class="sub-block">
          <div class="sub-block-title"><span>Stratified Fold-0 ROC-AUC Comparison Across Pedagogical &amp; Multimodal Slices</span></div>
          <table class="overview-table">
            <thead>
              <tr>
                <th>Evaluation Stratum</th>
                <th>Samples</th>
                ${tableHeaders}
                <th>Δ vs DKT</th>
              </tr>
            </thead>
            <tbody>${strataRows}</tbody>
          </table>
        </div>
      `;
    } catch (err) {
      body.innerHTML = `<div class="loading-state">Failed to load overview: ${escapeHtml(err.message)}</div>`;
    }
  }

  function openLightbox(imgUrl, title) {
    el("lightbox-img").src = imgUrl;
    el("lightbox-title").textContent = title;
    el("lightbox-modal").classList.remove("hidden");
  }

  // ------------------------------------------------------------------
  // Event Listeners
  // ------------------------------------------------------------------
  function bindGlobalEvents() {
    el("btn-toggle-sidebar").addEventListener("click", () => {
      el("sidebar").classList.toggle("collapsed");
      setTimeout(() => {
        if (state.activeTrajectory) {
          TrajectoryCharts.render({
            trajectory: state.activeTrajectory,
            activeModel: state.activeModel,
            selectedStep: state.selectedStep,
            visibleModels: state.visibleModels,
            stepFilter: state.stepFilter,
            viewRange: state.viewRange,
            onSelectStep: selectStep,
          });
        }
      }, 220);
    });

    document.querySelectorAll(".ds-tab").forEach((btn) => {
      btn.addEventListener("click", () => {
        if (btn.dataset.dataset !== state.dataset) {
          switchDataset(btn.dataset.dataset, true);
        }
      });
    });

    const reloadBtn = el("btn-reload-models");
    if (reloadBtn) {
      reloadBtn.addEventListener("click", () => scanForCheckpoints(null));
    }

    let searchTimer = null;
    const searchInput = el("student-search-input");
    const clearBtn = el("btn-clear-search");
    searchInput.addEventListener("input", () => {
      const val = searchInput.value.trim();
      clearBtn.classList.toggle("hidden", !val);
      clearTimeout(searchTimer);
      searchTimer = setTimeout(() => {
        state.sidebarParams.search = val;
        state.sidebarParams.offset = 0;
        loadStudentList(false);
      }, 260);
    });
    clearBtn.addEventListener("click", () => {
      searchInput.value = "";
      clearBtn.classList.add("hidden");
      state.sidebarParams.search = "";
      state.sidebarParams.offset = 0;
      loadStudentList(false);
    });

    el("preset-select").addEventListener("change", (e) => {
      state.sidebarParams.preset = e.target.value;
      state.sidebarParams.offset = 0;
      loadStudentList(true);
    });
    el("split-select").addEventListener("change", (e) => {
      state.sidebarParams.split = e.target.value;
      state.sidebarParams.offset = 0;
      loadStudentList(true);
    });
    el("sort-select").addEventListener("change", (e) => {
      state.sidebarParams.sort_by = e.target.value;
      state.sidebarParams.offset = 0;
      loadStudentList(true);
    });

    el("btn-prev-page").addEventListener("click", () => {
      state.sidebarParams.offset = Math.max(0, state.sidebarParams.offset - state.sidebarParams.limit);
      loadStudentList(false);
    });
    el("btn-next-page").addEventListener("click", () => {
      state.sidebarParams.offset += state.sidebarParams.limit;
      loadStudentList(false);
    });

    el("step-filter-pills").querySelectorAll(".pill-btn").forEach((btn) => {
      btn.addEventListener("click", () => {
        el("step-filter-pills").querySelectorAll(".pill-btn").forEach((b) => b.classList.remove("active"));
        btn.classList.add("active");
        state.stepFilter = btn.dataset.filter;
        if (state.activeTrajectory) {
          TrajectoryCharts.render({
            trajectory: state.activeTrajectory,
            activeModel: state.activeModel,
            selectedStep: state.selectedStep,
            visibleModels: state.visibleModels,
            stepFilter: state.stepFilter,
            viewRange: state.viewRange,
            onSelectStep: selectStep,
          });
        }
      });
    });

    el("traj-window-select").addEventListener("change", (e) => {
      const [a, b] = e.target.value.split(":").map(Number);
      state.viewRange = [a, b];
      if (state.activeTrajectory) {
        TrajectoryCharts.render({
          trajectory: state.activeTrajectory,
          activeModel: state.activeModel,
          selectedStep: state.selectedStep,
          visibleModels: state.visibleModels,
          stepFilter: state.stepFilter,
          viewRange: state.viewRange,
          onSelectStep: selectStep,
        });
      }
    });

    el("btn-prev-step").addEventListener("click", () => selectStep(state.selectedStep - 1));
    el("btn-next-step").addEventListener("click", () => selectStep(state.selectedStep + 1));
    el("btn-prev-win").addEventListener("click", () => jumpToAdjacentWin(-1));
    el("btn-next-win").addEventListener("click", () => jumpToAdjacentWin(1));

    document.addEventListener("keydown", (ev) => {
      const tag = (ev.target && ev.target.tagName) || "";
      if (tag === "INPUT" || tag === "SELECT" || tag === "TEXTAREA") return;
      if (ev.key === "Escape") {
        el("overview-modal").classList.add("hidden");
        el("lightbox-modal").classList.add("hidden");
        el("checkpoint-guide-modal").classList.add("hidden");
        return;
      }
      if (ev.key === "ArrowLeft") {
        ev.preventDefault();
        selectStep(state.selectedStep - 1);
      } else if (ev.key === "ArrowRight") {
        ev.preventDefault();
        selectStep(state.selectedStep + 1);
      } else if (ev.key === "j" || ev.key === "J") {
        jumpToAdjacentWin(-1);
      } else if (ev.key === "k" || ev.key === "K") {
        jumpToAdjacentWin(1);
      }
    });

    el("btn-open-overview").addEventListener("click", openOverviewModal);
    el("btn-close-overview").addEventListener("click", () => el("overview-modal").classList.add("hidden"));
    el("overview-modal").addEventListener("click", (e) => {
      if (e.target === el("overview-modal")) el("overview-modal").classList.add("hidden");
    });

    el("btn-close-ckpt-guide").addEventListener("click", () => el("checkpoint-guide-modal").classList.add("hidden"));
    el("checkpoint-guide-modal").addEventListener("click", (e) => {
      if (e.target === el("checkpoint-guide-modal")) el("checkpoint-guide-modal").classList.add("hidden");
    });

    el("btn-close-lightbox").addEventListener("click", () => el("lightbox-modal").classList.add("hidden"));
    el("lightbox-modal").addEventListener("click", (e) => {
      if (e.target === el("lightbox-modal")) el("lightbox-modal").classList.add("hidden");
    });

    let resizeTimer = null;
    window.addEventListener("resize", () => {
      clearTimeout(resizeTimer);
      resizeTimer = setTimeout(() => {
        if (state.activeTrajectory) {
          TrajectoryCharts.render({
            trajectory: state.activeTrajectory,
            activeModel: state.activeModel,
            selectedStep: state.selectedStep,
            visibleModels: state.visibleModels,
            stepFilter: state.stepFilter,
            viewRange: state.viewRange,
            onSelectStep: selectStep,
          });
        }
        if (state.activeEvidence) renderDeepDivePanels();
      }, 180);
    });
  }

  document.addEventListener("DOMContentLoaded", init);
})();
