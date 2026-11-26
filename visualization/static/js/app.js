/**
 * Main Application Controller for ACD-MMKTv3 Evidence & Inference Explorer (Fold 0).
 *
 * Coordinates:
 * - Dataset isolation & hash routing (#eedi / #xes3g5m).
 * - Sidebar student search (UID or Question ID), preset filtering, and pagination.
 * - Multi-model trajectory scrubbing, range zooming, and keyboard shortcuts.
 * - Live 4-tier evidence rendering and asynchronous XES3G5M Ollama translation.
 * - Fold-0 Benchmark & Stratification Overview modal + Diagram Lightbox.
 */

(() => {
  const state = {
    dataset: "eedi",
    datasetsCatalog: null,
    overviewCache: {},
    ollamaOnline: false,
    langMode: "bilingual",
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
    pendingJumpQidSteps: null,
  };

  function el(id) {
    return document.getElementById(id);
  }

  // ------------------------------------------------------------------
  // Initialization & Health / Catalog Loading
  // ------------------------------------------------------------------
  async function init() {
    const hash = (window.location.hash || "").replace("#", "").toLowerCase();
    if (hash === "xes3g5m" || hash === "eedi") {
      state.dataset = hash;
    }

    bindGlobalEvents();
    // Render static KaTeX expressions present in the initial DOM shell (e.g. Track headers)
    renderMath(document.body);

    try {
      const [health, catalog] = await Promise.all([
        ApiClient.getHealth(),
        ApiClient.getDatasets(),
      ]);
      state.datasetsCatalog = catalog;
      updateOllamaStatus(health.ollama);
      updateDatasetTabs(catalog.datasets || []);
    } catch (err) {
      console.error("Failed to fetch startup catalog:", err);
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
      txt.textContent = "Translator offline (cached EN only)";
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

  async function switchDataset(datasetKey, updateHash = true) {
    state.dataset = datasetKey;
    if (updateHash) {
      window.location.hash = `#${datasetKey}`;
    }

    document.querySelectorAll(".ds-tab").forEach((btn) => {
      const active = btn.dataset.dataset === datasetKey;
      btn.classList.toggle("active", active);
      btn.setAttribute("aria-selected", active ? "true" : "false");
    });

    // Dataset-specific filter controls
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
      const data = await ApiClient.getStudents(state.dataset, state.sidebarParams);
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
    data.items.forEach((s) => {
      const card = document.createElement("div");
      card.className = `student-item${s.uid === state.activeUid ? " active" : ""}`;
      card.dataset.uid = String(s.uid);

      const acdAuc = s.auc?.acd_mmkt_v3;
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
          <span>ACD=${acdAuc !== null ? acdAuc.toFixed(3) : "—"}</span>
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
      const traj = await ApiClient.getTrajectory(state.dataset, uid);
      state.activeTrajectory = traj;

      // Pick best initial step: preferredStep -> first acd_beats_all step -> step 1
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

    const kpiStrip = el("student-kpi-strip");
    kpiStrip.innerHTML = ["acd_mmkt_v3", "dkt", "dkvmn", "sakt"]
      .map((mKey) => {
        const meta = MODEL_META[mKey];
        const auc = s.auc?.[mKey];
        const acc = s.acc?.[mKey];
        const brier = s.brier?.[mKey];
        return `
          <span class="kpi-chip" style="border-left:3px solid ${meta.color};">
            <b>${meta.name}</b>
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
      selectedStep: bounded,
      visibleModels: state.visibleModels,
      stepFilter: state.stepFilter,
      viewRange: state.viewRange,
      onSelectStep: selectStep,
    });

    const reqUid = traj.uid;
    const reqStep = bounded;
    try {
      const ev = await ApiClient.getStepEvidence(state.dataset, reqUid, reqStep);
      if (state.activeUid !== reqUid || state.selectedStep !== reqStep) return;
      state.activeEvidence = ev;
      state.translationState = ev.question.translation_cached ? "cached" : "idle";
      renderDeepDivePanels();

      // Trigger async Chinese -> English translation on XES3G5M if needed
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
    const topZhTokens = [
      ...(t3.top_words_q || []).map((w) => w.text),
      ...(t3.top_words_s || []).map((w) => w.text),
    ];
    const glossMap = q.token_glosses || {};
    const missingGloss = topZhTokens.some(
      (t) => /[\u4e00-\u9fff]/.test(t) && !glossMap[t]
    );
    const missingKc = (q.kcs || []).some((kc) => !kc.route_en);

    if (force || !q.translation_cached || missingGloss || missingKc) {
      state.translationState = "loading";
      renderDeepDivePanels();
      try {
        const res = await ApiClient.translateQuestion(q.qid, topZhTokens, force);
        if (
          state.activeEvidence &&
          state.activeEvidence.question.qid === q.qid
        ) {
          if (res.status === "ok" && res.question) {
            // Merge updated bilingual fields + student KC history
            const prevHist = state.activeEvidence.question.student_kc_history;
            state.activeEvidence.question = { ...res.question, student_kc_history: prevHist };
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

    // Batch translate top-K history previews missing English text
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
          EvidenceCharts.render({
            dataset: state.dataset,
            evidence: state.activeEvidence,
            onSelectStep: selectStep,
          });
        }
      } catch (_) {}
    }
  }

  function renderDeepDivePanels() {
    if (!state.activeEvidence) return;
    QuestionPanel.render({
      dataset: state.dataset,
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
    EvidenceCharts.render({
      dataset: state.dataset,
      evidence: state.activeEvidence,
      onSelectStep: selectStep,
    });
  }

  // ------------------------------------------------------------------
  // Step Jumping Helpers (Prev/Next & Win Navigation)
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
      if (!state.overviewCache[state.dataset]) {
        state.overviewCache[state.dataset] = await ApiClient.getOverview(state.dataset);
      }
      const ov = state.overviewCache[state.dataset];
      sub.textContent = `${ov.display_name} · Fold 0 · ${ov.num_test_students.toLocaleString()} Test Students · ${ov.num_eval_interactions.toLocaleString()} Evaluated Interactions`;

      const gm = ov.global_models;
      const psy = ov.psychometrics;
      const globalCards = ["acd_mmkt_v3", "dkt", "dkvmn", "sakt"]
        .map((mKey) => {
          const m = gm[mKey];
          const meta = MODEL_META[mKey];
          return `
            <div class="stat-mini-box" style="border-top:3px solid ${meta.color};padding:10px 12px;">
              <div style="font-weight:700;font-size:13px;margin-bottom:4px;">${meta.name}</div>
              <div class="mono" style="font-size:12px;">
                AUC: <b>${m.auc.toFixed(4)}</b><br/>
                ACC: ${(m.acc * 100).toFixed(2)}%<br/>
                Brier: ${m.brier.toFixed(4)} · ECE: ${m.ece.toFixed(4)}
              </div>
            </div>
          `;
        })
        .join("");

      const strataRows = (ov.stratified_table || [])
        .map((row) => {
          const cells = ["acd_mmkt_v3", "dkt", "dkvmn", "sakt"]
            .map((mKey) => {
              const md = row.models[mKey];
              if (!md || md.auc === null) return "<td>—</td>";
              return `<td>${mKey === "acd_mmkt_v3" ? `<b>${md.auc.toFixed(4)}</b>` : md.auc.toFixed(4)}</td>`;
            })
            .join("");
          const acdA = row.models.acd_mmkt_v3?.auc;
          const dktA = row.models.dkt?.auc;
          const delta = acdA !== null && dktA !== null ? acdA - dktA : null;
          return `
            <tr>
              <td>${escapeHtml(row.label)}</td>
              <td>${row.count.toLocaleString()}</td>
              ${cells}
              <td style="color:${delta >= 0 ? "var(--green)" : "var(--red)"};font-weight:700;">
                ${delta !== null ? fmtNum(delta, 4, true) : "—"}
              </td>
            </tr>
          `;
        })
        .join("");

      body.innerHTML = `
        <div class="metric-grid-4" style="margin-bottom:14px;">${globalCards}</div>
        <div class="sub-block" style="margin-bottom:14px;">
          <div class="sub-block-title"><span>ACD-MMKTv3 Psychometric Verification (Fold 0)</span></div>
          <div style="display:flex;gap:14px;flex-wrap:wrap;font-size:12.5px;" class="mono">
            <span>IRT Decision Faithfulness: <b>${psy.decision_faithfulness_pct.toFixed(2)}%</b></span>
            <span>Difficulty vs. Error Rate (${psy.active_items_count} items): Pearson r = <b>${psy.pearson_r_mu_q.toFixed(4)}</b> · Spearman ρ = <b>${psy.spearman_rho_tilde_mu.toFixed(4)}</b></span>
            <span>Ebbinghaus Decay θ̄ = <b>${psy.mean_theta_decay.toFixed(4)}</b></span>
          </div>
        </div>
        <div class="sub-block">
          <div class="sub-block-title"><span>Stratified Fold-0 ROC-AUC Comparison Across Pedagogical &amp; Multimodal Slices</span></div>
          <table class="overview-table">
            <thead>
              <tr>
                <th>Evaluation Stratum</th>
                <th>Samples</th>
                <th>ACD-MMKTv3</th>
                <th>DKT</th>
                <th>DKVMN</th>
                <th>SAKT</th>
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

    // Search input with debounce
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

    // Model legend toggles
    el("model-legend-toggles").querySelectorAll("input[type=checkbox]").forEach((chk) => {
      chk.addEventListener("change", () => {
        const mKey = chk.dataset.model;
        if (chk.checked) state.visibleModels.add(mKey);
        else state.visibleModels.delete(mKey);
        if (state.activeTrajectory) {
          TrajectoryCharts.render({
            trajectory: state.activeTrajectory,
            selectedStep: state.selectedStep,
            visibleModels: state.visibleModels,
            stepFilter: state.stepFilter,
            viewRange: state.viewRange,
            onSelectStep: selectStep,
          });
        }
      });
    });

    // Step filter pills
    el("step-filter-pills").querySelectorAll(".pill-btn").forEach((btn) => {
      btn.addEventListener("click", () => {
        el("step-filter-pills").querySelectorAll(".pill-btn").forEach((b) => b.classList.remove("active"));
        btn.classList.add("active");
        state.stepFilter = btn.dataset.filter;
        if (state.activeTrajectory) {
          TrajectoryCharts.render({
            trajectory: state.activeTrajectory,
            selectedStep: state.selectedStep,
            visibleModels: state.visibleModels,
            stepFilter: state.stepFilter,
            viewRange: state.viewRange,
            onSelectStep: selectStep,
          });
        }
      });
    });

    // Trajectory window zoom selector
    el("traj-window-select").addEventListener("change", (e) => {
      const [a, b] = e.target.value.split(":").map(Number);
      state.viewRange = [a, b];
      if (state.activeTrajectory) {
        TrajectoryCharts.render({
          trajectory: state.activeTrajectory,
          selectedStep: state.selectedStep,
          visibleModels: state.visibleModels,
          stepFilter: state.stepFilter,
          viewRange: state.viewRange,
          onSelectStep: selectStep,
        });
      }
    });

    // Step navigation
    el("btn-prev-step").addEventListener("click", () => selectStep(state.selectedStep - 1));
    el("btn-next-step").addEventListener("click", () => selectStep(state.selectedStep + 1));
    el("btn-prev-win").addEventListener("click", () => jumpToAdjacentWin(-1));
    el("btn-next-win").addEventListener("click", () => jumpToAdjacentWin(1));

    // Keyboard shortcuts
    document.addEventListener("keydown", (ev) => {
      const tag = (ev.target && ev.target.tagName) || "";
      if (tag === "INPUT" || tag === "SELECT" || tag === "TEXTAREA") return;
      if (ev.key === "Escape") {
        el("overview-modal").classList.add("hidden");
        el("lightbox-modal").classList.add("hidden");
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

    // Modals
    el("btn-open-overview").addEventListener("click", openOverviewModal);
    el("btn-close-overview").addEventListener("click", () => el("overview-modal").classList.add("hidden"));
    el("overview-modal").addEventListener("click", (e) => {
      if (e.target === el("overview-modal")) el("overview-modal").classList.add("hidden");
    });

    el("btn-close-lightbox").addEventListener("click", () => el("lightbox-modal").classList.add("hidden"));
    el("lightbox-modal").addEventListener("click", (e) => {
      if (e.target === el("lightbox-modal")) el("lightbox-modal").classList.add("hidden");
    });

    // Responsive SVG re-render on resize
    let resizeTimer = null;
    window.addEventListener("resize", () => {
      clearTimeout(resizeTimer);
      resizeTimer = setTimeout(() => {
        if (state.activeTrajectory) {
          TrajectoryCharts.render({
            trajectory: state.activeTrajectory,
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
