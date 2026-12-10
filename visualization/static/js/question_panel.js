/**
 * Question, Knowledge Concept, Solution, and Multi-Model Prediction Inspector Panel.
 *
 * Renders complete pedagogical context for the selected step t:
 * - Step t multi-model comparison table (Active ACD model + Peer ACD models + DKT, DKVMN, SAKT).
 * - Full Knowledge Concept hierarchy & student's prior KC accuracy.
 * - Question stem, options, official answer, diagrams (with lightbox zoom & clickable [IMG_k] tags).
 * - Eedi post-response diagnostic observation (chosen option, misconception trap, confidence).
 * - XES3G5M bilingual (English + Chinese) display with async Ollama translation fallback.
 * - Complete step-by-step solution analysis (text + solution images on XES3G5M).
 */

const QuestionPanel = (() => {
  function formatMathText(text) {
    if (text === null || text === undefined) return "";
    const raw = String(text);
    const hasDelimiters = raw.includes("$") || raw.includes("\\(") || raw.includes("\\[");
    const bareCmdCheck = /\\(?:frac|sqrt|times|div|pm|mp|pi|le|leq|ge|geq|neq|approx|angle|triangle|cdot|overline|sin|cos|tan|circ|infty|theta|alpha|beta|gamma)\b/;
    if (hasDelimiters || !bareCmdCheck.test(raw)) {
      return escapeHtml(raw);
    }

    const braceGroup = "\\{(?:[^{}]|\\{[^{}]*\\})*\\}";
    const bareTexRegex = new RegExp(
      `(?:\\\\frac\\s*${braceGroup}\\s*${braceGroup}|\\\\(?:sqrt|overline)\\s*(?:\\[[^\\]]*\\]\\s*)?${braceGroup}|\\\\(?:frac|sqrt|times|div|pm|mp|pi|le|leq|ge|geq|neq|approx|angle|triangle|cdot|overline|sin|cos|tan|circ|infty|theta|alpha|beta|gamma)\\b)(?:\\s*\\^(?:${braceGroup}|[a-zA-Z0-9]+))?`,
      "g"
    );
    const wrapped = raw.replace(bareTexRegex, (m) => `$${m}$`);
    return escapeHtml(wrapped);
  }

  function formatInlineWithXesImages(text, imageUrls, imgFiles, qid, labelPrefix = "Diagram") {
    let html = escapeHtml(text || "");
    if (!imageUrls || imageUrls.length === 0) return html;
    html = html.replace(/\[IMG_(\d+)\]/g, (_, idxStr) => {
      const idx = Number(idxStr);
      const url = imageUrls[idx] || imageUrls[0];
      const fname = (imgFiles && imgFiles[idx]) || `img_${idx}`;
      return `<button type="button" class="tag tag-blue mono img-tag-btn" data-zoom-url="${escapeHtml(url)}" data-zoom-title="XES3G5M ${labelPrefix} Q_${qid} [IMG_${idx}]" style="margin:0 3px;">[IMG_${idx}: ${escapeHtml(fname)}]</button>`;
    });
    return html;
  }

  function renderModelComparisonTable(tier1, activeModel) {
    const preds = tier1.baseline_preds || {};
    const r = tier1.ground_truth;

    // Order: active ACD model first, then any loaded peer ACD models, then DKT/DKVMN/SAKT
    const peerAcd = ACD_MODEL_KEYS.filter(
      (k) => k !== activeModel && preds[k] !== undefined
    );
    const orderedKeys = [activeModel, ...peerAcd, ...BASELINE_MODEL_KEYS];

    const rows = orderedKeys.map((mKey) => {
      const meta = MODEL_META[mKey] || { name: mKey, color: "#64748b" };
      const isActive = mKey === activeModel;
      const isAcd = ACD_MODEL_KEYS.includes(mKey);
      const p = preds[mKey];

      if (p === null || p === undefined) {
        return `
          <tr class="${isActive ? "row-acd" : ""}">
            <td>
              <span class="legend-inline-dot" style="background:${meta.color}"></span>
              <b>${escapeHtml(meta.name)}</b>
              ${isActive ? '<span class="tag tag-blue" style="margin-left:4px;font-size:9.5px;padding:0 5px;">Active</span>' : ""}
            </td>
            <td class="mono">${isActive ? fmtNum(tier1.p_hat_live, 4) : "—"}</td>
            <td class="mono muted">—</td>
            <td><span class="tag tag-neutral">${isAcd ? "t=0 prior" : "Not eval (t=0)"}</span></td>
          </tr>
        `;
      }
      const predLabel = p >= 0.5 ? 1 : 0;
      const correct = predLabel === r;
      const absErr = Math.abs(r - p);
      return `
        <tr class="${isActive ? "row-acd" : ""}">
          <td>
            <span class="legend-inline-dot" style="background:${meta.color}"></span>
            <b>${escapeHtml(meta.name)}</b>
            ${isActive ? '<span class="tag tag-blue" style="margin-left:4px;font-size:9.5px;padding:0 5px;">Active</span>' : ""}
          </td>
          <td class="mono"><b>${fmtNum(p, 4)}</b></td>
          <td class="mono">${fmtNum(absErr, 4)}</td>
          <td>
            <span class="tag ${correct ? "tag-emerald" : "tag-red"}">
              ${predLabel === 1 ? "Pred 1" : "Pred 0"} · ${correct ? "✓ Match" : "✗ Error"}
            </span>
          </td>
        </tr>
      `;
    });

    return `
      <div class="sub-block">
        <div class="sub-block-title">
          <span>Step Prediction Comparison vs. Ground Truth</span>
          <span class="tag ${r === 1 ? "tag-emerald" : "tag-red"}">Ground Truth r<sub>t</sub> = ${r} (${r === 1 ? "Correct" : "Incorrect"})</span>
        </div>
        <table class="model-comp-table">
          <thead>
            <tr>
              <th>Model (Fold 0)</th>
              <th>P(r<sub>t</sub> = 1)</th>
              <th>|r<sub>t</sub> − p̂<sub>t</sub>|</th>
              <th>Decision (τ = 0.5)</th>
            </tr>
          </thead>
          <tbody>${rows.join("")}</tbody>
        </table>
      </div>
    `;
  }

  function renderKcSection(q, dataset) {
    const kcs = q.kcs || [];
    const kh = q.student_kc_history || {};
    const kcHistBadge =
      kh.encounters_before_step > 0
        ? `<span class="tag tag-blue mono">Prior KC Encounters: ${kh.encounters_before_step} (${kh.correct_before_step}/${kh.encounters_before_step} = ${fmtPct(kh.accuracy_before_step)})</span>`
        : `<span class="tag tag-amber">First Encounter with KC(s) in Test Seq</span>`;

    const routesHtml = kcs
      .map((kc) => {
        if (dataset === "xes3g5m") {
          const enLine = kc.route_en
            ? `<div class="kc-route-en">${escapeHtml(kc.route_en)}</div>`
            : `<div class="kc-route-en muted">English KC translation pending...</div>`;
          const zhLine = `<div class="kc-route-zh">KC_${kc.kc_id} · ${escapeHtml(kc.route_zh || kc.route)}</div>`;
          return `<div class="kc-route-pill">${enLine}${zhLine}</div>`;
        }
        return `
          <div class="kc-route-pill">
            <div class="kc-route-en">KC_${kc.kc_id} · ${escapeHtml(kc.route || kc.name)}</div>
          </div>
        `;
      })
      .join("");

    return `
      <div class="sub-block">
        <div class="sub-block-title">
          <span>Knowledge Concept Hierarchy (${kcs.length})</span>
          ${kcHistBadge}
        </div>
        <div class="kc-tree-list">${routesHtml || '<div class="muted">No KC metadata</div>'}</div>
      </div>
    `;
  }

  function renderEediQuestionBody(q) {
    const diag = q.student_response_diag || null;
    const optsHtml = (q.options || [])
      .map((opt) => {
        const isChosen = diag && diag.chosen_idx === opt.idx;
        let cls = "option-card";
        if (opt.is_correct) cls += " opt-correct";
        else if (isChosen) cls += " opt-chosen-wrong";

        const badges = [];
        if (opt.is_correct) badges.push('<span class="tag tag-emerald">Official Key</span>');
        if (isChosen) badges.push(`<span class="tag ${opt.is_correct ? "tag-blue" : "tag-red"}">Student Chose</span>`);
        if (opt.is_dominant_distractor) badges.push('<span class="tag tag-amber">Dominant Distractor</span>');

        return `
          <div class="${cls}">
            <span class="option-key">${escapeHtml(opt.key)}</span>
            <div style="flex:1;min-width:0;">
              <div>${formatMathText(opt.text)}</div>
              ${badges.length ? `<div style="margin-top:4px;display:flex;gap:4px;flex-wrap:wrap;">${badges.join("")}</div>` : ""}
            </div>
          </div>
        `;
      })
      .join("");

    let diagHtml = "";
    if (diag) {
      diagHtml = `
        <div style="margin-top:8px;padding:7px 10px;border-radius:7px;background:#f8fafc;border:1px dashed var(--border-strong);font-size:11.5px;display:flex;gap:6px;flex-wrap:wrap;align-items:center;">
          <span class="muted"><b>Post-Response Observation</b> (not used at step t):</span>
          <span class="tag tag-neutral mono">Selected ${escapeHtml(diag.chosen_letter)}</span>
          ${diag.has_conf ? `<span class="tag tag-neutral mono">Confidence: ${diag.conf_pct}%</span>` : ""}
          ${diag.is_dom_misconception ? '<span class="tag tag-amber">Dominant Misconception Trap</span>' : ""}
          ${diag.is_overconfident_error ? '<span class="tag tag-red">Overconfident Error</span>' : ""}
        </div>
      `;
    }

    const expertHtml = (q.task3_expert_pairs || []).length
      ? `<div style="margin-top:8px;font-size:11.5px;" class="muted">
          Task 3 Expert Pairs (${q.task3_expert_pairs.length}): ${q.task3_expert_pairs
            .map(
              (ep) =>
                `<span class="tag ${ep.preferred_this ? "tag-emerald" : "tag-neutral"}">${ep.split}: vs Q_${ep.other_qid} (${ep.preferred_this ? "Preferred" : "Not preferred"} ${ep.left_votes}:${ep.right_votes})</span>`
            )
            .join(" ")}
         </div>`
      : "";

    return `
      <div class="sub-block">
        <div class="sub-block-title">
          <span>Question Stem &amp; Options (Eedi Slide Q_${q.qid}${q.is_duplicate ? ` ≡ Q_${q.rep_qid}` : ""})</span>
          <span class="tag tag-neutral mono">Layout: ${escapeHtml(q.layout_type)} · ${q.calculator_allowed ? "Calc OK" : "No Calc"}</span>
        </div>
        <div class="stem-box">
          <div>${formatMathText(q.stem_text)}</div>
          ${q.stem_visual_summary ? `<div class="muted" style="font-size:11.5px;margin-top:5px;"><i>Visual summary:</i> ${escapeHtml(q.stem_visual_summary)}</div>` : ""}
          <div class="options-list">${optsHtml}</div>
          ${diagHtml}
          <div class="diagram-strip">
            <div class="diagram-thumb" data-zoom-url="${escapeHtml(q.raw_image_url)}" data-zoom-title="Eedi Original Slide Q_${q.qid}">
              <img src="${escapeHtml(q.raw_image_url)}" alt="Eedi slide Q_${q.qid}" loading="lazy" />
              <div class="diagram-caption">Original Eedi Slide (click to zoom)</div>
            </div>
          </div>
          ${expertHtml}
        </div>
      </div>

      <div class="sub-block">
        <div class="sub-block-title">
          <span>Answer-Anchored Solution &amp; Misconception Analysis ($T_s$)</span>
          <span class="tag tag-emerald mono">Correct Key: ${escapeHtml(q.correct_letter)}</span>
        </div>
        <div class="solution-box">
          <div><b>Solution Steps:</b> ${formatMathText(q.solution_steps || "No solution steps available.")}</div>
          ${q.misconceptions ? `<div style="margin-top:8px;color:var(--text-secondary);"><b>Common Misconceptions:</b> ${formatMathText(q.misconceptions)}</div>` : ""}
        </div>
      </div>
    `;
  }

  function renderXesQuestionBody(q, langMode, translationState) {
    const showEn = langMode === "bilingual" || langMode === "en";
    const showZh = langMode === "bilingual" || langMode === "zh";

    let statusBadge = "";
    if (translationState === "loading") {
      statusBadge = '<span class="tag tag-blue">Translating ZH → EN via local Ollama...</span>';
    } else if (translationState === "unavailable") {
      statusBadge = '<span class="tag tag-amber">Ollama offline — showing original ZH</span>';
    } else if (q.translation_cached) {
      statusBadge = `<span class="tag tag-emerald">EN Ready (${escapeHtml(q.translation_provider || "cached")})</span>`;
    }

    const stemEnBlock = showEn
      ? `<div><span class="lang-badge">EN</span>${
          q.stem_text_en
            ? formatInlineWithXesImages(q.stem_text_en, q.stem_image_urls, q.stem_image_files, q.qid, "Stem Diagram")
            : '<span class="muted"><i>English translation loading...</i></span>'
        }</div>`
      : "";
    const stemZhBlock = showZh
      ? `<div><span class="lang-badge">ZH</span>${formatInlineWithXesImages(
          q.stem_text_zh,
          q.stem_image_urls,
          q.stem_image_files,
          q.qid,
          "Stem Diagram"
        )}</div>`
      : "";

    let optionsBlock = "";
    if (q.options && q.options.length > 0) {
      const optCards = q.options
        .map((opt) => {
          const enPart = showEn && opt.text_en ? `<div><span class="lang-badge">EN</span>${escapeHtml(opt.text_en)}</div>` : "";
          const zhPart = showZh ? `<div class="${enPart ? "muted" : ""}"><span class="lang-badge">ZH</span>${escapeHtml(opt.text_zh)}</div>` : "";
          return `
            <div class="option-card ${opt.is_correct ? "opt-correct" : ""}">
              <span class="option-key">${escapeHtml(opt.key)}</span>
              <div style="flex:1;min-width:0;">${enPart}${zhPart}</div>
            </div>
          `;
        })
        .join("");
      optionsBlock = `<div class="options-list">${optCards}</div>`;
    }

    const stemImgsHtml = (q.stem_image_urls || [])
      .map(
        (url, idx) => `
        <div class="diagram-thumb" data-zoom-url="${escapeHtml(url)}" data-zoom-title="XES3G5M Stem Diagram Q_${q.qid} [IMG_${idx}]">
          <img src="${escapeHtml(url)}" alt="Stem image ${idx}" loading="lazy" />
          <div class="diagram-caption">Stem Diagram [IMG_${idx}] (click to zoom)</div>
        </div>`
      )
      .join("");

    const solEnBlock = showEn
      ? `<div><span class="lang-badge">EN</span>${
          q.solution_steps_en
            ? formatInlineWithXesImages(q.solution_steps_en, q.solution_image_urls, q.solution_image_files, q.qid, "Solution Diagram")
            : '<span class="muted"><i>English solution translation loading...</i></span>'
        }</div>`
      : "";
    const solZhBlock = showZh
      ? `<div><span class="lang-badge">ZH</span>${formatInlineWithXesImages(
          q.solution_steps_zh,
          q.solution_image_urls,
          q.solution_image_files,
          q.qid,
          "Solution Diagram"
        )}</div>`
      : "";

    const solImgsHtml = (q.solution_image_urls || [])
      .map(
        (url, idx) => `
        <div class="diagram-thumb" data-zoom-url="${escapeHtml(url)}" data-zoom-title="XES3G5M Solution Diagram Q_${q.qid} [IMG_${idx}]">
          <img src="${escapeHtml(url)}" alt="Solution image ${idx}" loading="lazy" />
          <div class="diagram-caption">Solution Diagram [IMG_${idx}] (click to zoom)</div>
        </div>`
      )
      .join("");

    return `
      <div class="sub-block">
        <div class="sub-block-title">
          <span>Question Stem &amp; Diagrams (XES3G5M Q_${q.qid})</span>
          <div style="display:flex;gap:6px;align-items:center;flex-wrap:wrap;">
            ${statusBadge}
            <div class="lang-toggle-group" style="display:inline-flex;gap:3px;">
              <button class="pill-btn ${langMode === "bilingual" ? "active" : ""}" data-lang-mode="bilingual">EN+ZH</button>
              <button class="pill-btn ${langMode === "en" ? "active" : ""}" data-lang-mode="en">EN</button>
              <button class="pill-btn ${langMode === "zh" ? "active" : ""}" data-lang-mode="zh">ZH</button>
            </div>
            <button class="mini-btn" id="btn-retranslate-q" title="Force refresh English translation via Ollama">↻ EN</button>
          </div>
        </div>
        <div class="stem-box">
          <div class="bilingual-block">${stemEnBlock}${stemZhBlock}</div>
          ${optionsBlock}
          ${stemImgsHtml ? `<div class="diagram-strip">${stemImgsHtml}</div>` : ""}
        </div>
      </div>

      <div class="sub-block">
        <div class="sub-block-title">
          <span>Official Answer &amp; Solution Analysis ($T_s, I_s$)</span>
          <span class="tag tag-emerald mono">Ans: ${escapeHtml(q.answer_en || q.answer_zh)} ${q.answer_en && q.answer_en !== q.answer_zh ? `(${escapeHtml(q.answer_zh)})` : ""}</span>
        </div>
        <div class="solution-box">
          <div class="bilingual-block">${solEnBlock}${solZhBlock}</div>
          ${solImgsHtml ? `<div class="diagram-strip">${solImgsHtml}</div>` : ""}
        </div>
      </div>
    `;
  }

  function render({
    dataset,
    activeModel = "acd_mmkt_v3",
    evidence,
    langMode = "bilingual",
    translationState = "idle",
    onChangeLangMode,
    onRetranslate,
    onOpenLightbox,
  }) {
    const container = document.getElementById("question-panel");
    if (!container || !evidence) return;
    const q = evidence.question;
    const t1 = evidence.tier1_psychometrics;
    const t2 = evidence.tier2_difficulty;

    const modBadges = [];
    if (q.has_stem_image) modBadges.push('<span class="tag tag-blue">Stem Image (m<sub>img</sub><sup>q</sup>=1)</span>');
    else modBadges.push('<span class="tag tag-neutral">Text-Only Stem (m<sub>img</sub><sup>q</sup>=0)</span>');
    if (q.has_sol_image) modBadges.push('<span class="tag tag-purple">Solution Image (m<sub>img</sub><sup>s</sup>=1)</span>');
    if (t2.n_q_train <= 10) modBadges.push(`<span class="tag tag-amber mono">Cold-Start N<sub>q</sub>=${t2.n_q_train}</span>`);
    else modBadges.push(`<span class="tag tag-neutral mono">Train N<sub>q</sub>=${t2.n_q_train} · D<sub>q</sub>=${fmtNum(t2.empirical_d_q_train, 3)}</span>`);

    const headerHtml = `
      <div class="card-header">
        <div>
          <h2 style="margin:0;font-size:15px;">Step ${evidence.step} · Question Q_${q.qid} Context &amp; Prediction</h2>
          <div style="margin-top:6px;display:flex;gap:5px;flex-wrap:wrap;">${modBadges.join("")}</div>
        </div>
      </div>
    `;

    const bodyHtml = `
      <div class="panel-body">
        ${renderModelComparisonTable(t1, activeModel)}
        ${renderKcSection(q, dataset)}
        ${dataset === "eedi" ? renderEediQuestionBody(q) : renderXesQuestionBody(q, langMode, translationState)}
      </div>
    `;

    container.innerHTML = headerHtml + bodyHtml;

    container.querySelectorAll("[data-lang-mode]").forEach((btn) => {
      btn.addEventListener("click", () => onChangeLangMode && onChangeLangMode(btn.dataset.langMode));
    });
    const reBtn = container.querySelector("#btn-retranslate-q");
    if (reBtn) {
      reBtn.addEventListener("click", () => onRetranslate && onRetranslate(q.qid));
    }
    container.querySelectorAll("[data-zoom-url]").forEach((thumb) => {
      thumb.addEventListener("click", () => {
        if (onOpenLightbox) onOpenLightbox(thumb.dataset.zoomUrl, thumb.dataset.zoomTitle || "Diagram");
      });
    });

    renderMath(container);
  }

  return { render };
})();
