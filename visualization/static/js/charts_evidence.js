/**
 * ACD-MMKTv3 Four-Tier Quantitative Evidence Visualization Suite.
 *
 * Renders all four tiers of E_t for step t:
 * - Tier 1: Live 2PL-IRT Item Characteristic Curve (ICC) SVG with baseline comparison ticks.
 * - Tier 2: Additive Difficulty Anatomy Waterfall SVG + probability comparison vs empirical D_q.
 * - Tier 3: Cognitive Gate, Bipolar Signed Visual Load Meter, Interactive 7x7 Canvas Patch
 *           Heatmap (with bi-directional token-to-patch alignment & letterbox hatching),
 *           inline token attention maps (beta_txt_q, beta_txt_s), and Top-K bars.
 * - Tier 4: Full Causal History Attention Distribution SVG + Ebbinghaus decay readout +
 *           clickable Top-8 influential past interaction cards.
 */

const EvidenceCharts = (() => {
  const NS = "http://www.w3.org/2000/svg";

  function svgEl(tag, attrs = {}, parent = null) {
    const el = document.createElementNS(NS, tag);
    for (const [k, v] of Object.entries(attrs)) {
      if (v !== null && v !== undefined) el.setAttribute(k, String(v));
    }
    if (parent) parent.appendChild(el);
    return el;
  }

  // ------------------------------------------------------------------
  // Tier 1: 2PL-IRT Item Characteristic Curve (ICC)
  // ------------------------------------------------------------------
  function renderTier1Icc(host, t1) {
    const width = Math.max(360, host.clientWidth || 480);
    const height = 195;
    const padL = 44, padR = 18, padT = 16, padB = 28;
    const plotW = width - padL - padR;
    const plotH = height - padT - padB;

    const thetaU = t1.theta;
    const tildeMu = t1.tilde_mu;
    const a = Math.max(0.05, t1.a_disc);
    const pHat = t1.p_hat_live;

    const center = 0.5 * (thetaU + tildeMu);
    const halfSpan = Math.max(3.2, Math.abs(thetaU - tildeMu) * 0.85 + 1.8);
    const xMin = center - halfSpan;
    const xMax = center + halfSpan;
    const xMap = (th) => padL + ((th - xMin) / (xMax - xMin)) * plotW;
    const yMap = (p) => padT + (1.0 - p) * plotH;
    const sigmoid = (z) => 1.0 / (1.0 + Math.exp(-Math.max(-30, Math.min(30, z))));

    host.innerHTML = "";
    const svg = svgEl("svg", { viewBox: `0 0 ${width} ${height}`, height }, host);

    // Probability gridlines
    [0.0, 0.25, 0.5, 0.75, 1.0].forEach((pv) => {
      const yy = yMap(pv);
      svgEl("line", {
        x1: padL, x2: width - padR, y1: yy, y2: yy,
        stroke: pv === 0.5 ? "#94a3b8" : "#e2e8f0",
        "stroke-dasharray": pv === 0.5 ? "4 3" : null,
      }, svg);
      const lbl = svgEl("text", {
        x: padL - 6, y: yy + 3.5, "text-anchor": "end",
        fill: "#64748b", "font-size": "10", "font-family": "var(--font-mono)",
      }, svg);
      lbl.textContent = pv.toFixed(2);
    });

    // Draw ICC curve
    let dCurve = "";
    const steps = 90;
    for (let i = 0; i <= steps; i++) {
      const th = xMin + (i / steps) * (xMax - xMin);
      const p = sigmoid(a * (th - tildeMu));
      const px = xMap(th).toFixed(1);
      const py = yMap(p).toFixed(1);
      dCurve += `${i === 0 ? "M" : "L"}${px},${py} `;
    }
    svgEl("path", { d: dCurve.trim(), fill: "none", stroke: "#2563eb", "stroke-width": 2.4 }, svg);

    // Difficulty vertical line (mu_tilde)
    const xMu = xMap(tildeMu);
    svgEl("line", {
      x1: xMu, x2: xMu, y1: padT, y2: padT + plotH,
      stroke: "#dc2626", "stroke-width": 1.4, "stroke-dasharray": "4 2",
    }, svg);
    svgEl("circle", { cx: xMu, cy: yMap(0.5), r: 3.5, fill: "#dc2626" }, svg);
    const muTxt = svgEl("text", {
      x: xMu, y: padT + plotH + 14, "text-anchor": "middle",
      fill: "#dc2626", "font-size": "10", "font-weight": "700", "font-family": "var(--font-mono)",
    }, svg);
    muTxt.textContent = `μ̃=${fmtNum(tildeMu, 2)}`;

    // Student ability vertical line (theta)
    const xTh = xMap(thetaU);
    const yTh = yMap(pHat);
    svgEl("line", {
      x1: xTh, x2: xTh, y1: yTh, y2: padT + plotH,
      stroke: "#2563eb", "stroke-width": 1.4, "stroke-dasharray": "3 2",
    }, svg);
    svgEl("line", {
      x1: padL, x2: xTh, y1: yTh, y2: yTh,
      stroke: "#2563eb", "stroke-width": 1.1, "stroke-dasharray": "2 2",
    }, svg);

    // Delta_gap double-arrow indicator at p = 0.5
    const gapColor = t1.delta_gap >= 0 ? "#059669" : "#dc2626";
    if (Math.abs(xTh - xMu) > 8) {
      svgEl("line", {
        x1: xMu, x2: xTh, y1: yMap(0.5), y2: yMap(0.5),
        stroke: gapColor, "stroke-width": 2.4,
      }, svg);
      const midGap = 0.5 * (xMu + xTh);
      const gLbl = svgEl("text", {
        x: midGap, y: yMap(0.5) - 6, "text-anchor": "middle",
        fill: gapColor, "font-size": "10", "font-weight": "700", "font-family": "var(--font-mono)",
      }, svg);
      gLbl.textContent = `Δ=${fmtNum(t1.delta_gap, 2, true)}`;
    }

    // Operating point
    svgEl("circle", {
      cx: xTh, cy: yTh, r: 5.5,
      fill: "#2563eb", stroke: "#fff", "stroke-width": 1.8,
    }, svg);
    const thLbl = svgEl("text", {
      x: xTh, y: padT + plotH + 24, "text-anchor": "middle",
      fill: "#2563eb", "font-size": "10", "font-weight": "700", "font-family": "var(--font-mono)",
    }, svg);
    thLbl.textContent = `θ=${fmtNum(thetaU, 2)}`;

    // Baseline horizontal reference ticks on left axis (with vertical de-collision)
    const preds = t1.baseline_preds || {};
    const baseTicks = ["dkt", "dkvmn", "sakt"]
      .filter((mKey) => preds[mKey] !== null && preds[mKey] !== undefined)
      .map((mKey) => ({ mKey, pv: preds[mKey], yRaw: yMap(preds[mKey]), yLbl: yMap(preds[mKey]) }))
      .sort((a, b) => a.yRaw - b.yRaw);
    for (let i = 1; i < baseTicks.length; i++) {
      if (baseTicks[i].yLbl - baseTicks[i - 1].yLbl < 11) {
        baseTicks[i].yLbl = baseTicks[i - 1].yLbl + 11;
      }
    }
    baseTicks.forEach(({ mKey, pv, yRaw, yLbl }) => {
      const col = MODEL_META[mKey].color;
      svgEl("line", {
        x1: padL, x2: padL + 15, y1: yRaw, y2: yRaw,
        stroke: col, "stroke-width": 2.4,
      }, svg);
      const bLbl = svgEl("text", {
        x: padL + 18, y: yLbl + 3, fill: col,
        "font-size": "9.5", "font-weight": "700", "font-family": "var(--font-mono)",
      }, svg);
      bLbl.textContent = `${MODEL_META[mKey].name} ${pv.toFixed(2)}`;
    });
  }

  // ------------------------------------------------------------------
  // Tier 2: Additive Difficulty Decomposition Waterfall
  // ------------------------------------------------------------------
  function renderTier2Waterfall(host, t2, hasStemImg) {
    const width = Math.max(360, host.clientWidth || 480);
    const height = 188;
    const padL = 44, padR = 16, padT = 20, padB = 38;
    const plotW = width - padL - padR;
    const plotH = height - padT - padB;

    const steps = [
      { main: "μ", subLabel: "concept", html: "μ<sub>concept</sub>", sub: "KC Prior", val: t2.mu_concept, kind: "anchor" },
      { main: "+Δμ", subLabel: "txt", html: "+Δμ<sub>txt</sub>", sub: "Stem Text", val: t2.delta_mu_txt, kind: "delta" },
    ];
    if (hasStemImg) {
      steps.push({
        main: "+λ̄Δμ",
        subLabel: "vis",
        html: "+λ̄·Δμ<sub>vis</sub>",
        sub: "Stem Visual",
        val: t2.visual_effective_delta,
        kind: "delta",
      });
    }
    steps.push({ main: "+Δμ", subLabel: "sol", html: "+Δμ<sub>sol</sub>", sub: "Solution", val: t2.delta_mu_sol, kind: "delta" });
    steps.push({ main: "= μ̃", subLabel: "q", html: "= μ̃<sub>q</sub>", sub: "Total Logit", val: t2.tilde_mu_reconstructed, kind: "total" });

    // Compute waterfall intervals
    let running = 0.0;
    const bars = steps.map((s) => {
      if (s.kind === "anchor") {
        running = s.val;
        return { ...s, y0: 0.0, y1: s.val };
      }
      if (s.kind === "total") {
        return { ...s, y0: 0.0, y1: s.val };
      }
      const y0 = running;
      running += s.val;
      return { ...s, y0, y1: running };
    });

    let minV = 0.0, maxV = 0.0;
    bars.forEach((b) => {
      minV = Math.min(minV, b.y0, b.y1);
      maxV = Math.max(maxV, b.y0, b.y1);
    });
    const spanPad = Math.max(0.35, (maxV - minV) * 0.18);
    minV -= spanPad;
    maxV += spanPad;
    const yMap = (v) => padT + ((maxV - v) / (maxV - minV)) * plotH;

    host.innerHTML = "";
    const svg = svgEl("svg", { viewBox: `0 0 ${width} ${height}`, height }, host);

    // Zero baseline
    const yZero = yMap(0);
    svgEl("line", {
      x1: padL, x2: width - padR, y1: yZero, y2: yZero,
      stroke: "#94a3b8", "stroke-width": 1.2,
    }, svg);
    const yTicks = [0];
    if (Math.abs(minV + spanPad) > 0.14 * (maxV - minV)) yTicks.push(minV + spanPad);
    if (Math.abs(maxV - spanPad) > 0.14 * (maxV - minV)) yTicks.push(maxV - spanPad);
    yTicks.forEach((gv) => {
      const yy = yMap(gv);
      const lbl = svgEl("text", {
        x: padL - 6, y: yy + 3.5, "text-anchor": "end",
        fill: "#64748b", "font-size": "9.5", "font-family": "var(--font-mono)",
      }, svg);
      lbl.textContent = gv.toFixed(1);
    });

    const slotW = plotW / bars.length;
    const barW = Math.min(48, slotW * 0.56);

    bars.forEach((b, idx) => {
      const cx = padL + slotW * (idx + 0.5);
      const bx = cx - barW / 2;
      const topY = Math.min(yMap(b.y0), yMap(b.y1));
      const botY = Math.max(yMap(b.y0), yMap(b.y1));
      const bh = Math.max(2, botY - topY);

      let fill = "#64748b";
      if (b.kind === "anchor") fill = "#475569";
      else if (b.kind === "total") fill = "#2563eb";
      else fill = b.val >= 0 ? "#dc2626" : "#059669";

      const rect = svgEl("rect", {
        x: bx, y: topY, width: barW, height: bh, rx: 4, fill, "fill-opacity": "0.88",
      }, svg);

      // Connector line to next bar
      if (idx < bars.length - 1) {
        const nextCx = padL + slotW * (idx + 1.5);
        const yEnd = yMap(b.y1);
        svgEl("line", {
          x1: bx + barW, x2: nextCx - barW / 2, y1: yEnd, y2: yEnd,
          stroke: "#cbd5e1", "stroke-dasharray": "3 2",
        }, svg);
      }

      // Value label
      const valText = b.kind === "delta" ? fmtNum(b.val, 3, true) : fmtNum(b.val, 3);
      const valY = b.y1 >= b.y0 ? topY - 5 : botY + 11;
      const vt = svgEl("text", {
        x: cx, y: valY, "text-anchor": "middle",
        fill: "#0f172a", "font-size": "10", "font-weight": "700", "font-family": "var(--font-mono)",
      }, svg);
      vt.textContent = valText;

      // X-axis label rendered with crisp SVG tspan subscript
      const xl = svgEl("text", {
        x: cx, y: height - 18, "text-anchor": "middle",
        fill: "#334155", "font-size": "10", "font-weight": "700", "font-family": "var(--font-mono)",
      }, svg);
      xl.textContent = b.main;
      const subSpan = svgEl("tspan", { "baseline-shift": "sub", "font-size": "7.5" }, xl);
      subSpan.textContent = b.subLabel;
      const sl = svgEl("text", {
        x: cx, y: height - 4, "text-anchor": "middle",
        fill: "#64748b", "font-size": "9.5",
      }, svg);
      sl.textContent = b.sub;

      rect.addEventListener("mousemove", (ev) => {
        showChartTooltip(
          ev.clientX,
          ev.clientY,
          `<b>${b.sub} (${b.html})</b><br/>Value: <span class="mono">${valText}</span><br/>Running total: <span class="mono">${fmtNum(b.y1, 4)}</span>`
        );
      });
      rect.addEventListener("mouseleave", hideChartTooltip);
    });
  }

  // ------------------------------------------------------------------
  // Tier 3: Interactive 7x7 Cross-Modal Patch Heatmap Canvas
  // ------------------------------------------------------------------
  function drawPatchHeatmap(canvas, weights49, validMask49, opacity, smoothMode, selectedPatchIdx) {
    const ctx = canvas.getContext("2d");
    const W = 224;
    const H = 224;
    ctx.clearRect(0, 0, W, H);
    if (!weights49 || weights49.length !== 49) return;

    const maxW = Math.max(1e-6, ...weights49.filter((_, i) => !validMask49 || validMask49[i]));
    const cellSize = 32; // 224 / 7

    if (smoothMode) {
      // Bilinear upsample 7x7 grid onto 224x224 offscreen canvas
      const off = document.createElement("canvas");
      off.width = 7;
      off.height = 7;
      const octx = off.getContext("2d");
      const imgData = octx.createImageData(7, 7);
      for (let i = 0; i < 49; i++) {
        const isVal = !validMask49 || validMask49[i];
        const norm = isVal ? Math.max(0, Math.min(1, weights49[i] / maxW)) : 0;
        // Warm academic inferno-like ramp (transparent yellow -> amber -> crimson)
        const r = Math.round(255);
        const g = Math.round(230 * (1 - norm * 0.85));
        const b = Math.round(60 * (1 - norm));
        const a = isVal ? Math.round(255 * opacity * Math.pow(norm, 0.72)) : 0;
        imgData.data[i * 4 + 0] = r;
        imgData.data[i * 4 + 1] = g;
        imgData.data[i * 4 + 2] = b;
        imgData.data[i * 4 + 3] = a;
      }
      octx.putImageData(imgData, 0, 0);
      ctx.imageSmoothingEnabled = true;
      ctx.imageSmoothingQuality = "high";
      ctx.drawImage(off, 0, 0, W, H);
    } else {
      for (let r = 0; r < 7; r++) {
        for (let c = 0; c < 7; c++) {
          const idx = r * 7 + c;
          const isVal = !validMask49 || validMask49[idx];
          const x = c * cellSize;
          const y = r * cellSize;
          if (isVal) {
            const norm = Math.max(0, Math.min(1, weights49[idx] / maxW));
            const alpha = opacity * (0.06 + 0.94 * Math.pow(norm, 0.75));
            ctx.fillStyle = `rgba(220, 38, 38, ${alpha.toFixed(3)})`;
            ctx.fillRect(x, y, cellSize, cellSize);
          }
        }
      }
    }

    // Draw subtle gridlines & hatch out masked letterbox padding cells
    for (let r = 0; r < 7; r++) {
      for (let c = 0; c < 7; c++) {
        const idx = r * 7 + c;
        const isVal = !validMask49 || validMask49[idx];
        const x = c * cellSize;
        const y = r * cellSize;

        if (!isVal) {
          ctx.fillStyle = "rgba(148, 163, 184, 0.28)";
          ctx.fillRect(x, y, cellSize, cellSize);
          ctx.strokeStyle = "rgba(100, 116, 139, 0.45)";
          ctx.lineWidth = 1;
          ctx.beginPath();
          ctx.moveTo(x, y + cellSize);
          ctx.lineTo(x + cellSize, y);
          ctx.stroke();
        }

        ctx.strokeStyle =
          idx === selectedPatchIdx ? "rgba(37, 99, 235, 0.95)" : "rgba(15, 23, 42, 0.14)";
        ctx.lineWidth = idx === selectedPatchIdx ? 2.2 : 0.75;
        ctx.strokeRect(x + 0.5, y + 0.5, cellSize - 1, cellSize - 1);
      }
    }
  }

  function renderInlineTokenStream(tokens, glossMap = {}) {
    if (!tokens || tokens.length === 0) return '<span class="muted">No token distribution</span>';
    const maxW = Math.max(1e-6, ...tokens.filter((t) => !t.is_special).map((t) => t.weight));
    const parts = [];
    tokens.forEach((tok) => {
      if (tok.is_special) {
        parts.push(`<span class="att-token-spec">${escapeHtml(tok.text)}</span>`);
        return;
      }
      const space = tok.has_space_before ? " " : "";
      const norm = Math.min(1, tok.weight / maxW);
      const bgAlpha = norm > 0.08 ? (0.08 + 0.65 * Math.pow(norm, 0.75)).toFixed(3) : "0";
      const gloss = glossMap && glossMap[tok.text] ? ` · EN: "${glossMap[tok.text]}"` : "";
      parts.push(
        `${space}<span class="att-token" data-tok-idx="${tok.idx}" data-tok-text="${escapeHtml(tok.text)}" data-tok-weight="${tok.weight.toFixed(5)}" data-tok-gloss="${escapeHtml(gloss)}" style="background:rgba(245, 158, 11, ${bgAlpha});">${escapeHtml(tok.text)}</span>`
      );
    });
    return parts.join("");
  }

  function renderKwBars(words, glossMap = {}) {
    if (!words || words.length === 0) return '<div class="muted">No attended words</div>';
    const maxW = Math.max(1e-6, ...words.map((w) => w.weight));
    return words
      .map((w) => {
        const pct = Math.min(100, (w.weight / maxW) * 100);
        const gloss = glossMap && glossMap[w.text] ? ` (${glossMap[w.text]})` : "";
        return `
          <div class="kw-row" title="${escapeHtml(w.text + gloss)}: β = ${w.weight.toFixed(5)}">
            <span class="kw-label">${escapeHtml(w.text)}${gloss ? `<span class="muted"> · ${escapeHtml(glossMap[w.text])}</span>` : ""}</span>
            <div class="kw-track"><div class="kw-fill" style="width:${pct.toFixed(1)}%"></div></div>
            <span class="mono" style="text-align:right;">${w.weight.toFixed(4)}</span>
          </div>
        `;
      })
      .join("");
  }

  // ------------------------------------------------------------------
  // Tier 4: Full Causal History Attention Distribution SVG
  // ------------------------------------------------------------------
  function renderTier4HistoryChart(host, t4, onSelectStep) {
    const items = t4.all_history || [];
    if (items.length === 0) {
      host.innerHTML = '<div class="muted" style="padding:12px 0;">Empty history at initial step (uses learned prior state h<sub>init</sub>).</div>';
      return;
    }

    const width = Math.max(380, host.clientWidth || 500);
    const height = 148;
    const padL = 42, padR = 14, padT = 18, padB = 24;
    const plotW = width - padL - padR;
    const plotH = height - padT - padB;

    const maxAlpha = Math.max(0.05, ...items.map((d) => d.alpha_weight)) * 1.12;
    const yMap = (a) => padT + (1.0 - a / maxAlpha) * plotH;

    host.innerHTML = "";
    const svg = svgEl("svg", { viewBox: `0 0 ${width} ${height}`, height }, host);

    [0, maxAlpha * 0.5, maxAlpha].forEach((av) => {
      const yy = yMap(av);
      svgEl("line", { x1: padL, x2: width - padR, y1: yy, y2: yy, stroke: "#e2e8f0" }, svg);
      const lbl = svgEl("text", {
        x: padL - 5, y: yy + 3.5, "text-anchor": "end",
        fill: "#64748b", "font-size": "9.5", "font-family": "var(--font-mono)",
      }, svg);
      lbl.textContent = av.toFixed(2);
    });

    const slotW = plotW / items.length;
    const barW = Math.max(1.8, Math.min(18, slotW * 0.78));

    items.forEach((hi, idx) => {
      const cx = padL + slotW * (idx + 0.5);
      const topY = yMap(hi.alpha_weight);
      const bh = Math.max(1.5, padT + plotH - topY);
      const fill = hi.r === 1 ? "#059669" : "#dc2626";

      const rect = svgEl("rect", {
        x: cx - barW / 2,
        y: topY,
        width: barW,
        height: bh,
        rx: barW > 4 ? 2 : 0,
        fill,
        "fill-opacity": hi.same_kc ? "0.95" : "0.48",
        stroke: hi.same_kc ? "#d97706" : "none",
        "stroke-width": hi.same_kc ? 1.4 : 0,
        cursor: "pointer",
      }, svg);

      if (hi.same_kc && hi.alpha_weight > maxAlpha * 0.08) {
        svgEl("circle", { cx, cy: topY - 4, r: 2.3, fill: "#d97706" }, svg);
      }

      rect.addEventListener("mousemove", (ev) => {
        showChartTooltip(
          ev.clientX,
          ev.clientY,
          `<div class="mono" style="font-weight:700;">History Step ${hi.global_step} · Q_${hi.q_id}</div>
           <div>Outcome: <b>${hi.r === 1 ? "Correct (1)" : "Incorrect (0)"}</b> · ${hi.same_kc ? '<span style="color:#fbbf24;">★ Same KC</span>' : "Diff KC"}</div>
           <div class="mono" style="margin-top:3px;font-size:11px;">
             α<sub>ret</sub> = <b>${hi.alpha_weight.toFixed(4)}</b><br/>
             Item μ<sub>q</sub> = ${hi.mu_q.toFixed(3)} · Δstep = ${hi.step_distance}<br/>
             CogDist d(t,τ) = ${hi.cognitive_distance.toFixed(2)}
           </div>
           <div class="muted" style="font-size:10px;margin-top:2px;">Click bar to jump to step ${hi.global_step}</div>`
        );
      });
      rect.addEventListener("mouseleave", hideChartTooltip);
      rect.addEventListener("click", () => onSelectStep && onSelectStep(hi.global_step));
    });

    // Start & end step labels
    const firstLbl = svgEl("text", {
      x: padL, y: height - 5, "text-anchor": "start",
      fill: "#64748b", "font-size": "9.5", "font-family": "var(--font-mono)",
    }, svg);
    firstLbl.textContent = `τ=${items[0].global_step}`;
    const lastLbl = svgEl("text", {
      x: width - padR, y: height - 5, "text-anchor": "end",
      fill: "#64748b", "font-size": "9.5", "font-family": "var(--font-mono)",
    }, svg);
    lastLbl.textContent = `τ=${items[items.length - 1].global_step} (most recent)`;
  }

  // ------------------------------------------------------------------
  // Master Evidence Suite Renderer
  // ------------------------------------------------------------------
  function render({ dataset, evidence, onSelectStep }) {
    const container = document.getElementById("evidence-panel");
    if (!container || !evidence) return;

    const q = evidence.question;
    const t1 = evidence.tier1_psychometrics;
    const t2 = evidence.tier2_difficulty;
    const t3 = evidence.tier3_multimodal;
    const t4 = evidence.tier4_history;
    const glossMap = q.token_glosses || {};

    const faithBadge = t1.prediction_faithful
      ? '<span class="tag tag-emerald">100% IRT Faithful (p̂ ≥ 0.5 ⇔ θ ≥ μ̃)</span>'
      : '<span class="tag tag-red">Faithfulness Mismatch</span>';

    const gatePct = (t3.bar_lambda_q * 100).toFixed(1);
    const textGatePct = (100 - t3.bar_lambda_q * 100).toFixed(1);
    const visNormPct = Math.min(100, (Math.abs(t3.delta_mu_vis) / 1.5) * 100).toFixed(1);
    const visTagCls = !t3.has_stem_image
      ? "tag-neutral"
      : t3.delta_mu_vis < -0.05
      ? "tag-emerald"
      : t3.delta_mu_vis > 0.05
      ? "tag-red"
      : "tag-neutral";

    const stem224Url = q.stem_224_url;

    const historyCardsHtml = (t4.top_interactions || [])
      .map((hi) => {
        const prev = hi.question_preview || {};
        const snippet =
          dataset === "xes3g5m"
            ? prev.stem_preview_en || prev.stem_preview_zh || ""
            : prev.stem_preview || "";
        const pd = hi.post_diag;
        const pdTags = pd
          ? `<span class="tag tag-neutral mono">Chose ${escapeHtml(pd.chosen_letter)}</span>
             ${pd.is_dom_misconception ? '<span class="tag tag-amber">Misconception</span>' : ""}
             ${pd.is_overconfident_error ? '<span class="tag tag-red">Overconf Err</span>' : ""}`
          : "";
        return `
          <div class="history-card" data-jump-step="${hi.global_step}" title="Jump to step ${hi.global_step}">
            <div class="history-card-top">
              <div style="display:flex;gap:5px;align-items:center;flex-wrap:wrap;">
                <span class="mono" style="font-weight:700;">Step ${hi.global_step} · Q_${hi.q_id}</span>
                <span class="tag ${hi.r === 1 ? "tag-emerald" : "tag-red"}">${hi.r === 1 ? "Correct (1)" : "Wrong (0)"}</span>
                ${hi.same_kc ? '<span class="tag tag-amber">★ Same KC</span>' : '<span class="tag tag-neutral">Diff KC</span>'}
                ${pdTags}
              </div>
              <div class="mono" style="font-size:11.5px;font-weight:700;color:var(--acd);">
                α = ${hi.alpha_weight.toFixed(4)}
              </div>
            </div>
            <div class="history-card-preview">
              ${escapeHtml(snippet)}
              <span class="mono muted" style="margin-left:6px;">[μ<sub>q</sub>=${hi.mu_q.toFixed(3)} · d(t,τ)=${hi.cognitive_distance.toFixed(1)}]</span>
            </div>
          </div>
        `;
      })
      .join("");

    const notesHtml = (evidence.comparative_notes || [])
      .map((n) => `<li>${escapeHtml(n)}</li>`)
      .join("");

    container.innerHTML = `
      <div class="card-header">
        <div>
          <h2 style="margin:0;font-size:15px;">ACD-MMKTv3 Quantitative Evidence Package $\\mathcal{E}_{${evidence.step}}$</h2>
          <div class="muted" style="font-size:11.5px;margin-top:2px;">Faithful 4-Tier Psychometric, Multimodal &amp; Causal Attribution</div>
        </div>
      </div>

      <div class="panel-body">
        <!-- Comparative Synthesis -->
        <div class="sub-block" style="background:#f0f9ff;border-color:#bae6fd;">
          <div class="sub-block-title"><span>Diagnostic Contrast Summary (ACD-MMKTv3 vs. Baselines)</span></div>
          <ul class="notes-list">${notesHtml}</ul>
        </div>

        <!-- Tier 1: Psychometric Equilibrium -->
        <div class="tier-section">
          <div class="tier-header">
            <div class="tier-title"><span class="tier-num">TIER 1</span><span>Psychometric Equilibrium (Monotonic 2PL-IRT)</span></div>
            ${faithBadge}
          </div>
          <div class="metric-grid-4">
            <div class="stat-mini-box"><div class="stat-mini-label">Ability θ<sub>u,t</sub></div><div class="stat-mini-val" style="color:var(--acd);">${fmtNum(t1.theta, 4, true)}</div></div>
            <div class="stat-mini-box"><div class="stat-mini-label">Difficulty μ̃<sub>q,t</sub></div><div class="stat-mini-val" style="color:var(--red);">${fmtNum(t1.tilde_mu, 4, true)}</div></div>
            <div class="stat-mini-box"><div class="stat-mini-label">Gap Δ (θ − μ̃)</div><div class="stat-mini-val" style="color:${t1.delta_gap >= 0 ? "var(--green)" : "var(--red)"};">${fmtNum(t1.delta_gap, 4, true)}</div></div>
            <div class="stat-mini-box"><div class="stat-mini-label">Discrim a<sub>q</sub></div><div class="stat-mini-val">${fmtNum(t1.a_disc, 4)}</div></div>
          </div>
          <div id="tier1-icc-host" class="svg-host"></div>
        </div>

        <!-- Tier 2: Difficulty Source Anatomy -->
        <div class="tier-section">
          <div class="tier-header">
            <div class="tier-title"><span class="tier-num">TIER 2</span><span>Identifiable Difficulty Anatomy ($\\tilde{\\mu}_q = \\mu_{\\text{concept}} + \\Delta\\mu_{\\text{stem}} + \\Delta\\mu_{\\text{sol}}$)</span></div>
            <span class="tag tag-neutral mono">μ<sub>q</sub>=${fmtNum(t1.mu_q, 4)} vs D<sub>q</sub>=${fmtNum(t2.empirical_d_q_train, 4)} · Err=${t2.reconstruction_error.toExponential(1)}</span>
          </div>
          <div id="tier2-waterfall-host" class="svg-host"></div>
        </div>

        <!-- Tier 3: Fine-Grained Multimodal Attribution -->
        <div class="tier-section">
          <div class="tier-header">
            <div class="tier-title"><span class="tier-num">TIER 3</span><span>Fine-Grained Multimodal Attribution</span></div>
            <span class="tag ${visTagCls}">${escapeHtml(t3.visual_impact_semantics)}</span>
          </div>

          <!-- Cognitive Gate & Signed Visual Load -->
          <div style="display:grid;grid-template-columns:1fr 1fr;gap:10px;margin-bottom:10px;">
            <div class="stat-mini-box">
              <div class="stat-mini-label">Cognitive Visual Gate λ̄<sub>q</sub> = ${t3.bar_lambda_q.toFixed(4)} (${textGatePct}% Text / ${gatePct}% Visual)</div>
              <div style="height:10px;border-radius:5px;overflow:hidden;display:flex;background:#e2e8f0;margin-top:5px;">
                <div style="width:${textGatePct}%;background:#64748b;" title="Text Weight"></div>
                <div style="width:${gatePct}%;background:#2563eb;" title="Cross-Modal Visual Weight"></div>
              </div>
            </div>
            <div class="stat-mini-box">
              <div class="stat-mini-label">Signed Visual Load Δμ<sub>vis</sub> = ${fmtNum(t3.delta_mu_vis, 4, true)} ∈ [-1.5, +1.5]</div>
              <div style="position:relative;height:10px;border-radius:5px;background:#e2e8f0;margin-top:5px;overflow:hidden;">
                <div style="position:absolute;left:50%;top:0;bottom:0;width:1.5px;background:#475569;"></div>
                <div style="position:absolute;top:0;bottom:0;${t3.delta_mu_vis < 0 ? `right:50%;width:${(Number(visNormPct) / 2).toFixed(1)}%;background:#059669;` : `left:50%;width:${(Number(visNormPct) / 2).toFixed(1)}%;background:#dc2626;`}"></div>
              </div>
            </div>
          </div>

          ${t3.has_stem_image && stem224Url ? `
            <div class="tier3-vis-grid">
              <div class="patch-canvas-box">
                <div class="patch-canvas-frame">
                  <img src="${escapeHtml(stem224Url)}" alt="224x224 letterboxed stem" />
                  <canvas id="tier3-patch-canvas" width="224" height="224"></canvas>
                </div>
                <div class="patch-controls">
                  <div class="patch-controls-row">
                    <span id="patch-mode-label" class="mono" style="font-weight:700;">Global β<sub>q</sub><sup>T</sup> A<sub>cross</sub></span>
                    <button id="btn-reset-patch" class="mini-btn" style="padding:2px 6px;font-size:10.5px;">Reset</button>
                  </div>
                  <div class="patch-controls-row">
                    <label>Opacity <input id="patch-opacity" type="range" min="15" max="90" value="62" style="width:90px;vertical-align:middle;" /></label>
                    <label><input id="patch-smooth-chk" type="checkbox" /> Smooth</label>
                  </div>
                  <div class="mono muted" id="patch-leakage-info">
                    Pad Leakage: ${t3.letterbox_leakage.toFixed(5)}
                  </div>
                  <div class="mono" id="patch-hover-detail" style="min-height:30px;font-size:10.5px;color:var(--text-secondary);"></div>
                </div>
              </div>
              <div>
                <div class="sub-block-title" style="margin-bottom:4px;">
                  <span>Stem Text Attention $\\beta_{\\text{txt}}^q$ (Hover token to drive 7×7 visual map)</span>
                </div>
                <div id="stem-token-stream" class="token-stream">${renderInlineTokenStream(t3.tokens_q, glossMap)}</div>
                <div style="margin-top:8px;">
                  <div class="sub-block-title" style="margin-bottom:4px;"><span>Top Attended Stem Keywords</span></div>
                  <div class="kw-bars">${renderKwBars(t3.top_words_q, glossMap)}</div>
                </div>
              </div>
            </div>
          ` : `
            <div>
              <div class="sub-block-title" style="margin-bottom:4px;"><span>Stem Text Attention $\\beta_{\\text{txt}}^q$</span></div>
              <div id="stem-token-stream" class="token-stream">${renderInlineTokenStream(t3.tokens_q, glossMap)}</div>
              <div style="margin-top:8px;">
                <div class="sub-block-title" style="margin-bottom:4px;"><span>Top Attended Stem Keywords</span></div>
                <div class="kw-bars">${renderKwBars(t3.top_words_q, glossMap)}</div>
              </div>
            </div>
          `}

          <div style="margin-top:12px;">
            <div class="sub-block-title" style="margin-bottom:4px;">
              <span>Solution Algorithmic Attention $\\beta_{\\text{txt}}^s$ (Δμ<sub>sol</sub> = ${fmtNum(t2.delta_mu_sol, 4, true)})</span>
            </div>
            <div class="token-stream">${renderInlineTokenStream(t3.tokens_s, glossMap)}</div>
            <div style="margin-top:8px;">
              <div class="sub-block-title" style="margin-bottom:4px;"><span>Top Solution Steps / Tokens</span></div>
              <div class="kw-bars">${renderKwBars(t3.top_words_s, glossMap)}</div>
            </div>
          </div>
        </div>

        <!-- Tier 4: Atomic Empirical History Attribution -->
        <div class="tier-section">
          <div class="tier-header">
            <div class="tier-title"><span class="tier-num">TIER 4</span><span>Atomic Empirical History Trace ($\\alpha_{t,\\tau}^{\\text{ret}}$)</span></div>
            <span class="tag tag-amber mono">
              Same-KC Share: ${(t4.same_kc_attention_share * 100).toFixed(1)}%
              ${t4.same_kc_concentration_ratio ? ` (${t4.same_kc_concentration_ratio.toFixed(2)}×)` : ""}
            </span>
          </div>
          <div class="muted mono" style="font-size:11px;margin-bottom:6px;">
            Ebbinghaus Decay: θ̄=${t4.ebbinghaus_params.mean_theta_decay.toFixed(3)} · γ<sub>time</sub>=${t4.ebbinghaus_params.gamma_time.toFixed(3)} · γ<sub>kc</sub>=${t4.ebbinghaus_params.gamma_kc.toFixed(3)} | Window history: ${t4.total_history_in_window} steps (ctx<sub>start</sub>=${t4.context_start})
          </div>
          <div id="tier4-history-host" class="svg-host"></div>
          <div class="sub-block-title" style="margin-top:10px;margin-bottom:4px;">
            <span>Top-${(t4.top_interactions || []).length} Influential Past Interactions (Click to jump)</span>
          </div>
          <div class="history-cards-list">${historyCardsHtml || '<div class="muted">No historical steps yet.</div>'}</div>
        </div>
      </div>
    `;

    // Render SVG visualizations
    renderTier1Icc(container.querySelector("#tier1-icc-host"), t1);
    renderTier2Waterfall(container.querySelector("#tier2-waterfall-host"), t2, t3.has_stem_image);
    renderTier4HistoryChart(container.querySelector("#tier4-history-host"), t4, onSelectStep);

    // Interactive 7x7 Patch Heatmap binding when stem image is active
    const canvas = container.querySelector("#tier3-patch-canvas");
    if (canvas && t3.global_patch_weights) {
      let activeWeights = t3.global_patch_weights;
      let pinnedTokenIdx = null;
      let selectedPatchIdx = -1;
      const opacityEl = container.querySelector("#patch-opacity");
      const smoothEl = container.querySelector("#patch-smooth-chk");
      const modeLabel = container.querySelector("#patch-mode-label");
      const hoverDetail = container.querySelector("#patch-hover-detail");
      const resetBtn = container.querySelector("#btn-reset-patch");
      const GLOBAL_PATCH_HTML = "Global β<sub>q</sub><sup>T</sup> A<sub>cross</sub>";

      const redraw = () => {
        drawPatchHeatmap(
          canvas,
          activeWeights,
          t3.patch_valid_mask,
          Number(opacityEl.value) / 100.0,
          smoothEl.checked,
          selectedPatchIdx
        );
      };
      redraw();

      opacityEl.addEventListener("input", redraw);
      smoothEl.addEventListener("change", redraw);
      resetBtn.addEventListener("click", () => {
        pinnedTokenIdx = null;
        selectedPatchIdx = -1;
        activeWeights = t3.global_patch_weights;
        modeLabel.innerHTML = GLOBAL_PATCH_HTML;
        hoverDetail.textContent = "";
        container.querySelectorAll("#stem-token-stream .att-token.pinned").forEach((el) => el.classList.remove("pinned"));
        redraw();
      });

      // Stem token hover/pin -> updates 7x7 heatmap live to A_cross_q[token_idx, :]
      const stemToks = container.querySelectorAll("#stem-token-stream .att-token");
      stemToks.forEach((el) => {
        const idxStr = el.dataset.tokIdx;
        el.addEventListener("mouseenter", (ev) => {
          const wStr = el.dataset.tokWeight;
          const glStr = el.dataset.tokGloss || "";
          showChartTooltip(
            ev.clientX,
            ev.clientY,
            `Token <b>"${escapeHtml(el.dataset.tokText)}"</b> (idx=${idxStr})<br/>β<sub>txt</sub><sup>q</sup> = <span class="mono">${wStr}</span>${escapeHtml(glStr)}`
          );
          if (pinnedTokenIdx === null && t3.token_to_patch && t3.token_to_patch[idxStr]) {
            activeWeights = t3.token_to_patch[idxStr];
            modeLabel.textContent = `Token "${el.dataset.tokText}"`;
            redraw();
          }
        });
        el.addEventListener("mouseleave", () => {
          hideChartTooltip();
          if (pinnedTokenIdx === null) {
            activeWeights = t3.global_patch_weights;
            modeLabel.innerHTML = GLOBAL_PATCH_HTML;
            redraw();
          }
        });
        el.addEventListener("click", () => {
          if (pinnedTokenIdx === idxStr) {
            pinnedTokenIdx = null;
            el.classList.remove("pinned");
            activeWeights = t3.global_patch_weights;
            modeLabel.innerHTML = GLOBAL_PATCH_HTML;
          } else if (t3.token_to_patch && t3.token_to_patch[idxStr]) {
            pinnedTokenIdx = idxStr;
            stemToks.forEach((x) => x.classList.remove("pinned"));
            el.classList.add("pinned");
            activeWeights = t3.token_to_patch[idxStr];
            modeLabel.textContent = `Pinned: "${el.dataset.tokText}"`;
          }
          redraw();
        });
      });

      // Patch canvas click -> inspect patch weight & top attending tokens
      canvas.addEventListener("click", (ev) => {
        const rect = canvas.getBoundingClientRect();
        const x = ((ev.clientX - rect.left) / rect.width) * 224;
        const y = ((ev.clientY - rect.top) / rect.height) * 224;
        const col = Math.min(6, Math.max(0, Math.floor(x / 32)));
        const row = Math.min(6, Math.max(0, Math.floor(y / 32)));
        selectedPatchIdx = row * 7 + col;
        const pValid = t3.patch_valid_mask[selectedPatchIdx];
        const pVal = activeWeights[selectedPatchIdx] || 0;
        const matchTop = (t3.top_patches || []).find((p) => p.patch_idx === selectedPatchIdx);
        const tokInfo = matchTop
          ? "Top tokens: " + matchTop.top_tokens.map((t) => `"${t.token}"`).join(", ")
          : "";
        hoverDetail.textContent = pValid
          ? `Patch (${row},${col}) w=${pVal.toFixed(4)} ${tokInfo}`
          : `Patch (${row},${col}) [Letterbox Pad · Masked]`;
        redraw();
      });
    } else {
      // Hover tooltip for text-only stem tokens
      container.querySelectorAll("#stem-token-stream .att-token").forEach((el) => {
        el.addEventListener("mousemove", (ev) => {
          showChartTooltip(
            ev.clientX,
            ev.clientY,
            `Token <b>"${escapeHtml(el.dataset.tokText)}"</b> (idx=${el.dataset.tokIdx})<br/>Attention β = <span class="mono">${el.dataset.tokWeight}</span>${escapeHtml(el.dataset.tokGloss || "")}`
          );
        });
        el.addEventListener("mouseleave", hideChartTooltip);
      });
    }

    // Also attach tooltips to solution tokens if stem-image canvas branch skipped solution tokens
    container.querySelectorAll(".token-stream:not(#stem-token-stream) .att-token").forEach((el) => {
      el.addEventListener("mousemove", (ev) => {
        showChartTooltip(
          ev.clientX,
          ev.clientY,
          `Token <b>"${escapeHtml(el.dataset.tokText)}"</b> (idx=${el.dataset.tokIdx})<br/>Solution β<sub>s</sub> = <span class="mono">${el.dataset.tokWeight}</span>${escapeHtml(el.dataset.tokGloss || "")}`
        );
      });
      el.addEventListener("mouseleave", hideChartTooltip);
    });

    // Click-to-jump on Tier 4 history cards
    container.querySelectorAll(".history-card[data-jump-step]").forEach((card) => {
      card.addEventListener("click", () => {
        const jumpStep = Number(card.dataset.jumpStep);
        if (!Number.isNaN(jumpStep) && onSelectStep) onSelectStep(jumpStep);
      });
    });

    renderMath(container);
  }

  return { render };
})();
