/**
 * ACD-MMKT v3 / v3.1 Four-Tier Quantitative Evidence Visualization Suite.
 *
 * Renders all four tiers of E_t for step t:
 * - Peer Model Delta Strip (v3 vs v3.1) + Markdown/JSON Export.
 * - Tier 1: Live 2PL-IRT Item Characteristic Curve (ICC) with offline b_q^IRT reference,
 *           a_IRT readout, and interactive Counterfactual Monotonicity & Missing-Image Probe.
 * - Tier 2: Dynamic 3-term LLTM (v3) or 4-term LLTM-R (v3.1 with epsilon_q) Waterfall.
 * - Tier 3: Cognitive Gate (lambda_q), Solution Visual Gate (gate_s), Signed Visual Load,
 *           Interactive 7x7 Cross-Modal Patch Heatmap (bidirectional Patch <-> Token),
 *           and XES3G5M compound-word Chinese-to-English Hover & Inline Glosses.
 * - Tier 4: Per-Head (Mean / H1..H4) Causal History Attention Chart, Ebbinghaus decay table,
 *           pairwise elapsed time formatting, and clickable Top-8 historical interactions.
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
  // Tier 1: 2PL-IRT Item Characteristic Curve (ICC) + Offline b_q^IRT
  // ------------------------------------------------------------------
  function renderTier1Icc(host, t1, activeColor) {
    const width = Math.max(360, host.clientWidth || 480);
    const height = 198;
    const padL = 44, padR = 18, padT = 16, padB = 30;
    const plotW = width - padL - padR;
    const plotH = height - padT - padB;

    const thetaU = t1.theta;
    const tildeMu = t1.tilde_mu;
    const a = Math.max(0.05, t1.a_disc);
    const pHat = t1.p_hat_live;
    const bIrt = t1.b_q_irt;

    let minAnchor = Math.min(thetaU, tildeMu);
    let maxAnchor = Math.max(thetaU, tildeMu);
    if (bIrt !== null && bIrt !== undefined) {
      minAnchor = Math.min(minAnchor, bIrt);
      maxAnchor = Math.max(maxAnchor, bIrt);
    }
    const center = 0.5 * (minAnchor + maxAnchor);
    const halfSpan = Math.max(3.2, (maxAnchor - minAnchor) * 0.65 + 1.8);
    const xMin = center - halfSpan;
    const xMax = center + halfSpan;
    const xMap = (th) => padL + ((th - xMin) / (xMax - xMin)) * plotW;
    const yMap = (p) => padT + (1.0 - p) * plotH;
    const sigmoid = (z) => 1.0 / (1.0 + Math.exp(-Math.max(-30, Math.min(30, z))));

    host.innerHTML = "";
    const svg = svgEl("svg", { viewBox: `0 0 ${width} ${height}`, height }, host);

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

    let dCurve = "";
    const steps = 90;
    for (let i = 0; i <= steps; i++) {
      const th = xMin + (i / steps) * (xMax - xMin);
      const p = sigmoid(a * (th - tildeMu));
      const px = xMap(th).toFixed(1);
      const py = yMap(p).toFixed(1);
      dCurve += `${i === 0 ? "M" : "L"}${px},${py} `;
    }
    svgEl("path", { d: dCurve.trim(), fill: "none", stroke: activeColor, "stroke-width": 2.4 }, svg);

    // Offline Fold-0 2PL-IRT reference difficulty b_q^IRT (amber diamond on p=0.5)
    if (bIrt !== null && bIrt !== undefined) {
      const xB = xMap(bIrt);
      const yMid = yMap(0.5);
      svgEl("line", {
        x1: xB, x2: xB, y1: padT + 8, y2: padT + plotH,
        stroke: "#d97706", "stroke-width": 1.2, "stroke-dasharray": "2 2", "stroke-opacity": 0.8,
      }, svg);
      svgEl("polygon", {
        points: `${xB},${yMid - 5} ${xB + 5},${yMid} ${xB},${yMid + 5} ${xB - 5},${yMid}`,
        fill: "#f59e0b", stroke: "#78350f", "stroke-width": 1,
      }, svg);
      const bLbl = svgEl("text", {
        x: xB, y: padT + 9, "text-anchor": "middle",
        fill: "#b45309", "font-size": "9.5", "font-weight": "700", "font-family": "var(--font-mono)",
      }, svg);
      bLbl.textContent = `b_IRT=${fmtNum(bIrt, 2)}`;
    }

    // Model difficulty vertical line (tilde_mu)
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
      stroke: activeColor, "stroke-width": 1.4, "stroke-dasharray": "3 2",
    }, svg);
    svgEl("line", {
      x1: padL, x2: xTh, y1: yTh, y2: yTh,
      stroke: activeColor, "stroke-width": 1.1, "stroke-dasharray": "2 2",
    }, svg);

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

    svgEl("circle", {
      cx: xTh, cy: yTh, r: 5.5,
      fill: activeColor, stroke: "#fff", "stroke-width": 1.8,
    }, svg);
    const thLbl = svgEl("text", {
      x: xTh, y: padT + plotH + 25, "text-anchor": "middle",
      fill: activeColor, "font-size": "10", "font-weight": "700", "font-family": "var(--font-mono)",
    }, svg);
    thLbl.textContent = `θ=${fmtNum(thetaU, 2)}`;

    // Baseline horizontal reference ticks on left axis
    const preds = t1.baseline_preds || {};
    const baseTicks = BASELINE_MODEL_KEYS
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
  // Counterfactual Monotonicity & Missing-Image Probe Renderer
  // ------------------------------------------------------------------
  function renderCounterfactualResult(host, cfData, activeColor) {
    if (!host || !cfData) return;
    const sw = cfData.difficulty_sweep;
    const ni = cfData.missing_image_ablation;
    const rows = sw.rows || [];

    const maxDth = sw.max_abs_delta_theta;
    const exactZero = maxDth < 1e-6;
    const monoBadge = sw.monotonic_pass_all
      ? '<span class="tag tag-emerald">Strict Monotonicity Verified (∂p̂/∂μ̃ &lt; 0)</span>'
      : '<span class="tag tag-red">Monotonicity Violation Detected</span>';
    const decoupleBadge = exactZero
      ? `<span class="tag tag-emerald mono">dθ/dμ̃ = 0.0000 (max |Δθ| = ${maxDth.toExponential(1)})</span>`
      : `<span class="tag tag-amber mono">Query-Coupled Drift: max |Δθ| = ${maxDth.toExponential(2)}</span>`;

    const tableRows = rows
      .map((r) => `
        <tr style="${r.delta === 0 ? "background:#eff6ff;font-weight:700;" : ""}">
          <td>${fmtNum(r.delta, 2, true)}</td>
          <td>${fmtNum(r.tilde_mu_cf, 3)}</td>
          <td>${fmtNum(r.theta_cf, 4, true)}</td>
          <td style="color:${Math.abs(r.delta_theta) < 1e-6 ? "var(--green)" : "var(--amber)"};">${fmtNum(r.delta_theta, 4, true)}</td>
          <td><b>${r.p_hat_cf.toFixed(4)}</b></td>
        </tr>
      `)
      .join("");

    let missingImgHtml = `
      <div class="stat-mini-box" style="padding:10px;">
        <div class="sub-block-title" style="margin-bottom:4px;"><span>Missing-Image Counterfactual (m<sub>img</sub><sup>q</sup>: 1 → 0)</span></div>
        <div class="muted" style="font-size:11.5px;">Text-only question (no stem diagram to ablate).</div>
      </div>
    `;
    if (ni) {
      missingImgHtml = `
        <div class="stat-mini-box" style="padding:10px;">
          <div class="sub-block-title" style="margin-bottom:6px;">
            <span>Missing-Image Ablation (m<sub>img</sub><sup>q</sup>: 1 → 0)</span>
            ${ni.decision_flipped ? '<span class="tag tag-red">Decision Flipped</span>' : '<span class="tag tag-neutral">Same Decision</span>'}
          </div>
          <div class="mono" style="font-size:11.5px;display:flex;flex-direction:column;gap:4px;">
            <div>p̂<sub>t</sub>: <b>${ni.p_hat_orig.toFixed(4)}</b> → <b>${ni.p_hat_no_img.toFixed(4)}</b> (Δ=${fmtNum(ni.delta_p_hat, 4, true)})</div>
            <div>μ̃<sub>q</sub>: ${fmtNum(ni.tilde_mu_orig, 3)} → ${fmtNum(ni.tilde_mu_no_img, 3)} (Δ=${fmtNum(ni.delta_tilde_mu, 3, true)})</div>
            <div>θ<sub>u,t</sub>: ${fmtNum(ni.theta_orig, 3)} → ${fmtNum(ni.theta_no_img, 3)} (Δ=${fmtNum(ni.delta_theta, 3, true)})</div>
            <div>a<sub>q</sub>: ${ni.a_disc_orig.toFixed(3)} → ${ni.a_disc_no_img.toFixed(3)}</div>
          </div>
        </div>
      `;
    }

    host.innerHTML = `
      <div style="display:flex;gap:6px;flex-wrap:wrap;align-items:center;justify-content:space-between;">
        <span style="font-weight:700;font-size:12px;">Live Counterfactual Difficulty Perturbation Sweep (Q_${cfData.q_id}, Step ${cfData.step})</span>
        <div style="display:flex;gap:6px;flex-wrap:wrap;">${decoupleBadge}${monoBadge}</div>
      </div>
      <div class="cf-grid">
        <div>
          <table class="cf-table">
            <thead>
              <tr><th>δ<sub>μ</sub></th><th>μ̃ + δ</th><th>θ<sub>cf</sub></th><th>Δθ</th><th>p̂<sub>cf</sub></th></tr>
            </thead>
            <tbody>${tableRows}</tbody>
          </table>
        </div>
        <div style="display:flex;flex-direction:column;gap:8px;">
          <div id="cf-sweep-svg-host" class="svg-host"></div>
          ${missingImgHtml}
        </div>
      </div>
    `;

    // Render compact SVG showing flat theta_cf vs monotonic p_hat_cf
    const svgHost = host.querySelector("#cf-sweep-svg-host");
    if (svgHost && rows.length > 0) {
      const W = 280, H = 112, pL = 34, pR = 14, pT = 12, pB = 20;
      const pw = W - pL - pR, ph = H - pT - pB;
      const svg = svgEl("svg", { viewBox: `0 0 ${W} ${H}`, height: H }, svgHost);
      const xM = (i) => pL + (i / (rows.length - 1)) * pw;
      const yP = (p) => pT + (1.0 - p) * ph;

      [0.0, 0.5, 1.0].forEach((pv) => {
        const yy = yP(pv);
        svgEl("line", { x1: pL, x2: W - pR, y1: yy, y2: yy, stroke: pv === 0.5 ? "#94a3b8" : "#e2e8f0" }, svg);
        const lb = svgEl("text", { x: pL - 4, y: yy + 3, "text-anchor": "end", fill: "#64748b", "font-size": "9", "font-family": "var(--font-mono)" }, svg);
        lb.textContent = pv.toFixed(1);
      });

      let dP = "";
      rows.forEach((r, idx) => {
        dP += `${idx === 0 ? "M" : "L"}${xM(idx).toFixed(1)},${yP(r.p_hat_cf).toFixed(1)} `;
      });
      svgEl("path", { d: dP.trim(), fill: "none", stroke: activeColor, "stroke-width": 2.2 }, svg);
      rows.forEach((r, idx) => {
        svgEl("circle", { cx: xM(idx), cy: yP(r.p_hat_cf), r: r.delta === 0 ? 4 : 2.6, fill: activeColor }, svg);
        if (idx === 0 || idx === 3 || idx === rows.length - 1) {
          const xt = svgEl("text", { x: xM(idx), y: H - 5, "text-anchor": "middle", fill: "#64748b", "font-size": "9", "font-family": "var(--font-mono)" }, svg);
          xt.textContent = `${r.delta >= 0 ? "+" : ""}${r.delta}`;
        }
      });
    }
  }

  // ------------------------------------------------------------------
  // Tier 2: Additive Difficulty Decomposition Waterfall (3-term v3 or 4-term LLTM-R v3.1)
  // ------------------------------------------------------------------
  function renderTier2Waterfall(host, t2, hasStemImg, activeColor) {
    const width = Math.max(360, host.clientWidth || 480);
    const height = 192;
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
    if (t2.formula_type === "lltm_r_4term" && t2.epsilon_q !== null && t2.epsilon_q !== undefined) {
      steps.push({
        main: "+ε",
        subLabel: "q",
        html: "+ε<sub>q</sub> (LLTM-R)",
        sub: t2.is_seen_in_train ? "Item Resid" : "Unseen (0)",
        val: t2.epsilon_q,
        kind: "epsilon",
      });
    }
    steps.push({ main: "= μ̃", subLabel: "q", html: "= μ̃<sub>q</sub>", sub: "Total Logit", val: t2.tilde_mu_reconstructed, kind: "total" });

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
    const barW = Math.min(46, slotW * 0.56);

    bars.forEach((b, idx) => {
      const cx = padL + slotW * (idx + 0.5);
      const bx = cx - barW / 2;
      const topY = Math.min(yMap(b.y0), yMap(b.y1));
      const botY = Math.max(yMap(b.y0), yMap(b.y1));
      const bh = Math.max(2, botY - topY);

      let fill = "#64748b";
      if (b.kind === "anchor") fill = "#475569";
      else if (b.kind === "total") fill = activeColor;
      else if (b.kind === "epsilon") fill = "#7c3aed";
      else fill = b.val >= 0 ? "#dc2626" : "#059669";

      const rect = svgEl("rect", {
        x: bx, y: topY, width: barW, height: bh, rx: 4, fill, "fill-opacity": "0.88",
      }, svg);

      if (idx < bars.length - 1) {
        const nextCx = padL + slotW * (idx + 1.5);
        const yEnd = yMap(b.y1);
        svgEl("line", {
          x1: bx + barW, x2: nextCx - barW / 2, y1: yEnd, y2: yEnd,
          stroke: "#cbd5e1", "stroke-dasharray": "3 2",
        }, svg);
      }

      const valText = (b.kind === "delta" || b.kind === "epsilon") ? fmtNum(b.val, 3, true) : fmtNum(b.val, 3);
      const valY = b.y1 >= b.y0 ? topY - 5 : botY + 11;
      const vt = svgEl("text", {
        x: cx, y: valY, "text-anchor": "middle",
        fill: "#0f172a", "font-size": "9.5", "font-weight": "700", "font-family": "var(--font-mono)",
      }, svg);
      vt.textContent = valText;

      const xl = svgEl("text", {
        x: cx, y: height - 18, "text-anchor": "middle",
        fill: "#334155", "font-size": "10", "font-weight": "700", "font-family": "var(--font-mono)",
      }, svg);
      xl.textContent = b.main;
      const subSpan = svgEl("tspan", { "baseline-shift": "sub", "font-size": "7.5" }, xl);
      subSpan.textContent = b.subLabel;
      const sl = svgEl("text", {
        x: cx, y: height - 4, "text-anchor": "middle",
        fill: "#64748b", "font-size": "9",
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
    const cellSize = 32;

    if (smoothMode) {
      const off = document.createElement("canvas");
      off.width = 7;
      off.height = 7;
      const octx = off.getContext("2d");
      const imgData = octx.createImageData(7, 7);
      for (let i = 0; i < 49; i++) {
        const isVal = !validMask49 || validMask49[i];
        const norm = isVal ? Math.max(0, Math.min(1, weights49[i] / maxW)) : 0;
        const r = 255;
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

  function resolveTokenGlossInfo(tok, glossMap, runtimeGlossCache) {
    const wordText = tok.word_text || tok.text;
    const cText = tok.text;

    const fromRuntimeWord = runtimeGlossCache && runtimeGlossCache.get(wordText);
    const fromRuntimeChar = runtimeGlossCache && runtimeGlossCache.get(cText);
    const fromServerWord = glossMap && glossMap[wordText];
    const fromServerChar = glossMap && glossMap[cText];

    const wordEntry = fromRuntimeWord || fromServerWord || (tok.lexicon_gloss ? { gloss: tok.lexicon_gloss, source: "math_lexicon" } : null);
    const charEntry = fromRuntimeChar || fromServerChar || (tok.char_gloss ? { gloss: tok.char_gloss, source: "math_lexicon" } : null);

    return {
      wordText,
      wordGloss: wordEntry ? (typeof wordEntry === "string" ? wordEntry : wordEntry.gloss) : "",
      wordSource: wordEntry && typeof wordEntry === "object" ? wordEntry.source : "",
      charGloss: charEntry ? (typeof charEntry === "string" ? charEntry : charEntry.gloss) : "",
    };
  }

  function renderInlineTokenStream(tokens, dataset, glossMap = {}, tokenDisplayMode = "hover", runtimeGlossCache = null) {
    if (!tokens || tokens.length === 0) return '<span class="muted">No token distribution</span>';
    const maxW = Math.max(1e-6, ...tokens.filter((t) => !t.is_special).map((t) => t.weight));
    const parts = [];
    const isZh = dataset === "xes3g5m";

    tokens.forEach((tok, listPos) => {
      if (tok.is_special) {
        parts.push(`<span class="att-token-spec">${escapeHtml(tok.text)}</span>`);
        return;
      }
      const space = tok.has_space_before ? " " : "";
      const norm = Math.min(1, tok.weight / maxW);
      const bgAlpha = norm > 0.08 ? (0.08 + 0.65 * Math.pow(norm, 0.75)).toFixed(3) : "0";
      const gInfo = isZh ? resolveTokenGlossInfo(tok, glossMap, runtimeGlossCache) : { wordText: tok.text, wordGloss: "", wordSource: "", charGloss: "" };

      const spanId = tok.span_id !== undefined ? tok.span_id : tok.idx;
      const tokHtml = `${space}<span class="att-token" data-tok-idx="${tok.idx}" data-span-id="${spanId}" data-tok-text="${escapeHtml(tok.text)}" data-word-text="${escapeHtml(gInfo.wordText)}" data-tok-weight="${tok.weight.toFixed(5)}" data-word-gloss="${escapeHtml(gInfo.wordGloss)}" data-word-source="${escapeHtml(gInfo.wordSource)}" data-char-gloss="${escapeHtml(gInfo.charGloss)}" style="background:rgba(245, 158, 11, ${bgAlpha});">${escapeHtml(tok.text)}</span>`;

      if (isZh && tokenDisplayMode === "inline") {
        // Show ruby EN gloss once per compound word span (at its first token)
        const prevTok = listPos > 0 ? tokens[listPos - 1] : null;
        const isSpanStart = !prevTok || prevTok.span_id !== spanId;
        const shortGloss = isSpanStart && gInfo.wordGloss ? gInfo.wordGloss : "";
        if (shortGloss) {
          parts.push(`<span class="att-token-ruby"><span class="att-ruby-gloss" title="${escapeHtml(shortGloss)}">${escapeHtml(shortGloss)}</span>${tokHtml}</span>`);
        } else {
          parts.push(tokHtml);
        }
      } else {
        parts.push(tokHtml);
      }
    });
    return parts.join("");
  }

  function renderKwBars(words, glossMap = {}, runtimeGlossCache = null) {
    if (!words || words.length === 0) return '<div class="muted">No attended words</div>';
    const maxW = Math.max(1e-6, ...words.map((w) => w.weight));
    return words
      .map((w) => {
        const pct = Math.min(100, (w.weight / maxW) * 100);
        const rt = runtimeGlossCache && runtimeGlossCache.get(w.text);
        const glObj = rt || glossMap[w.text];
        const gl = w.gloss_en || (glObj ? (typeof glObj === "string" ? glObj : glObj.gloss) : "") || w.lexicon_gloss || "";
        return `
          <div class="kw-row" title="${escapeHtml(w.text + (gl ? ` (${gl})` : ""))}: β = ${w.weight.toFixed(5)}">
            <span class="kw-label">${escapeHtml(w.text)}${gl ? `<span class="muted"> · ${escapeHtml(gl)}</span>` : ""}</span>
            <div class="kw-track"><div class="kw-fill" style="width:${pct.toFixed(1)}%"></div></div>
            <span class="mono" style="text-align:right;">${w.weight.toFixed(4)}</span>
          </div>
        `;
      })
      .join("");
  }

  // ------------------------------------------------------------------
  // Tier 4: Full Causal History Attention Distribution SVG (Mean or Head h)
  // ------------------------------------------------------------------
  function renderTier4HistoryChart(host, t4, activeHead = "mean", onSelectStep = null) {
    const items = t4.all_history || [];
    if (items.length === 0) {
      host.innerHTML = '<div class="muted" style="padding:12px 0;">Empty history at initial step (uses learned prior state h<sub>init</sub>).</div>';
      return;
    }

    const headIdx = activeHead === "mean" ? null : Number(activeHead);
    const getAlpha = (hi) => {
      if (headIdx !== null && Array.isArray(hi.alpha_heads) && hi.alpha_heads[headIdx] !== undefined) {
        return hi.alpha_heads[headIdx];
      }
      return hi.alpha_weight;
    };

    const width = Math.max(380, host.clientWidth || 500);
    const height = 152;
    const padL = 42, padR = 14, padT = 18, padB = 24;
    const plotW = width - padL - padR;
    const plotH = height - padT - padB;

    const maxAlpha = Math.max(0.05, ...items.map((d) => getAlpha(d))) * 1.12;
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
      const aVal = getAlpha(hi);
      const cx = padL + slotW * (idx + 0.5);
      const topY = yMap(aVal);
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

      if (hi.same_kc && aVal > maxAlpha * 0.08) {
        svgEl("circle", { cx, cy: topY - 4, r: 2.3, fill: "#d97706" }, svg);
      }

      rect.addEventListener("mousemove", (ev) => {
        const durStr = fmtDurationSec(hi.pairwise_elapsed_sec);
        const flags = [
          hi.kc_first_flag ? "First-KC" : "",
          hi.batch_flag ? "Batch" : "",
        ].filter(Boolean).join(" · ");
        const headLbl = headIdx !== null ? `Head ${headIdx + 1} α` : "Mean α<sub>ret</sub>";
        showChartTooltip(
          ev.clientX,
          ev.clientY,
          `<div class="mono" style="font-weight:700;">History Step ${hi.global_step} · Q_${hi.q_id}</div>
           <div>Outcome: <b>${hi.r === 1 ? "Correct (1)" : "Incorrect (0)"}</b> · ${hi.same_kc ? '<span style="color:#fbbf24;">★ Same KC</span>' : "Diff KC"}</div>
           <div class="mono" style="margin-top:3px;font-size:11px;">
             ${headLbl} = <b>${aVal.toFixed(4)}</b> (Mean=${hi.alpha_weight.toFixed(4)})<br/>
             Item μ<sub>q</sub> = ${hi.mu_q.toFixed(3)} · Δstep = ${hi.step_distance} · Δt = ${durStr}<br/>
             CogDist d(t,τ) = ${hi.cognitive_distance.toFixed(2)}${flags ? ` · ${flags}` : ""}
           </div>
           <div class="muted" style="font-size:10px;margin-top:2px;">Click bar to jump to step ${hi.global_step}</div>`
        );
      });
      rect.addEventListener("mouseleave", hideChartTooltip);
      rect.addEventListener("click", () => onSelectStep && onSelectStep(hi.global_step));
    });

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

  function renderEbbinghausReadout(t4) {
    const ebb = t4.ebbinghaus_params || {};
    if (ebb.decay_mode === "pairwise_realtime") {
      const nH = ebb.num_heads || (ebb.theta_step_heads || []).length;
      const rows = Array.from({ length: nH }, (_, h) => `
        <tr>
          <td>H${h + 1}</td>
          <td>${(ebb.theta_step_heads[h] ?? 0).toFixed(3)}</td>
          <td>${(ebb.theta_time_heads[h] ?? 0).toFixed(3)}</td>
          <td>${(ebb.theta_kc_heads[h] ?? 0).toFixed(3)}</td>
          <td>${fmtNum(ebb.eta_first_heads[h] ?? 0, 3, true)}</td>
          <td>${fmtNum(ebb.eta_batch_heads[h] ?? 0, 3, true)}</td>
        </tr>
      `).join("");
      return `
        <div class="muted mono" style="font-size:11px;margin-bottom:4px;">
          Pairwise Real-Time Ebbinghaus (C10) · H = ${t4.attention_entropy.toFixed(2)} nats (e<sup>H</sup>=${t4.effective_history_steps.toFixed(1)} steps) · Window: ${t4.total_history_in_window} (ctx<sub>start</sub>=${t4.context_start})
        </div>
        <table class="ebb-head-table">
          <thead>
            <tr>
              <th>Head</th>
              <th>θ<sub>step</sub></th>
              <th>θ<sub>time</sub></th>
              <th>θ<sub>kc</sub></th>
              <th>η<sub>first</sub></th>
              <th>η<sub>batch</sub></th>
            </tr>
          </thead>
          <tbody>${rows}</tbody>
        </table>
      `;
    }
    return `
      <div class="muted mono" style="font-size:11px;margin-bottom:6px;">
        Legacy Ebbinghaus: θ̄=${(ebb.mean_theta_decay ?? 0).toFixed(3)} · γ<sub>time</sub>=${(ebb.gamma_time ?? 0).toFixed(3)} · γ<sub>kc</sub>=${(ebb.gamma_kc ?? 0).toFixed(3)} · e<sup>H</sup>=${(t4.effective_history_steps ?? 0).toFixed(1)} steps | History: ${t4.total_history_in_window} (ctx<sub>start</sub>=${t4.context_start})
      </div>
    `;
  }

  function buildTokenTooltipHtml(el, branchLabel, isZh) {
    const tokText = el.dataset.tokText || "";
    const wordText = el.dataset.wordText || tokText;
    const wStr = el.dataset.tokWeight || "0";
    const idxStr = el.dataset.tokIdx || "";
    const wordGloss = el.dataset.wordGloss || "";
    const wordSource = el.dataset.wordSource || "";
    const charGloss = el.dataset.charGloss || "";

    const srcBadgeMap = {
      ollama_context: "Ollama Context",
      ollama_cached: "Ollama Cached",
      math_lexicon: "Math Lexicon",
    };
    const srcLabel = srcBadgeMap[wordSource] || (wordGloss ? "Lexicon" : "");

    if (!isZh) {
      return `Token <b>"${escapeHtml(tokText)}"</b> (idx=${idxStr})<br/>${branchLabel} = <span class="mono">${wStr}</span>`;
    }

    const isCompound = wordText && wordText !== tokText;
    const wordLine = isCompound
      ? `Word <b>"${escapeHtml(wordText)}"</b> · Char <b>"${escapeHtml(tokText)}"</b> (idx=${idxStr})`
      : `Token <b>"${escapeHtml(tokText)}"</b> (idx=${idxStr})`;
    const glossLine = wordGloss
      ? `<div style="margin-top:3px;color:#93c5fd;"><b>EN:</b> "${escapeHtml(wordGloss)}" ${srcLabel ? `<span style="opacity:0.75;font-size:10px;">[${srcLabel}]</span>` : ""}</div>`
      : /[\u4e00-\u9fff]/.test(wordText)
      ? `<div style="margin-top:3px;color:#fbbf24;">Translating "${escapeHtml(wordText)}"...</div>`
      : "";
    const charLine = charGloss && isCompound
      ? `<div style="font-size:10.5px;color:#cbd5e1;">Char "${escapeHtml(tokText)}": ${escapeHtml(charGloss)}</div>`
      : "";

    return `${wordLine}<br/>${branchLabel} = <span class="mono">${wStr}</span>${glossLine}${charLine}`;
  }

  // ------------------------------------------------------------------
  // Master Evidence Suite Renderer
  // ------------------------------------------------------------------
  function render({
    dataset,
    activeModel = "acd_mmkt_v3",
    evidence,
    tier4Head = "mean",
    tokenDisplayMode = "hover",
    runtimeGlossCache = null,
    onSelectStep,
    onChangeTier4Head,
    onChangeTokenDisplayMode,
    onRequestTokenGloss,
    onRunCounterfactuals,
  }) {
    const container = document.getElementById("evidence-panel");
    if (!container || !evidence) return;

    const q = evidence.question;
    const t1 = evidence.tier1_psychometrics;
    const t2 = evidence.tier2_difficulty;
    const t3 = evidence.tier3_multimodal;
    const t4 = evidence.tier4_history;
    const glossMap = t3.token_glosses || q.token_glosses || {};
    const activeMeta = MODEL_META[activeModel] || MODEL_META.acd_mmkt_v3;
    const arch = evidence.architecture_profile || {};
    const peer = evidence.peer_model_snapshot || null;
    const isZh = dataset === "xes3g5m";

    const faithBadge = t1.prediction_faithful
      ? '<span class="tag tag-emerald">100% IRT Faithful (p̂ ≥ 0.5 ⇔ θ ≥ μ̃)</span>'
      : '<span class="tag tag-red">Faithfulness Mismatch</span>';
    const decoupleBadge = t1.query_decoupled
      ? '<span class="tag tag-emerald mono" title="Query x_query = c_C + d_q decoupled from tilde_mu">dθ/dμ̃ ≡ 0 (C12)</span>'
      : '<span class="tag tag-amber mono" title="Original v3 query x_t = c_C + mu_q * d_q">Coupled Query</span>';

    const conceptChipMap = {
      hgnn_2layer: "2-Layer HGNN",
      pairwise_gcn: "1-Layer Pairwise GCN (C5)",
      zero_layer_semantic: "0-Layer Semantic KC (C5)",
    };
    const archChips = [
      `<span class="tag ${evidence.model_version === "v3_1" ? "tag-pink" : "tag-blue"}">${escapeHtml(activeMeta.name)}</span>`,
      `<span class="tag tag-neutral">${conceptChipMap[arch.concept_mode] || escapeHtml(arch.concept_mode || "")}</span>`,
      `<span class="tag tag-neutral">${t2.formula_type === "lltm_r_4term" ? "LLTM-R (4-Term + ε_q)" : "LLTM (3-Term)"}</span>`,
      `<span class="tag tag-neutral">${arch.decay_mode === "pairwise_realtime" ? "Pairwise Real-Time Decay" : "Legacy Ebbinghaus"}</span>`,
    ].join("");

    let peerDeltaHtml = "";
    if (peer) {
      const dp = t1.p_hat - peer.p_hat;
      const dth = t1.theta - peer.theta;
      const dmu = t1.tilde_mu - peer.tilde_mu;
      const da = t1.a_disc - peer.a_disc;
      const dShare = (t4.same_kc_attention_share - peer.same_kc_attention_share) * 100.0;
      peerDeltaHtml = `
        <div class="peer-delta-strip">
          <div class="peer-delta-cell">
            <div class="peer-delta-label">vs. ${escapeHtml(peer.display_name)}</div>
            <div class="peer-delta-val">Δp̂ = ${fmtNum(dp, 4, true)}</div>
          </div>
          <div class="peer-delta-cell">
            <div class="peer-delta-label">Δθ (Ability)</div>
            <div class="peer-delta-val">${fmtNum(dth, 4, true)}</div>
          </div>
          <div class="peer-delta-cell">
            <div class="peer-delta-label">Δμ̃ (Difficulty)</div>
            <div class="peer-delta-val">${fmtNum(dmu, 4, true)}</div>
          </div>
          <div class="peer-delta-cell">
            <div class="peer-delta-label">Δa<sub>q</sub> (Discrim)</div>
            <div class="peer-delta-val">${fmtNum(da, 4, true)}</div>
          </div>
          <div class="peer-delta-cell">
            <div class="peer-delta-label">Δ Same-KC Attn</div>
            <div class="peer-delta-val">${fmtNum(dShare, 1, true)}%</div>
          </div>
        </div>
      `;
    }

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

    const solGateHtml = t3.has_sol_image
      ? `
        <div class="stat-mini-box" style="margin-bottom:10px;">
          <div class="stat-mini-label">Solution Visual Gate gatē<sub>s</sub> = ${(t3.bar_gate_s || 0).toFixed(4)} (${(100 - (t3.bar_gate_s || 0) * 100).toFixed(1)}% Text / ${((t3.bar_gate_s || 0) * 100).toFixed(1)}% Sol Img)</div>
          <div style="height:8px;border-radius:4px;overflow:hidden;display:flex;background:#e2e8f0;margin-top:4px;">
            <div style="width:${(100 - (t3.bar_gate_s || 0) * 100).toFixed(1)}%;background:#64748b;"></div>
            <div style="width:${((t3.bar_gate_s || 0) * 100).toFixed(1)}%;background:#7c3aed;"></div>
          </div>
        </div>
      `
      : "";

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
        const tempTag = `<span class="tag tag-neutral mono">Δt ${fmtDurationSec(hi.pairwise_elapsed_sec)}</span>`;
        const kcFirstTag = hi.kc_first_flag ? '<span class="tag tag-blue">First-KC</span>' : "";
        return `
          <div class="history-card" data-jump-step="${hi.global_step}" title="Jump to step ${hi.global_step}">
            <div class="history-card-top">
              <div style="display:flex;gap:5px;align-items:center;flex-wrap:wrap;">
                <span class="mono" style="font-weight:700;">Step ${hi.global_step} · Q_${hi.q_id}</span>
                <span class="tag ${hi.r === 1 ? "tag-emerald" : "tag-red"}">${hi.r === 1 ? "Correct (1)" : "Wrong (0)"}</span>
                ${hi.same_kc ? '<span class="tag tag-amber">★ Same KC</span>' : '<span class="tag tag-neutral">Diff KC</span>'}
                ${tempTag}${kcFirstTag}${pdTags}
              </div>
              <div class="mono" style="font-size:11.5px;font-weight:700;color:${activeMeta.color};">
                α = ${hi.alpha_weight.toFixed(4)}
              </div>
            </div>
            <div class="history-card-preview">
              ${escapeHtml(snippet)}
              <span class="mono muted" style="margin-left:6px;">[μ<sub>q</sub>=${hi.mu_q.toFixed(3)} · d(t,τ)=${hi.cognitive_distance.toFixed(2)}]</span>
            </div>
          </div>
        `;
      })
      .join("");

    const notesHtml = (evidence.comparative_notes || [])
      .map((n) => `<li>${escapeHtml(n)}</li>`)
      .join("");

    const tier2Formula =
      t2.formula_type === "lltm_r_4term"
        ? "$\\tilde{\\mu}_q = \\mu_{\\text{concept}} + \\Delta\\mu_{\\text{stem}} + \\Delta\\mu_{\\text{sol}} + \\epsilon_q$"
        : "$\\tilde{\\mu}_q = \\mu_{\\text{concept}} + \\Delta\\mu_{\\text{stem}} + \\Delta\\mu_{\\text{sol}}$";

    const epsBadge =
      t2.epsilon_q !== null && t2.epsilon_q !== undefined
        ? `<span class="tag ${t2.is_seen_in_train ? "tag-purple" : "tag-neutral"} mono">ε<sub>q</sub>=${fmtNum(t2.epsilon_q, 3, true)} (${t2.is_seen_in_train ? "Seen" : "Unseen=0"})</span>`
        : "";

    const irtDiffRef =
      t2.b_q_irt !== null && t2.b_q_irt !== undefined
        ? ` · b<sub>IRT</sub>=${fmtNum(t2.b_q_irt, 3, true)}`
        : "";
    const irtDiscSub =
      t1.a_q_irt !== null && t1.a_q_irt !== undefined
        ? `<div class="muted mono" style="font-size:10px;">a<sub>IRT</sub>=${fmtNum(t1.a_q_irt, 3)}</div>`
        : "";

    const exportMdUrl = ApiClient.exportEvidenceUrl(dataset, evidence.uid, evidence.step, activeModel, "markdown");
    const exportJsonUrl = ApiClient.exportEvidenceUrl(dataset, evidence.uid, evidence.step, activeModel, "json");

    const tokenModeToggle = isZh
      ? `<div class="head-selector-group">
           <button class="pill-btn ${tokenDisplayMode === "hover" ? "active" : ""}" data-tok-mode="hover" title="Show English glosses on hover tooltip">Hover EN</button>
           <button class="pill-btn ${tokenDisplayMode === "inline" ? "active" : ""}" data-tok-mode="inline" title="Show inline English ruby glosses above Chinese words">Inline EN</button>
         </div>`
      : "";

    container.innerHTML = `
      <div class="card-header">
        <div>
          <h2 style="margin:0;font-size:15px;">${escapeHtml(activeMeta.name)} Evidence Package $\\mathcal{E}_{${evidence.step}}$</h2>
          <div class="arch-chip-strip">${archChips}</div>
        </div>
        <div style="display:flex;gap:6px;align-items:center;">
          <a class="mini-btn" href="${escapeHtml(exportMdUrl)}" download style="text-decoration:none;">↓ Export MD</a>
          <a class="mini-btn" href="${escapeHtml(exportJsonUrl)}" download style="text-decoration:none;">↓ JSON</a>
        </div>
      </div>

      <div class="panel-body">
        ${peerDeltaHtml}

        <!-- Comparative Synthesis -->
        <div class="sub-block" style="background:#f0f9ff;border-color:#bae6fd;">
          <div class="sub-block-title"><span>Diagnostic Contrast Summary</span></div>
          <ul class="notes-list">${notesHtml}</ul>
        </div>

        <!-- Tier 1: Psychometric Equilibrium -->
        <div class="tier-section">
          <div class="tier-header">
            <div class="tier-title"><span class="tier-num">TIER 1</span><span>Psychometric Equilibrium (Monotonic 2PL-IRT)</span></div>
            <div style="display:flex;gap:5px;flex-wrap:wrap;">${decoupleBadge}${faithBadge}</div>
          </div>
          <div class="metric-grid-4">
            <div class="stat-mini-box"><div class="stat-mini-label">Ability θ<sub>u,t</sub></div><div class="stat-mini-val" style="color:${activeMeta.color};">${fmtNum(t1.theta, 4, true)}</div></div>
            <div class="stat-mini-box"><div class="stat-mini-label">Difficulty μ̃<sub>q,t</sub></div><div class="stat-mini-val" style="color:var(--red);">${fmtNum(t1.tilde_mu, 4, true)}</div></div>
            <div class="stat-mini-box"><div class="stat-mini-label">Gap Δ (θ − μ̃)</div><div class="stat-mini-val" style="color:${t1.delta_gap >= 0 ? "var(--green)" : "var(--red)"};">${fmtNum(t1.delta_gap, 4, true)}</div></div>
            <div class="stat-mini-box"><div class="stat-mini-label">Discrim a<sub>q</sub></div><div class="stat-mini-val">${fmtNum(t1.a_disc, 4)}</div>${irtDiscSub}</div>
          </div>
          <div id="tier1-icc-host" class="svg-host"></div>
          <div style="margin-top:8px;display:flex;align-items:center;justify-content:space-between;gap:8px;flex-wrap:wrap;">
            <button id="btn-run-cf-probe" class="secondary-btn" style="font-size:11.5px;padding:5px 10px;">
              ⚡ Run Counterfactual Monotonicity &amp; Missing-Image Probe
            </button>
            <span class="muted" style="font-size:11px;">Tests dθ/dμ̃ invariance across δ ∈ [-1.0, +1.0]${t3.has_stem_image ? " &amp; m_img^q → 0" : ""}</span>
          </div>
          <div id="cf-probe-host" class="cf-probe-panel hidden"></div>
        </div>

        <!-- Tier 2: Difficulty Source Anatomy -->
        <div class="tier-section">
          <div class="tier-header">
            <div class="tier-title"><span class="tier-num">TIER 2</span><span>Identifiable Difficulty Anatomy (${tier2Formula})</span></div>
            <div style="display:flex;gap:5px;flex-wrap:wrap;align-items:center;">
              ${epsBadge}
              <span class="tag tag-neutral mono">μ<sub>q</sub>=${fmtNum(t1.mu_q, 3)} vs D<sub>q</sub>=${fmtNum(t2.empirical_d_q_train, 3)}${irtDiffRef} · Err=${t2.reconstruction_error.toExponential(1)}</span>
            </div>
          </div>
          <div id="tier2-waterfall-host" class="svg-host"></div>
        </div>

        <!-- Tier 3: Fine-Grained Multimodal Attribution -->
        <div class="tier-section">
          <div class="tier-header">
            <div class="tier-title"><span class="tier-num">TIER 3</span><span>Fine-Grained Multimodal Attribution</span></div>
            <div style="display:flex;gap:5px;align-items:center;flex-wrap:wrap;">
              ${tokenModeToggle}
              <span class="tag ${visTagCls}">${escapeHtml(t3.visual_impact_semantics)}</span>
            </div>
          </div>

          <div style="display:grid;grid-template-columns:1fr 1fr;gap:10px;margin-bottom:10px;">
            <div class="stat-mini-box">
              <div class="stat-mini-label">Cognitive Visual Gate λ̄<sub>q</sub> = ${t3.bar_lambda_q.toFixed(4)} (${textGatePct}% Text / ${gatePct}% Visual)</div>
              <div style="height:10px;border-radius:5px;overflow:hidden;display:flex;background:#e2e8f0;margin-top:5px;">
                <div style="width:${textGatePct}%;background:#64748b;" title="Text Weight"></div>
                <div style="width:${gatePct}%;background:${activeMeta.color};" title="Cross-Modal Visual Weight"></div>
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
          ${solGateHtml}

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
                  <span>Stem Text Attention $\\beta_{\\text{txt}}^q$ (${isZh ? "Hover ZH → EN · " : ""}Drives 7×7 map)</span>
                  <span class="mono muted" style="font-size:10.5px;">e<sup>H</sup>=${(t3.beta_q_eff_tokens || 0).toFixed(1)} tok</span>
                </div>
                <div id="stem-token-stream" class="token-stream">${renderInlineTokenStream(t3.tokens_q, dataset, glossMap, tokenDisplayMode, runtimeGlossCache)}</div>
                <div style="margin-top:8px;">
                  <div class="sub-block-title" style="margin-bottom:4px;"><span>Top Attended Stem ${isZh ? "Words / Phrases" : "Keywords"}</span></div>
                  <div class="kw-bars">${renderKwBars(t3.top_words_q, glossMap, runtimeGlossCache)}</div>
                </div>
              </div>
            </div>
          ` : `
            <div>
              <div class="sub-block-title" style="margin-bottom:4px;">
                <span>Stem Text Attention $\\beta_{\\text{txt}}^q$ ${isZh ? "(Hover ZH token for English gloss)" : ""}</span>
                <span class="mono muted" style="font-size:10.5px;">e<sup>H</sup>=${(t3.beta_q_eff_tokens || 0).toFixed(1)} tok</span>
              </div>
              <div id="stem-token-stream" class="token-stream">${renderInlineTokenStream(t3.tokens_q, dataset, glossMap, tokenDisplayMode, runtimeGlossCache)}</div>
              <div style="margin-top:8px;">
                <div class="sub-block-title" style="margin-bottom:4px;"><span>Top Attended Stem ${isZh ? "Words / Phrases" : "Keywords"}</span></div>
                <div class="kw-bars">${renderKwBars(t3.top_words_q, glossMap, runtimeGlossCache)}</div>
              </div>
            </div>
          `}

          <div style="margin-top:12px;">
            <div class="sub-block-title" style="margin-bottom:4px;">
              <span>Solution Algorithmic Attention $\\beta_{\\text{txt}}^s$ (Δμ<sub>sol</sub> = ${fmtNum(t2.delta_mu_sol, 4, true)})</span>
              <span class="mono muted" style="font-size:10.5px;">e<sup>H</sup>=${(t3.beta_s_eff_tokens || 0).toFixed(1)} tok</span>
            </div>
            <div id="sol-token-stream" class="token-stream">${renderInlineTokenStream(t3.tokens_s, dataset, glossMap, tokenDisplayMode, runtimeGlossCache)}</div>
            <div style="margin-top:8px;">
              <div class="sub-block-title" style="margin-bottom:4px;"><span>Top Solution Steps / Tokens</span></div>
              <div class="kw-bars">${renderKwBars(t3.top_words_s, glossMap, runtimeGlossCache)}</div>
            </div>
          </div>
        </div>

        <!-- Tier 4: Atomic Empirical History Attribution -->
        <div class="tier-section">
          <div class="tier-header">
            <div class="tier-title"><span class="tier-num">TIER 4</span><span>Atomic Empirical History Trace ($\\alpha_{t,\\tau}^{\\text{ret}}$)</span></div>
            <div style="display:flex;gap:6px;align-items:center;flex-wrap:wrap;">
              <div class="head-selector-group" id="tier4-head-selector">
                <button class="pill-btn ${tier4Head === "mean" ? "active" : ""}" data-t4-head="mean">Mean</button>
                ${Array.from({ length: t4.num_heads || 4 }, (_, h) => `<button class="pill-btn ${String(tier4Head) === String(h) ? "active" : ""}" data-t4-head="${h}">H${h + 1}</button>`).join("")}
              </div>
              <span class="tag tag-amber mono">
                Same-KC: ${(t4.same_kc_attention_share * 100).toFixed(1)}%
                ${t4.same_kc_concentration_ratio ? ` (${t4.same_kc_concentration_ratio.toFixed(2)}×)` : ""}
              </span>
            </div>
          </div>
          ${renderEbbinghausReadout(t4)}
          <div id="tier4-history-host" class="svg-host"></div>
          <div class="audit-note-banner">${escapeHtml(t4.adversarial_uniqueness_note || "")}</div>
          <div class="sub-block-title" style="margin-top:10px;margin-bottom:4px;">
            <span>Top-${(t4.top_interactions || []).length} Influential Past Interactions (Click to jump)</span>
          </div>
          <div class="history-cards-list">${historyCardsHtml || '<div class="muted">No historical steps yet.</div>'}</div>
        </div>
      </div>
    `;

    // Render SVG visualizations
    renderTier1Icc(container.querySelector("#tier1-icc-host"), t1, activeMeta.color);
    renderTier2Waterfall(container.querySelector("#tier2-waterfall-host"), t2, t3.has_stem_image, activeMeta.color);
    renderTier4HistoryChart(container.querySelector("#tier4-history-host"), t4, tier4Head, onSelectStep);

    // Bind Counterfactual Probe button
    const cfBtn = container.querySelector("#btn-run-cf-probe");
    const cfHost = container.querySelector("#cf-probe-host");
    if (cfBtn && cfHost && onRunCounterfactuals) {
      cfBtn.addEventListener("click", async () => {
        cfHost.classList.remove("hidden");
        cfHost.innerHTML = '<div class="muted">Running live counterfactual monotonicity &amp; missing-image probe...</div>';
        try {
          const cfRes = await onRunCounterfactuals();
          renderCounterfactualResult(cfHost, cfRes, activeMeta.color);
        } catch (err) {
          cfHost.innerHTML = `<div style="color:var(--red);">Counterfactual probe error: ${escapeHtml(err.message)}</div>`;
        }
      });
    }

    // Bind Token Display Mode toggle (XES3G5M)
    container.querySelectorAll("[data-tok-mode]").forEach((btn) => {
      btn.addEventListener("click", () => onChangeTokenDisplayMode && onChangeTokenDisplayMode(btn.dataset.tokMode));
    });

    // Bind Tier-4 Head selector
    container.querySelectorAll("[data-t4-head]").forEach((btn) => {
      btn.addEventListener("click", () => {
        const hVal = btn.dataset.t4Head;
        if (onChangeTier4Head) onChangeTier4Head(hVal);
      });
    });

    // Helper: highlight whole Chinese compound word span on hover + trigger on-demand translation
    const highlightSpan = (streamRoot, spanId, on) => {
      if (!streamRoot || spanId === undefined) return;
      streamRoot.querySelectorAll(`.att-token[data-span-id="${spanId}"]`).forEach((node) => {
        node.classList.toggle("span-hover", on);
      });
    };

    const bindTokenStreamEvents = (streamRoot, branchLabel, allowPatchDrive) => {
      if (!streamRoot) return;
      streamRoot.querySelectorAll(".att-token").forEach((el) => {
        const idxStr = el.dataset.tokIdx;
        const spanId = el.dataset.spanId;
        el.addEventListener("mouseenter", (ev) => {
          highlightSpan(streamRoot, spanId, true);
          showChartTooltip(ev.clientX, ev.clientY, buildTokenTooltipHtml(el, branchLabel, isZh));

          // Trigger on-demand translation if Chinese token lacks cached/lexicon gloss
          if (isZh && onRequestTokenGloss) {
            const wTxt = el.dataset.wordText || el.dataset.tokText || "";
            if (/[\u4e00-\u9fff]/.test(wTxt) && !el.dataset.wordGloss) {
              onRequestTokenGloss(wTxt, el.dataset.tokText || "", (resolvedMap) => {
                const entry = resolvedMap[wTxt] || resolvedMap[el.dataset.tokText];
                if (entry && entry.gloss) {
                  streamRoot.querySelectorAll(`.att-token[data-word-text="${CSS.escape(wTxt)}"]`).forEach((n) => {
                    n.dataset.wordGloss = entry.gloss;
                    n.dataset.wordSource = entry.source || "ollama_cached";
                  });
                  if (el.matches(":hover")) {
                    updateChartTooltipHtml(buildTokenTooltipHtml(el, branchLabel, isZh));
                  }
                }
              });
            }
          }
        });
        el.addEventListener("mousemove", (ev) => {
          showChartTooltip(ev.clientX, ev.clientY, buildTokenTooltipHtml(el, branchLabel, isZh));
        });
        el.addEventListener("mouseleave", () => {
          highlightSpan(streamRoot, spanId, false);
          hideChartTooltip();
        });
      });
    };

    // Interactive 7x7 Patch Heatmap binding when stem image is active
    const canvas = container.querySelector("#tier3-patch-canvas");
    const stemStream = container.querySelector("#stem-token-stream");
    const solStream = container.querySelector("#sol-token-stream");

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

      const clearPatchLinkedTokens = () => {
        if (stemStream) {
          stemStream.querySelectorAll(".att-token.patch-linked").forEach((n) => n.classList.remove("patch-linked"));
        }
      };

      opacityEl.addEventListener("input", redraw);
      smoothEl.addEventListener("change", redraw);
      resetBtn.addEventListener("click", () => {
        pinnedTokenIdx = null;
        selectedPatchIdx = -1;
        activeWeights = t3.global_patch_weights;
        modeLabel.innerHTML = GLOBAL_PATCH_HTML;
        hoverDetail.textContent = "";
        clearPatchLinkedTokens();
        if (stemStream) {
          stemStream.querySelectorAll(".att-token.pinned").forEach((el) => el.classList.remove("pinned"));
        }
        redraw();
      });

      // Bind hover + compound word highlight + live 7x7 patch driving on stem tokens
      bindTokenStreamEvents(stemStream, "β<sub>txt</sub><sup>q</sup>", true);
      if (stemStream) {
        const stemToks = stemStream.querySelectorAll(".att-token");
        stemToks.forEach((el) => {
          const idxStr = el.dataset.tokIdx;
          el.addEventListener("mouseenter", () => {
            if (pinnedTokenIdx === null && t3.token_to_patch && t3.token_to_patch[idxStr]) {
              activeWeights = t3.token_to_patch[idxStr];
              const wLabel = el.dataset.wordText || el.dataset.tokText;
              const gLabel = el.dataset.wordGloss ? ` (${el.dataset.wordGloss})` : "";
              modeLabel.textContent = `Token "${wLabel}"${gLabel}`;
              redraw();
            }
          });
          el.addEventListener("mouseleave", () => {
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
              modeLabel.textContent = `Pinned: "${el.dataset.wordText || el.dataset.tokText}"`;
            }
            redraw();
          });
        });
      }

      // Patch canvas click -> inspect patch weight & highlight top attending tokens in stem stream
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

        clearPatchLinkedTokens();
        if (matchTop && stemStream) {
          matchTop.top_tokens.forEach((tk) => {
            const node = stemStream.querySelector(`.att-token[data-tok-idx="${tk.token_idx}"]`);
            if (node) node.classList.add("patch-linked");
          });
        }
        const tokInfo = matchTop
          ? "Top: " + matchTop.top_tokens.map((t) => `"${t.word_text || t.token}"${t.gloss_en ? ` (${t.gloss_en})` : ""}`).join(", ")
          : "";
        hoverDetail.textContent = pValid
          ? `Patch (${row},${col}) w=${pVal.toFixed(4)} ${tokInfo}`
          : `Patch (${row},${col}) [Letterbox Pad · Masked]`;
        redraw();
      });
    } else {
      bindTokenStreamEvents(stemStream, "β<sub>txt</sub><sup>q</sup>", false);
    }

    bindTokenStreamEvents(solStream, "β<sub>txt</sub><sup>s</sup>", false);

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
