/**
 * API Client, Formatting, KaTeX Math Rendering, and Tooltip Helpers
 * for the ACD-MMKTv3 Fold-0 Evidence & Trajectory Explorer.
 */

const MODEL_META = {
  acd_mmkt_v3: { name: "ACD-MMKTv3", color: "#2563eb", dash: "" },
  dkt: { name: "DKT", color: "#d97706", dash: "6 3" },
  dkvmn: { name: "DKVMN", color: "#0d9488", dash: "3 3" },
  sakt: { name: "SAKT", color: "#9333ea", dash: "2 2" },
};

const ApiClient = (() => {
  let activeTrajectoryCtrl = null;
  let activeEvidenceCtrl = null;

  async function fetchJson(url, options = {}) {
    const resp = await fetch(url, options);
    if (!resp.ok) {
      let detail = `HTTP ${resp.status}`;
      try {
        const errBody = await resp.json();
        if (errBody && errBody.detail) detail = errBody.detail;
      } catch (_) {}
      throw new Error(detail);
    }
    return resp.json();
  }

  return {
    getHealth() {
      return fetchJson("/api/health");
    },
    getDatasets() {
      return fetchJson("/api/datasets");
    },
    getOverview(dataset) {
      return fetchJson(`/api/datasets/${encodeURIComponent(dataset)}/overview`);
    },
    getStudents(dataset, params) {
      const qs = new URLSearchParams(params).toString();
      return fetchJson(`/api/datasets/${encodeURIComponent(dataset)}/students?${qs}`);
    },
    getTrajectory(dataset, uid) {
      if (activeTrajectoryCtrl) activeTrajectoryCtrl.abort();
      activeTrajectoryCtrl = new AbortController();
      return fetchJson(
        `/api/datasets/${encodeURIComponent(dataset)}/students/${uid}/trajectory`,
        { signal: activeTrajectoryCtrl.signal }
      );
    },
    getStepEvidence(dataset, uid, step) {
      if (activeEvidenceCtrl) activeEvidenceCtrl.abort();
      activeEvidenceCtrl = new AbortController();
      return fetchJson(
        `/api/datasets/${encodeURIComponent(dataset)}/students/${uid}/steps/${step}/evidence`,
        { signal: activeEvidenceCtrl.signal }
      );
    },
    translateQuestion(qid, topZhTokens = [], force = false) {
      return fetchJson(`/api/datasets/xes3g5m/translate/${qid}`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ top_zh_tokens: topZhTokens, force }),
      });
    },
    translateBatch(qids) {
      return fetchJson("/api/datasets/xes3g5m/translate_batch", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ qids }),
      });
    },
  };
})();

function escapeHtml(str) {
  if (str === null || str === undefined) return "";
  return String(str)
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;")
    .replace(/'/g, "&#039;");
}

function fmtNum(val, digits = 4, signed = false) {
  if (val === null || val === undefined || Number.isNaN(Number(val))) return "—";
  const num = Number(val);
  const absFixed = Math.abs(num).toFixed(digits);
  if (signed) {
    return `${num >= 0 ? "+" : "-"}${absFixed}`;
  }
  return num.toFixed(digits);
}

function fmtPct(val, digits = 1) {
  if (val === null || val === undefined || Number.isNaN(Number(val))) return "—";
  return `${(Number(val) * 100).toFixed(digits)}%`;
}

/**
 * Safely render inline ($...$) and display ($$...$$) LaTeX inside a DOM subtree using KaTeX.
 */
function renderMath(container) {
  if (!container) return;
  if (typeof window.renderMathInElement === "function") {
    try {
      window.renderMathInElement(container, {
        delimiters: [
          { left: "$$", right: "$$", display: true },
          { left: "$", right: "$", display: false },
          { left: "\\(", right: "\\)", display: false },
          { left: "\\[", right: "\\]", display: true },
        ],
        throwOnError: false,
        strict: false,
      });
    } catch (_) {}
  } else {
    // Retry shortly if deferred KaTeX script is still finishing initialization
    setTimeout(() => {
      if (typeof window.renderMathInElement === "function") {
        renderMath(container);
      }
    }, 120);
  }
}

function showChartTooltip(clientX, clientY, htmlContent) {
  const el = document.getElementById("chart-tooltip");
  if (!el) return;
  el.innerHTML = htmlContent;
  el.classList.remove("hidden");
  const pad = 14;
  const rect = el.getBoundingClientRect();
  let left = clientX + pad;
  let top = clientY + pad;
  if (left + rect.width > window.innerWidth - 10) {
    left = clientX - rect.width - pad;
  }
  if (top + rect.height > window.innerHeight - 10) {
    top = clientY - rect.height - pad;
  }
  el.style.left = `${Math.max(8, left)}px`;
  el.style.top = `${Math.max(8, top)}px`;
}

function hideChartTooltip() {
  const el = document.getElementById("chart-tooltip");
  if (el) el.classList.add("hidden");
}
