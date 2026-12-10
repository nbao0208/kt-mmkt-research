/**
 * API Client, Model Registry Metadata, Formatting, KaTeX Math Rendering, and Tooltip Helpers
 * for the ACD-MMKT v3 / v3.1 Fold-0 Evidence & Trajectory Explorer.
 */

const MODEL_META = {
  acd_mmkt_v3: { name: "ACD-MMKTv3", shortName: "v3", color: "#2563eb", dash: "" },
  acd_mmkt_v3_1_pairwise_gcn: { name: "ACD-MMKTv3.1 (GCN)", shortName: "v3.1 (GCN)", color: "#be185d", dash: "" },
  acd_mmkt_v3_1_standard: { name: "ACD-MMKTv3.1 (0-Layer)", shortName: "v3.1 (0-Layer)", color: "#4f46e5", dash: "5 2" },
  dkt: { name: "DKT", shortName: "DKT", color: "#d97706", dash: "6 3" },
  dkvmn: { name: "DKVMN", shortName: "DKVMN", color: "#0d9488", dash: "3 3" },
  sakt: { name: "SAKT", shortName: "SAKT", color: "#9333ea", dash: "2 2" },
};

const ACD_MODEL_KEYS = [
  "acd_mmkt_v3",
  "acd_mmkt_v3_1_pairwise_gcn",
  "acd_mmkt_v3_1_standard",
];
const BASELINE_MODEL_KEYS = ["dkt", "dkvmn", "sakt"];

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
    reloadModels() {
      return fetchJson("/api/reload_models", { method: "POST" });
    },
    getOverview(dataset, model = "acd_mmkt_v3") {
      return fetchJson(
        `/api/datasets/${encodeURIComponent(dataset)}/overview?model=${encodeURIComponent(model)}`
      );
    },
    getStudents(dataset, params) {
      const qs = new URLSearchParams(params).toString();
      return fetchJson(`/api/datasets/${encodeURIComponent(dataset)}/students?${qs}`);
    },
    getTrajectory(dataset, uid, model = "acd_mmkt_v3") {
      if (activeTrajectoryCtrl) activeTrajectoryCtrl.abort();
      activeTrajectoryCtrl = new AbortController();
      return fetchJson(
        `/api/datasets/${encodeURIComponent(dataset)}/students/${uid}/trajectory?model=${encodeURIComponent(model)}`,
        { signal: activeTrajectoryCtrl.signal }
      );
    },
    getStepEvidence(dataset, uid, step, model = "acd_mmkt_v3") {
      if (activeEvidenceCtrl) activeEvidenceCtrl.abort();
      activeEvidenceCtrl = new AbortController();
      return fetchJson(
        `/api/datasets/${encodeURIComponent(dataset)}/students/${uid}/steps/${step}/evidence?model=${encodeURIComponent(model)}`,
        { signal: activeEvidenceCtrl.signal }
      );
    },
    getCounterfactuals(dataset, uid, step, model = "acd_mmkt_v3") {
      return fetchJson(
        `/api/datasets/${encodeURIComponent(dataset)}/students/${uid}/steps/${step}/counterfactuals?model=${encodeURIComponent(model)}`
      );
    },
    exportEvidenceUrl(dataset, uid, step, model = "acd_mmkt_v3", format = "markdown") {
      return `/api/datasets/${encodeURIComponent(dataset)}/students/${uid}/steps/${step}/export?model=${encodeURIComponent(model)}&format=${encodeURIComponent(format)}`;
    },
    translateTokens(qid, tokens, contextZh = "", contextEn = "") {
      return fetchJson("/api/datasets/xes3g5m/translate_tokens", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ qid, tokens, context_zh: contextZh, context_en: contextEn }),
      });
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

function fmtDurationSec(sec) {
  if (sec === null || sec === undefined || Number.isNaN(Number(sec))) return "—";
  const s = Number(sec);
  if (s < 1.0) return "0s (batch)";
  if (s < 60) return `${Math.round(s)}s`;
  if (s < 3600) return `${(s / 60).toFixed(1)}m`;
  if (s < 86400) return `${(s / 3600).toFixed(1)}h`;
  return `${(s / 86400).toFixed(1)}d`;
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

function updateChartTooltipHtml(htmlContent) {
  const el = document.getElementById("chart-tooltip");
  if (el && !el.classList.contains("hidden")) {
    el.innerHTML = htmlContent;
  }
}

function hideChartTooltip() {
  const el = document.getElementById("chart-tooltip");
  if (el) el.classList.add("hidden");
}
