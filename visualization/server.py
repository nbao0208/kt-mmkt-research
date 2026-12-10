"""
FastAPI Backend Server for the ACD-MMKTv3 & ACD-MMKTv3.1 Fold-0 Evidence Explorer.

Serves the academic web interface (`visualization/static/`) and exposes dataset-isolated
REST endpoints for:
- Multi-model Fold-0 switching and comparison (ACD-MMKTv3, ACD-MMKTv3.1 Pairwise GCN,
  auto-discovered ACD-MMKTv3.1 Standard 0-Layer, and pyKT baselines DKT/DKVMN/SAKT).
- Live 4-tier evidence extraction, counterfactual monotonicity & missing-image probes,
  and publication-grade Markdown/JSON evidence export.
- Cached + on-demand Chinese-to-English question, KC, and hover-token translation for XES3G5M.
"""

import json
import threading
from typing import Any, Dict, List, Optional

from fastapi import Body, FastAPI, HTTPException, Query
from fastapi.responses import FileResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from visualization.config import (
    ACD_MODEL_ORDER,
    ACD_MODEL_SPECS,
    DATASET_CONFIGS,
    MODEL_COLORS,
    MODEL_DISPLAY_NAMES,
    MODEL_ORDER,
    STATIC_DIR,
    V3_1_REPORT_JSON_PATH,
    get_expected_checkpoint_path,
    normalize_model_key,
    resolve_model_checkpoint,
)
from visualization.inference_engine import DatasetInferenceEngine, SharedDatasetContext
from visualization.question_store import EediQuestionStore, XES3G5MQuestionStore
from visualization.translator import XES3G5MTranslator


class TranslateQuestionRequest(BaseModel):
    """Optional payload specifying Chinese tokens/spans to gloss alongside question translation."""

    top_zh_tokens: List[str] = Field(default_factory=list)
    force: bool = False


class TranslateBatchRequest(BaseModel):
    """Batch translation request for up to 10 question IDs (e.g. Top-K history items)."""

    qids: List[int] = Field(default_factory=list)


class TranslateTokensRequest(BaseModel):
    """On-demand contextual Chinese token/span translation request for hover tooltips."""

    qid: Optional[int] = None
    tokens: List[str] = Field(default_factory=list)
    context_zh: str = ""
    context_en: str = ""


class VisualizationRuntime:
    """Thread-safe container managing per-dataset stores, shared contexts, model engines, and translator."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.stores: Dict[str, Any] = {}
        self.shared_contexts: Dict[str, SharedDatasetContext] = {}
        self.engines: Dict[tuple, DatasetInferenceEngine] = {}
        self.translator = XES3G5MTranslator()
        self._v31_report_cache: Optional[Dict[str, Any]] = None

    @staticmethod
    def _normalize_dataset(dataset: str) -> str:
        key = dataset.strip().lower()
        if key in ("eedi", "xes3g5m"):
            return key
        raise HTTPException(status_code=404, detail=f"Unknown dataset '{dataset}'. Expected 'eedi' or 'xes3g5m'.")

    @staticmethod
    def _normalize_model(model: Optional[str]) -> str:
        try:
            return normalize_model_key(model)
        except KeyError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    def _load_v31_report_refs(self) -> Dict[str, Any]:
        """Load Fold-0 validation reference metrics from outputs/reports/acd_mmkt_v3_1/."""
        if self._v31_report_cache is None:
            if V3_1_REPORT_JSON_PATH.exists():
                try:
                    with open(V3_1_REPORT_JSON_PATH, "r", encoding="utf-8") as f:
                        self._v31_report_cache = json.load(f)
                except Exception:
                    self._v31_report_cache = {}
            else:
                self._v31_report_cache = {}
        return self._v31_report_cache

    def get_store(self, dataset: str) -> Any:
        key = self._normalize_dataset(dataset)
        if key not in self.stores:
            with self._lock:
                if key not in self.stores:
                    self.stores[key] = (
                        EediQuestionStore() if key == "eedi" else XES3G5MQuestionStore()
                    )
        return self.stores[key]

    def get_shared_context(self, dataset: str) -> SharedDatasetContext:
        key = self._normalize_dataset(dataset)
        if key not in self.shared_contexts:
            store = self.get_store(key)
            with self._lock:
                if key not in self.shared_contexts:
                    self.shared_contexts[key] = SharedDatasetContext(key, store)
        return self.shared_contexts[key]

    def get_engine(self, dataset: str, model: Optional[str] = "acd_mmkt_v3") -> DatasetInferenceEngine:
        """Return (and lazily initialize) the DatasetInferenceEngine for (dataset, model)."""
        ds_key = self._normalize_dataset(dataset)
        m_key = self._normalize_model(model)
        pair = (ds_key, m_key)

        if pair not in self.engines:
            ckpt_path = resolve_model_checkpoint(ds_key, m_key)
            if ckpt_path is None:
                expected = get_expected_checkpoint_path(ds_key, m_key)
                raise HTTPException(
                    status_code=404,
                    detail=(
                        f"Checkpoint for '{ACD_MODEL_SPECS[m_key].display_name}' on '{ds_key}' not found on disk. "
                        f"Copy best_model.pt to {expected} and click 'Scan Checkpoints'."
                    ),
                )
            store = self.get_store(ds_key)
            shared = self.get_shared_context(ds_key)
            with self._lock:
                if pair not in self.engines:
                    self.engines[pair] = DatasetInferenceEngine(
                        ds_key,
                        question_store=store,
                        model_key=m_key,
                        shared_ctx=shared,
                        checkpoint_path=ckpt_path,
                    )
        return self.engines[pair]

    def get_loaded_peer_engines(self, dataset: str) -> Dict[str, DatasetInferenceEngine]:
        """
        Return all available ACD engines for `dataset` whose checkpoints exist on disk,
        lazily loading newly discovered checkpoints so v3 <-> v3.1 comparisons stay live.
        """
        ds_key = self._normalize_dataset(dataset)
        peers: Dict[str, DatasetInferenceEngine] = {}
        for m_key in ACD_MODEL_ORDER:
            if resolve_model_checkpoint(ds_key, m_key) is not None:
                try:
                    peers[m_key] = self.get_engine(ds_key, m_key)
                except Exception:
                    continue
        return peers

    def get_available_models(self, dataset: str) -> List[Dict[str, Any]]:
        """Return model catalog and availability status for `dataset`."""
        ds_key = self._normalize_dataset(dataset)
        report_refs = self._load_v31_report_refs().get(ds_key, {})
        exps_ref = report_refs.get("experiments", {})
        ref_metrics_map = report_refs.get("ref_metrics", {})

        out: List[Dict[str, Any]] = []
        for m_key in ACD_MODEL_ORDER:
            spec = ACD_MODEL_SPECS[m_key]
            ckpt = resolve_model_checkpoint(ds_key, m_key)
            available = ckpt is not None
            if not spec.always_visible and not available:
                continue

            report_summary = None
            if spec.report_exp_id and spec.report_exp_id in exps_ref:
                exp = exps_ref[spec.report_exp_id]
                tm = exp.get("test_metrics", {})
                ps = exp.get("psychometric", {})
                report_summary = {
                    "auc": tm.get("auc"),
                    "acc": tm.get("acc"),
                    "brier": tm.get("brier"),
                    "ece": tm.get("ece"),
                    "num_params": exp.get("num_params"),
                    "rho_b_irt_warm": (ps.get("tilde_mu_vs_b_irt_warm_spearman") or {}).get("rho"),
                    "rho_a_irt": (ps.get("a_q_vs_a_irt_ge50_spearman") or {}).get("rho"),
                }
            elif spec.report_exp_id and spec.report_exp_id in ref_metrics_map:
                rm = ref_metrics_map[spec.report_exp_id]
                report_summary = {
                    "auc": rm.get("auc"),
                    "acc": rm.get("acc"),
                    "brier": rm.get("brier"),
                    "ece": rm.get("ece"),
                }

            out.append({
                "key": spec.key,
                "display_name": spec.display_name,
                "short_name": spec.short_name,
                "version": spec.version,
                "color": spec.color,
                "concept_mode": spec.concept_mode,
                "description": spec.description,
                "available": available,
                "loaded": (ds_key, spec.key) in self.engines,
                "checkpoint_path": str(ckpt) if ckpt else None,
                "expected_checkpoint_path": str(get_expected_checkpoint_path(ds_key, spec.key)),
                "report_ref_metrics": report_summary,
            })
        return out

    def reload_models(self) -> Dict[str, List[Dict[str, Any]]]:
        """Re-scan disk for newly added v3.1 checkpoints and load them lazily."""
        res: Dict[str, List[Dict[str, Any]]] = {}
        for ds_key in ("eedi", "xes3g5m"):
            # Pre-load any newly discovered available model if dataset context is already warm
            if ds_key in self.shared_contexts or ds_key in self.stores:
                self.get_loaded_peer_engines(ds_key)
            res[ds_key] = self.get_available_models(ds_key)
        return res

    def preload_all(self) -> None:
        """Eagerly load both Eedi and XES3G5M stores and all available Fold-0 engines into memory."""
        for key in ("eedi", "xes3g5m"):
            self.get_loaded_peer_engines(key)


runtime = VisualizationRuntime()

app = FastAPI(
    title="ACD-MMKTv3 / v3.1 Evidence & Baseline Trajectory Explorer (Fold 0)",
    version="2.0.0",
)

STATIC_DIR.mkdir(parents=True, exist_ok=True)
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


@app.get("/", include_in_schema=False)
def serve_index() -> FileResponse:
    """Serve the single-page academic web visualization workbench."""
    index_path = STATIC_DIR / "index.html"
    if not index_path.exists():
        raise HTTPException(status_code=404, detail="Frontend index.html not found.")
    return FileResponse(str(index_path))


@app.get("/api/health")
def health_check() -> Dict[str, Any]:
    """Report server status, loaded models/datasets, cache readiness, and Ollama status."""
    return {
        "status": "ok",
        "loaded_datasets": sorted({ds for (ds, _) in runtime.engines.keys()}),
        "loaded_models": [f"{ds}:{m}" for (ds, m) in sorted(runtime.engines.keys())],
        "caches": {
            key: {
                "item_cache_exists": cfg.item_cache_path.exists(),
                "student_index_exists": cfg.student_index_path.exists(),
                "v3_1_pairwise_gcn_ready": resolve_model_checkpoint(key, "acd_mmkt_v3_1_pairwise_gcn") is not None,
                "v3_1_standard_ready": resolve_model_checkpoint(key, "acd_mmkt_v3_1_standard") is not None,
            }
            for key, cfg in DATASET_CONFIGS.items()
        },
        "ollama": runtime.translator.check_ollama_status(),
        "translation_cache": runtime.translator.get_cache_stats(),
    }


@app.post("/api/reload_models")
def reload_models() -> Dict[str, Any]:
    """Re-scan disk for newly added ACD-MMKTv3.1 checkpoints without restarting the server."""
    availability = runtime.reload_models()
    return {"status": "ok", "acd_models_by_dataset": availability}


@app.get("/api/datasets")
def list_datasets() -> Dict[str, Any]:
    """Return dataset catalog metadata, model palette, and per-dataset ACD model availability."""
    datasets_out = []
    acd_models_by_dataset: Dict[str, List[Dict[str, Any]]] = {}
    for key in ("eedi", "xes3g5m"):
        cfg = DATASET_CONFIGS[key]
        engine = runtime.get_engine(key, "acd_mmkt_v3")
        peers = runtime.get_loaded_peer_engines(key)
        ov = engine.get_overview_with_peers(peers)
        acd_models_by_dataset[key] = runtime.get_available_models(key)
        datasets_out.append({
            "key": key,
            "display_name": cfg.display_name,
            "short_name": cfg.short_name,
            "language": cfg.language,
            "num_questions": cfg.num_questions,
            "num_kcs": cfg.num_kcs,
            "num_test_students": ov["num_test_students"],
            "num_eval_interactions": ov["num_eval_interactions"],
            "global_models": ov["global_models"],
            "psychometrics": ov["psychometrics"],
            "available_acd_models": acd_models_by_dataset[key],
        })
    return {
        "datasets": datasets_out,
        "acd_models_by_dataset": acd_models_by_dataset,
        "models": [
            {
                "key": m,
                "name": MODEL_DISPLAY_NAMES[m],
                "color": MODEL_COLORS[m],
            }
            for m in MODEL_ORDER
        ],
    }


@app.get("/api/datasets/{dataset}/overview")
def get_dataset_overview(
    dataset: str,
    model: str = Query("acd_mmkt_v3"),
) -> Dict[str, Any]:
    """Return Fold-0 global and stratified comparison table + 2PL-IRT psychometric validation."""
    engine = runtime.get_engine(dataset, model=model)
    peers = runtime.get_loaded_peer_engines(dataset)
    ov = engine.get_overview_with_peers(peers)
    ov["available_acd_models"] = runtime.get_available_models(dataset)
    return ov


@app.get("/api/datasets/{dataset}/students")
def list_students(
    dataset: str,
    model: str = Query("acd_mmkt_v3"),
    preset: str = Query("all"),
    split: str = Query("all"),
    search: str = Query(""),
    sort_by: str = Query("acd_only_wins"),
    limit: int = Query(40, ge=1, le=200),
    offset: int = Query(0, ge=0),
) -> Dict[str, Any]:
    """Filter, search (by student UID or Q_id), and paginate Fold-0 test students."""
    engine = runtime.get_engine(dataset, model=model)
    peers = runtime.get_loaded_peer_engines(dataset)
    return engine.query_students(
        preset=preset,
        split=split,
        search=search,
        sort_by=sort_by,
        limit=limit,
        offset=offset,
        peer_engines=peers,
    )


@app.get("/api/datasets/{dataset}/students/{uid}/trajectory")
def get_student_trajectory(
    dataset: str,
    uid: int,
    model: str = Query("acd_mmkt_v3"),
) -> Dict[str, Any]:
    """Return aligned multi-model prediction & psychometric trajectory for one student."""
    engine = runtime.get_engine(dataset, model=model)
    peers = runtime.get_loaded_peer_engines(dataset)
    try:
        return engine.get_student_trajectory(uid, peer_engines=peers)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@app.get("/api/datasets/{dataset}/students/{uid}/steps/{step}/evidence")
def get_step_evidence(
    dataset: str,
    uid: int,
    step: int,
    model: str = Query("acd_mmkt_v3"),
) -> Dict[str, Any]:
    """Extract live 4-tier evidence E_t, merged Chinese token glosses, and peer delta at step t."""
    engine = runtime.get_engine(dataset, model=model)
    peers = runtime.get_loaded_peer_engines(dataset)
    key = runtime._normalize_dataset(dataset)
    kc_trans = None
    q_trans = None
    if key == "xes3g5m":
        kc_trans = runtime.translator.get_all_cached_kc_translations()
        s_map = engine.student_step_maps.get(int(uid))
        if s_map and int(step) in s_map["steps"]:
            wi, loc, _ = s_map["steps"][int(step)]
            qid = int(engine.strided_test["q_seq"][wi, loc].item())
            q_trans = runtime.translator.get_cached_question_translation(qid)

    try:
        return engine.get_step_evidence(
            uid,
            step,
            kc_translations=kc_trans,
            q_trans=q_trans,
            peer_engines=peers,
            translator=runtime.translator if key == "xes3g5m" else None,
        )
    except (KeyError, IndexError) as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@app.get("/api/datasets/{dataset}/students/{uid}/steps/{step}/counterfactuals")
def get_step_counterfactuals(
    dataset: str,
    uid: int,
    step: int,
    model: str = Query("acd_mmkt_v3"),
) -> Dict[str, Any]:
    """Execute live difficulty-perturbation monotonicity & missing-image counterfactual probes."""
    engine = runtime.get_engine(dataset, model=model)
    try:
        return engine.run_step_counterfactuals(uid, step)
    except (KeyError, IndexError) as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@app.get("/api/datasets/{dataset}/students/{uid}/steps/{step}/export")
def export_step_evidence(
    dataset: str,
    uid: int,
    step: int,
    model: str = Query("acd_mmkt_v3"),
    format: str = Query("markdown"),
) -> Response:
    """Export the 4-tier evidence package at step t as publication-grade Markdown or JSON."""
    ev = get_step_evidence(dataset=dataset, uid=uid, step=step, model=model)
    fmt = format.strip().lower()
    if fmt == "json":
        return JSONResponse(
            content=ev,
            headers={
                "Content-Disposition": f'attachment; filename="{dataset}_{ev["model_key"]}_uid{uid}_step{step}.json"'
            },
        )
    md_text = DatasetInferenceEngine.format_step_markdown(ev)
    return Response(
        content=md_text.encode("utf-8"),
        media_type="text/markdown; charset=utf-8",
        headers={
            "Content-Disposition": f'attachment; filename="{dataset}_{ev["model_key"]}_uid{uid}_step{step}.md"'
        },
    )


@app.post("/api/datasets/xes3g5m/translate_tokens")
def translate_xes_tokens(req: TranslateTokensRequest) -> Dict[str, Any]:
    """On-demand contextual ZH -> EN gloss resolution for hovered Chinese tokens/spans."""
    context_zh = req.context_zh
    context_en = req.context_en
    if req.qid is not None and not context_zh:
        store: XES3G5MQuestionStore = runtime.get_store("xes3g5m")
        if str(int(req.qid)) in store.questions_raw:
            context_zh = store.get_raw_question_for_translation(int(req.qid)).get("content_zh", "")
    return runtime.translator.translate_tokens_on_demand(
        terms_zh=req.tokens,
        qid=req.qid,
        context_zh=context_zh,
        context_en=context_en,
    )


@app.post("/api/datasets/xes3g5m/translate/{qid}")
def translate_xes_question(
    qid: int,
    req: Optional[TranslateQuestionRequest] = Body(default=None),
) -> Dict[str, Any]:
    """Translate a Chinese XES3G5M question + solution + attended word spans via local Ollama & cache."""
    store: XES3G5MQuestionStore = runtime.get_store("xes3g5m")
    if str(int(qid)) not in store.questions_raw:
        raise HTTPException(status_code=404, detail=f"XES3G5M question Q_{qid} not found.")

    raw_q = store.get_raw_question_for_translation(qid)
    top_toks = req.top_zh_tokens if req is not None else []
    force = req.force if req is not None else False
    trans = runtime.translator.translate_question(
        qid=qid,
        question_raw=raw_q,
        top_zh_tokens=top_toks,
        force=force,
    )
    kc_trans = runtime.translator.get_all_cached_kc_translations()
    detail = store.get_question_detail(
        qid,
        cached_trans=trans if trans.get("status") == "ok" else None,
        kc_translations=kc_trans,
    )
    return {
        "status": trans.get("status", "unavailable"),
        "error": trans.get("error"),
        "question": detail,
    }


@app.post("/api/datasets/xes3g5m/translate_batch")
def translate_xes_batch(req: TranslateBatchRequest) -> Dict[str, Any]:
    """Batch translate up to 10 XES3G5M questions (used for Top-K history attribution cards)."""
    store: XES3G5MQuestionStore = runtime.get_store("xes3g5m")
    qids = list(dict.fromkeys(int(q) for q in req.qids))[:10]
    results: Dict[str, Any] = {}
    kc_terms: List[str] = []
    for qid in qids:
        if str(qid) in store.questions_raw:
            kc_terms.extend(store.get_raw_question_for_translation(qid).get("kc_terms_zh", []))
    if kc_terms:
        runtime.translator.translate_kc_batch(kc_terms)
    kc_trans = runtime.translator.get_all_cached_kc_translations()

    for qid in qids:
        if str(qid) not in store.questions_raw:
            continue
        raw_q = store.get_raw_question_for_translation(qid)
        trans = runtime.translator.translate_question(qid=qid, question_raw=raw_q)
        results[str(qid)] = store.get_question_preview(
            qid,
            cached_trans=trans if trans.get("status") == "ok" else None,
            kc_translations=kc_trans,
        )
    return {"translations": results}


@app.get("/api/datasets/{dataset}/images/{qid}/raw")
def get_question_raw_image(dataset: str, qid: int) -> Response:
    """Serve the original Eedi slide JPEG or primary clean XES3G5M stem PNG."""
    key = runtime._normalize_dataset(dataset)
    store = runtime.get_store(key)
    try:
        data = store.get_raw_image_bytes(qid)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    media_type = "image/jpeg" if key == "eedi" else "image/png"
    return Response(content=data, media_type=media_type, headers={"Cache-Control": "public, max-age=86400"})


@app.get("/api/datasets/{dataset}/images/{qid}/stem_224")
def get_question_stem_224_image(
    dataset: str,
    qid: int,
    img_idx: int = Query(0, ge=0),
) -> Response:
    """Serve the exact 224x224 white-letterboxed PNG aligned with the 7x7 ViT patch grid."""
    key = runtime._normalize_dataset(dataset)
    store = runtime.get_store(key)
    try:
        if key == "eedi":
            data = store.get_stem_224_bytes(qid)
        else:
            data = store.get_stem_224_bytes(qid, img_idx=img_idx)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    return Response(content=data, media_type="image/png", headers={"Cache-Control": "public, max-age=86400"})


@app.get("/api/datasets/xes3g5m/images/file/{filename}")
def get_xes_named_image(filename: str) -> Response:
    """Serve a named XES3G5M stem or solution PNG alpha-composited onto pure white."""
    store: XES3G5MQuestionStore = runtime.get_store("xes3g5m")
    try:
        data = store.get_clean_image_bytes(filename)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    return Response(content=data, media_type="image/png", headers={"Cache-Control": "public, max-age=86400"})
