"""
FastAPI Backend Server for the ACD-MMKTv3 Fold-0 Evidence & Trajectory Explorer.

Serves the academic web interface (`visualization/static/`) and exposes dataset-isolated
REST endpoints for Fold-0 benchmark overviews, student trajectory comparisons against pyKT
baselines (DKT, DKVMN, SAKT), live 4-tier evidence extraction, letterboxed visual
diagrams, and cached Chinese-to-English translations for XES3G5M.
"""

import threading
from typing import Any, Dict, List, Optional

from fastapi import Body, FastAPI, HTTPException, Query
from fastapi.responses import FileResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from visualization.config import (
    DATASET_CONFIGS,
    MODEL_COLORS,
    MODEL_DISPLAY_NAMES,
    MODEL_ORDER,
    STATIC_DIR,
)
from visualization.inference_engine import DatasetInferenceEngine
from visualization.question_store import EediQuestionStore, XES3G5MQuestionStore
from visualization.translator import XES3G5MTranslator


class TranslateQuestionRequest(BaseModel):
    """Optional payload specifying top Chinese tokens to gloss alongside question translation."""

    top_zh_tokens: List[str] = Field(default_factory=list)
    force: bool = False


class TranslateBatchRequest(BaseModel):
    """Batch translation request for up to 10 question IDs (e.g. Top-K history items)."""

    qids: List[int] = Field(default_factory=list)


class VisualizationRuntime:
    """Thread-safe container managing per-dataset stores, inference engines, and translator."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.stores: Dict[str, Any] = {}
        self.engines: Dict[str, DatasetInferenceEngine] = {}
        self.translator = XES3G5MTranslator()

    @staticmethod
    def _normalize_dataset(dataset: str) -> str:
        key = dataset.strip().lower()
        if key in ("eedi", "xes3g5m"):
            return key
        raise HTTPException(status_code=404, detail=f"Unknown dataset '{dataset}'. Expected 'eedi' or 'xes3g5m'.")

    def get_store(self, dataset: str) -> Any:
        key = self._normalize_dataset(dataset)
        if key not in self.stores:
            with self._lock:
                if key not in self.stores:
                    self.stores[key] = (
                        EediQuestionStore() if key == "eedi" else XES3G5MQuestionStore()
                    )
        return self.stores[key]

    def get_engine(self, dataset: str) -> DatasetInferenceEngine:
        key = self._normalize_dataset(dataset)
        if key not in self.engines:
            store = self.get_store(key)
            with self._lock:
                if key not in self.engines:
                    self.engines[key] = DatasetInferenceEngine(key, question_store=store)
        return self.engines[key]

    def preload_all(self) -> None:
        """Eagerly load both Eedi and XES3G5M stores and Fold-0 engines into memory."""
        for key in ("eedi", "xes3g5m"):
            self.get_engine(key)


runtime = VisualizationRuntime()

app = FastAPI(
    title="ACD-MMKTv3 Evidence & Baseline Trajectory Explorer (Fold 0)",
    version="1.0.0",
)

# Ensure static directory exists before mounting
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
    """Report server status, loaded datasets, cache readiness, and local Ollama availability."""
    return {
        "status": "ok",
        "loaded_datasets": sorted(runtime.engines.keys()),
        "caches": {
            key: {
                "item_cache_exists": cfg.item_cache_path.exists(),
                "student_index_exists": cfg.student_index_path.exists(),
            }
            for key, cfg in DATASET_CONFIGS.items()
        },
        "ollama": runtime.translator.check_ollama_status(),
        "translation_cache": runtime.translator.get_cache_stats(),
    }


@app.get("/api/datasets")
def list_datasets() -> Dict[str, Any]:
    """Return dataset catalog metadata, model palette, and Fold-0 headline metrics."""
    datasets_out = []
    for key in ("eedi", "xes3g5m"):
        cfg = DATASET_CONFIGS[key]
        engine = runtime.get_engine(key)
        ov = engine.dataset_overview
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
        })
    return {
        "datasets": datasets_out,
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
def get_dataset_overview(dataset: str) -> Dict[str, Any]:
    """Return Fold-0 global and stratified comparison table + psychometric correlations."""
    engine = runtime.get_engine(dataset)
    return engine.dataset_overview


@app.get("/api/datasets/{dataset}/students")
def list_students(
    dataset: str,
    preset: str = Query("all"),
    split: str = Query("all"),
    search: str = Query(""),
    sort_by: str = Query("acd_only_wins"),
    limit: int = Query(40, ge=1, le=200),
    offset: int = Query(0, ge=0),
) -> Dict[str, Any]:
    """Filter, search (by student UID or Q_id), and paginate Fold-0 test students."""
    engine = runtime.get_engine(dataset)
    return engine.query_students(
        preset=preset,
        split=split,
        search=search,
        sort_by=sort_by,
        limit=limit,
        offset=offset,
    )


@app.get("/api/datasets/{dataset}/students/{uid}/trajectory")
def get_student_trajectory(dataset: str, uid: int) -> Dict[str, Any]:
    """Return aligned multi-model prediction & psychometric trajectory for one student."""
    engine = runtime.get_engine(dataset)
    try:
        return engine.get_student_trajectory(uid)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@app.get("/api/datasets/{dataset}/students/{uid}/steps/{step}/evidence")
def get_step_evidence(dataset: str, uid: int, step: int) -> Dict[str, Any]:
    """Extract live 4-tier evidence E_t and complete question/solution/KC context at step t."""
    engine = runtime.get_engine(dataset)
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
        return engine.get_step_evidence(uid, step, kc_translations=kc_trans, q_trans=q_trans)
    except (KeyError, IndexError) as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@app.post("/api/datasets/xes3g5m/translate/{qid}")
def translate_xes_question(
    qid: int,
    req: Optional[TranslateQuestionRequest] = Body(default=None),
) -> Dict[str, Any]:
    """Translate a Chinese XES3G5M question + solution + top tokens via local Ollama & cache."""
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
