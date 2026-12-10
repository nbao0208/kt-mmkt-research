"""
Offline Chinese-to-English Math Translation Service for XES3G5M.

Uses the local Ollama API (model `qwen2.5:7b` by default) paired with a thread-safe
persistent SQLite cache (`visualization/cache/xes3g5m_translations.sqlite`) and the
curated offline `ZH_MATH_LEXICON` to translate:
1. All Knowledge Component (KC) hierarchy labels in batches.
2. Full Chinese question stems, multiple-choice options, answers, step-by-step
   solutions, and top-attended Chinese word spans while preserving all LaTeX formulas
   (`$...$`), `[BLANK]`, and `[IMG_k]` markers verbatim.
3. On-demand contextual Chinese token/word glosses triggered by hovering over tokens
   in Tier 3 attention heatmaps (`translate_tokens_on_demand`).

Gracefully degrades if Ollama is temporarily unavailable without raising fatal errors.
"""

import json
import re
import sqlite3
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional

from visualization.config import TRANSLATION_DB_PATH
from visualization.zh_math_lexicon import contains_hanzi, lookup_lexicon_gloss


DEFAULT_OLLAMA_BASE_URL = "http://127.0.0.1:11434"
DEFAULT_TRANSLATION_MODEL = "qwen2.5:7b"


def _repair_json_latex(text: str) -> str:
    """
    Recover TeX commands accidentally interpreted as JSON control escapes
    (\f -> \\f, \b -> \\b, \r -> \\r, \t -> \\t) in LLM JSON responses.
    """
    if not text:
        return ""
    out = str(text)
    out = out.replace("\x0c", "\\f").replace("\x08", "\\b").replace("\r", "\\r")
    out = re.sub(
        r"\t(?=(ext|imes|heta|an|o|au|op|riangle|herefore|frac|wo))",
        r"\\t",
        out,
    )
    return out


def _parse_llm_json(raw_text: str) -> Dict[str, Any]:
    """Parse JSON object from LLM text output, repairing unescaped LaTeX backslashes if needed."""
    cleaned = raw_text.strip()
    try:
        obj = json.loads(cleaned)
        if isinstance(obj, dict):
            return obj
    except json.JSONDecodeError:
        pass

    match = re.search(r"\{.*\}", cleaned, flags=re.DOTALL)
    if not match:
        raise ValueError(f"Could not find JSON object in Ollama output: {cleaned[:200]}")
    candidate = match.group(0)
    try:
        obj = json.loads(candidate)
    except json.JSONDecodeError:
        repaired = re.sub(r'(?<!\\)\\(?![\\"/bfnrtu])', r"\\\\", candidate)
        obj = json.loads(repaired)
    if not isinstance(obj, dict):
        raise ValueError("Parsed Ollama response is not a JSON dictionary.")
    return obj


class XES3G5MTranslator:
    """
    Thread-safe SQLite-cached Chinese-to-English translator powered by local Ollama
    with offline mathematical lexicon fallback for instant token hover glosses.
    """

    def __init__(
        self,
        db_path: Path = TRANSLATION_DB_PATH,
        ollama_base_url: str = DEFAULT_OLLAMA_BASE_URL,
        model: str = DEFAULT_TRANSLATION_MODEL,
    ):
        """Initialize SQLite schema (KCs, questions, token glosses) and configure local Ollama endpoint."""
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.ollama_base_url = ollama_base_url.rstrip("/")
        self.generate_url = f"{self.ollama_base_url}/api/generate"
        self.tags_url = f"{self.ollama_base_url}/api/tags"
        self.model = model
        self._db_lock = threading.Lock()
        self._init_db()

    def _connect(self) -> sqlite3.Connection:
        """Open a SQLite connection configured for concurrent read/write safety."""
        conn = sqlite3.connect(str(self.db_path), timeout=30.0, check_same_thread=False)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL;")
        return conn

    def _init_db(self) -> None:
        """Create KC, question, and token gloss translation cache tables if not present."""
        with self._db_lock:
            with self._connect() as conn:
                conn.execute(
                    """
                    CREATE TABLE IF NOT EXISTS kc_translations (
                        kc_zh TEXT PRIMARY KEY,
                        kc_en TEXT NOT NULL,
                        provider TEXT,
                        updated_at REAL
                    )
                    """
                )
                conn.execute(
                    """
                    CREATE TABLE IF NOT EXISTS question_translations (
                        qid INTEGER PRIMARY KEY,
                        content_en TEXT,
                        options_en_json TEXT,
                        answer_en TEXT,
                        analysis_en TEXT,
                        token_glosses_json TEXT,
                        provider TEXT,
                        updated_at REAL
                    )
                    """
                )
                conn.execute(
                    """
                    CREATE TABLE IF NOT EXISTS token_glosses (
                        term_zh TEXT PRIMARY KEY,
                        gloss_en TEXT NOT NULL,
                        provider TEXT,
                        updated_at REAL
                    )
                    """
                )
                conn.commit()

    def check_ollama_status(self, timeout: float = 2.0) -> Dict[str, Any]:
        """Probe local Ollama daemon and verify whether the translation model is available."""
        try:
            req = urllib.request.Request(self.tags_url, method="GET")
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            models = [str(m.get("name", "")) for m in data.get("models", [])]
            has_model = any(self.model == m or m.startswith(self.model.split(":")[0]) for m in models)
            return {
                "available": True,
                "model": self.model,
                "model_installed": has_model,
                "installed_models": models,
            }
        except Exception as exc:
            return {
                "available": False,
                "model": self.model,
                "model_installed": False,
                "error": str(exc),
            }

    def _call_ollama(
        self,
        prompt: str,
        num_predict: int = 900,
        timeout: float = 45.0,
        retries: int = 2,
    ) -> Dict[str, Any]:
        """Invoke Ollama /api/generate with JSON mode and deterministic temperature."""
        payload = {
            "model": self.model,
            "prompt": prompt,
            "stream": False,
            "format": "json",
            "keep_alive": "30m",
            "options": {
                "temperature": 0.0,
                "num_predict": num_predict,
                "num_ctx": 4096,
            },
        }
        last_err: Optional[Exception] = None
        for attempt in range(retries):
            try:
                req = urllib.request.Request(
                    self.generate_url,
                    data=json.dumps(payload).encode("utf-8"),
                    headers={"Content-Type": "application/json"},
                )
                with urllib.request.urlopen(req, timeout=timeout) as resp:
                    body = json.loads(resp.read().decode("utf-8"))
                raw_text = str(body.get("response", ""))
                return _parse_llm_json(raw_text)
            except Exception as exc:
                last_err = exc
                time.sleep(0.4 * (attempt + 1))
        raise RuntimeError(f"Ollama translation call failed: {last_err}")

    # ------------------------------------------------------------------
    # Knowledge Component (KC) Translation Cache
    # ------------------------------------------------------------------
    def get_all_cached_kc_translations(self) -> Dict[str, str]:
        """Load all cached Chinese -> English KC translations into memory."""
        with self._db_lock:
            with self._connect() as conn:
                rows = conn.execute("SELECT kc_zh, kc_en FROM kc_translations").fetchall()
        return {str(r["kc_zh"]): str(r["kc_en"]) for r in rows}

    def get_kc_translation(self, kc_zh: str) -> Optional[str]:
        """Look up a single cached KC translation."""
        with self._db_lock:
            with self._connect() as conn:
                row = conn.execute(
                    "SELECT kc_en FROM kc_translations WHERE kc_zh = ?", (kc_zh,)
                ).fetchone()
        return str(row["kc_en"]) if row else None

    def translate_kc_batch(self, kc_list: List[str], batch_size: int = 40) -> Dict[str, str]:
        """
        Translate missing Chinese KC taxonomy terms into concise academic English math labels.
        Returns a mapping covering all requested items found in cache or newly translated.
        """
        unique_terms = [t.strip() for t in dict.fromkeys(kc_list) if t and t.strip()]
        if not unique_terms:
            return {}

        existing = self.get_all_cached_kc_translations()
        missing = [t for t in unique_terms if t not in existing]
        if not missing:
            return {t: existing[t] for t in unique_terms}

        for start in range(0, len(missing), batch_size):
            chunk = missing[start : start + batch_size]
            indexed_input = {str(i): term for i, term in enumerate(chunk)}
            prompt = (
                "You are an expert bilingual K-12 mathematics curriculum translator.\n"
                "Translate each Chinese math knowledge concept / curriculum node below into a concise, "
                "accurate English mathematical term (2 to 6 words, Title Case).\n"
                "Return strictly valid JSON mapping each numeric string key to its English translation.\n\n"
                f"Input JSON:\n{json.dumps(indexed_input, ensure_ascii=False)}"
            )
            try:
                parsed = self._call_ollama(prompt, num_predict=1000, timeout=60.0)
                now = time.time()
                to_save = []
                for i, zh_term in enumerate(chunk):
                    en_val = parsed.get(str(i)) or parsed.get(zh_term)
                    if isinstance(en_val, str) and en_val.strip():
                        clean_en = en_val.strip()
                        existing[zh_term] = clean_en
                        to_save.append((zh_term, clean_en, f"ollama:{self.model}", now))
                if to_save:
                    with self._db_lock:
                        with self._connect() as conn:
                            conn.executemany(
                                """
                                INSERT INTO kc_translations (kc_zh, kc_en, provider, updated_at)
                                VALUES (?, ?, ?, ?)
                                ON CONFLICT(kc_zh) DO UPDATE SET
                                    kc_en=excluded.kc_en,
                                    provider=excluded.provider,
                                    updated_at=excluded.updated_at
                                """,
                                to_save,
                            )
                            conn.commit()
            except Exception:
                # Gracefully stop batching if Ollama is unavailable; cached items stay intact
                break

        return {t: existing[t] for t in unique_terms if t in existing}

    # ------------------------------------------------------------------
    # Global Token Gloss Cache & Merged Lexicon Resolution
    # ------------------------------------------------------------------
    def get_cached_token_glosses(self, terms_zh: Optional[List[str]] = None) -> Dict[str, Dict[str, str]]:
        """Retrieve cached token glosses from SQLite `token_glosses` table."""
        with self._db_lock:
            with self._connect() as conn:
                if terms_zh is None:
                    rows = conn.execute("SELECT term_zh, gloss_en, provider FROM token_glosses").fetchall()
                else:
                    clean = [t.strip() for t in dict.fromkeys(terms_zh) if t and t.strip()]
                    if not clean:
                        return {}
                    placeholders = ",".join("?" for _ in clean)
                    rows = conn.execute(
                        f"SELECT term_zh, gloss_en, provider FROM token_glosses WHERE term_zh IN ({placeholders})",
                        clean,
                    ).fetchall()
        return {
            str(r["term_zh"]): {
                "gloss": str(r["gloss_en"]),
                "source": "ollama_cached",
                "provider": str(r["provider"] or "sqlite"),
            }
            for r in rows
        }

    def _save_global_token_glosses(self, gloss_map: Dict[str, str], provider: str) -> None:
        """Persist non-empty Chinese -> English token glosses into global SQLite cache."""
        clean_rows = [
            (str(k).strip(), str(v).strip(), provider, time.time())
            for k, v in gloss_map.items()
            if str(k).strip() and str(v).strip() and contains_hanzi(str(k))
        ]
        if not clean_rows:
            return
        with self._db_lock:
            with self._connect() as conn:
                conn.executemany(
                    """
                    INSERT INTO token_glosses (term_zh, gloss_en, provider, updated_at)
                    VALUES (?, ?, ?, ?)
                    ON CONFLICT(term_zh) DO UPDATE SET
                        gloss_en=excluded.gloss_en,
                        provider=excluded.provider,
                        updated_at=excluded.updated_at
                    """,
                    clean_rows,
                )
                conn.commit()

    def get_merged_gloss_map(
        self,
        qid: Optional[int],
        terms_zh: List[str],
        cached_question_trans: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Dict[str, str]]:
        """
        Merge token glosses in priority order for every requested Chinese term:
        1. Per-question contextual Ollama gloss (`source="ollama_context"`)
        2. Global SQLite `token_glosses` (`source="ollama_cached"`)
        3. Offline `ZH_MATH_LEXICON` (`source="math_lexicon"`)
        """
        clean_terms = [t.strip() for t in dict.fromkeys(terms_zh) if t and t.strip() and contains_hanzi(t)]
        if not clean_terms:
            return {}

        q_trans = cached_question_trans
        if q_trans is None and qid is not None:
            q_trans = self.get_cached_question_translation(int(qid))
        ctx_glosses = (q_trans or {}).get("token_glosses") or {}
        global_glosses = self.get_cached_token_glosses(clean_terms)

        merged: Dict[str, Dict[str, str]] = {}
        for term in clean_terms:
            if term in ctx_glosses and str(ctx_glosses[term]).strip():
                merged[term] = {
                    "gloss": str(ctx_glosses[term]).strip(),
                    "source": "ollama_context",
                }
            elif term in global_glosses:
                merged[term] = {
                    "gloss": global_glosses[term]["gloss"],
                    "source": "ollama_cached",
                }
            else:
                lex = lookup_lexicon_gloss(term)
                if lex:
                    merged[term] = {
                        "gloss": lex,
                        "source": "math_lexicon",
                    }
        return merged

    # ------------------------------------------------------------------
    # Question, Options, Solution & Token Gloss Translation Cache
    # ------------------------------------------------------------------
    def get_cached_question_translation(self, qid: int) -> Optional[Dict[str, Any]]:
        """Retrieve cached question translation from SQLite (0ms) or None if uncached."""
        with self._db_lock:
            with self._connect() as conn:
                row = conn.execute(
                    "SELECT * FROM question_translations WHERE qid = ?", (int(qid),)
                ).fetchone()
        if not row:
            return None
        return {
            "qid": int(row["qid"]),
            "content_en": row["content_en"],
            "options_en": json.loads(row["options_en_json"]) if row["options_en_json"] else {},
            "answer_en": row["answer_en"],
            "analysis_en": row["analysis_en"],
            "token_glosses": json.loads(row["token_glosses_json"]) if row["token_glosses_json"] else {},
            "provider": row["provider"],
            "updated_at": row["updated_at"],
            "status": "ok",
        }

    def get_cache_stats(self) -> Dict[str, int]:
        """Return total cached KC, question, and token gloss translation counts."""
        with self._db_lock:
            with self._connect() as conn:
                n_kc = int(conn.execute("SELECT COUNT(*) FROM kc_translations").fetchone()[0])
                n_q = int(conn.execute("SELECT COUNT(*) FROM question_translations").fetchone()[0])
                n_tok = int(conn.execute("SELECT COUNT(*) FROM token_glosses").fetchone()[0])
        return {"cached_kcs": n_kc, "cached_questions": n_q, "cached_tokens": n_tok}

    def _translate_missing_token_glosses(
        self,
        zh_tokens: List[str],
        context_zh: str,
        context_en: str,
    ) -> Dict[str, str]:
        """Translate short Chinese tokens/keywords from attention maps into English glosses."""
        clean_tokens = [t.strip() for t in dict.fromkeys(zh_tokens) if t and contains_hanzi(t)]
        if not clean_tokens:
            return {}
        prompt = (
            "Provide concise English mathematical glosses (1-4 words each) for the Chinese tokens/phrases "
            "extracted from this math problem.\n"
            f"Chinese context: {context_zh[:400]}\n"
            f"English context: {context_en[:400]}\n"
            f"Tokens JSON array: {json.dumps(clean_tokens, ensure_ascii=False)}\n"
            'Return strictly valid JSON: {"glosses": {"<zh_token>": "<english_gloss>"}}'
        )
        try:
            parsed = self._call_ollama(prompt, num_predict=550, timeout=25.0)
            gloss_map = parsed.get("glosses", parsed)
            if isinstance(gloss_map, dict):
                cleaned = {
                    str(k): str(v).strip()
                    for k, v in gloss_map.items()
                    if str(k) in clean_tokens and str(v).strip()
                }
                if cleaned:
                    self._save_global_token_glosses(cleaned, provider=f"ollama:{self.model}")
                return cleaned
        except Exception:
            pass
        return {}

    def translate_tokens_on_demand(
        self,
        terms_zh: List[str],
        qid: Optional[int] = None,
        context_zh: str = "",
        context_en: str = "",
    ) -> Dict[str, Any]:
        """
        Resolve English glosses for hovered Chinese tokens/compound spans:
        1. Checks per-question SQLite cache, global `token_glosses`, and offline math lexicon.
        2. For any terms missing from both SQLite caches and offline lexicon, calls local Ollama
           with problem context and persists results to SQLite for future 0ms lookups.
        3. Never fails hard when Ollama is offline.
        """
        clean_terms = [t.strip() for t in dict.fromkeys(terms_zh) if t and t.strip() and contains_hanzi(t)][:25]
        if not clean_terms:
            return {"status": "ok", "glosses": {}}

        cached_q = self.get_cached_question_translation(int(qid)) if qid is not None else None
        merged = self.get_merged_gloss_map(qid, clean_terms, cached_question_trans=cached_q)

        # Call Ollama for terms absent from SQLite caches (prioritizing terms not in lexicon,
        # or terms missing contextual disambiguation when Ollama is fast & online)
        ctx_glosses = dict((cached_q or {}).get("token_glosses") or {})
        global_glosses = self.get_cached_token_glosses(clean_terms)
        missing_all = [t for t in clean_terms if t not in ctx_glosses and t not in global_glosses]
        missing_hard = [t for t in missing_all if lookup_lexicon_gloss(t) is None]

        # Translate uncached non-lexicon terms (and up to 6 remaining uncached terms for context)
        to_query = missing_hard or missing_all[:6]
        ollama_ok = True
        if to_query:
            new_glosses = self._translate_missing_token_glosses(
                to_query,
                context_zh=context_zh,
                context_en=context_en or ((cached_q or {}).get("content_en") or ""),
            )
            if new_glosses:
                if cached_q is not None and qid is not None:
                    ctx_glosses.update(new_glosses)
                    with self._db_lock:
                        with self._connect() as conn:
                            conn.execute(
                                "UPDATE question_translations SET token_glosses_json = ?, updated_at = ? WHERE qid = ?",
                                (json.dumps(ctx_glosses, ensure_ascii=False), time.time(), int(qid)),
                            )
                            conn.commit()
                for k, v in new_glosses.items():
                    merged[k] = {
                        "gloss": v,
                        "source": "ollama_context" if cached_q is not None else "ollama_cached",
                    }
            else:
                ollama_ok = False

        return {
            "status": "ok" if (merged or ollama_ok) else "unavailable",
            "glosses": merged,
        }

    def translate_question(
        self,
        qid: int,
        question_raw: Dict[str, Any],
        top_zh_tokens: Optional[List[str]] = None,
        force: bool = False,
    ) -> Dict[str, Any]:
        """
        Translate a Chinese XES3G5M question, its options, answer, solution analysis,
        KC terms, and up to 35 attended Chinese tokens/word spans into academic English.
        """
        qid = int(qid)
        kc_terms = question_raw.get("kc_terms_zh", [])
        if kc_terms:
            self.translate_kc_batch(kc_terms)

        cached = None if force else self.get_cached_question_translation(qid)
        req_tokens = [
            t.strip() for t in dict.fromkeys(top_zh_tokens or [])
            if t and t.strip() and contains_hanzi(t)
        ][:35]

        if cached is not None:
            # Lazily fill any newly requested token glosses without re-translating the whole question
            existing_glosses = dict(cached.get("token_glosses") or {})
            missing_toks = [t for t in req_tokens if t not in existing_glosses]
            if missing_toks:
                new_glosses = self._translate_missing_token_glosses(
                    missing_toks,
                    context_zh=question_raw.get("content_zh", ""),
                    context_en=cached.get("content_en", ""),
                )
                if new_glosses:
                    existing_glosses.update(new_glosses)
                    cached["token_glosses"] = existing_glosses
                    with self._db_lock:
                        with self._connect() as conn:
                            conn.execute(
                                "UPDATE question_translations SET token_glosses_json = ?, updated_at = ? WHERE qid = ?",
                                (json.dumps(existing_glosses, ensure_ascii=False), time.time(), qid),
                            )
                            conn.commit()
            return cached

        # Construct structured translation request for Ollama
        payload_in = {
            "content_zh": question_raw.get("content_zh", ""),
            "options_zh": question_raw.get("options_zh", {}),
            "answer_zh": question_raw.get("answer_zh", ""),
            "analysis_zh": question_raw.get("analysis_zh", ""),
            "tokens_zh": req_tokens,
        }
        prompt = (
            "You are an expert bilingual elementary/middle-school Olympiad mathematics translator.\n"
            "Translate the Chinese mathematics problem below into clear, natural academic English.\n"
            "CRITICAL RULES:\n"
            "1. Preserve ALL LaTeX expressions ($...$) and special tags ([BLANK], [IMG_0], [IMG_1], etc.) EXACTLY verbatim.\n"
            "2. For `answer_en`, keep option letters (A, B, C, D) or LaTeX numbers intact, translating any Chinese words.\n"
            "3. For `token_glosses`, provide concise 1-4 word English glosses for every item in `tokens_zh`.\n"
            "4. Return strictly valid JSON with keys: `content_en`, `options_en` (object with same keys as `options_zh`), "
            "`answer_en`, `analysis_en`, and `token_glosses` (object).\n\n"
            f"Input JSON:\n{json.dumps(payload_in, ensure_ascii=False)}"
        )

        try:
            parsed = self._call_ollama(prompt, num_predict=1300, timeout=60.0)
            content_en = _repair_json_latex(str(parsed.get("content_en", "")).strip())
            if not content_en:
                raise ValueError("Empty content_en returned by Ollama")
            raw_opts_en = parsed.get("options_en", {})
            options_en = (
                {str(k): _repair_json_latex(str(v).strip()) for k, v in raw_opts_en.items()}
                if isinstance(raw_opts_en, dict)
                else {}
            )
            answer_en = _repair_json_latex(str(parsed.get("answer_en", payload_in["answer_zh"])).strip())
            analysis_en = _repair_json_latex(str(parsed.get("analysis_en", "")).strip())
            raw_gloss = parsed.get("token_glosses", {})
            token_glosses = (
                {str(k): str(v).strip() for k, v in raw_gloss.items() if str(v).strip()}
                if isinstance(raw_gloss, dict)
                else {}
            )

            now = time.time()
            provider = f"ollama:{self.model}"
            if token_glosses:
                self._save_global_token_glosses(token_glosses, provider=provider)

            with self._db_lock:
                with self._connect() as conn:
                    conn.execute(
                        """
                        INSERT INTO question_translations (
                            qid, content_en, options_en_json, answer_en, analysis_en,
                            token_glosses_json, provider, updated_at
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                        ON CONFLICT(qid) DO UPDATE SET
                            content_en=excluded.content_en,
                            options_en_json=excluded.options_en_json,
                            answer_en=excluded.answer_en,
                            analysis_en=excluded.analysis_en,
                            token_glosses_json=excluded.token_glosses_json,
                            provider=excluded.provider,
                            updated_at=excluded.updated_at
                        """,
                        (
                            qid,
                            content_en,
                            json.dumps(options_en, ensure_ascii=False),
                            answer_en,
                            analysis_en,
                            json.dumps(token_glosses, ensure_ascii=False),
                            provider,
                            now,
                        ),
                    )
                    conn.commit()

            return {
                "qid": qid,
                "content_en": content_en,
                "options_en": options_en,
                "answer_en": answer_en,
                "analysis_en": analysis_en,
                "token_glosses": token_glosses,
                "provider": provider,
                "updated_at": now,
                "status": "ok",
            }
        except Exception as exc:
            return {
                "qid": qid,
                "content_en": None,
                "options_en": {},
                "answer_en": None,
                "analysis_en": None,
                "token_glosses": {},
                "provider": None,
                "status": "unavailable",
                "error": str(exc),
            }
