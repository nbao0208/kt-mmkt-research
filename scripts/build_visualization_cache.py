"""
CLI Utility to Precompute Fold-0 Visualization Caches and XES3G5M Translations.

Generates:
1. Lightweight Fold-0 item caches (`visualization/cache/{dataset}_item_cache_fold0.pt`).
2. Fold-0 student & stratified overview indices (`visualization/cache/{dataset}_student_index_fold0.json`).
3. Optional batch Chinese -> English translation of all 1,175 XES3G5M KCs and top showcase
   questions via local Ollama (`qwen2.5:7b`).

Usage:
    conda run -n kt-research-env python scripts/build_visualization_cache.py --dataset all --pretranslate-kcs --pretranslate-showcase 20
"""

import argparse
import json
import os
import sys

# Ensure project root is importable
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from visualization.config import DATASET_CONFIGS
from visualization.inference_engine import DatasetInferenceEngine, build_item_cache_fold0
from visualization.question_store import EediQuestionStore, XES3G5MQuestionStore
from visualization.translator import XES3G5MTranslator


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments for cache precomputation and optional pre-translation."""
    parser = argparse.ArgumentParser(description="Build Fold-0 visualization caches.")
    parser.add_argument(
        "--dataset",
        type=str,
        default="all",
        choices=["all", "eedi", "xes3g5m"],
        help="Target dataset to precompute ('all', 'eedi', or 'xes3g5m').",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Force rebuilding item caches and student indices even if files exist.",
    )
    parser.add_argument(
        "--pretranslate-kcs",
        action="store_true",
        help="Pre-translate all 1,175 XES3G5M Chinese KC labels into English via Ollama.",
    )
    parser.add_argument(
        "--pretranslate-showcase",
        type=int,
        default=0,
        help="Pre-translate N showcase questions from top XES3G5M students via Ollama.",
    )
    return parser.parse_args()


def main() -> None:
    """Execute cache construction and optional XES3G5M translation warming."""
    args = parse_args()
    targets = ["eedi", "xes3g5m"] if args.dataset == "all" else [args.dataset]

    engines = {}
    for ds_key in targets:
        build_item_cache_fold0(ds_key, force=args.force)
        store = EediQuestionStore() if ds_key == "eedi" else XES3G5MQuestionStore()
        engine = DatasetInferenceEngine(ds_key, question_store=store)
        if args.force or not DATASET_CONFIGS[ds_key].student_index_path.exists():
            engine.build_student_index_fold0(save=True)
        engines[ds_key] = (store, engine)

        ov = engine.dataset_overview
        g_acd = ov["global_models"]["acd_mmkt_v3"]
        g_dkt = ov["global_models"]["dkt"]
        print(
            f"[{ds_key.upper()}] Ready: {ov['num_test_students']:,} students, "
            f"{ov['num_eval_interactions']:,} eval steps | "
            f"Fold-0 AUC ACD={g_acd['auc']:.4f} vs DKT={g_dkt['auc']:.4f}"
        )

    if "xes3g5m" in engines and (args.pretranslate_kcs or args.pretranslate_showcase > 0):
        xes_store, xes_engine = engines["xes3g5m"]
        translator = XES3G5MTranslator()
        status = translator.check_ollama_status(timeout=5.0)
        if not status.get("available"):
            print(f"[XES3G5M Translation] Ollama unavailable ({status.get('error')}); skipping pre-translation.")
            return

        if args.pretranslate_kcs:
            all_kc_terms = list(xes_store.kc_zh_by_id.values())
            print(f"[XES3G5M Translation] Translating {len(all_kc_terms)} KC terms via {translator.model}...")
            res = translator.translate_kc_batch(all_kc_terms, batch_size=40)
            print(f"[XES3G5M Translation] Cached KC terms: {len(res)}/{len(all_kc_terms)}")

        if args.pretranslate_showcase > 0:
            # Collect top showcase questions where ACD beats all 3 baselines on the top students
            showcase_qids = []
            seen_q = set()
            top_students = xes_engine.query_students(preset="acd_beats_all", limit=10)["items"]
            for s_row in top_students:
                traj = xes_engine.get_student_trajectory(s_row["uid"])
                for st in traj["steps"]:
                    if st["acd_beats_all"] and st["q_id"] not in seen_q:
                        seen_q.add(st["q_id"])
                        showcase_qids.append(st["q_id"])
                        if len(showcase_qids) >= args.pretranslate_showcase:
                            break
                if len(showcase_qids) >= args.pretranslate_showcase:
                    break

            print(f"[XES3G5M Translation] Pre-translating {len(showcase_qids)} showcase questions...")
            ok_cnt = 0
            for qid in showcase_qids:
                raw_q = xes_store.get_raw_question_for_translation(qid)
                out = translator.translate_question(qid, raw_q)
                if out.get("status") == "ok":
                    ok_cnt += 1
            print(f"[XES3G5M Translation] Pre-translated {ok_cnt}/{len(showcase_qids)} questions.")


if __name__ == "__main__":
    main()
