"""
Trajectory-Level Evidence Plausibility Audit (Tiers 1 & 4, v3 vs v3.1) on Eedi & XES3G5M.

Evaluates both ACD-MMKTv3 (ref_v3_full, Fold-0) and ACD-MMKTv3.1 (v3_1_pairwise_gcn, Fold-0)
across identical stratified test student cohorts (~250 Eedi students; ~200 XES3G5M students):

1. Tier 4 Retrieval Relevance & Recency Bias:
   - Same-KC attention share, Top-1/Top-3 same-KC hit rates, parent-domain match,
     concentration ratio, and off-KC step-(t-1) recency trap rate.
2. Per-Head Specialization & Temporal Forgetting (v3 vs v3.1):
   - Per-head entropy, effective support, mean step distance, same-KC share.
   - Pre-gap vs post-gap attention allocation across >=1d and >=7d forgetting gaps.
3. Polarity Consistency between Tier 4 Retrieved History and Tier 1 Prediction:
   - Correlation of attention-weighted historical correctness r_bar with theta_{u,t}.
   - Apparent contradiction rate decomposed into legitimate IRT difficulty overrides
     vs genuine theta_{u,t} polarity mismatches.
4. Eedi Post-Diagnostic Signal (v_post^diag) Utilization:
   - Whether dominant-misconception and overconfident errors receive distinct retrieval
     weights and induce stronger subsequent theta_{u,t} penalties than ordinary errors.
5. Comprehensive Candidate Case Study Extraction:
   - Exports full side-by-side v3 & v3.1 4-tier evidence payloads across plausible
     successes, instructive failure/artifact modes, and v3-vs-v3.1 divergence cases.
"""

import json
import math
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import scipy.stats as stats
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from visualization.config import DATASET_CONFIGS
from visualization.inference_engine import DatasetInferenceEngine, SharedDatasetContext
from visualization.question_store import EediQuestionStore, XES3G5MQuestionStore
from visualization.translator import XES3G5MTranslator


OUTPUT_DIR = PROJECT_ROOT / "outputs" / "reports" / "evidence_audit"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
_LOG1P_1E7 = math.log1p(1e7)


def _select_stratified_students(
    eng_v3: DatasetInferenceEngine,
    eng_v31: DatasetInferenceEngine,
    target_n: int,
) -> List[int]:
    """
    Select a deterministic, diverse stratified sample of test student UIDs covering
    high/low gain, visual-rich, long-gap (>=1d), cold-start, misconception, and long sequences.
    """
    summaries = eng_v3.student_summaries
    selected: List[int] = []
    seen = set()

    def _add_top(cands: List[Dict[str, Any]], k: int) -> None:
        cnt = 0
        for r in cands:
            u = int(r["uid"])
            if u not in seen:
                seen.add(u)
                selected.append(u)
                cnt += 1
                if cnt >= k:
                    break

    # Prioritize strata evenly so rare phenomena (long-gap, cold-start, misconceptions) are well represented
    v31_summaries = eng_v31.student_summaries
    _add_top(sorted(v31_summaries, key=lambda r: r.get("num_long_gap_1d", 0), reverse=True), target_n // 5)
    _add_top(sorted(summaries, key=lambda r: r.get("num_cold_start_items", 0), reverse=True), target_n // 6)
    _add_top(sorted(summaries, key=lambda r: r.get("num_visual_items", 0), reverse=True), target_n // 6)
    _add_top(sorted(summaries, key=lambda r: r.get("num_misconception_steps", 0) + r.get("num_overconfident_errors", 0), reverse=True), target_n // 6)
    _add_top(sorted(summaries, key=lambda r: r.get("acd_only_wins", 0), reverse=True), target_n // 6)
    _add_top(sorted(summaries, key=lambda r: r.get("acd_only_losses", 0), reverse=True), target_n // 10)

    # Fill remaining quota uniformly across sorted UIDs
    all_uids = sorted(int(r["uid"]) for r in summaries)
    if len(selected) < target_n and all_uids:
        step = max(1, len(all_uids) // max(target_n - len(selected), 1))
        for u in all_uids[::step]:
            if u not in seen:
                seen.add(u)
                selected.append(u)
                if len(selected) >= target_n:
                    break
    return selected[:target_n]


def _build_question_domain_lookup(dataset_key: str, qstore: Any) -> Dict[int, str]:
    """Map each question ID to its coarse level-1 root mathematical domain."""
    num_q = DATASET_CONFIGS[dataset_key].num_questions
    dom_map: Dict[int, str] = {}
    for qid in range(num_q):
        kcs = qstore.get_question_kcs(qid)
        if not kcs:
            dom_map[qid] = "unknown"
            continue
        if dataset_key == "eedi":
            rp = kcs[0].get("route_parts", [])
            # route_parts[0] is root "Mathematics"; route_parts[1] is Number / Algebra / Geometry and Measure
            dom_map[qid] = rp[1] if len(rp) > 1 else (rp[0] if rp else "unknown")
        else:
            rp = kcs[0].get("route_parts_zh", [])
            dom_map[qid] = rp[0] if rp else "unknown"
    return dom_map


def analyze_cohort_trajectories(
    dataset_key: str,
    qstore: Any,
    shared: SharedDatasetContext,
    eng_v3: DatasetInferenceEngine,
    eng_v31: DatasetInferenceEngine,
    cohort_uids: List[int],
) -> Dict[str, Any]:
    """Run both v3 and v3.1 on the exact same cohort of test students and compute Tier-1/4 metrics."""
    num_q = DATASET_CONFIGS[dataset_key].num_questions
    kc_sets: List[set] = []
    for qid in range(num_q):
        kc_sets.append({
            int(k)
            for v, k in zip(qstore.question_kc_mask[qid], qstore.question_leaf_kcs[qid])
            if bool(v)
        })
    dom_map = _build_question_domain_lookup(dataset_key, qstore)

    strided = shared.strided_test
    q_seq_all = strided["q_seq"].numpy()
    r_seq_all = strided["r_seq"].numpy()
    norm_lag_all = strided["norm_delta_t_lag"].numpy()
    eval_mask_all = shared.eval_mask.numpy()
    post_diag_all = strided["post_diag_vec"][0].numpy() if "post_diag_vec" in strided else None

    engines = {"acd_mmkt_v3": eng_v3, "acd_mmkt_v3_1_pairwise_gcn": eng_v31}
    stats_out: Dict[str, Any] = {
        "cohort_students": len(cohort_uids),
    }

    # Also track per-step predictions for candidate case mining
    interesting_cases: Dict[str, List[Dict[str, Any]]] = defaultdict(list)

    # First cache live window outputs for both engines over the cohort
    live_cache: Dict[str, Dict[int, Dict[int, Dict[str, Any]]]] = {m: {} for m in engines}
    for m_key, eng in engines.items():
        for uid in cohort_uids:
            live_cache[m_key][uid] = eng._run_student_windows_live(uid)

    for m_key, eng in engines.items():
        same_kc_shares = []
        top1_same_kc = []
        top3_same_kc = []
        same_dom_shares = []
        conc_ratios = []
        off_kc_recency_traps = []
        any_top1_is_prev1 = []

        # No same-KC history available
        no_kc_dom_shares = []
        no_kc_top1_is_prev1 = []

        # Per-head metrics (4 heads)
        head_entropies = [[] for _ in range(4)]
        head_eff_steps = [[] for _ in range(4)]
        head_mean_dist = [[] for _ in range(4)]
        head_same_kc_share = [[] for _ in range(4)]
        head_prev1_weight = [[] for _ in range(4)]

        # Temporal forgetting across long gaps (steps shortly after a >=1d or >=7d gap)
        post_gap_1d_pre_share = []
        post_gap_1d_head_pre = [[] for _ in range(4)]
        post_gap_7d_pre_share = []
        post_gap_7d_head_pre = [[] for _ in range(4)]
        on_gap_1d_theta_shift = []
        on_gap_7d_theta_shift = []
        on_gap_1d_prev1_w = []
        on_gap_7d_prev1_w = []

        # Polarity consistency
        r_bar_alpha_list = []
        r_bar_top5_list = []
        theta_list = []
        tilde_mu_list = []
        p_hat_list = []
        r_true_list = []

        # Contradiction breakdown counters
        pos_hist_pred_neg = 0
        pos_hist_legit_hard = 0
        pos_hist_true_neg_theta = 0
        neg_hist_pred_pos = 0
        neg_hist_legit_easy = 0
        neg_hist_true_pos_theta = 0
        pos_hist_total = 0
        neg_hist_total = 0

        # Eedi v_post_diag error weighting & subsequent same-KC theta shift
        dom_misc_w_near, ord_err_w_near = [], []
        overconf_w_near, non_overconf_w_near = [], []
        after_dom_misc_theta, after_ord_err_theta = [], []
        after_overconf_theta, after_non_overconf_theta = [], []

        total_eval_steps = 0

        for uid in cohort_uids:
            s_map = shared.student_step_maps[uid]
            win_out_map = live_cache[m_key][uid]

            # Process unique evaluated steps via their assigned window
            for g_step, (wi, loc, flat_i) in sorted(s_map["steps"].items()):
                if flat_i < 0 or loc < 1:
                    continue
                total_eval_steps += 1
                wo = win_out_map[wi]
                q_row = q_seq_all[wi, : loc + 1]
                r_row = r_seq_all[wi, : loc + 1]
                lag_days_row = np.expm1(np.clip(norm_lag_all[wi, : loc + 1], 0.0, 1.0) * _LOG1P_1E7) / 86400.0

                target_q = int(q_row[loc])
                target_r = int(r_row[loc])
                target_kcs = kc_sets[target_q]
                target_dom = dom_map[target_q]

                alpha = wo["alpha_ret"][loc, :loc].astype(np.float64)
                a_sum = float(alpha.sum())
                if a_sum > 0:
                    alpha = alpha / a_sum
                a_heads = wo["alpha_heads"][:, loc, :loc].astype(np.float64)

                theta_t = float(wo["theta"][loc])
                tmu_t = float(wo["tilde_mu"][loc])
                p_t = float(wo["probs"][loc])

                past_q = q_row[:loc]
                past_r = r_row[:loc]
                same_kc_mask = np.array([bool(target_kcs & kc_sets[int(pq)]) for pq in past_q], dtype=bool)
                same_dom_mask = np.array([dom_map[int(pq)] == target_dom for pq in past_q], dtype=bool)

                top1_tau = int(np.argmax(alpha))
                top3_tau = np.argsort(alpha)[::-1][:3]
                top5_tau = np.argsort(alpha)[::-1][:5]
                any_top1_is_prev1.append(top1_tau == (loc - 1))

                same_cnt = int(same_kc_mask.sum())
                diff_cnt = int(loc - same_cnt)
                sk_share = float(alpha[same_kc_mask].sum())
                sd_share = float(alpha[same_dom_mask].sum())

                if same_cnt > 0:
                    same_kc_shares.append(sk_share)
                    top1_same_kc.append(bool(same_kc_mask[top1_tau]))
                    top3_same_kc.append(bool(same_kc_mask[top3_tau].any()))
                    same_dom_shares.append(sd_share)
                    if diff_cnt > 0:
                        m_same = sk_share / same_cnt
                        m_diff = (1.0 - sk_share) / diff_cnt
                        if m_diff > 1e-9:
                            conc_ratios.append(m_same / m_diff)
                    # Off-KC recency trap: step loc-1 has different KC, yet receives Top-1 attention
                    if not same_kc_mask[loc - 1]:
                        off_kc_recency_traps.append(top1_tau == (loc - 1))
                else:
                    no_kc_dom_shares.append(sd_share)
                    no_kc_top1_is_prev1.append(top1_tau == (loc - 1))

                # Per-head diagnostics (sample every step for fast exact means)
                dists = np.arange(loc, 0, -1, dtype=np.float64)
                for h in range(4):
                    ah = a_heads[h]
                    ah_s = float(ah.sum())
                    if ah_s > 0:
                        ah = ah / ah_s
                    nz = ah[ah > 1e-12]
                    ent = float(-np.sum(nz * np.log(nz))) if nz.size > 0 else 0.0
                    head_entropies[h].append(ent)
                    head_eff_steps[h].append(float(math.exp(ent)))
                    head_mean_dist[h].append(float(np.dot(ah, dists)))
                    if same_cnt > 0:
                        head_same_kc_share[h].append(float(ah[same_kc_mask].sum()))
                    head_prev1_weight[h].append(float(ah[loc - 1]))

                # Temporal forgetting diagnostics
                cur_gap = float(lag_days_row[loc])
                prev_theta = float(wo["theta"][loc - 1])
                if cur_gap >= 1.0:
                    on_gap_1d_theta_shift.append(theta_t - prev_theta)
                    on_gap_1d_prev1_w.append(float(alpha[loc - 1]))
                if cur_gap >= 7.0:
                    on_gap_7d_theta_shift.append(theta_t - prev_theta)
                    on_gap_7d_prev1_w.append(float(alpha[loc - 1]))

                # Check if a >=1d or >=7d gap occurred 1..15 steps prior (creating pre-gap vs post-gap history)
                win_lo = max(1, loc - 15)
                recent_gaps = lag_days_row[win_lo:loc]
                if np.any(recent_gaps >= 1.0):
                    rel_idx = int(np.where(recent_gaps >= 1.0)[0][-1])
                    gap_pos = win_lo + rel_idx
                    post_gap_1d_pre_share.append(float(alpha[:gap_pos].sum()))
                    for h in range(4):
                        post_gap_1d_head_pre[h].append(float(a_heads[h, :gap_pos].sum()))
                if np.any(recent_gaps >= 7.0):
                    rel_idx = int(np.where(recent_gaps >= 7.0)[0][-1])
                    gap_pos = win_lo + rel_idx
                    post_gap_7d_pre_share.append(float(alpha[:gap_pos].sum()))
                    for h in range(4):
                        post_gap_7d_head_pre[h].append(float(a_heads[h, :gap_pos].sum()))

                # Polarity consistency
                r_bar = float(np.dot(alpha, past_r))
                t5_w = alpha[top5_tau]
                r_t5 = float(np.dot(t5_w, past_r[top5_tau]) / max(float(t5_w.sum()), 1e-12))
                r_bar_alpha_list.append(r_bar)
                r_bar_top5_list.append(r_t5)
                theta_list.append(theta_t)
                tilde_mu_list.append(tmu_t)
                p_hat_list.append(p_t)
                r_true_list.append(target_r)

                if r_t5 >= 0.80:
                    pos_hist_total += 1
                    if p_t < 0.50:
                        pos_hist_pred_neg += 1
                        if theta_t >= 0.0:
                            pos_hist_legit_hard += 1
                        else:
                            pos_hist_true_neg_theta += 1
                elif r_t5 <= 0.20:
                    neg_hist_total += 1
                    if p_t >= 0.50:
                        neg_hist_pred_pos += 1
                        if theta_t < 0.0:
                            neg_hist_legit_easy += 1
                        else:
                            neg_hist_true_pos_theta += 1

                # Eedi post-diagnostic history analysis
                if dataset_key == "eedi" and post_diag_all is not None:
                    pd_hist = post_diag_all[wi, :loc]
                    # Check previous step same-KC error impact on theta_t
                    if int(past_r[loc - 1]) == 0 and same_kc_mask[loc - 1]:
                        if pd_hist[loc - 1, 4] > 0.5:
                            after_dom_misc_theta.append(theta_t)
                        else:
                            after_ord_err_theta.append(theta_t)
                        if pd_hist[loc - 1, 7] > 0.5:
                            after_overconf_theta.append(theta_t)
                        else:
                            after_non_overconf_theta.append(theta_t)

                    # Compare retrieval weight on near-recent errors (step distance 1..5)
                    near_lo = max(0, loc - 5)
                    for tau in range(near_lo, loc):
                        if int(past_r[tau]) == 0 and same_kc_mask[tau]:
                            if pd_hist[tau, 4] > 0.5:
                                dom_misc_w_near.append(float(alpha[tau]))
                            else:
                                ord_err_w_near.append(float(alpha[tau]))
                            if pd_hist[tau, 7] > 0.5:
                                overconf_w_near.append(float(alpha[tau]))
                            else:
                                non_overconf_w_near.append(float(alpha[tau]))

        # Summarize metrics for this engine
        m_summary: Dict[str, Any] = {
            "evaluated_steps": total_eval_steps,
            "retrieval_relevance": {
                "steps_with_same_kc": len(same_kc_shares),
                "mean_same_kc_share": float(np.mean(same_kc_shares)),
                "top1_same_kc_hit_rate": float(np.mean(top1_same_kc)),
                "top3_same_kc_hit_rate": float(np.mean(top3_same_kc)),
                "mean_same_domain_share": float(np.mean(same_dom_shares)),
                "median_same_kc_conc_ratio": float(np.median(conc_ratios)) if conc_ratios else None,
                "mean_same_kc_conc_ratio": float(np.mean(conc_ratios)) if conc_ratios else None,
                "overall_top1_is_prev1_rate": float(np.mean(any_top1_is_prev1)),
                "off_kc_prev1_recency_trap_rate": float(np.mean(off_kc_recency_traps)) if off_kc_recency_traps else None,
                "off_kc_prev1_opportunities": len(off_kc_recency_traps),
                "no_same_kc_steps": len(no_kc_dom_shares),
                "no_same_kc_domain_share": float(np.mean(no_kc_dom_shares)) if no_kc_dom_shares else None,
                "no_same_kc_top1_is_prev1_rate": float(np.mean(no_kc_top1_is_prev1)) if no_kc_top1_is_prev1 else None,
            },
            "head_specialization": [
                {
                    "head": h,
                    "mean_entropy": float(np.mean(head_entropies[h])),
                    "mean_eff_steps": float(np.mean(head_eff_steps[h])),
                    "mean_step_distance": float(np.mean(head_mean_dist[h])),
                    "mean_same_kc_share": float(np.mean(head_same_kc_share[h])) if head_same_kc_share[h] else None,
                    "mean_prev1_weight": float(np.mean(head_prev1_weight[h])),
                }
                for h in range(4)
            ],
            "temporal_forgetting": {
                "on_gap_1d_count": len(on_gap_1d_theta_shift),
                "on_gap_1d_mean_theta_shift": float(np.mean(on_gap_1d_theta_shift)) if on_gap_1d_theta_shift else None,
                "on_gap_1d_mean_prev1_weight": float(np.mean(on_gap_1d_prev1_w)) if on_gap_1d_prev1_w else None,
                "on_gap_7d_count": len(on_gap_7d_theta_shift),
                "on_gap_7d_mean_theta_shift": float(np.mean(on_gap_7d_theta_shift)) if on_gap_7d_theta_shift else None,
                "on_gap_7d_mean_prev1_weight": float(np.mean(on_gap_7d_prev1_w)) if on_gap_7d_prev1_w else None,
                "post_gap_1d_count": len(post_gap_1d_pre_share),
                "post_gap_1d_mean_pre_gap_share": float(np.mean(post_gap_1d_pre_share)) if post_gap_1d_pre_share else None,
                "post_gap_1d_per_head_pre_share": [
                    float(np.mean(post_gap_1d_head_pre[h])) if post_gap_1d_head_pre[h] else None for h in range(4)
                ],
                "post_gap_7d_count": len(post_gap_7d_pre_share),
                "post_gap_7d_mean_pre_gap_share": float(np.mean(post_gap_7d_pre_share)) if post_gap_7d_pre_share else None,
                "post_gap_7d_per_head_pre_share": [
                    float(np.mean(post_gap_7d_head_pre[h])) if post_gap_7d_head_pre[h] else None for h in range(4)
                ],
            },
            "polarity_consistency": {
                "pearson_r_bar_alpha_vs_theta": float(stats.pearsonr(r_bar_alpha_list, theta_list).statistic),
                "spearman_r_bar_alpha_vs_theta": float(stats.spearmanr(r_bar_alpha_list, theta_list).statistic),
                "pearson_r_bar_top5_vs_theta": float(stats.pearsonr(r_bar_top5_list, theta_list).statistic),
                "pos_hist_count": pos_hist_total,
                "pos_hist_pred_neg_rate": float(pos_hist_pred_neg / max(pos_hist_total, 1)),
                "pos_hist_legit_hard_rate": float(pos_hist_legit_hard / max(pos_hist_pred_neg, 1)),
                "pos_hist_true_neg_theta_rate": float(pos_hist_true_neg_theta / max(pos_hist_pred_neg, 1)),
                "neg_hist_count": neg_hist_total,
                "neg_hist_pred_pos_rate": float(neg_hist_pred_pos / max(neg_hist_total, 1)),
                "neg_hist_legit_easy_rate": float(neg_hist_legit_easy / max(neg_hist_pred_pos, 1)),
                "neg_hist_true_pos_theta_rate": float(neg_hist_true_pos_theta / max(neg_hist_pred_pos, 1)),
            },
        }
        if dataset_key == "eedi":
            m_summary["eedi_post_diag_trace"] = {
                "near_same_kc_dom_misc_mean_alpha": float(np.mean(dom_misc_w_near)) if dom_misc_w_near else None,
                "near_same_kc_ord_err_mean_alpha": float(np.mean(ord_err_w_near)) if ord_err_w_near else None,
                "near_same_kc_overconf_mean_alpha": float(np.mean(overconf_w_near)) if overconf_w_near else None,
                "near_same_kc_non_overconf_mean_alpha": float(np.mean(non_overconf_w_near)) if non_overconf_w_near else None,
                "after_same_kc_dom_misc_mean_theta": float(np.mean(after_dom_misc_theta)) if after_dom_misc_theta else None,
                "after_same_kc_ord_err_mean_theta": float(np.mean(after_ord_err_theta)) if after_ord_err_theta else None,
                "after_same_kc_overconf_mean_theta": float(np.mean(after_overconf_theta)) if after_overconf_theta else None,
                "after_same_kc_non_overconf_mean_theta": float(np.mean(after_non_overconf_theta)) if after_non_overconf_theta else None,
                "counts": {
                    "dom_misc_near": len(dom_misc_w_near),
                    "ord_err_near": len(ord_err_w_near),
                    "after_dom_misc": len(after_dom_misc_theta),
                    "after_overconf": len(after_overconf_theta),
                },
            }
        stats_out[m_key] = m_summary

    return stats_out


def mine_case_studies(
    dataset_key: str,
    qstore: Any,
    shared: SharedDatasetContext,
    eng_v3: DatasetInferenceEngine,
    eng_v31: DatasetInferenceEngine,
    item_audit_ds: Dict[str, Any],
    translator: Optional[XES3G5MTranslator] = None,
) -> List[Dict[str, Any]]:
    """
    Mine diverse, content-rich concrete step examples covering both plausible successes
    and failure/artifact cases across Tiers 1-4 and v3 vs v3.1 contrasts.
    """
    p_v3 = eng_v3.preds_by_model[eng_v3.model_key]
    p_v31 = eng_v31.preds_by_model[eng_v31.model_key]
    p_dkt = shared.baseline_preds["dkt"]
    y_all = shared.eval_targets
    q_all = shared.eval_q_ids
    lag_days = shared.lag_days_flat
    mod_masks = qstore.modality_masks
    n_q_train = qstore.n_q_fold0

    props_v3 = eng_v3.item_props
    props_v31 = eng_v31.item_props
    dvis_v3 = props_v3["delta_mu_vis"].numpy()
    dvis_v31 = props_v31["delta_mu_vis"].numpy()
    eps_v31 = props_v31["epsilon_q"].numpy()
    d_stem_31 = props_v31["delta_mu_stem"].numpy()
    d_sol_31 = props_v31["delta_mu_sol"].numpy()

    # Helper to find first evaluated (uid, g_step) matching a flat_i or condition
    flat_to_uid_step: Dict[int, Tuple[int, int]] = {}
    for uid, info in shared.student_step_maps.items():
        for g_step, (_, loc, fi) in info["steps"].items():
            if fi >= 0 and loc >= 5:
                flat_to_uid_step[fi] = (uid, g_step)

    v3_ok = (p_v3 >= 0.5).astype(np.int64) == y_all
    v31_ok = (p_v31 >= 0.5).astype(np.int64) == y_all
    dkt_ok = (p_dkt >= 0.5).astype(np.int64) == y_all

    picked_targets: List[Tuple[str, int, int]] = []
    used_qids = set()

    def _pick_by_qid(tag: str, qid: int, prefer_v31_win: bool = True) -> None:
        occs = shared.q_to_occurrences.get(int(qid), [])
        best = None
        for uid, gs in occs:
            wi, loc, fi = shared.student_step_maps[uid]["steps"][gs]
            if fi < 0 or loc < 8:
                continue
            score = abs(float(p_v31[fi] - p_dkt[fi]))
            if prefer_v31_win and v31_ok[fi] and not dkt_ok[fi]:
                score += 2.0
            if best is None or score > best[0]:
                best = (score, uid, gs)
        if best is not None:
            picked_targets.append((tag, best[1], best[2]))
            used_qids.add(int(qid))

    def _pick_by_mask(tag: str, mask: np.ndarray, score_arr: np.ndarray) -> None:
        idxs = np.where(mask)[0]
        if len(idxs) == 0:
            return
        order = idxs[np.argsort(score_arr[idxs])[::-1]]
        for fi in order:
            if int(fi) not in flat_to_uid_step:
                continue
            qid = int(q_all[fi])
            if qid in used_qids:
                continue
            uid, gs = flat_to_uid_step[int(fi)]
            picked_targets.append((tag, uid, gs))
            used_qids.add(qid)
            return

    # 1. Visual localization: highest ink alignment vs blank whitespace hit
    vis_v31 = item_audit_ds["visual_cross_attention"]["acd_mmkt_v3_1_pairwise_gcn"]["sample_extreme_items"]
    if vis_v31["highest_ink_hit"]:
        _pick_by_qid("visual_high_ink_hit", vis_v31["highest_ink_hit"][0]["qid"])
    if vis_v31["blank_whitespace_hits"]:
        _pick_by_qid("visual_whitespace_sink_failure", vis_v31["blank_whitespace_hits"][0]["qid"], prefer_v31_win=False)

    # 2. Visual Scaffold vs Visual Overload
    _pick_by_mask(
        "visual_scaffold_win",
        (mod_masks[q_all, 0] > 0.5) & (dvis_v31[q_all] < -0.5) & v31_ok & (~dkt_ok) & (y_all == 1),
        np.abs(p_v31 - p_dkt),
    )
    _pick_by_mask(
        "visual_overload_win",
        (mod_masks[q_all, 0] > 0.5) & (dvis_v31[q_all] > 0.5) & v31_ok & (~dkt_ok) & (y_all == 0),
        np.abs(p_v31 - p_dkt),
    )

    # 3. Long-gap >= 7 days where v3.1 beats v3
    _pick_by_mask(
        "long_gap_7d_v31_beats_v3",
        (lag_days >= 7.0) & v31_ok & (~v3_ok),
        np.abs(p_v31 - p_v3),
    )

    # 4. LLTM-R epsilon_q vs content sign conflict in v3.1
    content_31 = d_stem_31[q_all] + d_sol_31[q_all]
    conflict_mask = (np.abs(eps_v31[q_all]) > 0.4) & (np.abs(content_31) > 0.3) & (np.sign(eps_v31[q_all]) != np.sign(content_31))
    _pick_by_mask(
        "lltmr_epsilon_content_conflict",
        conflict_mask & (n_q_train[q_all] >= 30),
        np.abs(eps_v31[q_all]) + np.abs(content_31),
    )

    # 5. Dataset-specific cases
    if dataset_key == "eedi":
        _pick_by_mask(
            "eedi_after_overconfident_misconception",
            shared.is_dom_misc_flat & v31_ok & (~dkt_ok),
            np.abs(p_v31 - p_dkt),
        )
        _pick_by_mask(
            "eedi_rare_item_v3_beats_v31",
            (n_q_train[q_all] <= 10) & v3_ok & (~v31_ok),
            np.abs(p_v3 - p_v31),
        )
    else:
        _pick_by_mask(
            "xes_solution_image_complex",
            (mod_masks[q_all, 2] > 0.5) & v31_ok & (~dkt_ok),
            np.abs(p_v31 - p_dkt),
        )
        _pick_by_mask(
            "xes_rare_item_v31_beats_v3",
            (n_q_train[q_all] <= 10) & v31_ok & (~v3_ok),
            np.abs(p_v31 - p_v3),
        )

    # Extract full side-by-side v3 & v3.1 evidence for each picked target
    exported: List[Dict[str, Any]] = []
    kc_trans = translator.get_all_cached_kc_translations() if translator is not None else None
    for tag, uid, g_step in picked_targets:
        q_id = eng_v3.qstore.resolve_rep_qid(
            int(shared.strided_test["q_seq"][shared.student_step_maps[uid]["steps"][g_step][0], shared.student_step_maps[uid]["steps"][g_step][1]].item())
        ) if dataset_key == "eedi" else int(shared.strided_test["q_seq"][shared.student_step_maps[uid]["steps"][g_step][0], shared.student_step_maps[uid]["steps"][g_step][1]].item())
        q_tr = translator.get_cached_question_translation(q_id) if translator is not None else None
        ev3 = eng_v3.get_step_evidence(uid, g_step, kc_translations=kc_trans, q_trans=q_tr, translator=translator)
        ev31 = eng_v31.get_step_evidence(uid, g_step, kc_translations=kc_trans, q_trans=q_tr, translator=translator)

        # Compact large token lists to readable slices while retaining full question/solution/top-k
        def _compact_ev(ev: Dict[str, Any]) -> Dict[str, Any]:
            t3 = dict(ev["tier3_multimodal"])
            t3.pop("tokens_q", None)
            t3.pop("tokens_s", None)
            t3.pop("token_to_patch", None)
            t4 = dict(ev["tier4_history"])
            t4.pop("all_history", None)
            return {
                "tier1_psychometrics": ev["tier1_psychometrics"],
                "tier2_difficulty": ev["tier2_difficulty"],
                "tier3_summary": t3,
                "tier4_summary": t4,
            }

        exported.append({
            "case_tag": tag,
            "uid": int(uid),
            "step": int(g_step),
            "question": ev31["question"],
            "v3": _compact_ev(ev3),
            "v3_1": _compact_ev(ev31),
        })

    return exported


def main() -> None:
    item_audit_path = OUTPUT_DIR / "item_level_audit.json"
    with open(item_audit_path, "r", encoding="utf-8") as f:
        item_audit = json.load(f)

    traj_results: Dict[str, Any] = {}
    cases_out: Dict[str, Any] = {}

    for dataset_key, cohort_size in [("eedi", 250), ("xes3g5m", 200)]:
        print(f"=== Auditing Trajectory Evidence on {dataset_key.upper()} (cohort={cohort_size}) ===", flush=True)
        qstore = EediQuestionStore() if dataset_key == "eedi" else XES3G5MQuestionStore()
        shared = SharedDatasetContext(dataset_key, qstore)
        eng_v3 = DatasetInferenceEngine(dataset_key, qstore, model_key="acd_mmkt_v3", shared_ctx=shared)
        eng_v31 = DatasetInferenceEngine(dataset_key, qstore, model_key="acd_mmkt_v3_1_pairwise_gcn", shared_ctx=shared)

        cohort_uids = _select_stratified_students(eng_v3, eng_v31, target_n=cohort_size)
        print(f"  Running v3 & v3.1 across {len(cohort_uids)} stratified students...", flush=True)
        traj_results[dataset_key] = analyze_cohort_trajectories(
            dataset_key, qstore, shared, eng_v3, eng_v31, cohort_uids
        )

        translator = XES3G5MTranslator() if dataset_key == "xes3g5m" else None
        print(f"  Mining concrete case studies for {dataset_key}...", flush=True)
        cases_out[dataset_key] = mine_case_studies(
            dataset_key, qstore, shared, eng_v3, eng_v31, item_audit[dataset_key], translator=translator
        )

    with open(OUTPUT_DIR / "trajectory_level_audit.json", "w", encoding="utf-8") as f:
        json.dump(traj_results, f, indent=2, ensure_ascii=False)
    with open(OUTPUT_DIR / "case_studies.json", "w", encoding="utf-8") as f:
        json.dump(cases_out, f, indent=2, ensure_ascii=False)
    print(f"Saved trajectory audit & case studies to {OUTPUT_DIR}", flush=True)


if __name__ == "__main__":
    main()
