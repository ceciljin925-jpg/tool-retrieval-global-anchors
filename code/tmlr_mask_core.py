"""Deterministic, dependency-free masking for TMLR_FOLLOWUP_V1.

Supports both:
  1. explicit_1p4_plus_inbatch_positives (L_+): other rows' scheduled positives in same microbatch.
  2. explicit_1p4_plus_random_matched (L_rand): microbatch-shared uniform random catalog pool
     matching L_+'s exact per-anchor eligible_count row-for-row under the identical 6-rule mask.

No labels are inferred. Original five candidates are never modified.
"""
from __future__ import annotations

from collections import Counter
import hashlib
import random

INBATCH_RULE_VERSION = 'tmlr_other_positive_mask_v1'
RANDOM_MATCHED_RULE_VERSION = 'tmlr_random_matched_mask_v1'
REASONS = (
    'known_positive_id',
    'forbidden_id',
    'known_positive_input_alias',
    'forbidden_input_alias',
    'anchor_five_input',
    'duplicate_extra_input',
)


def rule_spec(objective: str, family: str) -> dict:
    base = {
        'family': family,
        'exclusive_reason_precedence': list(REASONS),
        'alias': f'exact frozen {family.upper()} prefixed 384-token-capped token-ID signature',
        'duplicate_rule': 'reserve all anchor-five signatures, then retain first eligible extra signatures',
        'cross_accumulation': False,
        'all_gather': False,
        'original_candidates_unchanged': True,
    }
    if objective == 'explicit_1p4_plus_random_matched':
        return {
            **base,
            'version': RANDOM_MATCHED_RULE_VERSION,
            'source': 'microbatch-shared uniform random pool from 41,727 eligible train_tool_ids; exact row-by-row count matched to L_+ eligible_count',
            'initial_pool_size': 10,
            'anchor_scan_order': 'cyclic rotation starting at anchor_row % len(pool)',
            'gradients': 'encoded inside bf16 autocast with gradients intact (no detach)',
        }
    return {
        **base,
        'version': INBATCH_RULE_VERSION,
        'source': 'scheduled positive of each other row in the same actual microbatch',
        'ordering': 'ascending other-row position, excluding self',
    }


def _classify_candidate(tid, sig, known, excluded, positive_sigs, forbidden_sigs, own_sigs, extra_sigs):
    if tid in known:
        return 'known_positive_id'
    if tid in excluded:
        return 'forbidden_id'
    if sig in positive_sigs:
        return 'known_positive_input_alias'
    if sig in forbidden_sigs:
        return 'forbidden_input_alias'
    if sig in own_sigs:
        return 'anchor_five_input'
    if sig in extra_sigs:
        return 'duplicate_extra_input'
    return 'eligible'


def plan_inbatch_microbatch(batch, negatives, known_positives, forbidden, signatures):
    """Exact B x (B-1) in-batch positive eligibility plan (byte-faithful to BRIDGE_2X2_V1)."""
    anchors = []
    for i, row in enumerate(batch):
        qid = row['query_id']
        known = set(known_positives[qid])
        excluded = set(forbidden[qid])
        own = [row['positive']] + list(negatives[qid])
        if len(own) != 5 or row['positive'] not in known:
            raise ValueError('Invalid five-candidate/scheduled-positive mapping')
        positive_sigs = {signatures[x] for x in known}
        forbidden_sigs = {signatures[x] for x in excluded}
        own_sigs = {signatures[x] for x in own}
        extra_sigs = set()
        sources, accepted, decisions = [], [], []
        counts = Counter({reason: 0 for reason in REASONS})
        for j, other in enumerate(batch):
            if i == j:
                continue
            tid = other['positive']
            sig = signatures[tid]
            reason = _classify_candidate(tid, sig, known, excluded, positive_sigs, forbidden_sigs, own_sigs, extra_sigs)
            if reason == 'eligible':
                extra_sigs.add(sig)
            else:
                counts[reason] += 1
            sources.append(j)
            accepted.append(reason == 'eligible')
            decisions.append(reason)
        n = sum(accepted)
        assert n + sum(counts.values()) == len(batch) - 1
        anchors.append({
            'query_id': qid,
            'anchor_row': i,
            'source_rows': sources,
            'eligible': accepted,
            'decisions': decisions,
            'eligible_count': n,
            'removed_by_reason': dict(counts),
        })
    return {
        'microbatch_size': len(batch),
        'potential_extras': len(batch) * (len(batch) - 1),
        'eligible_extras': sum(x['eligible_count'] for x in anchors),
        'anchors': anchors,
    }


def seed_for_random_matched(family: str, policy: str, seed: int) -> int:
    digest = hashlib.sha256(f'tmlr_rand_matched_v1|{family}|{policy}|{seed}'.encode('utf-8')).hexdigest()
    return int(digest[:16], 16)


def plan_random_matched_microbatch(batch, negatives, known_positives, forbidden, signatures,
                                   inbatch_plan, sorted_train_tool_ids, rng: random.Random,
                                   initial_pool_size: int = 10):
    """Draw a microbatch-shared random catalog pool matching L_+ eligible_count on every anchor row."""
    max_width = len(batch) - 1
    if max_width <= 0:
        raise ValueError('Microbatch size must be >= 2')
    if len(sorted_train_tool_ids) < initial_pool_size:
        raise ValueError('Catalog too small for random-matched pool')

    pool = rng.sample(sorted_train_tool_ids, initial_pool_size)
    pool_set = set(pool)

    def try_assign(current_pool):
        anchors = []
        for i, row in enumerate(batch):
            qid = row['query_id']
            target_k = inbatch_plan['anchors'][i]['eligible_count']
            known = set(known_positives[qid])
            excluded = set(forbidden[qid])
            own = [row['positive']] + list(negatives[qid])
            positive_sigs = {signatures[x] for x in known}
            forbidden_sigs = {signatures[x] for x in excluded}
            own_sigs = {signatures[x] for x in own}
            extra_sigs = set()
            selected_indices = []
            selected_ids = []
            counts = Counter({reason: 0 for reason in REASONS})
            start = i % len(current_pool)
            for offset in range(len(current_pool)):
                if len(selected_indices) == target_k:
                    break
                pidx = (start + offset) % len(current_pool)
                tid = current_pool[pidx]
                sig = signatures[tid]
                reason = _classify_candidate(tid, sig, known, excluded, positive_sigs, forbidden_sigs, own_sigs, extra_sigs)
                if reason == 'eligible':
                    extra_sigs.add(sig)
                    selected_indices.append(pidx)
                    selected_ids.append(tid)
                else:
                    counts[reason] += 1
            if len(selected_indices) != target_k:
                return None
            padded_indices = selected_indices + [0] * (max_width - target_k)
            eligible_mask = [True] * target_k + [False] * (max_width - target_k)
            anchors.append({
                'query_id': qid,
                'anchor_row': i,
                'target_eligible_count': target_k,
                'eligible_count': len(selected_indices),
                'pool_indices': padded_indices,
                'eligible': eligible_mask,
                'selected_tool_ids': selected_ids,
                'removed_by_reason': dict(counts),
            })
        return anchors

    anchors = try_assign(pool)
    while anchors is None:
        # Deterministically expand pool by 4 distinct draws until every anchor achieves exact target_k.
        added = 0
        while added < 4:
            cand = sorted_train_tool_ids[rng.randrange(len(sorted_train_tool_ids))]
            if cand not in pool_set:
                pool.append(cand)
                pool_set.add(cand)
                added += 1
        if len(pool) > 64:
            raise RuntimeError('Failed to satisfy exact random-matched count within 64-tool pool')
        anchors = try_assign(pool)

    return {
        'microbatch_size': len(batch),
        'pool_size': len(pool),
        'pool_tool_ids': pool,
        'potential_extras': len(batch) * max_width,
        'target_extras': inbatch_plan['eligible_extras'],
        'eligible_extras': sum(a['eligible_count'] for a in anchors),
        'anchors': anchors,
    }


def build_full_plans(schedule, negatives, known_positives, forbidden, signatures,
                     objective: str, family: str, policy: str, seed: int,
                     sorted_train_tool_ids=None, microbatch: int = 8):
    """Build deterministic 2,500-microbatch plan for any of the three TMLR objectives."""
    rng = random.Random(seed_for_random_matched(family, policy, seed)) if objective == 'explicit_1p4_plus_random_matched' else None
    plans = []
    for offset in range(0, len(schedule), microbatch):
        mb = schedule[offset:offset + microbatch]
        ib = plan_inbatch_microbatch(mb, negatives, known_positives, forbidden, signatures)
        if objective == 'explicit_1p4_plus_random_matched':
            if sorted_train_tool_ids is None:
                raise ValueError('sorted_train_tool_ids required for random-matched objective')
            p = plan_random_matched_microbatch(mb, negatives, known_positives, forbidden, signatures,
                                               ib, sorted_train_tool_ids, rng)
        else:
            p = ib
        plans.append({
            'step': offset // (microbatch * 4) + 1,
            'microbatch_in_update': (offset % (microbatch * 4)) // microbatch,
            'plan': p,
        })
    return plans


def summarize(plans, objective: str):
    """Aggregate executed microbatch plans with exact count-parity verification."""
    enabled = objective in ('explicit_1p4_plus_inbatch_positives', 'explicit_1p4_plus_random_matched')
    per_query = {}
    pool_sizes = []
    exact_match_rows = 0
    mismatch_rows = 0
    for item in plans:
        p = item['plan'] if 'plan' in item else item
        if 'pool_size' in p:
            pool_sizes.append(p['pool_size'])
        for a in p['anchors']:
            if 'target_eligible_count' in a:
                if a['eligible_count'] == a['target_eligible_count']:
                    exact_match_rows += 1
                else:
                    mismatch_rows += 1
            rec = per_query.setdefault(a['query_id'], {
                'query_id': a['query_id'],
                'exposures': 0,
                'potential_extras': 0,
                'eligible_extras': 0,
                'actual_added_extras': 0,
                'eligible_count_histogram': {str(k): 0 for k in range(8)},
                'removed_by_reason': {r: 0 for r in REASONS},
            })
            rec['exposures'] += 1
            rec['potential_extras'] += p['microbatch_size'] - 1
            rec['eligible_extras'] += a['eligible_count']
            rec['actual_added_extras'] += a['eligible_count'] if enabled else 0
            rec['eligible_count_histogram'][str(a['eligible_count'])] += 1
            for r in REASONS:
                rec['removed_by_reason'][r] += a['removed_by_reason'][r]
    total = {
        k: sum(r[k] for r in per_query.values())
        for k in ('exposures', 'potential_extras', 'eligible_extras', 'actual_added_extras')
    }
    total.update({
        'microbatches': len(plans),
        'queries': len(per_query),
        'objective': objective,
        'enabled': enabled,
        'eligible_count_histogram': {
            str(k): sum(r['eligible_count_histogram'][str(k)] for r in per_query.values()) for k in range(8)
        },
        'removed_by_reason': {
            r: sum(row['removed_by_reason'][r] for row in per_query.values()) for r in REASONS
        },
    })
    if pool_sizes:
        total.update({
            'pool_size_min': min(pool_sizes),
            'pool_size_max': max(pool_sizes),
            'pool_size_mean': sum(pool_sizes) / len(pool_sizes),
            'exact_count_match_rows': exact_match_rows,
            'exact_count_mismatch_rows': mismatch_rows,
        })
    return total, [per_query[k] for k in sorted(per_query)]
