"""Independent CPU statistical rebuild for TMLR_FOLLOWUP_V1.

Recomputes every per-query metric from saved predictions.json across all 7 datasets,
2 encoder families (E5, BGE), 3 objectives (L_0, L_+, L_rand), 2 policies (R_ID, B_ID),
and 5 paired seeds (42-46), plus reference baselines on the 2 prospective unseen MCP datasets.

Computes 5,000-replicate NumPy PCG64 dependency-group bootstrap 95% CIs, 5-seed
Student-t 95% CIs, seed sign counts, and leave-one-seed-out sensitivity.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import pathlib
import statistics

from tmlr_eval_io import (
    ALL_DATASETS,
    FAMILIES,
    OBJECTIVES,
    POLICIES,
    PROSPECTIVE_DATASETS,
    SEEDS,
    cell_key,
    dump,
    now,
    read,
    require,
    safe_output,
    sha,
    validate_plan,
)

L0 = 'explicit_1p4'
LP = 'explicit_1p4_plus_inbatch_positives'
LR = 'explicit_1p4_plus_random_matched'
T_CRIT_DF4_95 = 2.7764451051977987  # two-sided 95% Student-t critical value, df=4 (n=5 seeds)
BOOTSTRAP_REPS = 5000
BOOTSTRAP_SEEDS = {
    'toucan_mcp_pooled': 2026112601,
    'livemcpbench_pooled': 2026112602,
    'legacy_observed_test': 2026111403,
    'bfcl_live_multiple': 2026111402,
    'bfcl_multiple': 2026112603,
    'bfcl_parallel_multiple': 2026112604,
    'toolhop': 2026112605,
}
DATASET_METRICS = {
    'toucan_mcp_pooled': ('recall@5', 'recall@10', 'mrr'),
    'livemcpbench_pooled': ('recall@5', 'recall@10', 'mrr'),
    'legacy_observed_test': ('recall@5', 'recall@10', 'mrr'),
    'bfcl_live_multiple': ('mrr', 'hit@1'),
    'bfcl_multiple': ('mrr',),
    'bfcl_parallel_multiple': ('mrr',),
    'toolhop': ('recall@5', 'mrr'),
}
CONTRASTS = {
    'B_minus_R__L0': {(L0, 'B_ID'): 1, (L0, 'R_ID'): -1},
    'B_minus_R__Lplus': {(LP, 'B_ID'): 1, (LP, 'R_ID'): -1},
    'B_minus_R__Lrand': {(LR, 'B_ID'): 1, (LR, 'R_ID'): -1},
    'B__Lplus_minus_L0': {(LP, 'B_ID'): 1, (L0, 'B_ID'): -1},
    'B__Lrand_minus_L0': {(LR, 'B_ID'): 1, (L0, 'B_ID'): -1},
    'B__Lplus_minus_Lrand': {(LP, 'B_ID'): 1, (LR, 'B_ID'): -1},
    'R__Lplus_minus_L0': {(LP, 'R_ID'): 1, (L0, 'R_ID'): -1},
    'R__Lrand_minus_L0': {(LR, 'R_ID'): 1, (L0, 'R_ID'): -1},
    'R__Lplus_minus_Lrand': {(LP, 'R_ID'): 1, (LR, 'R_ID'): -1},
    'interaction__Lplus_vs_L0': {(LP, 'B_ID'): 1, (LP, 'R_ID'): -1, (L0, 'B_ID'): -1, (L0, 'R_ID'): 1},
    'interaction__Lrand_vs_L0': {(LR, 'B_ID'): 1, (LR, 'R_ID'): -1, (L0, 'B_ID'): -1, (L0, 'R_ID'): 1},
    'interaction__Lplus_vs_Lrand': {(LP, 'B_ID'): 1, (LP, 'R_ID'): -1, (LR, 'B_ID'): -1, (LR, 'R_ID'): 1},
}


def metrics_from_ranks(ranks, n):
    require(ranks and len(set(ranks)) == len(ranks), 'Invalid positive ranks')
    ranks = sorted(ranks)
    p = len(ranks)
    out = {}
    for k in (1, 3, 5, 10, 20, 50):
        found = sum(r <= k for r in ranks)
        out[f'recall@{k}'] = found / p
        out[f'hit@{k}'] = float(found > 0)
    out['mrr@10'] = 1.0 / ranks[0] if ranks[0] <= 10 else 0.0
    out['mrr'] = 1.0 / ranks[0]
    out['average_precision'] = sum(i / r for i, r in enumerate(ranks, 1)) / p
    return out


def finite(v):
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)


def verify_and_extract_predictions(pred_rows, queries, cids, task_type):
    qmap = {q['id']: q for q in queries}
    require(len(pred_rows) == len(queries) and {r['id'] for r in pred_rows} == set(qmap), 'Query prediction coverage mismatch')
    rebuilt = {}
    for row in pred_rows:
        q = qmap[row['id']]
        cand_n = len(q['candidate_ids']) if task_type == 'menu' else len(cids)
        require(row['candidate_count'] == cand_n, 'Candidate count mismatch')
        require(set(row['positives']) == set(q['positives']), 'Gold positives mismatch')
        pr = row['positive_ranks']
        require(len(pr) == len(q['positives']) and {r['id'] for r in pr} == set(q['positives']), 'Positive ranks ID mismatch')
        m = metrics_from_ranks([int(r['rank']) for r in pr], cand_n)
        for k in ('recall@1', 'recall@5', 'recall@10', 'mrr', 'hit@1'):
            require(finite(row[k]) and abs(row[k] - m[k]) <= 1e-12, f'Recomputed metric disagrees for {q["id"]}/{k}')
        rebuilt[q['id']] = m
    return rebuilt


def group_bootstrap(values, group_ids, seed, replicates=BOOTSTRAP_REPS):
    import numpy as np
    buckets = {}
    for g, v in zip(group_ids, values):
        buckets.setdefault(g, []).append(v)
    sums = np.asarray([math.fsum(v) for v in buckets.values()], dtype=np.float64)
    sizes = np.asarray([len(v) for v in buckets.values()], dtype=np.int64)
    rng = np.random.Generator(np.random.PCG64(seed))
    estimates = []
    for off in range(0, replicates, 250):
        cnt = min(250, replicates - off)
        ix = rng.integers(0, len(sums), size=(cnt, len(sums)), dtype=np.int64)
        n = sizes[ix].sum(axis=1, dtype=np.int64)
        estimates.extend((sums[ix].sum(axis=1, dtype=np.float64) / n).tolist())
    lo, hi = np.quantile(np.asarray(estimates), [0.025, 0.975], method='linear').tolist()
    return float(lo), float(hi), len(sums)


def csvwrite(path, rows):
    p = pathlib.Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        return
    with p.open('w', encoding='utf-8-sig', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def analyze(plan_path, eval_batch_path, output_path):
    root, plan, data = validate_plan(plan_path)
    batch = pathlib.Path(eval_batch_path).resolve(strict=True)
    out = safe_output(root, output_path)
    require(not out.exists() or not any(out.iterdir()), 'Analysis output directory must be new/empty')

    lock = read(batch / 'evaluation_lock.json')
    reg = read(batch / 'evaluation_registry.json')
    require(reg['lock_sha256'] == sha(batch / 'evaluation_lock.json'), 'Evaluation registry lock mismatch')
    require(lock['plan_sha256'] == sha(plan_path), 'Evaluation lock plan mismatch')
    require(all(j['status'] == 'completed' for j in reg['evaluations']), 'Not all evaluations completed')

    out.mkdir(parents=True, exist_ok=True)
    cell_rows = []
    contrast_rows = []
    per_seed_rows = []
    baseline_rows = []

    for d in data:
        dname = d['dataset']
        qids = [q['id'] for q in d['_queries']]
        groups = [d['_groups'][qid] for qid in qids]
        cids = frozenset(c['id'] for c in d['_corpus'])
        metrics = DATASET_METRICS[dname]

        # Extract all scientific model predictions for this dataset
        sci_matrix = {}  # (family, objective, policy, seed) -> {qid: metrics}
        for job in reg['evaluations']:
            if job['dataset'] != dname:
                continue
            att = (batch / job['output_relative_path']).resolve(strict=True)
            pred = read(att / 'predictions.json')
            rebuilt = verify_and_extract_predictions(pred, d['_queries'], cids, d['task_type'])
            if job['kind'] == 'scientific':
                sci_matrix[(job['family'], job['objective'], job['policy'], job['seed'])] = rebuilt
            else:
                row = {'dataset': dname, 'run_id': job['run_id'], 'family': job['family'], 'n_queries': len(qids)}
                for mname in metrics:
                    row[mname] = math.fsum(rebuilt[q][mname] for q in qids) / len(qids)
                baseline_rows.append(row)

        # Verify all 60 scientific models present
        expected_keys = {(f, o, p, s) for f in FAMILIES for o in OBJECTIVES for p in POLICIES for s in SEEDS}
        require(set(sci_matrix.keys()) == expected_keys, f'Missing scientific cells for {dname}')

        # Cell summaries (12 methods per dataset)
        for fam in FAMILIES:
            for obj in OBJECTIVES:
                for pol in POLICIES:
                    for mname in metrics:
                        seed_means = [
                            math.fsum(sci_matrix[(fam, obj, pol, s)][q][mname] for q in qids) / len(qids)
                            for s in SEEDS
                        ]
                        cell_rows.append({
                            'dataset': dname,
                            'role': d['role'],
                            'family': fam,
                            'objective': obj,
                            'policy': pol,
                            'metric': mname,
                            'mean': statistics.fmean(seed_means),
                            'seed_sd': statistics.stdev(seed_means),
                            'min_seed': min(seed_means),
                            'max_seed': max(seed_means),
                            **{f'seed_{s}': val for s, val in zip(SEEDS, seed_means)},
                        })

            # Paired contrasts & interactions per family
            for cname, coeffs in CONTRASTS.items():
                for mname in metrics:
                    per_seed_qvals = {}
                    per_seed_means = []
                    for s in SEEDS:
                        qvals = []
                        for q in qids:
                            val = math.fsum(c * sci_matrix[(fam, obj, pol, s)][q][mname] for (obj, pol), c in coeffs.items())
                            qvals.append(val)
                        per_seed_qvals[s] = qvals
                        sm = math.fsum(qvals) / len(qids)
                        per_seed_means.append(sm)
                        per_seed_rows.append({
                            'dataset': dname,
                            'family': fam,
                            'contrast': cname,
                            'metric': mname,
                            'seed': s,
                            'effect': sm,
                        })
                    pooled_qvals = [math.fsum(per_seed_qvals[s][i] for s in SEEDS) / len(SEEDS) for i in range(len(qids))]
                    mean_eff = statistics.fmean(per_seed_means)
                    sd_eff = statistics.stdev(per_seed_means)
                    t_half = T_CRIT_DF4_95 * sd_eff / math.sqrt(len(SEEDS))
                    loso = [statistics.fmean([v for j, v in enumerate(per_seed_means) if j != idx]) for idx in range(len(SEEDS))]
                    bseed = BOOTSTRAP_SEEDS[dname]
                    g_lo, g_hi, n_grp = group_bootstrap(pooled_qvals, groups, seed=bseed)
                    pos_c = sum(v > 0 for v in per_seed_means)
                    neg_c = sum(v < 0 for v in per_seed_means)
                    zero_c = sum(v == 0 for v in per_seed_means)
                    contrast_rows.append({
                        'dataset': dname,
                        'role': d['role'],
                        'family': fam,
                        'contrast': cname,
                        'metric': mname,
                        'mean': mean_eff,
                        'seed_sd': sd_eff,
                        'group_ci_low': g_lo,
                        'group_ci_high': g_hi,
                        'n_groups': n_grp,
                        'seed_t_ci_low': mean_eff - t_half,
                        'seed_t_ci_high': mean_eff + t_half,
                        'loso_min': min(loso),
                        'loso_max': max(loso),
                        'seeds_pos': pos_c,
                        'seeds_neg': neg_c,
                        'seeds_zero': zero_c,
                        **{f'seed_{s}': val for s, val in zip(SEEDS, per_seed_means)},
                    })

    csvwrite(out / 'cells_all_datasets.csv', cell_rows)
    csvwrite(out / 'contrasts_all_datasets.csv', contrast_rows)
    csvwrite(out / 'per_seed_contrasts.csv', per_seed_rows)
    csvwrite(out / 'reference_baselines_mcp.csv', baseline_rows)

    # Compact headline summary for quick human/session review
    headlines = [
        r for r in contrast_rows
        if r['contrast'] in ('B_minus_R__L0', 'B_minus_R__Lplus', 'B_minus_R__Lrand',
                             'B__Lplus_minus_L0', 'B__Lrand_minus_L0', 'B__Lplus_minus_Lrand',
                             'interaction__Lplus_vs_L0', 'interaction__Lrand_vs_L0', 'interaction__Lplus_vs_Lrand')
        and ((r['dataset'] in ('toucan_mcp_pooled', 'livemcpbench_pooled', 'legacy_observed_test') and r['metric'] == 'recall@5')
             or (r['dataset'] == 'bfcl_live_multiple' and r['metric'] == 'mrr'))
    ]
    summary = {
        'status': 'COMPLETE_REBUILT',
        'completed_at': now(),
        'scientific_models': 60,
        'datasets': len(data),
        'prospective_datasets': list(PROSPECTIVE_DATASETS),
        'bootstrap_reps': BOOTSTRAP_REPS,
        'reference_baselines_mcp': baseline_rows,
        'headlines': headlines,
    }
    dump(out / 'summary.json', summary)
    dump(out / 'analysis_complete.json', {
        'completed_at': now(),
        'status': 'COMPLETE_REBUILT',
        'files': {
            fn: sha(out / fn)
            for fn in ('cells_all_datasets.csv', 'contrasts_all_datasets.csv', 'per_seed_contrasts.csv', 'reference_baselines_mcp.csv', 'summary.json')
            if (out / fn).is_file()
        },
    })
    print('TMLR_ANALYSIS_COMPLETE', str(out), flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--plan', required=True, type=pathlib.Path)
    p.add_argument('--evaluation-root', required=True, type=pathlib.Path)
    p.add_argument('--output', required=True, type=pathlib.Path)
    a = p.parse_args()
    analyze(a.plan, a.evaluation_root, a.output)


if __name__ == '__main__':
    main()
