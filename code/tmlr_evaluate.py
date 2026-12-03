"""Locked FP32 CUDA evaluation runner for TMLR_FOLLOWUP_V1.

Evaluates:
  - All 60 locked scientific models (2 families x 3 objectives x 2 policies x 5 seeds)
    across all 7 frozen datasets (2 prospective unseen MCP + 5 historical = 420 evaluations).
    Verified Nov 14 E5 evaluations on the 5 historical datasets are reused verbatim when
    available (reducing GPU work from 420 to 320 evaluations).
  - Reference baselines (BM25, pretrained E5, pretrained BGE, and optional pretrained Qwen3-0.6B)
    on the 2 NEW prospective unseen MCP datasets (toucan_mcp_pooled, livemcpbench_pooled).
"""
from __future__ import annotations

import argparse
import importlib
import json
import pathlib
import shutil
import sys
import traceback

from tmlr_eval_io import (
    PROSPECTIVE_DATASETS,
    directory_manifest,
    dump,
    now,
    read,
    require,
    safe_output,
    sha,
    sha_json,
    validate_models,
    validate_plan,
)

CODE = pathlib.Path(__file__).resolve().parent


def sources():
    names = [
        'tmlr_evaluate.py',
        'tmlr_eval_io.py',
        'tmlr_analyze.py',
        'vendor/evaluate_retrieval.py',
        'vendor/encoders.py',
    ]
    return {n: sha(CODE / n) for n in names}


def _public_ds(d):
    return {k: v for k, v in d.items() if not k.startswith('_')}


def prepare_lock(plan_path, models_path, baselines_path, out, device='cuda'):
    root, plan, data = validate_plan(plan_path)
    models = validate_models(root, plan, models_path)
    baselines = read(baselines_path)['baselines'] if baselines_path and pathlib.Path(baselines_path).is_file() else []

    evaluations = []
    for d in data:
        for m in models:
            evaluations.append({
                'evaluation_id': f"{d['dataset']}__{m['run_id']}",
                'kind': 'scientific',
                'dataset': d['dataset'],
                'run_id': m['run_id'],
                'family': m['family'],
                'objective': m['objective'],
                'policy': m['policy'],
                'seed': m['seed'],
                'checkpoint_manifest_sha256': m['checkpoint_manifest_sha256'],
                'queries_sha256': d['queries_sha256'],
                'corpus_sha256': d['corpus_sha256'],
                'group_map_sha256': d['group_map_sha256'],
            })

    # Reference baselines on the 2 prospective unseen MCP benchmarks
    ds_map = {d['dataset']: d for d in data}
    for dname in PROSPECTIVE_DATASETS:
        d = ds_map[dname]
        for b in baselines:
            evaluations.append({
                'evaluation_id': f"{dname}__{b['run_id']}",
                'kind': 'reference_baseline',
                'dataset': dname,
                'run_id': b['run_id'],
                'family': b['family'],
                'objective': 'reference',
                'policy': 'PRETRAINED' if b['family'] != 'bm25' else 'BM25',
                'seed': None,
                'checkpoint_manifest_sha256': b['checkpoint_manifest_sha256'],
                'queries_sha256': d['queries_sha256'],
                'corpus_sha256': d['corpus_sha256'],
                'group_map_sha256': d['group_map_sha256'],
            })

    lock = {
        'schema': 'tmlr_evaluation_lock_v1',
        'created_at': now(),
        'plan_sha256': sha(plan_path),
        'models_registry_sha256': sha(models_path),
        'code': sources(),
        'datasets': [_public_ds(d) for d in data],
        'models': [{k: v for k, v in m.items() if k != 'checkpoint_manifest'} for m in models],
        'baselines': baselines,
        'evaluations': evaluations,
        'evaluation_recipe': {
            'device': device,
            'batch_size_small': 64,
            'batch_size_qwen': 4,
            'query_block_size': 32,
            'save_embeddings': False,
            'precision': 'float32;TF32 disabled',
        },
    }
    lockpath = out / 'evaluation_lock.json'
    if lockpath.exists():
        old = read(lockpath)
        for k in ('plan_sha256', 'models_registry_sha256', 'code', 'evaluation_recipe', 'evaluations', 'datasets'):
            require(old[k] == lock[k], 'Frozen evaluation lock changed: ' + k)
        lock = old
    else:
        require(not out.exists() or not any(out.iterdir()), 'Output exists without valid lock')
        out.mkdir(parents=True, exist_ok=True)
        dump(lockpath, lock)
        dump(out / 'evaluation_lock.sha256.json', {'sha256': sha(lockpath), 'created_at': now()})
    require(read(out / 'evaluation_lock.sha256.json')['sha256'] == sha(lockpath), 'Lock checksum mismatch')
    return root, plan, data, models, baselines, lock


def run(plan_path, models_path, baselines_path, output, *, reused_evals_path=None, device='cuda', retry_incomplete=False):
    root = pathlib.Path(plan_path).resolve(strict=True).parent
    out = safe_output(root, output)
    root, plan, data, models, baselines, lock = prepare_lock(plan_path, models_path, baselines_path, out, device)
    lockpath = out / 'evaluation_lock.json'
    regpath = out / 'evaluation_registry.json'
    if regpath.exists():
        reg = read(regpath)
        require(reg['lock_sha256'] == sha(lockpath), 'Registry lock mismatch')
    else:
        reg = {
            'schema': 'tmlr_evaluation_registry_v1',
            'lock_sha256': sha(lockpath),
            'evaluations': [{**e, 'status': 'pending', 'attempts': []} for e in lock['evaluations']],
        }
        dump(regpath, reg)

    reused_lookup = {}
    if reused_evals_path and pathlib.Path(reused_evals_path).is_file():
        rdata = read(reused_evals_path)
        for item in rdata.get('reused_evals', []):
            reused_lookup[(item['dataset'], item['family'], item['objective'], item['policy'], item['seed'])] = item

    vdir = str(CODE / 'vendor')
    if vdir not in sys.path:
        sys.path.insert(0, vdir)
    vendor = importlib.import_module('evaluate_retrieval')

    # Monkeypatch vendor ensure_output cleanly to allow writing under our safe_output root
    orig_ensure = vendor.ensure_output
    vendor.ensure_output = lambda p: safe_output(root, p)

    dm = {d['dataset']: d for d in data}
    mm = {m['run_id']: m for m in models}
    bm = {b['run_id']: b for b in baselines}

    try:
        for job in reg['evaluations']:
            if job['status'] == 'completed':
                last = out / job['attempts'][-1]['relative_path']
                require(read(last / 'status.json')['status'] == 'completed', 'Completed eval status changed')
                for name, digest in job['evidence_hashes'].items():
                    require(sha(last / name) == digest, 'Completed eval evidence changed: ' + name)
                continue

            # Check verified reuse for Nov 14 E5 historical evaluations
            rkey = (job['dataset'], job['family'], job['objective'], job['policy'], job['seed'])
            if job['kind'] == 'scientific' and rkey in reused_lookup and job['status'] == 'pending':
                rinfo = reused_lookup[rkey]
                src_dir = pathlib.Path(rinfo['attempt_path']).resolve(strict=True)
                require(sha(src_dir / 'predictions.json') == rinfo['predictions_sha256'], 'Reused prediction SHA changed')
                require(sha(src_dir / 'metrics.json') == rinfo['metrics_sha256'], 'Reused metrics SHA changed')
                attempt = out / 'evaluations' / job['dataset'] / job['run_id'] / 'reused_nov14'
                attempt.mkdir(parents=True, exist_ok=False)
                copied_hashes = {}
                for fname in ('predictions.json', 'metrics.json', 'config.json', 'status.json', 'environment.json', 'tokenization.json'):
                    if (src_dir / fname).is_file():
                        shutil.copy2(src_dir / fname, attempt / fname)
                        copied_hashes[fname] = sha(attempt / fname)
                dump(attempt / 'reuse_provenance.json', {
                    'origin': 'verified_nov14_bridge_evaluation',
                    'source_attempt': str(src_dir),
                    'prior_evaluation_id': rinfo['prior_evaluation_id'],
                    'copied_at': now(),
                })
                rel_p = str(attempt.relative_to(out)).replace('\\', '/')
                job['attempts'].append({'number': 1, 'relative_path': rel_p, 'started_at': now(), 'reused': True})
                job.update(
                    status='completed',
                    completed_at=now(),
                    reused=True,
                    evidence_hashes=copied_hashes,
                    predictions_sha256=copied_hashes['predictions.json'],
                    metrics_sha256=copied_hashes['metrics.json'],
                    output_relative_path=rel_p,
                )
                dump(regpath, reg)
                print('TMLR_EVAL_REUSED', job['evaluation_id'], flush=True)
                continue

            require(job['status'] == 'pending' or retry_incomplete, 'Incomplete eval requires --retry-incomplete')
            require(len(job['attempts']) < 2, 'Max 2 eval attempts reached')
            d = dm[job['dataset']]
            m = mm[job['run_id']] if job['kind'] == 'scientific' else bm[job['run_id']]
            index = len(job['attempts']) + 1
            attempt = out / 'evaluations' / d['dataset'] / m['run_id'] / f'attempt_{index:02d}'
            require(not attempt.exists(), 'Eval attempt directory already exists')
            batch_sz = 4 if m['family'] == 'qwen_reference' else 64
            config = {
                'run_id': m['run_id'],
                'family': m['family'],
                'queries_path': d['queries_path'],
                'corpus_path': d['corpus_path'],
                'task_type': d['task_type'],
                'external_final': True,
                'evaluation_id': job['evaluation_id'],
                'final_lock_path': str(lockpath),
                'access_log_path': str(out / 'model_scoring_access.jsonl'),
                'device': device,
                'batch_size': batch_sz,
                'query_block_size': 32,
                'save_embeddings': False,
                'latency_count': 0,
                'latency_warmups': 0,
                'document_equivalence_sensitivity': d['dataset'] == 'toolhop',
                'allowed_empty_query_ids': ['mnms_query_17'] if d['dataset'] == 'legacy_observed_test' else [],
                'evidence_stage': d['role'],
                'objective': job['objective'],
                'policy': job['policy'],
                'seed': job['seed'],
                'group_map_sha256': d['group_map_sha256'],
            }
            if m['family'] != 'bm25':
                config['model_path'] = m['checkpoint_path']

            rel_p = str(attempt.relative_to(out)).replace('\\', '/')
            job['attempts'].append({'number': index, 'relative_path': rel_p, 'started_at': now()})
            job['status'] = 'running'
            dump(regpath, reg)
            try:
                report = vendor.evaluate(config, attempt)
                require(report['n'] == len(d['_queries']), 'Evaluated query count mismatch')
                fnames = ['predictions.json', 'metrics.json', 'config.json', 'status.json', 'environment.json']
                if (attempt / 'tokenization.json').is_file():
                    fnames.append('tokenization.json')
                hashes = {name: sha(attempt / name) for name in fnames}
                job.update(
                    status='completed',
                    completed_at=now(),
                    reused=False,
                    evidence_hashes=hashes,
                    predictions_sha256=hashes['predictions.json'],
                    metrics_sha256=hashes['metrics.json'],
                    output_relative_path=rel_p,
                )
            except BaseException as exc:
                job.update(
                    status='interrupted' if isinstance(exc, KeyboardInterrupt) else 'failed',
                    error=repr(exc),
                    traceback=traceback.format_exc(),
                    failed_at=now(),
                )
                dump(regpath, reg)
                raise
            dump(regpath, reg)
            print('TMLR_EVALUATED', job['evaluation_id'], flush=True)
    finally:
        vendor.ensure_output = orig_ensure

    dump(out / 'evaluation_complete.json', {
        'completed_at': now(),
        'total_evaluations': len(reg['evaluations']),
        'scientific_evaluations': sum(1 for j in reg['evaluations'] if j['kind'] == 'scientific'),
        'baseline_evaluations': sum(1 for j in reg['evaluations'] if j['kind'] == 'reference_baseline'),
        'reused_evaluations': sum(1 for j in reg['evaluations'] if j.get('reused')),
        'lock_sha256': sha(lockpath),
        'registry_sha256': sha(regpath),
    })


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--plan', required=True, type=pathlib.Path)
    p.add_argument('--models', required=True, type=pathlib.Path)
    p.add_argument('--baselines', type=pathlib.Path)
    p.add_argument('--reused-evals', type=pathlib.Path)
    p.add_argument('--output', default='run_state/evaluation_batch01', type=pathlib.Path)
    p.add_argument('--device', default='cuda')
    p.add_argument('--retry-incomplete', action='store_true')
    a = p.parse_args()
    run(a.plan, a.models, a.baselines, a.output, reused_evals_path=a.reused_evals, device=a.device, retry_incomplete=a.retry_incomplete)


if __name__ == '__main__':
    main()
