"""One-machine queue orchestrator for TMLR_FOLLOWUP_V1.

Commands:
  inspect  -- CPU-only package & frozen-input SHA-256 verification.
  all      -- prepare -> GPU preflight -> reuse check -> train -> evaluate -> CPU analyze.
  status   -- inspect progress safely while running or after completion.
  collect  -- build verified return ZIP outside the package folder.
"""
from __future__ import annotations

import argparse
import contextlib
import json
import math
import os
import pathlib
import shutil
import subprocess
import sys
import time

from tmlr_eval_io import (
    FAMILIES,
    directory_manifest,
    dump,
    now,
    read,
    require,
    sha,
    sha_json,
    validate_models,
    validate_plan,
)

ROOT = pathlib.Path(__file__).resolve().parents[1]
CODE = ROOT / 'code'
STATE = ROOT / 'run_state'


def inspect():
    manifest = read(ROOT / 'PACKAGE_MANIFEST.json')
    for rel, rec in manifest['files'].items():
        p = (ROOT / rel).resolve(strict=True)
        require(ROOT in p.parents and p.is_file(), 'Unsafe package manifest entry')
        require(p.stat().st_size == rec['bytes'] and sha(p) == rec['sha256'], 'Package file changed: ' + rel)
    _, plan, data = validate_plan(ROOT / 'tmlr_plan.json')
    for rec in read(ROOT / 'input_manifest.json')['files']:
        p = ROOT / rec['path']
        require(p.stat().st_size == rec['bytes'] and sha(p) == rec['sha256'], 'Frozen input mismatch: ' + rec['path'])
    return {
        'status': 'PASS_CPU_PACKAGE_IDENTITY',
        'package_manifest_sha256': sha(ROOT / 'PACKAGE_MANIFEST.json'),
        'scientific_cells': len(plan['cells']),
        'datasets': len(data),
        'gpu_preflight': 'NOT_RUN_BY_INSPECT',
    }


def run_child(args, label):
    folder = STATE / 'command_logs'
    folder.mkdir(parents=True, exist_ok=True)
    log = folder / f'{time.time_ns()}_{label}.log'
    cmd = [sys.executable, *[str(x) for x in args]]
    rec = {'started_at': now(), 'command': cmd, 'log': str(log.relative_to(ROOT))}
    with log.open('wb') as stream:
        res = subprocess.run(
            cmd,
            cwd=ROOT,
            stdout=stream,
            stderr=subprocess.STDOUT,
            env={**os.environ, 'PYTHONUNBUFFERED': '1', 'PYTHONIOENCODING': 'utf-8', 'HF_HUB_OFFLINE': '1', 'TRANSFORMERS_OFFLINE': '1'},
        )
    rec.update(finished_at=now(), returncode=res.returncode)
    dump(log.with_suffix('.json'), rec)
    require(res.returncode == 0, f'Step {label} failed (rc={res.returncode}); inspect log: {log}')
    print('COMPLETED', label, flush=True)


def current_runtime():
    from tmlr_train import load_vendor
    _, e = load_vendor()
    e.setup_runtime('cuda')
    return e.runtime_record()


def same_runtime(a, b):
    return {k: v for k, v in a.items() if k not in ('created_at', 'executable')} == {k: v for k, v in b.items() if k not in ('created_at', 'executable')}


def prepare(args):
    insp = inspect()
    plan = read(ROOT / 'tmlr_plan.json')
    gpu_work = pathlib.Path(args.gpu_work_root).resolve()
    e5_model = pathlib.Path(args.e5_model_path).resolve() if args.e5_model_path else (gpu_work / 'repro/data/raw/model').resolve()
    bge_model = pathlib.Path(args.bge_model_path).resolve() if args.bge_model_path else (gpu_work / 'publication/models/bge-small-5c38ec7c405e').resolve()
    qwen_model = pathlib.Path(args.qwen_model_path).resolve() if args.qwen_model_path else (gpu_work / 'publication/models/qwen3-embedding-97b0c614be4d').resolve()

    require(gpu_work != ROOT and gpu_work not in ROOT.parents and ROOT not in gpu_work.parents, 'Package root must not overlap old gpu_work_root')
    require(shutil.disk_usage(ROOT).free >= 20 * 2**30, 'Keep at least 20 GiB free disk space')

    import tmlr_train as trainer
    rt = current_runtime()
    model_paths = {'e5': str(e5_model), 'bge': str(bge_model)}
    static = {
        'package_manifest_sha256': insp['package_manifest_sha256'],
        'plan_sha256': sha(ROOT / 'tmlr_plan.json'),
        'gpu_work_root': str(gpu_work),
        'e5_model_path': str(e5_model),
        'bge_model_path': str(bge_model),
        'qwen_model_path': str(qwen_model) if qwen_model.is_dir() else None,
        'prior_bridge_root': str(pathlib.Path(args.prior_bridge_root).resolve()) if args.prior_bridge_root else None,
        'training_code': trainer.code_identity(),
    }
    lock_path = STATE / 'execution_lock.json'
    if lock_path.exists():
        lock = read(lock_path)
        require(all(lock[k] == v for k, v in static.items()), 'Execution lock changed; preserve run_state and investigate')
        require(same_runtime(lock['runtime'], rt), 'Runtime changed after prepare')
        for rel_c, digest in lock['configs'].items():
            require(sha(ROOT / rel_c) == digest, 'Frozen config changed: ' + rel_c)
        return lock

    STATE.mkdir(parents=True, exist_ok=True)
    configs = {}
    for cell in plan['cells']:
        fam = cell['family']
        sig_rel = plan['training']['e5_input_signatures_path'] if fam == 'e5' else plan['training']['bge_input_signatures_path']
        conf = {
            **plan['fixed_recipe'],
            'run_id': cell['run_id'],
            'family': fam,
            'objective': cell['objective'],
            'policy': cell['policy'],
            'seed': cell['seed'],
            'train_path': str((ROOT / plan['training']['train_path']).resolve()),
            'corpus_path': str((ROOT / plan['training']['corpus_path']).resolve()),
            'train_tool_ids_path': str((ROOT / plan['training']['train_tool_ids_path']).resolve()),
            'forbidden_path': str((ROOT / plan['training']['forbidden_path']).resolve()),
            'input_signatures_path': str((ROOT / sig_rel).resolve()),
            'schedule_path': str((ROOT / 'inputs/training' / f"schedule_seed{cell['seed']}.json").resolve()),
            'negatives_path': str((ROOT / 'inputs/training' / f"{cell['policy']}_seed{cell['seed']}.json").resolve()),
            'model_path': model_paths[fam],
            'output_root': str((STATE / 'train_runs').resolve()),
        }
        conf['input_hashes'] = {conf[k]: sha(conf[k]) for k in trainer.DATA_FIELDS}
        trainer.validate_config(conf)
        cp = STATE / 'configs' / f"{cell['run_id']}.json"
        dump(cp, conf)
        configs[str(cp.relative_to(ROOT)).replace('\\', '/')] = sha(cp)

    # Register reference baselines for the 2 prospective unseen MCP benchmarks
    baselines = [
        {
            'run_id': 'baseline_bm25',
            'family': 'bm25',
            'checkpoint_path': None,
            'checkpoint_manifest_sha256': sha_json({'family': 'bm25', 'code_sha256': sha(CODE / 'vendor/evaluate_retrieval.py')}),
        },
        {
            'run_id': 'baseline_e5_pretrained',
            'family': 'e5',
            'checkpoint_path': str(e5_model),
            'checkpoint_manifest_sha256': sha_json(directory_manifest(e5_model)),
        },
        {
            'run_id': 'baseline_bge_pretrained',
            'family': 'bge',
            'checkpoint_path': str(bge_model),
            'checkpoint_manifest_sha256': sha_json(directory_manifest(bge_model)),
        },
    ]
    if qwen_model.is_dir() and (qwen_model / 'config.json').is_file():
        baselines.append({
            'run_id': 'baseline_qwen3_0p6b_pretrained',
            'family': 'qwen_reference',
            'checkpoint_path': str(qwen_model),
            'checkpoint_manifest_sha256': sha_json(directory_manifest(qwen_model)),
        })
    dump(STATE / 'baselines_ready.json', {'baselines': baselines})

    lock = {**static, 'runtime': rt, 'created_at': now(), 'configs': configs, 'scientific_cells': 60, 'baselines': len(baselines)}
    dump(lock_path, lock)
    return lock


def preflight(lock):
    from tmlr_train import code_identity
    rep_path = STATE / 'preflight/preflight_report.json'
    if not rep_path.exists():
        run_child([
            CODE / 'tmlr_gpu_preflight.py',
            '--e5-config', STATE / 'configs/TMLR_E5_EXPLICIT_R_ID_s42.json',
            '--bge-config', STATE / 'configs/TMLR_BGE_EXPLICIT_R_ID_s42.json',
            '--output', rep_path.parent,
        ], 'gpu_preflight')
    rep = read(rep_path)
    require(rep['status'] == 'PASS' and rep['source_hashes'] == code_identity(), 'GPU preflight failed or code changed')
    return rep


def decide_reuse(lock):
    from tmlr_reuse import inspect_prior_bridge
    p = STATE / 'reuse_decision.json'
    if p.exists():
        return read(p)
    prior = pathlib.Path(lock['prior_bridge_root']) if lock.get('prior_bridge_root') else None
    res = inspect_prior_bridge(ROOT, prior)
    dump(p, res)
    print(f"REUSE_DECISION: models={len(res['reused_models'])}/20, evals={len(res['reused_evals'])}/100", flush=True)
    return res


def completed_attempt(path, conf):
    if not (path / 'status.json').exists() or read(path / 'status.json').get('status') != 'completed':
        return False
    require(read(path / 'config.json') == conf, 'Completed config mismatch')
    rows = [json.loads(line) for line in (path / 'loss.jsonl').read_text(encoding='utf-8').splitlines()]
    require(len(rows) == 625 and [r['step'] for r in rows] == list(range(1, 626)), 'Not 625 contiguous steps')
    require(all(math.isfinite(r['loss']) and math.isfinite(r['grad_norm']) for r in rows), 'Nonfinite trace')
    cp = path / 'checkpoints/step_0625'
    require(directory_manifest(cp) == read(path / 'checkpoint_manifest.json')['step_0625'], 'Final checkpoint manifest mismatch')
    ms = read(path / 'mask_summary.json')
    require(ms.get('logged_updates') == 625 and ms.get('exact_count_mismatch_rows', 0) == 0, 'Mask summary audit failed')
    return True


def train_all(args, reuse):
    plan = read(ROOT / 'tmlr_plan.json')
    reused_map = {(m['family'], m['objective'], m['policy'], m['seed']): m for m in reuse.get('reused_models', [])}
    registry = []
    for cell in plan['cells']:
        name = cell['run_id']
        cfg_path = STATE / 'configs' / f'{name}.json'
        conf = read(cfg_path)
        key = (cell['family'], cell['objective'], cell['policy'], cell['seed'])
        if key in reused_map:
            rm = reused_map[key]
            checkpoint = pathlib.Path(rm['checkpoint_path'])
            prov = {'origin': 'verified_nov14_bridge_checkpoint', 'cell': cell, 'prior': rm}
            print('REUSED_CHECKPOINT', name, flush=True)
        else:
            parent = STATE / 'train_runs' / name
            attempts = sorted(parent.glob('attempt_*')) if parent.exists() else []
            attempt = attempts[-1] if attempts else parent / 'attempt_01'
            if not completed_attempt(attempt, conf):
                extra = []
                if attempt.exists():
                    require(args.retry_technical, f'Interrupted attempt {attempt} requires --retry-technical')
                    if (attempt / 'latest_resume.pt').exists():
                        extra = ['--resume']
                    else:
                        require(len(attempts) < 2, 'Max 2 attempts reached for ' + name)
                        attempt = parent / 'attempt_02'
                run_child([CODE / 'tmlr_train.py', '--config', cfg_path, '--output', attempt, *extra], name)
            require(completed_attempt(attempt, conf), 'Training failed completion audit: ' + name)
            checkpoint = attempt / 'checkpoints/step_0625'
            prov = {
                'origin': 'new_tmlr_training',
                'cell': cell,
                'attempt_path': str(attempt.relative_to(ROOT)).replace('\\', '/'),
                'evidence': {f: sha(attempt / f) for f in ('config.json', 'identity.json', 'training.json', 'loss.jsonl', 'checkpoint_manifest.json', 'mask_summary.json', 'status.json')},
            }
        folder = STATE / 'model_manifests' / name
        mf = folder / 'files.json'
        pf = folder / 'provenance.json'
        manifest = directory_manifest(checkpoint)
        if mf.exists():
            require(read(mf) == manifest, 'Registered checkpoint changed: ' + name)
        else:
            dump(mf, manifest)
            dump(pf, prov)
        registry.append({
            **{k: cell[k] for k in ('run_id', 'family', 'objective', 'policy', 'seed')},
            'checkpoint_path': str(checkpoint),
            'checkpoint_manifest_path': str(mf.relative_to(ROOT)).replace('\\', '/'),
            'checkpoint_manifest_file_sha256': sha(mf),
            'checkpoint_manifest_sha256': sha_json(manifest),
            'model_sha256': sha(checkpoint / 'model.safetensors'),
            'provenance_path': str(pf.relative_to(ROOT)).replace('\\', '/'),
            'provenance_sha256': sha(pf),
        })
        dump(STATE / 'training_queue_progress.json', {'updated_at': now(), 'ready': len(registry), 'expected': 60})
    mpath = STATE / 'models_ready.json'
    val = {'models': registry, 'stage': 'TMLR_FOLLOWUP_V1'}
    if mpath.exists():
        require(read(mpath) == val, 'Frozen models_ready.json changed')
    else:
        dump(mpath, val)
    validate_models(ROOT, plan, mpath)


def all_steps(args):
    lock = prepare(args)
    preflight(lock)
    reuse = decide_reuse(lock)
    train_all(args, reuse)
    ev = STATE / 'evaluation_batch01'
    extra = ['--retry-incomplete'] if args.retry_technical else []
    run_child([
        CODE / 'tmlr_evaluate.py',
        '--plan', ROOT / 'tmlr_plan.json',
        '--models', STATE / 'models_ready.json',
        '--baselines', STATE / 'baselines_ready.json',
        '--reused-evals', STATE / 'reuse_decision.json',
        '--output', ev,
        *extra,
    ], 'evaluate_all')
    an = STATE / 'analysis_batch01'
    if not (an / 'analysis_complete.json').exists():
        run_child([
            CODE / 'tmlr_analyze.py',
            '--plan', ROOT / 'tmlr_plan.json',
            '--evaluation-root', ev,
            '--output', an,
        ], 'analyze_all')
    require(read(an / 'summary.json')['status'] == 'COMPLETE_REBUILT', 'CPU analysis incomplete')
    dump(STATE / 'STUDY_COMPLETE.json', {
        'completed_at': now(),
        'scientific_cells': 60,
        'reused_models': len(reuse.get('reused_models', [])),
        'reused_evals': len(reuse.get('reused_evals', [])),
        'models_registry_sha256': sha(STATE / 'models_ready.json'),
        'evaluation_complete_sha256': sha(ev / 'evaluation_complete.json'),
        'analysis_complete_sha256': sha(an / 'analysis_complete.json'),
        'next': 'Run collect command to produce the verified return ZIP.',
    })
    print('STUDY_COMPLETE', str(STATE / 'STUDY_COMPLETE.json'), flush=True)


@contextlib.contextmanager
def exclusive():
    STATE.mkdir(parents=True, exist_ok=True)
    p = STATE / 'runner_active.lock'
    fd = os.open(p, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    try:
        os.write(fd, f'pid={os.getpid()}\ncreated={now()}\n'.encode('utf-8'))
        os.close(fd)
        yield
    finally:
        p.unlink(missing_ok=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('command', choices=['inspect', 'all', 'status', 'collect'])
    p.add_argument('--gpu-work-root', default=r'<REDACTED_HOST_PATH>')
    p.add_argument('--e5-model-path')
    p.add_argument('--bge-model-path')
    p.add_argument('--qwen-model-path')
    p.add_argument('--prior-bridge-root')
    p.add_argument('--retry-technical', action='store_true')
    p.add_argument('--output', type=pathlib.Path)
    p.add_argument('--partial', action='store_true')
    p.add_argument('--include-weights', action='store_true')
    a = p.parse_args()
    if a.command == 'inspect':
        print(json.dumps(inspect(), indent=2))
        return
    if a.command == 'status':
        for fn in ('reuse_decision.json', 'training_queue_progress.json', 'evaluation_batch01/evaluation_complete.json', 'STUDY_COMPLETE.json'):
            fp = STATE / fn
            if fp.exists():
                v = read(fp)
                print(fn, {k: val for k, val in v.items() if k not in ('reused_models', 'reused_evals')})
        return
    with exclusive():
        if a.command == 'all':
            all_steps(a)
        else:
            from tmlr_collect import collect
            out = a.output or (ROOT.parent / f"TOOLRET_STUDY_TMLR_RETURN_{time.strftime('%Y%m%d_%H%M%S')}.zip")
            print(json.dumps(collect(ROOT, out, partial=a.partial, include_weights=a.include_weights), indent=2))


if __name__ == '__main__':
    main()
