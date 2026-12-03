"""Cryptographic verification for reusing the 20 completed Nov 14 E5 BRIDGE checkpoints
and their 100 verified evaluations on the 5 historical datasets.

If every single file matches prior_bridge_reuse_manifest.json by SHA-256, all 20 E5
models (L_0 and L_+) are reused without retraining (saving ~2 hours). Otherwise the
runner cleanly falls back to training all 60 cells fresh.
"""
from __future__ import annotations

import pathlib
from tmlr_eval_io import directory_manifest, read, sha, sha_json


def _find_checkpoint_dir(prior_root: pathlib.Path, prior_run_id: str, registry_map: dict):
    candidates = []
    if prior_run_id in registry_map:
        p = pathlib.Path(registry_map[prior_run_id])
        if not p.is_absolute():
            p = prior_root / p
        candidates.append(p)
    candidates.extend([
        prior_root / 'returned_models' / prior_run_id,
        prior_root / 'run_state' / 'train_runs' / prior_run_id / 'attempt_01' / 'checkpoints' / 'step_0625',
    ])
    for c in candidates:
        if c.is_dir() and (c / 'model.safetensors').is_file():
            return c.resolve()
    return None


def inspect_prior_bridge(package_root: pathlib.Path, prior_bridge_root: pathlib.Path | None):
    manifest = read(package_root / 'prior_bridge_reuse_manifest.json')
    if prior_bridge_root is None:
        return {
            'eligible_models': False,
            'eligible_evals': False,
            'reasons': ['No --prior-bridge-root provided; training all 60 cells fresh.'],
            'reused_models': [],
            'reused_evals': [],
        }
    prior_root = pathlib.Path(prior_bridge_root).resolve()
    if not prior_root.is_dir():
        return {
            'eligible_models': False,
            'eligible_evals': False,
            'reasons': [f'Prior bridge directory not found: {prior_root}'],
            'reused_models': [],
            'reused_evals': [],
        }

    # Build lookup from models_ready.json or portable_models_ready.json if available
    registry_map = {}
    for rel in ('run_state/models_ready.json', 'portable_models_ready.json'):
        rp = prior_root / rel
        if rp.is_file():
            try:
                data = read(rp)
                for m in (data.get('models') if isinstance(data, dict) else data):
                    registry_map.setdefault(m['run_id'], m['checkpoint_path'])
            except Exception:
                pass

    reasons = []
    verified_models = []
    for rec in manifest['models']:
        cp = _find_checkpoint_dir(prior_root, rec['prior_run_id'], registry_map)
        if cp is None:
            reasons.append(f"Missing checkpoint for {rec['prior_run_id']}")
            continue
        actual_mf = directory_manifest(cp)
        actual_sha = sha_json(actual_mf)
        model_sha = sha(cp / 'model.safetensors')
        if actual_mf != rec['expected_files'] or actual_sha != rec['checkpoint_manifest_sha256'] or model_sha != rec['model_sha256']:
            reasons.append(f"SHA mismatch for {rec['prior_run_id']}")
            continue
        verified_models.append({
            'family': 'e5',
            'objective': rec['objective'],
            'policy': rec['policy'],
            'seed': rec['seed'],
            'prior_run_id': rec['prior_run_id'],
            'checkpoint_path': str(cp),
            'checkpoint_manifest_sha256': actual_sha,
            'model_sha256': model_sha,
        })

    if len(verified_models) != 20:
        return {
            'eligible_models': False,
            'eligible_evals': False,
            'reasons': reasons or [f'Only {len(verified_models)}/20 prior E5 models verified; all-or-nothing policy requires 20/20.'],
            'reused_models': [],
            'reused_evals': [],
        }

    # Also check whether the 100 verified Nov 14 evaluations on the 5 historical datasets are intact
    eval_reasons = []
    verified_evals = []
    eval_batch = prior_root / 'run_state' / 'evaluation_batch01'
    if eval_batch.is_dir():
        for ev in manifest['evaluations']:
            ev_dir = (eval_batch / ev['output_relative_path']).resolve()
            if not ev_dir.is_dir():
                eval_reasons.append(f"Missing eval dir for {ev['prior_evaluation_id']}")
                continue
            ok = True
            for fname in ('predictions.json', 'metrics.json', 'config.json', 'status.json'):
                fp = ev_dir / fname
                if not fp.is_file() or sha(fp) != ev['evidence_hashes'][fname]:
                    eval_reasons.append(f"Eval hash mismatch {ev['prior_evaluation_id']}/{fname}")
                    ok = False
                    break
            if ok:
                verified_evals.append({
                    'dataset': ev['dataset'],
                    'family': 'e5',
                    'objective': ev['objective'],
                    'policy': ev['policy'],
                    'seed': ev['seed'],
                    'prior_evaluation_id': ev['prior_evaluation_id'],
                    'attempt_path': str(ev_dir),
                    'predictions_sha256': ev['predictions_sha256'],
                    'metrics_sha256': ev['metrics_sha256'],
                })
    else:
        eval_reasons.append('Prior evaluation_batch01 folder not found; will re-evaluate reused models on all 7 datasets.')

    eligible_evals = (len(verified_evals) == 100 and not eval_reasons)
    return {
        'eligible_models': True,
        'eligible_evals': eligible_evals,
        'prior_bridge_root': str(prior_root),
        'reasons': eval_reasons,
        'reused_models': verified_models,
        'reused_evals': verified_evals if eligible_evals else [],
    }
