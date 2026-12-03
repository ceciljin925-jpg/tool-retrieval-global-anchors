"""Compact, CRC & SHA-256 verified ZIP64 return packager for TMLR_FOLLOWUP_V1.

Default mode collects ALL scientific evidence (code, configs, training traces, mask summaries,
all 420+ predictions.json & metrics.json, all reconstructed CSV/JSON analysis tables, and
complete SHA-256 manifests of all 60 final checkpoints) in a fast-to-transfer ~150-350 MB ZIP.
Pass --include-weights to also bundle the .safetensors checkpoint weights (~5-8 GB).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import pathlib
import zipfile

from tmlr_eval_io import directory_manifest, now, read, require, sha, sha_json, validate_models, validate_plan


def collect(root: pathlib.Path, output: pathlib.Path, *, partial=False, include_weights=False):
    root = pathlib.Path(root).resolve(strict=True)
    output = pathlib.Path(output).resolve()
    require(root not in output.parents and output != root, 'Return ZIP must be written outside package tree')
    require(not output.exists(), 'Do not overwrite an existing return ZIP: ' + str(output))
    state = root / 'run_state'
    complete = state / 'STUDY_COMPLETE.json'
    if not partial:
        require(complete.exists(), 'Study incomplete; pass --partial only for partial failure diagnosis')
        status = read(complete)
        require(status['scientific_cells'] == 60, 'Expected 60 completed scientific cells')
        _, plan, _ = validate_plan(root / 'tmlr_plan.json')
        models = validate_models(root, plan, state / 'models_ready.json')
    else:
        models = read(state / 'models_ready.json')['models'] if (state / 'models_ready.json').is_file() else []

    files = {}
    retained_weights = []
    for p in sorted(root.rglob('*')):
        if not p.is_file():
            continue
        rel = p.relative_to(root)
        parts = rel.parts
        if '__pycache__' in parts or p.suffix == '.pyc' or p.name == 'runner_active.lock' or p.name.endswith('.tmp'):
            continue
        # Exclude bulky recovery states & raw duplicated inputs (which the sender already has)
        if parts[0] == 'inputs':
            continue
        if p.suffix in ('.pt', '.safetensors', '.npy'):
            retained_weights.append({'path': str(rel).replace('\\', '/'), 'bytes': p.stat().st_size, 'sha256': sha(p)})
            continue
        # Skip preflight attempt artifacts except preflight_report.json
        if len(parts) >= 3 and parts[0] == 'run_state' and parts[1] == 'preflight' and parts[2] == 'attempts':
            continue
        files[str(rel).replace('\\', '/')] = p

    if include_weights and models:
        for m in models:
            cp = pathlib.Path(m['checkpoint_path'])
            if not cp.is_absolute():
                cp = root / cp
            mf = directory_manifest(cp)
            require(sha_json(mf) == m['checkpoint_manifest_sha256'], 'Checkpoint changed before export: ' + m['run_id'])
            for rel_f in mf:
                files[f"returned_models/{m['run_id']}/{rel_f}"] = cp / rel_f

    generated = {
        'RETURN_STATUS.json': {
            'schema': 'tmlr_return_v1',
            'status': 'PARTIAL' if partial else 'COMPLETE',
            'created_at': now(),
            'weights_bundled': include_weights,
            'models_verified': len(models),
            'retained_on_gpu_count': len(retained_weights),
            'source_root': str(root),
        },
        'retained_on_gpu_manifest.json': {'files': retained_weights, 'delete_authorized': False},
    }
    raw = {k: (json.dumps(v, ensure_ascii=False, indent=2) + '\n').encode('utf-8') for k, v in generated.items()}
    identities = {k: {'bytes': p.stat().st_size, 'sha256': sha(p)} for k, p in files.items()}
    identities.update({k: {'bytes': len(b), 'sha256': hashlib.sha256(b).hexdigest()} for k, b in raw.items()})
    raw['RETURN_MANIFEST.json'] = (json.dumps({'schema': 'tmlr_return_manifest_v1', 'files': identities}, indent=2) + '\n').encode('utf-8')

    output.parent.mkdir(parents=True, exist_ok=True)
    tmp = output.with_suffix(output.suffix + '.partial')
    with zipfile.ZipFile(tmp, 'w', compression=zipfile.ZIP_DEFLATED, compresslevel=5, allowZip64=True) as z:
        for arc, p in files.items():
            z.write(p, arc)
        for arc, data in raw.items():
            z.writestr(arc, data)
    with zipfile.ZipFile(tmp) as z:
        require(z.testzip() is None, 'Return ZIP CRC failed')
    tmp.replace(output)
    digest = sha(output)
    output.with_suffix(output.suffix + '.sha256.txt').write_text(f'{digest}  {output.name}\n', encoding='utf-8')
    return {
        'status': generated['RETURN_STATUS.json']['status'],
        'archive': str(output),
        'bytes': output.stat().st_size,
        'sha256': digest,
        'files': len(identities) + 1,
        'weights_bundled': include_weights,
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output', required=True, type=pathlib.Path)
    p.add_argument('--partial', action='store_true')
    p.add_argument('--include-weights', action='store_true')
    a = p.parse_args()
    print(json.dumps(collect(pathlib.Path(__file__).resolve().parents[1], a.output, partial=a.partial, include_weights=a.include_weights), indent=2))


if __name__ == '__main__':
    main()
