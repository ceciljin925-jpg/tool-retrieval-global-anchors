"""Shared standard-library SHA-256 plan, dataset, and model validators for TMLR_FOLLOWUP_V1."""
from __future__ import annotations

import datetime
import hashlib
import json
import pathlib

FAMILIES = ('e5', 'bge')
POLICIES = ('R_ID', 'B_ID')
OBJECTIVES = (
    'explicit_1p4',
    'explicit_1p4_plus_inbatch_positives',
    'explicit_1p4_plus_random_matched',
)
SEEDS = (42, 43, 44, 45, 46)
PROSPECTIVE_DATASETS = ('toucan_mcp_pooled', 'livemcpbench_pooled')
HISTORICAL_DATASETS = (
    'legacy_observed_test',
    'bfcl_live_multiple',
    'bfcl_multiple',
    'bfcl_parallel_multiple',
    'toolhop',
)
ALL_DATASETS = PROSPECTIVE_DATASETS + HISTORICAL_DATASETS


def require(value, message):
    if not value:
        raise ValueError(message)


def now():
    return datetime.datetime.now(datetime.timezone.utc).isoformat()


def read(path):
    return json.loads(pathlib.Path(path).read_text(encoding='utf-8-sig'))


def sha(path):
    with pathlib.Path(path).open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def sha_json(value):
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(',', ':'), allow_nan=False).encode('utf-8')
    ).hexdigest()


def dump(path, value):
    p = pathlib.Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(p.name + '.tmp')
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    tmp.replace(p)


def resolve(root, path):
    p = pathlib.Path(path)
    return (p if p.is_absolute() else root / p).resolve(strict=True)


def directory_manifest(path):
    p = pathlib.Path(path).resolve(strict=True)
    return {
        str(f.relative_to(p)).replace('\\', '/'): {'bytes': f.stat().st_size, 'sha256': sha(f)}
        for f in sorted(p.rglob('*'))
        if f.is_file() and '__pycache__' not in f.parts and not f.name.endswith('.tmp')
    }


def checked_file(root, path, expected, label):
    require(isinstance(expected, str) and len(expected) == 64, 'Missing SHA256 for ' + label)
    p = resolve(root, path)
    require(sha(p) == expected, 'Input identity changed: ' + label)
    return p


def safe_output(root, path):
    p = pathlib.Path(path)
    if not p.is_absolute():
        p = root / p
    p = p.resolve()
    require(p != root and root in p.parents, 'Output must be under TMLR package root: ' + str(root))
    require(not any(x in ('inputs', 'code', 'provenance', 'verification') for x in p.relative_to(root).parts),
            'Output overlaps immutable package tree')
    return p


def cell_key(row):
    return (row['family'], row['objective'], row['policy'], row['seed'])


def method_key(row):
    return f"{row['family']}__{row['objective']}__{row['policy']}"


def validate_plan(path):
    path = pathlib.Path(path).resolve(strict=True)
    root = path.parent
    plan = read(path)
    expected = {(f, o, p, s) for f in FAMILIES for o in OBJECTIVES for p in POLICIES for s in SEEDS}
    cells = plan.get('cells', [])
    require(len(cells) == 60 and {cell_key(c) for c in cells} == expected, 'Plan must contain all 60 cells (2x3x2x5)')
    require(len({c['run_id'] for c in cells}) == 60, 'Duplicate cell run_id')
    ds = plan.get('datasets', [])
    require({d['dataset'] for d in ds} == set(ALL_DATASETS) and len(ds) == 7, 'Exactly 7 frozen evaluation datasets required')
    checked = []
    for d in ds:
        name = d['dataset']
        qpath = checked_file(root, d['queries_path'], d['queries_sha256'], name + ' queries')
        cpath = checked_file(root, d['corpus_path'], d['corpus_sha256'], name + ' corpus')
        gpath = checked_file(root, d['group_map_path'], d['group_map_sha256'], name + ' groups')
        queries, corpus, groups = read(qpath), read(cpath), read(gpath)
        if isinstance(groups, dict) and 'query_groups' in groups:
            groups = groups['query_groups']
        require(isinstance(groups, dict), 'Group map must be query_id -> group_id')
        qids = [q['id'] for q in queries]
        cids = {c['id'] for c in corpus}
        require(len(set(qids)) == len(qids) and len(cids) == len(corpus), 'Duplicate query/corpus ID: ' + name)
        require(set(groups) == set(qids) and all(isinstance(x, str) and x for x in groups.values()), 'Exact group map required: ' + name)
        require(len(qids) == d['expected_queries'] and len(set(groups.values())) == d['expected_groups'], 'Dataset count mismatch: ' + name)
        task = 'menu' if d['task_type'] == 'native_menu' else d['task_type']
        for q in queries:
            menu = q.get('candidate_ids') if task == 'menu' else cids
            require(bool(q['positives']) and len(set(q['positives'])) == len(q['positives']) and set(q['positives']) <= set(menu) <= cids,
                    'Invalid positives/menu in ' + name)
        checked.append({
            **d,
            'task_type': task,
            'queries_path': str(qpath),
            'corpus_path': str(cpath),
            'group_map_path': str(gpath),
            '_queries': queries,
            '_corpus': corpus,
            '_groups': groups,
        })
    return root, plan, checked


def validate_models(root, plan, path):
    data = read(path)
    models = data['models'] if isinstance(data, dict) else data
    require(len(models) == 60, 'Exactly 60 locked scientific models required before evaluation')
    by = {cell_key(c): c for c in plan['cells']}
    require({cell_key(m) for m in models} == set(by), 'Missing/duplicate model cell')
    out = []
    for m in models:
        require(m['run_id'] == by[cell_key(m)]['run_id'], 'Model run_id mismatch')
        cp = resolve(root, m['checkpoint_path'])
        mf_path = checked_file(root, m['checkpoint_manifest_path'], m['checkpoint_manifest_file_sha256'], 'checkpoint manifest ' + m['run_id'])
        expected_mf = read(mf_path)
        actual_mf = directory_manifest(cp)
        require(actual_mf == expected_mf, 'Checkpoint files differ from locked manifest: ' + m['run_id'])
        ident = sha_json(actual_mf)
        require(ident == m['checkpoint_manifest_sha256'], 'Checkpoint manifest SHA mismatch: ' + m['run_id'])
        require(sha(cp / 'model.safetensors') == m['model_sha256'], 'Weight SHA mismatch: ' + m['run_id'])
        out.append({**m, 'checkpoint_path': str(cp), 'checkpoint_manifest': actual_mf})
    return out
