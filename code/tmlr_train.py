"""TMLR_FOLLOWUP_V1 unified trainer (E5 + BGE x R_ID/B_ID x 3 objectives x 5 seeds).

Frozen vendor files (vendor/train_configurable.py, vendor/encoders.py) are never edited
and are gated by hard SHA-256 checks before import.
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import importlib
import json
import os
from pathlib import Path
import sys
import time
import traceback

from tmlr_mask_core import build_full_plans, rule_spec, summarize

HERE = Path(__file__).resolve().parent
STAGE = 'TMLR_FOLLOWUP_V1'
FAMILIES = ('e5', 'bge')
POLICIES = ('R_ID', 'B_ID')
OBJECTIVES = (
    'explicit_1p4',
    'explicit_1p4_plus_inbatch_positives',
    'explicit_1p4_plus_random_matched',
)
DATA_FIELDS = (
    'train_path',
    'corpus_path',
    'schedule_path',
    'negatives_path',
    'train_tool_ids_path',
    'forbidden_path',
    'input_signatures_path',
)
VENDOR_HASHES = {
    'train_configurable.py': '52ea15d219848fc8a0df3b3ab3accb675286a5d37ed4d8b79ec5f64569b4ff77',
    'encoders.py': '2930b9fabf3fc91819d4a26a8980e5eeb5b926b90113fff40d3acc1b4cead6fe',
}


def sha_file(path):
    with Path(path).open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def sha_json(value):
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(',', ':'), allow_nan=False).encode('utf-8')
    ).hexdigest()


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + '.tmp')
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    tmp.replace(path)


def code_identity():
    return {
        name: sha_file(HERE / name)
        for name in (
            'tmlr_train.py',
            'tmlr_mask_core.py',
            'tmlr_losses.py',
            'vendor/train_configurable.py',
            'vendor/encoders.py',
        )
    }


def load_vendor():
    for name, digest in VENDOR_HASHES.items():
        if sha_file(HERE / 'vendor' / name) != digest:
            raise ValueError('Frozen training vendor changed: ' + name)
    os.environ['HF_HUB_OFFLINE'] = '1'
    os.environ['TRANSFORMERS_OFFLINE'] = '1'
    os.environ['PYTHONDONTWRITEBYTECODE'] = '1'
    sys.dont_write_bytecode = True
    vdir = str(HERE / 'vendor')
    if vdir not in sys.path:
        sys.path.insert(0, vdir)
    e = importlib.import_module('encoders')
    v = importlib.import_module('train_configurable')
    if Path(e.__file__).resolve() != HERE / 'vendor' / 'encoders.py' or Path(v.__file__).resolve() != HERE / 'vendor' / 'train_configurable.py':
        raise RuntimeError('Unexpected imported vendor module')
    return v, e


def load_config(path):
    path = Path(path).resolve(strict=True)
    config = read(path)
    for field in DATA_FIELDS + ('model_path', 'output_root'):
        p = Path(config[field])
        config[field] = str((p if p.is_absolute() else path.parent / p).resolve())
    config['input_hashes'] = {
        str((Path(p) if Path(p).is_absolute() else path.parent / p).resolve()): h
        for p, h in config['input_hashes'].items()
    }
    return config


def validate_config(config):
    required = set(DATA_FIELDS) | {
        'model_path', 'output_root', 'input_hashes', 'run_id', 'stage', 'family',
        'policy', 'objective', 'seed', 'steps', 'lr', 'temperature', 'microbatch', 'accumulation',
    }
    allowed = required | {'checkpoint_steps', 'resume_every', 'device'}
    if required - config.keys() or config.keys() - allowed:
        raise ValueError(f'Config fields missing={sorted(required - config.keys())}; unknown={sorted(config.keys() - allowed)}')
    expected = {'stage': STAGE, 'steps': 625, 'lr': 2e-5, 'temperature': 0.05, 'microbatch': 8, 'accumulation': 4}
    for key, val in expected.items():
        if config[key] != val:
            raise ValueError(f'Frozen TMLR {key} must be {val!r}')
    if config['family'] not in FAMILIES or config['policy'] not in POLICIES or config['objective'] not in OBJECTIVES or config['seed'] not in range(42, 47):
        raise ValueError('Family/policy/objective/seed outside frozen TMLR matrix')
    if config.get('checkpoint_steps', [625]) != [625] or config.get('device', 'cuda') != 'cuda':
        raise ValueError('TMLR trainer only supports final step 625 and CUDA')
    if type(config.get('resume_every', 100)) is not int or not 1 <= config.get('resume_every', 100) <= 625:
        raise ValueError('Invalid resume_every interval')
    for field in DATA_FIELDS:
        p = str(Path(config[field]).resolve(strict=True))
        if config['input_hashes'].get(p) != sha_file(p):
            raise ValueError('Missing/wrong input hash: ' + field)
    for p, expected_hash in config['input_hashes'].items():
        if sha_file(p) != expected_hash:
            raise ValueError('Changed bound input: ' + p)
    if not Path(config['model_path']).is_dir():
        raise ValueError('Missing local frozen base model: ' + config['model_path'])
    expected_models = read(HERE.parent / 'pretrained_models_identity.json')
    expected_files = expected_models[config['family']]['expected_files']
    for name, record in expected_files.items():
        p = Path(config['model_path']) / name
        if not p.is_file() or p.stat().st_size != record['bytes'] or sha_file(p) != record['sha256']:
            raise ValueError(f"Frozen pretrained {config['family']} model mismatch: {name}")
    if not config['run_id'] or any(c in config['run_id'] for c in '/\\'):
        raise ValueError('run_id must be a nonempty single name')
    return 8, 4, [625]


def output_path(config, value):
    root = Path(config['output_root']).resolve()
    out = Path(value).resolve()
    if out == root or root not in out.parents:
        raise ValueError('Attempt must be inside dedicated output_root')
    protected = [HERE, Path(config['model_path']).resolve()] + [Path(config[f]).resolve() for f in DATA_FIELDS]
    for p in protected:
        if root == p or root in p.parents or p in root.parents:
            raise ValueError('output_root overlaps immutable source/data/model: ' + str(p))
    return out


def loss_prefix(path):
    if not path.exists():
        return [], b''
    raw = path.read_bytes()
    valid = []
    for line in raw.splitlines(keepends=True):
        try:
            row = json.loads(line)
            if row['step'] != len(valid) + 1:
                break
        except (ValueError, KeyError, TypeError):
            break
        valid.append((line, row))
    return valid, raw


def recover_durable_prefix(config, out, v, e):
    if read(out / 'config.json') != config:
        raise ValueError('Resume config differs; use a new attempt')
    identity = read(out / 'identity.json')
    if identity['tmlr']['source_hashes'] != code_identity():
        raise ValueError('Resume wrapper/vendor code changed')
    runtime = {k: w for k, w in e.runtime_record().items() if k not in ('created_at', 'executable')}
    if identity['runtime'] != runtime or identity['model_files'] != e.directory_manifest(config['model_path']):
        raise ValueError('Resume runtime/base-model identity changed')
    state = e.torch.load(out / 'latest_resume.pt', map_location='cpu', weights_only=False)
    if state['identity_sha256'] != sha_json(identity):
        raise ValueError('Resume state is not bound to recorded scientific identity')
    committed = int(state['step'])
    del state
    gc.collect()
    valid, raw = loss_prefix(out / 'loss.jsonl')
    if not 0 <= committed <= 625 or len(valid) < committed:
        raise ValueError('Durable loss evidence shorter than committed optimizer state')
    desired = b''.join(line for line, row in valid[:committed])
    future = [p for p in (out / 'checkpoints').glob('step_*') if int(p.name.split('_')[-1]) > committed]
    if desired != raw or future:
        backup = out / 'interrupted_tails' / ('tmlr_' + str(time.time_ns()))
        backup.mkdir(parents=True, exist_ok=False)
        (backup / 'complete_pre_resume_loss.jsonl').write_bytes(raw)
        (backup / 'uncommitted_loss_tail.bin').write_bytes(raw[len(desired):])
        for p in future:
            if out not in p.resolve().parents or out not in backup.resolve().parents:
                raise ValueError('Recovery move escaped attempt')
            p.rename(backup / p.name)
        tmp = out / 'loss.jsonl.rollback.tmp'
        tmp.write_bytes(desired)
        tmp.replace(out / 'loss.jsonl')
        atomic_json(backup / 'recovery.json', {
            'committed_step': committed,
            'preserved_future_checkpoints': [p.name for p in future],
            'original_loss_sha256': hashlib.sha256(raw).hexdigest(),
            'action': 'preserve then replay uncommitted tail',
        })


def run(config, output, resume=False, after_update=None):
    validate_config(config)
    out = output_path(config, output)
    if out.exists() and any(out.iterdir()) and not resume:
        raise FileExistsError('Nonempty attempt; use a NEW path or explicit --resume')
    if resume and (not (out / 'latest_resume.pt').is_file() or read(out / 'status.json').get('status') == 'completed'):
        raise ValueError('Only interrupted attempts with committed recovery state may resume')
    v, e = load_vendor()
    e.setup_runtime('cuda')
    if resume:
        recover_durable_prefix(config, out, v, e)
    original = {name: getattr(v, name) for name in ('validate_config', 'prepare_inputs', 'scientific_identity', 'ensure_output', 'train_update')}
    context = {}

    def prepare(conf, encoder):
        data = original['prepare_inputs'](conf, encoder)
        train, corpus, schedule, negatives, qtokens, dtokens = data
        sig = read(conf['input_signatures_path'])
        if set(sig) != {d['id'] for d in corpus}:
            raise ValueError('Signature corpus IDs differ')
        docs = {d['id']: d['text'] for d in corpus}
        # Verify every frozen input signature for this encoder family, caching tokens for random pool if needed.
        all_tokens_cache = {}
        for tid in sorted(docs):
            tokens = dtokens[tid] if tid in dtokens else encoder.tokenize(docs[tid], 'document')
            actual = hashlib.sha256(json.dumps(tokens['input_ids'], separators=(',', ':')).encode('utf-8')).hexdigest()
            if actual != sig[tid]:
                raise ValueError(f"Actual {conf['family'].upper()} input signature mismatch: {tid}")
            if conf['objective'] == 'explicit_1p4_plus_random_matched' and tid not in dtokens:
                all_tokens_cache[tid] = tokens
        known = {g['id']: g['positives'] for g in train}
        forbidden = read(conf['forbidden_path'])
        if set(forbidden) != set(known):
            raise ValueError('Forbidden-query coverage differs')
        sorted_train_ids = sorted(read(conf['train_tool_ids_path']))
        plans = build_full_plans(
            schedule, negatives, known, forbidden, sig,
            objective=conf['objective'], family=conf['family'],
            policy=conf['policy'], seed=conf['seed'],
            sorted_train_tool_ids=sorted_train_ids, microbatch=8,
        )
        if conf['objective'] == 'explicit_1p4_plus_random_matched':
            needed_pool_ids = {tid for item in plans for tid in item['plan']['pool_tool_ids']}
            for tid in sorted(needed_pool_ids):
                if tid not in dtokens:
                    dtokens[tid] = all_tokens_cache[tid]
        del all_tokens_cache

        raw = ''.join(json.dumps(p, ensure_ascii=False, separators=(',', ':')) + '\n' for p in plans).encode('utf-8')
        plan_path = out / 'mask_plan_microbatches.jsonl'
        if plan_path.exists() and plan_path.read_bytes() != raw:
            raise ValueError('Existing frozen mask plan differs')
        if not plan_path.exists():
            plan_path.write_bytes(raw)
        context.update(
            known=known, forbidden=forbidden, sig=sig, plans=plans,
            plan_sha256=hashlib.sha256(raw).hexdigest(), cursor=0,
        )
        if resume:
            context['cursor'] = len(loss_prefix(out / 'loss.jsonl')[0])
        return data

    def identity(conf, schedule, negatives):
        value = original['scientific_identity'](conf, schedule, negatives)
        value['tmlr'] = {
            'stage': STAGE,
            'family': conf['family'],
            'objective': conf['objective'],
            'run_id': conf['run_id'],
            'input_signatures_sha256': sha_file(conf['input_signatures_path']),
            'mask_rule': rule_spec(conf['objective'], conf['family']),
            'mask_plan_sha256': context['plan_sha256'],
            'source_hashes': code_identity(),
        }
        return value

    def update(encoder, optimizer, batch, negatives, qtokens, dtokens, microbatch, temperature):
        cursor = context['cursor']
        expected = context['plans'][cursor * 4:(cursor + 1) * 4]
        if len(expected) != 4 or [r['query_id'] for x in expected for r in x['plan']['anchors']] != [r['query_id'] for r in batch]:
            raise RuntimeError('Update/mask schedule cursor mismatch')
        obj = config['objective']
        if obj == 'explicit_1p4':
            result = original['train_update'](encoder, optimizer, batch, negatives, qtokens, dtokens, microbatch, temperature)
        elif obj == 'explicit_1p4_plus_inbatch_positives':
            from tmlr_losses import update_inbatch
            result = update_inbatch(encoder, optimizer, batch, negatives, qtokens, dtokens, microbatch, temperature,
                                    context['known'], context['forbidden'], context['sig'], expected)
        else:
            from tmlr_losses import update_random_matched
            result = update_random_matched(encoder, optimizer, batch, negatives, qtokens, dtokens, microbatch, temperature, expected)
        context['cursor'] += 1
        return result

    v.validate_config = validate_config
    v.prepare_inputs = prepare
    v.scientific_identity = identity
    v.ensure_output = lambda path: output_path(config, path)
    v.train_update = update
    out.mkdir(parents=True, exist_ok=True)
    try:
        return v.train(config, out, resume=resume, after_update=after_update)
    except Exception as error:
        status = read(out / 'status.json') if (out / 'status.json').exists() else {}
        if status.get('status') != 'completed':
            atomic_json(out / 'status.json', {**status, 'status': 'failed', 'error': repr(error), 'traceback': traceback.format_exc()})
        raise
    finally:
        for name, method in original.items():
            setattr(v, name, method)
        if context.get('plans'):
            logged, _ = loss_prefix(out / 'loss.jsonl')
            n = len(logged)
            executed = context['plans'][:n * 4]
            total, queries = summarize(executed, config['objective'])
            total.update({
                'family': config['family'],
                'policy': config['policy'],
                'seed': config['seed'],
                'logged_updates': n,
                'planned_updates': 625,
                'mask_plan_sha256': context['plan_sha256'],
                'status': read(out / 'status.json').get('status'),
            })
            atomic_json(out / 'mask_summary.json', total)
            atomic_json(out / 'mask_query_summary.json', queries)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--config', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--resume', action='store_true')
    args = p.parse_args()
    res = run(load_config(args.config), args.output, args.resume)
    print(json.dumps(res, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
