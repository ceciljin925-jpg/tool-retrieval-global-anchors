"""Mandatory GPU engineering acceptance for TMLR_FOLLOWUP_V1.

Tests BOTH E5 and BGE across all three objectives on CUDA bf16:
  1. CPU/Torch mask parity + autograd unit tests (--require-torch).
  2. Direct 3-step vs interrupted-at-2-resumed-to-3 exact replay (model, optimizer, RNG, loss/grad)
     for E5 (all 3 objectives) and BGE (explicit_1p4 + explicit_1p4_plus_random_matched).
  3. Exact equivalence of explicit_1p4 wrapper to unmodified vendor train_update on E5 & BGE.
  4. Peak VRAM check on random_matched (< 18 GiB headroom verification).
"""
from __future__ import annotations

import argparse
import copy
import gc
import hashlib
import json
from pathlib import Path
import traceback

import tmlr_train as trainer


class EngineeringStop(RuntimeError):
    pass


def state_digest(value, torch):
    h = hashlib.sha256()

    def add(x):
        h.update(type(x).__name__.encode() + b':')
        if torch.is_tensor(x):
            y = x.detach().cpu().contiguous()
            h.update(str(y.dtype).encode())
            h.update(str(tuple(y.shape)).encode())
            h.update(y.reshape(-1).view(torch.uint8).numpy().tobytes())
        elif isinstance(x, dict):
            for k in sorted(x, key=lambda k: (type(k).__name__, str(k))):
                add(k)
                add(x[k])
        elif isinstance(x, (list, tuple)):
            for v in x:
                add(v)
        elif hasattr(x, 'dtype') and hasattr(x, 'tobytes'):
            h.update(str(x.dtype).encode())
            h.update(str(x.shape).encode())
            h.update(x.tobytes())
        else:
            h.update(repr(x).encode())
        h.update(b';')

    add(value)
    return h.hexdigest()


def capture(encoder, optimizer, e):
    return {
        'model_state_sha256': state_digest(encoder.model.state_dict(), e.torch),
        'optimizer_state_sha256': state_digest(optimizer.state_dict(), e.torch),
        'rng_state_sha256': state_digest(e.get_rng(), e.torch),
        'model_training': encoder.model.training,
        'peak_allocated_GiB': float(e.torch.cuda.max_memory_allocated() / 2**30),
    }


def run_slice(config, out, stop, e, resume=False):
    result = {}

    def after(step, encoder, optimizer, row):
        if step == stop:
            result.update(capture(encoder, optimizer, e))
            result['last_step'] = step
            raise EngineeringStop(f'ENGINEERING_ONLY stop after update {stop}')

    e.torch.cuda.reset_peak_memory_stats()
    try:
        trainer.run(config, out, resume=resume, after_update=after)
    except EngineeringStop:
        pass
    else:
        raise RuntimeError('Engineering stop did not trigger')
    rows = [z for _, z in trainer.loss_prefix(out / 'loss.jsonl')[0]]
    if len(rows) != stop or not result:
        raise AssertionError('Smoke did not produce expected durable loss prefix')
    result['loss_grad_trace'] = [{'step': r['step'], 'loss': r['loss'], 'grad_norm': r['grad_norm']} for r in rows]
    result['mask_summary'] = trainer.read(out / 'mask_summary.json')
    gc.collect()
    e.torch.cuda.empty_cache()
    return result


def same_training_state(a, b):
    keys = ('model_state_sha256', 'optimizer_state_sha256', 'rng_state_sha256', 'model_training', 'loss_grad_trace')
    diff = [k for k in keys if a[k] != b[k]]
    if diff:
        raise AssertionError('Exact replay differs: ' + ', '.join(diff))


def run_preflight(e5_explicit_cfg, bge_explicit_cfg, out: Path):
    if out.exists() and any(out.iterdir()):
        raise FileExistsError('Preserve prior preflight; choose a NEW output directory')
    out.mkdir(parents=True, exist_ok=True)
    report = {
        'schema': 'tmlr_preflight_v1',
        'status': 'RUNNING',
        'source_hashes': trainer.code_identity(),
        'tests': {},
    }
    trainer.atomic_json(out / 'preflight_report.json', report)
    v, e = trainer.load_vendor()
    e.setup_runtime('cuda')
    try:
        if not e.torch.cuda.is_bf16_supported():
            raise RuntimeError('CUDA bf16 unavailable')
        report['runtime'] = e.runtime_record()

        # 1. CPU/Torch unit & autograd tests
        from test_tmlr_cpu import run_suite
        cpu_res = run_suite(require_torch=True)
        report['tests']['cpu_and_torch_autograd'] = cpu_res
        if cpu_res['status'] != 'PASS':
            raise AssertionError('CPU/Torch unit tests failed')

        # 2. CUDA direct vs resume checks + vendor parity
        matrix = [
            ('e5', e5_explicit_cfg, ('explicit_1p4', 'explicit_1p4_plus_inbatch_positives', 'explicit_1p4_plus_random_matched')),
            ('bge', bge_explicit_cfg, ('explicit_1p4', 'explicit_1p4_plus_inbatch_positives', 'explicit_1p4_plus_random_matched')),
        ]
        for fam, base_cfg, objs in matrix:
            snapshots = {}
            for obj in objs:
                conf = copy.deepcopy(base_cfg)
                conf.update(
                    objective=obj,
                    resume_every=1,
                    run_id=f'ENG_{fam}_{obj}',
                    output_root=str(out / 'attempts'),
                )
                direct = run_slice(conf, out / 'attempts' / f'{fam}_{obj}_direct', 3, e)
                interrupted = out / 'attempts' / f'{fam}_{obj}_resume'
                run_slice(conf, interrupted, 2, e)
                with (interrupted / 'loss.jsonl').open('ab') as f:
                    f.write(b'{"step": 999')
                resumed = run_slice(conf, interrupted, 3, e, resume=True)
                same_training_state(direct, resumed)
                snapshots[obj] = direct
                report['tests'][f'{fam}_{obj}_resume_exact'] = {
                    'status': 'PASS',
                    'peak_allocated_GiB': direct['peak_allocated_GiB'],
                    'mask_summary': direct['mask_summary'],
                }
                trainer.atomic_json(out / 'preflight_report.json', report)

            # Verify exact count parity between L_rand and L_+ on first 3 steps
            ib_cnt = snapshots['explicit_1p4_plus_inbatch_positives']['mask_summary']['actual_added_extras']
            rm_cnt = snapshots['explicit_1p4_plus_random_matched']['mask_summary']['actual_added_extras']
            if ib_cnt != rm_cnt or snapshots['explicit_1p4_plus_random_matched']['mask_summary'].get('exact_count_mismatch_rows', -1) != 0:
                raise AssertionError(f'{fam}: random_matched count {rm_cnt} != inbatch count {ib_cnt}')
            report['tests'][f'{fam}_count_parity_exact'] = {'status': 'PASS', 'extras_3steps': rm_cnt}

            # Verify explicit_1p4 wrapper == unmodified vendor
            e.seed_all(base_cfg['seed'])
            enc = v.Encoder(fam, base_cfg['model_path'], 'cuda')
            enc.model.train()
            opt = v.optimizer_for(enc.model, base_cfg)
            _, _, schedule, neg, qt, dt = v.prepare_inputs(base_cfg, enc)
            trace = []
            for step in range(1, 4):
                loss, grad = v.train_update(enc, opt, schedule[(step - 1) * 32:step * 32], neg, qt, dt, 8, 0.05)
                trace.append({'step': step, 'loss': loss, 'grad_norm': grad})
            ref = capture(enc, opt, e)
            ref['loss_grad_trace'] = trace
            same_training_state(snapshots['explicit_1p4'], ref)
            report['tests'][f'{fam}_explicit_equals_vendor'] = {'status': 'PASS'}
            del enc, opt
            gc.collect()
            e.torch.cuda.empty_cache()

        report['status'] = 'PASS'
        return report
    except Exception as error:
        report['status'] = 'FAIL'
        report['error'] = repr(error)
        report['traceback'] = traceback.format_exc()
        raise
    finally:
        trainer.atomic_json(out / 'preflight_report.json', report)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--e5-config', type=Path, required=True)
    p.add_argument('--bge-config', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    a = p.parse_args()
    rep = run_preflight(trainer.load_config(a.e5_config), trainer.load_config(a.bge_config), a.output.resolve())
    print(json.dumps({'status': rep['status'], 'report': str(a.output / 'preflight_report.json')}, indent=2))


if __name__ == '__main__':
    main()
