"""CPU & optional Torch autograd unit tests for TMLR_FOLLOWUP_V1.

Runs dependency-free on packaging PC; pass --require-torch on GPU experiment PC to
also verify exact Torch logits & gradient flow for both L_+ and L_rand.
"""
from __future__ import annotations

import argparse
import json
import random
import unittest

from tmlr_mask_core import (
    build_full_plans,
    plan_inbatch_microbatch,
    plan_random_matched_microbatch,
    seed_for_random_matched,
    summarize,
)


def synthetic_fixture():
    # 16 synthetic catalog tools (with one alias pair t02/t03 sharing sig_alias)
    train_tool_ids = [f't{i:02d}' for i in range(40)]
    sigs = {tid: f'sig_{tid}' for tid in train_tool_ids}
    sigs['t03'] = sigs['t02']  # alias pair

    known = {f'q{i}': [f't{i:02d}'] for i in range(8)}
    known['q0'] = ['t00', 't01']  # multi-positive: t01 is also known positive for q0!
    forbidden = {f'q{i}': (['t02'] if i == 0 else []) for i in range(8)}
    # q0's negative list uses t10..t13; row 1 positive is t01 (known positive of q0 -> masked!),
    # row 2 positive is t02 (forbidden of q0 -> masked!), row 3 positive is t03 (forbidden alias of q0 -> masked!)
    negatives = {f'q{i}': [f't{20 + i:02d}', f't{28 + (i % 4):02d}', 't35', 't36'] for i in range(8)}
    batch = [{'query_id': f'q{i}', 'positive': f't{i:02d}', 'epoch': 0} for i in range(8)]
    return batch, negatives, known, forbidden, sigs, train_tool_ids


class TestTmlrMaskAndRandomMatched(unittest.TestCase):
    def test_inbatch_mask_precedence(self):
        batch, neg, known, forb, sigs, _ = synthetic_fixture()
        ib = plan_inbatch_microbatch(batch, neg, known, forb, sigs)
        a0 = ib['anchors'][0]
        # Other rows are 1..7 with positives t01..t07
        # t01 -> known_positive_id; t02 -> forbidden_id; t03 -> forbidden_input_alias; t04..t07 -> eligible
        self.assertEqual(a0['decisions'][:3], ['known_positive_id', 'forbidden_id', 'forbidden_input_alias'])
        self.assertEqual(a0['eligible_count'], 4)

    def test_random_matched_exact_count_and_mask_safety(self):
        batch, neg, known, forb, sigs, tids = synthetic_fixture()
        ib = plan_inbatch_microbatch(batch, neg, known, forb, sigs)
        rng = random.Random(seed_for_random_matched('e5', 'B_ID', 42))
        rm = plan_random_matched_microbatch(batch, neg, known, forb, sigs, ib, tids, rng)
        self.assertEqual(rm['eligible_extras'], ib['eligible_extras'])
        for i, a in enumerate(rm['anchors']):
            self.assertEqual(a['eligible_count'], ib['anchors'][i]['eligible_count'])
            self.assertEqual(sum(a['eligible']), a['eligible_count'])
            # Verify NO selected random tool violates known/forbidden/alias/anchor-5/duplicate rules!
            qid = a['query_id']
            bad_ids = set(known[qid]) | set(forb[qid])
            bad_sigs = {sigs[x] for x in bad_ids | set([batch[i]['positive']] + neg[qid])}
            seen_extra_sigs = set()
            for tid in a['selected_tool_ids']:
                self.assertNotIn(tid, bad_ids)
                self.assertNotIn(sigs[tid], bad_sigs)
                self.assertNotIn(sigs[tid], seen_extra_sigs)
                seen_extra_sigs.add(sigs[tid])

    def test_determinism_and_summary(self):
        batch, neg, known, forb, sigs, tids = synthetic_fixture()
        p1 = build_full_plans(batch, neg, known, forb, sigs, 'explicit_1p4_plus_random_matched', 'bge', 'R_ID', 45, tids, microbatch=8)
        p2 = build_full_plans(batch, neg, known, forb, sigs, 'explicit_1p4_plus_random_matched', 'bge', 'R_ID', 45, tids, microbatch=8)
        self.assertEqual(p1, p2)
        tot, _ = summarize(p1, 'explicit_1p4_plus_random_matched')
        self.assertEqual(tot['exact_count_mismatch_rows'], 0)
        self.assertEqual(tot['actual_added_extras'], tot['eligible_extras'])


def run_torch_checks():
    import torch
    from tmlr_losses import append_inbatch_logits, append_random_matched_logits

    torch.manual_seed(123)
    batch, neg, known, forb, sigs, tids = synthetic_fixture()
    ib = plan_inbatch_microbatch(batch, neg, known, forb, sigs)
    rng = random.Random(seed_for_random_matched('e5', 'B_ID', 42))
    rm = plan_random_matched_microbatch(batch, neg, known, forb, sigs, ib, tids, rng)

    # 1. Check L_+ autograd and exact masked -inf positions
    q = torch.randn(8, 16, requires_grad=True)
    d = torch.randn(8, 5, 16, requires_grad=True)
    base = (q[:, None, :] * d).sum(-1) / 0.05
    logits_ib = append_inbatch_logits(q, d, base, ib, 0.05)
    assert logits_ib.shape == (8, 12)
    assert torch.isneginf(logits_ib[0, 5:8]).all() and torch.isfinite(logits_ib[0, 8:12]).all()
    loss_ib = torch.nn.functional.cross_entropy(logits_ib, torch.zeros(8, dtype=torch.long))
    loss_ib.backward()
    assert q.grad is not None and d.grad is not None and torch.isfinite(d.grad).all()

    # 2. Check L_rand autograd, exact logit match to manual loop, and non-zero grad on d_extra
    q2 = torch.randn(8, 16, requires_grad=True)
    d2 = torch.randn(8, 5, 16, requires_grad=True)
    d_extra = torch.randn(len(rm['pool_tool_ids']), 16, requires_grad=True)
    base2 = (q2[:, None, :] * d2).sum(-1) / 0.05
    logits_rm = append_random_matched_logits(q2, d_extra, base2, rm, 0.05)
    assert logits_rm.shape == (8, 12)
    # Row-by-row exact reference cross-entropy comparison
    ref_losses = []
    for i, a in enumerate(rm['anchors']):
        sel = [d_extra[pidx] for pidx, ok in zip(a['pool_indices'], a['eligible']) if ok]
        cands = torch.cat([d2[i], torch.stack(sel, dim=0)], dim=0) if sel else d2[i]
        row_logits = (q2[i:i + 1] * cands).sum(-1) / 0.05
        ref_losses.append(torch.nn.functional.cross_entropy(row_logits.unsqueeze(0), torch.zeros(1, dtype=torch.long)))
    ref_loss = torch.stack(ref_losses).mean()
    loss_rm = torch.nn.functional.cross_entropy(logits_rm, torch.zeros(8, dtype=torch.long))
    assert float((loss_rm - ref_loss).abs()) < 1e-6, f'Loss mismatch: {loss_rm.item()} vs {ref_loss.item()}'
    loss_rm.backward()
    assert d_extra.grad is not None and float(d_extra.grad.abs().sum()) > 0.0
    return {'torch_version': torch.__version__, 'inbatch_autograd': 'PASS', 'random_matched_exact_loss_and_autograd': 'PASS'}


def run_suite(require_torch=False):
    suite = unittest.defaultTestLoader.loadTestsFromTestCase(TestTmlrMaskAndRandomMatched)
    res = unittest.TextTestRunner(verbosity=2).run(suite)
    if not res.wasSuccessful():
        return {'status': 'FAIL', 'tests_run': res.testsRun}
    out = {'status': 'PASS', 'tests_run': res.testsRun, 'torch_checked': False}
    if require_torch:
        out['torch'] = run_torch_checks()
        out['torch_checked'] = True
    return out


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--require-torch', action='store_true')
    args = p.parse_args()
    report = run_suite(require_torch=args.require_torch)
    print(json.dumps(report, indent=2))
    if report['status'] != 'PASS':
        raise SystemExit(1)
