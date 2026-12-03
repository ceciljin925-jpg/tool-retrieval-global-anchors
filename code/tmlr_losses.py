"""Auditable bf16 training updates for L_+ (in-batch positives) and L_rand (count-matched random pool).

Torch is imported lazily so CPU mask/math unit tests run with standard library only.
Gradients flow intact through all extra candidate vectors (no detach).
"""
from __future__ import annotations

import math
from tmlr_mask_core import plan_inbatch_microbatch


def append_inbatch_logits(q, d, base_logits, plan, temperature):
    import torch
    b = q.shape[0]
    if d.shape[:2] != (b, 5) or plan['microbatch_size'] != b:
        raise ValueError('Expected original B x 5 candidates and matching in-batch plan')
    if b == 1 or not any(any(a['eligible']) for a in plan['anchors']):
        return base_logits
    source = torch.tensor([a['source_rows'] for a in plan['anchors']], dtype=torch.long, device=q.device)
    allowed = torch.tensor([a['eligible'] for a in plan['anchors']], dtype=torch.bool, device=q.device)
    extra = (q[:, None, :] * d[:, 0, :][source]).sum(-1) / temperature
    return torch.cat((base_logits, extra.masked_fill(~allowed, float('-inf'))), dim=1)


def append_random_matched_logits(q, d_extra, base_logits, rand_plan, temperature):
    import torch
    b = q.shape[0]
    if rand_plan['microbatch_size'] != b:
        raise ValueError('Microbatch size mismatch in random-matched plan')
    if b == 1 or d_extra is None or not any(any(a['eligible']) for a in rand_plan['anchors']):
        return base_logits
    if d_extra.shape[0] != len(rand_plan['pool_tool_ids']):
        raise ValueError('Encoded random pool length mismatch')
    idx = torch.tensor([a['pool_indices'] for a in rand_plan['anchors']], dtype=torch.long, device=q.device)
    allowed = torch.tensor([a['eligible'] for a in rand_plan['anchors']], dtype=torch.bool, device=q.device)
    extra = (q[:, None, :] * d_extra[idx]).sum(-1) / temperature
    return torch.cat((base_logits, extra.masked_fill(~allowed, float('-inf'))), dim=1)


def update_inbatch(encoder, optimizer, batch, negatives, qtokens, dtokens,
                   microbatch, temperature, known, forbidden, signatures,
                   expected_plans=None):
    """Exact original forward order + masked other-row positives (identical to BRIDGE_2X2_V1)."""
    import torch
    model, tok, device = encoder.model, encoder.tokenizer, encoder.device
    optimizer.zero_grad(set_to_none=True)
    weighted = 0.0
    for micro_index, a in enumerate(range(0, len(batch), microbatch)):
        mb = batch[a:a + microbatch]
        plan = plan_inbatch_microbatch(mb, negatives, known, forbidden, signatures)
        if expected_plans is not None and plan != expected_plans[micro_index]['plan']:
            raise RuntimeError('Consumed in-batch mask differs from frozen microbatch plan')
        qs = tok.pad([qtokens[s['query_id']] for s in mb], padding=True, return_tensors='pt').to(device)
        ids = [tid for s in mb for tid in [s['positive']] + negatives[s['query_id']]]
        ds = tok.pad([dtokens[tid] for tid in ids], padding=True, return_tensors='pt').to(device)
        with torch.autocast('cuda', dtype=torch.bfloat16):
            q = encoder.pool(qs)
            d = encoder.pool(ds).view(len(mb), 5, -1)
            logits = (q[:, None, :] * d).sum(-1) / temperature
            logits = append_inbatch_logits(q, d, logits, plan, temperature)
            loss = torch.nn.functional.cross_entropy(logits, torch.zeros(len(mb), dtype=torch.long, device=device))
        if not torch.isfinite(loss):
            raise RuntimeError('Nonfinite loss')
        (loss * len(mb) / len(batch)).backward()
        weighted += loss.item() * len(mb) / len(batch)
    grad = float(torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0))
    if not math.isfinite(grad):
        raise RuntimeError('Nonfinite gradient norm')
    optimizer.step()
    return weighted, grad


def update_random_matched(encoder, optimizer, batch, negatives, qtokens, dtokens,
                          microbatch, temperature, expected_plans):
    """Exact original forward order + microbatch-shared count-matched random catalog pool (gradients intact)."""
    import torch
    model, tok, device = encoder.model, encoder.tokenizer, encoder.device
    optimizer.zero_grad(set_to_none=True)
    weighted = 0.0
    for micro_index, a in enumerate(range(0, len(batch), microbatch)):
        mb = batch[a:a + microbatch]
        rand_plan = expected_plans[micro_index]['plan']
        if [x['query_id'] for x in rand_plan['anchors']] != [s['query_id'] for s in mb]:
            raise RuntimeError('Random-matched plan query alignment mismatch')
        qs = tok.pad([qtokens[s['query_id']] for s in mb], padding=True, return_tensors='pt').to(device)
        ids = [tid for s in mb for tid in [s['positive']] + negatives[s['query_id']]]
        ds = tok.pad([dtokens[tid] for tid in ids], padding=True, return_tensors='pt').to(device)
        pool_ids = rand_plan['pool_tool_ids']
        ds_extra = tok.pad([dtokens[tid] for tid in pool_ids], padding=True, return_tensors='pt').to(device) if pool_ids else None
        with torch.autocast('cuda', dtype=torch.bfloat16):
            q = encoder.pool(qs)
            d = encoder.pool(ds).view(len(mb), 5, -1)
            d_extra = encoder.pool(ds_extra) if ds_extra is not None else None
            logits = (q[:, None, :] * d).sum(-1) / temperature
            logits = append_random_matched_logits(q, d_extra, logits, rand_plan, temperature)
            loss = torch.nn.functional.cross_entropy(logits, torch.zeros(len(mb), dtype=torch.long, device=device))
        if not torch.isfinite(loss):
            raise RuntimeError('Nonfinite loss')
        (loss * len(mb) / len(batch)).backward()
        weighted += loss.item() * len(mb) / len(batch)
    grad = float(torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0))
    if not math.isfinite(grad):
        raise RuntimeError('Nonfinite gradient norm')
    optimizer.step()
    return weighted, grad
