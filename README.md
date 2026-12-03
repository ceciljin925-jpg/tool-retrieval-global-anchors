# Static Hard Negatives Need Global Anchors: A Controlled Study of Small-Encoder Tool Retrieval

Official code, pre-specified protocol manifests, verification logs, and derived evaluation summaries accompanying the preprint:

> **Static Hard Negatives Need Global Anchors: A Controlled Study of Small-Encoder Tool Retrieval**  
> Jingtao Jin, Baha Ihnaini  
> Department of Computer Science, Wenzhou-Kean University

---

## Overview

Under a controlled low-memory small-encoder setup with an explicit one-positive, four-negative cross-entropy loss ($L_0$), static mined hard negatives (BM25, dense-static, and mixed) consistently trail uniform random sampling on large tool catalogs and push 33M-parameter bi-encoders (`E5-small-v2` and `BGE-small-en-v1.5`) **5.4–16.3 percentage points (pp) below their own untuned pretrained checkpoints** on unseen Model Context Protocol (MCP) catalogs.

To isolate what in-batch negatives contribute when rescuing static BM25, this repository provides the complete implementation and audit trail for our **pre-specified $2 \times 3 \times 2 \times 5$ factorial study (60 locked models, 420 evaluations across 7 benchmarks)** comparing:

- **$L_0$**: Explicit $1+4$ cross-entropy (5 candidates per query).
- **$L_+$**: Explicit $1+4$ plus up to 7 masked in-batch positives from other rows of the same microbatch (mean $+6.99$ candidates).
- **$L_{\mathrm{rand}}$**: Explicit $1+4$ plus a row-wise count-matched uniform random catalog pool encoded with gradients intact and identical six-level masking (**0 count mismatches across 400,000 exposures**).

### Headline Findings

- **Global anchors explain most of the rescue:** On Toucan MCP (1,799 queries, 2,043 tools) and LiveMCPBench (67 human-annotated tasks, 525 tools)—both audited for zero query or tool-name overlap with ToolRet—$L_{\mathrm{rand}}$ reproduces **84–99%** of $L_+$'s large-catalog BM25 recovery (and **81.9–99.1%** across all six encoder–large-catalog pairs, positive in **5/5 paired seeds**).
- **Equivalence & in-distribution nuance:** On Toucan MCP, 90% five-seed intervals for $B(L_+ - L_{\mathrm{rand}})$ lie within $\pm 2$ pp (`[-1.55, +1.75]` pp for E5; `[-1.15, +1.79]` pp for BGE). On in-distribution ToolRet, $L_+$ retains a small ~1 pp edge (`[-0.26, +1.89]` pp for E5; `[+0.11, +1.91]` pp for BGE).
- **Geometric mechanism:** Across all 60 checkpoints, $L_0$ BM25 preserves positive cosine alignment while narrowing intruder margins, concentrating top-5 retrieval on hub tools, and inflating mean first-gold rank; both $L_+$ and $L_{\mathrm{rand}}$ reverse these distortions.
- **Random remains strongest:** Uniform random negative sampling keeps the highest five-seed mean across all 24 core `(benchmark, encoder, objective)` cells (**23/24 cells positive in 5/5 paired seeds**).

---

## Repository Structure

```text
.
├── code/                       # Training, masking, loss, preflight, evaluation, and geometry audit scripts
│   ├── test_tmlr_cpu.py        # Deterministic masking, count-parity, and loss unit tests (CPU)
│   ├── tmlr_train.py           # Controlled fine-tuning entrypoint (L0, L+, Lrand)
│   ├── tmlr_losses.py          # Contrastive loss definitions
│   ├── tmlr_mask_core.py       # Six-level exclusion mask & row-wise count-matched random pool
│   ├── tmlr_gpu_preflight.py   # 11-check autograd, resume-exactness, and parity preflight suite
│   ├── tmlr_evaluate.py        # Full-catalog / menu retrieval evaluation
│   ├── tmlr_analyze.py         # Dual uncertainty (dependency-group bootstrap + 5-seed Student-t)
│   ├── verify_geometry_diagnostics.py  # Recomputes Table 7 geometry, hubness, and rank metrics
│   └── vendor/                 # Frozen encoder, training, and evaluation modules
├── protocol/                   # SHA-256-sealed Stage 3 protocol (2026-11-26)
│   ├── STAGE3_PROTOCOL_20261126_EN.md          # English protocol specification & seal documentation
│   ├── STAGE3_PROTOCOL_20261126_ORIGINAL_ZH.txt # Verbatim 2026-11-26 protocol (SHA-256 matched)
│   └── PACKAGE_MANIFEST_20261126.json          # Pre-execution SHA-256 manifest
├── manifests/                  # Frozen experiment plan, preflight report, model commits, pip freeze
├── provenance/                 # Zero-leakage MCP benchmark manifests & evaluation specs
├── verification/               # Local CPU test log & static 400,000-row count-parity verification
├── results/                    # Complete 60-model cell means, contrasts, per-seed deltas, baselines
├── derived_results/            # Per-seed retrieval-space geometry diagnostics (188 rows)
├── manuscript_scripts/         # Vector figure generation script (Figures 1–5 and A1–A4)
└── CHECKSUMS_SHA256.txt        # SHA-256 digests of all tracked repository files
```

---

## Frozen Upstream Artifacts

| Artifact | License | Frozen Revision |
| :--- | :--- | :--- |
| `intfloat/e5-small-v2` | MIT | `ffb93f3bd4047442299a41ebb6fa998a38507c52` |
| `BAAI/bge-small-en-v1.5` | MIT | `5c38ec7c405ec4b44b94cc5a9bb96e735b38267a` |
| `Qwen/Qwen3-Embedding-0.6B` | Apache-2.0 | `97b0c614be4d77ee51c0cef4e5f07c00f9eb65b3` |
| `Agent-Ark/Toucan-1.5M` | Apache-2.0 | `0df3cf37f2abefb380370cfb02eabea2a35ae782` |
| `icip-cas/LiveMCPBench` | Apache-2.0 | `36a51a1065dda49c1e503b87edf33a1e0b331a74` |

---

## Quick Verification (CPU)

1. **Run deterministic masking, count-parity, and loss unit tests** (Python 3.12+, PyTorch):
   ```bash
   python code/test_tmlr_cpu.py
   ```
2. **Verify the 2026-11-26 Stage 3 protocol SHA-256 seal:**
   ```bash
   sha256sum protocol/STAGE3_PROTOCOL_20261126_ORIGINAL_ZH.txt
   # Expected: 0538542fd6e7ddf478dba5b455651456de6cd39a0316ac924f24efe7e789c1b7
   # Matches "01_TMLR固定实验协议与结果分支.txt" in protocol/PACKAGE_MANIFEST_20261126.json
   ```
3. **Inspect all reported tables and intervals directly from CSV:**
   - `results/cells_all_datasets.csv`: 5-seed cell means, SDs, and per-seed values across all 7 benchmarks.
   - `results/contrasts_all_datasets.csv`: 5,000-draw dependency-group bootstrap 95% CIs, 5-seed Student-$t$ CIs, LOSO ranges, and seed sign counts.
   - `results/per_seed_contrasts.csv`: Individual paired seed contrasts (seeds 42–46).
   - `derived_results/geometry_diagnostics_per_seed.csv`: Per-seed $\exp(H)$, Hub10, Gold/Neg1 cosine margin, and mean first-gold rank across all 60 checkpoints and untuned MCP baselines.

> **Note on large binary artifacts:** Multi-gigabyte model checkpoints and raw per-query `predictions.json` archives are tracked via SHA-256 manifests (`manifests/STUDY_COMPLETE.json` and `protocol/PACKAGE_MANIFEST_20261126.json`) rather than committed directly to Git.

---

## Citation

```bibtex
@article{jin2026globalanchors,
  title   = {Static Hard Negatives Need Global Anchors: A Controlled Study of Small-Encoder Tool Retrieval},
  author  = {Jin, Jingtao and Ihnaini, Baha},
  year    = {2026},
  note    = {Preprint}
}
```

## License

Code and analysis scripts in this repository are released under the [MIT License](LICENSE). Upstream pretrained models and evaluation benchmarks retain their original licenses listed above.
