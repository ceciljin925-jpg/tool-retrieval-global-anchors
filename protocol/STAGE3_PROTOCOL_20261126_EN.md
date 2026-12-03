# Stage 3 Pre-Specified Factorial Protocol (Sealed 2026-11-26)

This document is the English companion to the byte-exact original protocol sealed on **2026-11-26** (`STAGE3_PROTOCOL_20261126_ORIGINAL_ZH.txt`, SHA-256 `0538542fd6e7ddf478dba5b455651456de6cd39a0316ac924f24efe7e789c1b7`) and recorded in `PACKAGE_MANIFEST_20261126.json` prior to training the 40 new Stage 3 models or scoring either unseen Model Context Protocol (MCP) benchmark.

> **Transparency note:** Because this protocol was sealed locally via SHA-256 manifests (`PACKAGE_MANIFEST_20261126.json` and the 2026-11-26 dispatch archive SHA-256 `c24359cb98ea72a327164be8afdaeea2df8ff6ea3f41d4c70be60b90fb2aa481`) rather than registered on an external public registry (such as OSF or AsPredicted), the accompanying paper refers to it as **pre-specified** rather than **pre-registered** (Section 4.1). The original Chinese protocol file is preserved verbatim so its SHA-256 digest matches `PACKAGE_MANIFEST_20261126.json` byte-for-byte.

## 1. Fixed 2 x 3 x 2 x 5 Factorial Design (60 Locked Models)

- **Encoder families (2):**
  - `e5`: `intfloat/e5-small-v2` (33M, commit `ffb93f3bd4047442299a41ebb6fa998a38507c52`, masked mean pooling)
  - `bge`: `BAAI/bge-small-en-v1.5` (33M, commit `5c38ec7c405ec4b44b94cc5a9bb96e735b38267a`, CLS pooling)
- **Negative sources (2):**
  - `R_ID`: 4 negatives sampled uniformly at random from 41,727 eligible training tool IDs.
  - `B_ID`: 4 negatives sampled uniformly from the frozen BM25 top-50 eligible pool.
- **Contrastive objectives (3, identical schedule, 4 base negatives, lr=2e-5, tau=0.05, 625 updates / 20,000 exposures, microbatch=8, accum=4, AdamW wd=0.01, grad clip=1.0, bf16):**
  1. `explicit_1p4` ($L_0$): 1 positive + 4 explicit negatives (5 candidates).
  2. `explicit_1p4_plus_inbatch_positives` ($L_+$): explicit 1+4 plus up to 7 masked positive tools from other rows in the same microbatch (6-level exclusion mask, no detach).
  3. `explicit_1p4_plus_random_matched` ($L_{\mathrm{rand}}$): explicit 1+4 plus a shared 10-tool uniform random catalog pool per microbatch encoded with gradients intact, applying the identical 6-level exclusion mask and **exact row-wise count parity** $k_i$ matching $L_+$ (verified zero mismatches across all 400,000 exposures in `verification/static_plan_expectations.json`).
- **Paired random seeds (5):** `42, 43, 44, 45, 46`.

## 2. Prospective Unseen MCP Benchmarks (Zero-Leakage Audit Locked Pre-Scoring)

1. **`toucan_mcp_pooled` (primary unseen large catalog):**
   - Source: `Agent-Ark/Toucan-1.5M` (Apache-2.0, commit `0df3cf37f2abefb380370cfb02eabea2a35ae782`, Kimi-K2 single-turn split), deterministically sampled without model filtering (18 windows, offsets `0..255000`, step `15,000`, 100 rows each).
   - Scale: 1,799 queries x 2,043 deduplicated MCP tools x 287 independent MCP server clusters.
   - Zero-leakage audit vs. ToolRet train/test: `0/1,799` exact query overlaps, `0/2,043` full MCP tool-name overlaps (7 short generic descriptions coincided).
2. **`livemcpbench_pooled` (secondary human-annotated MCP catalog):**
   - Source: `icip-cas/LiveMCPBench` (Apache-2.0, commit `36a51a1065dda49c1e503b87edf33a1e0b331a74`).
   - Scale: 67 strictly unambiguous human-annotated multi-step tasks x 525 deployable MCP tools across 69 live servers (48 server-set clusters).
   - Zero-leakage audit vs. ToolRet: `0/67` query overlaps, `0/525` non-empty description overlaps (0.00%).
3. **Five historical/native-menu benchmarks** evaluated symmetrically (`legacy_observed_test`, `bfcl_live_multiple`, `bfcl_multiple`, `bfcl_parallel_multiple`, `toolhop`) plus inference-only reference baselines (CPU BM25, untuned E5-small-v2, untuned BGE-small-en-v1.5, untuned Qwen3-Embedding-0.6B).

## 3. Pre-Specified Interpretive Branches & Stopping Rule

- **Branch 1 (Global uniform anchoring dominates):** $B(L_{\mathrm{rand}} - L_0)$ is strongly positive and closely tracks $B(L_+ - L_0)$, with $B(L_+ - L_{\mathrm{rand}})$ near zero.
- **Branch 2 (Secondary in-batch distribution effect):** $L_{\mathrm{rand}}$ recovers most of BM25 while $L_+$ retains a systematic positive or negative residual shift relative to $L_{\mathrm{rand}}$.
- **Branch 3 (Encoder or regime boundary):** Cross-family (E5 vs. BGE) or catalog-scale (large catalogs vs. compact native menus) heterogeneity reported quantitatively regardless of direction.
- **Stopping rule:** Execute all 60 models, reference baselines, and 7 benchmarks in one locked pass; no post-hoc training extensions, seed pruning, or retuning based on test scores.
