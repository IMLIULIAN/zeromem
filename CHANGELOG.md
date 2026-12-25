# Changelog

All notable changes to **ZeroMem（零忆）** (`zeromem` / `v2mem`) are documented in this file.

## [0.2.3] - 2026-12-24

### Upgraded
- **Default Specialist Model Upgraded to `ZeroMem-Core-4B` (`v2mem/ollama.py`, `v2mem/cli.py`, `pyproject.toml`)**:
  - Updated default weights (`HF_REPO_ID = "IMLIULIAN/zeromem-core-4b"`, ModelScope mirror, and verified SHA-256 checksums) to **`ZeroMem-Core-4B`** (`zeromem-core-4b-Q8_0.gguf` and `zeromem-core-4b-imatrix-Q4_K_M.gguf`), 100% compatible with the V2 dual-task JSON protocol.
  - Preserved full backward compatibility: `OllamaClient.resolve_model()` prioritizes `zeromem-core:4b*` when installed, seamlessly reuses already-resident compatible models to prevent VRAM churn, and automatically falls back to existing `Qwen3.5-4B-Memory-V2` installations without breaking old environments.
- **Verified 52k-Char End-to-End Upgrade (`L3-FIX` & `L3-FIX-FO`, 71 Docs × 12 Qs, `deepseek-flash`)**:
  - Chinese same-language fact ratio jumped from `22.3% (82/368)` to **`100.0% (300/300)`**, shrinking indexed fact text by **`-75.8%`** (`114,185 -> 27,617` chars, `53.2%` of raw corpus vs. `219.8%` bloat).
  - Full-DB combined error rate (deterministic rules ∪ independent judge) dropped from `6.79% (25/368)` to **`5.00% (15/300)`** (`value_error: 2 -> 0`, `ungrounded: 14 -> 5`, `0` plaintext secret leaks).
  - Rendered context fell `-25.2%` (`1,919.6 -> 1,436.0` chars) on `L3-FIX` (`1,429.8` avg tok, `-95.5%` vs. full-context) and `-38.9%` (`1,407.1 -> 859.8` chars) on `L3-FIX-FO` (`1,090.0` avg tok, `-96.6%` vs. full-context—beating unredacted raw-segment FTS5 `L0` at `1,149.9` tok) while preserving `11/12` accuracy.

## [0.2.2] - 2026-12-01

### Added
- **Opt-In Auto-Update Prompt & One-Click Upgrade (`v2mem/updater.py`, `v2mem/hud.py`, `v2mem/cli.py`)**:
  - Added silent 12h-throttled GitHub Release checks (zero third-party dependencies, strict `X.Y.Z` SemVer validation, never delays startup or prints to `zmem mcp` stdio; opt out via UI toggle, `zmem update --no-auto-check`, or `ZEROMEM_NO_UPDATE_CHECK=1`).
  - `zmem-hud` now shows a dark-slate prompt dialog (**立即更新** / **下次再说** with 24h snooze persisted in `~/.zeromem/update_state.json`) and supports one-click restart after upgrade; added right-click `"检查更新"` menu entry.
  - Added `zmem update [--check] [--yes] [--version X.Y.Z] [--no-auto-check | --enable-auto-check]`: upgrades standard pip installs via `python -m pip install --upgrade --no-deps <official tag tarball>` and fast-forwards clean git checkouts via `git pull --ff-only` (refuses to overwrite dirty git trees).

### Improved
- **Hardened Extraction Contract (`v2mem/contracts.py`)**:
  - Unified `FACT_EXTRACTION_SYSTEM` with `@imliulian/dsh-zeromem@0.2.3`: enforces same-language Simplified Chinese facts for Chinese/mixed sources, requires non-empty grounded `entities` (`1-6` named projects, tools, organizations, people, products, or technical terms explicitly present in the source), forbids external prior acronym expansion, preserves bare counts/metrics and multi-point capabilities/use cases, and forbids `| Involving:` metadata tails.
  - Added deterministic `| Involving:` tail stripping in `guard_fact` and trailing sentence-punctuation tolerance in `is_evidence_verbatim_in_fact` while keeping `FACT_ADMISSION_SYSTEM` 100% pure native SFT English.
- **Verbatim Evidence Folding in Read-Only Markdown Export (`v2mem/portability.py`, `v2mem/memory.py`, `v2mem/cli.py`)**:
  - `export_markdown` and `zmem export --md` now default to `fold_verbatim=True`, replacing verbatim duplicate `原文证据` quotes with `*（与上方事实正文一致）*` while preserving segment ID / speaker role traceability and returning `fold_verbatim` + `verbatim_evidence_folded` counts.
  - Added `--no-fold-verbatim` CLI flag and `fold_verbatim=False` SDK option to expand full evidence quotes on demand.

## [0.2.1] - 2026-11-27

### Improved
- **Pure Native Pre-Write Admission + Gated Standalone Supersession (`contracts.py`, `memory.py`)**:
  - Restored `_admit_window` to the 100% pure native 3-field `FACT_ADMISSION_SYSTEM` contract (eliminating out-of-distribution `prior_facts` / 4-field JSON Schema pollution during admission).
  - Extracted supersession linking into a lightweight gated standalone pass (`FACT_SUPERSESSION_SYSTEM` + `build_supersession_schema`, `num_predict=128`), triggered only for admitted & guarded facts containing explicit state-change/migration cues (`has_supersession_cue`) and passing size-independent token-overlap and boilerplate-echo filters (`FACT_ADMISSION_SUPERSEDE_ADDENDUM` retained for compatibility).
- **No-Op Revision Guard (`is_noop_revision`)**:
  - Intercepts `decision == "revise"` responses whose replacement is empty or materially identical to the original candidate (ignoring whitespace, casing, or trailing `| Involving:` tags) and routes them into `hold` isolation instead of persisting stale/polluted candidates.
- **Recall Evidence Deduplication & Verbatim Folding (`deduplicate_recall_evidence`, `format_recall_context`)**:
  - Deduplicates shared `(doc_id, seg_id)` evidence segments across returned hits and folds segments already contained verbatim in the fact text into compact segment references across SDK (`format_recall_context`), MCP (`memory_recall`), and CLI (`zmem search`) rendering layers—while keeping underlying `RecallHit.evidence` lossless.

### Verified (52k-Char Ablation Re-Benchmark, `L3 v0.2.0 -> L3-FIX v0.2.1`)
- Schema and cross-runtime invariants unchanged: `schema_version = 1`, `SCHEMA_SIG = 42e7ab99494de6a6b4e88eb2`, `APP_FORMAT_ID = 0x494D4C4C` (100% interoperable with `@imliulian/dsh-zeromem@0.2.1`).
- Deterministic rule defect rate: `1.07% (4/373) -> 0.00% (0/368)`; prior template leaks: `4/6 -> 0/0`; full-DB combined error rate (rule ∪ judge across 560 unique facts): `8.31% -> 6.79%` (`-29.6%` vs L1).
- Supersession edges: `12 (0 TP / 12 FP) -> 3 (including core TP sig_05 -> sig_02, FP -83.3%)`, lifting Top-1 hit rate on answerable questions from `9/10 (90%)` to `10/10 (100%)` with only `5/71` docs triggering the gated pass.
- Context chars fell on `12/12` questions (`2,313.4 -> 1,919.6 ch`, `-17.0%`), reducing single-step cloud input tokens by `-13.9%` (`1,742.1 -> 1,499.5 tok`, `-94.6%` vs full-context stuffing across all 12 questions at `¥0` cloud write cost) and average local search latency from `4.63 ms` to `3.73 ms`.

## [0.2.0] - 2026-11-26

### Added
- **Timeline Evolution & Event-Time Filtering**: Added same-DB `fact_supersessions` edge table, `occurred_from` / `occurred_to` / `include_superseded` recall filtering, active-first ranking, and conservative single-date grounding backfill.
- **Read-Only Markdown Export & SQLite Online Backup (`portability.py`)**: Added `zmem export --md` (`mode=ro`, `PRAGMA query_only=ON`, stdout / single file / Obsidian per-namespace directory) and `zmem backup` (SQLite Online Backup API flattened to `journal_mode=DELETE` with `integrity_check` and optional `.sha256`).
- **Memory Governance (`expiry.py`, `governance.py`, `audit.py`, `trace.py`)**: Added `until:YYYY-MM-DD` expiry demotion, adaptive `2–8` relative-score gating, fail-closed retraction ledger, lossless soft-eviction with canonical SHA-256 restore, rule-vs-memory audit, and opt-in body-free recall trace summaries.
- **Attribution & Disambiguation (`NOTICE`, `README.md`, `README_EN.md`)**: Documented Vectorize Hindsight (MIT) schema lineage compatibility and disambiguation from `arXiv:2607.29377` (*Zero-Mem*).
