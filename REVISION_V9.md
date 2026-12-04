# V9 patch — soundness and resource validation

Base: `265ed0508332cdc099c2512c3cee94b1f3e4f7f8` (`blockchain_paper-main(4).zip`). Extract this patch into the existing repository root, replacing files of the same name. No deletions are needed. The mathematical solver, threshold merge, Rust VM fixture code, baseline algorithms, and original campaign are unchanged.

## Local verification

- Python unit tests: 21 discovered, 20 passed, 1 skipped (real Rust/CKB integration requires the toolchain).
- Synthetic quick campaign: completed end to end; 185 policy checks, 13,728 routing cases (1,562 at the root), 228 independent budget/round comparisons, 8 minimax comparisons. Original campaign and independent audit agree on all 80 comparison cost pairs in this smoke run.
- Audit-only CLI: completed with a temporary synthetic CSV fixture to test CSV ingestion, hashes, audit exports and figures. This fixture is NOT included and is NOT a measured result.
- The initial smoke run exposed an audit exporter argument error, corrected before the successful final run.
- Real CKB-VM cycle measurements and external source-paper fidelity were not revalidated. No new measured empirical result is asserted. The structural auditor checks modeled paths/resources, not cryptographic security of the full protocol.

Run `python -m unittest discover -s tests -v`, then `python run.py --mode audit --measurements PATH_TO_EXISTING_MEASUREMENTS --out revision_v9` (replace the path, use the original span/arity). The result archive is generated automatically. To reproduce the complete campaign instead, run `python run.py --mode real --out results_v9` with the existing toolchain and dependencies.
