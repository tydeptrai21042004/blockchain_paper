# Pareto-DPS — exact dispute-policy synthesis

The V8 project retains the V7 mathematical core and replaces the measurement and execution infrastructure. It retains one research proposal, mechanism ablations, recent literature-based baselines, independent validation routines and a single experiment entry point. No old campaign, patch archive, previous generated result, or obsolete implementation is needed.

## Requirements

Linux or Kaggle CPU; Python 3.10+, Rust stable, `riscv64imac-unknown-none-elf`, `ckb-debugger` 1.1.1, and internet access for the public datasets and dependencies. The repository generates Rust vectors from trained models; it does not ship generated model weights, downloaded datasets or historical results.

```bash
python -m pip install -r requirements.txt
rustup toolchain install stable --profile minimal
rustup default stable
rustup target add riscv64imac-unknown-none-elf
cargo install ckb-debugger --version 1.1.1 --locked
python -m unittest discover -s tests -v
python run.py --mode real --out results
```

The default real campaign trains one LeNet-shaped network per dataset for 3 epochs with seed 42; evaluates floating-point and integer prediction accuracy over the complete official 10,000-image test split; selects ten test inputs per dataset, one per class in deterministic class order; measures all 42 intervals of span 1–4 for each of the 20 traces (840 terminal measurements), and all 231 subsets of 1–3 interior checkpoints in a 13-checkpoint Merkle tree padded to 16 leaves. Query costs are measured once on the first real trace and shared across all traces. `--span 8` increases terminal coverage to 68 intervals per trace. `--samples 3` reduces the real campaign to six traces; `--epochs 5` increases training. No GPU is required. Do not claim performance or runtime until the real run completes. Actual cycles depend on the compiler and CKB version.

Quick **synthetic-only** software check (no CKB tools or downloads):

```bash
python run.py --mode synthetic --quick --out smoke
```

A complete run writes `<out>_complete.zip`; any failed run writes `<out>_partial.zip` and exits with an error. Output directories must be empty. Real mode never silently falls back to generated inputs or guessed costs. `KAGGLE_ONE_CELL.py` is the clone-to-run script (replace your GitHub repository contents first). Set Internet on, Accelerator None. The Kaggle runner uses the official checksum-verified CKB Debugger 1.1.1 release binary first and only attempts a source build if it cannot run the release binary. No unconditional apt-get installation is used. The actual Rust compiler version is recorded; set PDS_RUST_TOOLCHAIN to an exact rustup version to reproduce a successful toolchain.

## Public datasets and limitations

- MNIST: original dataset via the OSSCI mirror, [original LeNet/MNIST paper](https://doi.org/10.1109/5.726791).
- Fashion-MNIST: [official Zalando repository](https://github.com/zalandoresearch/fashion-mnist), [dataset paper](https://doi.org/10.48550/arXiv.1708.07747).
- All four official IDX gzip files per dataset are MD5 checked and SHA-256 recorded. The cited DOIs identify papers, not separately minted dataset DOI records.
- Models are trained locally on official training splits, with deterministic test selection. They are not downloaded official pretrained weights. The integer network uses signed int8 weights, signed int32 biases, fixed activation scale 128, per-layer power-of-two weight scales, arithmetic right shift and int16 saturation. Python and CKB verify each selected interval against the exact integer checkpoint. Float64 tensor arithmetic is used for host integer evaluation, with sums far below the exact integer range of float64; the independent Python integer replay cross-checks the exported sample logits.
- These are official public datasets with a custom CKB verification workload, **not** an official MLPerf Tiny, PolyBench or end-to-end blockchain benchmark. The benchmark measures native integer replay/checkpoint comparison and separately in-memory Merkle digest authentication on a representative real trace, with each digest committed to checkpoint index, length and signed 32-bit state values. It excludes transaction submission, proof/witness decoding, actual state hashing, network latency, and bonds. Query-cycle calibration is not a proof of end-to-end on-chain performance. The measured sample count is not the number of independent datasets. Synthetic cases are for mathematical validation and complexity only.

## Methods

| Role | Method | Definition |
|---|---|---|
| Proposal | Pareto-DPS | Exact threshold-sweep maximum/sum DP, adaptive cuts, arity and terminal intervals |
| Ablation | No Pareto (scalar) | Same action space, minimize worst-case only; ties: settlement, smaller depth, action ID |
| Ablation | Binary only | Same DP, one checkpoint per query |
| Ablation | Atomic stop | Same DP, terminal intervals of length one only |
| Ablation | Fixed midpoint | Binary midpoint query, adaptive stopping |
| Baseline | Zhuo–Nagarajan ODT (2026) | Published greedy query-selection rule, ordered contiguous hypotheses, atomic termination |
| Baseline | BoLD (2024) | Ordered bisection localization projection, atomic termination |
| Baseline | TAO (2026) | Fixed balanced four-way partition projection, atomic termination |
| Baseline | Bruno–De Prisco–Vaccaro (2026) | Independent equal-outcome/constant-cost special-case DP, atomic termination; depth cap ceil(log2(n))+1 |

See `THEORY_AND_BASELINES.md` for derivations, fidelity limits and citations. Bruno is evaluated only under a separate common constant-binary calibration using the median single-query measured cost; the proposal is reoptimized in exactly that scenario. Never mix this scenario with the measured batch scenario in a table. The other baselines and all main ablations use the same measured admissible action costs. The Cartesian-product composition is an internal regression/complexity oracle, not another proposed method. The independent budget solver and exhaustive enumerator are mathematical checks rather than competitors.

## Output

`results/models/`: learned parameters, quantized parameters, test accuracies, selected test inputs, checksums and dataset references.

`results/measurements/`: actual terminal and batch cycle tables, raw CKB and compiler logs, checkpoint/model fingerprints, query commitment, negative verification logs, generated dependency lockfile. Each trace is compiled once; query cases and terminal intervals are selected by runtime arguments. An additional synthetic preflight binary checks positive and negative VM cases before model training. Negative tests are excluded from cost tables. Successful measurements are cached by exact ELF and debugger SHA-256, runtime arguments and VM configuration; matching cached logs are revalidated on reuse. A fresh run can reuse measurements from the persistent cache, but models are retrained and analysis is recomputed.

`results/analysis/`: exactness, comparison, matched_budget, frontier, budget, paths, rounds, robustness, scaling, composition, regimes, intervals, multiway, and query_sensitivity CSVs; baseline citations and completion status; vector PDF and PNG plots. Every trace row carries its data source. Separate source labels identify abstract frontier-composition microbenchmarks and synthetic cases. Large Cartesian products are explicitly skipped above one million combinations; their theoretical counts remain in the CSV. Runtime and memory are measured independently; missing large memory measurements are empty, not zero. Runtime tests use 3 seeds in the full campaign. Full exactness tests cover 180 small cases; the default uncertainty campaign uses 3,000 trials across 20 traces. Robustness and multiway benefits are not assumed; zero or negative savings are retained.

`results/run_metadata.json`: tool versions, input hashes, status and elapsed wall time. Preserve the complete archive when reporting results.

## Validation performed when assembling this project

The Python unit suite (14 tests, including all 231 real-state-shaped proof fixtures and cache/log tests with mocked debugger subprocesses) and an entire synthetic quick campaign were executed successfully. The new public dataset download/training and Rust/CKB measurement stages were not executed in the build environment, which did not provide cargo or ckb-debugger. This is a research-code candidate; the real campaign must pass on the target machine before reporting new measured results.

## V8 measurement comparability

The new cycle measurements include runtime argument dispatch and proof-table access, unlike V7 compile-time specialization. Recompute every baseline, ablation and proposal with the new measured costs; do not combine V7 and V8 cycle tables. The preflight and full campaign must succeed before interpreting measurements. The old `ckb_bench/src/merkle_vectors.rs` generated fixture is no longer imported by the verifier and may be deleted; the Python canonical fixture generator remains for regression tests. No end-to-end blockchain correctness or complete baseline-system reproduction is claimed.

## V9 revision: soundness and resource validation

The original Pareto-DPS solver, threshold composition, scalar tie-breaking,
Rust CKB fixtures, and experimental comparison policies are unchanged. The
revision adds host-side input validation and a separate policy audit. The audit
is not part of solver runtime and is not a proof of cryptographic or protocol
security. It assumes trusted action-cost tables and sound admissible actions.

Run all Python regression tests:

```sh
python -m unittest discover -s tests -v
```

Run the existing real campaign plus the new audit (original analysis tables
remain under `analysis/`; new evidence under `revision_audit/`):

```sh
python run.py --mode real --out results_v9
```

Reuse a previous genuine measurement directory without training models or
invoking the VM (use the same `--span` and `--arity` as the original run):

```sh
python run.py --mode audit --measurements previous_results/measurements --out revision_v9
```

Audit mode validates the CSV schema/completeness via `load_measured`, records
SHA-256 hashes of both input CSVs, and does not revalidate original VM logs or
assert their provenance independently. No synthetic fallback is used. A small
synthetic smoke test is `python run.py --mode synthetic --quick --out smoke_v9`.
`--quick` in audit mode reduces only the synthetic budget-oracle checks; all
supplied traces are audited.

New outputs in `revision_audit/`:

* `security_audit.csv` and `policy_certificates.json`: admissible actions,
  exact path costs, prior-weighted expectation, maximum depth and checked
  constraints; certificate means an auditable structural/resource record.
* `routing_validation.csv`: exhaustive Boolean agreement patterns across all
  subintervals of a 12-transition trace, up to three internal cuts.
* `budget_round_validation.csv`: unpruned small-instance exhaustive cost/depth
  oracle versus constrained solver, including infeasible budgets.
* `minimax_tiebreak_audit.csv`: per-trace and per-prior scalar comparison,
  explicitly preserving the original reference tie-breaking.
* `security_summary.json`: scope and completed check counts.
* `frontier.csv`, `comparison.csv`, `budget.csv` and `figures/`: representative
  trace frontier with baseline markers, and mean trace-level savings for all
  four priors, exported as PDF and PNG.

The Merkle helper validates the exact minimal proof; when authenticating a
particular query, pass its expected cuts and a trusted root, and independently
bind the opened state to its leaf digest. The Rust fixture benchmark has not
been modified; arbitrary untrusted witness handling, invalid-response overhead,
timeouts, and full protocol liveness are outside these measured guarantees.
