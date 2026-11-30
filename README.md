# Pareto-DPS — exact dispute-policy synthesis

This is a standalone replacement for the previous repository, not a patch. It retains one research proposal, mechanism ablations, recent literature-based baselines, independent validation routines and a single experiment entry point. No old campaign, patch archive, previous generated result, or obsolete implementation is needed.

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

The default real campaign trains one LeNet-shaped network per dataset for 3 epochs with seed 42; evaluates floating-point and integer prediction accuracy over the complete official 10,000-image test split; selects ten test inputs per dataset, one per class in deterministic class order; measures all 42 intervals of span 1–4 for each of the 20 traces (840 terminal measurements), and all 231 subsets of 1–3 interior checkpoints in a 13-leaf padded Merkle fixture. `--span 8` increases terminal coverage to 68 intervals per trace. `--samples 3` reduces the real campaign to six traces; `--epochs 5` increases training. No GPU is required. Do not claim performance or runtime until the real run completes. Actual cycles depend on the compiler and CKB version.

Quick **synthetic-only** software check (no CKB tools or downloads):

```bash
python run.py --mode synthetic --quick --out smoke
```

A complete run writes `<out>_complete.zip`; any failed run writes `<out>_partial.zip` and exits with an error. Output directories must be empty. Real mode never silently falls back to generated inputs or guessed costs. `KAGGLE_ONE_CELL.py` is the clone-to-run script (replace your GitHub repository contents first). Set Internet on, Accelerator None.

## Public datasets and limitations

- MNIST: original dataset via the OSSCI mirror, [original LeNet/MNIST paper](https://doi.org/10.1109/5.726791).
- Fashion-MNIST: [official Zalando repository](https://github.com/zalandoresearch/fashion-mnist), [dataset paper](https://doi.org/10.48550/arXiv.1708.07747).
- All four official IDX gzip files per dataset are MD5 checked and SHA-256 recorded. The cited DOIs identify papers, not separately minted dataset DOI records.
- Models are trained locally on official training splits, with deterministic test selection. They are not downloaded official pretrained weights. The integer network uses signed int8 weights, signed int32 biases, fixed activation scale 128, per-layer power-of-two weight scales, arithmetic right shift and int16 saturation. Python and CKB verify each selected interval against the exact integer checkpoint. Float64 tensor arithmetic is used for host integer evaluation, with sums far below the exact integer range of float64; the independent Python integer replay cross-checks the exported sample logits.
- These are official public datasets with a custom CKB verification workload, **not** an official MLPerf Tiny, PolyBench or end-to-end blockchain benchmark. The benchmark measures native integer replay/checkpoint comparison and separately in-memory Merkle digest authentication on a deterministic 13-leaf fixture. It excludes transaction submission, proof/witness decoding, actual state hashing, network latency, and bonds. Query-cycle calibration is not a proof of end-to-end on-chain performance. The measured sample count is not the number of independent datasets. Synthetic cases are for mathematical validation and complexity only.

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

`results/measurements/`: actual terminal and batch cycle tables, raw CKB and compiler logs, checkpoint/model fingerprints, generated dependency lockfile.

`results/analysis/`: exactness, comparison, matched_budget, frontier, budget, paths, rounds, robustness, scaling, composition, regimes, intervals, multiway, and query_sensitivity CSVs; baseline citations and completion status; vector PDF and PNG plots. Every trace row carries its data source. Separate source labels identify abstract frontier-composition microbenchmarks and synthetic cases. Large Cartesian products are explicitly skipped above one million combinations; their theoretical counts remain in the CSV. Runtime and memory are measured independently; missing large memory measurements are empty, not zero. Runtime tests use 3 seeds in the full campaign. Full exactness tests cover 180 small cases; the default uncertainty campaign uses 3,000 trials across 20 traces. Robustness and multiway benefits are not assumed; zero or negative savings are retained.

`results/run_metadata.json`: tool versions, input hashes, status and elapsed wall time. Preserve the complete archive when reporting results.

## Validation performed when assembling this project

The Python unit suite and an entire synthetic quick campaign were executed successfully. The new public dataset download/training and Rust/CKB measurement stages were not executed in the build environment, which did not provide cargo or ckb-debugger. This is a research-code candidate; the real campaign must pass on the target machine before reporting new measured results.
