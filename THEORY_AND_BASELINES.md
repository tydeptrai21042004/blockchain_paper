# Mathematical foundation and comparison protocol

## Model

For a finite ordered trace, a terminal action has nonnegative cost A; a query of an interval I partitions it into contiguous nonempty children I_r at nonnegative cost q. Every action is known before optimization. The prior p is a normalized distribution over a unique fault position; the mass P_I is the sum of p over I. The path-cost model assumes fault routing identifies the containing child. In a real agreement protocol, the first-disagreement rule preserves an agreeing left endpoint and disagreeing right endpoint even for nonmonotone outcomes, but this is not a general proof of unique fault identification.

For each policy, W is its maximum path cost; E is the probability-weighted *unnormalized* sum over the interval. E is a true expectation at the root. The terminal pair is (A,P_I A); the query composition is (q+max_r W_r, P_I q+sum_r E_r). Costs are exact rational values in the optimizer.

## Exactness

Let F_I be the nondominated set of attainable pairs. Induct on interval length. Every attainable child pair is componentwise dominated by, or equal to, a member of the child frontier. Monotonicity of maximum and addition permits replacing each child by such a frontier member without increasing either parent coordinate. Conversely all composed candidates are attainable. Consequently pruning the union of terminal and query candidates gives exactly F_I. Lexicographic root selection minimizes W first, then E among all W-optimal policies. Equal pairs may have different policy depth; depth is not claimed as a third optimized objective without explicit round constraints.

## Threshold sweep

For a child frontier sorted by strictly increasing W and decreasing E, define G_I(B)=min{E:W<=B}, or infinity when infeasible. The query budget condition is exactly W_r<=B-q for every child, so

    G_{I,a}(B) = P_I q + sum_r G_{I_r}(B-q).

Take the minimum over feasible terminal actions and queries. Each query's nondominated parent pairs occur at thresholds h from the union of the children's W coordinates: select the largest feasible W label from every child at h, output (q+h, P_I q+sum E_r). Every Cartesian candidate is weakly dominated by the output at its own maximum W, and every threshold output is attainable (at least one child has W=h). Pruning thus preserves the complete frontier. At most sum_r P_r candidates are emitted instead of product_r P_r. Binary composition is O(P_L+P_R) arithmetic operations (the implementation uses a heap of size two); general arity uses O(S log m) heap/arithmetic work, S=sum P_r, plus O(mS) for explicitly materialized child backpointers. Per-interval global pruning sorts candidate labels; rational bit complexity is not captured by operation counts. This structural result is a novelty candidate, not a claim that no similar maximum-sum algorithms have been published.

## Budget and depth

The independent budget solver adds the round state r: G(I,B,r). A terminal is feasible when A<=B. Each query costs q and reduces every child's budget to B-q and round cap to r-1. Taking the minimum expected mass across actions yields exact optimality by induction. Under constant q, reachable budgets are B-dq. For a fixed initial depth cap no larger than n-1, binary queries and bounded terminal actions, there are O(n^3) reachable states and O(n^4) arithmetic work. For arbitrary q the reachable budget set can be much larger; the frontier-based selector is used for the main campaign. The depth-capped frontier solver is independent of the single-budget solver.

## Frontier bound and additive multiway dominance

With constant query cost q, every realized worst-case value is A+dq for a terminal cost A and integer 0<=d<=n-1. Thus at most nM distinct worst coordinates exist, M the number of distinct available terminal costs, and at most nM nondominated pairs. If each interval has at most K terminal actions of span at most L, M<=KnL and the bound is Kn^2L. This is not a bound for arbitrary measured query costs.

If every binary query is available at the same cost q, and a multiway query with k checkpoints costs exactly kq, replacing it with a binary decision subtree on those checkpoints preserves the eventual child and cannot increase any path cost. Thus binary policies weakly dominate multiway policies in W,E with no round limit. This does not hold under arbitrary state-dependent query costs, genuine subadditive batching, or round limits. The unit tests verify a small additive instance, while the actual campaign uses measured subset-specific multiproof costs.

## Cost uncertainty

For a fixed policy and action costs satisfying (1-eps)c <= c' <= (1+eps)c, pathwise multiplication bounds apply to nonnegative additive costs. A nominal minimax policy has perturbed worst cost at most (1+eps)/(1-eps) times the perturbed oracle optimum, by comparing the nominal and perturbed optimal policies. Hence relative worst-case regret <=2eps/(1-eps) whenever the perturbed optimum is positive. This is not a certificate for expected-cost regret at different worst-case budgets. The campaign defines a reproducible action-specific uncertainty radius via SHA-256 of the action identity, then perturbs each action within its interval. Under rectangular independent uncertainty, evaluating upper costs gives the worst feasible objective for a fixed policy because all costs are monotone; the robust policy optimizes upper-bound costs. Empirical robust-versus-nominal gains need not be positive. This is a synthetic perturbation of measured costs, not measured runtime variability.

## Comparison fairness

Every main comparison evaluates the reconstructed policy on the same costs and prior. For each compatible baseline with realized W_b, select a proposal point with W<=W_b that minimizes E. The exact optimization guarantees E<=E_b because the baseline policy is feasible, so positive matched-budget improvement is not by itself evidence of universal superiority. Report magnitudes, ties, and negative raw differences. Scalar DPS is an ablation, not an external paper baseline. Baselines may coincide under restricted action spaces, and should not be counted as independent evidence merely because their names differ.

## Recent literature and fidelity

- Zhengjia Zhuo and Viswanath Nagarajan, *A simple approximation algorithm for optimal decision tree*, Operations Research Letters (2026), https://doi.org/10.1016/j.orl.2025.107370. The published expected hypothesis elimination per query cost rule is reimplemented under contiguous partition queries. Atomic native verification costs are charged after identification; the original paper's approximation guarantee is not extended to that augmented cost.
- Roberto Bruno, Roberto De Prisco and Ugo Vaccaro, *Optimal average-case binary search with outcome-dependent costs*, Information Processing Letters (2026), https://doi.org/10.1016/j.ipl.2026.106640. Reproduces the equal-outcome constant-cost constrained search objective via an independent exact recurrence, not the authors' accelerated implementation. The comparison uses the same repriced constant binary cost for all policies. Depth cap is specified by this study, not attributed to the original paper. No result from the original article is copied into our measurements.
- Yao et al., *TAO: Tolerance-Aware Optimistic Verification for Floating-Point Neural Networks*, EuroSys (2026), https://doi.org/10.1145/3767295.3803612. Fixed balanced multiway localization projection only; no floating-point tolerance arbitration or committee implementation.
- Alvarez et al., *BoLD: Fast and Cheap Dispute Resolution*, AFT (2024), https://doi.org/10.4230/LIPIcs.AFT.2024.2. Single-branch ordered bisection projection only; no challenge graph, staking, liveness or delay evaluation.

Use the terms paper-based algorithm reproduction/special case or localization projection, not four full reproduced protocols. These implementations do not establish the global novelty of the threshold-sweep method; a literature comparison remains necessary.

## V9: relation between soundness and resource guarantees

The first-disagreement routing rule preserves agreeing/disagreeing endpoints
and strictly decreases interval length for every valid Boolean response
pattern. A policy partitions the fault positions into nonempty terminal
intervals; every valid response path corresponds to one such interval. Under
fixed additive action costs, the maximum over fault positions therefore also
bounds all valid paths of the given tree, regardless of nonmonotone agreement
patterns. Expected cost is still computed using the declared fault-routing
prior, not an arbitrary adversarial response distribution. Sound adjudication
additionally requires binding authenticated state commitments, a correct
reference execution and a sound terminal verifier. The audit checks the tree
and modeled resource guarantees independently; it does not establish these
cryptographic assumptions or account for invalid-message handling and timeouts.

The scalar reference still uses local minimax choices, preferring settlement,
then fewer local rounds, then deterministic action identity and cuts. It is not
a globally expected-cost-optimal minimax policy. Matched-budget comparisons
retain the existing restricted localization projections and cost models; no
full BoLD/TAO protocol implementation or independent source-paper fidelity
certification is claimed by this revision.
