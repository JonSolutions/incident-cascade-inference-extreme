# Incident Cascade Inference

## Difficulty

The data are synthetic, but they are designed to resemble realistic reliability telemetry from a distributed service fleet: clocks drift slightly, synchronization beacons contain occasional outliers, log capture has gaps, incidents can trigger later incidents in other services, and hardening one service can push load toward another through failover.

This is difficult for a human expert because several distinct statistical regimes have to stay consistent. Event times cannot be used until each logger clock is robustly aligned. The cascade likelihood then has to respect observation gaps: every target-service capture interval resets its history, so treating the log as one continuous timeline gives the wrong exposures. The fitted excitation coefficients are nonnegative and many land exactly on the boundary, which changes the correct influence calculation from an unconstrained derivative to a reduced active-set system. Finally, the best remediation is not the list of individually most influential services: hardening changes complete columns of the cascade matrix, failover changes baselines elsewhere, and the chosen set must be stable across several degradation scenarios while satisfying cost and team constraints.

The hidden instance changes the number of services, number of decay components, clock encodings, gap structure, active-set pattern, sensitivity direction and remediation scenarios. In practice this kind of work would be performed by a senior reliability statistician, point-process researcher, SRE/operations-research scientist, or ML engineer specializing in event-stream modeling.

## Reference solution

The reference solution first converts every logger's raw clock representation into local seconds. It uses the synchronization beacons to fit one robust affine clock map per service, so a few bad beacons do not shift the full incident timeline. Corrected event times and observation windows are then sorted.

For each target service, the reference constructs a separate censored point-process problem. Each observation window starts with empty history. Within a window, past incidents from every source service create exponentially decaying history features. The integral of those features over observed time supplies the exposure term in the likelihood. A nonnegative convex fit then estimates one baseline incident rate and the cross-service excitation kernels.

Those fitted kernels are integrated over time to form a branching matrix. It summarizes how much one incident is expected to propagate through the fleet. The influence request does not refit the model repeatedly. Instead, it differentiates the fitted optimum with respect to the specified source-history perturbation. Kernel coordinates that are already on the nonnegative boundary remain fixed, while the free coordinates are obtained from the reduced Hessian system.

The final stage evaluates remediation sets. Selecting a service attenuates its outgoing cascade column, but its failover rule can increase another service's baseline. Each candidate set is evaluated under every supplied degradation scenario by solving the linear expected-cascade system. The reference enumerates every set satisfying cost, cardinality and team constraints, rejects unstable scenarios, and selects the set with the smallest worst-case cascade size using the stated deterministic tie rule.

The key insight is that none of these stages is independent: clock errors change history features, gap handling changes the likelihood exposures, boundary coefficients change the influence equations, and the complete fitted cascade matrix determines which remediation set is robust.

## Verification

The verifier recomputes the public and hidden statistical quantities from the supplied fixtures; it does not compare against public hard-coded outputs. It shares the model equations from the contract but uses materially different numerical routes in its main fits: clock alignment uses SciPy's Huber nonlinear least-squares implementation while the reference uses iteratively reweighted least squares, and cascade parameters use SciPy L-BFGS-B while the reference uses a projected Newton method. The mitigation enumeration and active-set equations necessarily implement the same stated finite objective and KKT system.

Tolerance calibration was measured across the two implementations. On the public instance, the largest clock-offset disagreement is about `2e-7`, the largest cascade coefficient disagreement is below `1e-7`, total-loss disagreement is below `6e-8`, influence-JVP disagreement is below `2e-8`, and the robust remediation objective differs by about `1e-8`. The published bands are therefore thousands of times larger than observed cross-implementation numerical noise: `3e-5` for clocks, `5e-4` plus a small relative term for fitted coefficients, `5e-5` for ordinary scalars, `2e-3` for influence coordinates, and `8e-5` for remediation values.

Perturbation tests also reverse fleet rows, event rows, sync rows, window rows and scenario order; change worker counts; exercise projected operations; use a zero influence direction; and run a larger hidden case with a different number of services and decay components.
