# Incident Cascade Inference contract

## Runtime and executable artifact

The submission must create `/app/output/engine.py`, a single self-contained Python 3.13 program. NumPy 2.3.2 and SciPy 1.16.1 are available. The program reads exactly one JSON request from stdin, writes exactly one JSON object followed by a newline to stdout, and must not depend on sibling files in `/app/output`.

Every request has exactly these top-level fields:

```json
{"op":"run|clock|cascade|influence|mitigation|audit","root":"/path/to/case","workers":1}
```

`workers` is an integer from 1 through 4. It may change execution order, but it must not change any numeric result, list ordering, or key ordering. `root` contains `config.json`, `fleet.json`, `events/`, `sync/`, and `windows/`.

## Canonical service order and timestamp decoding

`config.json.service_order` is authoritative. All per-service output arrays use that order regardless of the order of rows in `fleet.json`. Each fleet entry names one service and gives its team, event/sync/window files, and a timestamp descriptor.

For a raw timestamp `u`, first compute local seconds

`l = (u - raw_origin) * scale_to_seconds`.

Sync rows contain `reference_time=t` and `raw_time=u`. Estimate `(offset, rate)` by minimizing the Huber objective

`sum_i H_delta(l_i - offset - rate*t_i)`

with `delta = config.clock_huber_delta` and

- `H_delta(r) = 0.5*r^2` when `|r| <= delta`,
- `H_delta(r) = delta*(|r| - 0.5*delta)` otherwise.

The corrected time of an event or window endpoint is

`t = (l - offset) / rate`.

Rows in every event, sync, and window file may be arbitrarily ordered. Sort corrected event times and observation windows before any statistical calculation.

## Censored multivariate cascade model

Let `D` be the number of services and `R` the number of positive decay constants `beta_r` in `config.decays`. Each target service `j` is observed only inside its own corrected observation windows. **History resets at the start of every target observation window.** A source event contributes to target `j` only if that source event is observed and lies inside the same target window before the evaluation time.

For target service `j`, inside one target window `[a,b)`, define

`x_{k,r}(t) = sum_{s in observed events of source k, a <= s < t} exp(-beta_r*(t-s))`.

The intensity is

`lambda_j(t) = mu_j + sum_{k,r} alpha[j,k,r] * x_{k,r}(t)`

with `mu_j > 0` and every `alpha[j,k,r] >= 0`.

The exposure term for `(k,r)` in `[a,b)` is

`sum_{s in source-k events, a <= s < b} (1-exp(-beta_r*(b-s))) / beta_r`.

Add exposures over all target-`j` windows. If `T_j` is total observed target time and `E_j` is the vector of all source/basis exposures, minimize independently for each target `j`:

`L_j = mu_j*T_j + alpha_j^T E_j - sum_{target-j events i} log(lambda_j(t_i)) + 0.5*ridge*||alpha_j||_2^2`.

The baseline is not penalized. `ridge = config.ridge`. The reported total loss is `sum_j L_j`.

Parameter packing for one target is `[mu_j, alpha[j,0,0], ..., alpha[j,D-1,R-1]]`, with source-major then decay-major order. Define the branching matrix

`B[j,k] = sum_r alpha[j,k,r] / beta_r`.

Report its spectral radius `max(abs(eigenvalues(B)))`. A kernel coefficient is counted as active-zero when `alpha <= config.active_tolerance`.

## Influence direction and active-set derivative

`config.sensitivity_direction` is a length-`D` vector `d`. It defines a one-parameter perturbation that multiplies every history feature and exposure coming from source `k` by `exp(epsilon*d[k])`. The fitted optimum is differentiated at `epsilon=0`.

Let `g(theta,epsilon)` be the gradient of the target loss and `H` its Hessian at the fitted optimum. Kernel coordinates whose fitted `alpha <= active_tolerance` are fixed at derivative zero. The baseline is always free. On the remaining free coordinates `F`, the required derivative is the unique solution of

`H_FF * theta'_F = - (partial g_F / partial epsilon)`.

Report active coordinates with exactly zero derivative. `residual_max` is the maximum absolute entry of `H_FF*theta'_F + partial g_F/partial epsilon` across targets. A zero direction must produce zero JVPs.

## Robust remediation set

Let `B` and `mu` be the fitted branching matrix and baselines. `config.mitigation` supplies service costs, hardening factors, failover rules, scenarios, budget, minimum selected count, per-team maxima, a stability limit, and tie tolerance.

For each scenario, start with

`M = B * edge_scale`

(elementwise) and `b = mu * baseline_scale`. If service `k` is selected, multiply **column `k`** of `M` by its `harden_factor`. Then apply that service's failover rule by adding `baseline_add` to the named destination service in `b`.

A selected set is admissible only when:

- total selected cost is at most `budget`;
- selected count is at least `min_selected`;
- for every team, selected count is at most `team_max[team]`;
- every scenario has spectral radius strictly below `stability_limit`.

For an admissible set and scenario, solve

`c = (I-M)^(-1) b`

and define scenario cascade size as `sum(c)`. The robust objective is the maximum scenario cascade size. **Minimize** that robust objective exactly over all subsets. Scenario rows are evaluated/reported in ascending scenario `id`. If objectives differ by at most `tie_tolerance`, choose the lexicographically smallest tuple of selected service ids. `selected` itself is emitted in lexicographic service-id order.

`evaluated_sets` counts subsets passing only the cardinality/cost/team constraints. `feasible_sets` counts those evaluated subsets that are also stable and numerically solvable in every scenario.

## Exact response schemas

For `op="run"`, return exactly:

```text
{clock, cascade, influence, mitigation, audit}
```

For a projected op, return exactly that corresponding object.

### `clock`

```text
{
  "services": [
    {"service_id": string, "offset": number, "rate": number,
     "sync_rmse": number, "n_sync": integer}
  ]
}
```

`services` uses `config.service_order`. `sync_rmse` is ordinary root-mean-square residual over all sync rows after the Huber fit (including outliers).

### `cascade`

```text
{
  "service_ids": [string, ...],
  "decays": [number, ...],
  "baselines": [number, ...],
  "kernels": [[[number, ...], ...], ...],
  "loss": number,
  "branching_matrix": [[number, ...], ...],
  "spectral_radius": number,
  "active_zero_count": integer
}
```

`kernels[j][k][r] = alpha[j,k,r]`. Service-indexed axes use `config.service_order`; decay axes use `config.decays` order.

### `influence`

```text
{
  "direction": [number, ...],
  "baselines_jvp": [number, ...],
  "kernels_jvp": [[[number, ...], ...], ...],
  "free_parameters": integer,
  "residual_max": number
}
```

`free_parameters` is the sum across all target fits of free coordinates in the reduced active-set systems, including every baseline.

### `mitigation`

```text
{
  "selected": [string, ...],
  "cost": integer,
  "worst_case_cascade": number,
  "scenario_values": [{"id": string, "cascade": number}, ...],
  "evaluated_sets": integer,
  "feasible_sets": integer
}
```

### `audit`

```text
{
  "service_ids": [string, ...],
  "event_counts": [integer, ...],
  "window_counts": [integer, ...],
  "services": integer,
  "decay_components": integer,
  "parameters": integer,
  "active_zero_count": integer
}
```

`parameters = D*(1 + D*R)`.

## Numerical grading bands

For reference value `r`, coefficient comparisons use `abs(x-r) <= 5e-4 + 5e-5*abs(r)`. Clock offset/rate use `3e-5 + 3e-6*abs(r)`. Ordinary scalar comparisons use `5e-5 + 5e-6*abs(r)`. Influence JVP coordinates use `2e-3 + 2e-4*abs(r)`. Mitigation scenario/objective values use `8e-5 + 5e-6*abs(r)`. Integer counts, service ids, selected sets, key sets, and array shapes are exact.
