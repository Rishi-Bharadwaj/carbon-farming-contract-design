# Carbon Farming RL

Code for *Learning Principal-Agent Contracts for Equitable Smallholder Carbon Farming under Moral
Hazard and Adverse Selection* (Rishi Bharadwaj and Yadati Narahari, AAAI 2027, AI for Social Impact
track). Extended version: [arXiv:2609.20404](https://arxiv.org/abs/2609.20404).

A reinforcement learning simulator of a carbon farming market. An aggregator — the RL agent,
trained with TQC — designs contracts offered to smallholder rice farmers, incentivising them to
adopt carbon-sequestering practices. The aggregator sells the resulting credits on the open
market and maximises its own profit. Farmers are rational agents who accept a contract only if
it improves on the utility they could achieve independently.

Each episode runs for 5 seasons over 100 farmers. Each season the aggregator proposes a
contract; each farmer decides whether to enrol and how much effort to exert on each practice;
soil carbon then updates. The aggregator earns carbon revenue minus MRV costs and payments.

A contract has three parts: a per-tonne carbon price `R`, a per-hectare action payment for each
of the 12 practices, and an MRV cost split between aggregator and farmer.

## Model

### Farmer (`farmer.py`)

Each farmer has a fixed `farm_size`, an initial soil organic carbon (SOC) stock, and an
`adoption_cost_multiplier ~ U[adoption_cost_low, adoption_cost_high]` scaling every practice's
base adoption cost — this is the adoption-cost heterogeneity (AS) mechanism.

`best_response(contract)` evaluates every practice independently and vectorized:

- **Adoption cost** ramps down over the first 3 seasons a practice is active: a freshly adopted
  practice costs up to 50% more than its steady-state cost `k* = base_cost * multiplier`, decaying
  linearly to `k*` as the practice becomes established.
- **Yield effect** ramps the opposite way for *positive* yields — a new practice takes 3 seasons to
  reach its full yield benefit — while negative yield effects (a practice that just costs
  production) apply immediately, so shirking never delays a downside.
- **Effort** is `effort_high` (1.0) if the season's net payment (yield revenue + carbon payment -
  cost) covers the cost, otherwise the farmer exerts only `effort_low` (0.2 by default) rather than
  rejecting the practice outright — this is the moral-hazard/cost-limiter (MH) mechanism, and it
  scales down both the practice's realized cost and its carbon output.
- **Participation** is decided per practice by comparing profit *with* the contract's carbon and
  action payments against a no-contract baseline profit for the same practice; a practice is
  adopted only if participating profit is non-negative.

The farmer accepts the *whole contract* only if total utility clears zero: summed participating
profit, minus the baseline profit foregone on the same actions, minus a portfolio-level SOC
decomposition deduction (`h * soc * R * farm_size` — the farmer is paid on *net* sequestration, so
decay is charged once against the whole SOC pool, not per action), minus the farmer's negotiated
share of the MRV cost.

`update_soil()` applies the stochastic SOC transition from Stewart et al. (2007),
`C_{t+1} = C_t + I_t * (1 - C_t / C_max) - h * C_t`, where `I_t` is the season's carbon input
(sum of `carbon_effect * effort` over adopted practices) with Gaussian noise
(`carbon_obs_std`) added before the saturation deficit is applied — SOC approaches
`soc_saturation` asymptotically and decays at rate `h` even with no adoption.

### Aggregator (`aggregator.py`)

Holds the RL policy's observation/action space definitions and the reward function; carries no
per-farmer state itself. The action space depends on `contract_type`: `hybrid` exposes a carbon
price `R`, per-practice action payments, and an `mrv_split`; `action` drops `R` (payments only);
`result-based` drops the per-practice payments (carbon price only). All three always expose
`mrv_split`.

`reward()` computes the aggregator's per-season profit: carbon market revenue
(`carbon_market_price * total_carbon_sequestered`) minus the aggregator's share of MRV costs
(`mrv_split` determines the aggregator/farmer split), minus carbon payments to farmers
(`R * total_carbon`, floored at 0 so negative net sequestration never becomes a payment *from*
farmers), minus action payments to every accepted farmer for every practice they adopted. The
profit is squashed through `scale_reward` before being returned as the RL reward.

### Environment (`carbon_environment_gym.py`)

`CarbonFarmingEnv` is the Gymnasium env wiring `Farmer` and `Aggregator` into the season loop. On
`reset()`, `num_farmers` (100) `Farmer`s are drawn with `farm_size`, initial `soc`, and
`adoption_cost_multiplier` sampled uniformly from the ranges in `FarmerParams`, and each farmer's
MRV cost is precomputed from its farm size under the config's MRV regime (`EnvConfig.mrv`).

Each `step()` is one season: the policy's raw `[-1, 1]` action is rescaled to physical units
(`scale_action_dict`), every farmer independently computes `best_response()` to the resulting
contract and has its SOC updated, and the aggregator computes the reward from the aggregate
outcome. A rejection penalty (`rejection_penalty * num_rejected`, annealed down across the 4
training-curriculum phases) is subtracted from the reward to give the policy gradient signal even
when the market has mostly collapsed. The next observation is population-level means only — mean
farm size, mean soil carbon, mean carbon sequestered and mean acceptance/action rates from the
*previous* season, plus season progress — so the policy conditions on aggregate market state
rather than any individual farmer's identity. An episode ends after `num_seasons` (5) steps.

## Installation

Requires Python ≥ 3.12. Dependencies are pinned to the versions the published results were
produced with.

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e .
```

The editable install matters: notebooks locate the repository root via
`carbon_farming.paths.PROJECT_ROOT`, which is derived from the package's location on disk.

Verify with `pytest` — 150 tests, a few seconds.

## Layout

```
src/carbon_farming/
  config.py                 all defaults: EnvConfig, FarmerParams, MRVParams, TrainConfig,
                            practice sets, RUNS_DIR, TRAIN_SEEDS
  models.py                 FarmerResponse, RewardBreakdown, SeasonSummary
  utils.py                  action scaling, MRV cost, env-config construction, LaTeX tables
  paths.py                  PROJECT_ROOT and output directory anchors
  farmer.py                 farmer agent: best_response(), update_soil()
  aggregator.py             reward: carbon revenue minus all costs
  carbon_environment_gym.py Gymnasium env wiring farmer + aggregator into the step loop
  train.py                  TQC training with a 4-phase season/penalty curriculum
  training_utils.py         env wrappers, callbacks, evaluate(), make_eval_env()
  eval_utils.py             per-farmer data collection, ABLATIONS, experiment_save_path()
  first_best_baseline.py    welfare-maximising benchmark the profit-capture ratio is measured against
  contract_search.py        non-RL baselines: stationary grid search, optimised and fixed profit shares

scripts/
  run_experiments.py        train + evaluate the ablation grid, and the first-best baseline
  run_baselines.py          grid search and optimised profit share per seed -> runs/baselines

notebooks/                  analysis and paper tables/figures (see below)
tests/                      test_env.py (environment), test_training.py (training utilities),
                            test_contract_search.py (baselines, MRV counterfactual)
```

Modules with a `__main__` block also run as `python -m carbon_farming.<module>`.

## Ablations

Two farmer-side mechanisms can be switched off independently, via `ABLATIONS` in `eval_utils.py`:

| Name | Adoption-cost heterogeneity (AS) | Moral hazard / shirking (MH) |
|---|---|---|
| `MH+AS` | on, multiplier `U[0,1]` | on, `effort_low = 0.2` |
| `MH only` | off, multiplier fixed at 0.5 | on |
| `AS only` | on | off, `effort_low = effort_high = 1.0` |
| `neither` | off | off |

"MH" is the cost limiter: when a practice's carbon payment fails to cover its adoption cost, the
farmer exerts `effort_low` rather than rejecting outright, which scales down both its cost and
its carbon output.

## Reproducing the results

**Trained models are not distributed** — a single run directory is several hundred MB. Everything
is regenerated by training.

Each run directory corresponds to one set of edits to `src/carbon_farming/config.py` and to the
`EXPERIMENTS` grid in `scripts/run_experiments.py`. Apply the edits, then:

```bash
python scripts/run_experiments.py
```

| Run directory | `config.py` | `EXPERIMENTS` rows | Seeds |
|---|---|---|---|
| `runs/main` | defaults (`effort_low=0.2`, `MRVParams(300, 80, 0.7)`) | all 8 rows enabled | 25 |
| `runs/effort_0.1` | `RUNS_DIR="runs/effort_0.1"`, `effort_low=0.1` | `MH+AS`, `1.0, 10.0` | 10 |
| `runs/effort_0.3` | `RUNS_DIR="runs/effort_0.3"`, `effort_low=0.3` | `MH+AS`, `1.0, 10.0` | 10 |
| `runs/no_fixed_mrv` | `RUNS_DIR="runs/no_fixed_mrv"`, `MRVParams` defaults `fixed_cost=0, variable_cost=101.3, delta=1.0` (= `MRV_REGIMES["no_fixed"]`) | `MH+AS`, `1.0, 10.0` | 25 |

`TRAIN_SEEDS` in `config.py` holds the 25-seed list; the 10-seed subset is its first 10 entries
and is provided commented out. The `EXPERIMENTS` rows are
`(contract_type, ablation, farm_size_min, farm_size_max, soc_min, soc_max)`; `runs/main` needs
all four ablations at both the fixed size (`5.5, 5.5`) and the heterogeneous range
(`1.0, 10.0`). Training is ~175k timesteps per run across four curriculum phases, on GPU by
default (`TrainConfig.device`).

`runs/no_fixed_mrv` is the MRV counterfactual: the fixed per-farmer cost is removed and the
variable rate is set so that expected MRV spend over `f ~ U[1, 10]` is unchanged
(`E[300 + 80·f^0.7] / E[f] = 556.8 / 5.5 = 101.3`).

**Contract-search baselines** (`runs/baselines`) need no config edits. For each seed's farmer
population (the same one TQC was trained on), `run_baselines.py` finds the best stationary contract
by grid search over (R, α, one uniform practice payment; 21 × 11 × 17 = 3,927 contracts) and the
profit-maximising profit share (R = s·P, farmer bears share s of MRV, s in steps of 0.01), for
`MH+AS`, 1–10 ha, under fixed MRV and the no-fixed counterfactual. Contracts are selected on four
noise draws disjoint from the held-out draw they are reported on. The fixed 70% profit share and
the first-best need no search (`eval_utils.SHARE_CONTRACTS`, `eval_utils.first_best_policy`).

```bash
python scripts/run_baselines.py        # both MRV regimes, all 25 seeds; completed seeds are skipped
```

The MRV regime is selected through `EnvConfig.mrv` (`config.MRV_REGIMES`), so it reaches the
search's worker processes.

## Notebooks

Run `jupyter lab` from anywhere — each notebook's first cell chdirs to the repository root, so
relative paths resolve identically regardless of where it was launched. Tables are written to
`draft_tables/` and figures to `draft_images/`, both created on demand and both gitignored.

| Notebook | Consumes | Produces |
|---|---|---|
| `result_analysis_final.ipynb` | `runs/main` (fixed farm size) | main ablation tables and figures |
| `result_analysis_final_het.ipynb` | `runs/main` (heterogeneous) | the same under farm-size heterogeneity |
| `farm_size_analysis.ipynb` | `runs/main` (heterogeneous) | adoption by farm-size tercile; is exclusion of small farms structural or strategic |
| `farm_size_analysis_no_fixed.ipynb` | `runs/no_fixed_mrv` | the same with MRV fixed costs removed |
| `sensitivity_analysis.ipynb` | `runs/effort_0.1`, `runs/main`, `runs/effort_0.3` | robustness of the cost-limiter result across `effort_low` |
| `mrv_counterfactual.ipynb` | `runs/main`, `runs/no_fixed_mrv`, `runs/baselines` | contract-design methods under fixed vs. no-fixed MRV: profit, profit capture, RAS, farmer surplus and additional carbon by tercile |

Notebooks ship with their stored outputs, since without the checkpoints the results cannot
otherwise be inspected. Those outputs were produced by the run configurations in the table above.

Where the paper's results come from:

| Paper | Notebook |
|---|---|
| Table 3 (fixed farm size) | `result_analysis_final.ipynb` |
| Tables 4 and 7 (variable farm size, farmer-level correlates) | `result_analysis_final_het.ipynb` |
| Tables 5 and 6 (MRV counterfactual across methods; TQC surplus and carbon) | `mrv_counterfactual.ipynb` |
| Adoption and profit per hectare by tercile | `farm_size_analysis.ipynb`, `farm_size_analysis_no_fixed.ipynb` |
| `effort_low` sensitivity (EV-G) | `sensitivity_analysis.ipynb` |

## Paper–code mapping

Equation numbers below are those of the paper. The same numbers appear as comments at the
corresponding points in the source, so a reviewer can start from either end. If the paper is
renumbered, this table and the `# Eq. (n)` comments are the two places to update.

| Eq. | Paper | Implementation |
|---|---|---|
| (1) | MRV cost, `m = m₀ + m₁·f^δ` | [utils.py:62](src/carbon_farming/utils.py#L62); applied per farm at [carbon_environment_gym.py:55](src/carbon_farming/carbon_environment_gym.py#L55) |
| (2) | Single-season farmer utility `U_f(S)` | Special case of (6) at `e = 1`; see note below |
| (3) | Single-season adoption set `S` | Special case of (15); [farmer.py:128](src/carbon_farming/farmer.py#L128) |
| (4) | Single-season aggregator utility `U_A(S)` | Special case of (17); see note below |
| (5) | Equilibrium aggregator surplus `U_A*` | **Not implemented** — analytical result; the RL agent learns the contract instead of solving the closed form |
| (6) | Moral-hazard farmer utility `U_f(S, e)` | [farmer.py:103](src/carbon_farming/farmer.py#L103) — effort scales `y`, `k`, `c` but not `aᵢ` |
| (7) | Effort best response (threshold) | [farmer.py:98](src/carbon_farming/farmer.py#L98) |
| (8) | Moral-hazard aggregator utility | Single-season antecedent of (17); [aggregator.py:111](src/carbon_farming/aggregator.py#L111) |
| (9) | Adverse selection, `k_ji^eff = θⱼ·kᵢ` | [farmer.py:79](src/carbon_farming/farmer.py#L79); `θⱼ` drawn at [carbon_environment_gym.py:46](src/carbon_farming/carbon_environment_gym.py#L46) |
| (10) | Yield ramp-up | [farmer.py:84-85](src/carbon_farming/farmer.py#L84-L85) |
| (11) | Adoption cost decay | [farmer.py:79-80](src/carbon_farming/farmer.py#L79-L80) |
| (12) | SOC dynamics | [farmer.py:207-245](src/carbon_farming/farmer.py#L207-L245) (`update_soil`); floor at [farmer.py:243](src/carbon_farming/farmer.py#L243) |
| (13) | Noisy carbon input `Ĩⱼᵗ` | [farmer.py:226](src/carbon_farming/farmer.py#L226) |
| (14) | Observation space `oᵗ` | [aggregator.py:26](src/carbon_farming/aggregator.py#L26) (space); [carbon_environment_gym.py:69](src/carbon_farming/carbon_environment_gym.py#L69) (values) |
| (15) | Seasonal adoption set `Sⱼᵗ` | [farmer.py:128](src/carbon_farming/farmer.py#L128), with the saturation deficit at [farmer.py:70](src/carbon_farming/farmer.py#L70) |
| (16) | POMDP farmer utility + IR constraint | [farmer.py:159-163](src/carbon_farming/farmer.py#L159-L163) |
| (17) | POMDP aggregator reward `rᵗ` | [aggregator.py:90-111](src/carbon_farming/aggregator.py#L90-L111); invoked at [carbon_environment_gym.py:144](src/carbon_farming/carbon_environment_gym.py#L144) |

The contract itself — the tuple `(a, α, R)` — is defined as an action space at
[aggregator.py:45](src/carbon_farming/aggregator.py#L45), with the ranges `a ∈ [0, a_max]`,
`R ∈ [0, P]`, `α ∈ [0, 1]` applied by [utils.py:10](src/carbon_farming/utils.py#L10). The
unnumbered **Welfare Baseline** section (first-best, `R = P` and `α = 1`) is implemented in
[first_best_baseline.py](src/carbon_farming/first_best_baseline.py), and the **Ablations**
table corresponds to `ABLATIONS` in [eval_utils.py](src/carbon_farming/eval_utils.py).
Parameter symbols (`P`, `a_max`, `C_m`, `h`, `σ`, `θ`, `w`, …) are annotated on the
dataclass fields in [config.py](src/carbon_farming/config.py).

**Single-season vs. multi-season.** Equations (2), (3) and (4) are the single-season
antecedents used to build intuition in the paper. The code implements only the general
multi-season forms (6), (15) and (17), which reduce to the single-season ones when effort is
fixed at `e = 1` and the horizon is one season. This is why the `neither` and `AS only`
ablations set `effort_low = effort_high = 1.0` rather than taking a separate code path.

**Code with no paper equation.** Three things exist only in the implementation and are
labelled as such in the source: the rejection penalty
([carbon_environment_gym.py:154](src/carbon_farming/carbon_environment_gym.py#L154)), a
training-curriculum shaping term annealed to 0 by the final phase, so reported results are on
the unshaped reward; `scale_reward` ([utils.py:53](src/carbon_farming/utils.py#L53)), which
cancels in the profit-capture ratio; and the `max(·, 0)` floor on carbon cost
([aggregator.py:102](src/carbon_farming/aggregator.py#L102)), a guard preventing negative net
sequestration from becoming a transfer from farmers.

## Citation

```bibtex
@inproceedings{bharadwaj2027carbon,
  title     = {Learning Principal-Agent Contracts for Equitable Smallholder Carbon Farming
               under Moral Hazard and Adverse Selection},
  author    = {Bharadwaj, Rishi and Narahari, Yadati},
  booktitle = {Proceedings of the AAAI Conference on Artificial Intelligence},
  year      = {2027}
}
```

## License

See [LICENSE](LICENSE).
