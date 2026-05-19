# Automatic Reward Shaping from Confounded Offline Data

Reference implementation for the ICML 2025 paper
[**Automatic Reward Shaping from Confounded Offline Data**](https://openreview.net/forum?id=Hu7hUjEMiW)
by *Mingxuan Li, Junzhe Zhang, and Elias Bareinboim*.

## Introduction

Designing dense reward signals is often the difference between an RL agent that
learns quickly and one that gets lost in long-horizon exploration. Practitioners
frequently have access to offline interaction logs but those logs are
**confounded** — the behavior policies that produced them may have seen
information that the learner does not (e.g. wind, momentum, latent skill state).
Naively bootstrapping potential functions from such logs can hurt learning.

This repository accompanies a paper that proposes a way to turn confounded
offline data into a *useful* dense reward signal:

* **Causal upper bound from offline data.** We estimate a conservative,
  optimistic upper bound on the optimal interventional state value from an
  offline dataset, even when the behavior policies are confounded.
* **Potential-Based Reward Shaping (PBRS) with the bound.** We use the
  estimated upper bound as the state potential inside the standard PBRS
  framework, and combine it with a model-free Q-learning algorithm that uses an
  Upper-Confidence-Bound (UCB) exploration bonus.
* **Improved regret.** The resulting algorithm achieves a strictly better
  gap-dependent regret bound than vanilla Q-UCB, and to our knowledge this is
  the first such gap-dependent regret bound for PBRS in model-free learning
  with online exploration.

The code in this repository reproduces the gridworld simulations from the paper:
a 1-D *RobotWalk* environment, a small 3×3 *WindyGridWorld*, and a suite of
windy MiniGrid mazes (`Custom-LavaCrossing-*`).

## Installation

The code targets Python 3.10+ and the [Gymnasium](https://gymnasium.farama.org/)
API. Most dependencies are pip-installable; the only one that is not on PyPI is
[`causal_gym`](https://github.com/CausalAILab/causalgym), which provides the
`WindyMiniGridPCH` environment and the PCH wrapper plumbing.

```bash
# 1. Clone this repository
git clone <this-repo-url> shapingexample
cd shapingexample

# 2. Install Python dependencies
pip install "gymnasium>=0.29" "numpy>=1.21,<3" "minigrid>=3.0" tqdm matplotlib

# 3. Install causal_gym (clone separately and install in editable mode)
git clone https://github.com/CausalAILab/causalgym.git ../causalgym
pip install -e ../causalgym
```

`causal_gym` itself has additional optional dependencies (torchvision, opencv,
mujoco, ale-py, networkx, pydot, backports.strenum, …) because it ships a large
collection of causal environments. Only the windy-MiniGrid pieces are needed
here. If you hit `ModuleNotFoundError`s during import, install the missing
package and re-run.

## Repository layout

```
shapingexample/
├── q_ucb.py              # Q-UCB with/without PBRS — the main training script
├── calculate_values.py   # Offline value & causal upper-bound estimation
├── constants.py          # Env names, hyperparameters, wind distributions
├── envs/                 # RobotWalk, WindyGridWorld, custom MiniGrid envs
├── data/                 # Precomputed inputs for RobotWalk / WindyGridWorld
├── values/               # Precomputed value tables & causal bounds for MiniGrid envs
├── regrets/              # (output) per-episode regret traces written by q_ucb.py
└── figs/                 # Icon assets
```

## Usage

### 1. Train Q-UCB with and without shaping

The main entry point is `q_ucb.py`. It runs four to five experiments per
environment (no-shaping baseline plus several shaping variants), sweeps over
three seeds (1234, 5678, 91011), and writes the learned Q-tables and per-episode
regret traces to `values/UCBQ-*.json` and `regrets/REG-*.json`.

```bash
# 1-D RobotWalk
python q_ucb.py --env robot

# 3x3 WindyGridWorld
python q_ucb.py --env windy

# Windy MiniGrid mazes
python q_ucb.py --env MiniGrid-Empty-8x8-v0
python q_ucb.py --env Custom-LavaCrossing-easy-v0
python q_ucb.py --env Custom-LavaCrossing-hard-v0
python q_ucb.py --env Custom-LavaCrossing-extreme-v0
python q_ucb.py --env Custom-LavaCrossing-maze-v0
python q_ucb.py --env Custom-LavaCrossing-maze-complex-v0
```

For each environment the script runs:

* **No Shaping / Vanilla Q-UCB** — baseline UCB without any potential.
* **Shaping + Causal Bound (Ours)** — PBRS with the causal upper bound.
* **Shaping + Min / Max / Avg Beh. Value** — PBRS with confounded behavior-policy
  values as ablations.

The robot/windy environments use bounds stored in `data/`; the MiniGrid
environments load precomputed bounds from `values/`.

### 2. (Re-)compute causal upper bounds for MiniGrid envs

`values/` already ships with precomputed bounds for the three seeds used in the
paper. If you change the seeds, behavior policies, or environments, re-run:

```bash
python calculate_values.py
```

This will, for each (env, seed) pair, perform value iteration to get the
optimal values (`OPTV-*`, `OPTQ-*`), sample offline trajectories under several
behavior policies (`BEV-*`), and compute the causal upper bound (`BD-*` and
`BD-FINAL-*`) using `approx_opt_value_upper_bound`.

### Hyperparameters and seeds

Edit [`constants.py`](constants.py) to change:

* `SEEDS` — the random seeds swept by both scripts.
* `MAX_EPISODES` — number of training episodes per environment.
* `KWARGS` / `UCB_KWARGS` — per-env kwargs (size, max episode length, …).
* `WIND_DIST` — the latent wind distributions for each environment.

## Citation

If you use this code or build on the method, please cite the paper:

```bibtex
@inproceedings{li2025automatic,
  title     = {Automatic Reward Shaping from Confounded Offline Data},
  author    = {Li, Mingxuan and Zhang, Junzhe and Bareinboim, Elias},
  booktitle = {Proceedings of the 42nd International Conference on Machine Learning (ICML)},
  year      = {2025},
  url       = {https://openreview.net/forum?id=Hu7hUjEMiW}
}
```
