# FruitAI

**Deep Reinforcement Learning & Adaptive-Horizon Predictive Control**

An experimental AI decision-making environment developed as a software engineering semester project at Manisa Celal Bayar University, December 2026.

## Overview

FruitAI is a dynamic fruit-catching game in which an agent collects fruit and avoids falling trash under increasing difficulty. The project investigates reward shaping, learned dynamics, predictive planning and the trade-off between decision quality and computational latency.

## Research contributions

- Custom Pygame simulation and Gymnasium environment with 101-dimensional observations and three discrete actions.
- Controlled DQN reward-shaping study: five reward configurations, three training seeds, 30 million training steps and 9,000 evaluation episodes.
- Object-centric learned world model trained on one million transitions.
- Cross-Entropy Method (CEM) planning with receding-horizon Model Predictive Control (MPC).
- Game-specific adaptive-horizon selection mechanism (AH-MPC) combining risk, opportunity, latency and switching costs.
- Horizon-length, prediction-noise and latency experiments.

## Environment

The agent moves left, right or stays still. It has three lives and receives points for collecting fruit. At 60 simulation frames per second and four frames per decision, the target decision budget is 66.67 ms.

| Scenario | Modification |
|---|---|
| Normal | Standard environment |
| High speed | 1.5x falling-object speed |
| Trash rain | 75% initial trash probability |
| Narrow basket | 40 px basket instead of 60 px |
| Slow player | 4 px/frame instead of 6 |
| Chaos | Variable spawn and speed conditions |

## Architecture

```mermaid
flowchart TD
    A[Game observation] --> B[DQN baseline]
    A --> C[Adaptive horizon selector]
    C --> D[CEM planner]
    D --> E[Learned world model]
    E --> D
    D --> F[Apply first action]
    B --> F
    F --> A
```

The DQN and predictive agents are alternative decision-making approaches. The adaptive selector chooses a horizon from {4, 6, 8, 10} by minimizing a game-specific cost:

`J(h) = R(h) + K(h) + L(h) + S(h)`

R represents trash risk, K fruit opportunities and conflicts, L estimated computation latency, and S switching cost. The existing learned model is reused without additional training. Adaptive MPC itself is an established research area; the contribution here is the environment-specific selector and its experimental evaluation.

## Experimental results

### DQN reward shaping

Five groups were trained for two million steps each with seeds 42, 123 and 456. Each trained model was evaluated on six scenarios with 100 episodes per scenario.

| Group | Trash penalty | Mean score | Mean survival (s) |
|---|---:|---:|---:|
| A | -5 | 257.65 | 37.17 |
| B | -10 | 286.40 | 42.74 |
| C | -20 | 402.86 | 61.86 |
| D | -50 | 394.20 | 59.70 |
| E | Dynamic | 399.78 | 61.57 |

Group C achieved the highest observed overall mean. Three independent training seeds are insufficient to establish definitive superiority over the other high-performing groups.

### Predictive planning and adaptive horizon

Development evaluation on ten matched normal-scenario seeds per agent:

| Agent | Mean score | Mean decision latency (ms, rounded) | Budget exceeded |
|---|---:|---:|---:|
| Fixed H4 | 992 | 27 | 0.1% |
| Fixed H6 | 1347 | 37 | 3.2% |
| Fixed H8 | 1408 | 49 | 10.5% |
| Fixed H10 | 1441 | 57 | 17.8% |
| AH-MPC | 1354 | 30 | 0.9% |

Compared with H10, AH-MPC reduced mean latency by approximately 47% with a 6% reduction in mean score. Compared with H4, it improved mean score by approximately 36.5%. These are development results, not independent final-test results.

## Installation

Python 3.10 is recommended. From PowerShell:

```powershell
git clone https://github.com/muzafferenes/FruitAI.git
cd FruitAI
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

For NVIDIA CUDA 12.8, install the matching PyTorch build in the virtual environment before installing the remaining requirements:

```powershell
.\.venv\Scripts\python.exe -m pip install torch==2.7.1 --index-url https://download.pytorch.org/whl/cu128
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

## Usage

Run commands from the repository root with the project Python environment active.

```bash
python play_human.py
python train_all.py --steps 2000000 --seeds 42 123 456
python evaluate_all.py --steps 2000000 --seeds 42 123 456 --episodes 100
python -m worldmodel.test_planner
python -m worldmodel.run_ahmpc --help
python -m worldmodel.train_wm --help
python -m worldmodel.collect_data --help
```

Trained checkpoints and large datasets are not included in the repository. Evaluation and AI demos require locally generated checkpoints. See the command-line help for the relevant scripts and checkpoint arguments.

## Repository structure

| Path | Purpose |
|---|---|
| `game.py`, `environment.py`, `scenarios.py` | Simulation and RL environment |
| `reward_system.py` | Reward configurations |
| `train.py`, `train_all.py` | DQN training |
| `evaluate.py`, `evaluate_all.py` | Evaluation |
| `dashboard*.py` | Experiment dashboards |
| `worldmodel/` | Dynamics learning, planning and adaptive horizon experiments |
| `ah_frozen.json` | Selected adaptive-horizon configuration |
| `docs/` | Academic report and presentation |
| `benchmarks/` | Selected experimental summaries |

For implementation details, see [AH-MPC algorithm documentation](worldmodel/AHMPC_ALGORITHM.md).

## Limitations

- Adaptive-horizon comparisons use ten development seeds in the normal scenario; independent final testing and cross-scenario generalization remain future work.
- Simulation time pauses during inference, so latency measurements do not establish real-time gameplay guarantees.
- The learned model cannot predict random future spawns with certainty.
- Fixed candidate budgets confound horizon length and search coverage.
- An anomalous H16 latency measurement requires further investigation.

## References

- Sutton and Barto, *Reinforcement Learning: An Introduction*, 2nd ed., 2018. [Book](http://incompleteideas.net/book/the-book-2nd.html)
- Mnih et al., *Human-level control through deep reinforcement learning*, Nature, 2015. [DOI](https://doi.org/10.1038/nature14236)
- Ha and Schmidhuber, *World Models*, 2018. [arXiv](https://arxiv.org/abs/1803.10122)
- Chua et al., *Deep Reinforcement Learning in a Handful of Trials using Probabilistic Dynamics Models*, 2018. [arXiv](https://arxiv.org/abs/1805.12114)
- Rubinstein and Kroese, *The Cross-Entropy Method*, 2004.
- Rawlings, Mayne and Diehl, *Model Predictive Control: Theory, Computation, and Design*, 2017.

## Author

Muzaffer Enes Bulat - Software Engineering, Manisa Celal Bayar University.

## Live Demonstrations

### DQN Agent Comparison

Five DQN agents trained with different reward functions.

![DQN Comparison](assets/dqn_comparison.png)

### Adaptive Horizon MPC

Real-time visualization of candidate trajectories,
collision risk, adaptive horizon selection and planning latency.

![AH-MPC Demo](assets/ahmpc_demo.png)



## Academic Documentation

- [Research Report (PDF)](docs/FruitAI_Research_Report.pdf)
- [Project Presentation (PowerPoint)](docs/FruitAI_Presentation.pptx)

## Experimental Data

- [DQN Group Results](benchmarks/dqn_group_summary.csv)
- [DQN Seed Results](benchmarks/dqn_seed_summary.csv)
- [AH-MPC Development Results](benchmarks/ahmpc_dev_summary.csv)
- [AH-MPC Parameter Tuning](benchmarks/ahmpc_tuning_summary.csv)
- [Horizon and Noise Experiments](benchmarks/ablation_summary.csv)
- [World Model Prediction Accuracy](benchmarks/horizon_validity.json)
- [Human Benchmark](benchmarks/human_summary.csv)


## Performance Visualizations

### DQN Reward Shaping

![DQN Performance](assets/dqn_performance.png)

### Cross-Scenario Evaluation

![Scenario Heatmap](assets/scenario_heatmap.png)

### Adaptive Horizon Performance

![AH-MPC Performance](assets/ahmpc_performance.png)

### Computational Latency

![AH-MPC Latency](assets/ahmpc_latency.png)

