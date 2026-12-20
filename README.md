# PPO — LunarLander 🚀

**Proximal Policy Optimization (PPO)** with **Generalized Advantage Estimation (GAE)** implemented in PyTorch, trained to land the spacecraft in Gym's **LunarLander-v2**.

<p align="center">
  <img src="GIFppo.gif" width="480" alt="Trained PPO agent landing the lunar lander"/>
  <br><em>The trained agent landing between the flags.</em>
</p>

---

## 🏁 Results

| Metric | Value |
|---|---|
| Final evaluation return | **225.2** (LunarLander counts ≥ 200 as solved ✅) |
| Training budget | 1 M environment steps, 16 parallel environments |

![training curve](assets/training_curve.png)

*Average evaluation return (left) and episode length (right) during training. After an early dip while exploring, the agent climbs steadily and crosses into positive return at around 1 600 episodes. The longer episodes reflect the agent learning to hover and touch down gently instead of crashing.*

---

## 🧠 What I did

Starting from a course notebook skeleton that contained deliberate mistakes, I implemented the core PPO components, found and fixed the bugs, and tuned the agent:

**Implemented**
- **Advantage estimation** — n-step returns and **GAE(λ)**, verified against reference test values
- **Advantage normalisation**
- **Clipped surrogate policy objective** (ε = 0.2)
- **Clipped value-function loss**

**Fixed in the training code**
- Bootstrapping used returns instead of the critic's **value estimates**
- Surrogate objective took the `max` instead of the pessimistic **`min`** of clipped/unclipped terms
- Wrong signs in the combined loss → `−policy objective + c_v · value loss − c_e · entropy`
- Advantages/returns were not actually moved to the device (missing assignment)
- Enabled advantage normalisation and value clipping

**Setup:** actor and critic are separate 2 × 64 MLPs (categorical policy over 4 actions), 16 vectorised environments × 1 024-step rollouts, periodic greedy evaluation, logging to **TensorBoard** and **Weights & Biases**.

### Hyperparameters

| Parameter | Value |
|---|---|
| Learning rate | 3e-4 (Adam) |
| γ | 0.999 |
| Clip coefficient | 0.2 |
| Update epochs | 4 |
| Minibatches | 256 |
| Entropy coefficient | 0.01 |
| Value coefficient | 0.5 |

---

## 📂 Repository structure

```
├── ppo.ipynb              # Full PPO implementation, training and evaluation
├── utils/helper_fns.py    # Environment wrappers, evaluation, video and plotting helpers
├── logs/…/ppo.pt          # Trained agent
├── GIFppo.gif             # Demo of the trained agent
└── assets/                # README images
```

## ⚙️ How to run

```bash
git clone https://github.com/chokegod/ppo-lunar-lander.git
cd ppo-lunar-lander
pip install torch "gym[box2d]" numpy pandas matplotlib seaborn easydict ruamel.yaml tensorboard wandb
jupyter notebook ppo.ipynb
```

Run the cells in order; the trained model is saved under `logs/` and the last section renders a video of the agent.

## 🛠️ Tech stack
Python · PyTorch · OpenAI Gym (Box2D) · TensorBoard · Weights & Biases

## 📚 Context & references
Completed as a bonus-point assignment for the course *Reinforcement Learning and Learning-based Control* (DSME, RWTH Aachen University). The notebook framework was provided by the course.

- J. Schulman et al. — [*Proximal Policy Optimization Algorithms*](https://arxiv.org/abs/1707.06347), 2017
- J. Schulman et al. — [*High-Dimensional Continuous Control Using Generalized Advantage Estimation*](https://arxiv.org/abs/1506.02438), 2015
