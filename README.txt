# Proximal Policy Optimization (PPO) – LunarLander 🚀

This project implements **Proximal Policy Optimization (PPO)** with **Generalized Advantage Estimation (GAE)** for the [OpenAI Gym LunarLander-v2](https://www.gymlibrary.dev/environments/box2d/lunar_lander/) environment.  

It was built from scratch in **PyTorch**, including:
- Policy and value networks  
- PPO clipping objective  
- Value function clipping  
- Generalized Advantage Estimation (GAE)  
- Logging with **Weights & Biases (wandb)** and **TensorBoard**  

---

## 🎯 Goal
- Learn a stable landing strategy for the lunar lander using PPO.  
- Verify the correctness of the training loop before applying it to custom environments (e.g., RC car racing).  

---

## 📊 Results
The agent successfully learns to land the spacecraft consistently.  
Below is a training demo:

![PPO LunarLander Demo](GIFppo.gif)

---

## ⚙️ How to Run

1. Clone the repository:
   ```bash
   git clone https://gitlab.com/your-username/ppo-lunarlander.git
   cd ppo-lunarlander
