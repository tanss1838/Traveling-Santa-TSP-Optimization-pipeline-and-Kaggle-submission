# 🎅 Traveling Santa 2018: Prime Paths (Kaggle Optimization Challenge)

An evolutionary **Genetic Algorithm (GA)** implementation designed to solve the NP-hard **Traveling Salesperson Problem (TSP)** with periodic prime-index distance penalties on Kaggle's Traveling Santa benchmark dataset.

---

## 📌 Problem Overview
- **Objective:** Find the global shortest Euclidean tour visiting all target cities and returning to the North Pole (`CityId = 0`).
- **Carrot / Prime Constraint:** Every 10th step incurs a **10% distance penalty** unless the step originates from a prime-numbered `CityId`.

---

## ⚙️ Algorithmic Implementation
- **Data Structures & Search:** Sieve of Eratosthenes ($O(N \log \log N)$) for $O(1)$ prime lookups; precomputed Euclidean pairwise distance matrices.
- **Genetic Engine (DEAP):**
  - **Representation:** 0-indexed permutation chromosome of city sequences.
  - **Fitness Function:** $\sum \text{Euclidean Distances} + 10\% \text{ Penalty on non-prime 10th steps}$.
  - **Crossover:** Ordered Crossover (`cxOrdered`) to preserve order without duplicating visited nodes.
  - **Mutation:** Swap / Shuffle Mutation (`mutShuffleIndexes`) to escape local minima.
  - **Selection:** Tournament selection ($k=3$).

---

## 📊 Results & Visualization
The algorithm converges across successive generations, balancing geometric proximity with prime-step alignments.

![Optimization Convergence & Route](santa_optimization_result.png)

---

## 🚀 How to Run
```bash
# 1. Install requirements
pip install -r requirements.txt

# 2. Execute optimization pipeline
python santa_optimizer.py