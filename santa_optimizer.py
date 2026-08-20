import os
import random
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from deap import base, creator, tools, algorithms

# ==========================================================
# 1. PRIME NUMBER SIEVE (The Core Competition Rule)
# ==========================================================
def sieve_of_eratosthenes(max_n):
    """Returns a fast lookup set of all prime numbers up to max_n."""
    is_prime = np.ones(max_n + 1, dtype=bool)
    is_prime[:2] = False
    for i in range(2, int(np.sqrt(max_n)) + 1):
        if is_prime[i]:
            is_prime[i*i::i] = False
    return set(np.nonzero(is_prime)[0])

# ==========================================================
# 2. DATA LOADER / MOCK GENERATOR
# ==========================================================
def load_data(sample_size=300):
    if os.path.exists("cities.csv"):
        print(f"📂 Loading official 'cities.csv' (Sampling first {sample_size} cities)...")
        df = pd.read_csv("cities.csv").iloc[:sample_size]
    else:
        print(f"⚠️ 'cities.csv' not found. Generating synthetic dataset with {sample_size} cities...")
        np.random.seed(42)
        df = pd.DataFrame({
            "CityId": range(sample_size),
            "X": np.random.uniform(0, 1000, sample_size),
            "Y": np.random.uniform(0, 1000, sample_size)
        })
    return df

# Load cities
df = load_data(sample_size=300)
coords = df[["X", "Y"]].values
city_ids = df["CityId"].values
NUM_CITIES = len(df)
primes = sieve_of_eratosthenes(max(city_ids))

print(f"✅ Loaded {NUM_CITIES} cities. Prime count in set: {len([c for c in city_ids if c in primes])}")

# Precompute 2D Euclidean Distance Matrix
def euclidean_distance(p1, p2):
    return np.hypot(p1[0] - p2[0], p1[1] - p2[1])

dist_matrix = np.zeros((NUM_CITIES, NUM_CITIES))
for i in range(NUM_CITIES):
    for j in range(NUM_CITIES):
        dist_matrix[i][j] = euclidean_distance(coords[i], coords[j])

# ==========================================================
# 3. GENETIC ALGORITHM SETUP (DEAP)
# ==========================================================
# Clean DEAP creator definitions if re-run in memory
if "FitnessMin" in creator.__dict__:
    del creator.FitnessMin
if "Individual" in creator.__dict__:
    del creator.Individual

creator.create("FitnessMin", base.Fitness, weights=(-1.0,))
creator.create("Individual", list, fitness=creator.FitnessMin)

toolbox = base.Toolbox()
# 0-indexed permutation representing the (NUM_CITIES - 1) customer stops
NUM_STOPS = NUM_CITIES - 1
toolbox.register("indices", random.sample, range(NUM_STOPS), NUM_STOPS)
toolbox.register("individual", tools.initIterate, creator.Individual, toolbox.indices)
toolbox.register("population", tools.initRepeat, list, toolbox.individual)

# ==========================================================
# 4. KAGGLE EVALUATION FUNCTION WITH PRIME PENALTY
# ==========================================================
def evaluate_santa_path(individual):
    """
    Kaggle Scoring Rule:
    Every 10th step gets a 10% penalty if it does not originate from a prime-numbered CityId.
    """
    # Shift internal 0-indexed chromosome back to city indices 1 to NUM_CITIES-1
    tour = [0] + [node + 1 for node in individual] + [0]
    total_cost = 0.0
    
    for step in range(len(tour) - 1):
        u, v = tour[step], tour[step + 1]
        u_id = city_ids[u]
        step_dist = dist_matrix[u][v]
        
        # 1-indexed step count: step 10, 20, 30...
        step_number = step + 1
        if (step_number % 10 == 0) and (u_id not in primes):
            step_dist *= 1.10  # 10% distance penalty
            
        total_cost += step_dist
        
    return (total_cost,)

toolbox.register("evaluate", evaluate_santa_path)
toolbox.register("mate", tools.cxOrdered)                        # Standard Ordered Crossover
toolbox.register("mutate", tools.mutShuffleIndexes, indpb=0.05)  # Swap mutation
toolbox.register("select", tools.selTournament, tournsize=3)

# ==========================================================
# 5. EVOLUTION RUNNER & CONVERGENCE LOGGING
# ==========================================================
def run_optimization():
    random.seed(42)
    pop = toolbox.population(n=120)
    hof = tools.HallOfFame(1)
    
    stats = tools.Statistics(lambda ind: ind.fitness.values)
    stats.register("min", np.min)
    stats.register("avg", np.mean)
    
    print("\n🚀 Starting Genetic Evolution over 200 generations...")
    pop, logbook = algorithms.eaSimple(
        pop, toolbox, cxpb=0.8, mutpb=0.2, ngen=200,
        stats=stats, halloffame=hof, verbose=False
    )
    
    best_chromosome = hof[0]
    best_path = [0] + [node + 1 for node in best_chromosome] + [0]
    best_score = evaluate_santa_path(best_chromosome)[0]
    
    print(f"\n🏆 Optimization Complete!")
    print(f"Optimal Score (Distance + Penalties): {best_score:.2f}")
    
    # Generate Plots
    min_fitness_history = logbook.select("min")
    plt.figure(figsize=(10, 4))
    
    # Subplot 1: Convergence Curve
    plt.subplot(1, 2, 1)
    plt.plot(min_fitness_history, color='blue', lw=2)
    plt.title("GA Fitness Convergence")
    plt.xlabel("Generation")
    plt.ylabel("Total Penalized Distance")
    plt.grid(True)
    
    # Subplot 2: Route Visualization
    plt.subplot(1, 2, 2)
    x_pts = [coords[i][0] for i in best_path]
    y_pts = [coords[i][1] for i in best_path]
    plt.plot(x_pts, y_pts, 'o-', color='crimson', markersize=3, lw=1)
    plt.scatter([coords[0][0]], [coords[0][1]], color='gold', s=100, label='North Pole (0)', zorder=5)
    plt.title(f"Optimized Santa Tour ({NUM_CITIES} Cities)")
    plt.legend()
    plt.grid(True)
    
    plt.tight_layout()
    plt.savefig("santa_optimization_result.png", dpi=300)
    print("📊 Results plot saved as 'santa_optimization_result.png'")
    
    # Generate Kaggle Submission Format
    sub_df = pd.DataFrame({"Path": [city_ids[node] for node in best_path]})
    sub_df.to_csv("submission.csv", index=False)
    print("💾 Kaggle submission format saved as 'submission.csv'")

if __name__ == "__main__":
    run_optimization()