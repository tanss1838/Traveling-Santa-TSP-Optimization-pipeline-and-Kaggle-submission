import numpy as np
import pandas as pd
from scipy.spatial import KDTree
import time

print("🎅 [1/4] Loading complete official dataset (cities.csv)...")
df = pd.read_csv("cities.csv")
total_cities = len(df)
print(f"✅ Loaded all {total_cities:,} cities.")

# Prime Number Sieve
def get_primes(max_n):
    is_prime = np.ones(max_n + 1, dtype=bool)
    is_prime[:2] = False
    for i in range(2, int(np.sqrt(max_n)) + 1):
        if is_prime[i]:
            is_prime[i*i::i] = False
    return set(np.nonzero(is_prime)[0])

primes = get_primes(total_cities)
coords = df[['X', 'Y']].values

# Step 2: Fast Spatial Nearest-Neighbor Path using KDTree
print("\n🌲 [2/4] Constructing KD-Tree Spatial Index for fast tour generation...")
start_time = time.time()
tree = KDTree(coords)

visited = np.zeros(total_cities, dtype=bool)
path = [0]
visited[0] = True
current_city = 0

# Fast batch nearest neighbor search
print("🚀 [3/4] Solving Full-Scale Traveling Santa Path...")
while len(path) < total_cities:
    # Query nearest 50 neighbors to balance speed and accuracy
    distances, indices = tree.query(coords[current_city], k=min(50, total_cities))
    
    found_next = False
    for idx in indices:
        if not visited[idx]:
            next_city = idx
            found_next = True
            break
            
    # Fallback if all 50 neighbors were already visited
    if not found_next:
        unvisited = np.where(~visited)[0]
        # Pick the unvisited city closest to current
        dists = np.hypot(coords[unvisited, 0] - coords[current_city, 0],
                         coords[unvisited, 1] - coords[current_city, 1])
        next_city = unvisited[np.argmin(dists)]

    visited[next_city] = True
    path.append(next_city)
    current_city = next_city

    if len(path) % 25000 == 0:
        print(f"   Progress: {len(path):,}/{total_cities:,} cities routed...")

# Complete the tour by returning to North Pole (0)
path.append(0)
elapsed = time.time() - start_time
print(f"⏱️ Tour construction complete in {elapsed:.2f} seconds!")

# Step 3: Compute Official Competition Score with Prime Rules
print("\n📊 [4/4] Evaluating Official Kaggle Penalized Score...")
total_cost = 0.0
for step in range(len(path) - 1):
    u, v = path[step], path[step + 1]
    dist = np.hypot(coords[u, 0] - coords[v, 0], coords[u, 1] - coords[v, 1])
    
    # 10th step penalty rule
    if (step + 1) % 10 == 0 and u not in primes:
        dist *= 1.10
        
    total_cost += dist

print(f"🏆 Final Calculated Score (Distance + Penalties): {total_cost:,.2f}")

# Step 4: Export Full Valid Submission
sub_df = pd.DataFrame({"Path": path})
sub_df.to_csv("submission_full.csv", index=False)
print(f"\n💾 Saved 100% compliant submission file -> 'submission_full.csv' (Rows: {len(sub_df):,})")