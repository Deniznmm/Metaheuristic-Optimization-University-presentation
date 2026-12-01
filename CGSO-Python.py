"""
CGSO - Clustering based Glowworm Swarm Optimization
=====================================================
Implementation of the algorithm proposed in:
"A New Clustering Approach based on Glowworm Swarm Optimization"
by Ibrahim Aljarah and Simone A. Ludwig (IEEE CEC 2013)

Author: Auto-generated implementation
"""

import numpy as np
from sklearn.datasets import load_iris
from sklearn.preprocessing import MinMaxScaler
from scipy.spatial.distance import cdist
import warnings
warnings.filterwarnings("ignore")


# ─────────────────────────────────────────────────────────────
#  Evaluation Metrics
# ─────────────────────────────────────────────────────────────

def compute_entropy(labels_pred, labels_true):
    """
    Compute clustering entropy (Eq. 12 & 13 in paper).
    Lower is better. Perfect = 0.
    """
    n = len(labels_pred)
    unique_clusters = np.unique(labels_pred)
    unique_classes  = np.unique(labels_true)
    q = len(unique_classes)

    total_entropy = 0.0
    for cj in unique_clusters:
        mask   = labels_pred == cj
        size_j = np.sum(mask)
        if size_j == 0:
            continue
        e_cj = 0.0
        for li in unique_classes:
            p = np.sum((labels_pred == cj) & (labels_true == li)) / size_j
            if p > 0:
                e_cj -= p * np.log(p)
        # Normalise by log(q) as in paper
        if q > 1:
            e_cj /= np.log(q)
        total_entropy += (size_j / n) * e_cj
    return total_entropy


def compute_purity(labels_pred, labels_true):
    """
    Compute clustering purity (Eq. 14 in paper).
    Higher is better. Perfect = 1.
    """
    n = len(labels_pred)
    unique_clusters = np.unique(labels_pred)
    unique_classes  = np.unique(labels_true)

    total = 0
    for cj in unique_clusters:
        counts = [np.sum((labels_pred == cj) & (labels_true == li))
                  for li in unique_classes]
        total += max(counts)
    return total / n


# ─────────────────────────────────────────────────────────────
#  Glowworm
# ─────────────────────────────────────────────────────────────

class Glowworm:
    """Represents a single glowworm agent."""

    def __init__(self, position: np.ndarray, luciferin_init: float = 5.0):
        self.position   = position.copy()       # d-dimensional position vector
        self.luciferin  = luciferin_init        # current luciferin level  L_j
        self.fitness    = 0.0                   # current fitness value    F_j
        self.coverage   = []                    # indices of covered data instances
        self.intra_dist = 0.0                   # sum of distances to covered pts

    def update_coverage(self, data: np.ndarray, rs: float):
        """
        Find all data instances within local range rs and
        compute intra-distance (Eq. 8).
        """
        dists = np.linalg.norm(data - self.position, axis=1)
        self.coverage   = list(np.where(dists < rs)[0])
        if self.coverage:
            self.intra_dist = float(np.sum(dists[self.coverage]))
        else:
            self.intra_dist = 0.0


# ─────────────────────────────────────────────────────────────
#  CGSO Main Class
# ─────────────────────────────────────────────────────────────

class CGSO:
    """
    Clustering based Glowworm Swarm Optimization (CGSO).

    Parameters
    ----------
    n_glowworms   : int   – swarm size m (paper default: 1000)
    max_iter      : int   – maximum iterations (paper default: 200)
    rs            : float – radial sensor / local range
    rho           : float – luciferin decay constant  ρ ∈ (0,1)  (paper: 0.4)
    gamma         : float – luciferin enhancement fraction γ       (paper: 0.6)
    step_size     : float – movement step size s                   (paper: 0.03)
    luciferin_init: float – initial luciferin level L0             (paper: 5.0)
    fitness_fn    : str   – 'F1', 'F2', or 'F3'
    min_centroids : int   – stop when |c| falls below this value
    random_state  : int   – reproducibility seed
    """

    def __init__(
        self,
        n_glowworms:    int   = 200,
        max_iter:       int   = 200,
        rs:             float = 0.15,
        rho:            float = 0.4,
        gamma:          float = 0.6,
        step_size:      float = 0.03,
        luciferin_init: float = 5.0,
        fitness_fn:     str   = "F1",
        min_centroids:  int   = 1,
        random_state:   int   = 42,
    ):
        self.n_glowworms    = n_glowworms
        self.max_iter       = max_iter
        self.rs             = rs
        self.rho            = rho
        self.gamma          = gamma
        self.step_size      = step_size
        self.luciferin_init = luciferin_init
        self.fitness_fn     = fitness_fn
        self.min_centroids  = min_centroids
        self.random_state   = random_state

        # Results populated after fit()
        self.centroids_      = None   # final centroid array  (k × d)
        self.labels_         = None   # cluster label per data instance
        self.n_clusters_     = None
        self.history_        = []     # SSE per iteration for convergence plot

    # ── private helpers ──────────────────────────────────────

    def _compute_sse(self, data: np.ndarray, centroids: np.ndarray) -> float:
        """Sum of Squared Errors between data points and their nearest centroid (Eq.6)."""
        if len(centroids) == 0:
            return 1e9
        dists   = cdist(data, centroids)          # n × k
        nearest = np.min(dists, axis=1)
        return float(np.sum(nearest ** 2))

    def _compute_inter_dist(self, centroids: np.ndarray) -> float:
        """Sum of squared pairwise distances between centroids (Eq.7)."""
        if len(centroids) < 2:
            return 0.0
        total = 0.0
        for i in range(len(centroids)):
            for j in range(i + 1, len(centroids)):
                total += np.linalg.norm(centroids[i] - centroids[j]) ** 2
        return total

    def _fitness(self, gw: Glowworm, n: int,
                 max_intra: float, sse: float, inter: float) -> float:
        """
        Evaluate one of the three fitness functions (Eq. 9 / 10 / 11).
        All functions maximise coverage and minimise intra-distance.
        """
        coverage_norm = len(gw.coverage) / n if n > 0 else 0.0
        intra_norm    = (gw.intra_dist / max_intra) if max_intra > 0 else 1e-9

        eps = 1e-9
        if self.fitness_fn == "F1":
            # Eq. 9: minimise SSE
            denom = (sse + eps) * (intra_norm + eps)
            return coverage_norm / denom

        elif self.fitness_fn == "F2":
            # Eq. 10: maximise InterDist
            return (inter + eps) * coverage_norm / (intra_norm + eps)

        else:  # F3
            # Eq. 11: maximise InterDist AND minimise SSE
            denom = (sse + eps) * (intra_norm + eps)
            return (inter + eps) * coverage_norm / denom

    def _build_centroid_set(self, swarm, by_fitness: bool = True):
        """
        Select disjoint candidate centroids.
        During init → sort by coverage size; afterwards → sort by fitness.
        Pair-wise distance must be > rs (Eq. discussed in Section IV-B).
        """
        if by_fitness:
            ordered = sorted(swarm, key=lambda g: g.fitness, reverse=True)
        else:
            ordered = sorted(swarm, key=lambda g: len(g.coverage), reverse=True)

        centroids = []
        positions = []
        for gw in ordered:
            if len(gw.coverage) == 0:
                continue
            too_close = any(
                np.linalg.norm(gw.position - p) <= self.rs
                for p in positions
            )
            if not too_close:
                centroids.append(gw)
                positions.append(gw.position)
        return centroids

    def _assign_labels(self, data: np.ndarray, centroids: np.ndarray) -> np.ndarray:
        """Assign each data point to the nearest centroid."""
        dists = cdist(data, centroids)
        return np.argmin(dists, axis=1)

    # ── public API ───────────────────────────────────────────

    def fit(self, data: np.ndarray, verbose: bool = True):
        """
        Run CGSO on *data* (n × d numpy array, should be normalised).

        Returns self for method chaining.
        """
        rng = np.random.default_rng(self.random_state)
        n, d = data.shape

        data_min = data.min(axis=0)
        data_max = data.max(axis=0)

        # ── Phase 1: Initialisation ──────────────────────────
        swarm = []
        for _ in range(self.n_glowworms):
            pos = rng.uniform(data_min, data_max, size=d)
            gw  = Glowworm(pos, self.luciferin_init)
            gw.update_coverage(data, self.rs)
            swarm.append(gw)

        # Initial candidate centroid set (by coverage size)
        cand = self._build_centroid_set(swarm, by_fitness=False)
        if len(cand) == 0:
            cand = [max(swarm, key=lambda g: len(g.coverage))]

        centroid_pos = np.array([c.position for c in cand])
        sse   = self._compute_sse(data, centroid_pos)
        inter = self._compute_inter_dist(centroid_pos)

        if verbose:
            print(f"Init  | #Centroids={len(cand):3d} | SSE={sse:.4f} | InterDist={inter:.4f}")

        # ── Iterative Process ────────────────────────────────
        for iteration in range(self.max_iter):

            # Step A: compute max_intra for normalisation
            max_intra = max((gw.intra_dist for gw in swarm), default=1e-9)
            max_intra = max(max_intra, 1e-9)

            # Step B: evaluate fitness and update luciferin (Eq. 1)
            for gw in swarm:
                gw.fitness  = self._fitness(gw, n, max_intra, sse, inter)
                gw.luciferin = (
                    (1 - self.rho) * gw.luciferin
                    + self.gamma   * gw.fitness
                )

            # Step C: movement
            for gw in swarm:
                # Neighborhood set: closer than rs AND higher luciferin (Eq. 2)
                neighbors = [
                    z for z in swarm
                    if z is not gw
                    and np.linalg.norm(gw.position - z.position) < self.rs
                    and z.luciferin > gw.luciferin
                ]
                if not neighbors:
                    continue

                # Probabilities (Eq. 3)
                diffs = np.array([z.luciferin - gw.luciferin for z in neighbors])
                probs = diffs / diffs.sum()

                # Roulette-wheel selection
                chosen_idx = rng.choice(len(neighbors), p=probs)
                chosen     = neighbors[chosen_idx]

                # Move toward chosen neighbour (Eq. 4)
                diff = chosen.position - gw.position
                dist = np.linalg.norm(diff) + 1e-12
                gw.position = gw.position + self.step_size * (diff / dist)
                gw.position = np.clip(gw.position, data_min, data_max)

                # Refresh coverage after move
                gw.update_coverage(data, self.rs)

            # Step D: rebuild candidate centroid set (by fitness)
            cand = self._build_centroid_set(swarm, by_fitness=True)
            if len(cand) == 0:
                cand = [max(swarm, key=lambda g: g.fitness)]

            centroid_pos = np.array([c.position for c in cand])
            sse   = self._compute_sse(data, centroid_pos)
            inter = self._compute_inter_dist(centroid_pos)
            self.history_.append(sse)

            if verbose and (iteration + 1) % 20 == 0:
                print(
                    f"Iter {iteration+1:3d} | "
                    f"#Centroids={len(cand):3d} | "
                    f"SSE={sse:.4f} | InterDist={inter:.4f}"
                )

            # Termination: centroid set shrank below minimum
            if len(cand) <= self.min_centroids:
                if verbose:
                    print(f"Early stop at iteration {iteration+1}: #centroids={len(cand)}")
                break

        # ── Store final results ──────────────────────────────
        self.centroids_  = centroid_pos
        self.labels_     = self._assign_labels(data, self.centroids_)
        self.n_clusters_ = len(self.centroids_)
        return self

    def predict(self, data: np.ndarray) -> np.ndarray:
        """Assign new data points to the nearest discovered centroid."""
        assert self.centroids_ is not None, "Call fit() first."
        return self._assign_labels(data, self.centroids_)


# ─────────────────────────────────────────────────────────────
#  Demo / Benchmark
# ─────────────────────────────────────────────────────────────

def run_benchmark():
    """
    Reproduce the paper's evaluation on the Iris dataset
    using all three fitness functions and compare to K-Means.
    """
    from sklearn.cluster import KMeans

    # ── Load & normalise Iris ────────────────────────────────
    iris       = load_iris()
    X          = iris.data
    y_true     = iris.target
    scaler     = MinMaxScaler()
    X_scaled   = scaler.fit_transform(X)

    print("=" * 60)
    print("  CGSO Benchmark on Iris Dataset (25 independent runs)")
    print("=" * 60)

    results = {}

    for fn in ["F1", "F2", "F3"]:
        purities   = []
        entropies  = []
        n_clusters = []

        for seed in range(25):
            model = CGSO(
                n_glowworms=200,
                max_iter=200,
                rs=0.15,
                rho=0.4,
                gamma=0.6,
                step_size=0.03,
                luciferin_init=5.0,
                fitness_fn=fn,
                min_centroids=1,
                random_state=seed,
            )
            model.fit(X_scaled, verbose=False)

            purities.append(compute_purity(model.labels_, y_true))
            entropies.append(compute_entropy(model.labels_, y_true))
            n_clusters.append(model.n_clusters_)

        results[fn] = {
            "purity_mean":   np.mean(purities),
            "purity_std":    np.std(purities),
            "purity_best":   np.max(purities),
            "entropy_mean":  np.mean(entropies),
            "entropy_std":   np.std(entropies),
            "entropy_best":  np.min(entropies),
            "n_clusters":    np.mean(n_clusters),
        }

        print(f"\nCGSO-{fn}:")
        print(f"  Purity  : {np.mean(purities):.3f} ± {np.std(purities):.3f}  [best: {np.max(purities):.3f}]")
        print(f"  Entropy : {np.mean(entropies):.3f} ± {np.std(entropies):.3f}  [best: {np.min(entropies):.3f}]")
        print(f"  Avg #clusters: {np.mean(n_clusters):.1f}")

    # ── K-Means baseline ─────────────────────────────────────
    km_purities  = []
    km_entropies = []
    for seed in range(25):
        km = KMeans(n_clusters=3, random_state=seed, n_init=10)
        km.fit(X_scaled)
        km_purities.append(compute_purity(km.labels_, y_true))
        km_entropies.append(compute_entropy(km.labels_, y_true))

    print(f"\nK-Means (k=3):")
    print(f"  Purity  : {np.mean(km_purities):.3f} ± {np.std(km_purities):.3f}")
    print(f"  Entropy : {np.mean(km_entropies):.3f} ± {np.std(km_entropies):.3f}")

    print("\n" + "=" * 60)
    print("  Paper reference values (Iris, CGSO-F1):")
    print("    Purity  ≈ 0.919 ± 0.090  [best: 0.933]")
    print("    Entropy ≈ 0.209 ± 0.018  [best: 0.170]")
    print("=" * 60)

    return results


if __name__ == "__main__":
    run_benchmark()
