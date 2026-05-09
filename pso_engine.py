import numpy as np
import random


class PSOOptimizer:
    """
    Particle Swarm Optimization engine for hyperparameter tuning.
    Supports continuous (float) search spaces.
    """

    def __init__(self, search_space, n_particles=20, max_iter=30, w=0.7, c1=2.0, c2=2.0):
        """
        search_space: dict of {param_name: {"type": "float", "min": x, "max": y}}
        Example:
            {
                "C":       {"type": "float", "min": 0.01, "max": 100.0},
                "gamma":   {"type": "float", "min": 0.001, "max": 10.0},
                "dropout": {"type": "float", "min": 0.1,  "max": 0.9}
            }
        """
        self.space = search_space
        self.param_names = list(search_space.keys())
        self.n_particles = n_particles
        self.max_iter = max_iter
        self.w = w
        self.c1 = c1
        self.c2 = c2
        self.dimensions = len(self.param_names)

        self.lower = np.array([search_space[p]["min"] for p in self.param_names])
        self.upper = np.array([search_space[p]["max"] for p in self.param_names])

        self.history = []
        self.best_params = None
        self.best_score = None

    def _decode(self, position):
        """Convert a position vector to a param dict, applying log scale if needed."""
        config = {}
        for i, name in enumerate(self.param_names):
            spec = self.space[name]
            val = float(position[i])
            if spec.get("log", False):
                val = 10 ** val
            config[name] = round(val, 6)
        return config

    def run(self, fitness_fn, log_fn=None):
        """
        fitness_fn: callable that accepts a param dict and returns a float score (higher = better)
        log_fn:     optional callable(message: str) for live UI updates
        Returns:    (best_params dict, best_score float, history list)
        """
        def log(msg):
            if log_fn:
                log_fn(msg)

        lower = self.lower.copy()
        upper = self.upper.copy()

        # Apply log scale bounds
        for i, name in enumerate(self.param_names):
            if self.space[name].get("log", False):
                lower[i] = np.log10(max(lower[i], 1e-10))
                upper[i] = np.log10(upper[i])

        # Initialise swarm
        particles = np.random.uniform(lower, upper, (self.n_particles, self.dimensions))
        velocities = np.random.uniform(-0.5, 0.5, (self.n_particles, self.dimensions))

        pbest = particles.copy()
        pbest_scores = np.array([fitness_fn(self._decode(p)) for p in particles])

        gbest_idx = np.argmax(pbest_scores)
        gbest = pbest[gbest_idx].copy()
        gbest_score = pbest_scores[gbest_idx]

        self.history = []
        log(f"▶ PSO started — {self.n_particles} particles, {self.max_iter} iterations")
        log(f"  Parameters: {', '.join(self.param_names)}")
        log(f"  Initial best: {gbest_score:.4f}")

        for iteration in range(self.max_iter):
            for i in range(self.n_particles):
                r1 = random.random()
                r2 = random.random()

                velocities[i] = (
                    self.w * velocities[i]
                    + self.c1 * r1 * (pbest[i] - particles[i])
                    + self.c2 * r2 * (gbest - particles[i])
                )

                particles[i] = np.clip(particles[i] + velocities[i], lower, upper)
                score = fitness_fn(self._decode(particles[i]))

                if score > pbest_scores[i]:
                    pbest[i] = particles[i].copy()
                    pbest_scores[i] = score

            best_idx = np.argmax(pbest_scores)
            if pbest_scores[best_idx] > gbest_score:
                gbest = pbest[best_idx].copy()
                gbest_score = pbest_scores[best_idx]

            self.history.append(gbest_score)

            # Convergence hint
            hint = ""
            if iteration > 5:
                recent = self.history[-5:]
                if max(recent) - min(recent) < 0.001:
                    hint = " — swarm converging"

            log(f"  Iteration {iteration+1:3d}/{self.max_iter} — best: {gbest_score:.4f}{hint}")

        self.best_params = self._decode(gbest)
        self.best_score = gbest_score

        log(f"\n✔ PSO complete — best score: {gbest_score:.4f}")
        log(f"  Best params: {self.best_params}")

        return self.best_params, self.best_score, self.history
