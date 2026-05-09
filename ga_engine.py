import random
import numpy as np


class GAOptimizer:
    """
    Genetic Algorithm engine for hyperparameter tuning.
    Supports integer, categorical, and float search spaces.
    Each chromosome is a list of gene indices (int/cat) or float values.
    """

    def __init__(self, search_space, pop_size=20, generations=30,
                 mutation_rate=0.1, crossover_rate=0.8):
        """
        search_space: dict of param specs. Three gene types:
            int:   {"type": "int",   "values": [10, 50, 100, 200]}
            cat:   {"type": "cat",   "values": ["rbf", "linear", "poly"]}
            float: {"type": "float", "min": 0.1, "max": 1.0, "steps": 20}

        Example:
            {
                "n_estimators": {"type": "int",   "values": [10, 50, 100, 200, 500]},
                "max_depth":    {"type": "int",   "values": [3, 5, 7, 10, 15, None]},
                "criterion":    {"type": "cat",   "values": ["gini", "entropy"]},
                "max_features": {"type": "float", "min": 0.1, "max": 1.0, "steps": 10}
            }
        """
        self.space = search_space
        self.param_names = list(search_space.keys())
        self.pop_size = pop_size
        self.generations = generations
        self.mutation_rate = mutation_rate
        self.crossover_rate = crossover_rate

        # Build value lists for each gene
        self.gene_values = {}
        for name, spec in search_space.items():
            if spec["type"] in ("int", "cat"):
                self.gene_values[name] = spec["values"]
            elif spec["type"] == "float":
                steps = spec.get("steps", 20)
                self.gene_values[name] = list(
                    np.linspace(spec["min"], spec["max"], steps)
                )

        self.chrom_length = len(self.param_names)
        self.history = []
        self.best_params = None
        self.best_score = None

    def _random_chromosome(self):
        return [random.randint(0, len(self.gene_values[n]) - 1)
                for n in self.param_names]

    def _decode(self, chromosome):
        config = {}
        for i, name in enumerate(self.param_names):
            idx = min(chromosome[i], len(self.gene_values[name]) - 1)
            val = self.gene_values[name][idx]
            if isinstance(val, float):
                val = round(val, 6)
            config[name] = val
        return config

    def _crossover(self, parent1, parent2):
        if random.random() > self.crossover_rate:
            return parent1[:], parent2[:]
        point = random.randint(1, self.chrom_length - 1)
        child1 = parent1[:point] + parent2[point:]
        child2 = parent2[:point] + parent1[point:]
        return child1, child2

    def _mutate(self, chromosome):
        mutated = chromosome[:]
        for i, name in enumerate(self.param_names):
            if random.random() < self.mutation_rate:
                mutated[i] = random.randint(0, len(self.gene_values[name]) - 1)
        return mutated

    def _roulette_select(self, population, scores):
        min_score = min(scores)
        shifted = [s - min_score + 1e-6 for s in scores]
        total = sum(shifted)
        probs = [s / total for s in shifted]
        return random.choices(population, weights=probs, k=2)

    def _diversity(self, population, scores):
        """Return a diversity warning if population has collapsed."""
        unique = len(set(tuple(c) for c in population))
        ratio = unique / len(population)
        if ratio < 0.3:
            return f" ⚠ low diversity ({int(ratio*100)}%) — consider higher mutation rate"
        return ""

    def run(self, fitness_fn, log_fn=None):
        """
        fitness_fn: callable that accepts a param dict and returns a float score (higher = better)
        log_fn:     optional callable(message: str) for live UI updates
        Returns:    (best_params dict, best_score float, history list)
        """
        def log(msg):
            if log_fn:
                log_fn(msg)

        population = [self._random_chromosome() for _ in range(self.pop_size)]
        scores = [fitness_fn(self._decode(c)) for c in population]

        best_idx = int(np.argmax(scores))
        best_chrom = population[best_idx][:]
        best_score = scores[best_idx]

        self.history = []
        log(f"▶ GA started — population {self.pop_size}, {self.generations} generations")
        log(f"  Parameters: {', '.join(self.param_names)}")
        log(f"  Initial best: {best_score:.4f}")

        for gen in range(self.generations):
            new_population = []

            # Elitism — carry best chromosome forward
            new_population.append(best_chrom[:])

            while len(new_population) < self.pop_size:
                p1, p2 = self._roulette_select(population, scores)
                c1, c2 = self._crossover(p1, p2)
                new_population.extend([self._mutate(c1), self._mutate(c2)])

            population = new_population[:self.pop_size]
            scores = [fitness_fn(self._decode(c)) for c in population]

            gen_best_idx = int(np.argmax(scores))
            if scores[gen_best_idx] > best_score:
                best_score = scores[gen_best_idx]
                best_chrom = population[gen_best_idx][:]

            self.history.append(best_score)

            diversity_msg = self._diversity(population, scores)
            log(f"  Generation {gen+1:3d}/{self.generations} — best: {best_score:.4f}{diversity_msg}")

        self.best_params = self._decode(best_chrom)
        self.best_score = best_score

        log(f"\n✔ GA complete — best score: {best_score:.4f}")
        log(f"  Best params: {self.best_params}")

        return self.best_params, self.best_score, self.history
