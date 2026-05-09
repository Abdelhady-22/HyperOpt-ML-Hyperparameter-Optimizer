# HyperOpt — ML Hyperparameter Optimizer

A Gradio web app that uses **Particle Swarm Optimization (PSO)** and **Genetic Algorithm (GA)** to automatically find the best hyperparameters for your machine learning models.

Upload a CSV, pick a model, and let the optimizer do the rest.

---

## Features

- **PSO engine** — best for continuous hyperparameters (learning rate, C, gamma)
- **GA engine** — best for discrete/categorical hyperparameters (n_estimators, kernel, max_depth)
- **Compare mode** — runs both engines on the same problem and declares a winner
- **Auto engine selection** — app recommends the right engine based on your model
- **Live log** — see every iteration update in real time
- **Convergence chart** — visual progress of the optimization
- **Python snippet** — copy-paste the best params directly into your code
- **Smart messages** — warnings about small datasets, low diversity, overfitting, and more

## Supported Models

| Model | Recommended engine | Task |
|---|---|---|
| Random Forest | GA | Classification + Regression |
| SVM | PSO | Classification + Regression |
| KNN | GA | Classification |
| XGBoost | Compare both | Classification + Regression |

---

## Project Structure

```
hyperopt/
├── app.py              # Gradio UI and main logic
├── pso_engine.py       # PSO optimizer class
├── ga_engine.py        # GA optimizer class
├── requirements.txt    # Python dependencies
├── .gitignore
└── README.md
```

---

## Quick Start

### 1. Clone the repo

```bash
git clone https://github.com/your-username/hyperopt.git
cd hyperopt
```

### 2. Create a virtual environment (recommended)

```bash
python -m venv venv

# Windows
venv\Scripts\activate

# macOS / Linux
source venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Run the app

```bash
python app.py
```

Open your browser at **http://localhost:7860**

---

## How to Use

1. **Upload a CSV file** — any tabular dataset with a target column
2. **Select the target column** — the column you want to predict
3. **Choose a model** — Random Forest, SVM, KNN, or XGBoost
4. **Choose an engine** — or leave it on Auto (recommended)
5. **Set iterations and CV folds** — more iterations = better results but slower
6. **Click Run** — watch the live log, then copy the Python snippet

### CSV format

Your CSV should look like this:

```
feature1,feature2,feature3,target
0.5,1.2,3.1,0
1.1,0.8,2.4,1
...
```

- Any number of feature columns (numeric or categorical — the app encodes them automatically)
- One target column (classification: up to 20 unique values; regression: continuous)
- No required column names — you pick the target in the UI

---

## Dataset Tips

| Dataset size | Recommendation |
|---|---|
| < 100 rows | Results may be unreliable — collect more data |
| 100–500 rows | Use 2–3 CV folds to keep runtime short |
| 500–5000 rows | Use 3–5 CV folds for reliable estimates |
| > 5000 rows | Consider 5 CV folds; runtime will increase |

---

## Engine Selection Guide

**Use PSO when:**
- Hyperparameters are continuous floats (e.g. learning rate, regularization C)
- You want fast convergence on smooth search spaces
- Model: SVM, Neural Network

**Use GA when:**
- Hyperparameters are integers or categorical (e.g. n_estimators, kernel type)
- You want good diversity and exploration
- Model: Random Forest, KNN

**Use Compare when:**
- You have mixed parameter types (e.g. XGBoost)
- You want to know which algorithm suits your problem
- You're doing research or benchmarking

---

## Deploy to Hugging Face Spaces (free)

1. Create a free account at [huggingface.co](https://huggingface.co)
2. Create a new Space → SDK: **Gradio**
3. Upload all project files
4. The app will be live at `https://huggingface.co/spaces/your-username/hyperopt`

---

## Extending the Project

### Add a new model

In `app.py`, add an entry to `SEARCH_SPACES`:

```python
"My Model": {
    "engine": "ga",       # "pso", "ga", or "compare"
    "task":   "both",     # "classification", "regression", or "both"
    "space": {
        "param1": {"type": "int",   "values": [10, 50, 100]},
        "param2": {"type": "cat",   "values": ["option_a", "option_b"]},
        "param3": {"type": "float", "min": 0.01, "max": 1.0, "steps": 20},
    },
    "reason": "Explanation shown to the user about why this engine was chosen."
}
```

Then add the model to `build_model()`.

### Tune the PSO parameters

In `pso_engine.py`:
- `n_particles` — more particles = better exploration, slower per iteration
- `w` — inertia weight (0.4–0.9). Lower = faster convergence, higher = more exploration
- `c1` — cognitive coefficient (how much a particle trusts its own best)
- `c2` — social coefficient (how much it follows the swarm's best)

### Tune the GA parameters

In `ga_engine.py`:
- `pop_size` — larger population = more diversity, slower per generation
- `mutation_rate` — 0.05–0.2 is typical. Higher if population collapses
- `crossover_rate` — 0.7–0.9 is typical

---

## Requirements

- Python 3.9+
- See `requirements.txt` for full list

Optional:
- `xgboost` — required only for XGBoost model support

---

## License

MIT License — free to use, modify, and distribute.
