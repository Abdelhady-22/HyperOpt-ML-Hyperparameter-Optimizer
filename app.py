import gradio as gr
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import io
import time
import traceback
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.svm import SVC, SVR
from sklearn.neighbors import KNeighborsClassifier
from sklearn.model_selection import cross_val_score
from sklearn.preprocessing import LabelEncoder

try:
    from xgboost import XGBClassifier, XGBRegressor
    XGBOOST_AVAILABLE = True
except ImportError:
    XGBOOST_AVAILABLE = False

from pso_engine import PSOOptimizer
from ga_engine import GAOptimizer


# ── Search space presets ──────────────────────────────────────────────────────

SEARCH_SPACES = {
    "Random Forest": {
        "engine":     "ga",
        "task":       "both",
        "space": {
            "n_estimators": {"type": "int", "values": [10, 50, 100, 200, 300, 500]},
            "max_depth":    {"type": "int", "values": [3, 5, 7, 10, 15, 20]},
            "min_samples_split": {"type": "int", "values": [2, 5, 10, 20]},
            "max_features": {"type": "cat", "values": ["sqrt", "log2", 0.5, 0.8]},
            "criterion":    {"type": "cat", "values": ["gini", "entropy"]},
        },
        "reason": "All hyperparameters are integers or categorical — GA is the best fit."
    },
    "SVM": {
        "engine": "pso",
        "task":   "both",
        "space": {
            "C":     {"type": "float", "min": 0.01, "max": 100.0, "steps": 30, "log": True},
            "gamma": {"type": "float", "min": 0.001, "max": 10.0, "steps": 30, "log": True},
        },
        "reason": "C and gamma are continuous values — PSO navigates this space efficiently."
    },
    "KNN": {
        "engine": "ga",
        "task":   "classification",
        "space": {
            "n_neighbors": {"type": "int", "values": [3, 5, 7, 9, 11, 15, 21]},
            "weights":     {"type": "cat", "values": ["uniform", "distance"]},
            "metric":      {"type": "cat", "values": ["euclidean", "manhattan", "minkowski"]},
            "p":           {"type": "int", "values": [1, 2]},
        },
        "reason": "All params are discrete or categorical — GA handles this perfectly."
    },
    "XGBoost": {
        "engine": "compare",
        "task":   "both",
        "space": {
            "n_estimators":  {"type": "int",   "values": [50, 100, 200, 300]},
            "max_depth":     {"type": "int",   "values": [3, 5, 7, 9]},
            "learning_rate": {"type": "float", "min": 0.01, "max": 0.3, "steps": 20},
            "subsample":     {"type": "float", "min": 0.5,  "max": 1.0, "steps": 10},
            "colsample_bytree": {"type": "float", "min": 0.5, "max": 1.0, "steps": 10},
        },
        "reason": "XGBoost has mixed discrete + continuous params — compare both engines to see which wins on your data."
    },
}


# ── Model builders ────────────────────────────────────────────────────────────

def build_model(model_name, params, task):
    p = {k: v for k, v in params.items()}  # copy
    if model_name == "Random Forest":
        # max_features can be float or string
        if isinstance(p.get("max_features"), float):
            pass  # fine as-is
        clf = RandomForestClassifier(**p, random_state=42, n_jobs=-1) if task == "classification" \
              else RandomForestRegressor(**p, random_state=42, n_jobs=-1)
        return clf
    elif model_name == "SVM":
        return SVC(**p, random_state=42) if task == "classification" else SVR(**p)
    elif model_name == "KNN":
        return KNeighborsClassifier(**p)
    elif model_name == "XGBoost":
        if not XGBOOST_AVAILABLE:
            raise RuntimeError("XGBoost not installed. Run: pip install xgboost")
        p["n_estimators"] = int(p["n_estimators"])
        p["max_depth"] = int(p["max_depth"])
        return XGBClassifier(**p, random_state=42, verbosity=0, n_jobs=-1) if task == "classification" \
               else XGBRegressor(**p, random_state=42, verbosity=0, n_jobs=-1)
    raise ValueError(f"Unknown model: {model_name}")


# ── Dataset analysis ──────────────────────────────────────────────────────────

def analyse_dataset(df, target_col):
    messages = []
    n_rows, n_cols = df.shape
    messages.append(f"✔ Dataset loaded — {n_rows:,} rows, {n_cols} columns")

    if n_rows < 100:
        messages.append(f"⚠ Only {n_rows} rows detected. Cross-validation results may be noisy — try to collect more data for reliable tuning.")
    elif n_rows < 500:
        messages.append(f"ℹ {n_rows} rows — moderate dataset. Results will be reasonable but more data always helps.")
    else:
        messages.append(f"✔ Dataset size looks good for hyperparameter tuning.")

    missing = df.isnull().sum().sum()
    if missing > 0:
        messages.append(f"⚠ {missing} missing values detected — they will be dropped. Consider imputing them for better results.")

    target_vals = df[target_col].nunique()
    task = "classification" if target_vals <= 20 else "regression"
    messages.append(f"✔ Target '{target_col}' — {target_vals} unique values → detected as {task} task")

    return messages, task


# ── Fitness function factory ──────────────────────────────────────────────────

def make_fitness_fn(X, y, model_name, task, cv=3):
    def fitness(params):
        try:
            # cast int params
            clean = {}
            for k, v in params.items():
                if isinstance(v, (np.integer,)):
                    v = int(v)
                if isinstance(v, (np.floating,)):
                    v = float(v)
                clean[k] = v
            model = build_model(model_name, clean, task)
            scoring = "accuracy" if task == "classification" else "r2"
            scores = cross_val_score(model, X, y, cv=cv, scoring=scoring, error_score=0.0)
            return float(scores.mean())
        except Exception:
            return 0.0
    return fitness


# ── Convergence chart ─────────────────────────────────────────────────────────

def make_chart(histories: dict, title="Convergence"):
    fig, ax = plt.subplots(figsize=(7, 3.5))
    colors = {"PSO": "#1D9E75", "GA": "#7F77DD"}
    for label, hist in histories.items():
        ax.plot(range(1, len(hist) + 1), hist,
                label=label, color=colors.get(label, "#888"),
                linewidth=2, marker="o", markersize=3)
    ax.set_xlabel("Iteration / Generation", fontsize=11)
    ax.set_ylabel("Best score", fontsize=11)
    ax.set_title(title, fontsize=12, fontweight="bold")
    ax.legend()
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=120)
    buf.seek(0)
    plt.close(fig)
    return buf


def make_chart_image(histories, title="Convergence"):
    buf = make_chart(histories, title)
    from PIL import Image
    return Image.open(buf)


# ── Python snippet export ─────────────────────────────────────────────────────

def build_snippet(model_name, params, task):
    lines = [
        f"# Best hyperparameters found by optimizer",
        f"# Model: {model_name} | Task: {task}",
        f"",
    ]
    if model_name == "Random Forest":
        cls = "RandomForestClassifier" if task == "classification" else "RandomForestRegressor"
        lines.append(f"from sklearn.ensemble import {cls}")
    elif model_name == "SVM":
        cls = "SVC" if task == "classification" else "SVR"
        lines.append(f"from sklearn.svm import {cls}")
    elif model_name == "KNN":
        lines.append("from sklearn.neighbors import KNeighborsClassifier")
        cls = "KNeighborsClassifier"
    elif model_name == "XGBoost":
        cls = "XGBClassifier" if task == "classification" else "XGBRegressor"
        lines.append(f"from xgboost import {cls}")

    param_str = ", ".join(f"{k}={repr(v)}" for k, v in params.items())
    lines.append(f"\nmodel = {cls}({param_str})")
    lines.append("model.fit(X_train, y_train)")
    return "\n".join(lines)


# ── Main run function ─────────────────────────────────────────────────────────

def run_optimization(csv_file, target_col, model_name, engine_choice,
                     n_iter, cv_folds, progress=gr.Progress()):

    log_lines = []
    chart_img = None
    snippet = ""
    summary = ""

    def log(msg):
        log_lines.append(msg)

    try:
        # ── Load data
        df = pd.read_csv(csv_file.name)
        df = df.dropna()

        if target_col not in df.columns:
            log(f"✘ Column '{target_col}' not found. Available: {list(df.columns)}")
            return "\n".join(log_lines), None, "", ""

        analyse_msgs, task = analyse_dataset(df, target_col)
        for m in analyse_msgs:
            log(m)

        # Encode
        X = df.drop(columns=[target_col])
        y = df[target_col]

        for col in X.select_dtypes(include="object").columns:
            X[col] = LabelEncoder().fit_transform(X[col].astype(str))
        if y.dtype == object:
            y = LabelEncoder().fit_transform(y.astype(str))

        X = X.values.astype(float)

        # ── Check model vs task
        if model_name == "KNN" and task == "regression":
            log("⚠ KNN is set to classification mode only. Switching task to classification.")
            task = "classification"

        # ── Space + engine recommendation
        preset = SEARCH_SPACES[model_name]
        space  = preset["space"]
        recommended_engine = preset["engine"]
        log(f"\nℹ Engine recommendation: {recommended_engine.upper()} — {preset['reason']}")

        # Override if user forced a choice
        engine = engine_choice if engine_choice != "Auto (recommended)" else recommended_engine
        if engine_choice != "Auto (recommended)":
            log(f"ℹ You selected {engine.upper()} manually — overriding recommendation.")

        log(f"\n── Starting optimization ──")
        fitness_fn = make_fitness_fn(X, y, model_name, task, cv=int(cv_folds))

        histories = {}
        results = {}

        def run_pso():
            log("\n")
            opt = PSOOptimizer(space, n_particles=15, max_iter=int(n_iter))
            params, score, hist = opt.run(fitness_fn, log_fn=log)
            histories["PSO"] = hist
            results["PSO"] = (params, score)

        def run_ga():
            log("\n")
            opt = GAOptimizer(space, pop_size=15, generations=int(n_iter))
            params, score, hist = opt.run(fitness_fn, log_fn=log)
            histories["GA"] = hist
            results["GA"] = (params, score)

        if engine in ("pso", "PSO"):
            run_pso()
        elif engine in ("ga", "GA"):
            run_ga()
        elif engine in ("compare", "Compare both"):
            log("ℹ Compare mode — running PSO first, then GA on the same problem.")
            run_pso()
            run_ga()

        # ── Results & messages
        log("\n── Results ──")

        if "compare" in engine.lower() or len(results) == 2:
            pso_score = results["PSO"][1]
            ga_score  = results["GA"][1]
            winner    = "PSO" if pso_score >= ga_score else "GA"
            loser     = "GA"  if winner == "PSO" else "PSO"
            log(f"\n🏆 Winner: {winner} — score {max(pso_score, ga_score):.4f}")
            log(f"   {loser} scored {min(pso_score, ga_score):.4f} ({abs(pso_score-ga_score):.4f} gap)")
            if winner == "PSO":
                log("   PSO won because continuous params respond well to velocity-based search.")
            else:
                log("   GA won because its crossover operator explores discrete combinations better.")
            best_params = results[winner][0]
            best_score  = results[winner][1]
            chart_title = f"PSO vs GA — {model_name}"
        else:
            eng_key = "PSO" if "pso" in engine.lower() else "GA"
            best_params, best_score = results[eng_key]
            chart_title = f"{eng_key} convergence — {model_name}"

            # Contextual tips
            hist = histories[eng_key]
            gain = hist[-1] - hist[0]
            if gain < 0.005:
                log(f"\nℹ Score barely improved (+{gain:.4f}). Your default params may already be near-optimal, or try more iterations.")
            elif gain > 0.05:
                log(f"\n✔ Good improvement (+{gain:.4f} over {len(hist)} iterations). Consider running more iterations to squeeze out more.")

            if best_score < 0.6:
                log("⚠ Score below 0.6 — the model may not suit this dataset. Try a different model type.")
            elif best_score > 0.95:
                log("⚠ Score above 0.95 — double-check for data leakage or class imbalance.")

        # ── Snippet
        snippet = build_snippet(model_name, best_params, task)

        # ── Chart
        chart_img = make_chart_image(histories, title=chart_title)

        # ── Summary line
        summary = f"Best score: {best_score:.4f} | Model: {model_name} | Task: {task}"
        log(f"\n{summary}")
        log("✔ Copy the Python snippet below to use these params in your own code.")

    except Exception as e:
        log(f"\n✘ Error: {e}")
        log(traceback.format_exc())

    return "\n".join(log_lines), chart_img, snippet, summary


# ── Gradio UI ─────────────────────────────────────────────────────────────────

def get_columns(csv_file):
    if csv_file is None:
        return gr.update(choices=[], value=None)
    try:
        df = pd.read_csv(csv_file.name, nrows=5)
        cols = list(df.columns)
        return gr.update(choices=cols, value=cols[-1])
    except Exception:
        return gr.update(choices=[], value=None)


with gr.Blocks(title="HyperOpt — PSO & GA Tuner", theme=gr.themes.Soft()) as demo:

    gr.Markdown("""
# HyperOpt — ML Hyperparameter Optimizer
**Upload a CSV → choose a model → let PSO or GA find the best hyperparameters automatically.**
""")

    with gr.Row():
        with gr.Column(scale=1):
            gr.Markdown("### 1. Upload your dataset")
            csv_file = gr.File(label="CSV file", file_types=[".csv"])
            target_col = gr.Dropdown(label="Target column (what to predict)", choices=[], interactive=True)
            csv_file.change(get_columns, inputs=csv_file, outputs=target_col)

            gr.Markdown("### 2. Choose model & engine")
            model_name = gr.Radio(
                choices=list(SEARCH_SPACES.keys()),
                value="Random Forest",
                label="Model"
            )
            engine_choice = gr.Radio(
                choices=["Auto (recommended)", "PSO", "GA", "Compare both"],
                value="Auto (recommended)",
                label="Optimization engine"
            )

            gr.Markdown("### 3. Settings")
            n_iter   = gr.Slider(10, 100, value=30, step=5, label="Iterations / Generations")
            cv_folds = gr.Slider(2, 10,  value=3,  step=1, label="Cross-validation folds")

            run_btn = gr.Button("Run optimization", variant="primary")

        with gr.Column(scale=2):
            gr.Markdown("### Live log")
            log_box = gr.Textbox(
                label="", lines=22, max_lines=22,
                interactive=False, show_copy_button=True
            )

    with gr.Row():
        with gr.Column():
            gr.Markdown("### Convergence chart")
            chart_out = gr.Image(label="", type="pil")

        with gr.Column():
            gr.Markdown("### Result summary")
            summary_out = gr.Textbox(label="", lines=2, interactive=False)
            gr.Markdown("### Python snippet — paste into your code")
            snippet_out = gr.Code(language="python", label="")

    run_btn.click(
        fn=run_optimization,
        inputs=[csv_file, target_col, model_name, engine_choice, n_iter, cv_folds],
        outputs=[log_box, chart_out, snippet_out, summary_out],
    )

    gr.Markdown("""
---
**Tips**
- For small datasets (< 200 rows) use 2–3 CV folds to keep runtime short.
- *Compare both* mode runs PSO then GA and tells you which won and why.
- Copy the Python snippet and paste it directly into your training script.
- XGBoost must be installed separately: `pip install xgboost`
""")


if __name__ == "__main__":
    demo.launch(share=False)
