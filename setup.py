from setuptools import setup, find_packages

setup(
    name="hyperopt-pso-ga",
    version="1.0.0",
    description="ML hyperparameter optimization using PSO and Genetic Algorithm",
    author="Your Name",
    python_requires=">=3.9",
    py_modules=["app", "pso_engine", "ga_engine"],
    install_requires=[
        "gradio>=4.0.0",
        "numpy>=1.24.0",
        "pandas>=2.0.0",
        "scikit-learn>=1.3.0",
        "matplotlib>=3.7.0",
        "Pillow>=10.0.0",
    ],
    extras_require={
        "xgboost": ["xgboost>=2.0.0"],
    },
)
