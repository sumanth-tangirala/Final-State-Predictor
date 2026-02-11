"""Setup script for final_state_prediction package."""

from setuptools import setup, find_packages

setup(
    name="final_state_prediction",
    version="0.1.0",
    description="Endpoint prediction baselines for trajectory forecasting on Riemannian manifolds",
    packages=find_packages(),
    python_requires=">=3.9.0",
    install_requires=[
        "torch>=2.0.0",
        "numpy>=1.20.0",
        "hydra-core>=1.3.0",
        "omegaconf>=2.3.0",
    ],
    extras_require={
        "test": [
            "pytest>=7.0.0",
            "pytest-cov>=4.0.0",
        ],
    },
)
