"""
setup.py — install project as editable package so imports work correctly.
"""
from setuptools import setup, find_packages

setup(
    name="predictive_maintenance",
    version="1.0.0",
    description="Predictive Maintenance Engine for Industrial Machinery",
    packages=find_packages(),
    python_requires=">=3.9",
    install_requires=[
        "numpy>=1.24.0",
        "pandas>=2.0.0",
        "scikit-learn>=1.3.0",
        "scipy>=1.11.0",
        "tensorflow>=2.13.0",
        "fastapi>=0.104.0",
        "uvicorn[standard]>=0.24.0",
        "pydantic>=2.4.0",
        "python-multipart>=0.0.6",
        "streamlit>=1.28.0",
        "plotly>=5.17.0",
        "joblib>=1.3.0",
        "matplotlib>=3.7.0",
        "seaborn>=0.12.0",
        "tqdm>=4.66.0",
        "httpx>=0.25.0",
        "requests>=2.31.0",
    ],
)
