from setuptools import setup, find_packages

setup(
    name="pssp",
    version="0.1.0",
    description="Per-residue protein secondary structure prediction",
    packages=find_packages(),
    python_requires=">=3.10",
    install_requires=[
        "torch>=2.0",
        "numpy>=1.24",
        "pandas>=2.0",
        "fastapi>=0.110",
        "pydantic>=2.6",
        "uvicorn[standard]>=0.27",
        "pyyaml>=6.0",
    ],
    extras_require={"dev": ["pytest>=7.0", "ruff>=0.1"]},
)
