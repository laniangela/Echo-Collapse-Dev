from setuptools import setup, find_packages

setup(
    name="echo_collapse",
    version="0.1.0",
    packages=find_packages(),
    install_requires=[
        "pyyaml>=6.0",
        "openai>=1.0",
        "numpy>=1.26",
        "scipy>=1.12",
    ],
)
