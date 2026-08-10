"""KLAM21-K: Korean Cold Air Drainage Model"""

from setuptools import setup, find_packages

with open("README.md", "r", encoding="utf-8") as f:
    long_description = f.read()

setup(
    name="klam21-korea",
    version="5.1.0",
    author="Yongseok Kwon",
    author_email="yongseok.kwon@klam21k.org",
    description="Korean adaptation of the German KLAM_21 cold air drainage model",
    long_description=long_description,
    long_description_content_type="text/markdown",
    url="https://github.com/vomseok/KLAM21-K",
    packages=find_packages(),
    python_requires=">=3.9",
    install_requires=[
        "numpy>=1.21",
    ],
    extras_require={
        "qgis": [],  # QGIS provides its own Python environment
        "dev": [
            "pytest>=7.0",
        ],
    },
    classifiers=[
        "Development Status :: 4 - Beta",
        "Intended Audience :: Science/Research",
        "License :: OSI Approved :: MIT License",
        "Programming Language :: Python :: 3",
        "Programming Language :: Python :: 3.9",
        "Programming Language :: Python :: 3.10",
        "Programming Language :: Python :: 3.11",
        "Programming Language :: Python :: 3.12",
        "Topic :: Scientific/Engineering :: Atmospheric Science",
        "Topic :: Scientific/Engineering :: GIS",
    ],
    keywords="cold-air-drainage, KLAM21, urban-climate, QGIS, Korea",
)
