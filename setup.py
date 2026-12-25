import runpy
from pathlib import Path

from setuptools import setup, find_packages

version_file = Path(__file__).resolve().parent / "robert" / "_version.py"
version = runpy.run_path(str(version_file))["ROBERT_VERSION"]
base_requirements, optional_requirements = runpy.run_path(
    str(version_file.parents[1] / "packaging_dependencies.py"))["dependency_groups"]()

setup(
    name="robert",
    version=version,
    packages=find_packages(exclude=["tests"]),
    package_data={
        "robert": [
            "icons/*",
        ],
        "robert.gui_easyrob": [
            "assets/*.gif",
            "web/*.html",
            "web/*.css",
            "web/*.js",
            "web/*.gif",
            "web/*.png",
            "tutorials/*.md",
            "tutorials/tutorial_images/*/*.png",
        ],
        "robert.gui_easyrob.bot": [
            "knowledge/*.json",
            "knowledge_sources/*.json",
        ],
    },
    license="MIT",
    description="Refiner and Optimizer of a Bunch of Existing Regression Tools",
    long_description="Documentation in Read The Docs: https://robert.readthedocs.io",
    long_description_content_type="text/markdown",
    author="Juan V. Alegre Requena, David Dalmau",
    author_email="jv.alegre@csic.es",
    keywords=[
        "workflows",
        "machine learning",
        "cheminformatics",
        "data curation",
        "prediction",
        "automated",
    ],
    url="https://github.com/TheAlegreGroup/robert",
    download_url=f"https://github.com/TheAlegreGroup/robert/archive/refs/tags/{version}.tar.gz",
    classifiers=[
        "Development Status :: 5 - Production/Stable", # Chose either "3 - Alpha", "4 - Beta" or "5 - Production/Stable" as the current state of your package
        "Intended Audience :: Developers", # Define that your audience are developers
        "Topic :: Software Development :: Build Tools",
        "License :: OSI Approved :: MIT License",
        "Programming Language :: Python :: 3.12", # scipy==1.18.0 needs >=3.12, PySide6==6.9.2 needs <3.14
        "Programming Language :: Python :: 3.13",
    ],
    install_requires=base_requirements,
    extras_require=optional_requirements,
    python_requires=">=3.12,<3.14",
    include_package_data=True,
    entry_points={
        "console_scripts": [
            "robert=robert.robert:cli",
            "easyrob=robert.gui_easyrob.easyrob_launcher:main",
        ],
    },
)
