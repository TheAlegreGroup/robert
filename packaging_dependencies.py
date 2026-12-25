"""Single dependency catalog; CheckML inherits the base through ROBERT.

New catalog entries become base requirements automatically. Only dependencies
assigned to optional features are excluded; pins are never copied into CheckML.
The base includes CheckML's PDF/Word runtime, even though its renderer lives in
the independent repository. Maintain this shared runtime contract in one place.
This module uses only the standard library so isolated sdist builds work.
"""
import re

ALL_REQUIREMENTS = [
    "PyYAML==6.0.3",
    "matplotlib==3.11.1",
    "pandas==2.3.3",
    "numpy==2.3.4",
    "seaborn==0.13.2",
    "scipy==1.18.0",
    "scikit-learn==1.9.0",
    "threadpoolctl==3.7.0",
    "bayesian-optimization==3.3.0",
    "numba==0.62.1",
    "shap==0.52.0",
    "weasyprint==63.1",
    "PySide6==6.9.2",
    "keyring==25.7.0; sys_platform != 'win32'",
    "PyMuPDF==1.27.2.3",
    "pdfplumber==0.11.10",
    "openpyxl==3.1.5",
    "python-docx==1.2.0",
    "ansi2html==1.9.5",
    "rdkit==2025.9.1",
    "psutil==7.2.2",
    "requests==2.34.2"
]
OPTIONAL_FEATURES = {
    "optimization": {"bayesian-optimization"},
    "desktop": {"pyside6", "keyring", "pdfplumber", "openpyxl", "ansi2html", "requests"},
    "chemistry": {"rdkit"},
}


def requirement_name(requirement):
    return re.split(r"[<>=!~;\[ ]", requirement, maxsplit=1)[0].lower().replace("_", "-")


def dependency_groups(requirements=ALL_REQUIREMENTS):
    names = {requirement_name(item) for item in requirements}
    optional = set().union(*OPTIONAL_FEATURES.values())
    if optional - names:
        raise ValueError(f"Optional dependencies absent from catalog: {sorted(optional - names)}")
    base = [item for item in requirements if requirement_name(item) not in optional]
    extras = {group: [item for item in requirements if requirement_name(item) in members]
              for group, members in OPTIONAL_FEATURES.items()}
    extras["desktop"] += extras["chemistry"]
    extras["reporting"] = ["checkml>=1.0,<2"]
    extras["full"] = list(dict.fromkeys(item for values in extras.values() for item in values))
    return base, extras
