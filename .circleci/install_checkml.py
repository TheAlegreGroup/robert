"""Install the independent reporting integration for ROBERT CI."""
import os
from pathlib import Path
import runpy
import subprocess
import sys
import tempfile

root = Path(__file__).resolve().parents[1]
version = runpy.run_path(str(root/'robert/_version.py'))['ROBERT_VERSION']
source = os.environ.get('ROBERT_CHECKML_SOURCE')
if not source:
    local = root.parent / 'checkml-package'
    if (local / 'pyproject.toml').is_file():
        source = str(local)
    else:
        # Temporary paired-release bootstrap: PyPI currently has only CheckML
        # 0.1, which excludes Python 3.14. Keep release metadata unchanged and
        # test the coordinated CheckML source until version 1.0.0 is published.
        source = ('checkml @ git+https://github.com/TheAlegreGroup/checkml.git'
                  '@split-checkml-package')
with tempfile.TemporaryDirectory() as temporary:
    constraints = Path(temporary)/'backend.txt'
    constraints.write_text(f'robert=={version}\n', encoding='utf-8')
    # Keep the ROBERT checkout under test; dependency solving must never replace
    # it with a different published backend to satisfy a newer CheckML release.
    # Resolve both source distributions together: ROBERT requires CheckML,
    # which uses this ROBERT version as its numerical backend.
    subprocess.run([sys.executable, '-m', 'pip', 'install', '-c', str(constraints),
                    f'{root}[optimization,desktop]', source], check=True)
subprocess.run([sys.executable, '-m', 'pip', 'check'], check=True)
