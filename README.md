![](Logos/Robert_logo.jpg)
#
## <p align="center"> ROBERT (Refiner and Optimizer of a Bunch of Existing Regression Tools)</p>


[![CircleCI](https://img.shields.io/circleci/build/github/TheAlegreGroup/robert/master?label=CircleCI&logo=circleci)](https://app.circleci.com/pipelines/github/TheAlegreGroup/robert?branch=master)
[![Codecov](https://img.shields.io/codecov/c/github/TheAlegreGroup/robert/master?label=Codecov&logo=codecov)](https://app.codecov.io/gh/TheAlegreGroup/robert/tree/master)
[![Downloads](https://img.shields.io/pepy/dt/robert?label=Downloads&logo=pypi)](https://www.pepy.tech/projects/robert)
[![Read the Docs](https://img.shields.io/readthedocs/robert?label=Read%20the%20Docs&logo=readthedocs)](https://robert.readthedocs.io/)
[![PyPI](https://img.shields.io/pypi/v/robert)](https://pypi.org/project/robert/)

## Documentation  
Full documentation with installation instructions, technical details and examples can be found in [Read the Docs](https://robert.readthedocs.io).  

Don't miss out the latest hands-on tutorials from our [YouTube channel](https://www.youtube.com/channel/UCHRqI8N61bYxWV9BjbUI4Xw)!

## Recommended installation
1. (Only once) Create new conda environment: `conda create -n robert python=3.12`
2. Activate conda environment: `conda activate robert`  
3. Install ROBERT using pip: `pip install 'robert[full]'`
4. Install libraries for the PDF report `conda install -y -c conda-forge glib gtk3 pango mscorefonts`
* Inexperienced users should visit the *Users with no Python experience* section in [Read the Docs](https://robert.readthedocs.io).

RDKit is included in `robert[full]` and provides easyROB's SMILES visualization.
For `robert --aqme`, install AQME and all its descriptor-generation dependencies
separately in the active ROBERT environment, following the
[AQME installation instructions](https://aqme.readthedocs.io/en/latest/Quickstart/setup.html).

## Terminal commands and Python API

Activate your ROBERT environment. Install ROBERT with its full extra and CheckML for both commands:

```shell
robert --help
checkml --help
```

Train and select models with ROBERT:

```shell
robert --csv_name "Robert_example.csv" --names "Name" --y "Target_values"
```

Evaluate an existing model with CheckML, using its final descriptors:

```shell
checkml --csv_name "checkml_example.csv" --names "Name" --y "Target_values"
```

CheckML defaults to MVL (linear regression); other estimators can be supplied with
`--model_params "model_params.csv"`. The alias `robert --checkml` accepts the same
options. Running `checkml` without options opens its desktop interface.
For a source checkout, run `python -m pip install -e ".[full]"` from the repository root
to install or refresh the commands in the active environment.

In Python scripts or Jupyter, use imports and keyword arguments:

```python
import pandas as pd
from robert import RobertModel
from checkml import checkml

data = pd.read_csv("Robert_example.csv")
model = RobertModel(names="Name", workdir="robert_run")
model.fit(data.drop(columns="Target_values"), data["Target_values"])

evaluation = checkml(csv_name="checkml_example.csv", names="Name", y="Target_values")
```

See the [terminal guide](https://robert.readthedocs.io/en/latest/Install/command_line.html),
[ROBERT API](https://robert.readthedocs.io/en/latest/API/robert.api.html) and
[CheckML Python guide](https://checkml.readthedocs.io/en/latest/CheckML/checkml_python.html).

## Update the program
1. Update to the latest version: `pip install 'robert[full]' --upgrade`

## Developers and help desk  
List of main developers and contact emails:  
  - [ ] [Juan V. Alegre-Requena](https://orcid.org/0000-0002-0769-7168). Contact: [jv.alegre@csic.es](mailto:jv.alegre@csic.es)  
  - [ ] [David Dalmau Ginesta](https://orcid.org/0000-0002-2506-6546). Contact: [ddalmau@unizar.es](mailto:ddalmau@unizar.es)
  - [ ] [Miguel Martinez Fernandez](https://orcid.org/0009-0002-8538-7250). Contact [miguel.martinez@csic.es](mailto:miguel.martinez@csic.es)
  - [ ] [Luis Giner Tendero](https://github.com/LlGinerT/). Contact [lginertendero@gmail.com](mailto:lginertendero@gmail.com)

For suggestions and improvements of the code (greatly appreciated!), please reach out through the issues and pull requests options of Github.  

## License
ROBERT is freely available under an [MIT](https://opensource.org/licenses/MIT) License  

## Special acknowledgements
J.V.A.R. - The acronym ROBERT is dedicated to **ROBERT Paton**, who was a mentor to me throughout my years at Colorado State University and who introduced me to the field of cheminformatics. Cheers mate!

D.D.G. - The style of the CheckML_report.pdf file was created with the help of **Oliver Lee** (2023, Zysman-Colman group at University of St Andrews).

J.V.A.R. and D.D.G. - The improvements from v1.0 to v1.2 are largely the result of insightful discussions with **Matthew Sigman** and his students, **Jamie Cadge** and **Simone Gallarati** (2024, University of Utah).

We really THANK all the testers for their feedback and for participating in the reproducibility tests, including:

* **David Valiente** (2022-2023, Universidad Miguel Hernández)
* **Heidi Klem** (2023, Paton group at Colorado State University)
* **Iñigo Iribarren** (2023, Trujillo group at Trinity College Dublin)
* **Guilian Luchini** (2023, Paton group at Colorado State University)
* **Alex Platt** (2023, Paton group at Colorado State University)
* **Oliver Lee** (2023, Zysman-Colman group at University of St Andrews)
* **Xinchun Ran** (2023, Yang group at Vanderbilt University)

## How to cite ROBERT
If you use any of the ROBERT modules, please include this citation:  
* Dalmau, D.; Alegre Requena, J. V. ROBERT: Bridging the Gap between Machine Learning and Chemistry. *Wiley Interdiscip. Rev. Comput. Mol. Sci.* **2024**, *14*, e1733.

If you use ROBERT in low-data regimes, please also include this citation:  
* Dalmau, D.; Sigman, M. S.; Alegre-Requena, J. V. Machine learning workflows beyond linear models in low-data regimes. *Chem. Sci.* **2025**, *16*, 8555–8560.

If you use the AQME module, please include this citation:  
* Alegre-Requena et al., AQME: Automated Quantum Mechanical Environments for Researchers and Educators. *Wiley Interdiscip. Rev. Comput. Mol. Sci.* **2023**, *13*, e1663.

Additionally, please include the corresponding reference for Scikit-learn, SHAP and BayesianOptimization:  
* Pedregosa et al., Scikit-learn: Machine Learning in Python. *J. Mach. Learn. Res.* **2011**, *12*, 2825-2830.  
* Lundberg et al., From local explanations to global understanding with explainable AI for trees. *Nat. Mach. Intell.* **2020**, *2*, 56–67.
* Fernando Nogueira, {Bayesian Optimization}: Open source constrained global optimization tool for {Python}, **2014**, https://github.com/bayesian-optimization/BayesianOptimization


## ROBERT 2.4.0 / CheckML 0.1 package split

CheckML is maintained in [its own repository](https://github.com/TheAlegreGroup/checkml)
and [documentation](https://checkml.readthedocs.io/). Install `checkml` for
evaluation, or `robert[full]` for the complete ROBERT desktop/training/reporting
workflow. `pip install robert` installs the shared scientific backend and CheckML;
`robert[optimization]`, `robert[desktop]` and `robert[chemistry]`
add the corresponding optional features. Full workflows finish with CheckML's
PDF and Word reports. Use `robert --checkml` to regenerate reports from existing
workflow results, or supply a CSV/model to evaluate an existing model. The dependency
catalog is defined once in `packaging_dependencies.py`; new base dependencies
are inherited by CheckML without maintaining a second list.
