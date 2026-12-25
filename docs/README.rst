.. robert-banner-start

.. |robert_banner| image:: ../Logos/Robert_logo.jpg

|robert_banner|

.. robert-banner-end

.. badges-start

.. |CircleCI| image:: https://img.shields.io/circleci/build/github/TheAlegreGroup/robert/master?label=CircleCI&logo=circleci
   :target: https://app.circleci.com/pipelines/github/TheAlegreGroup/robert?branch=master

.. |Codecov| image:: https://img.shields.io/codecov/c/github/TheAlegreGroup/robert/master?label=Codecov&logo=codecov
   :target: https://app.codecov.io/gh/TheAlegreGroup/robert/tree/master

.. |Downloads| image:: https://img.shields.io/pepy/dt/robert?label=Downloads&logo=pypi
   :target: https://www.pepy.tech/projects/robert

.. |ReadtheDocs| image:: https://img.shields.io/readthedocs/robert?label=Read%20the%20Docs&logo=readthedocs
   :target: https://robert.readthedocs.io
   :alt: Documentation Status
   
.. |PyPI| image:: https://img.shields.io/pypi/v/robert
   :target: https://pypi.org/project/robert/

|CircleCI|
|Codecov|
|Downloads|
|ReadtheDocs|

.. badges-end

.. checkboxes-start

.. |check| raw:: html

    <input checked=""  type="checkbox">

.. |check_| raw:: html

    <input checked=""  disabled="" type="checkbox">

.. *  raw:: html

    <input type="checkbox">

.. |uncheck_| raw:: html

    <input disabled="" type="checkbox">

.. checkboxes-end

======================================================================
ROBERT (Refiner and Optimizer of a Bunch of Existing Regression Tools)
======================================================================

.. contents::
   :local:

Introduction
------------

.. introduction-start

ROBERT is an ensemble of automated machine learning protocols that can be run sequentially 
through a single command line or a graphical user interface. The program works for **regression 
and classification problems**. Comprehensive workflows have been designed to meet state-of-the-art 
standards for cheminformatics studies, including:

   *  **Atomic and molecular descriptor generation from SMILES**, including an RDKit conformer sampling and 
      the generation of 200+ steric, electronic and structural descriptors using RDKit, xTB and ᴍᴏʀғᴇᴜs. 
      Requires the `AQME program <https://aqme.readthedocs.io>`__.  
   *  **Data curation**, including filters for correlated descriptors, noise, and duplicates, 
      as well as conversion of categorical descriptors.  
   *  **Model selection**, including the comparison of multiple hyperoptimized models using 
      multiple cross-validation techniques. This approach mitigates overfitting in low-data regimes.
   *  **Prediction** of external test sets, as well as SHAP and PFI feature analysis.  
   *  **VERIFY tests** to assess the predictive ability of the models, including y-shuffle,
      y-mean, and one-hot encoding tests.  

The code has been designed for:

   *  **Inexperienced researchers** in the field of ML. ROBERT workflows are fully automated, and provide 
      users with comprehensive explanations of the resulting models and their prediction reliability. 
      Moreover, ready-to-use examples and tutorials can be accessed on ReadtheDocs and YouTube. 
   *  **ML experts** aiming to automate workflows, enhance reproducibility, or save time. Entire workflows 
      can be executed using a single command line while following modern standards of reproducibility and 
      transparency. Additionally, individual ROBERT modules can be integrated into customized ML workflows. 

Don't miss out the latest hands-on tutorials from our 
`YouTube channel <https://www.youtube.com/channel/UCHRqI8N61bYxWV9BjbUI4Xw>`_.  

.. introduction-end

.. installation-start

Installation
++++++++++++

Install the complete ROBERT workflow with ``pip install "robert[full]"``.
This includes training, the desktop interface, chemistry integrations and CheckML
reporting. The provided **YAML environment file** (recommended) also installs
the native libraries needed for PDF generation.

AQME descriptor generation is optional and installed separately. Before using
``robert --aqme``, install AQME and all dependencies for descriptor generation
in the active ROBERT environment, following the
`AQME installation instructions <https://aqme.readthedocs.io/en/latest/Quickstart/setup.html>`_.
easyROB uses RDKit, included in ``robert[full]``, to draw SMILES structures;
this visualization does not require AQME or Open Babel.

For a standalone CheckML environment, follow the
`CheckML installation guide <https://checkml.readthedocs.io/en/latest/installation.html>`_,
including the environment file maintained in the CheckML repository.

**Recommended installation**
============================

.. |download| image:: /Modules/images/download.png
   :width: 140
   :align: middle

**1.** Download the environment file `env_robert.yaml <https://github.com/TheAlegreGroup/robert/blob/master/environment/env_robert.yaml>`__ by clicking this button on GitHub |download|.

**2.** Open an Anaconda Prompt (Windows) or a terminal (macOS/Linux) and navigate to the folder where you saved ``env_robert.yaml``:

.. code-block:: shell

   cd C:/Users/Downloads

**3.** Create the conda environment from the YAML file:

.. code-block:: shell

   conda env create -f env_robert.yaml
   conda activate robert

**4.** Check that the installation was successful:

.. code-block:: shell

   robert -h
   checkml --help

.. note::

   The environment file installs ``robert[full]`` and all required dependencies,
   including GTK, GLib, and fonts needed to generate PDF reports.
   No additional manual installation is required for ROBERT training,
   evaluation and visualization. Install AQME separately before using ``--aqme``.

**Alternative installation**
========================================

In a nutshell, ROBERT and its dependencies are installed as follows:

**1.** Create and activate the conda environment where you want to install the program. If you are not sure of what 
this point means, check out the "Users with no Python experience" section. It only works with Python 3.12 or 3.13:

.. code-block:: shell 
   
   conda create -n robert -c conda-forge -y python=3.12
   conda activate robert

**2.** Install the complete ROBERT workflow with pip:

.. code-block:: shell 
   
   pip install "robert[full]"

**3.** Install GLib, GTK3, pango and mscorefonts to avoid errors when creating the PDF report:  

.. code-block:: shell 
   
   conda install -y -c conda-forge glib gtk3 pango mscorefonts

.. warning::

   In some computers, you might see lots of pop-up windows with errors when installing GLib. Just press "Accept" in all the windows and finish the process until you see "Done" in the terminal.

.. warning::

   In some rare cases when using Linux systems, the PDF is still not generated after installing all the previous libraries. Users might try to execute these two command lines before: ``export GI_TYPELIB_PATH=$CONDA_PREFIX/lib/girepository-1.0`` and ``export LD_LIBRARY_PATH=$CONDA_PREFIX/lib:$LD_LIBRARY_PATH``.

You can also use conda-forge in step 2 instead of pip, executing these commands:  

.. code-block:: shell

   conda install -c conda-forge robert
   pip install "robert[full]" --upgrade
   conda install -y -c conda-forge glib gtk3 pango mscorefonts

.. warning::

   On some Linux systems (e.g., Ubuntu 22.04), you may also need to install gtk2 in addition to gtk3 to avoid errors related to missing libraries (such as 'libgobject-2.0-0'). You can install it with:

   .. code-block:: shell

      conda install -c conda-forge gtk

.. installation-end 

.. note-start 

Users with no Python experience
+++++++++++++++++++++++++++++++

You need a terminal with Python to install and run ROBERT. These are some suggested first steps:  

.. |br| raw:: html

   <br />

**Recommended installation**
============================

If you prefer a faster and easier installation, you can use the preconfigured **YAML environment file**.  
This method automatically installs Python, ``robert[full]`` and all required dependencies.

.. |download_manual| image:: /Modules/images/download.png
   :width: 140
   :align: middle

**1.** Install `Anaconda with Python 3 <https://docs.anaconda.com/free/anaconda/install>`__ for your 
operating system (Windows, macOS or Linux). Alternatively, if you're familiar with conda installers, 
you can install `Miniconda with Python 3 <https://docs.conda.io/projects/miniconda/en/latest/miniconda-install.html>`__ 
(requires less space than Anaconda).  

**2.** Download the environment file `env_robert.yaml <https://github.com/TheAlegreGroup/robert/blob/master/environment/env_robert.yaml>`__ by clicking this button on GitHub |download_manual|.

**3.** Open an Anaconda Prompt (Windows) or a terminal (macOS/Linux) and navigate to the folder where you saved ``env_robert.yaml``:

.. code-block:: shell

   cd C:/Users/Downloads

**4.** Create the conda environment from the YAML file:

.. code-block:: shell

   conda env create -f env_robert.yaml
   conda activate robert

**5.** Check that ROBERT is installed correctly:

.. code-block:: shell

   robert -h

.. note::

   The environment file installs ``robert[full]`` and all required dependencies,
   including GTK, GLib, and fonts needed to generate PDF reports.
   No additional manual installation is required for ROBERT training,
   evaluation and visualization. Install AQME separately before using ``--aqme``.

----

**Alternative installation**
========================================

If you prefer to install ROBERT manually, follow these steps:

**1.** Install `Anaconda with Python 3 <https://docs.anaconda.com/free/anaconda/install>`__ for your 
operating system (Windows, macOS or Linux). Alternatively, you can install 
`Miniconda with Python 3 <https://docs.conda.io/projects/miniconda/en/latest/miniconda-install.html>`__ 
(requires less space than Anaconda).  

**2.** Open an Anaconda prompt (Windows users) or a terminal (macOS and Linux).

**3.** Create a conda environment called "robert" with Python:

.. code-block:: shell

   conda create -n robert -c conda-forge -y python=3.12

*You only need to do this once.*
|br|

**4.** Activate the conda environment called "robert":

.. code-block:: shell

   conda activate robert

**5.** Install ROBERT as defined in the "Installation" section:

.. code-block:: shell

   pip install "robert[full]"

**6.** Install GLib, GTK3, pango and mscorefonts to avoid errors when creating the PDF report:

.. code-block:: shell

   conda install -y -c conda-forge glib gtk3 pango mscorefonts

**7.** Go to the folder with your CSV database (using the "cd" command):

.. code-block:: shell

   cd C:/Users/test_robert

**8.** Run ROBERT as explained in the Examples section.

.. note-end 

.. gui-start 

Graphical User Interface (GUI): easyROB
+++++++++++++++++++++++++++++++++++++++

easyROB is the graphical interface of ROBERT. It allows you to configure and launch ROBERT workflows 
without using command lines — just by selecting files and options through an intuitive window.

.. note::

   For video tutorials on how to use easyROB, check out our `YouTube channel <https://www.youtube.com/@thealegregroup4964/videos>`_.



**Standalone GUI Launcher (Windows and Linux)**
============================================================

If you prefer to **avoid the manual installation** and start using ROBERT’s graphical interface (**easyROB**) immediately,  
there is a **ready-to-use program** available for:

- **Windows**
- **Linux**

This version includes a complete preinstalled environment, allowing you to launch easyROB directly — no setup required.  
It’s ideal for users who are not familiar with conda or command lines.

- Project page: `easyROB Repository <https://github.com/MiguelMartzFdez/easyROB>`_
- Downloads for each system: `Releases <https://github.com/MiguelMartzFdez/easyROB/releases>`_

.. warning::

   **WSL (Windows Subsystem for Linux) users:** even though WSL runs Linux,  
   **your operating system is still Windows.**  
   You must download and use the **Windows version** of the program, **not** the Linux one.

.. note::

   **macOS users:** there is currently **no preconfigured program** for macOS.  
   You must follow the manual instructions below to install ROBERT and run the GUI.


**Run easyROB Manually**
========================

To run **easyROB** manually, follow these steps:

**1.** Install ROBERT as explained in the "Installation" section.

**2.** Open an Anaconda prompt (Windows users) or a terminal (macOS/Linux).

**3.** Activate the conda environment where ROBERT was installed:

.. code-block:: shell

   conda activate robert

**4.** Launch easyROB with the following command:

.. code-block:: shell

   easyrob

.. |easyrob_interface| image:: /Modules/images/easyROB.png
   :width: 500

.. centered:: |easyrob_interface|

.. warning::

   The GUI only works with ROBERT version **2.2.0 or later**.  
   You can check your version by running ``pip show robert``.

.. gui-end 

.. requirements-start

Dependencies and optional features
++++++++++++++++++++++++++++++++++

Use Python 3.12 or 3.13. ``pip install 'robert[full]'`` installs the complete
training, desktop and reporting workflow. ``pip install robert`` installs the
shared scientific backend and CheckML. Optional groups are ``optimization``,
``desktop`` and ``chemistry``.

CheckML 0.1 is also available directly with ``pip install checkml``. It uses
ROBERT 2.4.0's shared backend, and ROBERT requires CheckML for its final evaluation
and reporting stage. RDKit, Bayesian Optimization and desktop integrations
are excluded from that base. SHAP/Numba, numerical libraries and PDF/Word runtime
libraries remain required. Native PDF rendering also requires Pango/GLib.

Pinned requirements are maintained once in
`packaging_dependencies.py <https://github.com/TheAlegreGroup/robert/blob/master/packaging_dependencies.py>`_.
New base requirements are inherited automatically by CheckML.

.. requirements-end

.. tests-start

Running the tests
-----------------

Requires the pytest library. 

.. code-block:: shell

   cd path/to/robert/source/code
   pytest -v

CheckML-specific numerical/report tests and frozen scoring references now live
in the `independent CheckML repository <https://github.com/TheAlegreGroup/checkml/tree/main/tests>`_.
Run ``python -m pytest`` in that checkout to validate evaluation and reporting.
ROBERT retains tests for model training and integration with CheckML reports.

CircleCI runs four numerical bins and two GUI bins. The planner in
``.circleci/ci_bins.py`` assigns every collected test exactly once using recorded
runtime estimates. The CURATE-to-PREDICT chain stays together, module fixtures
stay on one node, and module-level fixtures stay on one node.
Independent full workflows and API cases can run on different nodes. New tests
are included automatically; Qt imports/fixtures route new widget tests to GUI.

EasyROB, bot, additional widgets and Chromium use separate Python processes, with
independent Xvfb displays on Linux. Before combining coverage, CI verifies that
all six bins collected the same suite, completed every assigned test, and omitted
or duplicated none. Partial Qt-crash reports and empty selections fail the gate.
Each node retains its plan, JUnit XML, logs and coverage data as artifacts.

To reproduce a bin locally, install the test tools and use the isolated runner:

.. code-block:: shell

   python -m pip install pytest "pytest-cov>=7" pytest-qt
   python .circleci/run_tests.py --family core --bin 0 --artifacts .cache/core-0 -- -q --durations=20
   python .circleci/run_tests.py --family gui --bin 0 --artifacts .cache/gui-0 -- -q --durations=20

Core bin indices are 0-3; GUI indices are 0-1. The runner stages a disposable
checkout, leaves artifacts outside it, and refuses filters that would omit tests.
Linux Chromium checks require Xvfb or an X display. Runtime weights in
``.circleci/test_durations.json`` affect scheduling only, never expected results.

Numerical API checks use scores mode to avoid unnecessary figures, and read-only
checks reuse identical fitted models. API/CLI parity still renders both native
reports and checks every numerical JSON field, warning and prediction; it avoids
rendering those reports a third time. GUI journeys use a bounded optimization
search and stop waiting when a failed backend has already returned to idle.
The recorded 2.2.3 scoring reference and its tolerances remain unchanged.

Default pytest discovery includes both ``tests`` and the package-local
``robert/gui_easyrob`` tests. For combined line and branch coverage:

.. code-block:: shell

   python -m pytest --cov=robert --cov-branch --cov-report=term-missing --cov-report=xml

Coverage includes Python subprocesses used by CLI and GUI workflows. It requires
pytest-cov 7 or later (which supplies coverage 7.10.6 or later). Paths from
disposable CI checkouts are normalized before merging, so each production file
is counted once. Line coverage and branch coverage are reported separately;
coverage's headline percentage combines both when branch measurement is enabled.
Chromium protocols run in their own CI phase; set ``EASYROB_WEBENGINE_TEST=1``
when running those checks separately with the offscreen Qt platform.

.. tests-end

Developement
------------

.. developers-start 

List of main developers and contact emails:  

*  Juan V. Alegre-Requena [
   `ORCID <https://orcid.org/0000-0002-0769-7168>`__ , 
   `Github <https://github.com/jvalegre>`__ , 
   `email <jv.alegre@csic.es>`__ ]
*  David Dalmau Ginesta [
   `ORCID <https://orcid.org/0000-0002-2506-6546>`__ , 
   `Github <https://github.com/ddgunizar>`__ , 
   `email <ddalmau@unizar.es>`__]

For suggestions and improvements of the code (greatly appreciated!), please 
reach out through the issues and pull requests options of `Github <https://github.com/TheAlegreGroup/robert>`__.

.. developers-end

License
-------

.. license-start 

ROBERT is freely available under an `MIT License <https://opensource.org/licenses/MIT>`__  

.. license-end

Reference
---------

.. reference-start

If you use any of the ROBERT modules, please include this citation:

* Dalmau, D.; Alegre Requena, J. V. ROBERT: Bridging the Gap between Machine Learning and Chemistry. *Wiley Interdiscip. Rev. Comput. Mol. Sci.* **2024**, *14*, e1733.

If you use ROBERT in low-data regimes, please also include this citation:

* Dalmau, D.; Sigman, M. S.; Alegre-Requena, J. V. Machine learning workflows beyond linear models in low-data regimes. *Chem. Sci.* **2025**, *16*, 8555–8560.

If you use the AQME module, please include this citation:

* Alegre-Requena et al., AQME: Automated Quantum Mechanical Environments for Researchers and Educators. *Wiley Interdiscip. Rev. Comput. Mol. Sci.* **2023**, *13*, e1663.

Additionally, please include the corresponding reference for Scikit-learn, SHAP and BayesianOptimization:  

* Pedregosa et al., Scikit-learn: Machine Learning in Python. *J. Mach. Learn. Res.* **2011**, *12*, 2825-2830. 
* Lundberg et al., From local explanations to global understanding with explainable AI for trees, *Nat. Mach. Intell.* **2020**, *2*, 56–67.  
* Fernando Nogueira, {Bayesian Optimization}: Open source constrained global optimization tool for {Python}, **2014**, https://github.com/bayesian-optimization/BayesianOptimization

.. reference-end

Acknowledgment
--------------

.. acknowledgment-start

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

.. acknowledgment-end

