.. aqme-modules-start

From SMILES to predictors
-------------------------

Overview of the AQME module
+++++++++++++++++++++++++++

.. |aqme_fig| image:: images/AQME.jpg
   :width: 600

.. centered:: |aqme_fig|

Input required
++++++++++++++

AQME is an optional dependency and is not included in the default ROBERT
environment. Install AQME and all dependencies for descriptor generation in
the active ROBERT environment, following the
`AQME installation instructions <https://aqme.readthedocs.io/en/latest/Quickstart/setup.html>`_
before running ``robert --aqme``. This workflow requires Open Babel and xTB;
follow the instructions for the AQME release and platform you use.

The easyROB interface uses RDKit for SMILES visualization. Drawing molecular
structures does not require the AQME installation or Open Babel.

This module uses a CSV file equivalent to an input of the AQME program. This CSV file must include, at least, these three columns:

* code_name
* smiles
* y_NAME (name of the target y values, i.e., solubility)

All additional variables will be kept during the whole ROBERT workflow. By default, the workflow sets:

  - :code:`--ignore "[code_name,smiles]"` (variables ignored in the model)

  - :code:`--names code_name` (name of the column containing the names of the datapoints)  

Automated protocols
+++++++++++++++++++

When executing the command line `robert --aqme [OPTIONS]`, ROBERT's AQME module connects to the AQME program to perform an initial CSEARCH-RDKit conformer sampling with the following options:

.. code-block:: shell

   python -m aqme --csearch --program rdkit --input CSV_NAME.csv --sample 5

Then, the AQME program is run again to generate more than 200 RDKit and xTB Boltzmann-averaged molecular descriptors with QDESCP, using the following options:

.. code-block:: shell

   python -m aqme --qdescp --files "CSEARCH/*.sdf" --program xtb --csv_name CSV_NAME.csv

A CSV file called **AQME-ROBERT_CSV_NAME.csv** is created in the folder where the command line was executed. Afterwards, ROBERT uses this new CSV file to start a full workflow.

Descriptor results are matched to the input molecules by ``code_name`` for each SMILES column, preserving input row order. Duplicate or unexpected output identifiers stop the workflow. Missing calculations are reported and their rows are retained; descriptors can be reused from another entry with the same SMILES and calculation options, while unavailable values remain missing. A failed AQME subprocess stops the workflow before its output is used.

Example
+++++++

An example is available in **Examples/Full workflow from SMILES**.

.. aqme-modules-end
