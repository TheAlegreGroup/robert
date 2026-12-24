1. Web interface
================

.. include:: _checkml_example.rstinc

Step 1. Connect to the server
-----------------------------

Open the `CheckML web server <https://www.checkml.org>`_
in your browser. Wait for the application to finish loading before uploading
files. Keep the page open while the evaluation runs. No local Python
installation is needed.

Before uploading files, read the :doc:`data privacy notice <checkml_privacy>`.

.. code-block:: text

   Open www.checkml.org -> Wait for the interface -> Upload your CSV

Step 2. Upload and confirm the dataset
--------------------------------------

#. Download :download:`checkml_example.csv (complete dataset, 37 rows)
   <examples/checkml_example.csv>` and save it to your computer.
#. In the web interface, use the dataset upload control to select the saved
   file (usually in your **Downloads** folder). Wait for the upload to finish.
#. Under **Dataset checks**, read and confirm the final descriptor count and
   complete dataset statements. These appear immediately after upload, assuming
   one name/ID column and one target column. An optional ``Set`` column is not
   counted as a descriptor.
#. In **2 · Evaluation setup**, explicitly select the target and name/ID
   columns and the problem type as shown below. All three choices start empty.
#. Read the status at the bottom of **2 · Evaluation setup**. Correct any errors
   or confirm an intended problem type when a warning appears. A green check
   indicates that the selected columns and problem type passed the input checks.
   The **Locked** notice in **3 · Model configuration** identifies any remaining
   selections or confirmations.

.. list-table:: Worked example: evaluation setup
   :header-rows: 1
   :widths: 40 60

   * - Field in the web interface
     - Select
   * - Target column
     - ``Target_values``
   * - Name / ID column
     - ``Name``
   * - Problem type
     - Regression

Upload only the name/ID column, target column and numerical descriptors used
by the model, plus an optional ``Set`` partition column. Remove other text
metadata before uploading. Click **Dataset preview** to view the first rows.
If you include a ``Set`` column, mark at least two rows as ``Test`` and confirm
that you are supplying user-defined splits and will receive no CheckML scores.
Remove ``Set`` to use the standard split and receive scores.

If the dataset is rejected, read the displayed message and check
:doc:`checkml_database`.

Step 3. Configure the model
---------------------------

For a first evaluation, select **Multivariate linear model (MVL)**. No
hyperparameters file is required for this linear regression model.

For other scikit-learn models, either select the estimator and enter its
hyperparameters in the interactive table, or choose **From a hyperparameters
CSV**, download :download:`rf_params.csv <examples/rf_params.csv>`, and upload
the saved file. This example selects
``RandomForestRegressor`` with 200 trees, a maximum depth of 5, and a random
seed of 0. The :ref:`hyperparameters CSV example <checkml-hyperparameters-csv>`
in the Python guide shows its contents and formatting rules.

.. note::

   Saved pickle/joblib uploads are disabled by default on public Spaces because
   loading them can execute code. Use the hyperparameters CSV route there.

Step 4. Evaluate and download the report
----------------------------------------

Press **Evaluate model**. The evaluation may take a few minutes depending on
the dataset and model. When it finishes, inspect the scores and warnings in
**Results**, under **Diagnosis**. Open **PDF report** to view the report, or
**Downloads** to save the PDF and result files. Figures are included in the report
and downloads.

.. code-block:: text

   checkml_example.csv + MVL (or rf_params.csv)
                         |
                   Evaluate model
                         |
                   Scores and warnings
                         |
                 Downloads -> PDF report

The PDF and input CSV can be included together in the Supporting Information
of a publication.
