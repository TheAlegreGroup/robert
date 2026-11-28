1. Web interface
================

.. include:: _checkml_example.rstinc

Step 1. Connect to the server
-----------------------------

Open the `CheckML web server <https://huggingface.co/spaces/alegregroup/CheckML>`_
in your browser. On the Hugging Face Space, select the **App** tab if it is not
already selected. If the Space is starting or waking from sleep, wait for the
application to finish loading before uploading files. Keep the page open while
the evaluation runs. No local Python installation is needed.

.. code-block:: text

   Open the CheckML Space -> App -> Wait for the interface -> Upload your CSV

Step 2. Upload and confirm the dataset
--------------------------------------

#. Download :download:`checkml_example.csv (complete dataset, 37 rows)
   <examples/checkml_example.csv>` and save it to your computer.
#. In the web interface, use the dataset upload control to select the saved
   file (usually in your **Downloads** folder). Wait for the upload to finish.
#. Read the confirmation statements shown in the interface and **tick all
   required confirmation boxes** to confirm that the uploaded dataset meets
   the stated requirements. Complete these confirmations before advancing to
   the settings section.
#. Advance to the **settings** section and select the columns and problem
   type as shown below:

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
   * - SMILES column (optional)
     - Leave empty for this example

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
the dataset and model. When it finishes, download the PDF from **Report & Downloads**.
You may also inspect the scores, warnings, and
plots in **PDF Preview Figures**, **Interactive Predictions**, and the other
results sections.

.. code-block:: text

   checkml_example.csv + MVL (or rf_params.csv)
                         |
                   Evaluate model
                         |
            Scores, warnings, and interactive plots
                         |
              Report & Downloads -> PDF report

The PDF and input CSV can be included together in the Supporting Information
of a publication.
