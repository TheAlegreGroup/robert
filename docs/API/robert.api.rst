Python API
==========

Use ROBERT in a Python script or Jupyter notebook to curate descriptors, select
and tune models, evaluate them, and predict new targets. Install ROBERT following
:doc:`../Install/installation` and use that environment as your notebook kernel.

Standard ROBERT workflow
------------------------

Download :download:`Robert_example.csv <../_static/Robert_example.csv>` and place
it beside your script or notebook. The table contains an identifier (``Name``),
the target (``Target_values``), and the original predictor columns.

.. code-block:: python

   from robert import robert

   model = robert(
       csv_name="Robert_example.csv", names="Name", y="Target_values",
   )

   print(model.best_model_info())
   print("Selected descriptors:", model.selected_features_)
   print("Workflow outputs:", model.workdir_)

Pass the CSV path and the names of its identifier/target columns in the same
call, as in the ROBERT terminal workflow. Descriptor columns are inferred from
the table; the identifier and target are metadata, not predictors. Additional
ROBERT options such as ``model``, ``type``, ``seed`` and ``ml_workers`` are supplied
in this same call. If no identifier column exists, omit ``names``.

This is the standard workflow with no search or model overrides:
**CURATE → GENERATE → VERIFY → PREDICT → CheckML**. The API defaults to
``checkml=True``, so it also generates PDF and editable Word methods reports.
The pip installation includes the PDF renderer and report fonts.

``best_model_info()`` returns the selected model's settings and descriptors.
``filter_mode_`` records the fitted variant. If PFI was requested but no strict
reduction is possible, the API uses the No_PFI model with a notice and reports
``filter_mode_="no_pfi"``; no duplicate PFI model is created.
``model.workdir_`` points to the workflow logs, curated data, fitted model
settings, prediction tables, figures, PDF reports and Word methods reports.
By default outputs are kept in the current working directory, matching the CLI.
Set ``workdir="robert_run"`` (or ``destination="robert_run"``) in the same call to
use another output folder. Each run replaces its module outputs, so use a separate
folder for each run you want to retain. The input CSV is read without modification.

Read the CheckML evaluation in Python
-------------------------------------

The full workflow automatically exposes a CheckML object as ``model.checkml_``.
It contains the evaluation already performed for the selected model/filter;
accessing it does not rerun CheckML. The complete model/variant mapping is also
available through ``model.checkml_results_``. Use them directly in another Python workflow without
rerunning the evaluation or reading numbers from the PDF:

.. code-block:: python

   import pandas as pd

   evaluation = model.checkml_
   print(evaluation.score_interpolation, evaluation.score_boundary)
   print(evaluation.warnings)

   score_rows = []
   for model_name, variants in model.checkml_results_.items():
       for variant, evaluation in variants.items():
           score_rows.append({
               "model": model_name or evaluation.model,
               "variant": variant,
               "interpolation": evaluation.score_interpolation,
               "boundary": evaluation.score_boundary,
           })
           print(model_name or evaluation.model, variant)
           print("Subscores:", evaluation.subscores)
           print("CV/test diagnostics:", evaluation.cv_test)
           print("Severe warnings:", evaluation.warnings.severe)
           print("Moderate warnings:", evaluation.warnings.moderate)

   checkml_scores = pd.DataFrame(score_rows)
   print(checkml_scores)

Each ``evaluation`` uses the same result interface as the independent
`CheckML Python API <https://checkml.readthedocs.io/en/latest/CheckML/checkml_python.html>`_.
Scores are on a 0–10 scale; an unavailable score is ``None``, and boundary scores
apply to regression. ``evaluation.to_dict()`` provides JSON-ready scores,
subscores, diagnostics, warnings and raw numerical fields. The results are also
available through ``model.evaluation_results_`` and
``PREDICT/evaluation_results.json`` in the workflow folder.

To skip PDF/Word generation, explicitly set ``checkml=False``. For numerical
results without figures, use ``checkml=False, output_mode="scores"``; those
results remain available through ``model.evaluation_results_``. See
:doc:`../Technical/performance` for output and parallelism options.

Additional API uses
-------------------

1. Run individual modules
~~~~~~~~~~~~~~~~~~~~~~~~~

Import the module you need to run curation, model screening and hyperparameter
optimization, verification, or prediction separately. This example starts a
**separate workflow in your current working directory**. Run the calls in order,
or run a later stage on outputs already produced by an earlier stage:

.. code-block:: python

   from robert.curate import curate
   from robert.generate import generate
   from robert.verify import verify
   from robert.predict import predict

   # CURATE: clean data and select descriptors.
   curate(csv_name="Robert_example.csv", names="Name", y="Target_values")

   # GENERATE: screen models and optimize their hyperparameters.
   generate(
       csv_name="CURATE/Robert_example_CURATE.csv",
       names="Name", y="Target_values",
   )

   # VERIFY and PREDICT: use the saved GENERATE results.
   verify()
   predict()

These are file-based module APIs. They write their own stage folders and do not
return a fitted ``RobertModel``. See :doc:`../Examples/modules/modules` for the
required inputs and outputs of each stage. The ``robert(csv_name=...)`` workflow above
is the convenient choice when you also want predictions from a fitted model
held in memory.

2. Predict new targets and save the results
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Continue with the ``model`` fitted in the standard workflow. Download
:download:`Robert_example_test.csv <../_static/Robert_example_test.csv>` and
provide the **same original predictor columns**, including text categories.
ROBERT applies its fitted encoding, descriptor selection and scaling for you:

.. code-block:: python

   predictions = model.predict(csv_test="Robert_example_test.csv")
   # Reading the table here is only for formatting the exported results.
   new_data = pd.read_csv("Robert_example_test.csv")
   results = new_data.copy()
   results["predicted_target"] = predictions
   results.to_csv("my_predictions.csv", index=False)
   print(results[["Name", "predicted_target"]].head())

Predictions preserve row order and reuse the fitted model without retraining.
The identifier and target columns are optional at prediction time. Keep the
original predictor columns even if ROBERT selected only some of them.

To include new predictions during the full workflow, provide both files:

.. code-block:: python

   run = robert(
       csv_name="Robert_example.csv", csv_test="Robert_example_test.csv",
       names="Name", y="Target_values", workdir="training_and_predictions",
   )

``csv_name`` always identifies the training/evaluation table; ``csv_test`` always
identifies new prediction rows. The target column may be absent from ``csv_test``.

.. rubric:: Add uncertainty to a regression result

.. code-block:: python

   predictions, sd_cv, half_width = model.predict(
       csv_test="Robert_example_test.csv", return_uncertainty="both"
   )
   results["predicted_target"] = predictions
   results["cv_standard_deviation"] = sd_cv
   results["lower_bound"] = predictions - half_width
   results["upper_bound"] = predictions + half_width
   results.to_csv("my_predictions_with_intervals.csv", index=False)

``sd_cv`` is the spread of predictions across repeated CV fits.
``half_width`` gives a symmetric residual-based conformal interval, with
approximate coverage (90% by default). These describe different aspects of
uncertainty: CV spread is model disagreement, and the intervals are not a
guarantee for each observation. The fitted CV models are reused.

Predicted values and uncertainty can be used in a **Bayesian optimization**
workflow to help choose the next candidates to evaluate. An acquisition rule
can balance predicted improvement and uncertainty; ROBERT does not select or
evaluate those candidates automatically. CV spread is a heuristic uncertainty
signal, rather than a calibrated posterior distribution.

3. Classification: predict categories
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

For a binary target, ROBERT's default ``auto_type=True`` detects classification
automatically. Download
:download:`Robert_example_clas.csv <../../tests/Robert_example_clas.csv>`.
Use the same standard workflow, specifying only the identifier and target data:

.. code-block:: python

   classifier = robert(
       csv_name="Robert_example_clas.csv", names="Name", y="Target_values",
   )
   print(classifier.best_model_info())
   print("Detected task:", classifier.problem_type_)
   class_predictions = classifier.predict(csv_test="Robert_example_clas.csv")
   print(class_predictions)

Predictions use the original class labels, including text labels. Predicting
training rows here illustrates the API call; assess predictive ability using
the saved validation/test results. For a multiclass target, explicitly set
``type="clas"``. CheckML runs by default for classification too; read
``classifier.checkml_results_`` using the same loop shown above.

4. Train a specific model
~~~~~~~~~~~~~~~~~~~~~~~~~

To train only MVL (linear regression) and use the model without PFI filtering:

.. code-block:: python

   linear_model = robert(
       csv_name="Robert_example.csv", names="Name", y="Target_values",
       model="MVL", filter_mode="no_pfi", pfi_filter=False,
   )
   print(linear_model.best_model_info())

``model="MVL"`` restricts the model family, ``pfi_filter=False`` disables the
PFI selection stage, and ``filter_mode="no_pfi"`` selects the unfiltered winning
model for API predictions. CURATE's normal descriptor filters still apply.
CheckML remains enabled by default, with results in
``linear_model.checkml_results_``.
