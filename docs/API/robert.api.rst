Python API: use ROBERT in your own workflow
===========================================

Use ``RobertModel`` when you want to train a model and use its predictions inside
a Python script, a notebook, or another data-analysis workflow.
You provide a table of predictors and the values you want to predict. ROBERT
chooses a model; you can then predict new rows using the **same original columns**.

For terminal use, run ``robert --OPTIONS`` to train/select models or
``checkml --OPTIONS`` to evaluate a supplied configuration. Both commands are
installed with ROBERT; see :doc:`../Install/command_line`. In scripts and
notebooks, use ``RobertModel`` as shown below. For CheckML evaluation in Python,
use ``from checkml import checkml`` and follow
:doc:`../CheckML/checkml_python`.

.. image:: images/api_workflow.svg
   :alt: Training data go to fit; the fitted model is reused to predict new rows and export their predictions.
   :width: 100%

.. tab-set::

   .. tab-item:: Start here

      .. rubric:: Before you begin

      Install ROBERT following :doc:`../Install/installation`, then open Python
      in that same environment. For a Jupyter notebook, select the kernel for
      your ROBERT environment. Run the code blocks below **in order**.

      Download these two files and put them beside your notebook or Python script:

      * :download:`Robert_example.csv <../_static/Robert_example.csv>`: training data with known targets.
      * :download:`Robert_example_test.csv <../_static/Robert_example_test.csv>`: new rows to predict.

      **What do X and y mean?**

      .. list-table::
         :header-rows: 1
         :widths: 20 45 35

         * - Name in Python
           - What it contains
           - In this example
         * - ``X``
           - Predictor columns: measurements or descriptors used to make predictions
           - ``x1``, ``x2``, ..., including the categorical column ``x4``
         * - ``y``
           - The known value for each training row
           - ``Target_values``
         * - ``Name``
           - A row identifier, kept as metadata
           - Passed through ``names="Name"``; not used as a predictor

      These examples start with calculated descriptors. If you have only
      SMILES strings, generate descriptors first with :doc:`../Modules/aqme`.
      Calling this API does not automatically run molecular calculations.

      .. rubric:: 1. Load your training table

      .. code-block:: python

         import pandas as pd
         from robert import RobertModel

         training = pd.read_csv("Robert_example.csv")
         X = training.drop(columns=["Target_values"])
         y = training["Target_values"]

         print(X.head())  # The predictor table
         print(y.head())  # The values ROBERT will learn to predict

      .. tip::

         Keep the target column out of ``X``. This avoids giving the model the
         answer as an input. For your own data, replace ``Target_values`` with
         your target column's name and ``Name`` with your identifier column.
         If you have no identifier column, omit ``names`` below.

      .. rubric:: 2. Train a model

      .. code-block:: python

         model = RobertModel(
             names="Name",
             workdir="robert_run",
             model=["MVL"],        # A quick first example: linear regression
             filter_mode="no_pfi",
             pfi_filter=False,
             kfold=3,
             repeat_kfolds=2,
             seed=42,
         )
         model.fit(X, y)

         print(model.best_model_info())

      ``fit`` runs ROBERT's CURATE, GENERATE, VERIFY, and PREDICT stages.
      Inspect their outputs inside ``robert_run``. Set ``report=True`` when
      constructing the model if you also want a PDF report; this requires the
      native PDF dependencies described in the installation instructions.

      For repeated runs inside another workflow, ``output_mode="scores"``
      skips figures and PDFs while keeping numerical validation. Results are
      available in ``model.evaluation_results_`` and
      ``PREDICT/evaluation_results.json``. The default ``ml_workers=4`` enables
      bounded process parallelism and automatically adjusts to the usable CPU
      allocation. Set ``ml_workers=1`` for serial execution. See :doc:`../Technical/performance` for
      examples, output choices, and reproducibility details.

      This example uses a small search to help you get started. For a normal
      model screen, omit ``model``, ``filter_mode``, ``pfi_filter``, ``kfold``,
      and ``repeat_kfolds`` to use ROBERT's defaults. Training will take longer.

      .. rubric:: 3. Predict new rows

      .. code-block:: python

         new_data = pd.read_csv("Robert_example_test.csv")
         predictions = model.predict(new_data)
         print(predictions)

      **Pass the original predictor columns**, including text categories such
      as ``x4``. You do not need to create dummy columns, standardize values,
      or manually remove descriptors ROBERT did not select. A DataFrame's
      columns may be reordered. Its identifier column is optional at prediction
      time, and the target column is not needed.

      ``predict`` returns one value per input row, in the same row order.
      It reuses the fitted model and creates no new plots or CSV files.
      You can call it again for another table without retraining.

      .. rubric:: 4. Save the predictions

      .. code-block:: python

         results = new_data.copy()
         results["predicted_target"] = predictions
         results.to_csv("my_predictions.csv", index=False)
         print(results[["Name", "predicted_target"]].head())

      Your original rows and their predictions are now together in
      ``my_predictions.csv``. You can open this file in a spreadsheet or pass
      ``results`` directly to the next part of your Python workflow.

      .. note::

         Use a separate output folder for each training run. A successful ``fit``
         in the same ``workdir`` replaces its ROBERT module outputs. Failed
         workflows restore the previous completed outputs and raise an exception.
         Prediction calls reuse the model already held in memory.

      .. rubric:: Add uncertainty to a regression result

      .. code-block:: python

         predictions, half_width = model.predict(
             new_data, return_uncertainty="conformal"
         )
         results["predicted_target"] = predictions
         results["lower_bound"] = predictions - half_width
         results["upper_bound"] = predictions + half_width
         results.to_csv("my_predictions_with_intervals.csv", index=False)

      These are symmetric uncertainty intervals with **approximate** coverage;
      they are not a guarantee for each molecule. The technical tab explains
      their calibration and the separate CV standard deviation option.
      The fitted CV models are retained from training and reused for predictions.

      .. rubric:: Classification: predict categories

      For a target such as active/inactive, set ``problem_type="clas"``.
      This independent example uses
      :download:`Robert_example_clas.csv <../../tests/Robert_example_clas.csv>`.

      .. code-block:: python

         classification_data = pd.read_csv("Robert_example_clas.csv")
         X_class = classification_data.drop(columns=["Target_values"])
         y_class = classification_data["Target_values"]

         classifier = RobertModel(
             problem_type="clas",
             names="Name",
             workdir="robert_classification",
             model=["LOGISTIC"],
             filter_mode="no_pfi",
             pfi_filter=False,
             init_points=2,
             n_iter=2,
             seed=42,
         )
         classifier.fit(X_class, y_class)
         class_predictions = classifier.predict(X_class.iloc[:3])
         print(class_predictions)

      Predictions use the original class labels, including text labels.
      Predicting training rows here illustrates the call; assess performance
      using held-out data or the validation results, not this small example.

      .. rubric:: Common problems and how to fix them

      .. list-table::
         :header-rows: 1
         :widths: 35 65

         * - Message or situation
           - What to check
         * - Target name also occurs in X
           - Remove the target column from ``X``. If it is a separate predictor with the same name, rename the target Series with ``y = y.rename("response")``.
         * - Missing predictor columns
           - Pass the raw predictor columns used for ``fit``; do not pass only ROBERT's selected descriptors.
         * - Unknown categorical value
           - The new table contains a category absent during training. Check spelling or add representative labeled training data and fit again. Missing some training categories from a new batch is fine.
         * - X and y indexes must match
           - Build both from the same table after filtering or sorting rows. Each target must correspond to the same row in ``X``.
         * - Missing predictor values
           - Numeric missing values use training-fitted imputation when ``auto_fill=True``. Check missing text categories too; CURATE represents them as an all-zero one-hot vector or code -1.
         * - Python cannot import robert
           - Use the Python environment where ROBERT is installed; select that environment's notebook kernel.

   .. tab-item:: Technical reference and integration

      .. rubric:: Input schema and fitted preprocessing

      Efficiency options are independent of the model protocol:
      ``ml_workers`` controls outer process jobs (default 4, reduced to the
      usable CPUs and any administrator-enforced limit), with one inner
      thread per job; ``output_mode="scores"`` skips presentation; and
      ``explanations=False`` in scores mode explicitly skips SHAP/PFI diagnostic
      explanations. The last choice marks feature relevance as unassessed;
      it does not disable GENERATE's PFI feature selection. ``report=False``
      alone retains the default PREDICT figures. Selected child-process fits
      are transferred to the parent API for reuse when available.

      DataFrames require unique, nonempty string column names; names differing
      only in case are rejected. Targets must be one-dimensional, finite when
      numeric, and present for every training row. A target Series must have
      the same index and order as its predictor DataFrame.

      The API passes raw inputs through the same CURATE module as a CLI run and
      retains its category mappings and numeric KNN imputation. One-hot features have distinct names even when
      different columns share category labels. ``categorical="numbers"``
      retains a fitted ordinal mapping. Unseen categories raise an error.
      ``ignore`` and ``discard`` exclude named columns from API predictors.

      ROBERT then performs its existing curation, selection, and internal split.
      The retained scaler follows ROBERT's existing scaling protocol; the API
      does not introduce fold-local preprocessing or change the CLI protocol.
      By default, point predictions match standard ROBERT PREDICT: regression
      averages all repeated-CV refits; classification uses their majority vote.
      Each model is fitted within the saved **train+validation pool**, excluding
      internal test rows. ``predict(X, prediction_mode="full_refit")`` explicitly
      selects the single estimator refit on that entire pool instead.

      At prediction time, the fitted pipeline encodes raw columns, selects the
      chosen descriptors in their saved order, and applies the retained scaler.
      No fitting or CSV row-name alignment is needed for point predictions.
      Duplicate DataFrame indices and identifier values preserve their positions.
      Additional DataFrame columns are ignored. Raw predictors retained by
      CURATE's missing-data filters are required, including any subsequently
      excluded by feature selection. Columns removed for insufficient data are
      not required. New CLI runs retain the same encoder in
      ``GENERATE/input_encoder.joblib`` and reuse it for raw external inputs.

      .. rubric:: NumPy arrays retain their original column positions

      .. code-block:: python

         import numpy as np
         from robert import RobertModel

         rng = np.random.default_rng(42)
         X_array = rng.normal(size=(60, 12))
         y_array = 5 * X_array[:, 10] + 2 * X_array[:, 2]

         array_model = RobertModel(
             model=["MVL"], filter_mode="no_pfi", pfi_filter=False,
             kfold=3, repeat_kfolds=2, seed=42,
         )
         array_model.fit(X_array, y_array)
         predicted = array_model.predict(X_array[:4])

      Always pass the original number of array columns in their original
      order, even after feature selection. Columns internally named ``x10``
      and ``x2`` keep their original array positions. When fitting a DataFrame
      and later passing an array, use its original input column order,
      including metadata columns that were present during fit.

      .. rubric:: Extract a target from a complete table

      .. code-block:: python

         table_model = RobertModel(
             y_column="Target_values", names="Name",
             model=["MVL"], filter_mode="no_pfi", pfi_filter=False,
         )
         table_model.fit(training)
         predicted = table_model.predict(new_data)

      This form removes the target from predictors before training.
      If passing ``y`` separately, a target name that collides with any input
      column is rejected before workflow outputs are written.

      .. rubric:: Cross-validation and sklearn workflows

      ``RobertModel`` supports cloning, ``get_params``, ``set_params``,
      estimator tags, and sklearn pipelines. Changing parameters invalidates
      fitted state. Call ``fit`` again before prediction. Unsupported nonempty
      fit arguments, including ``sample_weight``, raise an error.

      .. code-block:: python

         from sklearn.model_selection import KFold, cross_val_score

         cv_model = RobertModel(
             names="Name", model=["MVL"],
             filter_mode="no_pfi", pfi_filter=False,
             kfold=3, repeat_kfolds=2, seed=42,
         )
         scores = cross_val_score(
             cv_model, X, y,
             cv=KFold(3, shuffle=True, random_state=42),
             scoring="neg_root_mean_squared_error",
             n_jobs=1,
         )
         print("Outer-fold RMSE:", -scores)

      Each outer fold runs a complete ROBERT search using only its supplied
      training rows, so this is more expensive than evaluating a single fixed
      estimator. Leave ``workdir=None`` so each clone owns a temporary output
      directory. Do not share an explicit workdir across parallel fits.
      Fit/predict numerical contexts serialize calls within one Python process.
      File-producing discovery runs in a separate Python process, so ``fit``
      never changes your notebook/script's working directory. Predict remains
      in memory. The child process adds startup overhead, and shared-workdir
      concurrency remains unsupported. ``_robert_fit.log`` captures its output,
      including errors if a worker fails.
      There is no need to add another scaler or categorical encoder ahead of
      raw inputs in a sklearn pipeline.

      ``score(X, y)`` returns R² for regression or exact-label accuracy for
      classification. It is separate from the CheckML report score.
      ``problem_type_`` records the actual task after any ``auto_type`` detection;
      use ``auto_type=False`` to retain regression for a two-valued numeric target.

      .. rubric:: Matching a command-line ROBERT run

      Use the same input rows, identifier column, model options, split, CV
      settings and random seed in both routes. The API executes the same
      CURATE, GENERATE, VERIFY, PREDICT and optional CheckML reporting stages. It retains
      CURATE's fitted transformations instead of preprocessing a different
      training table before those modules run. CLI raw external inputs also
      reuse those transformations when the fitted encoder artifact is present.

      Default ``predict`` matches standard ROBERT's **external** predictions:
      the regression mean or classification majority vote across CV refits,
      with the same per-row SD. ``prediction_mode="full_refit"`` is an explicit
      alternative and can produce different point predictions.

      Classification searches use the same automatic objective in the API and
      CLI: 50% ordinary repeated stratified CV and 50% high-leverage holdout
      performance (MCC by default). No grouping input is required. The shared
      holdout excludes internal test rows and is frozen across candidate models
      and PFI variants. If unavailable, the search uses ordinary CV alone and
      records the reason. Consistency is not used in optimization or selection.
      See :doc:`../Modules/generate` for the visual guide and technical details.

      Training-row predictions saved by PREDICT are **out-of-fold** results.
      Passing those rows to ``model.predict`` treats them as external inputs;
      use the saved PREDICT CSVs for the OOF results and their assessment metrics.
      Reports can differ in input filenames, paths, commands and run times;
      equivalence concerns their numerical results, scores and warnings.

      .. rubric:: Return values and uncertainty

      .. list-table::
         :header-rows: 1
         :widths: 45 30 25

         * - Prediction call
           - Return value
           - Supported task
         * - ``predict(X)``
           - ``y_pred``
           - Both
         * - ``predict(X, return_std=True)``
           - ``(y_pred, sd_cv)``
           - Both
         * - ``predict(X, return_uncertainty="cv_sd")``
           - ``(y_pred, sd_cv)``
           - Both
         * - ``predict(X, return_uncertainty="conformal")``
           - ``(y_pred, half_width)``
           - Regression
         * - ``predict(X, return_uncertainty="both")``
           - ``(y_pred, sd_cv, half_width)``
           - Regression

      Every returned array has one entry per input row. An explicit
      ``return_uncertainty`` overrides ``return_std`` with a warning.

      * **CV SD:** standard deviation across the selected estimator's repeated
        CV refits, using its saved folds and repeat settings. These models are
        retained during fit and cached. This measures disagreement, not a calibrated
        predictive distribution. For classification it is numeric class-code
        spread, not a probability or a label-invariant uncertainty measure.
      * **Conformal half-width:** symmetric residual-based calibration, using
        a held-out training-pool slice when large enough and otherwise OOF-mean
        residuals. The calibration predictor differs from the default CV ensemble
        and from the optional full-pool refit, so coverage is approximate at
        ``conformal_coverage`` (default 0.9) in both prediction modes.
        Configure ``conformal_calib_frac`` (default 0.15) and
        ``conformal_enable`` (default True). Disabled or unavailable intervals
        raise an error when requested. This is separate from CV SD.

        Calibration selects the residual at one-based rank
        ``ceil((n_calibration + 1) * conformal_coverage)`` directly. For example,
        20 residuals at 90% coverage select residual 19 in ascending order.
        A finite split-calibration interval at 90% needs at least 9 residuals.
        If the requested split cannot supply that rank while leaving enough
        fitting rows, ROBERT uses its existing approximate OOF-mean residual
        fallback. ``conformal_calibration_method_`` records ``"split"`` or
        ``"oof_mean"`` after an interval request. If neither source supports a
        finite interval, the request raises an actionable error; it never clips
        the rank to claim unsupported coverage. Ordinary predictions and CV SD
        remain available. The split-conformal rank argument is described in
        `these lecture notes <https://www.stat.berkeley.edu/~ryantibs/statlearn-s24/lectures/conformal.pdf>`_.

      .. rubric:: Save, reload, and manage output files

      .. code-block:: python

         import joblib

         joblib.dump(model, "trained_robert.joblib")
         restored_model = joblib.load("trained_robert.joblib")
         restored_predictions = restored_model.predict(new_data)

      The artifact contains fitted preprocessing, model metadata, the estimators
      (including the cached CV ensemble),
      and processed training-pool data used for uncertainty refits.
      It can predict without the original ROBERT output directory.
      Use the same ROBERT, Python, and scientific-library versions when loading;
      this is a Python serialization format, not a cross-version interchange
      format. Load only artifacts you trust.

      With ``workdir=None``, ``model.cleanup()`` removes temporary workflow
      files while keeping the fitted model usable for prediction. A context
      manager also cleans those files on exit:

      .. code-block:: python

         with RobertModel(model=["MVL"], filter_mode="no_pfi", pfi_filter=False) as temporary_model:
             temporary_model.fit(X, y)
             predicted = temporary_model.predict(new_data)

      Explicit output folders are not removed by ``cleanup``. Figures and
      reports are generated during fit; predict returns arrays for you to
      export. Matplotlib's backend and interactive mode are restored after fit.

      Constructor and ``set_params`` typos raise ``ValueError``. Unknown
      ``fit`` keywords raise ``TypeError`` even when their value is ``None``;
      ``sample_weight=None`` is the one supported no-op for sklearn metadata
      routing. Nonempty sample weights are rejected rather than ignored.
      Invalid arguments are checked before starting discovery and do not clear
      a previously fitted estimator. A failure during discovery clears fitted
      state and preserves the previous completed output folders.

      .. rubric:: Fitted attributes

      .. list-table::
         :header-rows: 1
         :widths: 35 65

         * - Attribute
           - Meaning
         * - ``n_features_in_``
           - Original input column count, including input metadata; excludes a target extracted through ``y_column``.
         * - ``feature_names_in_``
           - Original DataFrame column order; absent for array training inputs.
         * - ``input_features_``
           - Raw predictors after excluding identifiers, ignored columns, and discarded columns.
         * - ``selected_features_`` / ``X_columns_``
           - Encoded descriptors selected by ROBERT, in the estimator's saved order.
         * - ``preprocessor_``
           - Fitted sklearn pipeline for encoding/imputation, selection, and scaling.
         * - ``estimator_``
           - Single estimator refit on the saved train+validation pool, used by ``prediction_mode="full_refit"``. Default prediction uses the cached CV ensemble. Classifier outputs use internal codes; ``RobertModel.predict`` restores original labels.
         * - ``report_results_``
           - Structured REPORT results by model and PFI variant, available after ``fit`` with ``report=True``.
         * - ``problem_type_`` / ``classes_``
           - Fitted task and, for classification, original class labels.
         * - ``workdir_``
           - Location of workflow outputs, or None after managed-output cleanup/loading.

      .. rubric:: Constructor and methods

      .. autoclass:: robert.api.RobertModel
         :members: fit, predict, score, best_model_info, get_params, set_params, cleanup
         :no-inherited-members:
