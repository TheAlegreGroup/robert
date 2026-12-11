Efficient and reproducible workflows
====================================

Choose how many ML jobs may run at once with ``ml_workers``. The default is
``4``, automatically reduced to the CPUs available to the process. Set ``1``
for serial execution, or ``2`` to reserve more resources for other applications.
``nprocs`` continues to control AQME descriptor generation separately.
See :doc:`../API/robert.api` for a complete introduction to loading predictor
tables and targets.

.. code-block:: console

   python -m robert --csv_name data.csv --y response --names Name --ml_workers 4

.. code-block:: python

   from robert.api import RobertModel

   model = RobertModel(ml_workers=4, seed=17)
   model.fit(X, y)

GENERATE runs independent model searches in separate processes. Each search
keeps its adaptive Bayesian optimization steps in order, followed by its PFI
filter. Progress names the models being optimized; detailed model summaries are
printed together in the requested model order. Worker tables never interleave.
Results are published after every search succeeds. A failed search preserves
the previous GENERATE directory.

.. list-table:: Default ML worker budgets
   :header-rows: 1

   * - Execution environment
     - Effective budget
   * - Local process with at least four usable CPUs
     - 4
   * - Process restricted to two CPUs
     - 2
   * - Process restricted to one CPU
     - 1 (serial)
   * - CheckML public web evaluation
     - 1 (enforced by the server)

CPU detection respects process affinity, Linux container CPU quotas (including
parent cgroups), and ``SLURM_CPUS_PER_TASK`` when present. It measures the CPU
allocation, not momentary CPU load. A fractional quota never enables another
whole worker; there is always a minimum of one. A stage can use fewer workers
when it has fewer independent tasks. Cheap linear CV stays serial.

Every job uses one BLAS/OpenMP thread. Splits, seeds, descriptor order and result
aggregation stay fixed. Repeated runs in the same software/numerical environment
should agree; different numerical builds can still differ. The runtime manifest
records both ``ml_workers_requested`` and the effective ``ml_workers`` budget,
plus any administrator limit. Parallel startup and data transfer can cost
more than fitting very small linear models, so compare ``1``, ``2`` and ``4`` on
your own data. More workers also require more memory.

For standalone Python scripts calling module classes with parallel workers,
put workflow calls inside ``if __name__ == '__main__':`` so spawned processes
do not rerun your script. The CLI and ``RobertModel.fit`` manage their entry
points internally.

PDFs share fonts, parsed stylesheets and an image cache within each REPORT call.
The cache expires after the call so a later report loads regenerated figures.
This keeps the existing resolution and report contents.

Identical ordinary-CV evaluations share a bounded in-memory cache during a
workflow (up to 64 MiB). Keys include the actual values, column and row order,
estimator parameters and CV protocol. The original VERIFY evaluation can be
reused by PREDICT; changed targets in flaw tests cannot reuse that evaluation.
Sorted/leverage validation and PFI's distinct fold-scoring policy remain
separate. Explicitly unseeded or stateful estimators bypass prediction caching.
The cache expires at workflow completion and never loads files from disk.
The Python API also transfers selected fitted estimators from its own child
process; if retention is too large for the cache, ordinary refitting remains
available as a fallback.

For expensive single-model evaluations, the same ``ml_workers`` budget runs
ordinary CV repeats in separate processes, reusing the pool across modules.
Results are assembled in repeat/fold order. This also covers regression's
Low/High and applicability-domain partition evaluations. Within a parallel
GENERATE search, CV stays serial: parallel layers never multiply. Cheap linear
fits, stateful/unseeded estimators, and imported estimators requesting their own
multiple jobs keep serial repeat execution. Use ``n_jobs=1`` in imported models
when enabling outer parallelism.

Administrators can enforce a lower limit with ``ROBERT_MAX_ML_WORKERS``. For
example, ``ROBERT_MAX_ML_WORKERS=1`` forces serial ML execution even when the CLI,
YAML configuration or API requests a larger budget. This is separate from
BLAS/OpenMP thread limits and from the number of concurrent web requests.
The CheckML server sets this limit for every evaluation and explicitly selects
one worker on backend versions supporting ``ml_workers``; older releases keep
their existing serial behavior. Updating a local library default cannot expand
an evaluation's server CPU allocation.

Supplied regression forests/trees and supported linear regressors use specialized
SHAP explainers with the same independent background and prediction output as
the generic explainer. Unsupported models keep the generic fallback. Supplied
classifiers still explain hard class predictions: switching to probabilities or
logits would change the explanation and is not an efficiency-only substitution.
ROBERT's existing RF/GB/MVL short-code explanation policies stay unchanged.

For wide tables, CURATE uses the same worker budget for RFECV's independent
folds through sklearn/joblib's process backend, with one inner thread. Its
one-feature elimination step, repeated stratified classification folds, scoring
and tie handling remain unchanged. Correlation filtering reuses target
correlations and rounded matrices without changing its thresholds.

Choose the outputs you need
---------------------------

.. list-table::
   :header-rows: 1
   :widths: 25 25 25 25

   * - Option
     - Predictions and validation
     - Figures and PDF
     - SHAP/PFI diagnostics
   * - ``output_mode="full"`` (default)
     - Yes
     - Yes (API: PDF only with ``report=True``)
     - Yes
   * - ``output_mode="scores"``
     - Yes
     - No
     - Yes
   * - ``output_mode="scores", explanations=False``
     - Yes
     - No
     - Explicitly unassessed

.. tab-set::

   .. tab-item:: Quick start

      To evaluate a model in CheckML without creating pictures or a PDF:

      .. code-block:: python

         from robert.checkml import checkml

         evaluation = checkml(
             csv_name="data.csv", y="response", names="Name",
             output_mode="scores", ml_workers=2,
         )
         print(evaluation.score_interpolation)
         print(evaluation.warnings)

      For ROBERT model discovery inside another workflow:

      .. code-block:: python

         import pandas as pd
         from robert import RobertModel

         training = pd.read_csv("data.csv")
         X = training.drop(columns=["response"])
         y = training["response"]
         new_X = pd.read_csv("new_data.csv")

         model = RobertModel(names="Name", workdir="robert_run",
                             output_mode="scores", ml_workers=2, seed=17)
         model.fit(X, y)
         predictions = model.predict(new_X)
         new_X.assign(predicted_response=predictions).to_csv("predictions.csv", index=False)

      Here ``data.csv`` contains ``Name``, ``response``, and your predictor
      columns. ``new_data.csv`` contains the same predictors for new rows.
      Replace these filenames and column names with yours. Inspect
      ``predictions.csv`` in Python or a spreadsheet; the model's structured
      assessment is also available as ``model.evaluation_results_``.

      Read the numbers from ``PREDICT/evaluation_results.json`` or use the
      returned Python results. Prediction tables remain in ``PREDICT``.
      The same CLI option is ``--output_mode scores``.

   .. tab-item:: Technical details

      Scores mode retains ordinary CV, full-data CV, flaw tests, the
      classification leverage validation, and regression's Low/High and
      applicability-domain calculations. It changes presentation, not the
      optimization budget or scoring definitions. Warnings use structured
      ``PREDICT/diagnostics.json`` data; old log-only outputs remain readable.
      Numeric Williams-plot CSV data remain available without their figure.

      ``explanations=False`` additionally skips SHAP and the display PFI
      calculation. GENERATE's PFI feature-selection filter still runs when
      enabled. Scores do not depend on these display explanations, but the
      feature-relevance warning cannot be assessed. Structured results mark
      ``explanations_assessed=False`` and list the unavailable diagnostic.
      This option requires scores mode, so a full PDF cannot silently omit
      its explanation figures. ``RobertModel(report=True)`` requires full mode.

      To create a complete PDF later, rerun PREDICT in full mode and then
      REPORT; scores-mode output intentionally does not contain its pictures.
