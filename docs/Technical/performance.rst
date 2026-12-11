Efficient and reproducible workflows
===================================

Choose how many ML jobs may run at once with ``ml_workers``. Start with two or
four on a machine with enough memory. The default, ``1``, uses serial execution.
``nprocs`` continues to control AQME descriptor generation separately.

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

Every job uses one BLAS/OpenMP thread. Splits, seeds, descriptor order and result
aggregation stay fixed. Repeated runs in the same software/numerical environment
should agree; different numerical builds can still differ. The runtime manifest
records the requested worker count. Parallel startup and data transfer can cost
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
