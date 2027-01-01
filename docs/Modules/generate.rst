.. generate-modules-start

Screening of ML models
----------------------

Overview of the GENERATE module
+++++++++++++++++++++++++++++++

.. |generate_fig| image:: images/GENERATE.jpg
   :width: 600

.. centered:: |generate_fig|

BO hyperoptimization
+++++++++++++++++++++

RF uses W055 objective weights ``(0.6, 0.2, 0.2, 0)`` for ordinary CV,
boundary/leverage validation, train-validation gap, and prediction consistency.
This applies to regression RMSE and classification MCC, including PFI candidate
selection. The gap uses in-fold predictions from the same ordinary CV fits,
without test or external rows or additional fits. Regression penalizes the
in-fold/CV RMSE gap relative to the training target range; classification uses
the positive in-fold minus CV MCC gap. The component definitions match the
reviewed RF weight benchmark. W055 was selected for its interpolation gains
in both tasks; its overall mean was second in that screening cohort.
Other RF metrics retain the existing 50/50 objective. If leverage validation
is unavailable, RF uses the existing ordinary-CV-only fallback; a constant
regression target also retains the existing objective.

NN uses objective weights ``(0.6, 0.2, 0, 0.2)`` for ordinary CV,
boundary/leverage validation, train-validation gap, and prediction consistency.
This applies to regression RMSE and classification MCC; other metrics retain
the existing 50/50 objective. Consistency combines variation between CV repeats
with variation in each row's repeated out-of-fold predictions. It reuses the
same CV fits and does not use test predictions. Other algorithms retain their
current objective. If classification leverage validation is unavailable, NN
uses the existing ordinary-CV-only fallback.

``nn_control=True`` also evaluates one regularized single-layer NN after the
adaptive search, unless it is already the winner. Its width and iteration
budget are the midpoints of the NN search bounds, with the upper regularization
bound. It replaces the BO winner only when the same training-only objective is
better. This covers a simple topology that a short adaptive search can miss;
it adds at most one candidate to the default 10+10 search. ``nn_control=False``
disables this additional candidate. Selection never uses CheckML test scores.

.. |bo_fig| image:: images/BO.jpg
   :width: 600

.. centered:: |bo_fig|

Input required
++++++++++++++

This module uses a curated CSV (preferrably coming from a CURATE job).

If the CSV contains ``Set`` labels (``Training``/``CV`` and ``Test``), GENERATE
preserves that partition for every model and PFI variant. ``split``, ``seed``
and ``test_set`` do not replace saved membership. Without ``Set``, GENERATE
selects its test set using the requested splitting options. Ordinary ROBERT
training and prediction fit scaling on the CV pool. The calibrated standalone
CheckML evaluation protocol is unchanged.

MVL descriptor search
+++++++++++++++++++++

MVL searches descriptor subsets before its optional PFI pass. With at most eight
descriptors, all nonempty subsets are screened if they fit within the budget.
For larger pools, Lasso/Elastic Net paths propose supports and bounded forward
and backward searches explore alternatives. Every support is refitted with
ordinary least squares; regularized coefficients are never used as the final
MVL model. The initial greedy neighborhood is limited to 24 descriptors ranked
within the CV pool. A reserved quarter of the screening budget refines up to
three promising subsets through interleaved additions, deletions and swaps.
Residual correlations prioritize additions from the entire available pool,
including descriptors outside the initial 24. Up to four local rounds can undo
earlier choices. This is an approximate search for large descriptor pools.

The defaults screen at most 256 distinct subsets, reuse the repeated/sorted CV
memberships, and evaluate at most eight finalists with the full ROBERT objective.
The all-descriptor model is a finalist control. Test rows do not participate in
proposal generation or selection. The smallest evaluated subset within 1% of
the best MAE/RMSE is selected; for R2, the tolerance is an absolute score gap.
PFI subsequently operates only on the chosen subset. For MVL, the default
``mvl_pfi_mode="validate"`` compares the original reduced proposal with up to
five additional PFI-ranked subsets using the same development objective and
simplicity tolerance. Previously evaluated MVL objectives are reused.
Every PFI support must be a nonempty strict subset of the selected No_PFI
support. A one-descriptor No_PFI model has no PFI variant; its selection audit
records ``reduction_unavailable``. ``mvl_pfi_mode="legacy"`` accepts the original
reduced proposal without additional subset trials. An explicit ``pfi_max`` is
an upper bound and never permits the complete No_PFI support.

Bounded screening controls
~~~~~~~~~~~~~~~~~~~~~~~~~~

``screening_controls=True`` retains a few additional regression candidates
during GENERATE. The existing MVL alternatives also remain available for
numerical CheckML assessment. The publication limit applies only to the final
PDFs: **one No_PFI and one PFI PDF per algorithm** in ``REPORT_models``.
The single overall-best PDF is also copied to the working directory.

CURATE preserves its processed numeric descriptors before correlation pruning
in ``screening_pool.csv`` with ``screening_pool.json``. Row filtering,
preprocessing and the saved ``Set`` partition remain shared across models.
This export is limited to 128 descriptors; constants/missing columns and all
supervised proposals are judged using development rows only.

The controls are:

* A full-pool MVL candidate for No_PFI with at most eight descriptors,
  provided every CV training fold has enough observations.
  Already evaluated full supports are reused. ``mvl_candidates=False`` or
  ``mvl_search=False`` disables this control.
* A small NN on the existing PFI support: one hidden layer with at most ten
  units, ``alpha=0.0001`` and ``max_iter=200``.
  ``nn_control=False`` also disables this PFI candidate.
* A compact RF control using the top three development-fold PFI descriptors
  from the native No_PFI support, with ``max_features=0.7`` and ``max_samples=0.5``.
  All other parameters come from the normal RF search. An explicit ``pfi_max``
  limits its support. Explicit legacy/training-importance overrides retain
  their requested behavior.

A PFI control remains strictly inside the corresponding native No_PFI support.
Its saved database includes those columns, and the original test membership is
preserved. These three proposals and their development objectives are saved in
``GENERATE/Raw_data/No_PFI/control_candidates.json``; their databases are in
``GENERATE/Raw_data/Controls``. Existing MVL alternatives are recorded in
``GENERATE/Raw_data/No_PFI/MVL_candidates.json``. Duplicate models are assessed
once per algorithm/variant.

The No_PFI search and existing objective definitions remain unchanged.
REPORT numerically assesses the alternatives and uses its existing
CheckML ranking rule to select the final PDF for each algorithm/variant.
Scores for unpublished candidates remain in
``PREDICT/evaluation_results.json``. A winning alternative's predictions and
parameters are exported alongside its PDF, with provenance identifying the
original CV-selected recommendation. CheckML-based report selection includes
held-out assessment, so these scores should not be treated as an unbiased
estimate of the complete model-selection procedure.

``screening_controls=False`` disables these additional comparisons and the
CURATE pool export. Existing MVL alternatives, NN BO controls and ordinary PFI
behavior retain their separate options. Classification and other algorithms
keep their current screening protocols. Candidate generation and the native
CV recommendation use development rows only.

PFI preserves the original reduced proposal and its configured retuned
candidates. Automatic selection and ``pfi_mode="validate"`` compare up to five
additional, distinct subset sizes using the existing importance ranking and
the original hyperparameters. Trials cover small, modest and intermediate
reductions; they do not repeat Bayesian optimization or importance calculation.
``pfi_retune`` remains one shared budget for local hyperparameter trials on the
original reduced support, not a budget per new subset. Proposals stay inside
the original BO bounds and preserve integer grids.

A smaller reduced subset is preferred within ``pfi_tolerance=0.01`` of the best
reduced objective (relative for RMSE/MAE, absolute for classification scores).
Its objective must also be at least as good as the best previously evaluated
reduced candidate. The unpruned model remains a No_PFI baseline and cannot win
the PFI slot. Objective values are recorded without a performance judgment;
subsequent CheckML assessment keeps its existing ranking protocol. Explicit
``pfi_mode="legacy"`` accepts the original reduced proposal and skips extra
subsets and retuning. When reduction is possible, both variants are retained.
Exact development evaluations are cached within a workflow using the training
data, descriptor order, model parameters and validation protocol; suffixes and
held-out values do not affect that identity.

``pfi_importance="cv"`` calculates selection importances on the validation rows
of one shuffled k-fold pass within the development pool, stratified for
classification. Each ranking estimator and scaler fit only its fitting fold.
This replaces training-data permutation rankings without multiplying work by
the number of CV repeats. ``pfi_importance="train"`` restores training-data
rankings. Existing PREDICT explanation plots retain their reporting behavior.
The saved test set is excluded from ranking, retuning and subset selection.
These CV objectives are tuning scores; unbiased CV assessment of the complete
selection pipeline requires an outer validation loop. Each model's
``Raw_data/PFI/<MODEL>_pfi_selection.json`` records all candidate subsets,
parameters, objectives and the selection reason.

Defaults are ``pfi_mode="auto", pfi_retune=0, pfi_importance="auto"``.
The reviewed feature-selection benchmark sets the following automatic policies:

.. list-table:: PFI defaults by task and algorithm
   :header-rows: 1
   :widths: 20 30 25 25

   * - Task
     - Algorithms
     - Importance
     - Pruning acceptance
   * - Regression
     - RF, GB, AdaBoost, GP, Ridge
     - Validation folds
     - Reduced-subset comparison
   * - Regression
     - NN
     - Training observations
     - Reduced-subset comparison; no automatic retuning
   * - Classification
     - RF, GP
     - Validation folds
     - Reduced-subset comparison; no automatic retuning
   * - Classification
     - GB, NN, AdaBoost, Logistic
     - Training observations
     - Reduced-subset comparison; no automatic retuning
   * - Regression
     - MVL
     - Validation folds
     - Reduced-subset comparison via ``mvl_pfi_mode="validate"``

Other model/task combinations retain training-ranked importance.
No additional retuning trials are enabled by default. These policies improved
mean CheckML comparisons in both original and fresh synthetic cohorts for the
promoted combinations; they do not guarantee improvement on every dataset.
AdaBoost classification retains its previous policy because the small mean
gain of the complete new protocol accompanied more losses than wins.

Explicit ``pfi_mode`` and ``pfi_importance`` settings override their respective
automatic choices, independently, for every selected algorithm. Use
``pfi_mode="legacy", pfi_importance="train", pfi_retune=0`` to restore previous
single-proposal non-MVL behavior while retaining strict reduction. The full
experimental combination remains available with
``pfi_mode="validate", pfi_importance="cv", pfi_retune=3``.
MVL keeps its existing search and ``mvl_pfi_mode`` settings.

Options are ``mvl_search=True``, ``mvl_max_subsets=256``,
``mvl_exhaustive_max=8``, ``mvl_finalists=8``, ``mvl_tolerance=0.01`` and
``mvl_refine=True``. Eight descriptors require 255 nonempty subsets.
A lower-cost alternative uses ``mvl_exhaustive_max=7, mvl_max_subsets=128``
for complete enumeration of seven descriptors. ``mvl_refine=False`` disables
local refinement.
Use ``mvl_search=False`` for one-fit MVL behavior, or set tolerance
to zero to choose the best evaluated objective with descriptor count breaking
ties. ``GENERATE/Raw_data/No_PFI/MVL_search.json`` records every screened subset,
the full-objective finalists and the selected columns, including parallel runs.
``Raw_data/PFI/MVL_pfi_selection.json`` records the proposed pruning, both CV
losses, and the final choice. The legacy one-fit-plus-pruning combination uses
``mvl_search=False, mvl_pfi_mode="legacy"``.

The default ``--ml_workers 4`` optimizes independent model families in parallel,
automatically reducing the budget to usable CPUs or an administrator's cap.
Each job uses one numerical thread and summaries follow model order. Each model's
adaptive BO sequence stays sequential. See :doc:`../Technical/performance` for
worker controls and reproducibility details.

Automated protocols
+++++++++++++++++++

*  Splits the dataset into training and test sets using various strategies (KN, RND, STRATIFIED, EVEN, EXTRA_Q1, EXTRA_Q5). By default (``split = auto``), the "EVEN" strategy is used for regression, which creates bins across the full y-value range and selects central points, and the "STRATIFIED" strategy is used for classification, which keeps the proportion of each class in the test set.
*  Hyperoptimizes multiple ML models using Bayesian Optimization. Regression combines repeated CV and sorted-CV boundary performance. Classification combines repeated stratified CV and an automatic high-leverage validation holdout.
*  Filters off descriptors with low permutation feature importance (PFI). New models are generated parallely, (1) No PFI and (2) PFI-filtered models.  
*  Creates a heatmap plot with different model types. One plot is generated for No PFI models and another for PFI-filtered models.  
*  Selects and stores the best No PFI and PFI models.  

Technical information
+++++++++++++++++++++

The GENERATE module performs an exploration of various ML algorithms. It uses built-in ML models from scikit-learn [1]. These models are hyperoptimized using Bayesian Optimization [2] to find their optimal parameters.

The software automatically generates a heatmap displaying RMSE values obtained from hyperoptimized algorithms. Furthermore, it performs permutation feature importance (PFI) analysis to identify the most influential descriptors and generate new models with only those descriptors. Users have the flexibility to fine-tune the PFI filter threshold using the "pfi_threshold" parameter. By default (0.2), descriptors are removed when their PFI is lower than 20% of the model's score or 20% of the PFI of the most important descriptor (whichever is larger). While this filter is activated by default, users can deactivate it by setting the "pfi_filter" option to False.

PFI importance determines which descriptors are retained. The retained descriptors
keep their original input order for scoring, saved ``X_descriptors`` metadata,
and later VERIFY/PREDICT/API refits. All raw and scaled training, test and external
matrices use that same order. This matters for seeded stochastic models such as
random forests, whose fitted predictions can change when columns are permuted.
The rule applies to regression and classification. Older PFI results are not
rewritten; rerun GENERATE to obtain scores and metadata with consistent ordering.

Users can choose between different modes for data splitting using the "split" option: (KN, RND, STRATIFIED, EVEN, EXTRA_Q1, EXTRA_Q5). The selection of ML algorithms during screening is tuned through the "model" parameter, offering a range of popular options such as Random Forests (RF), Multivariate Linear Models (MVL), Gradient Boosting (GB), Gaussian Process (GP), AdaBoost (ADAB), MLP Neural Network (NN), ridge regression (RIDGE, regression only) and logistic regression (LOGISTIC, classification only). By default, RF, GB, NN and MVL are screened (LOGISTIC replaces MVL in classification).

20% of the data (with a minimum of 4 points) is used as a test set before hyperoptimization. With the default split, this ensures an even distribution of test points across the range of y values (regression) or across the classes (classification), facilitating a balanced evaluation of the predictions.

EVEN uses a fixed internal quantile-binning rule. It preserves the established
handling of tied targets, extreme values, representative rows and seeded filling
when fewer bins are available. Frozen tests check the exact selected row IDs so
changes in pandas' quantile routines cannot silently redefine this split.

Regression optimizes RMSE by default. Its objective averages repeated-CV error
and the worse of the lowest/highest target folds in sorted CV. This regression
procedure is unchanged. ``error_type`` also supports MAE and R2 for regression.

Optional group, scaffold and time test sets
++++++++++++++++++++++++++++++++++++++++++++++++

.. tab-set::

   .. tab-item:: Choose a test set

      These options reserve a different **held-out test set** without requiring
      you to assign class groups manually:

      .. list-table::
         :header-rows: 1

         * - Goal
           - Options for CLI or Python
         * - Keep experiments from a batch/family together
           - ``split="group", group_column="Batch"``
         * - Hold out whole molecular scaffolds automatically
           - ``split="scaffold", smiles_column="SMILES"``
         * - Predict later measurements from earlier measurements
           - ``split="time", time_column="Date"``

      For example:

      .. code-block:: console

         robert --csv_name data.csv --y Activity --names Name --split scaffold --smiles_column SMILES

      Metadata columns are excluded from predictors automatically. Keep those
      columns in your training table. Whole groups and tied times can make the
      actual test fraction differ from ``test_set``; ROBERT logs the size.
      Invalid/missing metadata produces an error instead of splitting it silently.

   .. tab-item:: Technical limits

      These options change **test selection only**. Training-pool CV, RFECV,
      PFI and the existing sorted/leverage diagnostics retain their ordinary
      protocols. Related observations can therefore share those CV folds.
      Use the independent held-out test results to assess group/scaffold/time
      generalization; this is not grouped or forward-chaining CV, nor a guarantee
      that hyperparameter tuning is free of related-compound leakage.
      CURATE fits transformations and descriptor selection on the remaining CV
      pool; subsequent ordinary CV still permits related observations in its folds.
      CheckML scores are unavailable for these nonstandard test protocols.

      GROUP orders group identifiers using the saved seed, checks both sides of
      each group boundary, and chooses the test set closest to the requested row
      count. SCAFFOLD uses RDKit's
      `Murcko scaffolds <https://www.rdkit.org/docs/source/rdkit.Chem.Scaffolds.MurckoScaffold.html>`_
      without chirality; all acyclic molecules share one scaffold group. RDKit
      must be installed, or use GROUP with precomputed scaffold identifiers.
      This scaffold definition does not combine all chemically similar compounds.
      TIME holds out the latest numeric times or consistently formatted dates;
      equal times stay together. Input row/name sorting does not change temporal
      order. Every mode requires at least two groups/times and a feasible
      remaining CV pool; folds are never silently reduced.

Classification: familiar and unusual observations
++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++

.. image:: images/classification_objective.svg
   :alt: Classification combines ordinary repeated CV performance and performance on an automatically selected high-leverage holdout, with equal weights.
   :width: 100%

.. tab-set::

   .. tab-item:: How it works

      ROBERT now asks two questions when choosing a classifier:

      .. list-table::
         :header-rows: 1
         :widths: 25 55 20

         * - Evaluation
           - What it asks
           - Weight
         * - Ordinary repeated stratified CV
           - Can the model predict observations under ordinary resampling?
           - 50%
         * - Automatic leverage holdout
           - Can it predict unusual combinations of descriptors?
           - 50%

      ROBERT chooses the unusual observations automatically. You do not need
      to define chemical families or supply an extra grouping column. It ranks
      observations by leverage, reserves roughly 20% of the training+validation
      pool, fits on the remaining observations and evaluates the reserved rows.
      The independent internal test set is excluded from this optimization.

      MCC is the default metric. Higher is better, and a negative MCC remains
      negative: inverse predictions are penalized. Consistency between CV
      partitions is **not** an optimization criterion or a tie-breaker.

      If preserving every class on both sides requires different observations,
      ROBERT adjusts the extreme tail automatically and records this adjustment.
      Very small or unsuitable datasets may not support this evaluation. In that
      case, ROBERT explains why and optimizes ordinary CV alone; it does not
      insert a zero or remove observations from the dataset.

      Leverage measures unusual descriptor combinations. It does not guarantee
      that every structurally unfamiliar molecule will be identified. The actual
      holdout size is reported because a score from very few rows can be noisy.

   .. tab-item:: Technical details

      The default maximized objective is
      :math:`0.5\,MCC_{CV} + 0.5\,MCC_{leverage}`. ``MCC_CV`` uses pooled
      out-of-fold predictions from the configured repeated stratified CV;
      ``MCC_leverage`` uses a single estimator fitted on the complementary pool.
      Explicit ``error_type="acc"`` or ``"f1"`` continues to use that metric in
      both components. The ordinary CV settings remain ``kfold`` and
      ``repeat_kfolds``. The leverage component is a descriptor-tail stress test,
      rather than five folds obtained by binning leverage ranks.

      All classification CV, including RFECV and PFI feature selection, uses
      stratified folds. ROBERT checks the actual training pool after the internal
      test split: every class needs at least ``kfold`` observations. Regression
      needs at least ``kfold`` rows. If a pool is too small, the error explains
      which count is limiting; reduce ``kfold`` (minimum 2), reduce the test
      fraction, or add data. Folds are never silently reduced. Feature selection
      also checks the pool it evaluates, which can differ from the final pool.

      GENERATE freezes a common curated descriptor reference before screening.
      The existing internal train/test splitting procedure is unchanged. Leverage
      geometry uses only training+validation rows; the reference columns are
      standardized within that pool. Within a common training pool, model-specific
      curation, hyperparameters and PFI do not change the held-out row positions.
      A descriptor-based internal split can give different models different
      training pools; each such pool receives its own fixed leverage plan.

      Centered ridge leverage is computed as
      :math:`h(x)=1/n+(x-\bar{x})^T(X_c^TX_c+\lambda I)^{-1}(x-\bar{x})`, with
      :math:`\lambda=10^{-6}\max(\operatorname{tr}(X_c^TX_c)/p,1)`.
      An initial ranking selects a provisional typical pool; a second ranking
      uses that pool as its reference. Displayed leverages are recomputed against
      the final fitting pool. Ranking is deterministic, with stable row-order
      tie handling, and never uses model scores to choose a partition.

      Target labels constrain class coverage only. Each class must have at least
      one fitting and one held-out observation. The nominal holdout size is
      ``round(0.2*n)``, enlarged when needed to represent every class and bounded
      to retain every class for fitting. An indistinguishable leverage ranking,
      singleton class or unusable descriptor matrix produces an explicit
      unavailable status and the ordinary-CV-only objective. Existing ordinary
      CV feasibility requirements still apply.

      Parameter CSVs retain ``classification_validation`` as JSON: the protocol,
      reference descriptors, training-pool signature, fitting/holdout positions,
      final leverages and any fallback reason. ``ordinary_cv_score`` and
      ``leverage_score`` store the winning candidate's components; an unavailable
      leverage score is empty. The plan is reused for every hyperparameter
      candidate and both No-PFI/PFI variants, and is checked when VERIFY reloads
      it. A modified training pool is rejected instead of silently changing the
      validation observations. The pool signature checks row identifiers and
      target codes; it is not a fingerprint of all descriptor values.

      These tuning scores are separate from the CheckML score. Existing saved
      optimization results are unchanged: rerun GENERATE to select models with
      the new objective. VERIFY can reconstruct a clearly labeled diagnostic
      from older models' saved descriptors without claiming they used leverage
      during their original optimization.

* [1] `Scikit-learn: Machine Learning in Python <https://jmlr.csail.mit.edu/papers/v12/pedregosa11a.html>`__
* [2] `Bayesian Optimization: Open source constrained global optimization tool for Python <https://github.com/bayesian-optimization/BayesianOptimization>`

Example
+++++++

An example is available in **Examples/Use of individual modules**.

.. generate-modules-end
