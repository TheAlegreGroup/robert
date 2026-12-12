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

.. |bo_fig| image:: images/BO.jpg
   :width: 600

.. centered:: |bo_fig|

Input required
++++++++++++++

This module uses a curated CSV (preferrably coming from a CURATE job).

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

         python -m robert --csv_name data.csv --y Activity --names Name --split scaffold --smiles_column SMILES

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
      Curation and scaling also retain their existing data scope; selecting a
      chronological test set does not create a fully isolated prospective pipeline.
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
