.. curate-modules-start

Data curation
-------------

Overview of the CURATE module
+++++++++++++++++++++++++++++

.. |curate_fig| image:: images/CURATE.jpg
   :width: 800

.. centered:: |curate_fig|

Input required
++++++++++++++

This module uses a CSV containing the initial database.

CURATE reserves the test set before fitting correlation filters or RFECV/PFI.
By default, 80% of rows form the CV pool and 20% (at least four rows) form the
test set. Every general and model-specific curated CSV contains a ``Set``
column with ``Training`` and ``Test`` labels. GENERATE reuses this membership
instead of selecting a new test set. An existing valid ``Set`` column is
respected; ``test_set=0`` explicitly keeps all rows in the CV pool.

Missing-column decisions, numeric imputation, category mappings, correlation
filters and descriptor selection are fitted on the CV pool. Selected columns
and fitted transformations are applied to the held-out rows. The Pearson plot
also uses CV rows only, and the RFECV descriptor cap is based on the CV-pool
size. Replicate handling and row eligibility checks precede an automatic split.
When a ``Set`` partition is supplied, those checks operate on development rows;
held-out rows remain intact and cannot define training replicates. GENERATE
also fits missing-column exclusions and numeric imputation on development rows,
including when it is run directly without CURATE.
With ``auto_fill=False``, a retained descriptor that is complete in CV but
missing in the holdout produces a validation error; fill those values before
running, rather than learning column exclusions from the holdout.
This isolates the test set; selection is still performed once on the CV pool,
so subsequent CV scores do not estimate the entire selection procedure through
nested CV.

For MVL, the default ``mvl_curation="light"`` skips its RFECV pass while retaining the
CV-fitted missingness, encoding and correlation filters. GENERATE can then
search the full post-correlation descriptor pool. Other model families keep
their existing selection protocols. ``mvl_curation="standard"`` retains MVL
RFECV as an alternative. The light default was selected using the regression
benchmark and independently generated confirmation datasets; it favors the
average of interpolation and boundary scores, with a small observed tradeoff
in interpolation. It does not imply improvement on every dataset.

Comma, semicolon and tab separators are detected automatically. Semicolon files
can use decimal commas (``1,25``) or decimal points (``1.25``) in numeric columns.
Quoted text such as ``"a,b"`` or ``"a;b"`` keeps its punctuation. ROBERT reads
your original file without changing it; the curated CSV is written separately
inside ``CURATE`` using commas as separators.

Replicate measurements
++++++++++++++++++++++

Two rows with the same predictors and target are duplicates even when their
names differ. Choose ``replicate_policy`` explicitly when repeated measurements
are meaningful:

.. list-table::
   :header-rows: 1
   :widths: 20 80

   * - Policy
     - Behavior
   * - ``drop_exact`` (default)
     - Keep the first matching predictors/target row. Different target values survive.
   * - ``keep``
     - Keep every measurement, including identical rows.
   * - ``error``
     - Stop if predictors repeat, including conflicting target measurements.
   * - ``mean``
     - Regression only: average targets for identical predictors; retain the first identifier/metadata.

Matching excludes names and ignored metadata. Explicit group, SMILES and time
columns remain part of the replicate key so distinct experimental partitions
are not merged. ``CURATE/replicates.csv`` records affected identifiers, target
values, curation row positions and actions. Its positions refer to the loaded,
sorted curation table, not original file line numbers. Matching uses the
descriptors after categorical conversion and missing-data handling, before
feature selection. It is not chemical identity matching or a similarity search.
``mean`` is an explicit choice; ROBERT does not average conflicting targets by default.

Automated protocols
+++++++++++++++++++

*  Filters off correlated descriptors (with R\ :sup:`2` higher than 0.7).
*  Filters off variables with very low correlation to the target values (noise, with R\ :sup:`2` lower than 0.001). (Disabled by default)
*  Filters off duplicates.
*  Converts categorical descriptors into one-hot or numerical descriptors.
*  When descriptors still outnumber one third of the CV-pool observations, CURATE applies model-specific RFECV with repeated K-fold cross-validation (PFI for NN/GP). The descriptor cap uses the CV-pool size; the selected columns are retained in both CV and test rows.

Technical information
+++++++++++++++++++++

The CURATE module offers features to improve data quality. These include the removal of correlated variables, noise, and duplicated entries. These options are activated by default to reduce the complexity of the resulting predictors, 
and users can set specific thresholds for the correlation and noise filters using the "thres_x" and "thres_y" parameters. Additionally, the module facilitates the conversion of categorical data, transforming columns containing categorical variables into 
numerical or one-hot encoding values. For example, consider a variable that represents four types of carbon atoms (e.g., primary, secondary, tertiary, quaternary). This variable can be converted using the "categorical" command, offering the following options:

*	“Numbers”: It assigns numerical values (e.g., 1, 2, 3, 4) to describe the different C atom types.
*	“Onehot”: It creates a separate descriptor for each C atom type using 0s and 1s to indicate their presence.

Example
+++++++

Category mappings are fitted once during CURATE and saved in
``CURATE/input_encoder.joblib``. GENERATE carries this artifact into its own
folder so PREDICT can reuse the same codes. Keep it with an exported model.
For example, if ``b`` receives code 1 during training, a new batch containing
only ``b`` still receives code 1.

One-hot names are unique, including when two descriptors share category labels
or a label matches another column. Missing training categories in a new batch
produce zero columns. A missing text value uses an all-zero one-hot vector or
ordinal code -1. Categories absent from the CURATE CV pool use the same zero/-1
representation in held-out and prediction rows. For older models
without the artifact, rerun CURATE and GENERATE to predict raw categories, or
supply numeric descriptors encoded using the original training mapping.

An example is available in **Examples/Use of individual modules**.

.. curate-modules-end
