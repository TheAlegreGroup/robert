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
*  At the end of the curation process, the program uses scikit-learn’s RFECV with repeated K-fold cross-validation to select the most relevant descriptors. The selection can average importances across multiple models (e.g., RF, GB, ADAB) and ensures that the number of descriptors is reduced to one third of the datapoints.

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
ordinal code -1; an unseen nonmissing category raises an error. For older models
without the artifact, rerun CURATE and GENERATE to predict raw categories, or
supply numeric descriptors encoded using the original training mapping.

An example is available in **Examples/Use of individual modules**.

.. curate-modules-end
