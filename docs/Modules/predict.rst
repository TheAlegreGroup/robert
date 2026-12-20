.. predict-modules-start

New predictions and feature analysis
------------------------------------

Overview of the PREDICT module
++++++++++++++++++++++++++++++

.. |predict_fig| image:: images/PREDICT.jpg
   :width: 600

.. centered:: |predict_fig|

Input required
++++++++++++++

This module uses a GENERATE folder created in a GENERATE job.

``--output_mode scores`` keeps predictions and numerical validation while skipping
figures and PDFs. SHAP/PFI diagnostics remain enabled; explicitly add
``--explanations False`` to skip them and mark feature relevance as unassessed.
See :doc:`../Technical/performance` for output choices and parallel CV.

Automated protocols
+++++++++++++++++++

   *  Calculates R2, MAE and RMSE (for regression) or accuracy, F1 score and MCC (for classification) for the 10x 5-fold CV (training+validation) and test sets of the best No PFI and PFI models found in a GENERATE job.
   *  Also calculates full-data CV metrics using the combined internal CV and test sets, with the same model, descriptor scaling, canonical row order, and repeated CV settings (stratified for classification). These metrics are logged as ``Full data 10x 5-fold CV`` (or the configured CV settings) and provide the baseline for the report's CV–Test split comparisons: scaled RMSE for regression and MCC for classification.
   *  For regression boundary analyses, logs both held-out test RMSEs and pooled out-of-fold CV RMSEs for the remaining 80% training pools. The report compares these CV RMSEs with full-data CV; held-out errors continue to determine the boundary scores, and degradation baselines retain the RMSE of averaged out-of-fold predictions.
   *  Predicts values for the test set or an external test set (if any). If the measured y values are included in the external test set, the model metrics from the previous point will be included, otherwise only the predicted y values will be retrieved. 
   *  Performs an outlier analysis.
   *  Performs a SHAP feature analysis.
   *  Performs a PFI feature analysis.

Technical information
+++++++++++++++++++++

The PREDICT module uses models obtained in the GENERATE module to compute various metrics, including R2, MAE, and RMSE (regression), and accuracy, F1 score, and MCC (classification). This module also enables predictions for an external test dataset, incorporating predictor metrics when measured y-values are available. In cases where measured y-values are absent, the module shows predicted y-values in the resulting PDF report and within the csv_test folder created inside the PREDICT main folder.
Furthermore, this module conducts feature importance analysis through PFI and SHAP methods, which analyze how descriptors impact model performance. The PREDICT module also identifies outliers by measuring the absolute errors between predicted and measured y values. The detection of outliers is based on the “t_value” option, defaulted to two and measured in SD units. This default t-value identifies outliers in predictions exhibiting errors surpassing two SDs (approx. 5% of a normal population).

Example
+++++++

External prediction rows keep their original order, including repeated identifiers.
They are never removed for missing data, and prediction columns are never dropped
because a new batch is incomplete. Numeric gaps use training-fitted KNN neighbors;
ignored/discarded metadata and the target do not affect those distances. If an
older model has no CURATE encoder, already encoded numeric input uses the saved
model database as its imputation reference. It never fits an imputer on new rows.

An invalid value (such as infinity, an unseen category, or a numeric gap when
``auto_fill=False``) stops the batch with the original row positions, column names
and reasons. No partial prediction table is silently returned. In Python,
``PredictionInputError.failures`` contains that per-row table and
``row_positions`` identifies the affected input positions. Correct those rows and
retry the batch. Missing raw columns produce an explicit schema error.

Output safety and custom folders
++++++++++++++++++++++++++++++++++++++++

CURATE, GENERATE, VERIFY and PREDICT write into a temporary directory and replace
their previous module folder only after the new run succeeds. A failed full CLI
workflow restores its previous module outputs and reports. Python callers receive
exceptions; failed CLI commands return a nonzero exit status. Error messages are
printed even when incomplete output files are discarded. Keep a separate working
directory for independent projects; these protections do not provide concurrent
writers or recovery from a process forcibly killed during publication.

For an individual module, ``--destination`` selects its output directory:

.. code-block:: console

   python -m robert --predict --params_dir GENERATE/Best_model --csv_test new_data.csv --destination predictions

This writes the results into ``predictions``. Use a dedicated output folder,
separate from input files. For an entire workflow, AQME, CHECKML or REPORT, use a
separate working directory instead of ``destination``. If you put GENERATE results
in a custom directory, pass its ``Best_model`` subfolder with ``--params_dir`` to
later VERIFY/PREDICT calls. REPORT reads the standard module folders in its working
directory.

An example is available in **Examples/Use of individual modules**.

.. predict-modules-end
