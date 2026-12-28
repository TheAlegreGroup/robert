.. verify-modules-start

Predictive ability tests
------------------------

Overview of the VERIFY module
+++++++++++++++++++++++++++++

.. |verify_fig| image:: images/VERIFY.jpg
   :width: 600

.. centered:: |verify_fig|

Input required
++++++++++++++

This module uses a GENERATE folder created in a GENERATE job.

Parameter artifact trust
++++++++++++++++++++++++

Current parameter serialization uses typed JSON for supported values, including
tuples, NumPy arrays, numeric dictionary keys, registered scikit-learn estimators
and GP kernels. It does not import arbitrary Python constructors from CSV text.
Plain legacy JSON/Python-literal parameter files continue to work.

Older CSVs can contain embedded pickle payloads. These are **executable trusted
artifacts**, even though their filename ends in ``.csv``. Loading them is blocked
by default. Prefer regenerating them. If you trust the creator and contents,
explicitly opt in for each imported-artifact workflow:

.. code-block:: console

   robert --verify --params_dir exported_model --trust_artifacts True

The same flag applies to embedded CSV payloads in PREDICT/REPORT. Explicit
CheckML ``model_file`` imports retain their existing behavior and emit a trust
warning; no extra flag is required for those pickle/joblib files.
That explicit import also authorizes this CheckML run to round-trip custom
Python-valued hyperparameters through its own freshly written artifacts. If
those CSVs contain pickle, importing them later in a separate workflow still
requires the explicit CSV trust flag.
For direct helper use, the equivalent is
``deserialize_model_params(text, allow_unsafe_pickle=True)``.
This opt-in permits code execution; it is not a sandbox or a file safety check.
Keep it off for unfamiliar artifacts. Joblib/pickle estimator exports and
``input_encoder.joblib`` also require trusted provenance; typed parameter JSON
does not make their accompanying binary files safe.

Automated protocols
+++++++++++++++++++

*  Constant baseline (not scored): predicts the CV response mean in regression (y-mean), or the majority class in classification. A failed comparison produces a severe warning about insufficient improvement over constant predictions, with no numerical penalty.
*  y-shuffle test: Refits the model for five independently shuffled response vectors using the first five seeds of the ordinary ten-repeat CV schedule (0, 1, 2, 3 and 4). The mean RMSE/MCC sets the test status and its single penalty.
*  X-shuffle baseline (not scored): Refits the model for five independent column-wise permutations of the descriptors, using the same seeds. The five-run mean sets the baseline status; failure adds a warning without a penalty.
*  onehot test: Calculates the accuracy of the model when replacing all descriptors for 0s and 1s. Continuous descriptors are binarized using their own median as the cutoff (value ≥ median → 1, otherwise → 0). This test is not included when the dataset contains descriptors that are already binary.
*  cluster test (regression only): Calculates the accuracy of a trivial baseline that splits the descriptors into two groups with k-means and predicts each point with the mean y value of its group.
*  Linear baseline (not scored): compares the model with a multivariate linear model (MVL, regression) or a logistic regression (classification) using the same descriptors and CV.

Technical information
+++++++++++++++++++++

Each test is compared with the original model through the relative difference in RMSE (regression) or MCC (classification), regardless of the optimization objective selected in GENERATE. The saved model and optimization objective are preserved. A test fails when the "flawed" model is less than 15% worse than the original model, it is unclear between 15% and 30%, and it passes when it is more than 30% worse.
Only y-shuffle, onehot and cluster contribute gradual CheckML penalties, with a combined range of -6 to 0 in regression and -4 to 0 in classification (cluster is N/A there). The constant, X-shuffle and MVL/Logistic baselines have no penalty. They appear in that order to the right of the dotted divider in the plot (see the CheckML score section). The two shared threshold lines extend through X-shuffle and stop before MVL/Logistic. Y-shuffle and X-shuffle use mean circles colored by status, with black outlines and grey +/-1 sample SD bars. Their concise legend key sits to the right of the two existing keys. The five results, means, SDs and seeds are saved in VERIFY/randomization_diagnostics.json and the VERIFY log. Only the CV pool is shuffled; these controls cannot reverse leakage from descriptor selection performed before submission.
For classification, VERIFY also logs performance on the automatic leverage holdout
within the training+validation pool. New GENERATE models reuse their saved row
partition, including PFI variants. This diagnostic is separate from the flawed-model
penalties and does not add a consistency term or a classification boundary score.
Older models receive a clearly labeled reconstructed diagnostic; their original
optimization results are preserved. An unavailable holdout includes its reason.
Lastly, the VERIFY module generates a bar plot summarizing the test outcomes. This visual representation distinguishes between passed, unclear and failed tests, using blue, yellow and red colors, respectively.

Example
+++++++

An example is available in **Examples/Use of individual modules**.

.. verify-modules-end
