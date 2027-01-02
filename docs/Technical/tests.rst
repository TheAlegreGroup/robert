.. include:: ../_guide_details.rstinc
   :start-after: tests-start
   :end-before: tests-end

Regression audit: December 2026
-------------------------------

The audit compares the pre-edit test functions and parametrized scenarios with
the working tree, then executes the complete collected suite and reruns the
changed tests. Comparing 83 historical test files against Git HEAD finds no
removed test functions or lost parametrization. Existing protocols remain
covered, including standalone Python
and CLI REPORT, regression/classification, external prediction, disabled PFI,
single-repeat classification and input row/column permutations.

Scientific checks
+++++++++++++++++

* CURATE retains its original missing-data, categorical, correlation and feature
  selection cases. Feature selections are exact again, rather than broad
  allowed subsets. The no-imputation success case remains tested alongside the
  explicit missing-holdout-descriptor error. Imputation is compared with an
  independent sklearn KNN imputer fitted only to the saved CV pool.
* GENERATE retains all nine scenarios and their saved-model objective,
  descriptor-order, partition and winner checks. The adopted RF/NN objectives
  and model-specific PFI policies have separate numerical regressions.
* VERIFY diagnostics are independently reproduced with sklearn estimators,
  splitters and metrics: pooled repeated CV, shuffled targets, constant-target
  predictions, median-binarized descriptors, the cluster-mean baseline, every
  sorted-CV fold and the classification leverage holdout. The test reference
  does not invoke ROBERT's model loader or evaluation functions.
* PREDICT checks exact outlier identities and standardized residuals calculated
  from saved predictions, correlation diagnostics from the selected descriptor
  matrix, finite predictions/uncertainties, and row/partition integrity.
* The saved RF classification objective is compared with independently fitted
  CV, leverage and training-gap calculations. Fixed-model CheckML compatibility
  remains anchored to the published 2.2.3 references and original fixture hashes.

Changed report expectations follow the actual new selected models. Independent
saved-model fits reproduce their verification results before the report
expectations change. The small two-trial RF workflow now displays interpolation
scores of 0.4 (regression) and 5.3 (classification). These are assessment
regressions for bounded test searches, not predictive-quality requirements.
Every previously checked score component, score-bar image and warning remains
checked; weak classification predictions now have explicit warning assertions.

Additional protocols
++++++++++++++++++++

New tests exercise actual Qt widgets and CLI parsing, subprocess success/error
completion, native PDF parsing and rendering, spreadsheet conversion, atomic
file replacement, HTTP provider request/response protocols, descriptor download
and external-CSV loading, RDKit atom mapping, and real MCS child-process cleanup
and timeout handling. Chromium tests perform native workbook downloads, including
conversion, keeping Excel and cancellation. Desktop bootstrap tests launch real
Qt application processes in both easyROB and CheckML modes.

Provider and descriptor services use local HTTP servers. Molecular tests execute
RDKit, AQME, xTB and Open Babel; model and report tests execute sklearn and native
PDF generation. Cloud-model calls are not needed. Credential-preference tests
use temporary settings files; interactive dialogs are controlled at their UI
boundary. Scientific model fits and their numerical outputs are not mocked in
the new numerical reference checks.

The audit found two behavior defects: the atom-mapping reader rejected valid
unbracketed SMARTS written by its own writer, and a support question about a
concrete failed workflow without results was routed to general guidance. Both
have focused fixes and regressions. General metric questions retain their
documentation route.

Coverage measurement
++++++++++++++++++++

All 1,138 starting scenarios are retained and 119 cases are added. The complete
starting run plus current reruns produce passing results for all 1,257 collected
parent tests, with no missing cases or remaining skips. The last scientific
batch passes all 134 cases, including real AQME workflows, standalone reports,
disabled PFI and the full row/column permutation comparison.

.. list-table:: Final measured coverage
   :header-rows: 1

   * - Scope
     - Line coverage
     - Branch coverage
   * - ROBERT numerical/application modules
     - 90.57%
     - 82.28%
   * - easyROB GUI and support modules
     - 81.11%
     - 65.22%
   * - Combined
     - 85.01%
     - 73.01%

The combined line count is 20,129 of 23,677 executable statements; branch count
is 6,641 of 9,096. Coverage.py's branch-inclusive headline is 81.68%. The 85-90%
target is met for line coverage, while branch coverage remains below that range.

Both application packages are included with the existing test-file omission;
production code is not excluded to meet the coverage target. Subprocess tracing
and checkout-path normalization are independently tested. A collection-to-JUnit
comparison checks that every collected parent test has an executed result;
pytest subtests cannot replace missing parent tests.

Measurements combine the completed baseline and current reruns. Production
source hashes verify which baseline measurements remain valid. Measurements for
the changed GUI modules are replaced by current executions, so stale line
numbers do not inflate coverage. The complete numerical suite runs unchanged
production numerical code; modified expectations are then reexecuted.

The accompanying :download:`machine-readable audit <test_audit_2026_12_18.json>`
records the final test counts,
line/branch totals, source scope, dependency versions and remaining coverage
gaps. The recorded execution platform is Windows; it does not establish that
the same native dependencies are installed on every platform.

Native molecular runs use a temporary test environment built from installed
ROBERT and cheminf environments, including AQME, xTB and Open Babel. Existing
conda environments are not modified. Dependency versions and environment setup
are recorded in the machine-readable audit.

CircleCI portability follow-up
++++++++++++++++++++++++++++++

The subsequent Linux run exposed direct-script import shadowing in the support
CLI: ROBERT's ``_csv.py`` could mask Python's native ``_csv`` extension. The CLI
now imports through the package after removing the script directory from the
search path. Both direct-script and ``python -m`` invocation are exercised.

The MVL search can explore different descriptor subsets with different numerical
libraries. Its integration test now independently refits every shortlisted and
PFI candidate with sklearn, reproduces the repeated-CV/boundary objective, and
checks the exact winner under the configured tolerance and descriptor-count
rule. Fixed objective references, partition checks and the exact descriptor
checks for the other model families remain in place.

CI retains pytest's native-crash handler without forcing a background traceback
dump every two minutes during native plotting and PDF rendering. Native core
crashes still fail the job. Failed runs also retain MVL and PFI selection traces
alongside the existing logs for numerical diagnosis.
