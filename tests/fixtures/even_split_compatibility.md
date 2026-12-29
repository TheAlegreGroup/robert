The JSON alongside this file freezes ordered EVEN test selections captured from
unmodified ROBERT revision `f3a2736c6cad1b3b80dd5013c0e6d7c7e583a542`, with
pandas 3.1.2 and NumPy 2.5.5. Tests never regenerate these expectations.

The ten public regression CSVs are already present in `checkml_223/`. Their LF
normalized hashes anchor the input data, and both selected positions and names
are checked. Seeds 0-9, 17 and 42 cover the ordinary repeat schedule and the
published-reference examples. Fourteen synthetic cases cover small datasets,
ties, collapsed bins and seeded filling, adjacent floating-point values, large
and small scales, float32, large integers, and nonconsecutive row labels. Three
test fractions exercise adaptive bin counts. Floating-point inputs are stored
in hexadecimal to retain their exact binary values. Existing constant-target
rejection is captured as an error outcome, not changed by this compatibility work.

The internal helper fixes the operation order used by the captured implementation:
linspace probabilities with upward rounding where needed, linear quantile
interpolation, ordered duplicate removal, right-closed intervals and inclusion
of the lowest endpoint. EVEN's extreme exclusion, representative selection,
adaptive bin count, output ordering and seeded fill are unchanged. Only the EVEN
branch uses this helper; other partition modes retain their implementations.

Frozen selections always run, including with other pandas versions. Differential
tests against `qcut` run only with the captured oracle versions. They exercise
1,800 bin-label comparisons and numeric dtypes; an additional test disables the
library quantile/cut functions to verify EVEN no longer calls them. The original
pandas rejection of native float16 input is preserved.

The separately supplied 37-dataset research bundle was checked read-only: all
384 ordered selections for its 32 regression datasets and 12 seeds matched the
unmodified implementation. Its five classification datasets use STRATIFIED.
Research input data and private benchmark outputs are not copied into this fixture.
Model-fitting libraries remain pinned; fixed splitting does not replace those
reproducibility requirements.
