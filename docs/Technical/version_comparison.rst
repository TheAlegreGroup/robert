Compare ROBERT versions from the CLI
========================================

``compare_robert_versions.py`` in the repository root runs the complete
CURATE–GENERATE–VERIFY–PREDICT–REPORT workflow for every CSV in a folder, once
with published ROBERT 2.2.3 and once with a frozen copy of the updated source.
It accepts any number of datasets. The first column must contain names, the
second the target, and the remaining columns the descriptors.

Run the comparison
------------------

Activate the ROBERT Python environment and run the script from the repository:

.. code-block:: powershell

   conda activate robert
   python compare_robert_versions.py "C:\path\to\new_datasets"

To force classification for selected datasets, repeat ``--classify`` with their
filename or stem:

.. code-block:: powershell

   python compare_robert_versions.py "C:\path\to\new_datasets" --classify Boryl_DFT --classify Another_dataset

Only ``--csv_name``, ``--y`` and ``--names`` are passed to ROBERT. Explicit
classification overrides add ``--type clas``. Otherwise ROBERT's own automatic
type detection is unchanged. No seed, model, search budget, worker or feature
selection options are supplied. Copies are named ``input.csv`` so filenames
containing spaces work without changing the source files.

The default is one workflow at a time for cleaner elapsed-time comparisons.
Use ``--jobs 4`` to run four concurrent workflows, like the previous batch.
This changes orchestration only; it does not change ROBERT's modeling options.

Use ``--dry-run`` to inspect the exact commands without running workflows or
creating results. ``--output "C:\path\to\comparison"`` selects a separate output
folder; otherwise results are placed alongside the source CSVs.

Cached versions and reproducibility
-----------------------------------

On this computer the script automatically reuses the genuine 2.2.3 package from
the previously cached experiment. If that cache has been removed, it downloads
only the pinned ``robert==2.2.3`` wheel; it does not install or replace packages
in the active Python environment. ``--offline`` forbids this download.
``--v223-python`` can identify another existing 2.2.3 environment.

Each comparison preserves both packages and the original published metadata in
``.comparison/packages/v223`` and ``.comparison/packages/update``. Both versions
run using the same Python executable and installed scientific dependencies.
The script records their versions, source hashes and available Git provenance.

The update is copied from the repository's current working tree, including
uncommitted changes, rather than the older cached update used for the previous
benchmark. ``--update-source`` can select another repository or package parent.
Resumed comparisons always use their original frozen packages. A subsequent
source edit therefore cannot silently change half of a comparison.

To reuse the preserved packages with another dataset folder:

.. code-block:: powershell

   python compare_robert_versions.py "C:\data\next_batch" --v223-source "C:\data\previous_batch\.comparison\packages\v223" --update-source "C:\data\previous_batch\.comparison\packages\update" --offline

Results and timing
------------------

The output contains:

.. code-block:: text

   v223/<dataset>/input.csv, CURATE/, GENERATE/, VERIFY/, PREDICT/, REPORT_models/, best PDF, run.log
   update/<dataset>/input.csv, CURATE/, GENERATE/, VERIFY/, PREDICT/, REPORT_models/, best PDF, run.log
   comparison_report.pdf
   comparison_report.md
   comparison_summary.csv
   comparison_all_scores.csv
   comparison_all_scores.json
   comparison_execution_times.csv
   comparison_protocol.json
   comparison_state.json
   .comparison/packages/

The summary compares the overall-best report automatically retained by each
ROBERT run. Native PDF scores are checked against assessment JSON when present.
Updated MVL alternatives are supported, including additional assessed candidates
that do not have their own PDF. Unavailable scores remain ``N/A``.

Timing reports include both the requested sum of CURATE + GENERATE + VERIFY +
PREDICT and the elapsed time of the entire CLI process, including REPORT.
The native stage sum uses each of the four original model logs once; shared
summaries, nested candidate logs and copied alternative logs are excluded.
Whole-process elapsed time includes the additional MVL candidate assessment
performed during REPORT and up to one second of completion polling latency.
Concurrent runs share the machine, so their times are workload measurements
rather than isolated CPU benchmarks. Existing administrator worker ceilings
and numerical environment settings are respected.

Resume or retry
----------------

.. code-block:: powershell

   python compare_robert_versions.py "C:\path\to\new_datasets" --resume

Completed runs are validated and skipped. Interrupted or failed attempts are
preserved under ``.comparison/attempts`` before retrying their dataset folders.
Input copies, source snapshots and scientific dependency versions are checked
before resuming. Use the same ``--output`` if a separate output folder was
selected originally. Classification overrides already recorded in the protocol
need not be repeated. Ctrl+C stops the script's child workflows; completed runs
remain available for a later resume.

If an original CSV was corrected after the comparison was prepared, explicitly
refresh that dataset. This reloads its names/target columns and input hash,
archives both previous version folders, and reruns the pair with identical
corrected data. Other completed datasets are kept:

.. code-block:: powershell

   python compare_robert_versions.py "C:\path\to\new_datasets" --resume --refresh M Pd --jobs 4

``--exclude Clas_2`` removes a dataset from the comparison and summary, while
preserving its previous outputs in ``.comparison/attempts``. It also works when
starting a new comparison. Exclusion and refresh can be combined:

.. code-block:: powershell

   python compare_robert_versions.py "C:\path\to\new_datasets" --resume --refresh M Pd --exclude Clas_2 --jobs 4

Let the current invocation finish or stop it before resuming; active workflows
block input refresh. Use ``--dry-run`` to preview the new commands without
changing any files. Completed input-checksum discrepancies are accepted only
when both versions' recorded CURATE input hashes prove they consumed the same
current CSV and the original names/target still match. Such bookkeeping repairs
are recorded in the protocol; otherwise an explicit refresh is required.

Failed workflows retain their logs and appear as failures in the summary; the
script returns a nonzero exit status. The final PDF/CSV reports are regenerated
when a resumed comparison finishes. Existing result folders are never silently
overwritten by a new comparison.
