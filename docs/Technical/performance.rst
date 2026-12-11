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
