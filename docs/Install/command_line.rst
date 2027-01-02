Command line
============

Install ROBERT following :doc:`installation`, then activate that environment
in your terminal or Anaconda Prompt. The ``robert[full]`` installation supplies
the ``robert`` command:

.. code-block:: shell

   conda activate robert
   robert --help

Train a model with ROBERT
-------------------------

Download :download:`Robert_example.csv <../_static/Robert_example.csv>` and
open a terminal in a dedicated working directory containing the file:

.. code-block:: shell

   robert --csv_name "Robert_example.csv" --names "Name" --y "Target_values"

To run one module, add its flag, for example ``--curate`` or ``--predict``.
Use ``robert --help`` for the available options. Successful runs replace module
outputs in the working directory; use a different directory for each run you
want to retain.

If the terminal cannot find a command
-------------------------------------

Activate the environment in which ROBERT was installed. For a source checkout,
install the updated code from the repository root to regenerate its commands:

.. code-block:: shell

   python -m pip install -e ".[full]"
   robert --help

Existing ``python -m robert`` invocations remain supported. The direct ``robert``
command is the recommended terminal interface.
