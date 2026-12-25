Command line: ROBERT and CheckML
================================

Install ROBERT following :doc:`installation`, then activate that environment
in your terminal or Anaconda Prompt. Both commands are installed with the
``robert[full]`` installation: ROBERT supplies ``robert`` and its CheckML
reporting dependency supplies ``checkml``. For evaluation alone, install
``checkml`` instead:

.. code-block:: shell

   conda activate robert
   robert --help
   checkml --help

.. list-table:: Choose the workflow
   :header-rows: 1
   :widths: 25 40 35

   * - Command
     - Purpose
     - Dataset
   * - ``robert --OPTIONS``
     - Curate data, select/train models and generate evaluation reports.
     - Initial descriptor pool and target values.
   * - ``checkml --OPTIONS``
     - Evaluate a supplied model configuration without selecting new features
       or tuning it.
     - Complete dataset with only the final descriptors used by that model.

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

Evaluate an existing model with CheckML
---------------------------------------

Download :download:`checkml_example.csv <../CheckML/examples/checkml_example.csv>`
and run this MVL (linear regression) example in its own working directory:

.. code-block:: shell

   checkml --csv_name "checkml_example.csv" --names "Name" --y "Target_values"

For another estimator, add ``--model_params "model_params.csv"`` with its class
and hyperparameters. ``robert --checkml`` accepts the same evaluation options.
Without a CSV, ``robert --checkml`` regenerates the CheckML reports from the
existing ROBERT workflow results. Full workflows run this final stage automatically.
``--report`` remains a compatibility alias for reporting existing results.
See :doc:`../CheckML/checkml_command_line` for classification and saved-model
examples, and :doc:`../CheckML/checkml_database` for the required input format.

With no options, ``checkml`` opens the desktop interface. Terminal evaluations
use the options shown above; ``checkml --help`` displays help without opening
the interface.

Python scripts and Jupyter notebooks
------------------------------------

Use Python imports inside a script or notebook, with keyword arguments instead
of terminal ``--options``:

.. code-block:: python

   import pandas as pd
   from robert import RobertModel
   from checkml import checkml

   data = pd.read_csv("Robert_example.csv")
   model = RobertModel(names="Name", workdir="robert_run")
   model.fit(data.drop(columns="Target_values"), data["Target_values"])

   evaluation = checkml(
       csv_name="checkml_example.csv", names="Name", y="Target_values",
   )
   print(evaluation.score_interpolation)

The examples use different CSVs: ROBERT learns a model from its initial pool;
CheckML evaluates the final feature set supplied for an existing configuration.
The :doc:`ROBERT API guide <../API/robert.api>` explains fitting and prediction;
the :doc:`CheckML Python guide <../CheckML/checkml_python>` explains evaluation
results and model inputs. Select the same environment as your Jupyter kernel.
Terminal commands return a nonzero exit status on failure; Python API calls
raise exceptions that your script can handle.

If the terminal cannot find a command
-------------------------------------

Activate the environment in which ROBERT was installed. For a source checkout,
install the updated code from the repository root to regenerate its commands:

.. code-block:: shell

   python -m pip install -e ".[full]"
   robert --help
   checkml --help

Existing ``python -m robert`` invocations remain supported. The direct commands
are the recommended terminal interface.
