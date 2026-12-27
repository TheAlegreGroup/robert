-----------
Development
-----------

Package layout
++++++++++++++

Public workflows and their ``*_utils`` modules remain directly inside ``robert``.
Shared implementation helpers live in ``robert/_internal``; developer utilities
live in ``robert/tools`` and can be launched with
``python -m robert.tools.<tool>``. ``robert.api`` remains the estimator API,
and ``robert/_version.py`` remains the release-version source.

Older helper import paths resolve lazily to the same implementation modules,
preserving saved preprocessing objects and shared runtime caches.
All new report PDFs use the ``CheckML_report`` prefix, including full ROBERT
workflows, standalone CheckML, and model-specific reports.

.. include:: ../../README.md
   :parser: myst_parser.sphinx_
   :start-after: ## Developers and help desk
   :end-before: ## License
