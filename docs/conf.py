# Configuration file for the Sphinx documentation builder.
#
# This file only contains a selection of the most common options. For a full
# list see the documentation:
# https://www.sphinx-doc.org/en/master/usage/configuration.html

# -- Path setup --------------------------------------------------------------

# If extensions (or modules to document with autodoc) are in another directory,
# add these directories to sys.path here. If the directory is relative to the
# documentation root, use os.path.abspath to make it absolute, like shown here.
#
import os
import sys
# Ensure that modules can be imported without installing ROBERT
sys.path.insert(0, os.path.abspath('..')) 



# -- Project information -----------------------------------------------------

project = 'robert'
copyright = '2023, Juan V. Alegre Requena, David Dalmau Ginesta'
author = '2023, Juan V. Alegre Requena, David Dalmau Ginesta'

# The full version, including alpha/beta/rc tags
import runpy
from pathlib import Path
release = 'v' + runpy.run_path(str(Path(__file__).resolve().parents[1] / 'robert/_version.py'))['ROBERT_VERSION']


# -- General configuration ---------------------------------------------------

# Add any Sphinx extension module names here, as strings. They can be
# extensions coming with Sphinx (named 'sphinx.ext.*') or your custom
# ones.
extensions = ['sphinx.ext.autodoc',
              'sphinx_design',
              'myst_parser',
              ]

source_suffix = {'.rst': 'restructuredtext', '.md': 'markdown'}

# Pages that moved keep their old URLs working (links in papers, the CheckML
# web app and earlier easyROB versions point to them).
redirects = {
    'README': 'index.html',
    'Tutorials/checkml_database': 'https://checkml.readthedocs.io/en/latest/CheckML/checkml_database.html',
    'Tutorials/checkml_evaluation': 'https://checkml.readthedocs.io/en/latest/#use-checkml',
    **{f'{folder}/{page}': (
        'https://checkml.readthedocs.io/en/latest/#use-checkml'
        if page == 'checkml_evaluation' else
        f'https://checkml.readthedocs.io/en/latest/CheckML/{page}.html'
    ) for folder in ('Report', 'CheckML') for page in (
        'score', 'checkml_database', 'checkml_evaluation', 'checkml_privacy',
        'repro', 'checkml_command_line', 'checkml_desktop', 'checkml_python',
        'checkml_web', 'checkml_data_leakage', 'checkml_improve',
    )},
}
# Generate the redirects with Sphinx's built-in HTML templates, without an extra extension.
html_additional_pages = {page: 'redirect.html' for page in redirects}
html_context = {'redirects': redirects}

# Add any paths that contain templates here, relative to this directory.
html_theme_options = {
    'collapse_navigation': False,
}

# Avoid paths in class names i.e. 
# class robert.robert.curate.curate -> class curate
add_module_names = False

# Add any paths that contain templates here, relative to this directory.
templates_path = ['_templates']

# Build htlm steps for tutorials
html_static_path = ['_static']
html_js_files = ['steps.js', 'tab_links.js']
html_css_files = ['custom.css']

# List of patterns, relative to source directory, that match files and
# directories to ignore when looking for source files.
# This pattern also affects html_static_path and html_extra_path.
# The old CheckML sources remain available to source-based tools; their published
# URLs redirect to the independently maintained CheckML documentation.
exclude_patterns = ['_build', 'Thumbs.db', '.DS_Store', 'CheckML/*.rst']

# Disable  smartquotes which might transform '--' into a different character
smartquotes = False

# -- Options for HTML output -------------------------------------------------

# The theme to use for HTML and HTML Help pages.  See the documentation for
# a list of builtin themes.
html_theme = 'sphinx_rtd_theme'

# Add any paths that contain custom static files (such as style sheets) here,
# relative to this directory. They are copied after the builtin static files,
# so a file named "default.css" will overwrite the builtin "default.css".
html_static_path = ['_static']
