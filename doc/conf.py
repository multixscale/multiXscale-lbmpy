#!/usr/bin/env python3
# -*- coding: utf-8 -*-
#
import datetime
import re
import lbmpy

extensions = [
    "sphinx.ext.autodoc",
    "sphinx.ext.doctest",
    "sphinx.ext.intersphinx",
    "sphinx.ext.mathjax",
    "sphinx.ext.napoleon",
    "sphinxcontrib.bibtex",
    "sphinx_autodoc_typehints",
    "sphinx.ext.autosummary",
    "myst_nb",
]

add_module_names = False
templates_path = ["_templates"]
source_suffix = ".rst"
master_doc = "index"

project = "lbmpy"
author = "Martin Bauer, Markus Holzer, Frederik Hennig"
copyright = (
    f"{datetime.datetime.now().year}, Martin Bauer, Markus Holzer, Frederik Hennig"
)

version = lbmpy.__version__
release = re.search(r"(([ab]?[0-9]+\.?)+)(\+)?", version).groups()[0]

announcement: str | None
if version != release:
    announcement = (
        f"This is the documentation for the development revision {version} of lbmpy. "
        f"<a style='color: inherit' href='https://pycodegen.walberla.net/docs/lbmpy/{release}/'>"
        "View the latest release instead</a>"
    )
else:
    announcement = None

language = "en"
exclude_patterns = ["_build", "build", "Thumbs.db", ".DS_Store", "**.ipynb_checkpoints"]
default_role = "any"
pygments_style = "sphinx"
todo_include_todos = False
suppress_warnings = ["sphinx_autodoc_typehints.forward_reference"]

# -- Options for MyST / MyST-NB ----------------------------------------------

nb_execution_mode = "off"  # do not execute notebooks by default

myst_enable_extensions = [
    "dollarmath",
    "colon_fence",
    "amsmath"
]

#   Options for HTML output

html_theme = "sphinx_book_theme"
html_logo = "img/logo.png"

html_theme_options = dict()

if announcement:
    html_theme_options["announcement"] = announcement

#   Misc

intersphinx_mapping = {
    "python": ("https://docs.python.org/3.6", None),
    "numpy": ("https://docs.scipy.org/doc/numpy/", None),
    "matplotlib": ("https://matplotlib.org/", None),
    "sympy": ("https://docs.sympy.org/latest/", None),
    "pystencils": ("https://cs10.gp.rrze.fau.de/pycodegen/pystencils/", None),
}

autodoc_member_order = "bysource"
bibtex_bibfiles = ["sphinx/lbmpy.bib"]
