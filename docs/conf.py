# Configuration file for the Sphinx documentation builder.
#
# For the full list of built-in configuration values, see the documentation:
# https://www.sphinx-doc.org/en/master/usage/configuration.html

import os
import re
import runpy
import sys
from pathlib import Path

import sphinx_rtd_theme  # Import the theme

# -- Project information -----------------------------------------------------
# https://www.sphinx-doc.org/en/master/usage/configuration.html#project-information

project = 'COPS'
copyright = '2026, Yongjie Huang'
author = 'Yongjie Huang'
release = runpy.run_path(
    Path(__file__).resolve().parents[1] / 'cops' / '__version__.py'
)['__version__']
version = release

# -- Overview page from README.md ---------------------------------------------
# Build docs/readme.md from the repository README on every build (the file is
# generated and git-ignored; edit README.md instead). Relative links that do
# not resolve inside the docs are pointed to the files on GitHub.

_DOCS = Path(__file__).resolve().parent
_ROOT = _DOCS.parent
_GITHUB = 'https://github.com/CLOUD2SKit/COPS'


def _readme_link(match):
    text, target = match.group(1), match.group(2)
    if re.match(r'[a-z]+:|#', target):  # URLs, mailto: and in-page anchors
        return match.group(0)
    path = target.split('#')[0]
    if (_DOCS / path).exists():  # also a docs page, e.g. the notebooks
        # Link by page name: the docs/notebooks files are symlinks.
        return f'{{doc}}`{text[1:-1]} <{Path(path).with_suffix("").as_posix()}>`'
    if text.startswith('!'):  # images: path relative to docs/
        return f'{text}(../{target})'
    kind = 'tree' if (_ROOT / path).is_dir() else 'blob'
    return f'{text}({_GITHUB}/{kind}/main/{target})'


(_DOCS / 'readme.md').write_text(
    # "Edit on GitHub" should open README.md, not this generated file.
    f'---\ngithub_url: {_GITHUB}/blob/main/README.md\n---\n\n'
    + re.sub(r'(!?\[[^\]]*\])\(([^)\s]+)\)', _readme_link,
           (_ROOT / 'README.md').read_text(encoding='utf-8')),
    encoding='utf-8',
)

# -- General configuration ---------------------------------------------------
# https://www.sphinx-doc.org/en/master/usage/configuration.html#general-configuration

extensions = [
    'sphinx.ext.autodoc',  # Automatically document your Python code
    'sphinx.ext.napoleon',  # Support for NumPy and Google style docstrings
    'sphinx.ext.viewcode',  # Add links to source code in documentation
	'sphinx_rtd_theme',
    'sphinx.ext.mathjax',      # Render math formulas
    'sphinx.ext.intersphinx',  # Link to external docs (numpy, flopy, etc.)    
    # Consider adding other useful extensions such as sphinx.ext.intersphinx
    'myst_nb',
]

templates_path = ['_templates']
# Manuscript drafts, provenance logs and reviews are maintained separately
# from the published software documentation.
exclude_patterns = ['_build', 'Thumbs.db', '.DS_Store', 'paper/**']

# Resolve Markdown heading links across documentation pages.
myst_heading_anchors = 3

# Mermaid fences currently display diagram source. Use plain-text highlighting
# because Pygments does not provide a Mermaid lexer.
def setup(app):
    from pygments.lexers.special import TextLexer
    app.add_lexer("mermaid", TextLexer)


nb_execution_mode = "off"

myst_enable_extensions = [
    "dollarmath",
    "amsmath",
]

# If your project is a package, make sure Sphinx can find it
sys.path.insert(0, os.path.abspath('../cops/'))

# -- Options for HTML output -------------------------------------------------
# https://www.sphinx-doc.org/en/master/usage/configuration.html#options-for-html-output

html_theme = 'sphinx_rtd_theme'
# html_theme_path = [sphinx_rtd_theme.get_html_theme_path()]
html_static_path = ['_static']

# Show an "Edit on GitHub" link on each page.
html_context = {
    'display_github': True,
    'github_user': 'CLOUD2SKit',
    'github_repo': 'COPS',
    'github_version': 'main',
    'conf_py_path': '/docs/',
}

# Additional HTML theme options can be defined here
# For example, you can change the theme's color scheme or add a logo
# html_theme_options = {
#     'logo_only': False,
#     'display_version': True,
#     'prev_next_buttons_location': 'bottom',
# }

# -- Extension configuration -------------------------------------------------
# This section is for configuring any extensions you've added
# For example, if you're using intersphinx, you would configure it here

intersphinx_mapping = {
    'python': ('https://docs.python.org/3/', None),
    'numpy': ('https://numpy.org/doc/stable/', None),
    'xarray': ('https://docs.xarray.dev/en/stable/', None),
    'matplotlib': ('https://matplotlib.org/stable/', None),
    'scipy': ('https://docs.scipy.org/doc/scipy/', None),
    'pandas': ('https://pandas.pydata.org/pandas-docs/stable/', None),
}

# -- Options for LaTeX output ------------------------------------------------
# If you plan to build your documentation to LaTeX/PDF, configure this section
# latex_elements = {
#     'papersize': 'letterpaper',
#     'pointsize': '10pt',
# }

# Ensure the document is structured properly for LaTeX output
# master_doc = 'index'  # Ensure 'index.rst' is the master document
