"""Sphinx configuration for SCRetrieval documentation."""
from datetime import datetime

project = "SCRetrieval"
author = "SCRetrieval Authors"
copyright = f"{datetime.now().year}, {author}"
release = "1.0.0"

extensions = [
    "myst_parser",
    "sphinx_copybutton",
    "sphinx_design",
    "sphinxcontrib.mermaid",
]

myst_enable_extensions = [
    "colon_fence",
    "deflist",
    "dollarmath",
    "amsmath",
    "tasklist",
    "fieldlist",
]
myst_heading_anchors = 3

source_suffix = {
    ".md": "markdown",
    ".rst": "restructuredtext",
}
master_doc = "index"
exclude_patterns = ["_build", "Thumbs.db", ".DS_Store"]

html_theme = "furo"
html_title = "SCRetrieval Documentation"
html_logo = "_static/scretrieval.png"
html_static_path = ["_static"]
html_css_files = ["custom.css"]

html_theme_options = {
    "source_repository": "https://github.com/fym0503/SCRetrieval/",
    "source_branch": "main",
    "source_directory": "docs/",
    "navigation_with_keys": True,
    "sidebar_hide_name": False,
    "light_css_variables": {
        "color-brand-primary": "#1F5A8A",
        "color-brand-content": "#1F5A8A",
        "color-admonition-title--tip": "#2E7D6F",
        "color-admonition-title-background--tip": "rgba(46, 125, 111, 0.12)",
        "font-stack": "Inter, -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif",
        "font-stack--monospace": "'JetBrains Mono', ui-monospace, SFMono-Regular, Menlo, monospace",
    },
    "dark_css_variables": {
        "color-brand-primary": "#6BB0E6",
        "color-brand-content": "#6BB0E6",
    },
}

copybutton_prompt_text = r">>> |\.\.\. |\$ "
copybutton_prompt_is_regexp = True
