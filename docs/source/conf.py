# -*- coding: utf-8 -*-

import os
import sys

confpath = os.path.dirname(__file__)
sys.path.append(confpath)
rootpath = os.path.realpath(os.path.join(confpath, "..", ".."))
sys.path.append(rootpath)

from docsutil import insert_inheritance_diagram, package_classes, run_conf_files

# Process settings in files in conf directory
_vardict = run_conf_files(vardict={"confpath": confpath, "rootpath": rootpath})
for _k, _v in _vardict.items():
    globals()[_k] = _v
del _vardict, _k, _v


# If your documentation needs a minimal Sphinx version, state it here.
needs_sphinx = "5.0.0"

# The suffix of source filenames.
source_suffix = ".rst"

# The encoding of source files.
source_encoding = "utf-8"

# The master toctree document.
master_doc = "index"

# Output file base name for HTML help builder.
htmlhelp_basename = "SCICOdoc"

# Add any paths that contain templates here, relative to this directory.
templates_path = ["_templates"]

# List of patterns, relative to source directory, that match files and
# directories to ignore when looking for source files.
exclude_patterns = ["_build", "**tests**", "**README.rst", "include"]

# If true, '()' will be appended to :func: etc. cross-reference text.
add_function_parentheses = False

# The name of the Pygments (syntax highlighting) style to use.
pygments_style = "sphinx"

# Include TODOs
todo_include_todos = True


def class_inherit_diagrams(_):
    # Insert inheritance diagrams for classes that have base classes
    import scico

    custom_parts = {"scico.ray.tune.Tuner": 4}
    clslst = package_classes(scico)
    for cls in clslst:
        insert_inheritance_diagram(cls, parts=custom_parts)


def process_docstring(app, what, name, obj, options, lines):
    """Process docstrings to ensure consistent formatting in documentation.
    
    Args:
        app: Sphinx application object
        what: The type of the object (e.g., 'module', 'class', 'function')
        name: The fully qualified name of the object
        obj: The object being documented
        options: The options given to the directive
        lines: The docstring content as a list of strings
    """
    # Remove leading/trailing empty lines
    while lines and not lines[0].strip():
        lines.pop(0)
    while lines and not lines[-1].strip():
        lines.pop(-1)
    
    # Normalize indentation by finding the minimum indentation (excluding empty lines)
    indent = None
    for line in lines:
        if line.strip():
            line_indent = len(line) - len(line.lstrip())
            if indent is None or line_indent < indent:
                indent = line_indent
    
    # Remove the common indentation if found
    if indent:
        for i in range(len(lines)):
            if lines[i].strip():  # Only process non-empty lines
                lines[i] = lines[i][indent:]
    
    # Ensure section headers in numpy-style docstrings are properly formatted
    for i in range(len(lines)):
        if lines[i].strip().endswith(':') and not lines[i].strip().startswith('..'):
            # Make section headers bold
            lines[i] = f"**{lines[i].strip()}**"


def setup(app):

    app.add_css_file("scico.css")
    app.add_css_file("http://netdna.bootstrapcdn.com/font-awesome/4.7.0/css/font-awesome.min.css")
    app.connect("builder-inited", class_inherit_diagrams)
    app.connect("autodoc-process-docstring", process_docstring)
