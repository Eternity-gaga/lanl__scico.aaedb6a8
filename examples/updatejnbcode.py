#!/usr/bin/env python

# Update code cells in notebooks from corresponding scripts without
# the need to re-execute the notebook. NB: use with caution!
# Run as
#     python updatejnbcode.py <script-name.py>

import os
import sys

from jnb import py_file_to_string, read_notebook
from py2jn.tools import py_string_to_notebook, write_notebook


def replace_code_cells(src, dst):
    """Overwrite code cells in notebook object `dst` with corresponding
    cells in notebook object `src`.
    """
    src_cells = src['cells']
    dst_cells = dst['cells']
    
    for src_cell, dst_cell in zip(src_cells, dst_cells):
        if src_cell['cell_type'] == 'code' and dst_cell['cell_type'] == 'code':
            dst_cell['source'] = src_cell['source']


src = sys.argv[1]
dst = os.path.join("notebooks", os.path.splitext(os.path.basename(src))[0] + ".ipynb")
print(f"Updating code cells in {dst} from {src}")
if os.path.exists(dst):
    srcnb = py_string_to_notebook(py_file_to_string(src), nbver=4)
    dstnb = read_notebook(dst)
    replace_code_cells(srcnb, dstnb)
    write_notebook(dstnb, dst)
