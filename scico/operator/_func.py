# -*- coding: utf-8 -*-
# Copyright (C) 2022-2023 by SCICO Developers
# All rights reserved. BSD 3-clause License.
# This file is part of the SCICO package. Details of the copyright and
# user license can be found in the 'LICENSE' file distributed with the
# package.

"""Operators constructed from functions."""

from typing import Any, Callable, Optional, Union

import scico.numpy as snp
from scico.typing import BlockShape, DType, Shape

from ._operator import Operator

__all__ = [
    "operator_from_function",
    "Abs",
    "Angle",
    "Exp",
]


def operator_from_function(f: Callable, classname: str, f_name: Optional[
    str]=None):
    """Make an :class:`.Operator` from a function.

    Example
    -------
    >>> AbsVal = operator_from_function(snp.abs, 'AbsVal')
    >>> H = AbsVal((2,))
    >>> H(snp.array([1.0, -1.0]))
    Array([1., 1.], dtype=float32)

    Args:
        f: Function from which to create an :class:`.Operator`.
        classname: Name of the resulting class.
        f_name: Name of `f` for use in docstrings. Useful for getting
            the correct version of wrapped functions. Defaults to
            `f"{f.__module__}.{f.__name__}"`.
    """
    if f_name is None:
        f_name = f"{f.__module__}.{f.__name__}"

    class OperatorFromFunction(Operator):
        def __init__(self, input_shape: Union[Shape, BlockShape], dtype: DType = snp.float32):
            super().__init__(input_shape=input_shape, output_shape=input_shape, dtype=dtype)

        def _eval(self, x: Any) -> Any:
            return f(x)

    OperatorFromFunction.__name__ = classname
    OperatorFromFunction.__qualname__ = classname
    OperatorFromFunction.__doc__ = f"""Operator version of {f_name}.

    Args:
        input_shape: Shape of input array.
        dtype: `dtype` for input/output arrays. Default: :attr:`~numpy.float32`.
    """
    return OperatorFromFunction


Abs = operator_from_function(snp.abs, "Abs", "scico.numpy.abs")
Angle = operator_from_function(snp.angle, "Angle", "scico.numpy.angle")
Exp = operator_from_function(snp.exp, "Exp", "scico.numpy.exp")
