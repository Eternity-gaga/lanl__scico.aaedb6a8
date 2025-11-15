# -*- coding: utf-8 -*-
# Copyright (C) 2022-2024 by SCICO Developers
# All rights reserved. BSD 3-clause License.
# This file is part of the SPORCO package. Details of the copyright
# and user license can be found in the 'LICENSE.txt' file distributed
# with the package.


"""Utilities for wrapping jnp functions to handle BlockArray inputs."""

import sys
import warnings
from functools import wraps
from inspect import signature
from types import ModuleType
from typing import Callable, Iterable, Optional

import jax.numpy as jnp

import scico.numpy as snp

from ._blockarray import BlockArray


def add_attributes(
    to_dict: dict,
    from_dict: dict,
    modules_to_recurse: Optional[Iterable[str]] = None,
):
    """Add attributes in `from_dict` to `to_dict`.

    Underscore attributes are ignored. Modules are ignored, except those
    listed in `modules_to_recurse`, which are added recursively. All
    others are added.
    """

    if modules_to_recurse is None:
        modules_to_recurse = ()

    for name, obj in from_dict.items():
        if name[0] == "_":
            continue
        if isinstance(obj, ModuleType):
            if name in modules_to_recurse:
                qualname = to_dict["__name__"] + "." + name
                to_dict[name] = ModuleType(name, doc=obj.__doc__)
                to_dict[name].__package__ = to_dict["__name__"]
                # enable `import scico.numpy.linalg` and `from scico.numpy.linalg import norm`
                sys.modules[qualname] = to_dict[name]
                sys.modules[qualname].__name__ = qualname
                add_attributes(to_dict[name].__dict__, obj.__dict__)
        else:
            to_dict[name] = obj


def wrap_recursively(
    target_dict: dict,
    names: Iterable[str],
    wrap: Callable,
):
    """Call wrap functions in `target_dict`, correctly handling names like `"linalg.norm"`."""

    for name in names:
        if "." in name:
            module, rest = name.split(".", maxsplit=1)
            wrap_recursively(target_dict[module].__dict__, [rest], wrap)
        else:
            if name in target_dict:
                target_dict[name] = wrap(target_dict[name])
            else:
                warnings.warn(f"In call to wrap_recursively, name {name} is not in target_dict")


def map_func_over_tuple_of_tuples(func: Callable, map_arg_name: Optional[str] = "shape"):
    """Wrap a function so that it automatically maps over a tuple of tuples
    argument, returning a BlockArray.
    """

    @wraps(func)
    def mapped(*args, **kwargs):
        bound_args = signature(func).bind(*args, **kwargs)

        if map_arg_name not in bound_args.arguments:  # no shape arg
            return func(*args, **kwargs)  # no mapping

        map_arg_val = bound_args.arguments.pop(map_arg_name)

        if not snp.util.is_nested(map_arg_val):  # not nested tuple
            return func(*args, **kwargs)  # no mapping

        # map
        return BlockArray(
            func(*bound_args.args, **bound_args.kwargs, **{map_arg_name: x}) for x in map_arg_val
        )

    return mapped


def _num_blocks_in_args(*args, **kwargs):
    """Count the number of BlockArray arguments."""
    first_ba_arg = next((arg for arg in args if isinstance(arg, BlockArray)), None)
    if first_ba_arg is None:
        first_ba_kwarg = next((v for k, v in kwargs.items() if isinstance(v, BlockArray)), None)
        if first_ba_kwarg is None:
            num_blocks = 0
        else:
            num_blocks = len(first_ba_kwarg)
    else:
        num_blocks = len(first_ba_arg)
    return num_blocks


def _block_args_kwargs(num_blocks, *args, **kwargs):
    """Construct nested args/kwargs for each BlockArray block."""
    new_args = []
    new_kwargs = []
    for i in range(num_blocks):
        new_args.append([arg[i] if isinstance(arg, BlockArray) else arg for arg in args])
        new_kwargs.append(
            {k: (v[i] if isinstance(v, BlockArray) else v) for k, v in kwargs.items()}
        )
    return new_args, new_kwargs


def map_func_over_blocks(func):
    """Wrap a function so that it maps over all of its BlockArray
    arguments.
    """

    @wraps(func)
    def mapped(*args, **kwargs):
        num_blocks = _num_blocks_in_args(*args, **kwargs)
        if num_blocks == 0:
            return func(*args, **kwargs)  # no BlockArray arguments, so no mapping
        new_args, new_kwargs = _block_args_kwargs(num_blocks, *args, **kwargs)
        # run the function num_blocks times, return results in a BlockArray
        return BlockArray(func(*new_args[i], **new_kwargs[i]) for i in range(num_blocks))

    return mapped


def map_void_func_over_blocks(func):
    """Wrap a function without a return value so that it maps over all
    of its BlockArray arguments.
    """

    @wraps(func)
    def mapped(*args, **kwargs):
        num_blocks = _num_blocks_in_args(*args, **kwargs)
        if num_blocks == 0:
            func(*args, **kwargs)  # no BlockArray arguments, so no mapping
        else:
            new_args, new_kwargs = _block_args_kwargs(num_blocks, *args, **kwargs)
            # run the function num_blocks times
            [func(*new_args[i], **new_kwargs[i]) for i in range(num_blocks)]

    return mapped


def add_full_reduction(func: Callable, axis_arg_name: Optional[str] = "axis"):
    """Wrap a function so that it can fully reduce a BlockArray.

    Wrap a function so that it can fully reduce a :class:`.BlockArray`. If
    nothing is passed for the axis argument and the function is called
    on a :class:`.BlockArray`, it is fully ravelled before the function is
    called.

    Should be outside :func:`map_func_over_blocks`.
    """
    sig = signature(func)
    if axis_arg_name not in sig.parameters:
        raise ValueError(
            f"Cannot wrap {func} as a reduction because it has no {axis_arg_name} argument."
        )

    @wraps(func)
    def wrapped(*args, **kwargs):
        """TODO: Implement this function"""
        bound_args = signature(func).bind(*args, **kwargs)
        bound_args.apply_defaults()
    
        num_blocks = _num_blocks_in_args(*args, **kwargs)
        axis_specified = bound_args.arguments.get(axis_arg_name) is not None
    
        if num_blocks > 0 and not axis_specified:
            # Need to fully reduce BlockArray arguments
            new_args = []
            for arg in bound_args.args:
                if isinstance(arg, BlockArray):
                    new_args.append(arg.ravel())
                else:
                    new_args.append(arg)
                
            new_kwargs = {}
            for k, v in bound_args.kwargs.items():
                if isinstance(v, BlockArray):
                    new_kwargs[k] = v.ravel()
                else:
                    new_kwargs[k] = v
                
            # Add axis=None to ensure full reduction
            new_kwargs[axis_arg_name] = None
            return func(*new_args, **new_kwargs)
        else:
            # Either no BlockArrays or axis was specified - call original function
            return func(*args, **kwargs)

    return wrapped
