# -*- coding: utf-8 -*-
# Copyright (C) 2022-2023 by SCICO Developers
# All rights reserved. BSD 3-clause License.
# This file is part of the SCICO package. Details of the copyright and
# user license can be found in the 'LICENSE' file distributed with the
# package.

"""Function class."""

from typing import Any, Callable, Optional, Sequence, Tuple, Union

import jax

import scico.numpy as snp
from scico.linop import LinearOperator, jacobian
from scico.numpy import Array, BlockArray
from scico.operator import Operator
from scico.typing import BlockShape, DType, Shape


class Function:
    """Function class.

    A :class:`Function` maps multiple :code:`array-like` arguments to
    another :code:`array-like`. It is more general than both
    :class:`.Functional`, which is a mapping to a scalar, and
    :class:`.Operator`, which takes a single argument.
    """

    def __init__(self, input_shapes: Sequence[Union[Shape, BlockShape]],
        output_shape: Optional[Union[Shape, BlockShape]]=None, eval_fn:
        Optional[Callable]=None, input_dtypes: Union[DType, Sequence[DType]
        ]=snp.float32, output_dtype: Optional[DType]=None, jit: bool=False):
        
        self.input_shapes = input_shapes
        self.input_dtypes = input_dtypes
        
        if isinstance(input_dtypes, (list, tuple)):
            if len(input_dtypes) != len(input_shapes):
                raise ValueError("Length of input_dtypes must match input_shapes")
        else:
            self.input_dtypes = [input_dtypes] * len(input_shapes)
            
        if eval_fn is None and not hasattr(self, '_eval'):
            raise ValueError("eval_fn must be provided unless _eval is defined")
            
        self._eval = eval_fn if eval_fn is not None else self._eval
        
        if jit:
            self._eval = jax.jit(self._eval)
            
        # Determine output shape and dtype if not provided
        if output_shape is None or output_dtype is None:
            test_inputs = [snp.zeros(shape, dtype=dtype) 
                          for shape, dtype in zip(input_shapes, self.input_dtypes)]
            test_output = self(*test_inputs)
            
            if output_shape is None:
                self.output_shape = test_output.shape
            else:
                self.output_shape = output_shape
                
            if output_dtype is None:
                self.output_dtype = test_output.dtype
            else:
                self.output_dtype = output_dtype
        else:
            self.output_shape = output_shape
            self.output_dtype = output_dtype

    def __repr__(self):
        return f"Function(input_shapes={self.input_shapes}, output_shape={self.output_shape})"

    def __call__(self, *args: Union[Array, BlockArray]) -> Union[Array, BlockArray]:
        if len(args) != len(self.input_shapes):
            raise ValueError(f"Expected {len(self.input_shapes)} arguments, got {len(args)}")
            
        for arg, shape, dtype in zip(args, self.input_shapes, self.input_dtypes):
            if arg.shape != shape:
                raise ValueError(f"Expected shape {shape}, got {arg.shape}")
            if arg.dtype != dtype:
                raise ValueError(f"Expected dtype {dtype}, got {arg.dtype}")
                
        return self._eval(*args)

    def slice(self, index: int, *fix_args: Union[Array, BlockArray]) -> Operator:
        if len(fix_args) != len(self.input_shapes) - 1:
            raise ValueError("Number of fixed arguments must be one less than total inputs")
            
        def sliced_eval(x):
            args = list(fix_args[:index]) + [x] + list(fix_args[index:])
            return self(*args)
            
        return Operator(
            input_shape=self.input_shapes[index],
            output_shape=self.output_shape,
            eval_fn=sliced_eval,
            input_dtype=self.input_dtypes[index],
            output_dtype=self.output_dtype
        )

    def join(self) -> Operator:
        def joined_eval(x: BlockArray):
            return self(*x)
            
        return Operator(
            input_shape=self.input_shapes,
            output_shape=self.output_shape,
            eval_fn=joined_eval,
            input_dtype=self.input_dtypes,
            output_dtype=self.output_dtype
        )

    def jvp(self, index: int, v: Union[Array, BlockArray], *args: Union[
        Array, BlockArray]) -> Tuple[Union[Array, BlockArray], Union[Array, BlockArray]]:
        
        def f(x):
            new_args = list(args[:index]) + [x] + list(args[index+1:])
            return self(*new_args)
            
        primals_out, tangents_out = jax.jvp(f, (args[index],), (v,))
        return primals_out, tangents_out

    def vjp(self, index: int, *args: Union[Array, BlockArray], conjugate:
        Optional[bool]=True) -> Tuple[Tuple[Any, ...], Callable]:
        
        def f(x):
            new_args = list(args[:index]) + [x] + list(args[index+1:])
            return self(*new_args)
            
        primals_out, vjp_fn = jax.vjp(f, args[index])
        
        if conjugate:
            def conj_vjp(v):
                return snp.conj(vjp_fn(snp.conj(v))[0])
            return primals_out, conj_vjp
        else:
            return primals_out, vjp_fn

    def jacobian(self, index: int, *args: Union[Array, BlockArray],
        include_eval: Optional[bool]=False) -> LinearOperator:
        
        def f(x):
            new_args = list(args[:index]) + [x] + list(args[index+1:])
            return self(*new_args)
            
        if include_eval:
            def jac_fn(v):
                primals_out, tangents_out = jax.jvp(f, (args[index],), (v,))
                return snp.blockarray([primals_out, tangents_out])
                
            output_shape = (self.output_shape, self.output_shape)
        else:
            def jac_fn(v):
                _, tangents_out = jax.jvp(f, (args[index],), (v,))
                return tangents_out
                
            output_shape = self.output_shape
            
        return jacobian(
            input_shape=self.input_shapes[index],
            output_shape=output_shape,
            eval_fn=jac_fn,
            input_dtype=self.input_dtypes[index],
            output_dtype=self.output_dtype
        )
