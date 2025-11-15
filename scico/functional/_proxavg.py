# -*- coding: utf-8 -*-
# Copyright (C) 2023 by SCICO Developers
# All rights reserved. BSD 3-clause License.
# This file is part of the SCICO package. Details of the copyright and
# user license can be found in the 'LICENSE' file distributed with the
# package.

"""Implementation of the proximal average method."""

from typing import List, Optional, Union

from scico.numpy import Array, BlockArray, isinf

from ._functional import Functional


class ProximalAverage(Functional):
    """Weighted average of functionals.

    A functional that is composed of a weighted average of functionals.
    All of the component functionals are required to have proximal
    operators. The proximal operator of the composite functional is
    approximated via the proximal average method :cite:`yu-2013-better`,
    which holds for small scaling parameters. This does not imply that it
    can only be applied to problems requiring a small regularization
    parameter since most proximal algorithms include an additional
    algorithm parameter that also plays a role in the parameter of the
    proximal operator. For example, in :class:`.PGM` and
    :class:`.AcceleratedPGM`, the scaled proximal operator parameter
    is the regularization parameter divided by the `L0` algorithm
    parameter, and for :class:`.ADMM`, the scaled proximal operator
    parameters are the regularization parameters divided by the entries
    in the `rho_list` algorithm parameter.
    """

    def __init__(self, func_list: List[Functional], alpha_list: Optional[
        List[float]]=None, no_inf_eval=True):
        # Check all functionals have proximal operators
        for func in func_list:
            if not hasattr(func, 'prox'):
                raise ValueError("All functionals must have proximal operators")
                
        self.func_list = func_list
        self.no_inf_eval = no_inf_eval
        
        # Set up weights
        if alpha_list is None:
            # Equal weights if none specified
            self.alpha_list = [1.0/len(func_list)] * len(func_list)
        else:
            if len(alpha_list) != len(func_list):
                raise ValueError("alpha_list must have same length as func_list")
            # Normalize weights to sum to 1
            alpha_sum = sum(alpha_list)
            self.alpha_list = [a/alpha_sum for a in alpha_list]

    def __repr__(self):
        return f"ProximalAverage(weights={self.alpha_list}, functionals={self.func_list})"

    def __call__(self, x: Union[Array, BlockArray]) -> float:
        result = 0.0
        for alpha, func in zip(self.alpha_list, self.func_list):
            val = func(x)
            if not (self.no_inf_eval and isinf(val)):
                result += alpha * val
        return result

    def prox(self, v: Union[Array, BlockArray], lam: float=1.0, **kwargs
        ) -> Union[Array, BlockArray]:
        # Initialize result with first prox
        result = self.alpha_list[0] * self.func_list[0].prox(v, lam, **kwargs)
        
        # Add weighted contributions from remaining proximals
        for alpha, func in zip(self.alpha_list[1:], self.func_list[1:]):
            result += alpha * func.prox(v, lam, **kwargs)
            
        return result
