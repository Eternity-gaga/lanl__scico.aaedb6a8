# -*- coding: utf-8 -*-
# Copyright (C) 2021-2024 by SCICO Developers
# All rights reserved. BSD 3-clause License.
# This file is part of the SCICO package. Details of the copyright and
# user license can be found in the 'LICENSE' file distributed with the
# package.

"""Linearized ADMM solver."""

# Needed to annotate a class method that returns the encapsulating class;
# see https://www.python.org/dev/peps/pep-0563/
from __future__ import annotations

from typing import Optional, Tuple, Union

import scico.numpy as snp
from scico.functional import Functional
from scico.linop import LinearOperator
from scico.numpy import Array, BlockArray
from scico.numpy.linalg import norm

from ._common import Optimizer


class LinearizedADMM(Optimizer):
    """Linearized alternating direction method of multipliers algorithm."""

    def __init__(self, f: Functional, g: Functional, C: LinearOperator, mu: float, nu: float, 
                 x0: Optional[Union[Array, BlockArray]] = None, **kwargs):
        if x0 is None:
            x0 = snp.zeros(C.input_shape, dtype=C.input_dtype)
            
        super().__init__(**kwargs)
        
        self.f = f
        self.g = g
        self.C = C
        self.mu = mu
        self.nu = nu
        
        self.x = x0
        self.z, self.z_old = self.z_init(x0)
        self.u = self.u_init(x0)

    def _working_vars_finite(self) -> bool:
        return (snp.all(snp.isfinite(self.x)) and 
                snp.all(snp.isfinite(self.z)) and 
                snp.all(snp.isfinite(self.u)))

    def _objective_evaluatable(self):
        return True

    def _itstat_extra_fields(self):
        return (
            ("Primal Rsdl", "primal_rsdl", "10.3e"),
            ("Dual Rsdl", "dual_rsdl", "10.3e"),
            ("X L2", "x_l2", "10.3e"),
            ("Z L2", "z_l2", "10.3e"),
            ("U L2", "u_l2", "10.3e"),
        )

    def minimizer(self):
        return self.x

    def objective(self, x: Optional[Union[Array, BlockArray]] = None, 
                  z: Optional[Union[Array, BlockArray]] = None) -> float:
        if x is None:
            x = self.x
        if z is None:
            z = self.z
        return self.f(x) + self.g(z)

    def norm_primal_residual(self, x: Optional[Union[Array, BlockArray]] = None) -> float:
        if x is None:
            x = self.x
        return norm(self.C(x) - self.z)

    def norm_dual_residual(self) -> float:
        return norm(self.z - self.z_old)

    def z_init(self, x0: Union[Array, BlockArray]) -> Tuple[Union[Array, BlockArray], 
                                                          Union[Array, BlockArray]]:
        z = self.C(x0)
        return z, z.copy()

    def u_init(self, x0: Union[Array, BlockArray]) -> Union[Array, BlockArray]:
        return snp.zeros(self.C.output_shape, dtype=self.C.output_dtype)

    def step(self):
        # Update x
        Cx = self.C(self.x)
        grad = (self.mu / self.nu) * self.C.conj().T(Cx - self.z + self.u)
        self.x = self.f.prox(self.x - grad, self.mu)
        
        # Update z
        self.z_old = self.z.copy()
        Cz = self.C(self.x)
        self.z = self.g.prox(Cz + self.u, self.nu)
        
        # Update u
        self.u = self.u + Cz - self.z
