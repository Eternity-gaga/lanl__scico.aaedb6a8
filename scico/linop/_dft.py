# -*- coding: utf-8 -*-
# Copyright (C) 2021-2023 by SCICO Developers
# All rights reserved. BSD 3-clause License.
# This file is part of the SCICO package. Details of the copyright and
# user license can be found in the 'LICENSE' file distributed with the
# package.

"""Discrete Fourier transform linear operator class."""


# Needed to annotate a class method that returns the encapsulating class;
# see https://www.python.org/dev/peps/pep-0563/
from __future__ import annotations

from typing import Optional, Sequence

import numpy as np

import scico.numpy as snp
from scico.typing import Shape

from ._linop import LinearOperator


class DFT(LinearOperator):
    r"""Multi-dimensional discrete Fourier transform."""

    def _eval(self, x: snp.Array) -> snp.Array:
        return snp.fft.fftn(x, s=self.axes_shape, axes=self.axes, norm=self.norm)

    def inv(self, z: snp.Array) -> snp.Array:
        """Compute the inverse of this LinearOperator.

        Compute the inverse of this LinearOperator applied to `z`.

        Args:
            z: Input array to inverse DFT.
        """
        return snp.fft.ifftn(z, s=self.inv_axes_shape, axes=self.axes, norm=self.norm)
