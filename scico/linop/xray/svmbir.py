# -*- coding: utf-8 -*-
# Copyright (C) 2021-2023 by SCICO Developers
# All rights reserved. BSD 3-clause License.
# This file is part of the SCICO package. Details of the copyright and
# user license can be found in the 'LICENSE' file distributed with the
# package.

"""X-ray transform LinearOperator wrapping the svmbir package.

X-ray transform :class:`.LinearOperator` wrapping the
`svmbir <https://github.com/cabouman/svmbir>`_ package. Since this
package is an interface to compiled C code, JAX features such as
automatic differentiation and support for GPU devices are not available.
"""

from typing import Optional, Tuple, Union

import numpy as np

import jax

import scico.numpy as snp
from scico.loss import Loss, SquaredL2Loss
from scico.typing import Shape

from .._diag import Diagonal, Identity
from .._linop import LinearOperator

try:
    import svmbir
except ImportError:
    raise ImportError("Could not import svmbir; please install it.")


class XRayTransform(LinearOperator):
    """X-ray transform based on svmbir.

    Perform tomographic projection of an image at specified angles, using
    the `svmbir <https://github.com/cabouman/svmbir>`_ package. The
    `is_masked` option selects whether a valid region for projections
    (pixels outside this region are ignored when performing the
    projection) is active. This region of validity is also respected by
    :meth:`.SVMBIRSquaredL2Loss.prox` when :class:`.SVMBIRSquaredL2Loss`
    is initialized with a :class:`XRayTransform` with this option
    enabled.

    A brief description of the supported scanner geometries can be found
    in the `svmbir documentation <https://svmbir.readthedocs.io/en/latest/overview.html>`_.
    Parallel beam geometry and two different fan beam geometries are supported.

    .. list-table::

       * - .. figure:: /figures/geom-parallel.png
              :align: center
              :width: 75%

              Fig 1. Parallel beam geometry.

         - .. figure:: /figures/geom-fan.png
              :align: center
              :width: 75%

              Fig 2. Curved fan beam geometry.
    """

    def __init__(self, input_shape: Shape, angles: snp.Array, num_channels:
        int, center_offset: float=0.0, is_masked: bool=False, geometry: str
        ='parallel', dist_source_detector: Optional[float]=None,
        magnification: Optional[float]=None, delta_channel: Optional[float]
        =None, delta_pixel: Optional[float]=None):
        
        # Handle 2D vs 3D input shape
        if len(input_shape) == 2:
            self.svmbir_input_shape = (1,) + tuple(input_shape)
            num_slices = 1
        elif len(input_shape) == 3:
            self.svmbir_input_shape = tuple(input_shape)
            num_slices = input_shape[0]
        else:
            raise ValueError("input_shape must be length 2 or 3")
            
        # Set up output shape
        if len(input_shape) == 2:
            output_shape = (len(angles), num_channels)
        else:
            output_shape = (len(angles), num_slices, num_channels)
            
        # Calculate roi_radius if masked
        if is_masked:
            num_rows, num_cols = input_shape[-2], input_shape[-1]
            self.roi_radius = min(num_rows, num_cols) / 2.0
        else:
            self.roi_radius = None
            
        # Store parameters
        self.angles = angles
        self.num_channels = num_channels
        self.center_offset = center_offset
        self.is_masked = is_masked
        self.geometry = geometry
        self.dist_source_detector = dist_source_detector
        self.magnification = magnification
        self.delta_channel = delta_channel
        self.delta_pixel = delta_pixel
        
        # Initialize LinearOperator
        super().__init__(
            input_shape=input_shape,
            output_shape=output_shape,
            input_dtype=np.float32,
            output_dtype=np.float32,
            adj_fn=self._bproj_hcb,
            jit=False  # svmbir doesn't support JAX jit
        )

    @staticmethod
    def _proj(x: snp.Array, angles: snp.Array, num_channels: int,
        center_offset: float=0.0, roi_radius: Optional[float]=None,
        geometry: str='parallel', dist_source_detector: Optional[float]=
        None, magnification: Optional[float]=None, delta_channel: Optional[
        float]=None, delta_pixel: Optional[float]=None) ->snp.Array:
        
        # Convert to numpy array for svmbir
        x_np = np.array(x)
        
        # Call svmbir.project
        result = svmbir.project(
            image=x_np,
            angles=np.array(angles),
            num_channels=num_channels,
            center_offset=center_offset,
            roi_radius=roi_radius,
            geometry=geometry,
            dist_source_detector=dist_source_detector,
            magnification=magnification,
            delta_channel=delta_channel,
            delta_pixel=delta_pixel
        )
        
        return snp.array(result)

    def _proj_hcb(self, x):
        return self._proj(
            x,
            self.angles,
            self.num_channels,
            self.center_offset,
            self.roi_radius,
            self.geometry,
            self.dist_source_detector,
            self.magnification,
            self.delta_channel,
            self.delta_pixel
        )

    @staticmethod
    def _bproj(y: snp.Array, angles: snp.Array, num_rows: int, num_cols:
        int, center_offset: Optional[float]=0.0, roi_radius: Optional[float
        ]=None, geometry: str='parallel', dist_source_detector: Optional[
        float]=None, magnification: Optional[float]=None, delta_channel:
        Optional[float]=None, delta_pixel: Optional[float]=None) ->snp.Array:
        
        # Convert to numpy array for svmbir
        y_np = np.array(y)
        
        # Call svmbir.backproject
        result = svmbir.backproject(
            sino=y_np,
            angles=np.array(angles),
            num_rows=num_rows,
            num_cols=num_cols,
            center_offset=center_offset,
            roi_radius=roi_radius,
            geometry=geometry,
            dist_source_detector=dist_source_detector,
            magnification=magnification,
            delta_channel=delta_channel,
            delta_pixel=delta_pixel
        )
        
        return snp.array(result)

    def _bproj_hcb(self, y):
        if len(self.input_shape) == 2:
            num_rows, num_cols = self.input_shape
        else:
            _, num_rows, num_cols = self.input_shape
            
        return self._bproj(
            y,
            self.angles,
            num_rows,
            num_cols,
            self.center_offset,
            self.roi_radius,
            self.geometry,
            self.dist_source_detector,
            self.magnification,
            self.delta_channel,
            self.delta_pixel
        )


class SVMBIRExtendedLoss(Loss):
    r"""Extended squared :math:`\ell_2` loss with svmbir tomographic projector.

    Generalization of the weighted squared :math:`\ell_2` loss for a CT
    reconstruction problem,

    .. math::
        \alpha \norm{\mb{y} - A(\mb{x})}_W^2 =
        \alpha \left(\mb{y} - A(\mb{x})\right)^T W \left(\mb{y} -
        A(\mb{x})\right) \;,

    where :math:`A` is a :class:`.XRayTransform`,
    :math:`\alpha` is the scaling parameter and :math:`W` is an instance
    of :class:`scico.linop.Diagonal`. If :math:`W` is ``None``, it is set
    to :class:`scico.linop.Identity`.

    The extended loss differs from a typical weighted squared
    :math:`\ell_2` loss as follows. When `positivity=True`, the prox
    projects onto the non-negative orthant and the loss is infinite if
    any element of the input is negative. When the `is_masked` option
    of the associated :class:`.XRayTransform` is ``True``, the
    reconstruction is computed over a masked region of the image as
    described in class :class:`.XRayTransform`.
    """

    A: XRayTransform
    W: Union[Identity, Diagonal]

    def __init__(
        self,
        *args,
        scale: float = 0.5,
        prox_kwargs: Optional[dict] = None,
        positivity: bool = False,
        W: Optional[Diagonal] = None,
        **kwargs,
    ):
        r"""Initialize a :class:`SVMBIRExtendedLoss` object.

        Args:
            y: Sinogram measurement.
            A: Forward operator.
            scale: Scaling parameter.
            prox_kwargs: Dictionary of arguments passed to the
               :meth:`svmbir.recon` prox routine. Defaults to
               {"maxiter": 1000, "ctol": 0.001}.
            positivity: Enforce positivity in the prox operation. The
               loss is infinite if any element of the input is negative.
            W: Weighting diagonal operator. Must be non-negative.
               If ``None``, defaults to :class:`.Identity`.
        """
        super().__init__(*args, scale=scale, **kwargs)  # type: ignore

        if not isinstance(self.A, XRayTransform):
            raise ValueError("LinearOperator A must be a radon_svmbir.XRayTransform.")

        self.has_prox = True

        if prox_kwargs is None:
            prox_kwargs = {}

        default_prox_args = {"maxiter": 1000, "ctol": 0.001}
        default_prox_args.update(prox_kwargs)

        svmbir_prox_args = {}
        if "maxiter" in default_prox_args:
            svmbir_prox_args["max_iterations"] = default_prox_args["maxiter"]
        if "ctol" in default_prox_args:
            svmbir_prox_args["stop_threshold"] = default_prox_args["ctol"]
        self.svmbir_prox_args = svmbir_prox_args

        self.positivity = positivity

        if W is None:
            self.W = Identity(self.y.shape)
        elif isinstance(W, Diagonal):
            if snp.all(W.diagonal >= 0):
                self.W = W
            else:
                raise ValueError(f"The weights, W, must be non-negative.")
        else:
            raise TypeError(f"Parameter W must be None or a linop.Diagonal, got {type(W)}.")

    def __call__(self, x: snp.Array) -> float:
        if self.positivity and snp.sum(x < 0) > 0:
            return snp.inf
        else:
            return self.scale * (self.W.diagonal * snp.abs(self.y - self.A(x)) ** 2).sum()

    def prox(self, v: snp.Array, lam: float = 1, **kwargs) -> snp.Array:
        v = v.reshape(self.A.svmbir_input_shape)
        y = self.y.reshape(self.A.svmbir_output_shape)
        weights = self.W.diagonal.reshape(self.A.svmbir_output_shape)
        sigma_p = snp.sqrt(lam)
        if "v0" in kwargs and kwargs["v0"] is not None:
            v0: Union[float, np.ndarray] = np.reshape(
                np.array(kwargs["v0"]), self.A.svmbir_input_shape
            )
        else:
            v0 = 0.0

        # change: stop, mask-rad, init
        result = svmbir.recon(
            np.array(y),
            np.array(self.A.angles),
            weights=np.array(weights),
            prox_image=np.array(v),
            num_rows=self.A.svmbir_input_shape[1],
            num_cols=self.A.svmbir_input_shape[2],
            center_offset=self.A.center_offset,
            roi_radius=self.A.roi_radius,
            geometry=self.A.geometry,
            dist_source_detector=self.A.dist_source_detector,
            magnification=self.A.magnification,
            delta_channel=self.A.delta_channel,
            delta_pixel=self.A.delta_pixel,
            sigma_p=float(sigma_p),
            sigma_y=1.0,
            positivity=self.positivity,
            verbose=0,
            init_image=v0,
            **self.svmbir_prox_args,
        )
        if np.sum(np.isnan(result)):
            raise ValueError("Result contains NaNs.")

        return snp.array(result.reshape(self.A.input_shape))


class SVMBIRSquaredL2Loss(SVMBIRExtendedLoss, SquaredL2Loss):
    r"""Weighted squared :math:`\ell_2` loss with svmbir tomographic projector.

    Weighted squared :math:`\ell_2` loss of a CT reconstruction problem,

    .. math::
        \alpha \norm{\mb{y} - A(\mb{x})}_W^2 =
        \alpha \left(\mb{y} - A(\mb{x})\right)^T W \left(\mb{y} -
        A(\mb{x})\right) \;,

    where :math:`A` is a :class:`.XRayTransform`, :math:`\alpha`
    is the scaling parameter and :math:`W` is an instance
    of :class:`scico.linop.Diagonal`. If :math:`W` is ``None``, it is set
    to :class:`scico.linop.Identity`.
    """

    def __init__(
        self,
        *args,
        prox_kwargs: Optional[dict] = None,
        **kwargs,
    ):
        r"""Initialize a :class:`SVMBIRSquaredL2Loss` object.

        Args:
            y: Sinogram measurement.
            A: Forward operator.
            scale: Scaling parameter.
            W: Weighting diagonal operator. Must be non-negative.
               If ``None``, defaults to :class:`.Identity`.
            prox_kwargs: Dictionary of arguments passed to the
               :meth:`svmbir.recon` prox routine. Defaults to
               {"maxiter": 1000, "ctol": 0.001}.
        """
        super().__init__(*args, **kwargs, prox_kwargs=prox_kwargs, positivity=False)

        if self.A.is_masked:
            raise ValueError(
                "Parameter is_masked must be False for the XRayTransform in SVMBIRSquaredL2Loss."
            )
