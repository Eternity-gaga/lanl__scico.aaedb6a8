# -*- coding: utf-8 -*-
# Copyright (C) 2022-2023 by SCICO Developers
# All rights reserved. BSD 3-clause License.
# This file is part of the SCICO package. Details of the copyright and
# user license can be found in the 'LICENSE' file distributed with the
# package.

"""Functionality to evaluate Flax trained model.

Uses data parallel evaluation.
"""

from typing import Any, Callable, Optional, Tuple

import jax
import jax.numpy as jnp

from flax import jax_utils
from scico.flax import create_input_iter
from scico.numpy import Array

from .checkpoints import checkpoint_restore
from .clu_utils import get_parameter_overview
from .learning_rate import create_cnst_lr_schedule
from .state import create_basic_train_state
from .typed_dict import ConfigDict, DataSetDict, ModelVarDict

ModuleDef = Any


def apply_fn(model: ModuleDef, variables: ModelVarDict, batch: DataSetDict) -> Array:
    """Apply current model.

    Assumes sharded batched data and replicated variables for
    distributed processing.

    This function is intended to be used via
    :meth:`~scico.flax.only_apply`, not directly.

    Args:
        model: Flax model to apply.
        variables: State of model parameters (replicated).
        batch: Sharded and batched training data.

    Returns:
        Output computed by given model.
    """
    output = model.apply(variables, batch["image"], train=False, mutable=False)
    return output


def only_apply(config: ConfigDict, model: ModuleDef, test_ds: DataSetDict,
    apply_fn: Callable=apply_fn, variables: Optional[ModelVarDict]=None
    ) ->Tuple[Array, ModelVarDict]:
    """Execute model application loop.

    Args:
        config: Hyperparameter configuration.
        model: Flax model to apply.
        test_ds: Dictionary of testing data (includes images and
            labels).
        apply_fn: A hook for a function that applies current model.
            Default: :meth:`~scico.flax.train.apply.apply_fn`, i.e. use
            the standard apply function.
        variables: Model parameters to use for evaluation. Default:
            ``None`` (i.e. read from checkpoint).

    Returns:
        Output of model evaluated at the input provided in `test_ds`.

    Raises:
        RuntimeError: If no model variables and no checkpoint are
            specified.
    """
    # Get or restore model variables
    if variables is None:
        if "workdir" not in config:
            raise RuntimeError("No variables provided and no checkpoint specified in config.")
        variables = checkpoint_restore(config["workdir"])["state"]["params"]
    
    # Replicate variables across devices
    variables = jax_utils.replicate(variables)
    
    # Create parallel version of apply function
    p_apply_fn = jax.pmap(
        lambda variables, batch: apply_fn(model, variables, batch),
        axis_name="batch"
    )
    
    # Create test data iterator
    test_iter = create_input_iter(
        test_ds,
        config["batch_size"],
        config["prefetch_size"],
        train=False
    )
    
    # Process all test batches
    outputs = []
    for batch in test_iter:
        batch = jax_utils.replicate(batch)
        output = p_apply_fn(variables, batch)
        outputs.append(jax_utils.unreplicate(output))
    
    # Concatenate all outputs
    output = jnp.concatenate(outputs, axis=0)
    
    return output, jax_utils.unreplicate(variables)
