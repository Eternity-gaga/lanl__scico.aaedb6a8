# -*- coding: utf-8 -*-
# Copyright (C) 2022-2024 by SCICO Developers
# All rights reserved. BSD 3-clause License.
# This file is part of the SCICO package. Details of the copyright and
# user license can be found in the 'LICENSE' file distributed with the
# package.

"""Class providing integrated access to functionality for training Flax
   models.

Assumes sharded batched data and uses data parallel training.
"""
import warnings

warnings.simplefilter(action="ignore", category=FutureWarning)

import functools
import time
from typing import Any, Callable, Dict, List, Optional, Tuple, Union

import jax
from jax import lax

from flax import jax_utils
from flax.training import common_utils
from scico.diagnostics import IterationStats
from scico.numpy import Array

from .checkpoints import checkpoint_restore, checkpoint_save
from .clu_utils import get_parameter_overview
from .diagnostics import ArgumentStruct, compute_metrics, stats_obj
from .input_pipeline import create_input_iter
from .learning_rate import create_cnst_lr_schedule
from .losses import mse_loss
from .state import TrainState, create_basic_train_state
from .steps import eval_step, train_step, train_step_post
from .typed_dict import ConfigDict, DataSetDict, MetricsDict, ModelVarDict

ModuleDef = Any
KeyArray = Union[Array, jax.Array]
PyTree = Any
DType = Any


# sync across replicas
def sync_batch_stats(state: TrainState) -> TrainState:
    """Sync the batch statistics across replicas."""
    # Each device has its own version of the running average batch
    # statistics and those are synced before evaluation
    return state.replace(batch_stats=cross_replica_mean(state.batch_stats))


# pmean only works inside pmap because it needs an axis name.
#: This function will average the inputs across all devices.
cross_replica_mean = jax.pmap(lambda x: lax.pmean(x, "x"), "x")


class BasicFlaxTrainer:
    """Class encapsulating Flax training configuration and execution."""

    def __init__(self, config: ConfigDict, model: ModuleDef, train_ds:
        DataSetDict, test_ds: DataSetDict, variables0: Optional[
        ModelVarDict]=None):
        """Initializer for :class:`BasicFlaxTrainer`."""
        # Store configuration and model
        self.config = config
        self.model = model
        
        # Initialize training parameters
        len_train = train_ds['image'].shape[0]
        len_test = test_ds['image'].shape[0]
        self.set_training_parameters(config, len_train, len_test)
        
        # Configure training steps and reporting
        self.configure_steps(config, len_train, len_test)
        self.configure_reporting(config)
        self.configure_training_functions(config)
        
        # Initialize PRNG key
        self.key = jax.random.PRNGKey(config.get('seed', 0))
        
        # Construct data iterators
        self.construct_data_iterators(train_ds, test_ds, self.key, 
                                    config.get('mdtype', jax.numpy.float32))
        
        # Define parallel training functions
        self.define_parallel_training_functions()
        
        # Initialize training state
        self.initialize_training_state(config, self.key, model, variables0)

    def set_training_parameters(self, config: ConfigDict, len_train: int,
        len_test: int):
        """Extract configuration parameters and construct training functions."""
        # Training parameters
        self.batch_size = config.get('batch_size', 32)
        self.num_epochs = config.get('num_epochs', 10)
        self.eval_every = config.get('eval_every', 100)
        self.save_every = config.get('save_every', 1000)
        
        # Calculate steps per epoch
        self.steps_per_epoch = len_train // self.batch_size
        self.num_steps = self.steps_per_epoch * self.num_epochs
        
        # Calculate eval steps
        self.eval_steps = len_test // self.batch_size

    def configure_steps(self, config: ConfigDict, len_train: int, len_test: int
        ):
        """Configure training, evaluation and monitoring steps."""
        # Training steps configuration
        self.steps_per_epoch = len_train // self.batch_size
        self.num_steps = self.steps_per_epoch * self.num_epochs
        self.eval_steps = len_test // self.batch_size

    def configure_reporting(self, config: ConfigDict):
        """Configure logging and checkpointing."""
        self.logflag = config.get('log', False)
        self.workdir = config.get('workdir', '.')
        self.checkpointing = config.get('checkpointing', False)
        self.return_state = config.get('return_state', False)
        
        # Initialize iteration stats if logging
        if self.logflag:
            self.stats = stats_obj()
        else:
            self.stats = None

    def configure_training_functions(self, config: ConfigDict):
        """Construct training functions."""
        # Learning rate schedule
        self.lr_schedule = config.get('lr_schedule', create_cnst_lr_schedule)
        
        # Loss function
        self.criterion = config.get('criterion', mse_loss)
        
        # Training state creation
        self.create_train_state = config.get('create_train_state', 
                                           create_basic_train_state)
        
        # Step functions
        self.train_step_fn = config.get('train_step_fn', train_step)
        self.eval_step_fn = config.get('eval_step_fn', eval_step)
        
        # Metrics function
        self.metrics_fn = config.get('metrics_fn', compute_metrics)
        
        # Postprocessing functions
        self.post_lst = config.get('post_lst', [])

    def construct_data_iterators(self, train_ds: DataSetDict, test_ds:
        DataSetDict, key: KeyArray, mdtype: DType):
        """Construct iterators for training and testing (evaluation) sets."""
        # Create training iterator
        self.train_iter = create_input_iter(train_ds, self.batch_size, 
                                          key, mdtype, train=True)
        
        # Create evaluation iterator
        self.eval_iter = create_input_iter(test_ds, self.batch_size, 
                                         key, mdtype, train=False)

    def define_parallel_training_functions(self):
        """Construct parallel versions of training functions."""
        # Parallel training step
        self.p_train_step = jax.pmap(
            functools.partial(
                self.train_step_fn,
                criterion=self.criterion,
                post_lst=self.post_lst
            ),
            axis_name='batch'
        )
        
        # Parallel evaluation step
        self.p_eval_step = jax.pmap(
            functools.partial(
                self.eval_step_fn,
                criterion=self.criterion
            ),
            axis_name='batch'
        )

    def initialize_training_state(self, config: ConfigDict, key: KeyArray,
        model: ModuleDef, variables0: Optional[ModelVarDict]=None):
        """Construct and initialize Flax train state."""
        # Create learning rate schedule
        learning_rate = self.lr_schedule(config)
        
        # Initialize model parameters if not provided
        if variables0 is None:
            input_shape = (1,) + self.train_iter.peek()[0].shape[1:]
            variables = model.init(key, jax.numpy.ones(input_shape))
        else:
            variables = variables0
        
        # Create training state
        self.state = self.create_train_state(
            key, config, model, variables, learning_rate
        )
        
        # Replicate state across devices
        self.state = jax_utils.replicate(self.state)

    def train(self) ->Tuple[Dict[str, Any], Optional[IterationStats]]:
        """Execute training loop."""
        t0 = time.time()
        train_metrics = []
        
        for step in range(self.num_steps):
            # Get batch
            batch = next(self.train_iter)
            
            # Training step
            self.state, metrics = self.p_train_step(self.state, batch)
            train_metrics.append(metrics)
            
            # Update metrics and checkpoint if needed
            if (step + 1) % self.eval_every == 0:
                self.update_metrics(self.state, step, train_metrics, t0)
                train_metrics = []
                
            if self.checkpointing and (step + 1) % self.save_every == 0:
                self.checkpoint(self.state)
        
        # Final checkpoint if needed
        if self.checkpointing:
            self.checkpoint(self.state)
        
        # Return either state or variables based on configuration
        if self.return_state:
            return jax_utils.unreplicate(self.state), self.stats
        else:
            return jax_utils.unreplicate(self.state).variables, self.stats

    def update_metrics(self, state: TrainState, step: int, train_metrics:
        List[MetricsDict], t0):
        """Compute metrics for current model state."""
        if not self.logflag:
            return
            
        # Sync batch statistics
        state = sync_batch_stats(state)
        
        # Compute and gather training metrics
        train_metrics = common_utils.get_metrics(train_metrics)
        train_metrics = jax.tree_map(lambda x: x.mean(), train_metrics)
        
        # Compute evaluation metrics
        eval_metrics = []
        for _ in range(self.eval_steps):
            eval_batch = next(self.eval_iter)
            metrics = self.p_eval_step(state, eval_batch)
            eval_metrics.append(metrics)
        
        eval_metrics = common_utils.get_metrics(eval_metrics)
        eval_metrics = jax.tree_map(lambda x: x.mean(), eval_metrics)
        
        # Update iteration stats
        self.stats.insert(ArgumentStruct(
            iter=step,
            time=time.time() - t0,
            train_metrics=train_metrics,
            eval_metrics=eval_metrics
        ))
        
        # Log metrics
        self.log(f"Step: {step}, Train Loss: {train_metrics['loss']:.4f}, "
                f"Eval Loss: {eval_metrics['loss']:.4f}")

    def checkpoint(self, state: TrainState):
        """Checkpoint training state if enabled."""
        if not self.checkpointing:
            return
            
        # Unreplicate state before saving
        state = jax_utils.unreplicate(state)
        checkpoint_save(state, self.workdir)

    def log(self, logstr: str):
        """Print stats to output terminal if logging is enabled."""
        if self.logflag:
            print(logstr)
