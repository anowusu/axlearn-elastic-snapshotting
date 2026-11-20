# Copyright © 2025 Apple Inc.
"""Elastic training utilities for the Pathways backend."""

import contextlib
from typing import Any

import jax
import numpy as np
from absl import flags

from axlearn.common import config, gradient_accumulation, utils


def configure_trainer(cfg: Any, fv: flags.FlagValues) -> None:
    cfg.elastic_enabled, cfg.elastic_min_slice_count = True, fv.elastic_min_slice_count
    cfg.elastic_scale_grad_accumulation = fv.elastic_scale_grad_accumulation
    cfg.checkpointer.skip_uncommitted_checkpoint = False
    if fv.elastic_backup_kind == "snapshot":
        from orbax.checkpoint.experimental.v1.training.pathways import Snapshotter

        dims = getattr(cfg.mesh_shape, "dcn_mesh_shape", cfg.mesh_shape)
        ax = dims.index(-1) if -1 in dims else next((i for i, d in enumerate(dims) if d != 1), 0)
        snap = config.config_for_class(Snapshotter).set(replica_axis_index=ax)
        snap.copy_device_arrays_for_async_transfer = fv.elastic_snapshot_stage_in_hbm
        cfg.checkpointer.set(replica_axis_index=ax, snapshotter=snap)
        cfg.checkpointer.snapshot_every_n_steps = fv.elastic_snapshot_every_n_steps


def input_mesh(trainer: Any, input_cfg: Any) -> Any:
    mgr, cfg = trainer._elastic_manager, trainer._config
    if mgr is None or jax.process_count() != 1:
        return contextlib.nullcontext()
    if disp := getattr(input_cfg, "input_dispatcher", None):
        s0 = getattr(cfg.learner.forward_fn_transformation, "steps", 0) or 1
        disp.global_logical_batch_size //= mgr.total_slice_count * s0
        trainer._chunked_input = True
    devs = utils.create_device_mesh(cfg.mesh_shape, devices=mgr.slice_to_devices[0])
    return jax.sharding.Mesh(devs, cfg.mesh_axis_names)


def next_batch(trainer: Any, it: Any, *, specs: Any = None) -> Any:
    k = getattr(trainer, "_elastic_chunks", 1)
    if specs is not None:
        return jax.tree.map(
            lambda x: jax.ShapeDtypeStruct((k * x.shape[0], *x.shape[1:]), x.dtype), specs
        )
    batches = [next(it) for _ in range(k)]
    return batches[0] if k == 1 else jax.tree.map(lambda *a: np.concatenate(a), *batches)


def reconfigure_mesh(trainer: Any, live: Any, plan: Any = None, compile_it: bool = False):
    cfg, sc = trainer._config, getattr(trainer, "_step_scaler", None)
    if not isinstance(live, np.ndarray):
        live = utils.create_device_mesh(cfg.mesh_shape, devices=live)
    trainer._mesh = jax.sharding.Mesh(live, cfg.mesh_axis_names)
    with trainer.mesh():
        s0 = getattr(cfg.learner.forward_fn_transformation, "steps", 0) or 0
        kw = dict(num_devices=live.size, scale=cfg.elastic_scale_grad_accumulation)
        b, n, c = plan or (sc.plan_step_scaling(s0, **kw) if sc else (1, s0, 1))
        trainer._elastic_chunks = c if getattr(trainer, "_chunked_input", False) else 1
        acc = gradient_accumulation.MetricAccumulator.default_config()
        xform = gradient_accumulation.with_minibatch_steps(steps=n, metric_accumulator=acc)
        trainer.learner._forward_fn_transformation = xform if n > 0 else lambda f: f
        specs = trainer._trainer_state_specs
        trainer._trainer_state_partition_specs = jax.tree.map(lambda s: s.sharding, specs)
        key = trainer._elastic_step_key = (tuple(d.id for d in live.flat), (b, n, c))
        trainer._compiled_train_step = trainer._compiled_train_steps.get(key)
        trainer._jit_train_step = trainer._pjit_train_step()
    if compile_it:
        trainer._get_compiled_train_step_fn()
    return b, n


def aot_compile(trainer: Any) -> None:
    if (mgr := trainer._elastic_manager) is None:
        return
    on = (cfg := trainer._config).cache_compiled_train_step is not False
    reconfigure_mesh(trainer, full := trainer._mesh.devices, compile_it=on)
    if on:
        s0 = getattr(cfg.learner.forward_fn_transformation, "steps", 0) or 0
        kw = dict(base_grad_accum_steps=s0, scale=cfg.elastic_scale_grad_accumulation)
        for d in mgr.aot_slice_subsets(cfg.elastic_min_slice_count):
            b, n = trainer._step_scaler.compile_with_backoff(
                lambda p, d=d: reconfigure_mesh(trainer, d, p, True), num_devices=len(d), **kw
            )
            trainer._step_log("[ELASTIC][AOT] devices=%d batch=%dx steps=%d", len(d), b, n)
        reconfigure_mesh(trainer, full)


def restore_after_event(trainer: Any) -> None:
    live = trainer._elastic_manager.active_devices
    changed = {d.id for d in live} != {d.id for d in trainer._mesh.devices.flat}
    if trainer._trainer_state is None or changed:
        msg = "batch=%dx minibatch_steps=%d" % reconfigure_mesh(trainer, live) if changed else "ok"
        trainer._step_log("[ELASTIC][SCALE] devices=%s %s", len(live), msg)
        trainer.checkpointer.cancel()
        if trainer.restore_checkpoint() is None:
            raise RuntimeError("Failed to restore from both snapshot and checkpoint.")


def wrap_train_loop(trainer: Any, train_loop: Any) -> Any:
    if (mgr := trainer._elastic_manager) is None:
        return train_loop

    def _in_mesh():
        with trainer.mesh():
            return train_loop()

    return mgr.elastic_retry(
        minimum_slice_count=trainer._config.elastic_min_slice_count,
        poll_interval=5,
        pre_callback=lambda: restore_after_event(trainer),
        on_elastic_event_callback=lambda: setattr(trainer, "_trainer_state", None),
    )(_in_mesh)
