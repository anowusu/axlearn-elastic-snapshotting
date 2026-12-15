# Copyright © 2025 Apple Inc.
"""Elastic training utilities for the Pathways backend (no-ops on McJAX)."""
# pylint: disable=protected-access

import contextlib
from typing import Any, Optional

import jax
import numpy as np
from absl import flags, logging
from pathwaysutils.elastic import elastic, manager
from pathwaysutils.experimental.split_by_mesh_axis import split_by_mesh_axis

from axlearn.common import config, gradient_accumulation, input_dispatch, measurement, utils

elastic_manager: Optional[manager.Manager] = None


def get_manager() -> Any:
    if elastic_manager is not None:
        return elastic_manager
    return getattr(manager, "get_default_manager", lambda: None)()


def elastic_enabled() -> bool:
    return get_manager() is not None


def available_slice_count() -> Optional[int]:
    """Returns the number of healthy slices, or None when not elastic or if the check fails."""
    mgr = get_manager()
    if mgr is None:
        return None
    try:
        return len(elastic.get_active_slice_indices(slice_to_devices=mgr.slice_to_devices))
    except Exception as e:  # pylint: disable=broad-exception-caught
        logging.warning("Failed to check the available slices: %s", e)
        return None


def _normalize_slice_count(val: Optional[int]) -> Optional[int]:
    return val if val and val > 0 else None


def configure_trainer(cfg: Any, fv: flags.FlagValues) -> None:
    cfg.elastic_enabled, cfg.elastic_min_slice_count = True, fv.elastic_min_slice_count
    cfg.elastic_init_min_slice_count = getattr(fv, "elastic_init_min_slice_count", None)
    cfg.elastic_init_timeout_secs = getattr(fv, "elastic_init_timeout_secs", 180)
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


def create_manager(cfg: Any, *, poll_interval: float | int = 5) -> Optional[manager.Manager]:
    """Creates the Pathways elastic manager, preferring full slices at startup."""
    if not cfg.elastic_enabled:
        return None
    init_min = _normalize_slice_count(getattr(cfg, "elastic_init_min_slice_count", None))
    run_min = _normalize_slice_count(cfg.elastic_min_slice_count)
    timeout = getattr(cfg, "elastic_init_timeout_secs", 180)
    can_fallback = (
        timeout is not None
        and timeout > 0
        and run_min is not None
        and (init_min is None or init_min > run_min)
    )
    try:
        return manager.Manager(
            wait_for_slices=True,
            minimum_slice_count=init_min,
            poll_interval=poll_interval,
            timeout=timeout if can_fallback else None,
        )
    except TimeoutError:
        logging.warning(
            "[ELASTIC] Timed out after %ss waiting for init_min_slice_count=%s; "
            "falling back to elastic_min_slice_count=%s.",
            timeout,
            init_min,
            run_min,
        )
        return manager.Manager(
            wait_for_slices=True,
            minimum_slice_count=run_min,
            poll_interval=poll_interval,
        )


def dcn_axis_name(trainer: Any) -> str:
    """Returns the mesh axis name sharded across slices (DCN axis)."""
    cfg = trainer._config
    dims = getattr(cfg.mesh_shape, "dcn_mesh_shape", cfg.mesh_shape)
    ax = dims.index(-1) if -1 in dims else next((i for i, d in enumerate(dims) if d != 1), 0)
    return cfg.mesh_axis_names[ax]


def full_mesh(trainer: Any) -> Any:
    """Enters a full T-slice mesh during degraded init so evalers validate cleanly."""
    mgr, cfg = trainer._elastic_manager, trainer._config
    if mgr is None or jax.process_count() != 1:
        return contextlib.nullcontext()
    axis = dcn_axis_name(trainer)
    if trainer._mesh.shape[axis] >= mgr.total_slice_count:
        return contextlib.nullcontext()
    all_devs = [d for s in sorted(mgr.slice_to_devices) for d in mgr.slice_to_devices[s]]
    devs = utils.create_device_mesh(cfg.mesh_shape, devices=all_devs)
    return jax.sharding.Mesh(devs, cfg.mesh_axis_names)


def eval_plan(trainer: Any) -> tuple[Optional[jax.sharding.Mesh], int]:
    """Returns ``(sub_mesh or None, num_batch_splits)`` for exact eval on ``d | T`` slices.

    When healthy (``k >= T``) or non-elastic, returns ``(None, 1)`` so eval runs
    unchanged. When degraded to ``k < T`` active slices, selects
    ``d = max{c <= k : T % c == 0}``:
    - If ``d == k``: runs on ``trainer._mesh`` (returns ``None``) with ``T // k`` host splits.
    - If ``d < k``: builds a ``d``-slice sub-mesh from the first ``d`` active slices in
      ``trainer._mesh.devices`` with ``T // d`` host splits.
    """
    mgr = trainer._elastic_manager
    if mgr is None or jax.process_count() != 1:
        return None, 1
    total, axis = mgr.total_slice_count, dcn_axis_name(trainer)
    k = trainer._mesh.shape[axis]
    if k >= total:
        return None, 1
    d = max(c for c in range(1, k + 1) if total % c == 0)
    if d == k:
        return None, total // k
    ax = trainer._mesh.axis_names.index(axis)
    devs = trainer._mesh.devices[(slice(None),) * ax + (slice(0, d),)]
    return jax.sharding.Mesh(devs, trainer._mesh.axis_names), total // d


def eval_supports_batch_split(evaler: Any) -> bool:
    """Returns True if the evaler's input supports host-side batch splitting."""
    disp = getattr(evaler.input, "input_dispatcher", None)
    return disp is None or isinstance(disp, input_dispatch.SpmdInputDispatcher)


def view_on_first_slices(
    tree: Any,
    *,
    mesh: jax.sharding.Mesh,
    axis: str,
    d: int,
) -> Any:
    """Returns a zero-copy aliased view of DCN-replicated arrays on the first ``d`` slices."""
    leaves, treedef = jax.tree.flatten(tree)
    mesh_indices: list[int] = []
    mesh_arrays: list[jax.Array] = []
    for idx, leaf in enumerate(leaves):
        if not isinstance(leaf, jax.Array):
            continue
        sharding = leaf.sharding
        if not isinstance(sharding, jax.sharding.NamedSharding) or sharding.mesh != mesh:
            continue
        if axis in jax.tree.leaves(tuple(sharding.spec)):
            raise ValueError(
                f"Mesh axis '{axis}' shards {sharding}; eval params must be slice-replicated "
                f"for sub-mesh evaluation."
            )
        mesh_indices.append(idx)
        mesh_arrays.append(leaf)
    if not mesh_arrays:
        return tree
    split_views = split_by_mesh_axis(mesh_arrays, axis, [d])[0]
    new_leaves = list(leaves)
    for idx, arr in zip(mesh_indices, split_views):
        new_leaves[idx] = arr
    return jax.tree.unflatten(treedef, new_leaves)


def _device_bytes_in_use(mesh: jax.sharding.Mesh) -> Optional[int]:
    try:
        stats = mesh.devices.flat[0].memory_stats()
        return stats.get("bytes_in_use") if isinstance(stats, dict) else None
    except Exception:  # pylint: disable=broad-exception-caught
        return None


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
    if trainer._trainer_state is not None and not changed:
        return
    if trainer._elastic_wait_event_type is not None:
        trainer._maybe_record_event(
            measurement.Event.END_ELASTIC_WAIT, trainer._elastic_wait_event_type
        )
        trainer._elastic_wait_event_type = None
    trainer._maybe_record_event(measurement.Event.START_ELASTIC_REINIT)
    try:
        trainer._record_slice_counts(stepping=False)
        trainer._maybe_record_event(measurement.Event.START_ACCELERATOR_INIT)
        try:
            b, n = reconfigure_mesh(trainer, live) if changed else (1, None)
            sfx = f"batch={b}x minibatch_steps={n}" if changed else "unchanged; reusing mesh."
            trainer._step_log("[ELASTIC][SCALE] devices=%s %s", len(live), sfx)
        finally:
            trainer._maybe_record_event(measurement.Event.END_ACCELERATOR_INIT)
        trainer._maybe_record_event(measurement.Event.START_TRAINING_PREPARATION)
        try:
            trainer.checkpointer.cancel()
            if trainer.restore_checkpoint() is None:
                raise RuntimeError("Failed to restore from both snapshot and checkpoint.")
        finally:
            trainer._maybe_record_event(measurement.Event.END_TRAINING_PREPARATION)
    finally:
        trainer._maybe_record_event(measurement.Event.END_ELASTIC_REINIT)
        trainer._record_slice_counts(stepping=True)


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
        on_elastic_event_callback=trainer._on_elastic_event,
    )(_in_mesh)
