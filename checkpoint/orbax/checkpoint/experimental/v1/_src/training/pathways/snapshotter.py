"""Manages asynchronous backups of JAX array states to pinned host memory."""

from collections.abc import Sequence
import contextlib
import dataclasses
import logging
import queue
import threading
from typing import Any

from etils import epath
import jax
from orbax.checkpoint.experimental.v1._src.training.metadata import types as training_metadata_types
from orbax.checkpoint.experimental.v1._src.tree import types as tree_types


def is_shardable_array(x: ...) -> bool:  # pyrefly: ignore[invalid-annotation]
  """Returns True if x is a concrete shardable array."""
  return isinstance(x, jax.Array)


def _is_prng_key(x: Any) -> bool:
  """Returns True if x has a JAX PRNGKeyArray dtype."""
  return (
      hasattr(x, "dtype")
      and hasattr(x, "shape")
      and jax.dtypes.issubdtype(x.dtype, jax.dtypes.prng_key)
  )


def _unwrap_if_prng_key(x: Any) -> Any:
  """Extracts the underlying key data buffer if x is a PRNGKeyArray."""
  return jax.random.key_data(x) if _is_prng_key(x) else x


def _wrap_if_prng_key(x: Any, orig_x: Any) -> Any:
  """Wraps raw array x into a PRNGKeyArray if orig_x was a PRNGKeyArray."""
  if _is_prng_key(orig_x):
    return jax.random.wrap_key_data(x, dtype=orig_x.dtype)
  return x


def _named_mesh(leaf: Any) -> jax.sharding.Mesh | None:
  """Returns `leaf`'s `Mesh` if it uses `NamedSharding`, else None."""
  sharding = getattr(leaf, "sharding", None)
  if isinstance(sharding, jax.sharding.NamedSharding) and isinstance(
      sharding.mesh, jax.sharding.Mesh
  ):
    return sharding.mesh
  return None


def _copy_arrays(
    state: tree_types.PyTree, *, may_alias: bool = False
) -> tree_types.PyTree:
  """Copies array leaves so that the caller may donate or mutate `state`."""
  arrays = _extract_arrays(state)
  host_indices = []
  for i, array in enumerate(arrays):
    if array.sharding.memory_kind in (None, "device"):
      mesh = _named_mesh(array)
      with (
          jax.sharding.set_mesh(mesh)
          if mesh is not None
          else contextlib.nullcontext()
      ):
        arrays[i] = jax.numpy.copy(array)
    else:
      host_indices.append(i)
  if host_indices:
    host_copies = jax.device_put(
        [arrays[i] for i in host_indices],
        [
            arrays[i].sharding.with_memory_kind("pinned_host")
            for i in host_indices
        ],
        may_alias=may_alias,
    )
    for i, copied in zip(host_indices, host_copies, strict=True):
      arrays[i] = copied
  return _replace_arrays(state, arrays)


def _is_replica_active(replica_tree: tree_types.PyTree) -> bool:
  """Returns True if `replica_tree`'s slice placements are reachable."""
  probes = {
      _named_mesh(array) or array.sharding: array
      for array in _extract_arrays(replica_tree)
  }
  if not probes:
    return True
  unwrapped = list(probes.values())
  try:
    # Double a single probe so jax.block_until_ready uses the batched
    # Client::GetReadyFuture path instead of Array::GetReadyFuture, which caches
    # ready_future_ on IFRT Proxy without invalidating on slice death.
    jax.block_until_ready(unwrapped * 2 if len(unwrapped) == 1 else unwrapped)
    return True
  except (jax.errors.JaxRuntimeError, RuntimeError):
    return False


def _extract_arrays(tree: tree_types.PyTree) -> list[jax.Array]:
  """Returns unwrapped `jax.Array` leaves of `tree`."""
  return [
      _unwrap_if_prng_key(leaf)
      for leaf in jax.tree.leaves(tree)
      if is_shardable_array(leaf)
  ]


def _replace_arrays(
    tree: tree_types.PyTree, arrays: Sequence[jax.Array]
) -> tree_types.PyTree:
  """Returns `tree` with its `jax.Array` leaves replaced by `arrays`."""
  leaves, tree_def = jax.tree.flatten(tree)
  array_iter = iter(arrays)
  for i, leaf in enumerate(leaves):
    if is_shardable_array(leaf):
      leaves[i] = _wrap_if_prng_key(next(array_iter), leaf)
  return jax.tree.unflatten(tree_def, leaves)


def _validate_array_replica_counts(
    arrays: Sequence[jax.Array],
    replica_axis_index: int,
    *,
    allow_single_device: bool = False,
) -> tuple[dict[jax.sharding.Mesh, list[int]], int]:
  """Groups `arrays` by `NamedSharding` mesh and validates replica counts."""
  groups: dict[jax.sharding.Mesh, list[int]] = {}
  unmeshed = None
  for i, array in enumerate(arrays):
    if (mesh := _named_mesh(array)) is not None:
      groups.setdefault(mesh, []).append(i)
    elif unmeshed is None and not (
        allow_single_device
        and isinstance(array.sharding, jax.sharding.SingleDeviceSharding)
    ):
      unmeshed = array
  if not groups:
    return {}, 1
  if unmeshed is not None:
    raise ValueError(
        "Expected NamedSharding when a mesh is present, got"
        f" {unmeshed.sharding}."
    )
  counts = {mesh.shape[mesh.axis_names[replica_axis_index]] for mesh in groups}
  if len(counts) > 1:
    raise ValueError(
        "All JAX arrays must have the same number of replicas along the"
        f" replica axis, got {sorted(counts)}."
    )
  return groups, next(iter(counts))


def _can_match_global_submeshes(
    replica_arrays: Sequence[jax.Array],
    replica_mesh: jax.sharding.Mesh,
    global_mesh: jax.sharding.Mesh,
    axis_index: int,
) -> bool:
  """Returns whether `replica_arrays` can match `global_mesh` slice-locally."""
  axis_name = replica_mesh.axis_names[axis_index]
  specs = [tuple(getattr(array.sharding, "spec")) for array in replica_arrays]
  return (
      global_mesh.axis_names == replica_mesh.axis_names
      and global_mesh.axis_types == replica_mesh.axis_types
      and replica_mesh.shape == {**global_mesh.shape, axis_name: 1}
      and axis_name not in jax.tree.leaves(specs)
  )


def _put_arrays(arrays_tree: Any, target_shardings: Any = None) -> Any:
  """Moves arrays via device memory onto target or existing device shardings."""
  arrays, treedef = jax.tree.flatten(arrays_tree)
  if not arrays:
    return arrays_tree
  shardings = (
      [array.sharding.with_memory_kind(None) for array in arrays]
      if target_shardings is None
      else jax.tree.leaves(target_shardings)
  )

  def _move(stage: Sequence[Any]) -> None:
    indices = [
        i
        for i, (array, stage_sharding, target_sharding) in enumerate(
            zip(arrays, stage, shardings, strict=True)
        )
        if array.sharding != target_sharding
        and array.sharding != stage_sharding
    ]
    if indices:
      moved = jax.device_put(
          [arrays[i] for i in indices], [stage[i] for i in indices]
      )
      for i, array in zip(indices, moved, strict=True):
        arrays[i] = array

  # 1. Copy to device memory on source devices so pinned_host buffers never
  #    cross slices (b/574655289).
  _move([array.sharding.with_memory_kind(None) for array in arrays])
  # 2. Reshard in device memory onto target devices.
  _move([sharding.with_memory_kind(None) for sharding in shardings])
  # 3. Move to the target memory kind.
  _move(shardings)
  return jax.tree.unflatten(treedef, arrays)


def _replicate_single_device_leaves(
    arrays: list[jax.Array],
) -> list[jax.Array]:
  """Replicates single-device array leaves across a mesh in `arrays`."""
  mesh = next(
      (
          named_mesh
          for array in arrays
          if (named_mesh := _named_mesh(array)) is not None
      ),
      None,
  )
  if mesh is None:
    return arrays
  single_indices = [
      i
      for i, array in enumerate(arrays)
      if isinstance(array.sharding, jax.sharding.SingleDeviceSharding)
  ]
  if not single_indices:
    return arrays
  replicated = jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec())
  moved = _put_arrays(
      [arrays[i] for i in single_indices],
      [replicated] * len(single_indices),
  )
  result = list(arrays)
  for i, array in zip(single_indices, moved, strict=True):
    result[i] = array
  return result


def _get_pathwaysutils():
  """Imports and returns pathwaysutils experimental modules."""
  try:
    # pylint: disable=g-import-not-at-top
    from pathwaysutils.experimental import concatenate_by_mesh_axis  # pyrefly: ignore[missing-import]
    from pathwaysutils.experimental import split_by_mesh_axis  # pyrefly: ignore[missing-import]
  except ImportError as e:
    raise ImportError(
        "Snapshotter requires pathwaysutils. Please ensure pathwaysutils is"
        " installed or linked via"
        " //third_party/py/orbax/checkpoint/experimental/v1:pathways_support."
    ) from e
  return concatenate_by_mesh_axis, split_by_mesh_axis


@dataclasses.dataclass(frozen=True)
class _SnapshotRequest:
  """A queued background snapshot request."""

  step: int
  generation: int
  replica_trees: list[tree_types.PyTree] | None = None
  staged_copy: tree_types.PyTree | None = None


class Snapshotter:
  """Manages asynchronous backups of JAX array states to pinned host memory."""

  def __init__(
      self,
      *,
      replica_axis_index: int = 0,
      copy_device_arrays_for_async_transfer: bool = False,
  ):
    """Initializes Snapshotter.

    Args:
      replica_axis_index: The index of the mesh axis representing data/model
        replicas. Typically corresponds to physical slices (connected by DCN).
      copy_device_arrays_for_async_transfer: Whether non-blocking `save` copies
        device arrays on device before returning, transferring those copies to
        pinned host memory in the background so the caller may donate `state`.
    """
    self._concatenate_by_mesh_axis, self._split_by_mesh_axis = (
        _get_pathwaysutils()
    )
    self._latest_snapshot: tuple[list[tree_types.PyTree], int] | None = None
    self._lock = threading.Lock()
    self._cond = threading.Condition(self._lock)
    self._queue: queue.Queue[_SnapshotRequest] = queue.Queue(maxsize=1)
    self._generation = 0
    self._pending_count = 0
    self._staging_count = 0
    self.replica_axis_index = replica_axis_index
    self._copy_on_device = copy_device_arrays_for_async_transfer

    self._worker_thread = threading.Thread(target=self._worker, daemon=True)
    self._worker_thread.start()

  def _worker(self):
    """Processes background snapshot requests from the queue."""
    while True:
      request = self._queue.get()
      replica_trees = request.replica_trees
      staged = request.staged_copy
      try:
        with self._lock:
          if request.generation != self._generation:
            continue
        if staged is not None:
          jax.block_until_ready(_extract_arrays(staged))
          with self._lock:
            if request.generation != self._generation:
              continue
          _, replica_trees = self._to_snapshot_state(staged, may_alias=True)
          staged = None
        jax.block_until_ready(_extract_arrays(replica_trees))
      except (jax.errors.JaxRuntimeError, RuntimeError):
        logging.exception("Failed to snapshot state at step %d", request.step)
      else:
        with self._lock:
          if (
              request.generation == self._generation
              and replica_trees is not None
          ):
            self._latest_snapshot = (replica_trees, request.step)
      finally:
        del request, replica_trees, staged
        with self._lock:
          self._pending_count -= 1
          self._cond.notify_all()
        self._queue.task_done()

  def _to_snapshot_state(
      self,
      state: tree_types.PyTree,
      *,
      may_alias: bool = False,
  ) -> tuple[tree_types.PyTree, list[tree_types.PyTree]]:
    """Copies a PyTree to pinned host memory, whole and split into replicas."""
    arrays = _extract_arrays(state)
    if not arrays:
      return state, [state]
    arrays = _replicate_single_device_leaves(arrays)
    mesh_groups, num_replicas = _validate_array_replica_counts(
        arrays, self.replica_axis_index
    )
    pinned = jax.device_put(
        arrays,
        [array.sharding.with_memory_kind("pinned_host") for array in arrays],
        may_alias=may_alias,
    )
    pinned_state = _replace_arrays(state, pinned)
    if num_replicas == 1:
      # Avoid calling split_by_mesh_axis for a single replica since it does not
      # short-circuit.
      return pinned_state, [pinned_state]

    replicas = [list(arrays) for _ in range(num_replicas)]
    for mesh, indices in mesh_groups.items():
      axis = mesh.axis_names[self.replica_axis_index]
      for replica_index, group_replica in enumerate(
          self._split_by_mesh_axis.split_by_mesh_axis(
              [pinned[i] for i in indices], axis
          )
      ):
        for i, array in zip(indices, group_replica, strict=True):
          replicas[replica_index][i] = array
    return pinned_state, [
        _replace_arrays(state, replica) for replica in replicas
    ]

  def save(
      self,
      step: int,
      state: tree_types.PyTree,
      *,
      wait: bool = False,
      may_alias: bool = False,
  ) -> tree_types.PyTree | None:
    """Backs up JAX array states to pinned host memory.

    By default, the backup runs asynchronously and skips the request if busy.
    With `wait=True`, waits for pending snapshots, takes the snapshot of `step`
    synchronously, and returns `state` backed by the snapshot's pinned host
    arrays so callers (e.g., colocated Python checkpointers) can reuse the host
    buffers without a second device-to-host transfer. Single-device array leaves
    are returned replicated across the mesh in pinned host memory. Callers must
    not donate or delete the returned arrays.

    Args:
      step: The training step number associated with the state.
      state: The PyTree to be saved.
      wait: Whether to take the snapshot of `step` synchronously and return the
        pinned host PyTree.
      may_alias: If True, array leaves already in ``pinned_host`` memory may be
        aliased instead of copied. Defaults to False so subsequent mutations or
        donations of host-offloaded arrays do not corrupt the snapshot. Set to
        True only when passing immutable ``pinned_host`` buffers.

    Returns:
      The pinned host PyTree of `state` when `wait=True`, or None otherwise.
    """
    if not wait:
      with self._lock:
        # In copy-on-device mode, skip while any snapshot is in flight so at
        # most one extra HBM copy of `state` exists (queue.full() with
        # maxsize=1 would permit one in the worker plus one queued).
        if self._copy_on_device:
          busy = self._pending_count > 0
        else:
          busy = (
              self._staging_count + self._queue.qsize() >= self._queue.maxsize
          )
        if busy:
          logging.warning(
              "Snapshotter busy. Skipping snapshot for step %d", step
          )
          return None
        self._pending_count += 1
        self._staging_count += 1
        generation = self._generation
      try:
        if self._copy_on_device:
          _validate_array_replica_counts(
              _extract_arrays(state),
              self.replica_axis_index,
              allow_single_device=True,
          )
          request = _SnapshotRequest(
              step=step,
              generation=generation,
              staged_copy=_copy_arrays(state, may_alias=may_alias),
          )
        else:
          _, replica_trees = self._to_snapshot_state(state, may_alias=may_alias)
          request = _SnapshotRequest(
              step=step, generation=generation, replica_trees=replica_trees
          )
      except BaseException:
        with self._lock:
          self._staging_count -= 1
          self._pending_count -= 1
          self._cond.notify_all()
        raise
      with self._lock:
        self._staging_count -= 1
        if generation != self._generation:
          self._pending_count -= 1
          self._cond.notify_all()
          return None
        self._queue.put_nowait(request)
      return None

    self.join()
    with self._lock:
      generation = self._generation
    pinned_state, replica_trees = self._to_snapshot_state(
        state, may_alias=may_alias
    )
    jax.block_until_ready(_extract_arrays((pinned_state, replica_trees)))
    with self._lock:
      if generation == self._generation:
        self._latest_snapshot = (replica_trees, step)
    return pinned_state

  def load(
      self,
      abstract_state: tree_types.PyTree,
      *,
      reset_snapshot_state: bool = True,
  ) -> tree_types.PyTree:
    """Move arrays from workers onto TPU devices.

    Uses `abstract_state.sharding` to properly re-partition onto the new mesh.

    Args:
      abstract_state: An abstract representation of the state, used to provide
        the target shardings for the restored arrays on the TPU devices.
      reset_snapshot_state: If True, clears snapshot history and resets it to
        contain only the returned restored state (in host-pinned memory).

    Returns:
      The restored array state.

    Raises:
      RuntimeError: If no snapshots are available to restore from.
    """
    _, restored_state = self._load(
        abstract_state,
        reset_snapshot_state=reset_snapshot_state,
        allow_missing=False,
    )
    return restored_state

  def _load(
      self,
      abstract_state: tree_types.PyTree,
      *,
      reset_snapshot_state: bool,
      allow_missing: bool,
  ) -> tuple[int | None, tree_types.PyTree | None]:
    """Restores `(step, state)` from the latest snapshot."""
    self.join()
    with self._lock:
      if self._latest_snapshot is None:
        if allow_missing:
          return None, None
        raise RuntimeError("No snapshots available to restore from.")
      replica_trees, step = self._latest_snapshot

    active_trees = [tree for tree in replica_trees if _is_replica_active(tree)]
    if not active_trees:
      if allow_missing:
        logging.warning("No active snapshot replicas found at step %d.", step)
        with self._lock:
          if (
              self._latest_snapshot is not None
              and self._latest_snapshot[0] is replica_trees
          ):
            self._latest_snapshot = None
        return None, None
      raise RuntimeError("No active replicas found.")

    # TODO(b/574655289): Pathways on Cloud workers crash on cross-slice
    # transfers of pinned_host buffers over RpcTransport ("Attempting to
    # decrease reference on a buffer with zero reference count") until their
    # images include the PJRT C API fix. Until then, copy each replica to device
    # memory on its own devices, then concatenate the copies and reshard them in
    # device memory. In either memory, concatenate copies rather than the
    # snapshot's replicas: concatenating donates its inputs, and the snapshot
    # must survive a failed load (e.g. a slice going down) for it to be retried.
    pairs: list[tuple[Any, Any]] = []
    jax.tree.map(
        lambda x, y: pairs.append((x, y)) if is_shardable_array(x) else None,
        active_trees[0],
        abstract_state,
    )
    device_arrays = self._restore_replicas(
        active_trees, [_named_mesh(abstract_leaf) for _, abstract_leaf in pairs]
    )
    for array, (orig_leaf, abstract_leaf) in zip(
        device_arrays, pairs, strict=True
    ):
      restored_shape = _wrap_if_prng_key(array, orig_leaf).shape
      if (target_shape := tuple(abstract_leaf.shape)) != restored_shape:
        raise ValueError(
            f"Restored replica shape mismatch: {target_shape} !="
            f" {restored_shape}."
        )
    restored_arrays = _put_arrays(
        device_arrays, [abstract_leaf.sharding for _, abstract_leaf in pairs]
    )
    jax.block_until_ready(restored_arrays)
    restored_state = _replace_arrays(active_trees[0], restored_arrays)

    if reset_snapshot_state:
      _, new_replica_trees = self._to_snapshot_state(restored_state)
      jax.block_until_ready(_extract_arrays(new_replica_trees))
      with self._lock:
        self._latest_snapshot = (new_replica_trees, step)

    return step, restored_state

  def _restore_mesh_group(
      self,
      group_replicas: Sequence[list[jax.Array]],
      replica_mesh: jax.sharding.Mesh | None,
      global_mesh: jax.sharding.Mesh | None,
  ) -> list[jax.Array]:
    """Restores one mesh-homogeneous group of replica arrays to device."""
    if replica_mesh is None:
      return _put_arrays(group_replicas[0])
    axis_index = self.replica_axis_index
    axis_name = replica_mesh.axis_names[axis_index]
    if global_mesh is None or not _can_match_global_submeshes(
        group_replicas[0], replica_mesh, global_mesh, axis_index
    ):
      slices = _put_arrays(group_replicas)
    else:
      submeshes = [
          jax.sharding.Mesh(
              global_mesh.devices.take([i], axis_index),
              global_mesh.axis_names,
              global_mesh.axis_types,
          )
          for i in range(global_mesh.shape[axis_name])
      ]
      pinned = {_named_mesh(replica[0]): replica for replica in group_replicas}
      missing = [submesh for submesh in submeshes if submesh not in pinned]
      keys = list(pinned) if missing else submeshes
      donors = _put_arrays([pinned[submesh] for submesh in keys])
      specs = [array.sharding.spec for array in donors[0]]
      filled = _put_arrays(
          [
              [donors[(k + j) % len(donors)][j] for j in range(len(specs))]
              for k in range(len(missing))
          ],
          [
              [jax.sharding.NamedSharding(submesh, spec) for spec in specs]
              for submesh in missing
          ],
      )
      by_mesh = dict(zip(keys, donors)) | dict(zip(missing, filled))
      slices = [by_mesh[submesh] for submesh in submeshes]
    if len(slices) == 1:
      return slices[0]
    return self._concatenate_by_mesh_axis.concatenate_by_mesh_axis(
        slices, axis_name
    )

  def _restore_replicas(
      self,
      active_trees: Sequence[tree_types.PyTree],
      global_meshes: Sequence[jax.sharding.Mesh | None],
  ) -> list[jax.Array]:
    """Moves `active_trees` to device memory and concatenates along slices."""
    replicas = [_extract_arrays(tree) for tree in active_trees]
    if not replicas[0]:
      return []
    groups: dict[Any, list[int]] = {}
    for i, global_mesh in enumerate(global_meshes):
      replica_meshes = tuple(_named_mesh(replica[i]) for replica in replicas)
      groups.setdefault((replica_meshes, global_mesh), []).append(i)
    restored: list[Any] = [None] * len(replicas[0])
    for (replica_meshes, global_mesh), indices in groups.items():
      group_restored = self._restore_mesh_group(
          [[replica[i] for i in indices] for replica in replicas],
          replica_meshes[0],
          global_mesh,
      )
      for i, arr in zip(indices, group_restored, strict=True):
        restored[i] = arr
    return restored

  def try_load(
      self,
      abstract_state: tree_types.PyTree,
      *,
      reset_snapshot_state: bool | None = None,
  ) -> tuple[int | None, tree_types.PyTree | None]:
    """Restores `(step, state)` from the latest snapshot, or `(None, None)`.

    Args:
      abstract_state: An abstract representation of the state, used to provide
        the target shardings for the restored arrays on the TPU devices.
      reset_snapshot_state: If True, resets the snapshot to the restored state.
        If None, resets only when the mesh of `abstract_state` has more than
        one replica along the replica axis so newly recovered slices receive a
        local pinned-host backup while single-slice scale-downs skip the
        redundant D2H copy.

    Returns:
      `(step, restored_state)`, or `(None, None)` if no snapshot is available
      or all snapshot replicas are inactive (clearing that snapshot).

    Raises:
      jax.errors.JaxRuntimeError: If a JAX or Pathways runtime error occurs.
      ValueError: If `abstract_state` does not match the snapshot structure or
        shapes.
    """
    if reset_snapshot_state is None:
      axis_index = self.replica_axis_index
      reset_snapshot_state = any(
          -len(mesh.devices.shape) <= axis_index < len(mesh.devices.shape)
          and mesh.devices.shape[axis_index] > 1
          for leaf in jax.tree.leaves(abstract_state)
          if (mesh := _named_mesh(leaf)) is not None
      )
    return self._load(
        abstract_state,
        reset_snapshot_state=reset_snapshot_state,
        allow_missing=True,
    )

  def join(self) -> None:
    """Blocks until all staged and queued snapshot requests finish."""
    with self._cond:
      self._cond.wait_for(lambda: self._pending_count == 0)
    self._queue.join()

  def cancel_pending(self) -> None:
    """Cancels pending or in-flight snapshots, keeping the latest snapshot."""
    with self._lock:
      self._generation += 1
      with contextlib.suppress(queue.Empty):
        while True:
          self._queue.get_nowait()
          self._pending_count -= 1
          self._queue.task_done()
      self._cond.notify_all()

  @property
  def latest(self) -> training_metadata_types.CheckpointMetadata[None] | None:
    """Returns the training step of the most recently pinned backup."""
    with self._lock:
      if self._latest_snapshot is None:
        return None
      _, step = self._latest_snapshot
    return training_metadata_types.CheckpointMetadata(
        step=step,
        path=epath.Path(),
        metadata=None,
    )
