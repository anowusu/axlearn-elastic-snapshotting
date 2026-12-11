# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#      https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Memory-aware degraded-slice step scaling with OOM compile backoff."""

from collections.abc import Callable
import logging
import math
from typing import Any, NamedTuple, TypeVar

import jax
from pathwaysutils.elastic import elastic
from pathwaysutils.elastic import manager as manager_lib


_logger = logging.getLogger(__name__)
_T = TypeVar("_T")


class StepPlan(NamedTuple):
  """Degraded-slice step scaling parameters.

  Attributes:
    batch_multiplier: Per-device microbatch size multiplier (>= 1).
    grad_accum_steps: Gradient accumulation passes (0 when disabled).
    slice_batches: Total baseline slice-batch chunks consumed per step.
  """

  batch_multiplier: int
  grad_accum_steps: int
  slice_batches: int


def _device_hbm_limit_bytes(device: jax.Device) -> int | None:
  """Returns per-device HBM limit in bytes, or None if unavailable."""
  try:
    stats = device.memory_stats()
  except jax.errors.JaxRuntimeError as error:
    if elastic.is_error_due_to_slice_down(error, log_traceback=False):
      raise
    stats = None
  except (RuntimeError, AttributeError, NotImplementedError):
    stats = None
  if stats:
    limit = stats.get("bytes_limit")
    if limit is not None and int(limit) > 0:
      return int(limit)
  limit = getattr(device, "device_memory_bytes_limit", None)
  if limit is not None and int(limit) > 0:
    return int(limit)
  return None


class StepScaler:
  """Plans memory-aware degraded-slice step scaling with OOM compile backoff."""

  def __init__(self, manager: manager_lib.Manager) -> None:
    """Initializes the step scaler for an elastic `Manager`.

    Args:
      manager: Elastic manager providing slice topology and active device state.
    """
    self._manager = manager
    self._max_batch_multiplier: int | None = None
    self._slice_batch_caps: dict[int, int] = {}

  def _slices_for(self, num_devices: int | None = None) -> int:
    if num_devices is None:
      return self._manager.active_slice_count
    if num_devices < 1:
      raise ValueError("num_devices must be >= 1.")
    devices_per_slice = (
        len(next(iter(self._manager.slice_to_devices.values()), ())) or 1
    )
    return max(1, num_devices // devices_per_slice)

  def record_baseline_memory(
      self,
      compiled: Any,
      *,
      num_devices: int | None = None,
      headroom: float = 0.20,
      hbm_limit_bytes: int | None = None,
      host_memory_limit_bytes: int | None = None,
  ) -> int:
    """Infers max per-device batch multiplier from a full-slice compile.

    When the compiled program offloads temporary activations to host memory
    (`host_temp_size_in_bytes > 0`), scales only up to what fits within
    `host_memory_limit_bytes`, or falls back to `1` if no host limit is given
    (since host OOM kills workers at runtime and cannot be caught by compile
    backoff).

    Args:
      compiled: A compiled JAX executable exposing `memory_analysis()`.
      num_devices: Device count for the compiled mesh, or None for active count.
      headroom: Fraction of memory capacity reserved as headroom, in `[0, 1)`.
      hbm_limit_bytes: Optional per-device HBM limit in bytes. If None, queried
        from `memory_stats()["bytes_limit"]` and `device_memory_bytes_limit`.
      host_memory_limit_bytes: Optional per-device host RAM budget in bytes for
        models with host-offloaded temporary buffers (`pinned_host`).

    Returns:
      The inferred maximum per-device batch multiplier (`>= 1`).

    Raises:
      ValueError: If `headroom` is outside `[0, 1)`, or if `hbm_limit_bytes` or
        `host_memory_limit_bytes` is non-positive.
    """
    if not 0.0 <= headroom < 1.0:
      raise ValueError("headroom must be in [0, 1).")
    if hbm_limit_bytes is not None and hbm_limit_bytes <= 0:
      raise ValueError("hbm_limit_bytes must be positive.")
    if host_memory_limit_bytes is not None and host_memory_limit_bytes <= 0:
      raise ValueError("host_memory_limit_bytes must be positive.")
    if self._slices_for(num_devices) < self._manager.total_slice_count:
      return self._max_batch_multiplier or 1

    dev = self._manager.default_device
    hbm = (
        hbm_limit_bytes
        if hbm_limit_bytes is not None
        else _device_hbm_limit_bytes(dev)
    )
    try:
      mem = compiled.memory_analysis()
    except jax.errors.JaxRuntimeError as error:
      if elastic.is_error_due_to_slice_down(error, log_traceback=False):
        raise
      mem = None
    except (RuntimeError, AttributeError, NotImplementedError):
      mem = None

    mult = 1
    host_temp = 0
    if hbm is not None and mem is not None and mem.temp_size_in_bytes > 0:
      static_hbm = (
          (getattr(mem, "argument_size_in_bytes", 0) or 0)
          + (getattr(mem, "output_size_in_bytes", 0) or 0)
          - (getattr(mem, "alias_size_in_bytes", 0) or 0)
          + (getattr(mem, "generated_code_size_in_bytes", 0) or 0)
      )
      avail = (1.0 - headroom) * hbm - static_hbm
      mult = max(1, int(avail // mem.temp_size_in_bytes))
      host_temp = getattr(mem, "host_temp_size_in_bytes", 0) or 0
      if host_temp > 0:
        if host_memory_limit_bytes is None:
          mult = 1
        else:
          static_host = (
              (getattr(mem, "host_argument_size_in_bytes", 0) or 0)
              + (getattr(mem, "host_output_size_in_bytes", 0) or 0)
              - (getattr(mem, "host_alias_size_in_bytes", 0) or 0)
              + (getattr(mem, "host_generated_code_size_in_bytes", 0) or 0)
          )
          host_avail = (1.0 - headroom) * host_memory_limit_bytes - static_host
          mult = min(mult, max(1, int(host_avail // host_temp)))

    self._max_batch_multiplier = mult
    self._slice_batch_caps.clear()
    _logger.info(
        "Baseline memory (%s, HBM=%s, host_temp=%.1f GiB): "
        "max_batch_multiplier=%d",
        dev.device_kind,
        f"{hbm / (1 << 30):.1f} GiB" if hbm is not None else "unknown",
        host_temp / (1 << 30),
        mult,
    )
    return mult

  def plan_step_scaling(
      self,
      base_grad_accum_steps: int = 0,
      *,
      num_devices: int | None = None,
      scale: bool = True,
      max_batch_multiplier: int | None = None,
  ) -> StepPlan:
    """Plans `(batch_multiplier, grad_accum_steps, slice_batches)`.

    Args:
      base_grad_accum_steps: Baseline gradient accumulation passes (0 if none).
      num_devices: Target mesh device count, or None for active slice count.
      scale: Whether to scale work when degraded to preserve global batch size.
      max_batch_multiplier: Optional upper bound (`>= 1`) on `batch_multiplier`.
        Always upper-bounds the recorded baseline (or `1` before baseline
        recording) and any per-slice OOM backoff cap.

    Returns:
      A `StepPlan(batch_multiplier, grad_accum_steps, slice_batches)`.

    Raises:
      ValueError: If `base_grad_accum_steps < 0` or `max_batch_multiplier < 1`.
    """
    if base_grad_accum_steps < 0:
      raise ValueError("base_grad_accum_steps must be >= 0.")
    if max_batch_multiplier is not None and max_batch_multiplier < 1:
      raise ValueError("max_batch_multiplier must be >= 1.")
    slices = self._slices_for(num_devices)
    base_passes = max(1, base_grad_accum_steps)
    if not scale or not 0 < slices < self._manager.total_slice_count:
      return StepPlan(1, base_grad_accum_steps, slices * base_passes)
    cap = self._max_batch_multiplier or 1
    if max_batch_multiplier is not None:
      cap = min(cap, max_batch_multiplier)
    if slices in self._slice_batch_caps:
      cap = min(cap, self._slice_batch_caps[slices])
    needed = math.ceil(self._manager.total_slice_count * base_passes / slices)
    batch_mult = min(
        range(1, min(needed, max(1, cap)) + 1),
        key=lambda b: (b * math.ceil(needed / b), -b),
    )
    passes = math.ceil(needed / batch_mult)
    grad_steps = 0 if passes == 1 and base_grad_accum_steps == 0 else passes
    return StepPlan(batch_mult, grad_steps, slices * batch_mult * passes)

  def compile_with_backoff(
      self,
      compile_fn: Callable[[StepPlan], _T],
      *,
      base_grad_accum_steps: int = 0,
      num_devices: int | None = None,
      scale: bool = True,
      max_batch_multiplier: int | None = None,
  ) -> _T:
    """Runs `compile_fn(plan)`, backing off per-slice batch cap on HBM OOM.

    Args:
      compile_fn: Callable taking the current `StepPlan` and returning the
        compiled executable.
      base_grad_accum_steps: Baseline gradient accumulation passes (0 if none).
      num_devices: Target mesh device count, or None for active slice count.
      scale: Whether to scale work when degraded.
      max_batch_multiplier: Optional upper bound (`>= 1`) on `batch_multiplier`.

    Returns:
      The result of `compile_fn(plan)`.
    """
    while True:
      slices = self._slices_for(num_devices)
      plan = self.plan_step_scaling(
          base_grad_accum_steps,
          num_devices=num_devices,
          scale=scale,
          max_batch_multiplier=max_batch_multiplier,
      )
      try:
        return compile_fn(plan)
      except jax.errors.JaxRuntimeError as error:
        if elastic.is_error_due_to_slice_down(error, log_traceback=False):
          raise
        msg = str(error).lower()
        is_oom = "resource_exhausted" in msg or "out of memory" in msg
        if plan.batch_multiplier <= 1 or not is_oom:
          raise
        _logger.warning(
            "Compile OOM at batch_multiplier=%d on %d slices; capping to %d.",
            plan.batch_multiplier,
            slices,
            plan.batch_multiplier - 1,
        )
        self._slice_batch_caps[slices] = plan.batch_multiplier - 1
