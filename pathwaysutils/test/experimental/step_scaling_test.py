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
"""Tests for experimental memory-aware degraded step scaling."""

from typing import NamedTuple
from unittest import mock

from absl.testing import absltest
from absl.testing import parameterized
import jax
from pathwaysutils.elastic import manager
from pathwaysutils.experimental import step_scaling


class _FakeCompiled(NamedTuple):
  argument_size_in_bytes: int
  output_size_in_bytes: int
  temp_size_in_bytes: int
  alias_size_in_bytes: int = 0
  generated_code_size_in_bytes: int = 0
  host_temp_size_in_bytes: int = 0
  host_argument_size_in_bytes: int = 0
  host_output_size_in_bytes: int = 0
  host_alias_size_in_bytes: int = 0
  host_generated_code_size_in_bytes: int = 0

  def memory_analysis(self) -> "_FakeCompiled":
    return self


def _make_manager(
    total_slices: int,
    active_slices: set[int],
    *,
    devices_per_slice: int = 2,
    device_kind: str = "TPU v5p",
    memory_stats: dict[str, int] | Exception | None = None,
    device_memory_bytes_limit: int | None = None,
) -> manager.Manager:
  dev = mock.create_autospec(jax.Device, instance=True)
  dev.device_kind = device_kind
  if isinstance(memory_stats, Exception):
    dev.memory_stats.side_effect = memory_stats
  else:
    dev.memory_stats.return_value = memory_stats
  if device_memory_bytes_limit is not None:
    dev.device_memory_bytes_limit = device_memory_bytes_limit
  mgr = manager.Manager(devices=[])
  mgr.slice_to_devices = {
      i: [dev] * devices_per_slice for i in range(total_slices)
  }
  mgr.all_slice_indices = frozenset(range(total_slices))
  mgr.active_slice_indices = active_slices
  return mgr


class StepScalerTest(parameterized.TestCase):

  def test_record_baseline_hbm_alias_code_and_backoff_clearing(self):
    gib = 1 << 30
    # 100 GiB HBM, 20% headroom -> 80 GiB budget.
    # Static HBM = 20 arg + 20 out - 18 alias + 2 code = 24 GiB.
    # Avail = 80 - 24 = 56 GiB; temp = 14 GiB -> 4x.
    mgr = _make_manager(
        4, {0, 1, 2, 3}, memory_stats={"bytes_limit": 100 * gib}
    )
    scaler = step_scaling.StepScaler(mgr)
    compiled = _FakeCompiled(
        argument_size_in_bytes=20 * gib,
        output_size_in_bytes=20 * gib,
        alias_size_in_bytes=18 * gib,
        generated_code_size_in_bytes=2 * gib,
        temp_size_in_bytes=14 * gib,
    )
    self.assertEqual(scaler.record_baseline_memory(compiled), 4)

    # Trigger OOM backoff on 2 slices (4x -> 2x -> 1x).
    seen = []

    def fail_above_one(plan: step_scaling.StepPlan) -> step_scaling.StepPlan:
      seen.append(plan.batch_multiplier)
      if plan.batch_multiplier > 1:
        raise jax.errors.JaxRuntimeError(
            "RESOURCE_EXHAUSTED: HBM out of memory"
        )
      return plan

    plan = scaler.compile_with_backoff(fail_above_one, num_devices=4)
    self.assertEqual(seen, [2, 1])
    self.assertEqual(plan, step_scaling.StepPlan(1, 2, 4))

    # Re-recording baseline clears stale per-slice backoff caps.
    self.assertEqual(scaler.record_baseline_memory(compiled), 4)
    self.assertEqual(
        scaler.plan_step_scaling(num_devices=4),
        step_scaling.StepPlan(2, 0, 4),
    )

  def test_hbm_limit_discovery_negative_one_and_device_attribute(self):
    gib = 1 << 30
    # memory_stats returns -1 (unavailable); fall back to
    # device_memory_bytes_limit = 96 GiB.
    mgr = _make_manager(
        4,
        {0, 1, 2, 3},
        memory_stats={"bytes_limit": -1},
        device_memory_bytes_limit=96 * gib,
    )
    scaler = step_scaling.StepScaler(mgr)
    compiled = _FakeCompiled(
        argument_size_in_bytes=10 * gib,
        output_size_in_bytes=10 * gib,
        alias_size_in_bytes=10 * gib,
        temp_size_in_bytes=16 * gib,
    )
    # 0.8 * 96 - 10 = 66.8 GiB -> 66.8 // 16 = 4x.
    self.assertEqual(scaler.record_baseline_memory(compiled), 4)

    # When neither reports a positive limit, safely default to 1x unless
    # hbm_limit_bytes is explicitly supplied.
    mgr_unknown = _make_manager(
        4, {0, 1, 2, 3}, memory_stats={"bytes_limit": -1}
    )
    scaler_unknown = step_scaling.StepScaler(mgr_unknown)
    self.assertEqual(scaler_unknown.record_baseline_memory(compiled), 1)
    self.assertEqual(
        scaler_unknown.record_baseline_memory(
            compiled, hbm_limit_bytes=96 * gib
        ),
        4,
    )

  def test_record_baseline_reraises_slice_down_errors(self):
    slice_down = jax.errors.JaxRuntimeError("DATA_LOSS: slice down")
    mgr = _make_manager(4, {0, 1, 2, 3}, memory_stats=slice_down)
    scaler = step_scaling.StepScaler(mgr)
    compiled = _FakeCompiled(1, 1, 1)
    with self.assertRaises(jax.errors.JaxRuntimeError):
      scaler.record_baseline_memory(compiled)

    mgr_ok = _make_manager(
        4, {0, 1, 2, 3}, memory_stats={"bytes_limit": 1 << 30}
    )
    scaler_ok = step_scaling.StepScaler(mgr_ok)
    bad_compiled = mock.Mock()
    bad_compiled.memory_analysis.side_effect = slice_down
    with self.assertRaises(jax.errors.JaxRuntimeError):
      scaler_ok.record_baseline_memory(bad_compiled)

  def test_record_baseline_host_offload_and_alias_accounting(self):
    gib = 1 << 30
    mgr = _make_manager(
        4, {0, 1, 2, 3}, memory_stats={"bytes_limit": 96 * gib}
    )
    scaler = step_scaling.StepScaler(mgr)
    offloaded = _FakeCompiled(
        argument_size_in_bytes=10 * gib,
        output_size_in_bytes=10 * gib,
        alias_size_in_bytes=10 * gib,
        temp_size_in_bytes=10 * gib,
        host_temp_size_in_bytes=12 * gib,
        host_argument_size_in_bytes=10 * gib,
        host_output_size_in_bytes=10 * gib,
        host_alias_size_in_bytes=10 * gib,
        host_generated_code_size_in_bytes=2 * gib,
    )
    # Without host_memory_limit_bytes, host_temp > 0 caps to 1x.
    self.assertEqual(scaler.record_baseline_memory(offloaded), 1)
    # With 50 GiB host limit: 0.8*50 - (10+10-10+2) = 28 GiB -> 28 // 12 = 2x.
    self.assertEqual(
        scaler.record_baseline_memory(
            offloaded, host_memory_limit_bytes=50 * gib
        ),
        2,
    )
    with self.assertRaises(ValueError):
      scaler.record_baseline_memory(offloaded, host_memory_limit_bytes=0)
    with self.assertRaises(ValueError):
      scaler.record_baseline_memory(offloaded, hbm_limit_bytes=0)
    with self.assertRaises(ValueError):
      scaler.record_baseline_memory(offloaded, headroom=1.0)

  def test_degraded_cold_start_does_not_bypass_baseline_cap(self):
    gib = 1 << 30
    mgr = _make_manager(
        4, {0, 1, 2}, memory_stats={"bytes_limit": 96 * gib}
    )
    scaler = step_scaling.StepScaler(mgr)
    compiled = _FakeCompiled(
        argument_size_in_bytes=10 * gib,
        output_size_in_bytes=10 * gib,
        alias_size_in_bytes=10 * gib,
        temp_size_in_bytes=10 * gib,
        host_temp_size_in_bytes=1 * gib,
    )
    # Degraded compile skips baseline recording.
    self.assertEqual(scaler.record_baseline_memory(compiled), 1)
    # Even with max_batch_multiplier=4, an unrecorded baseline caps at 1.
    self.assertEqual(
        scaler.plan_step_scaling(max_batch_multiplier=4),
        step_scaling.StepPlan(1, 2, 6),
    )

  @parameterized.named_parameters(
      # 1 of 8 slices, cap=3: exact (2, 4, 8) beats over-padded (3, 3, 9).
      ("1_of_8_cap3", 8, {0}, 0, 3, step_scaling.StepPlan(2, 4, 8)),
      # 3 of 4 slices, base_ga=2, cap=2: (1, 3, 9) beats (2, 2, 12).
      ("3_of_4_ga2_cap2", 4, {0, 1, 2}, 2, 2, step_scaling.StepPlan(1, 3, 9)),
      # 3 of 4 slices, base_ga=0, cap=2: exact (2, 0, 6).
      ("3_of_4_ga0_cap2", 4, {0, 1, 2}, 0, 2, step_scaling.StepPlan(2, 0, 6)),
      # 2 of 4 slices, base_ga=0, cap=4: exact (2, 0, 4).
      ("2_of_4_ga0_cap4", 4, {0, 1}, 0, 4, step_scaling.StepPlan(2, 0, 4)),
      # Full slices: no scaling.
      ("full_4_of_4", 4, {0, 1, 2, 3}, 0, 4, step_scaling.StepPlan(1, 0, 4)),
  )
  def test_plan_step_scaling_minimizes_over_padding(
      self, total, active, base_ga, baseline_cap, expected
  ):
    gib = 1 << 30
    mgr = _make_manager(
        total, set(range(total)), memory_stats={"bytes_limit": 100 * gib}
    )
    scaler = step_scaling.StepScaler(mgr)
    # Set baseline multiplier exactly to baseline_cap: 80 GiB // temp.
    temp = (80 * gib) // baseline_cap
    self.assertEqual(
        scaler.record_baseline_memory(_FakeCompiled(0, 0, temp)), baseline_cap
    )
    mgr.active_slice_indices = active
    self.assertEqual(scaler.plan_step_scaling(base_ga), expected)

  def test_compile_with_backoff_raises_on_non_oom_and_slice_down(self):
    gib = 1 << 30
    mgr = _make_manager(
        4, {0, 1, 2, 3}, memory_stats={"bytes_limit": 100 * gib}
    )
    scaler = step_scaling.StepScaler(mgr)
    scaler.record_baseline_memory(_FakeCompiled(0, 0, 20 * gib))
    mgr.active_slice_indices = {0, 1}

    # Scaling disabled preserves baseline plan without scaling batch_multiplier.
    self.assertEqual(
        scaler.plan_step_scaling(base_grad_accum_steps=2, scale=False),
        step_scaling.StepPlan(1, 2, 4),
    )

    # Slice-down error must not trigger OOM backoff even if message matches OOM.
    calls = 0

    def fail_slice_down(plan: step_scaling.StepPlan):
      nonlocal calls
      calls += 1
      del plan
      raise jax.errors.JaxRuntimeError("DATA_LOSS: RESOURCE_EXHAUSTED")

    with self.assertRaises(jax.errors.JaxRuntimeError):
      scaler.compile_with_backoff(fail_slice_down)
    self.assertEqual(calls, 1)

    # Non-OOM JaxRuntimeError re-raises immediately without backoff.
    non_oom_calls = 0

    def fail_non_oom(plan: step_scaling.StepPlan):
      nonlocal non_oom_calls
      non_oom_calls += 1
      del plan
      raise jax.errors.JaxRuntimeError("INVALID_ARGUMENT: bad shape")

    with self.assertRaises(jax.errors.JaxRuntimeError):
      scaler.compile_with_backoff(fail_non_oom)
    self.assertEqual(non_oom_calls, 1)

    # OOM at batch_multiplier == 1 re-raises without retrying.
    oom_at_1_calls = 0

    def fail_oom(plan: step_scaling.StepPlan):
      nonlocal oom_at_1_calls
      oom_at_1_calls += 1
      del plan
      raise jax.errors.JaxRuntimeError("RESOURCE_EXHAUSTED: out of memory")

    with self.assertRaises(jax.errors.JaxRuntimeError):
      scaler.compile_with_backoff(fail_oom, max_batch_multiplier=1)
    self.assertEqual(oom_at_1_calls, 1)

    with self.assertRaises(ValueError):
      scaler.plan_step_scaling(base_grad_accum_steps=-1)
    with self.assertRaises(ValueError):
      scaler.plan_step_scaling(max_batch_multiplier=0)
    with self.assertRaises(ValueError):
      scaler.plan_step_scaling(num_devices=0)


if __name__ == "__main__":
  absltest.main()
