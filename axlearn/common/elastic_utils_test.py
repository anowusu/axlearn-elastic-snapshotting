# Copyright © 2025 Apple Inc.

"""Tests elastic_utils."""

import types
from unittest import mock

import jax
import numpy as np
from absl.testing import absltest

from axlearn.common import elastic_utils


class ElasticUtilsTest(absltest.TestCase):
    def tearDown(self):
        elastic_utils.elastic_manager = None
        super().tearDown()

    def test_elastic_enabled(self):
        self.assertFalse(elastic_utils.elastic_enabled())
        elastic_utils.elastic_manager = mock.MagicMock()
        self.assertTrue(elastic_utils.elastic_enabled())

    def test_available_slice_count(self):
        self.assertIsNone(elastic_utils.available_slice_count())
        mgr = elastic_utils.elastic_manager = mock.MagicMock()
        mgr.slice_to_devices = {i: [] for i in range(4)}
        with mock.patch.object(elastic_utils, "elastic") as mock_elastic:
            mock_elastic.get_active_slice_indices.return_value = {0, 2, 3}
            self.assertEqual(elastic_utils.available_slice_count(), 3)
            mock_elastic.get_active_slice_indices.assert_called_once_with(
                slice_to_devices=mgr.slice_to_devices
            )
            # A failing health check must not interrupt the elastic recovery.
            mock_elastic.get_active_slice_indices.side_effect = RuntimeError("unreachable")
            self.assertIsNone(elastic_utils.available_slice_count())

    def test_configure_trainer_sets_init_flags(self):
        cfg = types.SimpleNamespace(
            elastic_enabled=False,
            elastic_min_slice_count=None,
            elastic_init_min_slice_count=None,
            elastic_init_timeout_secs=180,
            elastic_scale_grad_accumulation=True,
            checkpointer=types.SimpleNamespace(skip_uncommitted_checkpoint=True),
        )
        fv = types.SimpleNamespace(
            elastic_min_slice_count=4,
            elastic_init_min_slice_count=8,
            elastic_init_timeout_secs=60,
            elastic_scale_grad_accumulation=True,
            elastic_backup_kind="checkpoint",
        )
        elastic_utils.configure_trainer(cfg, fv)
        self.assertTrue(cfg.elastic_enabled)
        self.assertEqual(cfg.elastic_min_slice_count, 4)
        self.assertEqual(cfg.elastic_init_min_slice_count, 8)
        self.assertEqual(cfg.elastic_init_timeout_secs, 60)

    def test_create_manager_disabled(self):
        cfg = types.SimpleNamespace(
            elastic_enabled=False,
            elastic_min_slice_count=4,
            elastic_init_min_slice_count=None,
            elastic_init_timeout_secs=180,
        )
        self.assertIsNone(elastic_utils.create_manager(cfg))

    def test_create_manager_prefers_full_slices_and_falls_back_on_timeout(self):
        cfg = types.SimpleNamespace(
            elastic_enabled=True,
            elastic_min_slice_count=4,
            elastic_init_min_slice_count=None,
            elastic_init_timeout_secs=180,
        )
        mgr = mock.MagicMock()
        with mock.patch.object(
            elastic_utils.manager, "Manager", side_effect=[TimeoutError("slow"), mgr]
        ) as mock_cls:
            self.assertIs(elastic_utils.create_manager(cfg), mgr)
            self.assertEqual(
                mock_cls.call_args_list,
                [
                    mock.call(
                        wait_for_slices=True,
                        minimum_slice_count=None,
                        poll_interval=5,
                        timeout=180,
                    ),
                    mock.call(wait_for_slices=True, minimum_slice_count=4, poll_interval=5),
                ],
            )

    def test_create_manager_no_fallback_when_pr_or_timeout_disabled_or_same_min(self):
        for kwargs, expected_min in [
            (
                dict(
                    elastic_min_slice_count=None,
                    elastic_init_min_slice_count=None,
                    elastic_init_timeout_secs=180,
                ),
                None,
            ),
            (
                dict(
                    elastic_min_slice_count=4,
                    elastic_init_min_slice_count=None,
                    elastic_init_timeout_secs=0,
                ),
                None,
            ),
            (
                dict(
                    elastic_min_slice_count=4,
                    elastic_init_min_slice_count=4,
                    elastic_init_timeout_secs=180,
                ),
                4,
            ),
            (
                dict(
                    elastic_min_slice_count=4,
                    elastic_init_min_slice_count=-1,
                    elastic_init_timeout_secs=0,
                ),
                None,
            ),
        ]:
            cfg = types.SimpleNamespace(elastic_enabled=True, **kwargs)
            mgr = mock.MagicMock()
            with mock.patch.object(elastic_utils.manager, "Manager", return_value=mgr) as mock_cls:
                self.assertIs(elastic_utils.create_manager(cfg), mgr)
                mock_cls.assert_called_once_with(
                    wait_for_slices=True,
                    minimum_slice_count=expected_min,
                    poll_interval=5,
                    timeout=None,
                )

    def test_eval_plan_all_slice_counts_and_slice0_absent(self):
        devs = jax.devices()
        if len(devs) < 16:
            self.skipTest(f"Need >=16 CPU devices, got {len(devs)}")
        # 8 slices x 2 devices per slice
        slice_to_devs = {i: [devs[2 * i], devs[2 * i + 1]] for i in range(8)}
        mgr = mock.MagicMock()
        mgr.total_slice_count = 8
        mgr.slice_to_devices = slice_to_devs
        cfg = types.SimpleNamespace(
            mesh_shape=(-1, 2),
            mesh_axis_names=("data", "fsdp"),
        )
        expected = {
            8: (False, 8, 1),
            7: (True, 4, 2),
            6: (True, 4, 2),
            5: (True, 4, 2),
            4: (False, 4, 2),
            3: (True, 2, 4),
            2: (False, 2, 4),
            1: (False, 1, 8),
        }
        for k, (want_sub, want_d, want_splits) in expected.items():
            active_ids = list(range(1, k + 1)) if k < 8 else list(range(8))
            mesh_devs = np.array([slice_to_devs[i] for i in active_ids])
            trainer = types.SimpleNamespace(
                _config=cfg,
                _elastic_manager=mgr,
                _mesh=jax.sharding.Mesh(mesh_devs, ("data", "fsdp")),
            )
            sub_mesh, splits = elastic_utils.eval_plan(trainer)
            self.assertEqual(splits, want_splits, msg=f"k={k}")
            if want_sub:
                self.assertIsNotNone(sub_mesh, msg=f"k={k}")
                self.assertEqual(sub_mesh.shape["data"], want_d)
                sub_ids = {d.id for d in sub_mesh.devices.flat}
                self.assertTrue(sub_ids.isdisjoint({d.id for d in slice_to_devs[0]}))
            else:
                self.assertIsNone(sub_mesh, msg=f"k={k}")

    def test_view_on_first_slices_zero_copy_and_dcn_sharded_guard(self):
        devs = jax.devices()
        if len(devs) < 12:
            self.skipTest(f"Need >=12 CPU devices, got {len(devs)}")
        mesh = jax.sharding.Mesh(np.array(devs[:12]).reshape(6, 2), ("data", "fsdp"))
        replicated_sharding = jax.sharding.NamedSharding(
            mesh, jax.sharding.PartitionSpec(None, "fsdp")
        )
        arr = jax.device_put(np.arange(16, dtype=np.float32).reshape(4, 4), replicated_sharding)
        key = jax.device_put(
            np.array([1, 2, 3, 4], dtype=np.uint32),
            jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec(None)),
        )
        key_v, arr_v = elastic_utils.view_on_first_slices(
            (key, arr), mesh=mesh, axis="data", d=4
        )
        self.assertEqual(arr_v.sharding.mesh.shape, {"data": 4, "fsdp": 2})
        self.assertEqual(key_v.sharding.mesh.shape, {"data": 4, "fsdp": 2})
        orig_ptrs = {s.device: s.data.unsafe_buffer_pointer() for s in arr.addressable_shards}
        for s in arr_v.addressable_shards:
            self.assertEqual(s.data.unsafe_buffer_pointer(), orig_ptrs[s.device])
        np.testing.assert_array_equal(np.asarray(arr_v), np.asarray(arr))

        dcn_sharded = jax.device_put(
            np.arange(24, dtype=np.float32).reshape(6, 4),
            jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec("data", None)),
        )
        with self.assertRaisesRegex(ValueError, "must be slice-replicated"):
            elastic_utils.view_on_first_slices(dcn_sharded, mesh=mesh, axis="data", d=4)

    def test_split_batches_and_legacy_dispatcher_guard(self):
        from axlearn.common import evaler as evaler_lib, input_dispatch

        batches = [{"x": np.arange(16).reshape(8, 2), "y": np.arange(8)}]
        parts = list(evaler_lib._split_batches(batches, 4))
        self.assertEqual(len(parts), 4)
        np.testing.assert_array_equal(
            np.concatenate([p["x"] for p in parts], axis=0), batches[0]["x"]
        )
        with self.assertRaisesRegex(ValueError, "cannot be split evenly"):
            list(evaler_lib._split_batches(batches, 3))

        spmd_ev = types.SimpleNamespace(
            input=types.SimpleNamespace(
                input_dispatcher=object.__new__(input_dispatch.SpmdInputDispatcher)
            )
        )
        legacy_ev = types.SimpleNamespace(
            input=types.SimpleNamespace(
                input_dispatcher=object.__new__(input_dispatch.InputDispatcher)
            )
        )
        no_disp_ev = types.SimpleNamespace(input=types.SimpleNamespace())
        self.assertTrue(elastic_utils.eval_supports_batch_split(spmd_ev))
        self.assertTrue(elastic_utils.eval_supports_batch_split(no_disp_ev))
        self.assertFalse(elastic_utils.eval_supports_batch_split(legacy_ev))


if __name__ == "__main__":
    absltest.main()
