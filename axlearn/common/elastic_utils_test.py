# Copyright © 2025 Apple Inc.

"""Tests elastic_utils."""

import types
from unittest import mock

import jax
import numpy as np
from absl.testing import absltest
from jax.sharding import PartitionSpec

from axlearn.common import elastic_utils
from axlearn.common.input_dispatch import SpmdInputDispatcher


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
            elastic_min_slice_count=-1,
            elastic_init_min_slice_count=-1,
            elastic_init_timeout_secs=180,
            elastic_scale_grad_accumulation=True,
            checkpointer=types.SimpleNamespace(skip_uncommitted_checkpoint=True),
        )
        fv = types.SimpleNamespace(
            elastic_min_slice_count=4,
            elastic_init_min_slice_count=-1,
            elastic_init_timeout_secs=120,
            elastic_scale_grad_accumulation=False,
            elastic_backup_kind="checkpoint",
        )
        elastic_utils.configure_trainer(cfg, fv)
        self.assertTrue(cfg.elastic_enabled)
        self.assertEqual(cfg.elastic_min_slice_count, 4)
        self.assertEqual(cfg.elastic_init_min_slice_count, -1)
        self.assertEqual(cfg.elastic_init_timeout_secs, 120)
        self.assertFalse(cfg.elastic_scale_grad_accumulation)
        self.assertFalse(cfg.checkpointer.skip_uncommitted_checkpoint)

    def test_create_manager_disabled(self):
        cfg = types.SimpleNamespace(
            elastic_enabled=False,
            elastic_min_slice_count=4,
            elastic_init_min_slice_count=-1,
            elastic_init_timeout_secs=180,
        )
        self.assertIsNone(elastic_utils.create_manager(cfg))

    def test_create_manager_prefers_full_slices_and_falls_back_on_timeout(self):
        cfg = types.SimpleNamespace(
            elastic_enabled=True,
            elastic_min_slice_count=4,
            elastic_init_min_slice_count=-1,
            elastic_init_timeout_secs=180,
        )
        full_mgr = mock.MagicMock(name="full_mgr")
        with mock.patch.object(elastic_utils.manager, "Manager", return_value=full_mgr) as mock_cls:
            self.assertIs(elastic_utils.create_manager(cfg), full_mgr)
            mock_cls.assert_called_once_with(
                minimum_slice_count=-1, poll_interval=5, timeout=180
            )

        degraded_mgr = mock.MagicMock(name="degraded_mgr")
        with mock.patch.object(
            elastic_utils.manager, "Manager", side_effect=[TimeoutError("slow slice"), degraded_mgr]
        ) as mock_cls:
            self.assertIs(elastic_utils.create_manager(cfg), degraded_mgr)
            self.assertEqual(
                mock_cls.call_args_list,
                [
                    mock.call(minimum_slice_count=-1, poll_interval=5, timeout=180),
                    mock.call(minimum_slice_count=4, poll_interval=5),
                ],
            )

    def test_create_manager_no_fallback_when_pr_or_timeout_disabled_or_same_min(self):
        cases = [
            # Pause-and-resume (run_min=-1): wait indefinitely for all slices.
            dict(
                elastic_min_slice_count=-1,
                elastic_init_min_slice_count=-1,
                elastic_init_timeout_secs=180,
            ),
            # Fallback explicitly disabled via timeout=0.
            dict(
                elastic_min_slice_count=4,
                elastic_init_min_slice_count=-1,
                elastic_init_timeout_secs=0,
            ),
            # Init threshold already equals runtime threshold.
            dict(
                elastic_min_slice_count=4,
                elastic_init_min_slice_count=4,
                elastic_init_timeout_secs=180,
            ),
        ]
        for kwargs in cases:
            cfg = types.SimpleNamespace(elastic_enabled=True, **kwargs)
            mgr = mock.MagicMock()
            with mock.patch.object(elastic_utils.manager, "Manager", return_value=mgr) as mock_cls:
                self.assertIs(elastic_utils.create_manager(cfg), mgr)
                mock_cls.assert_called_once_with(
                    minimum_slice_count=kwargs["elastic_init_min_slice_count"],
                    poll_interval=5,
                    timeout=None,
                )

    def test_is_degraded(self):
        trainer = types.SimpleNamespace(_elastic_manager=None)
        self.assertFalse(elastic_utils.is_degraded(trainer))

        trainer._elastic_manager = types.SimpleNamespace(active_slice_count=8, total_slice_count=8)
        self.assertFalse(elastic_utils.is_degraded(trainer))

        trainer._elastic_manager = types.SimpleNamespace(active_slice_count=7, total_slice_count=8)
        self.assertTrue(elastic_utils.is_degraded(trainer))

    def test_full_mesh_noop_when_non_elastic_or_full(self):
        cfg = types.SimpleNamespace(mesh_shape=(-1, 1), mesh_axis_names=("data", "fsdp"))
        with mock.patch.object(elastic_utils.utils, "create_device_mesh") as mock_mesh:
            trainer = types.SimpleNamespace(_elastic_manager=None, _config=cfg)
            with elastic_utils.full_mesh(trainer) as ctx:
                self.assertIsNone(ctx)
            trainer._elastic_manager = types.SimpleNamespace(
                active_slice_count=8, total_slice_count=8, slice_to_devices={}
            )
            with elastic_utils.full_mesh(trainer) as ctx:
                self.assertIsNone(ctx)
            mock_mesh.assert_not_called()

    def test_full_mesh_allows_degraded_evaler_input_dispatcher(self):
        devices = jax.devices()
        if len(devices) < 8 or len(devices) % 8 != 0:
            self.skipTest(f"Requires a multiple of 8 devices, got {len(devices)}.")
        per_slice = len(devices) // 8
        slice_to_devices = {i: devices[i * per_slice : (i + 1) * per_slice] for i in range(8)}
        cfg = types.SimpleNamespace(
            mesh_shape=(-1, per_slice),
            mesh_axis_names=("data", "fsdp"),
        )
        disp_cfg = SpmdInputDispatcher.default_config().set(
            name="eval_dispatcher",
            global_logical_batch_size=len(devices),
            partition_spec=PartitionSpec(("data", "fsdp")),
        )
        for active_slices in (6, 7):
            degraded_devs = np.array(
                [d for i in range(active_slices) for d in slice_to_devices[i]]
            ).reshape(active_slices, per_slice)
            mgr = types.SimpleNamespace(
                active_slice_count=active_slices,
                total_slice_count=8,
                slice_to_devices=slice_to_devices,
            )
            trainer = types.SimpleNamespace(_elastic_manager=mgr, _config=cfg)
            with jax.sharding.Mesh(degraded_devs, cfg.mesh_axis_names):
                # Reproduces b/591629892: degraded mesh cannot divide power-of-two eval batch.
                with self.assertRaisesRegex(
                    ValueError, f"num_partitions={active_slices * per_slice}"
                ):
                    disp_cfg.instantiate(parent=None)
                # Entering full_mesh() allows SpmdInputDispatcher validation to succeed.
                with elastic_utils.full_mesh(trainer):
                    dispatcher = disp_cfg.instantiate(parent=None)
                    self.assertEqual(dispatcher.feed_logical_batch_size, len(devices))


if __name__ == "__main__":
    absltest.main()
