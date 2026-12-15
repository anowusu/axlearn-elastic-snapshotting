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

    def test_configure_trainer_sets_max_batch_multiplier(self):
        for raw, expected in [(None, None), (0, None), (-1, None), (1, 1), (2, 2)]:
            cfg = types.SimpleNamespace(
                elastic_enabled=False,
                elastic_min_slice_count=None,
                elastic_scale_grad_accumulation=True,
                elastic_max_batch_multiplier=None,
                checkpointer=types.SimpleNamespace(skip_uncommitted_checkpoint=True),
            )
            fv = types.SimpleNamespace(
                elastic_min_slice_count=2,
                elastic_scale_grad_accumulation=True,
                elastic_max_batch_multiplier=raw,
                elastic_backup_kind="checkpoint",
            )
            elastic_utils.configure_trainer(cfg, fv)
            self.assertEqual(cfg.elastic_max_batch_multiplier, expected)

    def test_reconfigure_mesh_and_aot_pass_max_batch_multiplier(self):
        devices = jax.devices()
        live = np.array(devices[:1]).reshape(1, 1)

        sc = mock.MagicMock()
        sc.plan_step_scaling.return_value = (1, 2, 2)
        sc.compile_with_backoff.side_effect = lambda fn, **kw: fn((1, 2, 2))
        mgr = mock.MagicMock()
        mgr.aot_slice_subsets.return_value = [devices[:1]]

        cfg = types.SimpleNamespace(
            mesh_shape=(1, 1),
            mesh_axis_names=("data", "fsdp"),
            elastic_min_slice_count=1,
            elastic_scale_grad_accumulation=True,
            elastic_max_batch_multiplier=1,
            cache_compiled_train_step=True,
            learner=types.SimpleNamespace(forward_fn_transformation=None),
        )
        trainer = types.SimpleNamespace(
            _config=cfg,
            config=cfg,
            _elastic_manager=mgr,
            _step_scaler=sc,
            _mesh=jax.sharding.Mesh(live, ("data", "fsdp")),
            _chunked_input=True,
            _trainer_state_specs={},
            _compiled_train_steps={},
            _pjit_train_step=lambda: "pjit_fn",
            _get_compiled_train_step_fn=mock.MagicMock(),
            _step_log=mock.MagicMock(),
            learner=types.SimpleNamespace(),
        )
        trainer.mesh = lambda: trainer._mesh

        b, n = elastic_utils.reconfigure_mesh(trainer, live)
        self.assertEqual((b, n), (1, 2))
        sc.plan_step_scaling.assert_called_once_with(
            0, num_devices=1, scale=True, max_batch_multiplier=1
        )

        elastic_utils.aot_compile(trainer)
        sc.compile_with_backoff.assert_called_once()
        _, kw = sc.compile_with_backoff.call_args
        self.assertEqual(kw["max_batch_multiplier"], 1)
        self.assertEqual(kw["base_grad_accum_steps"], 0)
        self.assertEqual(kw["num_devices"], 1)
        self.assertTrue(kw["scale"])


if __name__ == "__main__":
    absltest.main()
