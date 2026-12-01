# Copyright © 2025 Apple Inc.

"""Tests elastic_utils."""

import os
import tempfile
import types
from collections.abc import Iterable
from typing import Optional
from unittest import mock

import jax
import numpy as np
from absl.testing import absltest
from jax import numpy as jnp
from jax.sharding import PartitionSpec

# Ensure 8 simulated CPU devices for 8-slice degraded tests without requiring XLA_FLAGS.
if "xla_force_host_platform_device_count" not in os.environ.get("XLA_FLAGS", ""):
    try:
        jax.config.update("jax_num_cpu_devices", 8)
    except RuntimeError:
        pass

from axlearn.common import elastic_utils, layers, learner, optimizers, param_init
from axlearn.common.base_model import BaseModel
from axlearn.common.config import REQUIRED, Required, config_class, config_for_function
from axlearn.common.evaler import SpmdEvaler
from axlearn.common.input_base import Input
from axlearn.common.input_dispatch import SpmdInputDispatcher
from axlearn.common.module import Module
from axlearn.common.trainer import SpmdTrainer
from axlearn.common.utils import NestedTensor


class _DummyNumpyInput(Input):
    """Lightweight host-local numpy input compatible with SpmdInputDispatcher."""

    @config_class
    class Config(Input.Config):
        is_training: Required[bool] = REQUIRED
        num_batches: int = 2
        feature_dim: int = 4

    def dataset(self) -> Iterable[NestedTensor]:
        cfg = self.config
        batch_size = self.input_dispatcher.feed_logical_batch_size
        for i in range(cfg.num_batches):
            x = np.full((batch_size, cfg.feature_dim), float(i + 1), dtype=np.float32)
            yield {"x": x}


class _DummyModel(BaseModel):
    """Minimal linear model for CPU SpmdTrainer elastic tests."""

    @config_class
    class Config(BaseModel.Config):
        feature_dim: int = 4

    def __init__(self, cfg: Config, *, parent: Optional[Module]):
        super().__init__(cfg, parent=parent)
        self._add_child(
            "fc",
            layers.Linear.default_config().set(
                input_dim=cfg.feature_dim,
                output_dim=cfg.feature_dim,
                bias=True,
                param_partition_spec=(None, "fsdp"),
            ),
        )

    # pylint: disable-next=arguments-differ
    def forward(self, input_batch: NestedTensor):
        pred = self.fc(input_batch["x"])
        loss = jnp.mean(pred**2)
        self.add_summary("loss", loss)
        return loss, {}


class _FakeElasticManager:
    """Fake Pathways Manager supporting 7-of-8 degraded start and scale-up."""

    def __init__(self, slice_to_devices: dict[int, list[jax.Device]], active: set[int]):
        self.slice_to_devices = slice_to_devices
        self.active_slice_indices = frozenset(active)

    @property
    def total_slice_count(self) -> int:
        return len(self.slice_to_devices)

    @property
    def active_slice_count(self) -> int:
        return len(self.active_slice_indices)

    @property
    def active_devices(self) -> list[jax.Device]:
        return [d for i in sorted(self.active_slice_indices) for d in self.slice_to_devices[i]]

    @property
    def default_device(self) -> jax.Device:
        return self.slice_to_devices[min(self.active_slice_indices)][0]

    def plan_step_scaling(self, base_grad_accum_steps: int = 0, *, num_devices: int, scale: bool):
        del scale
        slices = max(1, num_devices // len(self.slice_to_devices[0]))
        return (1, base_grad_accum_steps, slices)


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

    def test_spmd_trainer_degraded_cold_start_and_scale_up_eval(self):
        devices = jax.devices()
        if len(devices) < 8 or len(devices) % 8 != 0:
            self.skipTest(f"Requires a multiple of 8 devices, got {len(devices)}.")
        per_slice = len(devices) // 8
        slice_to_devices = {i: devices[i * per_slice : (i + 1) * per_slice] for i in range(8)}
        fake_mgr = _FakeElasticManager(slice_to_devices, active=set(range(7)))

        def _make_input():
            return _DummyNumpyInput.default_config().set(
                num_batches=2,
                input_dispatcher=SpmdInputDispatcher.default_config().set(
                    global_logical_batch_size=len(devices),
                    partition_spec=PartitionSpec(("data", "fsdp")),
                ),
            )

        with tempfile.TemporaryDirectory() as tmp_dir:
            cfg = SpmdTrainer.default_config().set(
                name="elastic_trainer",
                dir=tmp_dir,
                mesh_axis_names=("data", "fsdp"),
                mesh_shape=(-1, per_slice),
                batch_axis_names=("data", "fsdp"),
                elastic_enabled=True,
                elastic_min_slice_count=4,
                elastic_init_min_slice_count=-1,
                elastic_init_timeout_secs=180,
                model=_DummyModel.default_config().set(
                    dtype=jnp.float32,
                    param_init=param_init.DefaultInitializer.default_config(),
                ),
                input=_make_input(),
                learner=learner.Learner.default_config().set(
                    optimizer=config_for_function(optimizers.sgd_optimizer).set(
                        learning_rate=0.1,
                        decouple_weight_decay=True,
                        momentum=0.0,
                        weight_decay=0.0,
                    ),
                ),
                evalers=dict(
                    eval_dummy=SpmdEvaler.default_config().set(input=_make_input()),
                ),
                max_step=2,
            )

            # 1. Cold start on 7-of-8 slices succeeds despite power-of-two eval batch.
            with mock.patch.object(elastic_utils, "create_manager", return_value=fake_mgr):
                trainer: SpmdTrainer = cfg.instantiate(parent=None)
            self.assertEqual(trainer._mesh.size, 7 * per_slice)
            self.assertTrue(elastic_utils.is_degraded(trainer))
            self.assertIn("eval_dummy", trainer._evalers)

            # 2. While degraded (7/8), _run_eval skips eval and returns None per evaler.
            with trainer.mesh():
                trainer.init(jax.random.PRNGKey(0))
                trainer._step = 1
                with mock.patch.object(
                    trainer._evalers["eval_dummy"],
                    "eval_step",
                    wraps=trainer._evalers["eval_dummy"].eval_step,
                ) as mock_eval_step:
                    degraded_summaries = trainer._run_eval(force_runs={"eval_dummy"})
                self.assertEqual(degraded_summaries, {"eval_dummy": None})
                mock_eval_step.assert_not_called()

            # 3. After scale-up to 8/8 slices, _run_eval executes eval and returns summaries.
            fake_mgr.active_slice_indices = frozenset(range(8))
            elastic_utils.reconfigure_mesh(trainer, fake_mgr.active_devices)
            self.assertEqual(trainer._mesh.size, 8 * per_slice)
            self.assertFalse(elastic_utils.is_degraded(trainer))
            with trainer.mesh():
                trainer.init(jax.random.PRNGKey(0))
                trainer._step = 2
                full_summaries = trainer._run_eval(force_runs={"eval_dummy"})
            self.assertIsNotNone(full_summaries["eval_dummy"])
            self.assertIn("loss", full_summaries["eval_dummy"])


if __name__ == "__main__":
    absltest.main()
