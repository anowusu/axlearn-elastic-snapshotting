# Copyright © 2025 Apple Inc.

"""Tests elastic_utils."""

import types
from unittest import mock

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


if __name__ == "__main__":
    absltest.main()
