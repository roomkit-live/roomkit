"""Tests for PyroscopeProfiler."""

from __future__ import annotations

from unittest.mock import MagicMock, patch

import pytest

from roomkit.telemetry.pyroscope import PyroscopeProfiler


class TestPyroscopeProfiler:
    def test_init_defaults(self):
        module = MagicMock()
        with patch.dict("sys.modules", {"pyroscope": module}):
            profiler = PyroscopeProfiler()
            module.configure.assert_not_called()
            profiler.start()
            settings = module.configure.call_args.kwargs
            assert settings["application_name"] == "roomkit"
            assert settings["server_address"] == "http://localhost:4040"
            assert settings["sample_rate"] == 100

    def test_stop_then_restart(self):
        module = MagicMock()
        with patch.dict("sys.modules", {"pyroscope": module}):
            profiler = PyroscopeProfiler()
            profiler.start()
            profiler.stop()
            profiler.stop()
            module.shutdown.assert_called_once()
            profiler.start()
            assert module.configure.call_count == 2

    def test_start_without_pyroscope_raises(self):
        profiler = PyroscopeProfiler()
        with (
            patch.dict("sys.modules", {"pyroscope": None}),
            pytest.raises(ImportError, match="pyroscope-io"),
        ):
            profiler.start()

    def test_start_calls_configure(self):
        """start() calls pyroscope.configure with expected args."""
        mock_mod = MagicMock()
        with patch.dict("sys.modules", {"pyroscope": mock_mod}):
            profiler = PyroscopeProfiler(
                application_name="test-app",
                server_address="http://localhost:4040",
                sample_rate=200,
                tags={"env": "test"},
            )
            profiler.start()

            mock_mod.configure.assert_called_once()
            call_kwargs = mock_mod.configure.call_args[1]
            assert call_kwargs["application_name"] == "test-app"
            assert call_kwargs["server_address"] == "http://localhost:4040"
            assert call_kwargs["sample_rate"] == 200
            assert call_kwargs["tags"] == {"env": "test"}

    def test_start_idempotent(self):
        """Calling start() twice doesn't reconfigure."""
        mock_mod = MagicMock()
        with patch.dict("sys.modules", {"pyroscope": mock_mod}):
            profiler = PyroscopeProfiler()
            profiler.start()
            profiler.start()  # second call should be no-op
            assert mock_mod.configure.call_count == 1

    def test_stop_without_start(self):
        """stop() without start() is a no-op."""
        profiler = PyroscopeProfiler()
        profiler.stop()  # should not raise

    def test_tag_without_start(self):
        """tag() without start() just yields (no-op)."""
        profiler = PyroscopeProfiler()
        with profiler.tag(room_id="room-1"):
            pass  # should not raise

    def test_tag_session_without_start(self):
        """tag_session() without start() just yields (no-op)."""
        profiler = PyroscopeProfiler()
        with profiler.tag_session(room_id="room-1", session_id="sess-1"):
            pass  # should not raise

    def test_tag_session_builds_tags(self):
        """tag_session passes well-known keys to tag()."""
        mock_mod = MagicMock()
        with patch.dict("sys.modules", {"pyroscope": mock_mod}):
            profiler = PyroscopeProfiler()
            profiler.start()

            with profiler.tag_session(
                room_id="room-1",
                session_id="sess-1",
                backend="sip",
            ):
                mock_mod.tag_wrapper.assert_called_once_with(
                    {"room_id": "room-1", "session_id": "sess-1", "backend": "sip"}
                )

    def test_grafana_cloud_config(self):
        """Auth params are passed to configure for Grafana Cloud."""
        mock_mod = MagicMock()
        with patch.dict("sys.modules", {"pyroscope": mock_mod}):
            profiler = PyroscopeProfiler(
                server_address="https://profiles-prod.grafana.net",
                basic_auth_username="12345",
                basic_auth_password="token-abc",
                tenant_id="my-tenant",
            )
            profiler.start()

            call_kwargs = mock_mod.configure.call_args[1]
            assert call_kwargs["basic_auth_username"] == "12345"
            assert call_kwargs["basic_auth_password"] == "token-abc"
            assert call_kwargs["tenant_id"] == "my-tenant"


class _CurrentPyroscope:
    """pyroscope-io 1.x: ``configure`` no longer takes ``detect_subprocesses``."""

    def __init__(self) -> None:
        self.calls: list[dict[str, object]] = []

    def configure(
        self,
        application_name: str | None = None,
        server_address: str = "http://localhost:4040",
        sample_rate: int = 100,
        oncpu: bool = True,
        gil_only: bool = True,
        tags: dict[str, str] | None = None,
    ) -> None:
        self.calls.append(
            {
                "application_name": application_name,
                "server_address": server_address,
                "sample_rate": sample_rate,
                "oncpu": oncpu,
                "gil_only": gil_only,
                "tags": tags,
            }
        )


class TestPyroscopeVersions:
    """RMK-353: pyroscope-io 1.2 refused ``detect_subprocesses`` with a TypeError."""

    def test_start_works_with_a_configure_without_detect_subprocesses(self):
        fake = _CurrentPyroscope()
        with patch.dict("sys.modules", {"pyroscope": fake}):
            profiler = PyroscopeProfiler(application_name="app")
            profiler.start()

        assert fake.calls[0]["application_name"] == "app"

    def test_asking_for_subprocesses_on_a_version_without_them_warns(self, caplog):
        fake = _CurrentPyroscope()
        with patch.dict("sys.modules", {"pyroscope": fake}):
            profiler = PyroscopeProfiler(detect_subprocesses=True)
            with caplog.at_level("WARNING", logger="roomkit.telemetry.pyroscope"):
                profiler.start()

        assert len(fake.calls) == 1
        assert "detect_subprocesses" in caplog.text

    def test_a_version_that_takes_it_still_receives_it(self):
        mock_mod = MagicMock()

        def configure(*, detect_subprocesses: bool = False, **kwargs: object) -> None:
            mock_mod.received = detect_subprocesses

        mock_mod.configure = configure
        with patch.dict("sys.modules", {"pyroscope": mock_mod}):
            PyroscopeProfiler(detect_subprocesses=True).start()

        assert mock_mod.received is True
