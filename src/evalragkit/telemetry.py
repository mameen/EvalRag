"""Optional MLflow telemetry for EvalRag pipeline stages."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from time import perf_counter
from typing import Any


class MLflowTelemetry:
    """Log experiment runs and stage timings to MLflow.

    MLflow is imported lazily, so the core package remains usable without the
    optional ``mlflow`` dependency. The telemetry layer records counts and
    durations, not document text, queries, answers, or credentials.
    """

    def __init__(self, experiment_name: str = "EvalRag", tracking_uri: str | None = None):
        try:
            import mlflow
        except ImportError as exc:
            raise RuntimeError("MLflow telemetry requires: pip install evalragkit[mlflow]") from exc
        self._mlflow = mlflow
        if tracking_uri:
            mlflow.set_tracking_uri(tracking_uri)
        mlflow.set_experiment(experiment_name)

    @contextmanager
    def run(self, name: str, params: dict[str, Any] | None = None) -> Iterator[None]:
        with self._mlflow.start_run(run_name=name):
            if params:
                self._mlflow.log_params({key: str(value)[:250] for key, value in params.items()})
            yield

    @contextmanager
    def step(self, name: str, attributes: dict[str, Any] | None = None) -> Iterator[None]:
        started = perf_counter()
        run_context = self._mlflow.start_run(run_name=f"step:{name}", nested=True) if not self._mlflow.active_run() else None
        if run_context:
            run_context.__enter__()
        span = getattr(self._mlflow, "start_span", None)
        try:
            if span:
                with span(name=name) as active_span:
                    if attributes and hasattr(active_span, "set_attributes"):
                        active_span.set_attributes({key: str(value)[:250] for key, value in attributes.items()})
                    yield
            else:
                yield
            self._mlflow.log_metric(f"step_seconds.{name}", perf_counter() - started)
        finally:
            if run_context:
                run_context.__exit__(None, None, None)

    def metric(self, name: str, value: float) -> None:
        self._mlflow.log_metric(name, value)
