"""Lazy authentication and a materialized job list for the monitor and selectors."""

from __future__ import annotations

from collections.abc import Iterable
from typing import TYPE_CHECKING, Any

from huggingface_hub import HfApi, JobInfo

if TYPE_CHECKING:
    from huggingface_hub import JobHardwareInfo


class JobsClient:
    """Thin synchronous wrapper. Callers handle concurrency (top) or exec (logs)."""

    def __init__(self, token: str | None = None, namespace: str | None = None) -> None:
        self._api = HfApi(token=token)
        self._token = token
        self._namespace = namespace

    @property
    def namespace(self) -> str:
        """Lazily resolved via whoami(), cached. Deferred so auth/network errors
        become command-time errors, not import-time crashes."""
        if self._namespace is None:
            info = self._api.whoami()
            self._namespace = info["name"]
        return self._namespace

    @property
    def token(self) -> str | None:
        """The token passed at construction (None = use cached auth). For propagating
        to native `hf jobs` subprocess calls (drill from top)."""
        return self._token

    def list_jobs(self) -> list[JobInfo]:
        # HfApi.list_jobs is a lazy paginating GENERATOR. Materialize it here: callers
        # store the result in shared monitor state and iterate it from multiple threads,
        # and past page 1 (>100 jobs) the generator does HTTP mid-iteration —
        # concurrent iteration raises "ValueError: generator already executing".
        return list(self._api.list_jobs(namespace=self.namespace))

    def fetch_logs(self, job_id: str, *, follow: bool, tail: int | None = None) -> Iterable[str]:
        return self._api.fetch_job_logs(
            job_id=job_id, namespace=self.namespace, follow=follow, tail=tail
        )

    def fetch_metrics(self, job_id: str) -> Iterable[dict[str, Any]]:
        """Follow the job metrics stream until it closes."""
        return self._api.fetch_job_metrics(job_id=job_id, namespace=self.namespace, follow=True)

    def hardware_pricing(self) -> dict[str, JobHardwareInfo]:
        return {hw.name: hw for hw in self._api.list_jobs_hardware()}


def get_client(*, namespace: str | None, token: str | None) -> JobsClient:
    from hf_jobsx.fake import fake_client, is_fake_enabled

    if is_fake_enabled():
        return fake_client(token=token, namespace=namespace)
    return JobsClient(token=token, namespace=namespace)
