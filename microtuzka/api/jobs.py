from __future__ import annotations

from concurrent.futures import Future
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from pathlib import Path
import threading
import uuid

from microtuzka.formats import formatted_result
from microtuzka.config import Settings


def _now() -> datetime:
    return datetime.now(timezone.utc)


class QueueFullError(Exception):
    pass


class JobManager:
    def __init__(self, runtime, settings: Settings,
                 result_ttl_seconds: int = 3600):
        self.runtime = runtime
        self.settings = settings
        self.result_ttl = timedelta(seconds=result_ttl_seconds)
        self.worker_count = int(getattr(runtime, "api_workers", settings.workers))
        self.lock = threading.Lock()
        self._streaming = (settings.device == "gpu" and
                           callable(getattr(runtime, "submit", None)))
        self.executor = (None if self._streaming else
                         ThreadPoolExecutor(max_workers=self.worker_count,
                                            thread_name_prefix="microtuzka"))
        self.jobs: dict[str, dict] = {}
        self.max_active = self.worker_count + settings.queue_size
        self.max_retained_jobs = settings.max_retained_jobs
        self.sync_active = 0

    def close(self) -> None:
        if self.executor is not None:
            self.executor.shutdown(wait=True, cancel_futures=True)

    def _evict_finished_locked(self) -> None:
        finished = sorted(
            ((job["finished_at"], job_id) for job_id, job in self.jobs.items()
             if job["status"] in {"done", "failed"}),
            key=lambda item: item[0],
        )
        for _, job_id in finished[:max(0, len(finished) - self.max_retained_jobs)]:
            del self.jobs[job_id]

    def cleanup(self) -> None:
        cutoff = _now() - self.result_ttl
        with self.lock:
            expired = [job_id for job_id, job in self.jobs.items()
                       if job["status"] in {"done", "failed"} and job["finished_at"] < cutoff]
            for job_id in expired:
                del self.jobs[job_id]
            self._evict_finished_locked()

    def submit(self, image, filename: str, options: dict,
               cleanup_upload: bool = False, fmt: str = "alto") -> str:
        self.cleanup()
        now = _now()
        with self.lock:
            active = sum(job["status"] in {"queued", "running"}
                         for job in self.jobs.values())
            if active + self.sync_active >= self.max_active:
                raise QueueFullError("job queue is full")
            job_id = uuid.uuid4().hex
            self.jobs[job_id] = {
                "job_id": job_id,
                "status": "queued",
                "created_at": now,
                "started_at": None,
                "finished_at": None,
                "page_id": filename,
                "fmt": fmt,
                "mean_conf": None,
                "n_lines": None,
                "error": None,
                "result": None,
                "image": image,
                "options": dict(options),
            }
            if not self._streaming:
                self.executor.submit(self._run, job_id)
                return job_id
        try:
            future = self.runtime.submit(image, page_id=filename, options=options,
                                         on_start=lambda: self._started(job_id))
        except BaseException:
            with self.lock:
                self.jobs.pop(job_id, None)
            raise
        future.add_done_callback(
            lambda done: self._streamed(job_id, done, image if cleanup_upload else None))
        return job_id

    def submit_sync(self, image, filename: str, options: dict) -> Future:
        self.cleanup()
        with self.lock:
            active = sum(job["status"] in {"queued", "running"}
                         for job in self.jobs.values())
            if active + self.sync_active >= self.max_active:
                raise QueueFullError("job queue is full")
            self.sync_active += 1
        try:
            if self._streaming:
                future = self.runtime.submit(image, page_id=filename, options=options)
            else:
                future = self.executor.submit(self.runtime.process, image,
                                              page_id=filename, **options)
        except BaseException:
            with self.lock:
                self.sync_active -= 1
            raise

        def release(_future: Future) -> None:
            with self.lock:
                self.sync_active -= 1

        future.add_done_callback(release)
        return future

    def _started(self, job_id: str) -> None:
        with self.lock:
            job = self.jobs.get(job_id)
            if job is not None and job["status"] == "queued":
                job["status"] = "running"
                job["started_at"] = _now()

    def _streamed(self, job_id: str, future: Future, upload: Path | None) -> None:
        if upload is not None:
            try:
                Path(upload).unlink(missing_ok=True)
            except OSError:
                pass
        error = future.exception()
        if error is None:
            self._finish(job_id, future.result(), None)
        else:
            self._finish(job_id, None, str(error) or type(error).__name__)

    def _finish(self, job_id: str, result, error: str | None) -> None:
        with self.lock:
            job = self.jobs.get(job_id)
            if job is None:
                return
            if job["started_at"] is None:
                job["started_at"] = _now()
            job["image"] = None
            job["result"] = result
            if result is not None and error is None:
                confidences = [float(line["conf"]) for block in result.get("blocks", [])
                               for line in block.get("lines", [])]
                job["n_lines"] = len(confidences)
                job["mean_conf"] = (round(sum(confidences) / len(confidences), 4)
                                    if confidences else 0.0)
            job["error"] = error
            job["status"] = "failed" if error else "done"
            job["finished_at"] = _now()
            self._evict_finished_locked()

    def _run(self, job_id: str) -> None:
        with self.lock:
            job = self.jobs.get(job_id)
            if job is None:
                return
            job["status"] = "running"
            job["started_at"] = _now()
            image = job["image"]
            filename = job["page_id"]
            options = job["options"]
        try:
            result = self.runtime.process(image, page_id=filename, **options)
            error = None
        except Exception as exc:
            result = None
            error = str(exc) or type(exc).__name__
        self._finish(job_id, result, error)

    def status(self, job_id: str) -> dict | None:
        self.cleanup()
        with self.lock:
            job = self.jobs.get(job_id)
            if job is None:
                return None
            return {key: value.isoformat() if isinstance(value, datetime) else value
                    for key, value in job.items()
                    if key not in {"image", "options", "result"}}

    def output(self, job_id: str, selected_format: str | None = None):
        self.cleanup()
        with self.lock:
            job = self.jobs.get(job_id)
            if job is None:
                return "missing", None, None
            if job["status"] in {"queued", "running"}:
                return job["status"], None, None
            if job["status"] == "failed":
                return "failed", job["error"], None
            result = job["result"]
            fmt = selected_format or ("alto" if job["fmt"] == "multi" else job["fmt"])
        return "done", formatted_result(result, fmt), fmt
