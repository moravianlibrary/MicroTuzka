from __future__ import annotations

from collections import deque
from concurrent.futures import Future
import logging
import multiprocessing as mp
from multiprocessing import resource_tracker
import math
import os
from pathlib import Path
import queue
import subprocess
import sys
import threading
import time
import uuid

import numpy as np

from .decode import estimate_page_memory_bytes
from .pipeline import GpuPage
from .shared import SharedArrayOwner, attached_array, cleanup_shared_memory


_LOGGER = logging.getLogger(__name__)


def _available_cpus() -> int:
    try:
        return max(1, len(os.sched_getaffinity(0)))
    except AttributeError:
        return max(1, os.cpu_count() or 1)


def _worker_init(cv_threads: int, owner_pid: int) -> None:
    import cv2
    for name in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS'):
        os.environ[name] = '1'
    cv2.setNumThreads(int(cv_threads))

    def watch_owner():
        while os.getppid() == owner_pid:
            time.sleep(0.2)
        os._exit(0)

    threading.Thread(target=watch_owner, name='microtuzka-gpu-owner-watchdog',
                     daemon=True).start()


def _is_large(page) -> bool:
    return estimate_page_memory_bytes(page.image) >= 240 * 1024**2


class _OwnerFeed:
    def __init__(self, inbox, connection, batch_pages: int):
        self.inbox = inbox
        self.connection = connection
        self.batch_pages = max(1, int(batch_pages))
        self.held = deque()
        self.admitted = deque()
        self.outstanding = 0
        self.stopping = False

    def _receive(self, block: bool):
        while True:
            if self.held:
                return self.held.popleft()
            if self.stopping:
                return None
            try:
                message = self.inbox.get(block=block)
            except queue.Empty:
                return None
            if message is None:
                self.stopping = True
                return None
            request_id, page_id, mode, payload, options = message
            context = None
            try:
                if mode == 'path':
                    source = Path(payload)
                elif mode == 'array':
                    context = attached_array(payload)
                    source = context.__enter__()
                else:
                    raise ValueError(f'unknown GPU input mode {mode!r}')
                return request_id, GpuPage(source, page_id, options), context
            except BaseException as exc:
                _release_context(context)
                self.connection.send(('results', [(request_id, False, _error_detail(exc))]))

    def __iter__(self):
        return self

    def __next__(self):
        first = self._receive(block=self.outstanding == 0)
        if first is None:
            if self.stopping:
                raise StopIteration
            return []
        batch = [first]
        limit = min(self.batch_pages, 2) if _is_large(first[1]) else self.batch_pages
        while len(batch) < limit:
            item = self._receive(block=False)
            if item is None:
                break
            if _is_large(item[1]):
                if len(batch) >= 2:
                    self.held.appendleft(item)
                    break
                limit = min(limit, 2)
            batch.append(item)
        self.admitted.append(batch)
        self.outstanding += len(batch)
        return [page for _, page, _ in batch]

    def take_failed(self):
        failed = [item for batch in self.admitted for item in batch]
        self.admitted.clear()
        self.outstanding = 0
        return failed


def _error_detail(exc: BaseException) -> str:
    return f'{type(exc).__name__}: {exc}'


def _release_context(context) -> None:
    if context is not None:
        context.__exit__(None, None, None)


def _automatic_owners(cpu_count: int, total_vram_mib: int) -> int:
    cpu_owners = min(4, max(1, int(cpu_count) // 3))
    memory_owners = max(1, int(total_vram_mib) // 3840)
    return min(cpu_owners, memory_owners)


def _memory_defaults(total_vram_mib: int, owners: int,
                     workspace_mib: int) -> tuple[int, int]:
    total = max(1, int(total_vram_mib))
    count = max(1, int(owners))
    workspace = max(0, int(workspace_mib))
    headroom = max(256, math.ceil(total * 0.10))
    available = max(count * 64, total - count * workspace - headroom)
    memory_limit = max(64, available // count)
    memory_budget = max(64, int(memory_limit * 0.90))
    return memory_limit, memory_budget


def _device_vram_mib() -> int:
    try:
        import cupy
        if cupy.cuda.runtime.getDeviceCount() < 1:
            raise RuntimeError('no CUDA device was found')
        properties = cupy.cuda.runtime.getDeviceProperties(0)
        total_bytes = properties.get('totalGlobalMem')
        if total_bytes is None:
            total_bytes = properties.get(b'totalGlobalMem')
        if total_bytes is None or int(total_bytes) <= 0:
            raise RuntimeError('CUDA did not report total device memory')
        return math.ceil(int(total_bytes) / 1024**2)
    except Exception as exc:
        raise RuntimeError(
            'GPU mode requires the GPU extra, an NVIDIA CUDA device, and a compatible driver') from exc


def _free_vram_mib(total_vram_mib: int) -> int:
    probe = ('import cupy; '
             'print(cupy.cuda.Device(0).mem_info[0])')
    try:
        completed = subprocess.run([sys.executable, '-c', probe], capture_output=True,
                                   text=True, timeout=120, check=True)
        free = int(completed.stdout.strip().splitlines()[-1]) // 1024**2
    except Exception:
        return int(total_vram_mib)
    return max(1, min(int(total_vram_mib), free))


def _receive_loop(connection, inbox) -> None:
    try:
        while True:
            message = connection.recv()
            if message[0] == 'shutdown':
                break
            for page in message[1]:
                inbox.put(page)
    except (EOFError, OSError):
        pass
    inbox.put(None)


def _serve(engine, connection, inbox, config) -> None:
    feed = _OwnerFeed(inbox, connection, config['batch_pages'])
    while True:
        try:
            for output in engine.process_stream(
                    feed, in_flight=config['in_flight'],
                    max_in_flight_bytes=config['memory_budget_bytes']):
                batch = feed.admitted.popleft()
                feed.outstanding -= len(batch)
                for _, _, context in batch:
                    _release_context(context)
                connection.send(('results', [(request_id, True, result) for
                                             (request_id, _, _), result in zip(batch, output)]))
            return
        except Exception:
            for request_id, page, context in feed.take_failed():
                try:
                    result = engine.process_batch([page])[0]
                    response = ('results', [(request_id, True, result)])
                except Exception as exc:
                    response = ('results', [(request_id, False, _error_detail(exc))])
                finally:
                    _release_context(context)
                connection.send(response)


def _owner_main(connection, config):
    executor = None
    engine = None
    try:
        os.environ['MICROTUZKA_SHARED_MEMORY_PREFIX'] = config['shared_memory_prefix']
        for name in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS'):
            os.environ[name] = '1'
        import cv2
        cv2.setNumThreads(config['opencv_threads'])
        context = mp.get_context('spawn')
        from concurrent.futures import ProcessPoolExecutor
        executor = ProcessPoolExecutor(max_workers=config['workers'], mp_context=context,
                                       initializer=_worker_init,
                                       initargs=(config['opencv_threads'], os.getpid()))
        from .pipeline import GpuMicroTuzka
        engine = GpuMicroTuzka(
            config['detector_path'], config['recognizer_path'], config['vocab_path'],
            device='cuda', provider=config['provider'], cpu_workers=config['workers'],
            cpu_executor=executor, threads=config['threads'],
            alto_dpi=config['alto_dpi'], alto_agency=config['alto_agency'],
            alto_language=config['alto_language'],
            alto_font_family=config['alto_font_family'],
            alto_page_width_mm=config['alto_page_width_mm'],
            rec_shape_buckets=config['provider'] != 'tensorrt',
            precision=config['detector_precision'],
            trt_cache_dir=Path(config['trt_cache_dir']) / f"owner_{config['owner']}",
            gpu_mem_limit=config['gpu_memory_limit_bytes'],
            trt_workspace_bytes=config['trt_workspace_bytes'],
            memory_budget_bytes=config['memory_budget_bytes'],
            blocking_sync=config['blocking_sync'],
            rec_precision=config['recognizer_precision'])
        connection.send(('ready', True, engine.actual_provider))
        inbox = queue.Queue()
        receiver = threading.Thread(target=_receive_loop, args=(connection, inbox),
                                    name='microtuzka-gpu-owner-receiver', daemon=True)
        receiver.start()
        _serve(engine, connection, inbox, config)
    except BaseException as exc:
        try:
            connection.send(('ready', False, _error_detail(exc)))
        except Exception:
            pass
    finally:
        if engine is not None:
            try:
                engine.close()
            except Exception:
                pass
        if executor is not None:
            executor.shutdown(wait=True, cancel_futures=True)
        connection.close()


class _Request:
    __slots__ = ('request_id', 'future', 'message', 'shared', 'on_start', 'deadline')

    def __init__(self, request_id, future, message, shared, on_start):
        self.request_id = request_id
        self.future = future
        self.message = message
        self.shared = shared
        self.on_start = on_start
        self.deadline = None

    def finish(self, result=None, error: BaseException | None = None) -> None:
        if self.shared is not None:
            self.shared.release()
            self.shared = None
        if self.future.done():
            return
        if error is None:
            self.future.set_result(result)
        else:
            self.future.set_exception(error)


class GpuRunner:
    def __init__(self, settings):
        self.settings = settings
        resource_tracker.ensure_running()
        cpu_count = _available_cpus()
        self.total_vram_mib = _device_vram_mib()
        self.free_vram_mib = _free_vram_mib(self.total_vram_mib)
        if self.free_vram_mib < 0.9 * self.total_vram_mib:
            _LOGGER.warning(
                'GPU has %d MiB free of %d MiB; sizing owners and memory limits '
                'for the free memory', self.free_vram_mib, self.total_vram_mib)
        self.owners = settings.gpu_owners or _automatic_owners(
            cpu_count, self.free_vram_mib)
        self.workers_per_owner = settings.gpu_workers_per_owner or max(
            1, min(4, cpu_count // self.owners))
        self.gpu_memory_limit_mib, self.gpu_memory_budget_mib = _memory_defaults(
            self.free_vram_mib, self.owners, settings.gpu_trt_workspace_mib)
        if settings.gpu_memory_limit_mib:
            self.gpu_memory_limit_mib = settings.gpu_memory_limit_mib
        if settings.gpu_memory_budget_mib:
            self.gpu_memory_budget_mib = settings.gpu_memory_budget_mib
        else:
            self.gpu_memory_budget_mib = max(
                64, int(self.gpu_memory_limit_mib * 0.90))
        self.owner_window = max(1, settings.gpu_batch_pages * settings.gpu_in_flight * 2)
        self.api_workers = self.owners * self.owner_window
        self._shared_memory_prefix = f'mtz_{os.getpid()}_{uuid.uuid4().hex[:12]}_'
        self._parent_shared_memory_prefix = f'{self._shared_memory_prefix}parent_'
        self.context = mp.get_context('spawn')
        self.connections = []
        self.processes = []
        self.providers = []
        self.started = False
        self.startup_error = None
        self._lock = threading.Lock()
        self._start_lock = threading.Lock()
        self._pending = deque()
        self._outstanding = []
        self._alive = []
        self._readers = []
        self._closing = False
        self._request_sequence = 0
        self._timeout = settings.gpu_job_timeout_seconds

    def _config(self, owner: int) -> dict:
        return {
            'owner': owner,
            'shared_memory_prefix': f'{self._shared_memory_prefix}owner{owner}_',
            'workers': self.workers_per_owner,
            'opencv_threads': self.settings.gpu_opencv_threads,
            'detector_path': str(self.settings.model_path(self.settings.detector_model)),
            'recognizer_path': str(self.settings.model_path(self.settings.gpu_recognizer_model)),
            'vocab_path': str(self.settings.model_path(self.settings.vocab_model)),
            'provider': self.settings.gpu_provider,
            'detector_precision': self.settings.gpu_detector_precision,
            'recognizer_precision': self.settings.gpu_recognizer_precision,
            'threads': self.settings.gpu_threads,
            'trt_cache_dir': str(self.settings.gpu_trt_cache_dir),
            'gpu_memory_limit_bytes': self.gpu_memory_limit_mib * 1024**2,
            'trt_workspace_bytes': self.settings.gpu_trt_workspace_mib * 1024**2,
            'memory_budget_bytes': self.gpu_memory_budget_mib * 1024**2,
            'batch_pages': self.settings.gpu_batch_pages,
            'in_flight': self.settings.gpu_in_flight,
            'blocking_sync': self.settings.gpu_blocking_sync,
            'alto_dpi': self.settings.alto_dpi,
            'alto_agency': self.settings.alto_agency,
            'alto_language': self.settings.alto_language,
            'alto_font_family': self.settings.alto_font_family,
            'alto_page_width_mm': self.settings.alto_page_width_mm,
        }

    def warm(self) -> None:
        with self._start_lock:
            if self.started:
                failed = [index for index, alive in enumerate(self._alive) if not alive]
                if failed:
                    raise RuntimeError(f'GPU owner process exited: {failed}')
                return
            if self.startup_error:
                raise RuntimeError(self.startup_error)
            if self._closing:
                raise RuntimeError('GPU runtime is closed')
            try:
                for owner in range(self.owners):
                    parent, child = self.context.Pipe(duplex=True)
                    process = self.context.Process(target=_owner_main,
                                                   args=(child, self._config(owner)),
                                                   name=f'microtuzka-gpu-owner-{owner}')
                    process.start()
                    child.close()
                    self.connections.append(parent)
                    self.processes.append(process)
                deadline = time.monotonic() + self.settings.gpu_startup_timeout_seconds
                for index, connection in enumerate(self.connections):
                    while not connection.poll(0.5):
                        if not self.processes[index].is_alive():
                            raise RuntimeError(f'GPU owner {index} exited during startup with code {self.processes[index].exitcode}')
                        if time.monotonic() >= deadline:
                            raise TimeoutError(f'GPU owner {index} startup exceeded {self.settings.gpu_startup_timeout_seconds}s')
                    message = connection.recv()
                    if message[0] != 'ready' or not message[1]:
                        detail = message[2] if len(message) > 2 else 'owner failed to initialize'
                        raise RuntimeError(f'GPU owner {index} failed to initialize: {detail}')
                    self.providers.append(str(message[2]))
                self._outstanding = [{} for _ in range(self.owners)]
                self._alive = [True] * self.owners
                for owner in range(self.owners):
                    reader = threading.Thread(target=self._read_owner, args=(owner,),
                                              name=f'microtuzka-gpu-reader-{owner}',
                                              daemon=True)
                    reader.start()
                    self._readers.append(reader)
                self.started = True
            except BaseException as exc:
                self.startup_error = str(exc) or type(exc).__name__
                self._shutdown_processes()
                raise RuntimeError(self.startup_error) from exc

    def ready(self) -> bool:
        if self.startup_error:
            return False
        return (self.started and all(self._alive)
                and all(process.is_alive() for process in self.processes))

    def version_info(self) -> dict:
        from microtuzka import __version__
        return {
            'version': __version__,
            'detector_model': self.settings.detector_model,
            'recognizer_model': self.settings.gpu_recognizer_model,
            'device': 'gpu',
            'providers': list(self.providers),
        }

    @staticmethod
    def _request_input(image, name_prefix=None):
        if isinstance(image, (str, Path)):
            return ('path', str(image)), None
        if isinstance(image, np.ndarray):
            owner = SharedArrayOwner.copy_from(image, name_prefix=name_prefix)
            ref = owner.ref
            return ('array', ref), owner
        raise TypeError(f'GPU input must be a path or NumPy array, got {type(image).__name__}')

    def submit(self, image, *, page_id: str | None = None, options: dict | None = None,
               on_start=None) -> Future:
        self.warm()
        (mode, payload), shared = self._request_input(
            image, name_prefix=self._parent_shared_memory_prefix)
        selected_id = page_id or (Path(payload).name if mode == 'path' else 'page')
        future = Future()
        with self._lock:
            if self._closing:
                if shared is not None:
                    shared.release()
                raise RuntimeError('GPU runtime is shutting down')
            self._request_sequence += 1
            request_id = self._request_sequence
            message = (request_id, str(selected_id), mode, payload, dict(options or {}))
            self._pending.append(_Request(request_id, future, message, shared, on_start))
            started, failed = self._dispatch_locked()
        self._notify(started, failed)
        return future

    def process(self, image, *, page_id: str | None = None, **options) -> dict:
        return self.submit(image, page_id=page_id, options=options).result()

    def _dispatch_locked(self):
        started = []
        failed = []
        while self._pending:
            loads = {owner: len(self._outstanding[owner]) for owner in range(self.owners)
                     if self._alive[owner]}
            if not loads:
                failed.extend((request, RuntimeError('no GPU owner process is running'))
                              for request in self._pending)
                self._pending.clear()
                break
            assigned = {owner: [] for owner in loads}
            while self._pending:
                owner = min(loads, key=loads.get)
                if loads[owner] >= self.owner_window:
                    break
                assigned[owner].append(self._pending.popleft())
                loads[owner] += 1
            if not any(assigned.values()):
                break
            for owner, requests in assigned.items():
                if not requests:
                    continue
                try:
                    self.connections[owner].send(
                        ('pages', [request.message for request in requests]))
                except (EOFError, BrokenPipeError, OSError):
                    self._alive[owner] = False
                    self._pending.extendleft(reversed(requests))
                    continue
                deadline = time.monotonic() + self._timeout
                for request in requests:
                    request.deadline = deadline
                    self._outstanding[owner][request.request_id] = request
                started.extend(requests)
        return started, failed

    @staticmethod
    def _notify(started, failed) -> None:
        for request in started:
            if request.on_start is not None:
                request.on_start()
        for request, error in failed:
            request.finish(error=error)

    def _read_owner(self, owner: int) -> None:
        connection = self.connections[owner]
        process = self.processes[owner]
        while True:
            try:
                response = connection.recv() if connection.poll(0.5) else None
            except (EOFError, OSError):
                break
            if response is None:
                if not process.is_alive():
                    break
                now = time.monotonic()
                with self._lock:
                    expired = [request for request in self._outstanding[owner].values()
                               if request.deadline <= now]
                    for request in expired:
                        del self._outstanding[owner][request.request_id]
                    started, failed = self._dispatch_locked() if expired else ([], [])
                for request in expired:
                    request.finish(error=TimeoutError(
                        f'GPU owner {owner} exceeded the {self._timeout}s job timeout'))
                self._notify(started, failed)
                continue
            with self._lock:
                finished = [(self._outstanding[owner].pop(request_id, None), ok, value)
                            for request_id, ok, value in response[1]]
                started, failed = self._dispatch_locked()
            for request, ok, value in finished:
                if request is None:
                    continue
                if ok:
                    request.finish(value)
                else:
                    request.finish(error=RuntimeError(f'GPU owner {owner} failed the page: {value}'))
            self._notify(started, failed)
        process.join(timeout=1)
        time.sleep(0.5)
        cleanup_shared_memory(f'{self._shared_memory_prefix}owner{owner}_')
        with self._lock:
            self._alive[owner] = False
            lost = list(self._outstanding[owner].values())
            self._outstanding[owner].clear()
            closing = self._closing
            started, failed = self._dispatch_locked()
        if closing:
            error = RuntimeError('GPU runtime is shutting down')
        else:
            error = RuntimeError(f'GPU owner {owner} process exited with code {process.exitcode}')
        for request in lost:
            request.finish(error=error)
        self._notify(started, failed)

    def _shutdown_processes(self) -> None:
        with self._lock:
            self._closing = True
            pending = list(self._pending)
            self._pending.clear()
        for request in pending:
            request.finish(error=RuntimeError('GPU runtime is shutting down'))
        for connection, process in zip(self.connections, self.processes):
            if process.is_alive():
                try:
                    connection.send(('shutdown',))
                except (EOFError, BrokenPipeError, OSError):
                    pass
        for process in self.processes:
            process.join(timeout=30)
        for process in self.processes:
            if process.is_alive():
                process.terminate()
                process.join(timeout=5)
        for owner in range(len(self.processes)):
            cleanup_shared_memory(f'{self._shared_memory_prefix}owner{owner}_')
        for reader in self._readers:
            reader.join(timeout=5)
        for connection in self.connections:
            connection.close()
        with self._lock:
            requests = list(self._pending)
            self._pending.clear()
            for outstanding in self._outstanding:
                requests.extend(outstanding.values())
                outstanding.clear()
        for request in requests:
            request.finish(error=RuntimeError('GPU runtime is shutting down'))
        cleanup_shared_memory(self._shared_memory_prefix)
        self._readers.clear()
        self.processes.clear()
        self.connections.clear()
        self.providers.clear()
        self.started = False

    def close(self) -> None:
        self._shutdown_processes()
