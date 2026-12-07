from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
import ctypes
from multiprocessing import shared_memory
import os
import secrets
import threading

import numpy as np


def _shared_memory_name(prefix: str | None = None) -> str:
    selected = prefix or os.environ.get("MICROTUZKA_SHARED_MEMORY_PREFIX")
    if selected is None:
        selected = f"mtz_{os.getpid()}_"
    return f"{selected}{secrets.token_hex(10)}"


def cleanup_shared_memory(prefix: str) -> None:
    try:
        names = os.listdir("/dev/shm")
    except OSError:
        return
    for name in names:
        if not name.startswith(prefix):
            continue
        try:
            segment = shared_memory.SharedMemory(name=name, create=False)
        except FileNotFoundError:
            continue
        except (ValueError, OSError):
            try:
                os.unlink(os.path.join("/dev/shm", name))
            except OSError:
                pass
            continue
        try:
            segment.unlink()
        except FileNotFoundError:
            pass
        finally:
            segment.close()


@dataclass(frozen=True)
class ArrayRef:
    name: str
    shape: tuple[int, ...]
    dtype: str

    @classmethod
    def from_array(cls, name: str, array: np.ndarray) -> "ArrayRef":
        return cls(name, tuple(map(int, array.shape)), np.dtype(array.dtype).str)


@dataclass(frozen=True)
class BundleRef:
    name: str
    fields: tuple[tuple[str, tuple[int, ...], str, int], ...]
    size: int


class SharedArrayOwner:
    def __init__(self, shape: tuple[int, ...], dtype: np.dtype | str,
                 name_prefix: str | None = None):
        self.shape = tuple(map(int, shape))
        self.dtype = np.dtype(dtype)
        self.nbytes = max(1, int(np.prod(self.shape, dtype=np.int64)) * self.dtype.itemsize)
        self._shm = shared_memory.SharedMemory(
            name=_shared_memory_name(name_prefix), create=True, size=self.nbytes)
        self.array = np.ndarray(self.shape, dtype=self.dtype, buffer=self._shm.buf)
        self.ref = ArrayRef.from_array(self._shm.name, self.array)
        self._released = False
        self._host_registered = False
        self._pending_event = None
        self._device_source = None

    @classmethod
    def copy_from(cls, value: np.ndarray,
                  name_prefix: str | None = None) -> "SharedArrayOwner":
        source = np.asarray(value)
        owner = cls(source.shape, source.dtype, name_prefix)
        np.copyto(owner.array, source, casting="no")
        return owner

    def copy_from_device_async(self, value, cp, stream) -> None:
        if tuple(map(int, value.shape)) != self.shape or np.dtype(value.dtype) != self.dtype:
            raise ValueError("device array shape and dtype must match shared output")
        if not self.array.size:
            return
        source = cp.ascontiguousarray(value)
        runtime = cp.cuda.runtime
        try:
            runtime.hostRegister(int(self.array.ctypes.data), self.nbytes, 0)
            self._host_registered = True
            self._device_source = source
            runtime.memcpyAsync(int(self.array.ctypes.data), int(source.data.ptr),
                                self.nbytes, runtime.memcpyDeviceToHost,
                                int(stream.ptr))
        except Exception:
            if self._host_registered:
                runtime.hostUnregister(int(self.array.ctypes.data))
                self._host_registered = False
            cp.asnumpy(source, out=self.array, stream=stream, blocking=True)

    def set_pending_event(self, event) -> None:
        self._pending_event = event

    def release(self) -> None:
        if self._released:
            return
        if self._pending_event is not None:
            try:
                if not self._pending_event.done:
                    self._pending_event.synchronize()
            except Exception:
                pass
            self._pending_event = None
        self._device_source = None
        if self._host_registered:
            try:
                import cupy
                cupy.cuda.runtime.hostUnregister(int(self.array.ctypes.data))
            finally:
                self._host_registered = False
        self.array = None
        self._shm.close()
        self._shm.unlink()
        self._released = True

    def __enter__(self) -> "SharedArrayOwner":
        return self

    def __exit__(self, exc_type, exc_value, traceback) -> None:
        self.release()

    def __del__(self):
        try:
            self.release()
        except Exception:
            pass


class _SharedArraySlot:
    def __init__(self, nbytes: int, dtype: np.dtype, name_prefix: str | None = None):
        self.shm = shared_memory.SharedMemory(
            name=_shared_memory_name(name_prefix), create=True,
            size=max(1, int(nbytes)))
        self.capacity = max(1, int(nbytes))
        self.dtype = np.dtype(dtype)
        self.address = ctypes.addressof(ctypes.c_char.from_buffer(self.shm.buf))
        self.busy = False
        self.host_registered = False


class PooledArrayOwner:
    def __init__(self, pool: "SharedArrayPool", slot: _SharedArraySlot,
                 shape: tuple[int, ...], dtype: np.dtype):
        self._pool = pool
        self._slot = slot
        self.shape = tuple(map(int, shape))
        self.dtype = np.dtype(dtype)
        self.nbytes = max(1, int(np.prod(self.shape, dtype=np.int64)) * self.dtype.itemsize)
        self.array = np.ndarray(self.shape, dtype=self.dtype, buffer=slot.shm.buf)
        self.ref = ArrayRef.from_array(slot.shm.name, self.array)
        self._pending_event = None
        self._device_source = None
        self._released = False

    @classmethod
    def copy_from(cls, pool: "SharedArrayPool", value: np.ndarray):
        source = np.asarray(value)
        owner = pool.allocate(source.shape, source.dtype)
        np.copyto(owner.array, source, casting="no")
        return owner

    def copy_from_device_async(self, value, cp, stream) -> None:
        if tuple(map(int, value.shape)) != self.shape or np.dtype(value.dtype) != self.dtype:
            raise ValueError("device array shape and dtype must match shared output")
        if not self.array.size:
            return
        source = cp.ascontiguousarray(value)
        runtime = cp.cuda.runtime
        try:
            if not self._slot.host_registered:
                runtime.hostRegister(int(self.array.ctypes.data), self._slot.capacity, 0)
                self._slot.host_registered = True
            self._device_source = source
            runtime.memcpyAsync(int(self.array.ctypes.data), int(source.data.ptr),
                                self.nbytes, runtime.memcpyDeviceToHost,
                                int(stream.ptr))
        except Exception:
            if self._slot.host_registered:
                runtime.hostUnregister(int(self.array.ctypes.data))
                self._slot.host_registered = False
            cp.asnumpy(source, out=self.array, stream=stream, blocking=True)

    def copy_from_device_async_at(self, value, cp, stream, offset: int) -> None:
        source = cp.ascontiguousarray(value)
        offset = int(offset)
        size = int(source.nbytes)
        if offset < 0 or offset + size > self.nbytes:
            raise ValueError("device copy does not fit in the shared output")
        runtime = cp.cuda.runtime
        try:
            if not self._slot.host_registered:
                runtime.hostRegister(int(self.array.ctypes.data), self._slot.capacity, 0)
                self._slot.host_registered = True
            self._device_source = (self._device_source, source)
            runtime.memcpyAsync(int(self.array.ctypes.data) + offset,
                                int(source.data.ptr), size,
                                runtime.memcpyDeviceToHost, int(stream.ptr))
        except Exception:
            if self._slot.host_registered:
                runtime.hostUnregister(int(self.array.ctypes.data))
                self._slot.host_registered = False
            stream.synchronize()
            np.copyto(self.array[offset:offset + size], cp.asnumpy(source).reshape(-1),
                      casting="no")

    def set_pending_event(self, event) -> None:
        self._pending_event = event

    def release(self) -> None:
        if self._released:
            return
        if self._pending_event is not None:
            try:
                if not self._pending_event.done:
                    self._pending_event.synchronize()
            except Exception:
                pass
            self._pending_event = None
        self._device_source = None
        self.array = None
        self._released = True
        self._pool._release(self._slot)

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        self.release()

    def __del__(self):
        try:
            self.release()
        except Exception:
            pass


class SharedArrayPool:
    def __init__(self, name_prefix: str | None = None):
        self._slots: list[_SharedArraySlot] = []
        self._lock = threading.Lock()
        self._closed = False
        self._name_prefix = name_prefix

    def allocate(self, shape: tuple[int, ...], dtype: np.dtype | str):
        shape = tuple(map(int, shape))
        dtype = np.dtype(dtype)
        nbytes = max(1, int(np.prod(shape, dtype=np.int64)) * dtype.itemsize)
        with self._lock:
            if self._closed:
                raise RuntimeError("shared array pool is closed")
            slot = next((item for item in self._slots
                         if not item.busy and item.dtype == dtype and
                         item.capacity >= nbytes), None)
            if slot is None:
                replace = next((item for item in self._slots
                                if not item.busy and item.dtype == dtype), None)
                if replace is not None:
                    self._close_slot(replace)
                    self._slots.remove(replace)
                slot = _SharedArraySlot(nbytes, dtype, self._name_prefix)
                self._slots.append(slot)
            slot.busy = True
        return PooledArrayOwner(self, slot, shape, dtype)

    def copy_from(self, value: np.ndarray):
        return PooledArrayOwner.copy_from(self, value)

    def _release(self, slot: _SharedArraySlot):
        with self._lock:
            slot.busy = False

    @staticmethod
    def _close_slot(slot: _SharedArraySlot):
        if slot.host_registered:
            try:
                import cupy
                cupy.cuda.runtime.hostUnregister(slot.address)
            except Exception:
                pass
            slot.host_registered = False
        slot.shm.close()
        slot.shm.unlink()

    def close(self, force: bool = False):
        with self._lock:
            if self._closed:
                return
            busy = [slot for slot in self._slots if slot.busy]
            if busy and not force:
                raise RuntimeError(f"cannot close shared array pool with {len(busy)} active arrays")
            for slot in self._slots:
                if slot.busy:
                    if slot.host_registered:
                        try:
                            import cupy
                            cupy.cuda.runtime.hostUnregister(slot.address)
                        except Exception:
                            pass
                        slot.host_registered = False
                    try:
                        slot.shm.unlink()
                    except FileNotFoundError:
                        pass
                    try:
                        slot.shm.close()
                    except BufferError:
                        pass
                else:
                    self._close_slot(slot)
            self._slots.clear()
            self._closed = True

    def __del__(self):
        try:
            self.close()
        except Exception:
            pass


class SharedBundleOwner:
    def __init__(self, arrays: dict[str, np.ndarray],
                 name_prefix: str | None = None):
        prepared = {key: np.ascontiguousarray(value) for key, value in arrays.items()}
        fields, size = [], 0
        for key, value in prepared.items():
            alignment = max(1, np.dtype(value.dtype).alignment)
            size = (size + alignment - 1) // alignment * alignment
            fields.append((key, tuple(map(int, value.shape)),
                           np.dtype(value.dtype).str, size))
            size += int(value.nbytes)
        self._shm = shared_memory.SharedMemory(
            name=_shared_memory_name(name_prefix), create=True, size=max(1, size))
        self.arrays = {}
        for key, shape, dtype, offset in fields:
            view = np.ndarray(shape, dtype=np.dtype(dtype), buffer=self._shm.buf,
                              offset=offset)
            np.copyto(view, prepared[key], casting="no")
            self.arrays[key] = view
        self.ref = BundleRef(self._shm.name, tuple(fields), size)
        self._released = False

    @classmethod
    def adopt(cls, ref: BundleRef) -> "SharedBundleOwner":
        owner = cls.__new__(cls)
        owner._shm = shared_memory.SharedMemory(name=ref.name, create=False)
        owner.arrays = {
            key: np.ndarray(shape, dtype=np.dtype(dtype), buffer=owner._shm.buf,
                            offset=offset)
            for key, shape, dtype, offset in ref.fields
        }
        owner.ref = ref
        owner._released = False
        return owner

    def detach_for_transfer(self) -> BundleRef:
        self.arrays.clear()
        self._shm.close()
        self._released = True
        return self.ref

    def release(self) -> None:
        if self._released:
            return
        self.arrays.clear()
        self._shm.close()
        self._shm.unlink()
        self._released = True

    def __del__(self):
        try:
            self.release()
        except Exception:
            pass


@contextmanager
def attached_bundle(ref: BundleRef):
    shm = shared_memory.SharedMemory(name=ref.name, create=False)
    arrays = {
        key: np.ndarray(shape, dtype=np.dtype(dtype), buffer=shm.buf, offset=offset)
        for key, shape, dtype, offset in ref.fields
    }
    try:
        yield arrays
    finally:
        arrays.clear()
        shm.close()


@contextmanager
def attached_array(ref: ArrayRef):
    shm = shared_memory.SharedMemory(name=ref.name, create=False)
    array = np.ndarray(ref.shape, dtype=np.dtype(ref.dtype), buffer=shm.buf)
    try:
        yield array
    finally:
        del array
        shm.close()
