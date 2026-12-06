"""Process memory and disk counters, and evicting files from the OS page cache.

These make cold-disk measurements checkable: evict a database's files before a
run, read them with direct I/O so the cache stays empty, and compare the bytes
the process read from disk before and after.
"""

from __future__ import annotations

import ctypes
import ctypes.util
import mmap
import os
import sys
from pathlib import Path


class _RusageInfoV4(ctypes.Structure):
    # <sys/resource.h> rusage_info_v4: a 16-byte UUID, then 35 uint64 counters.
    _fields_ = [("uuid", ctypes.c_uint8 * 16), ("counters", ctypes.c_uint64 * 35)]


_DISKIO_BYTES_READ = 16  # ri_diskio_bytesread
_LIFETIME_MAX_FOOTPRINT = 28  # ri_lifetime_max_phys_footprint


def _rusage() -> _RusageInfoV4 | None:
    if sys.platform != "darwin":
        return None
    info = _RusageInfoV4()
    libproc = ctypes.CDLL(ctypes.util.find_library("proc"), use_errno=True)
    if libproc.proc_pid_rusage(os.getpid(), 4, ctypes.byref(info)) != 0:
        return None
    return info


def disk_bytes_read() -> int | None:
    """Bytes this process has read from storage devices, not from the page cache."""
    info = _rusage()
    if info is not None:
        return int(info.counters[_DISKIO_BYTES_READ])
    try:
        for line in Path("/proc/self/io").read_text().splitlines():
            if line.startswith("read_bytes:"):
                return int(line.split()[1])
    except OSError:
        pass
    return None


def lifetime_peak_footprint() -> int | None:
    """Peak physical footprint of this process in bytes (macOS only)."""
    info = _rusage()
    return None if info is None else int(info.counters[_LIFETIME_MAX_FOOTPRINT])


def _evict_file(path: Path) -> None:
    size = path.stat().st_size
    if size == 0:
        return
    fd = os.open(path, os.O_RDONLY)
    try:
        if hasattr(os, "posix_fadvise"):  # Linux
            os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
            return
        # macOS: invalidate the file's cached pages through a shared mapping.
        libc = ctypes.CDLL(ctypes.util.find_library("c"), use_errno=True)
        libc.mmap.restype = ctypes.c_void_p
        libc.mmap.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int, ctypes.c_int,
                              ctypes.c_int, ctypes.c_long]
        libc.msync.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int]
        libc.munmap.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
        addr = libc.mmap(None, size, mmap.PROT_READ, mmap.MAP_SHARED, fd, 0)
        if addr in (None, ctypes.c_void_p(-1).value):
            raise OSError(ctypes.get_errno(), f"mmap failed for {path}")
        try:
            if libc.msync(addr, size, 0x0002) != 0:  # MS_INVALIDATE
                raise OSError(ctypes.get_errno(), f"msync failed for {path}")
        finally:
            libc.munmap(addr, size)
    finally:
        os.close(fd)


def evict_from_page_cache(path: Path) -> None:
    """Drop a file, or every file under a directory, from the OS page cache."""
    path = Path(path)
    files = [path] if path.is_file() else [f for f in sorted(path.rglob("*")) if f.is_file()]
    for f in files:
        _evict_file(f)
