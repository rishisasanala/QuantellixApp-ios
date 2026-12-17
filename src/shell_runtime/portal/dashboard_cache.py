"""Bounded caches for immutable dashboard inputs and computed visualizations."""
from collections import OrderedDict
from copy import deepcopy
from functools import wraps
import hashlib
import inspect
import json
import os
from pathlib import Path
import threading

import pandas as pd
import numpy as np

_frames = OrderedDict()
_frame_bytes = 0
_frame_lock = threading.RLock()
_result_lock = threading.RLock()
# A 50k raw frame and its processed master together use about 483 MB here.
# Keep both available without an eviction/read cycle on each G-series request.
try:
    _FRAME_LIMIT = max(64, min(1024, int(os.getenv("DASHBOARD_DATA_CACHE_MB", "640")))) * 1024 * 1024
except ValueError:
    _FRAME_LIMIT = 640 * 1024 * 1024


def file_signature(path):
    path = Path(path).resolve()
    try:
        stat = path.stat()
        return str(path), stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns, stat.st_ino
    except OSError:
        return str(path), None


def read_csv_cached(path, **kwargs):
    """Return an isolated copy; a changed/replaced source always reloads."""
    global _frame_bytes
    if callable(kwargs.get("usecols")):
        predicate = kwargs["usecols"]
        header_options = {k: v for k, v in kwargs.items() if k not in {"usecols", "nrows"}}
        header = pd.read_csv(path, nrows=0, **header_options)
        kwargs = dict(kwargs, usecols=[column for column in header.columns if predicate(column)])
    if any(callable(value) for value in kwargs.values()):
        return pd.read_csv(path, **kwargs)
    signature = file_signature(path)
    key = (signature, json.dumps(kwargs, sort_keys=True, default=str))
    with _frame_lock:
        if key in _frames:
            _frames.move_to_end(key)
            return _frames[key][0].copy(deep=True)
        frame = pd.read_csv(path, **kwargs)
        # Remove older versions of this file rather than retaining stale frames.
        for old in list(_frames):
            if old[0][0] == signature[0] and old[0] != signature:
                _frame_bytes -= _frames.pop(old)[1]
        size = int(frame.memory_usage(index=True, deep=True).sum())
        if size <= _FRAME_LIMIT:
            while _frames and (_frame_bytes + size > _FRAME_LIMIT or len(_frames) >= 8):
                _, (_, removed_size) = _frames.popitem(last=False)
                _frame_bytes -= removed_size
            _frames[key] = (frame.copy(deep=True), size)
            _frame_bytes += size
        return frame


def _digest(value):
    if isinstance(value, np.ndarray):
        if value.dtype.hasobject:
            return _digest((value.shape, value.tolist()))
        digest = hashlib.sha256(repr((value.shape, str(value.dtype))).encode())
        digest.update(np.ascontiguousarray(value).tobytes())
        return digest.hexdigest()
    if isinstance(value, (pd.DataFrame, pd.Series)):
        digest = hashlib.sha256()
        schema = ([(str(c), str(t)) for c, t in zip(value.columns, value.dtypes)]
                  if isinstance(value, pd.DataFrame) else (str(value.name), str(value.dtype)))
        digest.update(repr(schema).encode())
        digest.update(pd.util.hash_pandas_object(value, index=True).to_numpy().tobytes())
        return digest.hexdigest()
    def encode(obj):
        return {"array_content": _digest(obj)} if isinstance(obj, (pd.DataFrame, pd.Series, np.ndarray)) else str(obj)
    return hashlib.sha256(json.dumps(value, sort_keys=True, default=encode).encode()).hexdigest()


def session_signatures(session_id, uploads_dir=None):
    root = Path(uploads_dir or Path(__file__).parent / "uploads")
    paths = [root / "master" / f"master_{session_id}.csv", root / f"raw_dataset_{session_id}.csv",
             root / f"master_dataset_{session_id}.csv",
             root / "feature_divisions" / f"session_{session_id}" / "total.csv",
             root / f"eda_{session_id}" / "eda_input.csv"]
    paths.extend(path for path in root.glob(f"sxi_dashboard_{session_id}*.json") if ".pending." not in path.name)
    return sorted(file_signature(path) for path in paths)


def chart_cache_token(session_id, uploads_dir, *inputs):
    return _digest(("chart-cache-v1", inputs, session_signatures(session_id, uploads_dir)))


def cached_computation(max_entries=24, session_files=False):
    """Memoize by all arguments, plus source-file versions for session charts."""
    def decorate(function):
        cache = OrderedDict()
        signature = inspect.signature(function)

        @wraps(function)
        def wrapped(*args, **kwargs):
            bound = signature.bind(*args, **kwargs)
            bound.apply_defaults()
            keys = [(name, _digest(value)) for name, value in bound.arguments.items()]
            if session_files:
                sid = bound.arguments.get("session_id")
                keys.extend(session_signatures(sid, bound.arguments.get("uploads_dir")))
            key = repr(keys)
            # Also prevents duplicate matplotlib rendering by concurrent requests.
            with _result_lock:
                if key in cache:
                    cache.move_to_end(key)
                    return deepcopy(cache[key])
                result = function(*args, **kwargs)
                # Failures/empty charts should be retried instead of cached.
                if result is not None and not (isinstance(result, str) and not result):
                    cache[key] = deepcopy(result)
                    while len(cache) > max_entries:
                        cache.popitem(last=False)
                return result
        return wrapped
    return decorate
