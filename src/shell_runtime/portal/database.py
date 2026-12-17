from contextlib import contextmanager

@contextmanager
def get_neon_connection():
    raise RuntimeError("The mobile analytics engine uses local run artifacts.")
    yield

def get_run_artifact(*args, **kwargs):
    return None

def list_run_artifact_keys(*args, **kwargs):
    return []

def save_run_artifact(*args, **kwargs):
    # The analysis and report generators already write their local copies.
    return None
