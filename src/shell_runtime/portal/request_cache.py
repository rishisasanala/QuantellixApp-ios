"""Request-local state; never reused across identities or HTTP requests."""
from contextvars import ContextVar

_scope = ContextVar("portal_request_cache", default=None)


def current_request_cache():
    return _scope.get()


class RequestCacheMiddleware:
    def __init__(self, get_response):
        self.get_response = get_response

    def __call__(self, request):
        token = _scope.set({})
        try:
            return self.get_response(request)
        finally:
            _scope.reset(token)
