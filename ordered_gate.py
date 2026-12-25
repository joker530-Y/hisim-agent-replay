"""WSL experiment overlay: gate only explicitly marked requests before admission."""

from functools import wraps


class Wave:
    def __init__(self):
        self.key = None
        self.slots = {}

    def accept(self, r):
        rid = getattr(r, "rid", None)
        if not isinstance(rid, str) or not rid.startswith("fixed."):
            return [r]
        _, w, total, pos = rid.split(".")
        n, j = int(total), int(pos)
        if not 0 <= j < n <= 6 or j in self.slots or self.key not in (None, (w, n)):
            raise ValueError("invalid fixed wave")
        self.key = (w, n)
        self.slots[j] = r
        if len(self.slots) < n:
            return []
        ready = [self.slots[i] for i in range(n)]
        self.slots.clear()
        self.key = None
        return ready


def install(cls):
    upstream = cls.process_input_requests

    @wraps(upstream)
    def receive(self, requests, *a, **kw):
        if not requests:
            return upstream(self, requests, *a, **kw)
        if not hasattr(self, "_fixed_wave"):
            self._fixed_wave = Wave()
        ready = [x for r in requests for x in self._fixed_wave.accept(r)]
        return upstream(self, ready, *a, **kw)

    cls.process_input_requests = receive
