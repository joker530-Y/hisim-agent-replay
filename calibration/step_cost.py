"""RTX 4060 scheduler-step estimator for the HiSim Python overlay only."""

import json
import time
from pathlib import Path


def predict(model, shape, decode):
    if not shape:
        return 0.0
    if decode:
        return model["decode"][min(len(shape), 4) - 1]
    # Each prefill sequence attends to its own past. A mixed chunk is not
    # equivalent to a single new sequence attending to all prefixes.
    fraction = sum(x for x, y in shape) / 2048
    work = sum(x * y for x, y in shape) / 2048
    seconds = model["base"] * fraction + model["slope"] * work
    seconds += model["tail"] * (1 - fraction) + model["mixed"] * (len(shape) - 1)
    return max(model["minimum"], seconds - model["prefill_cost"])


class StepClock:
    """Carry sub-step timing errors inside one uninterrupted phase only."""

    def __init__(self):
        self.deadline = None
        self.decode = None

    def delay(self, now, decode, target, overhead):
        if (
            self.deadline is None
            or decode != self.decode
            or abs(now - self.deadline) > min(target / 2, 0.020)
        ):
            self.deadline = now
        self.decode = decode
        self.deadline += target
        return max(0.001, self.deadline - now - overhead)


def install(cls, path):
    model = json.loads(Path(path).read_text())

    def predict_infer_time(self, batch):
        if batch.is_empty():
            return 0.0
        if not getattr(self, "_cost_logged", False):
            self._clock4060 = StepClock()
            print("RTX4060 step model active", model.get("feedback", False), flush=True)
            self._cost_logged = True
        seconds = predict(
            model,
            [(r.extend_length, r.past_kv_length) for r in batch.reqs],
            batch.is_decode(),
        )
        if not model.get("feedback"):
            return seconds
        decode = batch.is_decode()
        overhead = model["decode_cost" if decode else "prefill_cost"]
        return self._clock4060.delay(
            time.monotonic(), decode, seconds + overhead, overhead
        )

    cls.predict_infer_time = predict_infer_time
