"""Observe the actual selected leaf and concurrent alternatives without changing them."""

from functools import wraps
from pathlib import Path


def trace(cls):
    from kv_probe import emit

    choose = cls._evict_device_next_node

    @wraps(choose)
    def observed(self, *args, **kwargs):
        result = choose(self, *args, **kwargs)
        if result is not None:
            tree = self.tree_core
            node = self._evict_device_last_node
            other = [
                n
                for _, n in self._evict_device_heap
                if tree._is_device_walk_candidate(n)
            ]
            strategy = tree.eviction_strategy
            emit(
                "choice",
                node=result,
                strategy=type(strategy).__name__,
                rank=strategy.get_priority(node),
                priority=node.priority,
                hits=node.hit_count,
                alternatives=len(other),
                older=sum(n.last_access_time < node.last_access_time for n in other),
                better=sum(
                    strategy.get_priority(n) < strategy.get_priority(node)
                    for n in other
                ),
            )
        return result

    cls._evict_device_next_node = observed


if __name__ == "__main__":
    import sys
    import shutil
    from calibration.kv_probe import overlay

    src, dest = map(Path, sys.argv[1:])
    overlay(src, dest)
    shutil.copyfile(__file__, dest / "matrix_probe.py")
    path = dest / "sglang/srt/mem_cache/unified_cache/components/full.py"
    assert path.is_symlink()
    content = path.read_text()
    path.unlink()
    path.write_text(
        content
        + "\nfrom matrix_probe import trace as _trace_choices\n_trace_choices(FullComponent)\n"
    )
