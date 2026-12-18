"""
Author: Nevo Tamir & other contributers in the future
Date:   17/12/2026

Description:
    Per-stage timing profiler for encode/decode, used by test_timings.py.

    ``profile_file(data)`` runs the codec twice:
      1. Plain: ``encode`` and ``decode`` with nothing patched, so the wall
         times are exactly what the grader would see (min over ``repeat`` runs).
      2. Instrumented: the pipeline stages are wrapped with timers, giving a
         tree of where the time goes, e.g.

            encode
              choose_plan
                analyze
                Plan.apply            (probe of each candidate plan)
                  ContextMixCodec.encode
              Plan.apply              (the chosen plan on the whole file)
                DeltaTransform.forward
                ContextMixCodec.encode
                  build_kernel   (only with fine=True: generating and
                                  compiling the specialised CM kernel;
                                  build_tree_kernel for the tree codec)
              pack

    Instrumentation only patches functions while the profile runs and always
    restores them, so src/ needs no changes and the submitted code stays clean.
    Stdlib only; Python 3.8 compatible.
"""

# ---- Imports ---- #

import os
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))

import analysis  # noqa: E402
import decode as decode_mod  # noqa: E402
import encode as encode_mod  # noqa: E402
import factory  # noqa: E402
import cm_codec  # noqa: E402
import tree_cm  # noqa: E402


# ---- Constants ---- #

TIME_LIMIT = 5.0  # course limit for encode + decode of a ~66 KB file, seconds
clock = time.perf_counter


# ---- Classes ---- #

class StageTree(object):
    """Accumulates inclusive time and call counts per call path."""

    def __init__(self):
        self.stack = []
        self.times = {}   # path tuple -> seconds (inclusive)
        self.calls = {}   # path tuple -> count
        self.order = []   # paths in first-seen order, for printing

    def wrap(self, name, function):
        tree = self

        def timed(*args, **kwargs):
            tree.stack.append(name)
            path = tuple(tree.stack)
            start = clock()
            try:
                return function(*args, **kwargs)
            finally:
                elapsed = clock() - start
                tree.stack.pop()
                if path not in tree.times:
                    tree.times[path] = 0.0
                    tree.calls[path] = 0
                    tree.order.append(path)
                tree.times[path] += elapsed
                tree.calls[path] += 1
        timed.__wrapped__ = function
        return timed

    def rows(self):
        """(depth, name, seconds, calls, self_seconds) in tree order."""
        out = []
        for path in self._sorted_paths():
            child = sum(seconds for other, seconds in self.times.items()
                        if len(other) == len(path) + 1 and other[:-1] == path)
            out.append((len(path) - 1, path[-1], self.times[path],
                        self.calls[path], self.times[path] - child))
        return out

    def _sorted_paths(self):
        # depth-first, children in first-seen order
        result = []

        def visit(prefix):
            for path in self.order:
                if len(path) == len(prefix) + 1 and path[:-1] == prefix:
                    result.append(path)
                    visit(path)
        visit(())
        return result


class Patcher(object):
    """Replaces attributes and puts the originals back on exit."""

    def __init__(self):
        self.saved = []

    def set(self, owner, attr, value):
        self.saved.append((owner, attr, owner.__dict__[attr]))
        setattr(owner, attr, value)

    def restore(self):
        for owner, attr, value in reversed(self.saved):
            setattr(owner, attr, value)
        self.saved = []


class FileProfile(object):
    """Result of ``profile_file``: plain times plus the stage trees."""

    def __init__(self, name, input_length, output_length, ok, encode_seconds, decode_seconds,
                 encode_tree, decode_tree, log):
        self.name = name
        self.input_length = input_length
        self.output_length = output_length
        self.ok = ok
        self.encode_seconds = encode_seconds
        self.decode_seconds = decode_seconds
        self.encode_tree = encode_tree
        self.decode_tree = decode_tree
        self.log = log

    @property
    def total_seconds(self):
        return self.encode_seconds + self.decode_seconds

    def report(self):
        lines = ["%s  %d -> %d bytes  enc %.2fs  dec %.2fs  total %.2fs (%.0f%% of %.0fs limit)  %s"
                 % (self.name, self.input_length, self.output_length, self.encode_seconds,
                    self.decode_seconds, self.total_seconds,
                    100.0 * self.total_seconds / TIME_LIMIT, TIME_LIMIT,
                    "OK" if self.ok else "ROUND-TRIP FAILED")]
        if self.log:
            lines.append("  " + self.log[-1])
        lines.append("  %-44s %8s %7s %8s %6s" % ("stage (instrumented run)", "incl s",
                                                  "calls", "self s", "%"))
        for tree in (self.encode_tree, self.decode_tree):
            top = sum(seconds for path, seconds in tree.times.items() if len(path) == 1) or 1e-9
            for depth, name, seconds, calls, self_seconds in tree.rows():
                lines.append("  %-44s %8.3f %7d %8.3f %5.1f%%"
                             % ("  " * depth + name, seconds, calls, self_seconds,
                                100.0 * seconds / top))
        return "\n".join(lines)


# ---- Functions ---- #

def _instrument(tree, fine):
    """Wrap every pipeline stage with a timer. Returns the Patcher to undo it."""
    patcher = Patcher()
    wrap = tree.wrap
    patcher.set(encode_mod, "encode", wrap("encode", encode_mod.encode))
    patcher.set(decode_mod, "decode", wrap("decode", decode_mod.decode))
    # names bound by "from x import y" must be patched where they are used
    patcher.set(encode_mod, "choose_plan", wrap("choose_plan", encode_mod.choose_plan))
    patcher.set(encode_mod, "pack", wrap("pack", encode_mod.pack))
    patcher.set(encode_mod, "fallback_plan", wrap("fallback_plan", encode_mod.fallback_plan))
    patcher.set(decode_mod, "unpack", wrap("unpack", decode_mod.unpack))
    patcher.set(analysis, "analyze", wrap("analyze", analysis.analyze))
    patcher.set(analysis, "candidate_plans", wrap("candidate_plans", analysis.candidate_plans))
    patcher.set(factory.Plan, "apply", wrap("Plan.apply", factory.Plan.apply))
    patcher.set(factory.Plan, "undo", wrap("Plan.undo", factory.Plan.undo))
    methods = [(cls, "encode") for cls in factory.CODECS.values()]
    methods += [(cls, "decode") for cls in factory.CODECS.values()]
    methods += [(cls, "forward") for cls in factory.TRANSFORMS.values()]
    methods += [(cls, "inverse") for cls in factory.TRANSFORMS.values()]
    for cls, method in methods:
        if method in cls.__dict__:  # inherited methods are timed on the parent
            label = "%s.%s" % (cls.__name__, method)
            patcher.set(cls, method, wrap(label, cls.__dict__[method]))
    if fine:
        # The context hashes are inlined into the generated kernel, so the
        # finest separate stage left is building (generating + compiling) it.
        patcher.set(cm_codec, "build_kernel", wrap("build_kernel", cm_codec.build_kernel))
        patcher.set(tree_cm, "build_tree_kernel",
              wrap("build_tree_kernel", tree_cm.build_tree_kernel))
    return patcher


def profile_file(data, name="", repeat=1, fine=False):
    """Time encode/decode of ``data`` and break the time down by stage."""
    encode_seconds = decode_seconds = float("inf")
    encoded = b""
    ok = True
    for _ in range(max(1, repeat)):
        start = clock()
        encoded = encode_mod.encode(data)
        encoded_at = clock()
        out = decode_mod.decode(encoded)
        decoded_at = clock()
        ok = ok and out == data
        encode_seconds = min(encode_seconds, encoded_at - start)
        decode_seconds = min(decode_seconds, decoded_at - encoded_at)

    encode_tree, decode_tree = StageTree(), StageTree()
    log = []
    patcher = _instrument(encode_tree, fine)
    try:
        instrumented = encode_mod.encode(data, log=log.append)
    finally:
        patcher.restore()
    patcher = _instrument(decode_tree, fine)
    try:
        ok = ok and decode_mod.decode(instrumented) == data and instrumented == encoded
    finally:
        patcher.restore()
    return FileProfile(name, len(data), len(encoded), ok, encode_seconds, decode_seconds,
                       encode_tree, decode_tree, log)
