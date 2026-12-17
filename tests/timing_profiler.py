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

    def wrap(self, name, fn):
        tree = self

        def timed(*args, **kwargs):
            tree.stack.append(name)
            path = tuple(tree.stack)
            t0 = clock()
            try:
                return fn(*args, **kwargs)
            finally:
                dt = clock() - t0
                tree.stack.pop()
                if path not in tree.times:
                    tree.times[path] = 0.0
                    tree.calls[path] = 0
                    tree.order.append(path)
                tree.times[path] += dt
                tree.calls[path] += 1
        timed.__wrapped__ = fn
        return timed

    def rows(self):
        """(depth, name, seconds, calls, self_seconds) in tree order."""
        out = []
        for path in self._sorted_paths():
            child = sum(t for p, t in self.times.items()
                        if len(p) == len(path) + 1 and p[:-1] == path)
            out.append((len(path) - 1, path[-1], self.times[path],
                        self.calls[path], self.times[path] - child))
        return out

    def _sorted_paths(self):
        # depth-first, children in first-seen order
        result = []

        def visit(prefix):
            for p in self.order:
                if len(p) == len(prefix) + 1 and p[:-1] == prefix:
                    result.append(p)
                    visit(p)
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

    def __init__(self, name, n_in, n_out, ok, enc_s, dec_s, enc_tree, dec_tree, log):
        self.name = name
        self.n_in = n_in
        self.n_out = n_out
        self.ok = ok
        self.enc_s = enc_s
        self.dec_s = dec_s
        self.enc_tree = enc_tree
        self.dec_tree = dec_tree
        self.log = log

    @property
    def total_s(self):
        return self.enc_s + self.dec_s

    def report(self):
        lines = ["%s  %d -> %d bytes  enc %.2fs  dec %.2fs  total %.2fs (%.0f%% of %.0fs limit)  %s"
                 % (self.name, self.n_in, self.n_out, self.enc_s, self.dec_s, self.total_s,
                    100.0 * self.total_s / TIME_LIMIT, TIME_LIMIT,
                    "OK" if self.ok else "ROUND-TRIP FAILED")]
        if self.log:
            lines.append("  " + self.log[-1])
        lines.append("  %-44s %8s %7s %8s %6s" % ("stage (instrumented run)", "incl s",
                                                  "calls", "self s", "%"))
        for tree in (self.enc_tree, self.dec_tree):
            top = sum(t for p, t in tree.times.items() if len(p) == 1) or 1e-9
            for depth, name, secs, calls, self_s in tree.rows():
                lines.append("  %-44s %8.3f %7d %8.3f %5.1f%%"
                             % ("  " * depth + name, secs, calls, self_s, 100.0 * secs / top))
        return "\n".join(lines)


# ---- Functions ---- #

def _instrument(tree, fine):
    """Wrap every pipeline stage with a timer. Returns the Patcher to undo it."""
    p = Patcher()
    w = tree.wrap
    p.set(encode_mod, "encode", w("encode", encode_mod.encode))
    p.set(decode_mod, "decode", w("decode", decode_mod.decode))
    # names bound by "from x import y" must be patched where they are used
    p.set(encode_mod, "choose_plan", w("choose_plan", encode_mod.choose_plan))
    p.set(encode_mod, "pack", w("pack", encode_mod.pack))
    p.set(encode_mod, "fallback_plan", w("fallback_plan", encode_mod.fallback_plan))
    p.set(decode_mod, "unpack", w("unpack", decode_mod.unpack))
    p.set(analysis, "analyze", w("analyze", analysis.analyze))
    p.set(analysis, "candidate_plans", w("candidate_plans", analysis.candidate_plans))
    p.set(factory.Plan, "apply", w("Plan.apply", factory.Plan.apply))
    p.set(factory.Plan, "undo", w("Plan.undo", factory.Plan.undo))
    for cls in factory.CODECS.values():
        for meth in ("encode", "decode"):
            if meth in cls.__dict__:
                p.set(cls, meth, w("%s.%s" % (cls.__name__, meth), cls.__dict__[meth]))
    for cls in factory.TRANSFORMS.values():
        for meth in ("forward", "inverse"):
            if meth in cls.__dict__:
                p.set(cls, meth, w("%s.%s" % (cls.__name__, meth), cls.__dict__[meth]))
    if fine:
        # The context hashes are inlined into the generated kernel, so the
        # finest separate stage left is building (generating + compiling) it.
        p.set(cm_codec, "build_kernel", w("build_kernel", cm_codec.build_kernel))
        p.set(tree_cm, "build_tree_kernel",
              w("build_tree_kernel", tree_cm.build_tree_kernel))
    return p


def profile_file(data, name="", repeat=1, fine=False):
    """Time encode/decode of ``data`` and break the time down by stage."""
    enc_s = dec_s = float("inf")
    enc = b""
    ok = True
    for _ in range(max(1, repeat)):
        t0 = clock()
        enc = encode_mod.encode(data)
        t1 = clock()
        out = decode_mod.decode(enc)
        t2 = clock()
        ok = ok and out == data
        enc_s = min(enc_s, t1 - t0)
        dec_s = min(dec_s, t2 - t1)

    enc_tree, dec_tree = StageTree(), StageTree()
    log = []
    patcher = _instrument(enc_tree, fine)
    try:
        enc2 = encode_mod.encode(data, log=log.append)
    finally:
        patcher.restore()
    patcher = _instrument(dec_tree, fine)
    try:
        ok = ok and decode_mod.decode(enc2) == data and enc2 == enc
    finally:
        patcher.restore()
    return FileProfile(name, len(data), len(enc), ok, enc_s, dec_s, enc_tree, dec_tree, log)
