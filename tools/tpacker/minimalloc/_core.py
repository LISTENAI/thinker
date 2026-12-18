"""
Copyright 2023 Google LLC
Copyright 2025 Axelera AI

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    https://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
"""

# Pure-Python port of MiniMalloc's core data structures (minimalloc.h/.cc).
# Only the subset actually used by tpacker is exposed; the rest stays internal.

from functools import total_ordering


@total_ordering
class Interval(object):
    """A half-open [lower, upper) interval of int64 values."""

    __slots__ = ("lower_", "upper_")

    def __init__(self, lower=0, upper=0):
        self.lower_ = int(lower)
        self.upper_ = int(upper)

    @property
    def lower(self):
        return self.lower_

    @property
    def upper(self):
        return self.upper_

    def __eq__(self, other):
        if not isinstance(other, Interval):
            return NotImplemented
        return self.lower_ == other.lower_ and self.upper_ == other.upper_

    def __lt__(self, other):
        if not isinstance(other, Interval):
            return NotImplemented
        if self.lower_ != other.lower_:
            return self.lower_ < other.lower_
        return self.upper_ < other.upper_

    def __hash__(self):
        return hash((self.lower_, self.upper_))

    def __repr__(self):
        return "Interval({}, {})".format(self.lower_, self.upper_)


# Lifespan / Window are type aliases of Interval<int64_t> in the C++ code.
Lifespan = Interval
Window = Interval


class Gap(object):
    """A slot where a buffer is inactive."""

    __slots__ = ("lifespan", "window")

    def __init__(self, lifespan=None, window=None):
        self.lifespan = lifespan if lifespan is not None else Interval(0, 0)
        self.window = window

    def __eq__(self, other):
        if not isinstance(other, Gap):
            return NotImplemented
        return self.lifespan == other.lifespan and self.window == other.window

    def __hash__(self):
        w = self.window
        wh = (w.lower_, w.upper_) if w is not None else None
        return hash((self.lifespan.lower_, self.lifespan.upper_, wh))

    def __repr__(self):
        return "Gap(lifespan={}, window={})".format(self.lifespan, self.window)


class Buffer(object):
    """A tensor whose memory must be placed within the capacity."""

    __slots__ = ("id", "lifespan", "size", "alignment", "gaps", "offset", "hint")

    def __init__(self, id="", lifespan=None, size=0, alignment=1,
                 gaps=None, offset=None, hint=None):
        self.id = id
        self.lifespan = lifespan if lifespan is not None else Interval(0, 0)
        self.size = int(size)
        self.alignment = int(alignment)
        self.gaps = list(gaps) if gaps is not None else []
        self.offset = offset
        self.hint = hint

    def area(self):
        return self.size * (self.lifespan.upper_ - self.lifespan.lower_)

    def effective_size(self, x):
        """Size needed to place this buffer directly above 'x' (or None)."""
        if self.lifespan.upper_ <= x.lifespan.lower_:
            return None
        if x.lifespan.upper_ <= self.lifespan.lower_:
            return None
        window = (0, self.size)
        x_window = (0, x.size)

        # Point tuples: (time, point_type, buffer_idx, window)
        # point_type: 0=kLeft, 1=kLeftGap, 2=kRightGap, 3=kRight
        points = [
            (self.lifespan.lower_, 0, 0, window),
            (self.lifespan.upper_, 3, 0, None),
            (x.lifespan.lower_, 0, 1, x_window),
            (x.lifespan.upper_, 3, 1, None),
        ]
        for gap in self.gaps:
            points.append((gap.lifespan.lower_, 2, 0, gap.window))
            points.append((gap.lifespan.upper_, 1, 0, window))
        for gap in x.gaps:
            points.append((gap.lifespan.lower_, 2, 1, gap.window))
            points.append((gap.lifespan.upper_, 1, 1, x_window))
        points.sort(key=lambda p: (p[0], p[1], p[2]))

        windows = [None, None]
        effective_size = None
        last_time = None
        for time_value, _ptype, buffer_idx, w in points:
            if last_time is not None and time_value > last_time:
                if windows[0] is not None and windows[1] is not None:
                    diff = windows[0][1] - windows[1][0]
                    if effective_size is None or effective_size < diff:
                        effective_size = diff
            last_time = time_value
            windows[buffer_idx] = w
        return effective_size

    def __eq__(self, other):
        if not isinstance(other, Buffer):
            return NotImplemented
        return (self.id == other.id
                and self.lifespan == other.lifespan
                and self.size == other.size
                and self.alignment == other.alignment
                and self.offset == other.offset
                and self.gaps == other.gaps)

    def __hash__(self):
        return hash((self.id, self.lifespan, self.size, self.alignment,
                     tuple(g.lifespan for g in self.gaps), self.offset, self.hint))

    def __repr__(self):
        return ("Buffer(id='{}', lifespan={}, size={}, alignment={}, "
                "gaps={}, offset={}, hint={})").format(
                    self.id, self.lifespan, self.size, self.alignment,
                    self.gaps, self.offset, self.hint)


class Solution(object):
    __slots__ = ("offsets", "height")

    def __init__(self, offsets=None, height=0):
        self.offsets = list(offsets) if offsets is not None else []
        self.height = int(height)

    def __eq__(self, other):
        if not isinstance(other, Solution):
            return NotImplemented
        return self.offsets == other.offsets and self.height == other.height

    def __repr__(self):
        return "Solution(offsets={}, height={})".format(self.offsets, self.height)


class Problem(object):
    __slots__ = ("buffers", "capacity")

    def __init__(self, buffers=None, capacity=0):
        self.buffers = list(buffers) if buffers is not None else []
        self.capacity = int(capacity)

    def strip_solution(self):
        """Extract a Solution from each buffer's offset (cleared in place)."""
        offsets = []
        for buffer in self.buffers:
            if buffer.offset is None:
                return None
            offsets.append(buffer.offset)
            buffer.offset = None
        return Solution(offsets)

    def __eq__(self, other):
        if not isinstance(other, Problem):
            return NotImplemented
        return self.buffers == other.buffers and self.capacity == other.capacity

    def __repr__(self):
        return "Problem(buffers={}, capacity={})".format(self.buffers, self.capacity)
