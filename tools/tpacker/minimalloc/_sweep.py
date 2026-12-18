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

# Pure-Python port of MiniMalloc's sweep phase (sweeper.h/.cc).

K_RIGHT = 0
K_LEFT = 1


class _SectionSpan(object):
    __slots__ = ("section_range", "window")

    def __init__(self, section_range, window):
        # section_range / window are (lower, upper) tuples.
        self.section_range = section_range
        self.window = window


class _Partition(object):
    __slots__ = ("buffer_idxs", "section_range")

    def __init__(self, buffer_idxs, section_range):
        self.buffer_idxs = buffer_idxs
        self.section_range = section_range


class _BufferData(object):
    __slots__ = ("section_spans", "overlaps")

    def __init__(self):
        self.section_spans = []
        self.overlaps = set()  # set of (buffer_idx, effective_size)


class _SweepResult(object):
    __slots__ = ("sections", "partitions", "buffer_data")

    def __init__(self):
        self.sections = []
        self.partitions = []
        self.buffer_data = []

    def calculate_cuts(self):
        cuts = [0] * (len(self.sections) - 1)
        for buffer_data in self.buffer_data:
            section_spans = buffer_data.section_spans
            front = section_spans[0].section_range
            back = section_spans[-1].section_range
            for s_idx in range(front[0], back[1] - 1):
                cuts[s_idx] += 1
        return cuts


def _create_points(problem):
    """Sort all start/end times of buffers (and gaps) for the sweep line."""
    all_points = []
    for buffer_idx, buffer in enumerate(problem.buffers):
        lifespan = buffer.lifespan
        window = (0, buffer.size)
        points = []
        left_times = set()
        right_times = set()

        # Left & right endpoints for all *windowed* gaps.
        for gap in buffer.gaps:
            if gap.window is None:
                continue
            points.append([gap.lifespan.lower_, K_LEFT, buffer_idx, gap.window, False])
            points.append([gap.lifespan.upper_, K_RIGHT, buffer_idx, gap.window, False])
            left_times.add(gap.lifespan.lower_)
            right_times.add(gap.lifespan.upper_)

        # Insert the buffer's start & end times if not already present.
        if not points or points[0][0] != lifespan.lower_:
            points.insert(0, [lifespan.lower_, K_LEFT, buffer_idx, window, False])
        if not points or points[-1][0] != lifespan.upper_:
            points.append([lifespan.upper_, K_RIGHT, buffer_idx, window, False])

        # Mark the true endpoints.
        points[0][4] = True
        points[-1][4] = True
        right_times.add(lifespan.lower_)
        left_times.add(lifespan.upper_)

        # Left & right endpoints for all *non-windowed* gaps.
        for gap in buffer.gaps:
            if gap.window is not None:
                continue
            if gap.lifespan.lower_ not in right_times:
                points.append([gap.lifespan.lower_, K_RIGHT, buffer_idx, window, False])
                right_times.add(gap.lifespan.lower_)
            if gap.lifespan.upper_ not in left_times:
                points.append([gap.lifespan.upper_, K_LEFT, buffer_idx, window, False])
                left_times.add(gap.lifespan.upper_)
            left_times.add(gap.lifespan.lower_)
            right_times.add(gap.lifespan.upper_)

        # Endpoints for any implicitly active buffer sections.
        for gap in buffer.gaps:
            if gap.lifespan.lower_ not in right_times:
                points.append([gap.lifespan.lower_, K_RIGHT, buffer_idx, window, False])
            if gap.lifespan.upper_ not in left_times:
                points.append([gap.lifespan.upper_, K_LEFT, buffer_idx, window, False])

        all_points.extend(points)

    # Order by time value, then point type (right before left), then buffer idx.
    all_points.sort(key=lambda p: (p[0], p[1], p[2]))
    return all_points


def _sweep(problem):
    result = _SweepResult()
    num_buffers = len(problem.buffers)
    points = _create_points(problem)
    actives = set()
    alive = set()
    last_section_time = -1
    last_section_idx = 0
    result.buffer_data = [_BufferData() for _ in range(num_buffers)]
    buffer_idx_to_section_start = [-1] * num_buffers

    for point in points:
        time_value, point_type, buffer_idx, window, endpoint = point
        if last_section_time == -1:
            last_section_time = time_value

        if point_type == K_RIGHT:
            if last_section_time < time_value:
                last_section_time = time_value
                result.sections.append(set(actives))
            actives.discard(buffer_idx)
            if endpoint:
                alive.discard(buffer_idx)
            section_range = (buffer_idx_to_section_start[buffer_idx],
                             len(result.sections))
            result.buffer_data[buffer_idx].section_spans.append(
                _SectionSpan(section_range, window))
            if not alive:
                if result.partitions:
                    result.partitions[-1].section_range = (
                        last_section_idx, len(result.sections))
                last_section_idx = len(result.sections)

        if point_type == K_LEFT:
            if not alive:
                result.partitions.append(_Partition([], (0, 0)))
            if endpoint:
                result.partitions[-1].buffer_idxs.append(buffer_idx)
                for alive_idx in alive:
                    alive_buffer = problem.buffers[alive_idx]
                    alive_eff = alive_buffer.effective_size(
                        problem.buffers[buffer_idx])
                    if alive_eff is not None:
                        result.buffer_data[alive_idx].overlaps.add(
                            (buffer_idx, alive_eff))
                    eff = problem.buffers[buffer_idx].effective_size(alive_buffer)
                    if eff is not None:
                        result.buffer_data[buffer_idx].overlaps.add(
                            (alive_idx, eff))
            actives.add(buffer_idx)
            if endpoint:
                alive.add(buffer_idx)
            buffer_idx_to_section_start[buffer_idx] = len(result.sections)

    return result
